#!/usr/bin/env python3
"""Colab-ready bf16 PyTorch training harness for the Helix-Desktop Executioner.

Targets TPU v6e-1 (torch_xla) and NVIDIA A100 (CUDA bf16), plus a fast CPU
--dry-run mode that verifies forward/backward/gradients/loss/shape invariants
using a tiny mock backbone matching the LFM3-VL-2B tensor contract.

Verified LFM3-VL-2B architecture constants (from binary GGUF headers in models/):
  - LLM: d_model=2048, n_layers=24 (13 shortconv k=7, 5 SWA-256, 6 global),
    n_heads=16, n_kv_heads=4, head_dim=128, ffn_dim=7680
  - Vision (mmproj): vis_dim=1024, vis_ffn_dim=2560, vis_layers=14
    (8 conv2d + 6 GQA), vis_heads=16, vis_kv_heads=8, patch=16, merge=2 (32px),
    proj_dim=2048

Key TPU / GPU engineering rules enforced here:
  1. ZERO per-step .item() / .cpu() / .numpy() host-sync calls inside train_step().
  2. Strict non-lowerable MFU preflight gate (STRICT_MFU_FLOOR = 0.25) on CUDA/XLA.
  3. Tool-less single-pass action heads:
     - pointer_attn (dot-product <ACT> over cached+dirty vision patches + sub-patch (dx,dy) MLP)
     - mouse_delta (dx, dy)
     - hid_bitmask (16-bit multi-label)
     - type_slot ($S0..$S7 + NONE = 9 classes)
     - state_transition (stay/advance_checklist/retry/backtrack/done/escalate = 6 classes)
     - 1-vector continuous proprioceptive motor history projection
     - optional K=2 <ACT_2> chunk head
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from schema import (  # noqa: E402
    HID_NUM_BITS,
    MERGED_PATCH_PX,
    NUM_STRING_SLOTS,
    STATE_TRANSITION_TO_ID,
    STATE_TRANSITIONS,
    STRING_SLOT_NAMES,
    load_jsonl,
)

# --- v12_14 canonical sub-patch offset head integration (unified training/v12/) ---
from v12.subpatch_head import (  # noqa: E402
    SubPatchOffsetHead,
    make_hit_gate,
    gated_smooth_l1,
    gated_gaussian_nll,
    point_to_offset,
    offset_to_point,
)

# --- v12_16 canonical uncertainty calibration head integration (unified training/v12/) ---
from v12.uncertainty_head import (  # noqa: E402
    UncertaintyCalibrationHead,
    pointer_uncertainty_features,
    build_feature_vector,
)

# Strict, non-lowerable MFU preflight gate for real accelerator training runs.
# Passing a lower value via CLI raises ValueError immediately.
STRICT_MFU_FLOOR = 0.25

# Peak bf16 dense TFLOP/s references for MFU estimation
PEAK_BF16_TFLOPS: dict[str, float] = {
    "a100": 312.0,
    "h100": 989.0,
    "rtx_pro_6000": 504.0,
    "l4": 121.0,
    "tpu_v6e": 918.0,
    "tpu_v5e": 197.0,
    "default_cuda": 312.0,
    "default_xla": 918.0,
}

# Proprioceptive vector layout:
# [prev_x_norm, prev_y_norm, prev_dx_norm, prev_dy_norm, prev_px_changed_norm,
#  prev_hid_bits(16), checklist_cursor_norm, is_keyframe]
MOTOR_HIST_DIM = 5 + HID_NUM_BITS + 2  # = 23

# Exact binary-verified LFM3-VL-2B config constants (verified against live HF config.json)
LFM3_VL_2B_SPEC: dict[str, Any] = {
    "hf_repo_id": "LiquidAI/LFM3-VL-2B",
    "architecture": "Lfm3VlForConditionalGeneration",
    "processor_class": "Lfm3VlProcessor",
    "transformers_version": "5.19.0.dev0",
    "trust_remote_code": True,
    "d_model": 2048,
    "n_layers": 24,
    "n_heads": 16,
    "n_kv_heads": 4,
    "head_dim": 128,
    "ffn_dim": 7680,
    "sliding_window": 256,
    "shortconv_k": 7,
    "vocab_size": 128000,
    "vis_dim": 1024,
    "vis_ffn_dim": 2560,
    "vis_layers": 14,
    "vis_heads": 16,
    "vis_kv_heads": 8,
    "patch_size": 16,
    "spatial_merge": 2,
    "merged_patch_px": MERGED_PATCH_PX,
    "proj_dim": 2048,
    "projector_hidden_size": 4096,
    "image_token_id": 125030,
    "vision_start_token_id": 125009,
    "vision_end_token_id": 125010,
    "approx_total_params": 1_880_000_000,
}

# Verified non-embedding param breakdown from LiquidAI/LFM3-VL-2B config.json
# (Sum + tied emb = 1,917,941,760 vs model.safetensors 3,836,417,920 BF16 bytes -> 99.986% match)
LFM3_VL_2B_PARAM_BREAKDOWN: dict[str, int] = {
    "n_vis_non_emb": 164_175_872,
    "n_proj_non_emb": 25_165_824,
    "n_llm_non_emb": 1_466_456_064,
    "n_emb_tied": 262_144_000,
}

# Verified exact LoRA target linear modules from modeling_lfm3.py & modeling_lfm3_vl.py
# LLM: Lfm3Attention (q/k/v/o/gate_proj), Lfm3ShortConv (in_proj/out_proj), Lfm3MLP (w1/w2/w3)
LFM3_VL_2B_LORA_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "in_proj",
    "out_proj",
    "w1",
    "w2",
    "w3",
)
LFM3_VL_2B_PROJECTOR_MODULES: tuple[str, ...] = ("linear_1", "linear_2")


def build_lfm3_lora_regex(
    include_vision_lora: bool = False,
    include_projector_lora: bool = True,
) -> str:
    """Build exact PEFT target_modules regex matching LFM3-VL-2B's live module tree.

    Matches:
      - language_model.*.(q_proj|k_proj|v_proj|o_proj|gate_proj|in_proj|out_proj|w1|w2|w3)
      - multi_modal_projector.(linear_1|linear_2)  (NOTE: direct children, no extra dot segment!)
      - optional vision_tower.*.(q_proj|k_proj|v_proj|out_proj|in_proj|w1|w2|w3)
    """
    llm_mods = "|".join(LFM3_VL_2B_LORA_MODULES)
    proj_mods = "|".join(LFM3_VL_2B_PROJECTOR_MODULES)
    branches = [rf"language_model\..*\.({llm_mods})"]
    if include_projector_lora:
        branches.append(rf"multi_modal_projector\.({proj_mods})")
    if include_vision_lora:
        vis_mods = "q_proj|k_proj|v_proj|out_proj|in_proj|w1|w2|w3"
        branches.append(rf"vision_tower\..*\.({vis_mods})")
    return r".*(" + "|".join(branches) + r")$"


@dataclass
class ExecutionerConfig:
    d_model: int = 2048
    n_heads: int = 16
    n_kv_heads: int = 4
    n_layers: int = 4  # mock backbone depth for standalone dry-run; full LFM3 loaded via HF/bridge on Colab
    ffn_dim: int = 7680
    vocab_size: int = 1024
    num_patches_total: int = 208  # cached keyframe/base tokens + dirty patch slots (aligned)
    pointer_dim: int = 256
    pointer_num_heads: int = 1  # Stage A v6: 1=v3/v5 backward-compat, 4 (with pointer_dim=512)=multi-head pointer
    subpatch_hidden: int = 256
    motor_hist_dim: int = MOTOR_HIST_DIM
    num_hid_bits: int = HID_NUM_BITS
    num_type_slots: int = NUM_STRING_SLOTS + 1  # 0=NONE, 1..8=$S0..$S7
    num_transitions: int = len(STATE_TRANSITIONS)
    chunk_k: int = 2  # 1 = single-step <ACT>; 2 = adds <ACT_2> chunk head
    patch_ptr_dim: int = 0  # Stage A v4: 0=disabled (legacy), 256=2D patch-pointer + present_logit head
    present_hidden: int = 0  # Stage A v5: 0=disabled, >0 attaches present_head([act_hidden, attended]) to unified PointerAttentionHead
    stage1_h: int = 512  # Stage A v8: persisted coarse Stage-1 height (512 / 640 / 768) for auto-res eval
    stage1_w: int = 896  # Stage A v8: persisted coarse Stage-1 width (896 / 1152 / 1344) for auto-res eval
    innerzoom_enabled: int = 0  # Stage A v11: 1=InnerZoomPointerHead tapping full_attention layers (10,14,18)
    innerzoom_rank: int = 128  # Stage A v11: low-rank spatial attention projection dim
    innerzoom_fuse_hidden: int = 64  # Stage A v11: bottleneck dim of gated cross-layer evidence MLP
    innerzoom_gamma_init: float = 0.0  # P0-7 fix: exact 0.0 preserves step-0 warm-start parity (iz_gamma_h gets step-0 grad, iz_fuse_mlp gets step-1 grad)
    dropout: float = 0.0
    approx_model_params: int = 1_880_000_000
    # v12_14 sub-patch offset head (cat5, 2026-12-23)
    # Replaces subpatch_mlp sigmoid with bounded tanh offset regression.
    # Default OFF — enable via use_subpatch_offset=1 in the config.
    use_subpatch_offset: int = 0  # 1=SubPatchOffsetHead, 0=legacy subpatch_mlp
    subpatch_offset_hidden: int = 128  # bottleneck dim (128 -> ~533K params at D=2048)
    subpatch_offset_uncertainty: int = 0  # 1=add log_sigma head for Gaussian NLL
    subpatch_gate_mode: str = "none"  # none|soft|hard|topk — gates subpatch loss on patch hit
    subpatch_gate_topk: int = 3  # k for topk gate mode
    # v12_16 uncertainty calibration head (cat5, 2026-12-23)
    # Auxiliary head predicting p_hit + log_expected_err from pointer logits.
    # Default OFF — enable via use_uncertainty_cal=1 in the config.
    use_uncertainty_cal: int = 0  # 1=UncertaintyCalibrationHead, 0=disabled
    uncertainty_hidden_dim: int = 32  # MLP hidden width
    uncertainty_query_dim: int = 0  # 0=pointer features only, -1=full query branch (d_model)
    uncertainty_query_proj_dim: int = 8  # query state projection width
    uncertainty_zero_grad_isolation: int = 1  # 1=detach inputs (aux loss isolated)
    uncertainty_loss_weight: float = 0.1  # F3 (cat2, 2026-12-23): weight of the v12_16 aux loss wired into the training loop

    @classmethod
    def tiny_mock_lfm3(cls, chunk_k: int = 2) -> "ExecutionerConfig":
        """Tiny CPU-friendly config preserving exact LFM3-VL-2B structural invariants."""
        return cls(
            d_model=256,
            n_heads=8,
            n_kv_heads=2,  # preserves 4:1 GQA ratio (16:4)
            n_layers=2,
            ffn_dim=640,
            vocab_size=512,
            num_patches_total=208,  # exact keyframe + dirty patch count!
            pointer_dim=128,
            subpatch_hidden=128,
            chunk_k=chunk_k,
            approx_model_params=1_880_000_000,
        )


class MotorHistoryEncoder(nn.Module):
    """Projects 1 continuous proprioceptive motor history vector -> 1 LLM token."""

    def __init__(self, in_dim: int, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
        )

    def forward(self, motor_hist: torch.Tensor) -> torch.Tensor:
        # motor_hist: [B, motor_hist_dim] -> [B, 1, d_model]
        return self.net(motor_hist).unsqueeze(1)


class PointerAttentionHead(nn.Module):
    """Dot-product (1-head or multi-head) <ACT> pointer over patches + sub-patch MLP + optional present_head."""

    def __init__(
        self,
        d_model: int,
        pointer_dim: int,
        subpatch_hidden: int,
        present_hidden: int = 0,
        num_heads: int = 1,
        use_subpatch_offset: int = 0,
        subpatch_offset_hidden: int = 128,
        subpatch_offset_uncertainty: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.pointer_dim = int(pointer_dim)
        nh = int(num_heads)
        if nh < 1 or (self.pointer_dim % nh) != 0:
            raise ValueError(f"pointer_dim ({self.pointer_dim}) must be divisible by num_heads ({nh}) >= 1")
        self.num_heads = nh
        self.head_dim = self.pointer_dim // nh
        self.q_proj = nn.Linear(d_model, pointer_dim, bias=False)
        self.k_proj = nn.Linear(d_model, pointer_dim, bias=False)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.head_logits_weight: nn.Parameter | None = (
            nn.Parameter(torch.zeros(nh, dtype=torch.float32)) if nh > 1 else None
        )
        # --- v12_14 sub-patch offset head (cat5, 2026-12-23) ---
        self.use_subpatch_offset = bool(int(use_subpatch_offset) > 0)
        if self.use_subpatch_offset:
            self.subpatch_offset_head = SubPatchOffsetHead(
                d_model=d_model,
                hidden_dim=int(subpatch_offset_hidden),
                predict_uncertainty=bool(int(subpatch_offset_uncertainty) > 0),
            )
            self.subpatch_mlp = None  # legacy head disabled
        else:
            self.subpatch_offset_head = None
            self.subpatch_mlp = nn.Sequential(
                nn.Linear(d_model * 2, subpatch_hidden),
                nn.SiLU(),
                nn.Linear(subpatch_hidden, 2),
            )
        ph = int(present_hidden)
        self.present_head: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(d_model * 2, ph),
                nn.SiLU(),
                nn.Linear(ph, 1),
            )
            if ph > 0
            else None
        )

    def _forward_with_subpatch_meta(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        # act_hidden: [B, D], patch_tokens: [B, P, D]
        if self.num_heads == 1:
            q = self.q_proj(act_hidden).unsqueeze(1)  # [B, 1, Pd]
            k = self.k_proj(patch_tokens)  # [B, P, Pd]
            logits = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale  # [B, P]
        else:
            b, p, _ = patch_tokens.shape
            nh, hd = self.num_heads, self.head_dim
            q = self.q_proj(act_hidden).view(b, nh, 1, hd)
            k = self.k_proj(patch_tokens).view(b, p, nh, hd).permute(0, 2, 3, 1)  # [B, H, Hd, P]
            logits_h = torch.matmul(q, k).squeeze(2) * self.scale  # [B, H, P]
            assert self.head_logits_weight is not None
            w = F.softmax(self.head_logits_weight.float(), dim=0).to(logits_h.dtype)  # [H]
            logits = (logits_h * w.view(1, nh, 1)).sum(dim=1)  # [B, P]
        if patch_mask is not None:
            pm = patch_mask.to(device=logits.device, dtype=torch.bool)
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            logits_masked = logits.masked_fill(~pm_safe, -1e9 if logits.dtype == torch.float32 else -1e4)
            logits = logits_masked
            attn = F.softmax(logits.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
            attn = torch.where(pm, attn, torch.zeros_like(attn)).to(patch_tokens.dtype)
        else:
            attn = F.softmax(logits.float(), dim=-1).to(patch_tokens.dtype)
        attended = torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)  # [B, D]
        sub_in = torch.cat([act_hidden, attended], dim=-1)
        sub_log_sigma: torch.Tensor | None = None
        # --- v12_14 sub-patch offset head (cat5, 2026-12-23) ---
        if self.use_subpatch_offset and self.subpatch_offset_head is not None:
            _out = self.subpatch_offset_head(act_hidden, attended)
            # Convert offset [-0.5, 0.5] -> sub_xy [0, 1] for downstream compat
            sub_xy = (_out.offset + 0.5).clamp(0.0, 1.0)  # [B, 2]
            sub_log_sigma = _out.log_sigma
        else:
            # sub-patch offset inside target 32x32 merged patch, constrained to [0, 1]
            sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))  # [B, 2]
        present_logit = (
            self.present_head(sub_in).squeeze(-1) if self.present_head is not None else None
        )
        return logits, sub_xy, attn, present_logit, sub_log_sigma

    def forward_rich(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        logits, sub_xy, attn, present_logit, _ = self._forward_with_subpatch_meta(
            act_hidden, patch_tokens, patch_mask
        )
        return logits, sub_xy, attn, present_logit

    def forward(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, sub_xy, attn, _ = self.forward_rich(act_hidden, patch_tokens, patch_mask)
        return logits, sub_xy, attn


INNERZOOM_TAP_LAYERS: tuple[int, ...] = (10, 14, 18)
INNERZOOM_AUX_LAYERS: tuple[int, ...] = (14, 18)


class _MidLayerCaptureHook:
    """Deepcopy-safe forward hook for _MidLayerCaptureContext (R3-P2-1 fix)."""

    __slots__ = ("layer_idx", "state_slot")

    def __init__(self, layer_idx: int, state_slot: dict[str, Any]) -> None:
        self.layer_idx = int(layer_idx)
        self.state_slot = state_slot

    def __call__(self, _mod: nn.Module, _inp: Any, out: Any) -> None:
        target = self.state_slot["captured"]
        if target is not None:
            h = out[0] if isinstance(out, tuple) else out
            target[self.layer_idx] = h


class _MidLayerCaptureContext:
    """Persistent-hook mid-layer capture context (zero per-step hook churn / Dynamo graph breaks).

    Installs forward hooks ONCE per `(base_lm, layer_indices)` and toggles a lightweight
    active-capture slot on `__enter__`/`__exit__`, preserving exact nested-context semantics.
    """

    def __init__(self, language_model: nn.Module, layer_indices: tuple[int, ...] = INNERZOOM_TAP_LAYERS) -> None:
        self.language_model = language_model
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.captured: dict[int, torch.Tensor] = {}
        self._slot: dict[str, Any] | None = None
        self._prev_captured: dict[int, torch.Tensor] | None = None

    def __enter__(self) -> dict[int, torch.Tensor]:
        base_lm = getattr(self.language_model, "_orig_mod", self.language_model)
        layers = getattr(base_lm, "layers", None)
        if layers is None:
            raise AttributeError(
                f"capture_mid_layer_hidden_states: {type(base_lm).__name__} has no .layers attribute"
            )
        n_layers = len(layers)
        for idx in self.layer_indices:
            if idx < 0 or idx >= n_layers:
                raise IndexError(f"InnerZoom tap layer {idx} out of range for model with {n_layers} layers")

        registry: dict[tuple[int, ...], dict[str, Any]] | None = getattr(base_lm, "_iz_persistent_capture", None)
        if registry is None:
            registry = {}
            setattr(base_lm, "_iz_persistent_capture", registry)

        slot = registry.get(self.layer_indices)
        # R3-P2-1 fix: detect cloned/deepcopied models whose copied hooks/registry belonged to
        # another instance; re-bind fresh hooks cleanly so deepcopy(model) post-forward never fails.
        if slot is not None and slot.get("owner_id") != id(base_lm):
            for idx in self.layer_indices:
                fhooks = getattr(layers[idx], "_forward_hooks", None)
                if fhooks:
                    for hid, hfn in list(fhooks.items()):
                        if isinstance(hfn, _MidLayerCaptureHook) and hfn.layer_idx == idx:
                            fhooks.pop(hid, None)
            registry.pop(self.layer_indices, None)
            slot = None
        if slot is None:
            slot = {"captured": None, "handles": [], "owner_id": id(base_lm)}
            for idx in self.layer_indices:
                slot["handles"].append(layers[idx].register_forward_hook(_MidLayerCaptureHook(idx, slot)))
            registry[self.layer_indices] = slot

        self._slot = slot
        self._prev_captured = slot["captured"]
        slot["captured"] = self.captured
        return self.captured

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._slot is not None:
            self._slot["captured"] = self._prev_captured
            self._slot = None
            self._prev_captured = None


def capture_mid_layer_hidden_states(
    language_model: nn.Module,
    layer_indices: tuple[int, ...] = INNERZOOM_TAP_LAYERS,
) -> _MidLayerCaptureContext:
    """Capture hidden states from tapped mid-layers (e.g. L10/L14/L18) via lightweight hooks."""
    return _MidLayerCaptureContext(language_model, layer_indices=layer_indices)


class InnerZoomPointerHead(PointerAttentionHead):
    """Stage A v11 InnerZoom mid-layer cross-layer cue bridging pointer head.

    Taps full_attention layers L10, L14, L18 of LFM3-VL-2B with low-rank (r=128)
    spatial attention + gated evidence fusion into <ACT> and residual pointer logits.
    All new gates (`iz_gamma_h`, `iz_alpha_l`) are zero-initialized so warm-starting
    from v10_grpo has exact 0.0 logit diff at step 0.
    """

    def __init__(
        self,
        d_model: int,
        pointer_dim: int,
        subpatch_hidden: int,
        present_hidden: int = 0,
        num_heads: int = 1,
        tap_layers: tuple[int, ...] = INNERZOOM_TAP_LAYERS,
        rank: int = 128,
        fuse_hidden: int = 64,
        gamma_init: float = 0.0,
        use_subpatch_offset: int = 0,
        subpatch_offset_hidden: int = 128,
        subpatch_offset_uncertainty: int = 0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            pointer_dim=pointer_dim,
            subpatch_hidden=subpatch_hidden,
            present_hidden=present_hidden,
            num_heads=num_heads,
            use_subpatch_offset=use_subpatch_offset,
            subpatch_offset_hidden=subpatch_offset_hidden,
            subpatch_offset_uncertainty=subpatch_offset_uncertainty,
        )
        self.tap_layers = tuple(int(l) for l in tap_layers)
        self.iz_rank = int(rank)
        self.iz_fuse_hidden = int(fuse_hidden)
        self.iz_scale = 1.0 / math.sqrt(float(self.iz_rank))
        n_taps = len(self.tap_layers)
        self.iz_q_projs = nn.ModuleList([nn.Linear(d_model, self.iz_rank, bias=False) for _ in range(n_taps)])
        self.iz_k_projs = nn.ModuleList([nn.Linear(d_model, self.iz_rank, bias=False) for _ in range(n_taps)])
        self.iz_fuse_mlp = nn.Sequential(
            nn.Linear(d_model * n_taps, self.iz_fuse_hidden),
            nn.SiLU(),
            nn.Linear(self.iz_fuse_hidden, d_model),
        )
        # P0-7 fix: default gamma_init=0.0 preserves exact step-0 warm-start parity while
        # iz_gamma_h still receives non-zero step-0 gradient and unlocks iz_fuse_mlp by step 1.
        self.iz_gamma_h = nn.Parameter(torch.full((1,), float(gamma_init), dtype=torch.float32))
        self.iz_alpha_l = nn.Parameter(torch.zeros(n_taps, dtype=torch.float32))

    def _forward_with_mid_and_subpatch_meta(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[int, torch.Tensor], torch.Tensor | None]:
        mid_logits: dict[int, torch.Tensor] = {}
        act_eff = act_hidden
        if mid_layer_states is not None:
            evidences: list[torch.Tensor] = []
            pm = patch_mask.to(device=patch_tokens.device, dtype=torch.bool) if patch_mask is not None else None
            pm_safe = None
            if pm is not None:
                row_has_any = pm.any(dim=-1, keepdim=True)
                pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            for i, l_idx in enumerate(self.tap_layers):
                m_act, m_pt = mid_layer_states[l_idx]
                mq = self.iz_q_projs[i](m_act).unsqueeze(1)  # [B, 1, r]
                mk = self.iz_k_projs[i](m_pt)  # [B, P, r]
                m_log = torch.bmm(mq, mk.transpose(1, 2)).squeeze(1) * self.iz_scale  # [B, P]
                if pm is not None and pm_safe is not None:
                    m_log_masked = m_log.masked_fill(~pm_safe, -1e9 if m_log.dtype == torch.float32 else -1e4)
                    m_attn = F.softmax(m_log_masked.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
                    m_attn = torch.where(pm, m_attn, torch.zeros_like(m_attn)).to(m_pt.dtype)
                    mid_logits[l_idx] = m_log_masked
                else:
                    m_attn = F.softmax(m_log.float(), dim=-1).to(m_pt.dtype)
                    mid_logits[l_idx] = m_log
                m_ev = torch.bmm(m_attn.unsqueeze(1), m_pt).squeeze(1)  # [B, D]
                evidences.append(m_ev)
            fused_ev = self.iz_fuse_mlp(torch.cat(evidences, dim=-1))  # [B, D]
            act_eff = act_hidden + self.iz_gamma_h.to(dtype=act_hidden.dtype) * fused_ev

        # Final layer pointer logits (using fused act_eff)
        if self.num_heads == 1:
            q = self.q_proj(act_eff).unsqueeze(1)
            k = self.k_proj(patch_tokens)
            logits = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale
        else:
            b, p, _ = patch_tokens.shape
            nh, hd = self.num_heads, self.head_dim
            q = self.q_proj(act_eff).view(b, nh, 1, hd)
            k = self.k_proj(patch_tokens).view(b, p, nh, hd).permute(0, 2, 3, 1)
            logits_h = torch.matmul(q, k).squeeze(2) * self.scale
            assert self.head_logits_weight is not None
            w = F.softmax(self.head_logits_weight.float(), dim=0).to(logits_h.dtype)
            logits = (logits_h * w.view(1, nh, 1)).sum(dim=1)

        if mid_logits:
            for i, l_idx in enumerate(self.tap_layers):
                logits = logits + self.iz_alpha_l[i].to(dtype=logits.dtype) * mid_logits[l_idx]

        if patch_mask is not None:
            pm = patch_mask.to(device=logits.device, dtype=torch.bool)
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            logits = logits.masked_fill(~pm_safe, -1e9 if logits.dtype == torch.float32 else -1e4)
            attn = F.softmax(logits.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
            attn = torch.where(pm, attn, torch.zeros_like(attn)).to(patch_tokens.dtype)
        else:
            attn = F.softmax(logits.float(), dim=-1).to(patch_tokens.dtype)

        attended = torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)
        sub_in = torch.cat([act_eff, attended], dim=-1)
        sub_log_sigma: torch.Tensor | None = None
        # --- v12_14 sub-patch offset head (cat5, 2026-12-23) ---
        if self.use_subpatch_offset and self.subpatch_offset_head is not None:
            _out = self.subpatch_offset_head(act_eff, attended)
            sub_xy = (_out.offset + 0.5).clamp(0.0, 1.0)  # [B, 2]
            sub_log_sigma = _out.log_sigma
        else:
            sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))
        present_logit = self.present_head(sub_in).squeeze(-1) if self.present_head is not None else None
        return logits, sub_xy, attn, present_logit, mid_logits, sub_log_sigma

    def forward_rich_with_mid(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[int, torch.Tensor]]:
        logits, sub_xy, attn, present_logit, mid_logits, _ = self._forward_with_mid_and_subpatch_meta(
            act_hidden, patch_tokens, patch_mask=patch_mask, mid_layer_states=mid_layer_states
        )
        return logits, sub_xy, attn, present_logit, mid_logits

    def forward_rich(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        logits, sub_xy, attn, present_logit, _ = self.forward_rich_with_mid(
            act_hidden, patch_tokens, patch_mask=patch_mask, mid_layer_states=mid_layer_states
        )
        return logits, sub_xy, attn, present_logit


def decode_pointer_coords_norm1000(
    pointer_logits: torch.Tensor,
    subpatch_xy: torch.Tensor,
    grid_h: int,
    grid_w: int,
    use_local_3x3: bool = False,
) -> torch.Tensor:
    """Decode unified pointer head coords [B, 2] in [0, 1000] with ZERO global center-pull.

    - use_local_3x3=False (default): argmax patch (gx, gy) + query-conditioned subpatch_xy.
    - use_local_3x3=True: softmax-weighted expectation strictly inside the 3x3 patch window
      around argmax (with query-conditioned subpatch offset applied to the center patch).
    """
    gh, gw = int(grid_h), int(grid_w)
    b = int(pointer_logits.shape[0])
    dev = pointer_logits.device
    logits_f = pointer_logits.float()
    sub_f = subpatch_xy.float().clamp(0.0, 1.0)
    top_idx = logits_f.argmax(dim=-1)  # [B]
    gy = top_idx // gw
    gx = top_idx % gw

    if not use_local_3x3:
        cx = ((gx.float() + sub_f[:, 0]) / float(gw)) * 1000.0
        cy = ((gy.float() + sub_f[:, 1]) / float(gh)) * 1000.0
        return torch.stack([cx, cy], dim=-1).clamp(0.0, 1000.0)

    # Static 3x3 window around argmax (ZERO dynamic control flow, XLA-safe).
    offs = torch.tensor(
        [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1)],
        device=dev,
        dtype=torch.long,
    )  # [9, 2] -> (dx, dy)
    nb_x_raw = gx.unsqueeze(1) + offs[:, 0].unsqueeze(0)  # [B, 9]
    nb_y_raw = gy.unsqueeze(1) + offs[:, 1].unsqueeze(0)  # [B, 9]
    valid = (nb_x_raw >= 0) & (nb_x_raw < gw) & (nb_y_raw >= 0) & (nb_y_raw < gh)
    nb_x = nb_x_raw.clamp(0, gw - 1)
    nb_y = nb_y_raw.clamp(0, gh - 1)
    nb_idx = nb_y * gw + nb_x  # [B, 9]
    nb_logits = logits_f.gather(dim=1, index=nb_idx).masked_fill(~valid, -1e9)
    nb_w = F.softmax(nb_logits, dim=-1)  # [B, 9]

    # Neighbor patch centers; for the center slot (index 4), use query-conditioned subpatch_xy.
    px = (nb_x.float() + 0.5) / float(gw)
    py = (nb_y.float() + 0.5) / float(gh)
    is_center = torch.zeros((1, 9), device=dev, dtype=torch.float32)
    is_center[0, 4] = 1.0
    sub_cx = (gx.float().unsqueeze(1) + sub_f[:, 0:1]) / float(gw)
    sub_cy = (gy.float().unsqueeze(1) + sub_f[:, 1:2]) / float(gh)
    px = px * (1.0 - is_center) + sub_cx * is_center
    py = py * (1.0 - is_center) + sub_cy * is_center
    cx = (nb_w * px).sum(dim=-1) * 1000.0
    cy = (nb_w * py).sum(dim=-1) * 1000.0
    return torch.stack([cx, cy], dim=-1).clamp(0.0, 1000.0)


def compute_uncertainty_aux_loss(
    pred: dict[str, Any],
    batch: dict[str, Any],
    grid_hw: tuple[int, int],
    image_hw: tuple[int, int],
    unc_head: Any,
    weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """F3 (cat2, 2026-12-23): v12_16 uncertainty-calibration aux loss for the live training loop.

    Builds the supervision targets the lab head's ``compute_loss`` expects and calls it:
    - ``hit_target`` [N]: 1 where the pointer argmax patch equals the GT patch (``batch["pointer_idx"]``).
    - ``err_target`` [N]: native-pixel distance from the decoded point to the GT bbox
      (``batch["target_bbox_norm1000"]``), 0 inside the box — same nearest-point geometry as
      ``compute_grpo_rewards``'s ``d_box_px``. The decoded point is recomputed here from
      ``pred["pointer_logits"]`` + ``pred["subpatch_xy"]`` via ``decode_pointer_coords_norm1000``
      because ``forward_k_packed_bundle`` does not pass ``grid_hw`` through to the head (so
      ``pred`` carries no pre-decoded coords).

    Fail-closed: raises ValueError if the required pred/batch entries are missing or shapes mismatch
    (the head's own ``compute_loss`` also validates numel equality). No-op when the v12_16 head is
    disabled — callers guard on ``use_uncertainty_cal`` before calling.
    """
    if "pointer_logits" not in pred or "subpatch_xy" not in pred:
        raise ValueError("compute_uncertainty_aux_loss requires pred['pointer_logits'] and pred['subpatch_xy']")
    if "pointer_idx" not in batch or "target_bbox_norm1000" not in batch:
        raise ValueError("compute_uncertainty_aux_loss requires batch['pointer_idx'] and batch['target_bbox_norm1000']")
    ptr_logits = pred["pointer_logits"].detach().float()
    hit_target = (ptr_logits.argmax(dim=-1).reshape(-1) == batch["pointer_idx"].long().reshape(-1)).float()
    coords = decode_pointer_coords_norm1000(
        ptr_logits, pred["subpatch_xy"].detach(), int(grid_hw[0]), int(grid_hw[1])
    ).detach().float().reshape(-1, 2)
    bx = batch["target_bbox_norm1000"].float().reshape(-1, 4)
    if int(coords.shape[0]) != int(bx.shape[0]) or int(hit_target.shape[0]) != int(bx.shape[0]):
        raise ValueError(
            f"compute_uncertainty_aux_loss shape mismatch: coords {tuple(coords.shape)}, "
            f"bbox {tuple(bx.shape)}, hit {tuple(hit_target.shape)}"
        )
    img_h_f = float(max(1, int(image_hw[0])))
    img_w_f = float(max(1, int(image_hw[1])))
    ow_oh = batch.get("orig_wh")
    if ow_oh is not None:
        ow_oh_f = ow_oh.float().reshape(-1, 2).to(device=bx.device)
        ow = ow_oh_f[:, 0].clamp_min(1.0)
        oh = ow_oh_f[:, 1].clamp_min(1.0)
        # R2-P0-3 fix: convert letterboxed norm1000 offsets via effective canvas scale (prevents 2.03x UW y-undercount!).
        lb_scale = torch.minimum(img_w_f / ow, img_h_f / oh).clamp_min(1e-6)
        eff_w = img_w_f / lb_scale
        eff_h = img_h_f / lb_scale
    else:
        eff_w = torch.full_like(bx[:, 0], img_w_f)
        eff_h = torch.full_like(bx[:, 0], img_h_f)
    px, py = coords[:, 0], coords[:, 1]
    inside = (px >= bx[:, 0]) & (px <= bx[:, 2]) & (py >= bx[:, 1]) & (py <= bx[:, 3])
    nx = torch.minimum(torch.maximum(px, bx[:, 0]), bx[:, 2])
    ny = torch.minimum(torch.maximum(py, bx[:, 1]), bx[:, 3])
    dx_px = (px - nx) * (eff_w / 1000.0)
    dy_px = (py - ny) * (eff_h / 1000.0)
    err_px = torch.sqrt(dx_px * dx_px + dy_px * dy_px + 1e-8) * (~inside).to(torch.float32)

    # R2-P0-3 fix: mask out absent/hard-negative rows (present_target == 0) so dummy (0,0) labels never poison unc_head!
    sw_raw = batch.get("sample_weight")
    eff_sw = (
        sw_raw.float().reshape(-1).to(device=bx.device)
        if sw_raw is not None
        else torch.ones_like(hit_target)
    )
    present_t = batch.get("present_target")
    if present_t is not None:
        present_mask = (present_t.float().reshape(-1).to(device=bx.device) > 0.5).to(torch.float32)
        eff_sw = eff_sw * present_mask

    total, parts = unc_head.compute_loss(
        pred, hit_target, err_px, sample_weight=eff_sw
    )
    return float(weight) * total, {f"unc_{k}": v for k, v in parts.items()}


def build_2d_bbox_gaussian_target(
    target_point_norm1000: torch.Tensor,
    target_bbox_norm1000: torch.Tensor | None,
    grid_h: int,
    grid_w: int,
    sigma_patches: float = 1.0,
    bbox_boost: float = 0.5,
) -> torch.Tensor:
    """Build normalized 2D Gaussian + optional bbox-overlap soft patch target [B, grid_h * grid_w]."""
    b = int(target_point_norm1000.shape[0])
    dev = target_point_norm1000.device
    gh, gw = int(grid_h), int(grid_w)
    ys = torch.arange(gh, device=dev, dtype=torch.float32) + 0.5
    xs = torch.arange(gw, device=dev, dtype=torch.float32) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # [gh, gw]
    gx_flat = gx.reshape(1, gh * gw)
    gy_flat = gy.reshape(1, gh * gw)

    tx = (target_point_norm1000[:, 0].float().clamp(0.0, 1000.0) / 1000.0) * float(gw)
    ty = (target_point_norm1000[:, 1].float().clamp(0.0, 1000.0) / 1000.0) * float(gh)
    dist2 = (gx_flat - tx.unsqueeze(1)).pow(2) + (gy_flat - ty.unsqueeze(1)).pow(2)
    sig = max(float(sigma_patches), 1e-3)
    gauss = torch.exp(-0.5 * dist2 / (sig * sig))
    gauss = gauss / gauss.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    if target_bbox_norm1000 is not None and float(bbox_boost) > 0.0:
        bx0 = (target_bbox_norm1000[:, 0].float().clamp(0.0, 1000.0) / 1000.0) * float(gw)
        by0 = (target_bbox_norm1000[:, 1].float().clamp(0.0, 1000.0) / 1000.0) * float(gh)
        bx1 = (target_bbox_norm1000[:, 2].float().clamp(0.0, 1000.0) / 1000.0) * float(gw)
        by1 = (target_bbox_norm1000[:, 3].float().clamp(0.0, 1000.0) / 1000.0) * float(gh)
        # Soft cell overlap in patch coordinates (differentiable-free, static-shape).
        ov_w = (torch.minimum(gx_flat + 0.5, bx1.unsqueeze(1)) - torch.maximum(gx_flat - 0.5, bx0.unsqueeze(1))).clamp_min(0.0)
        ov_h = (torch.minimum(gy_flat + 0.5, by1.unsqueeze(1)) - torch.maximum(gy_flat - 0.5, by0.unsqueeze(1))).clamp_min(0.0)
        ov = ov_w * ov_h
        ov_sum = ov.sum(dim=-1, keepdim=True)
        has_box = (ov_sum > 1e-6).to(torch.float32)
        ov_dist = ov / ov_sum.clamp_min(1e-6)
        alpha = float(max(0.0, min(1.0, bbox_boost)))
        blended = (1.0 - alpha * has_box) * gauss + (alpha * has_box) * ov_dist
        return (blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-8)).reshape(b, gh * gw)
    return gauss.reshape(b, gh * gw)


def build_patch_centers_and_step(
    grid_h: int,
    grid_w: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static normalized [M, 2] patch centers (x, y in [0, 1]) and [2] patch step (1/W, 1/H)."""
    gh, gw = int(grid_h), int(grid_w)
    ys = (torch.arange(gh, device=device, dtype=dtype) + 0.5) / float(gh)
    xs = (torch.arange(gw, device=device, dtype=dtype) + 0.5) / float(gw)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    centers = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [M, 2]
    step = torch.tensor([1.0 / float(gw), 1.0 / float(gh)], device=device, dtype=dtype)  # [2]
    return centers, step



class ExecutionerActionHeads(nn.Module):
    """Unified tool-less single-pass action heads for <ACT> (and optional <ACT_2>)."""

    def __init__(self, cfg: ExecutionerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.innerzoom_enabled = bool(int(getattr(cfg, "innerzoom_enabled", 0)) > 0)
        if self.innerzoom_enabled:
            self.pointer: PointerAttentionHead = InnerZoomPointerHead(
                cfg.d_model,
                cfg.pointer_dim,
                cfg.subpatch_hidden,
                present_hidden=int(getattr(cfg, "present_hidden", 0)),
                num_heads=int(getattr(cfg, "pointer_num_heads", 1)),
                tap_layers=INNERZOOM_TAP_LAYERS,
                rank=int(getattr(cfg, "innerzoom_rank", 128)),
                fuse_hidden=int(getattr(cfg, "innerzoom_fuse_hidden", 64)),
                gamma_init=float(getattr(cfg, "innerzoom_gamma_init", 0.0)),
                use_subpatch_offset=int(getattr(cfg, "use_subpatch_offset", 0)),
                subpatch_offset_hidden=int(getattr(cfg, "subpatch_offset_hidden", 128)),
                subpatch_offset_uncertainty=int(getattr(cfg, "subpatch_offset_uncertainty", 0)),
            )
        else:
            self.pointer = PointerAttentionHead(
                cfg.d_model,
                cfg.pointer_dim,
                cfg.subpatch_hidden,
                present_hidden=int(getattr(cfg, "present_hidden", 0)),
                num_heads=int(getattr(cfg, "pointer_num_heads", 1)),
                use_subpatch_offset=int(getattr(cfg, "use_subpatch_offset", 0)),
                subpatch_offset_hidden=int(getattr(cfg, "subpatch_offset_hidden", 128)),
                subpatch_offset_uncertainty=int(getattr(cfg, "subpatch_offset_uncertainty", 0)),
            )
        self.mouse_delta = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.subpatch_hidden),
            nn.SiLU(),
            nn.Linear(cfg.subpatch_hidden, 2),
        )
        self.hid_bitmask = nn.Linear(cfg.d_model, cfg.num_hid_bits)
        self.type_slot = nn.Linear(cfg.d_model, cfg.num_type_slots)
        self.state_transition = nn.Linear(cfg.d_model, cfg.num_transitions)
        # --- v12_16 uncertainty calibration head (cat5, 2026-12-23) ---
        self.use_uncertainty_cal = bool(int(getattr(cfg, "use_uncertainty_cal", 0)) > 0)
        if self.use_uncertainty_cal:
            _q_dim = int(getattr(cfg, "uncertainty_query_dim", 0))
            if _q_dim == -1:
                _q_dim = cfg.d_model  # full query branch
            elif _q_dim < 0:
                _q_dim = 0  # pointer features only
            self.uncertainty_head = UncertaintyCalibrationHead(
                query_dim=_q_dim,
                hidden_dim=int(getattr(cfg, "uncertainty_hidden_dim", 32)),
                query_proj_dim=int(getattr(cfg, "uncertainty_query_proj_dim", 8)),
                zero_grad_isolation=bool(int(getattr(cfg, "uncertainty_zero_grad_isolation", 1)) > 0),
            )
        else:
            self.uncertainty_head = None

    def forward(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        patch_centers_norm: torch.Tensor | None = None,
        patch_step_norm: torch.Tensor | None = None,
        grid_hw: tuple[int, int] | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        mid_logits: dict[int, torch.Tensor] = {}
        sub_log_sigma: torch.Tensor | None = None
        if isinstance(self.pointer, InnerZoomPointerHead):
            ptr_logits, sub_xy, ptr_attn, present_logit, mid_logits, sub_log_sigma = (
                self.pointer._forward_with_mid_and_subpatch_meta(
                    act_hidden, patch_tokens, patch_mask=patch_mask, mid_layer_states=mid_layer_states
                )
            )
        else:
            ptr_logits, sub_xy, ptr_attn, present_logit, sub_log_sigma = (
                self.pointer._forward_with_subpatch_meta(act_hidden, patch_tokens, patch_mask)
            )
        out: dict[str, Any] = {
            "pointer_logits": ptr_logits,          # [B, P]
            "pointer_attn": ptr_attn,              # [B, P]
            "subpatch_xy": sub_xy,                 # [B, 2] in [0, 1]
            "mouse_delta": self.mouse_delta(act_hidden),           # [B, 2]
            "hid_logits": self.hid_bitmask(act_hidden),            # [B, 16]
            "type_slot_logits": self.type_slot(act_hidden),        # [B, 9]
            "transition_logits": self.state_transition(act_hidden),# [B, 6]
        }
        if sub_log_sigma is not None:
            out["subpatch_log_sigma"] = sub_log_sigma
        if mid_logits:
            out["innerzoom_mid_logits"] = mid_logits
        if present_logit is not None:
            out["present_logit"] = present_logit
            out["pointer_peak_conf"] = ptr_attn.float().max(dim=-1).values
        if grid_hw is not None:
            out["unified_coords_norm1000"] = decode_pointer_coords_norm1000(
                ptr_logits, sub_xy, grid_hw[0], grid_hw[1], use_local_3x3=False
            )
            out["unified_local3x3_coords_norm1000"] = decode_pointer_coords_norm1000(
                ptr_logits, sub_xy, grid_hw[0], grid_hw[1], use_local_3x3=True
            )
        # --- v12_16 uncertainty calibration head (cat5, 2026-12-23) ---
        if self.use_uncertainty_cal and self.uncertainty_head is not None:
            _unc_out = self.uncertainty_head(
                ptr_logits,
                query_state=act_hidden if self.uncertainty_head.query_dim > 0 else None,
                patch_mask=patch_mask,
            )
            out["p_hit"] = _unc_out["p_hit"]              # [B] in [0, 1]
            out["p_hit_logit"] = _unc_out["p_hit_logit"]  # [B] raw logit
            out["log_expected_err"] = _unc_out["log_expected_err"]  # [B]
            out["uncertainty_features"] = _unc_out["features"]  # [B, 4]
        return out


class MiniTransformerBlock(nn.Module):
    """Minimal pre-norm GQA block for standalone mock LFM3 backbone dry-runs."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, d_model, bias=False)
        self.w3 = nn.Linear(d_model, ffn_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        rep = self.n_heads // self.n_kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.o_proj(attn_out)
        h2 = self.norm2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x


class HelixExecutionerModel(nn.Module):
    """Executioner model combining vision patch tokens, motor history, <ACT>, and <ACT_2>."""

    def __init__(self, cfg: ExecutionerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.text_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.vision_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.motor_hist_enc = MotorHistoryEncoder(cfg.motor_hist_dim, cfg.d_model)
        self.act_tokens = nn.Parameter(torch.randn(1, cfg.chunk_k, cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList([
            MiniTransformerBlock(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.ffn_dim)
            for _ in range(cfg.n_layers)
        ])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.head_step1 = ExecutionerActionHeads(cfg)
        self.head_step2 = ExecutionerActionHeads(cfg) if cfg.chunk_k >= 2 else None

    def forward(
        self,
        patch_embs: torch.Tensor,     # [B, P, D] cached+dirty vision tokens
        prompt_ids: torch.Tensor,     # [B, T] compact goal/checklist/log token ids
        motor_hist: torch.Tensor,     # [B, motor_hist_dim]
        patch_mask: torch.Tensor | None = None,  # [B, P] bool valid patch mask
    ) -> dict[str, dict[str, torch.Tensor]]:
        b = patch_embs.shape[0]
        p = patch_embs.shape[1]
        v_tok = self.vision_proj(patch_embs)
        t_tok = self.text_embed(prompt_ids)
        m_tok = self.motor_hist_enc(motor_hist)
        a_tok = self.act_tokens.expand(b, -1, -1)

        # Sequence layout: [vision_patches (P), prompt/checklist (T), motor_hist (1), <ACT> (<ACT_2>)]
        x = torch.cat([v_tok, t_tok, m_tok, a_tok], dim=1)
        use_iz1 = isinstance(getattr(self.head_step1, "pointer", None), InnerZoomPointerHead)
        use_iz2 = self.head_step2 is not None and isinstance(getattr(self.head_step2, "pointer", None), InnerZoomPointerHead)
        needed_taps: set[int] = set()
        if use_iz1:
            needed_taps.update(int(l) for l in self.head_step1.pointer.tap_layers)
        if use_iz2 and self.head_step2 is not None:
            needed_taps.update(int(l) for l in self.head_step2.pointer.tap_layers)
        n_blocks = len(self.blocks)
        block_outputs: list[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x)
            if needed_taps:
                block_outputs.append(x)
        x = self.final_norm(x)

        patch_out = x[:, :p, :]
        act1_out = x[:, -self.cfg.chunk_k, :]
        mid_states_1: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
        if use_iz1 and n_blocks > 0:
            mid_states_1 = {}
            for l_idx in self.head_step1.pointer.tap_layers:
                mapped_idx = min(max(int(l_idx), 0), n_blocks - 1)
                h_mid = block_outputs[mapped_idx]
                mid_states_1[int(l_idx)] = (h_mid[:, -self.cfg.chunk_k, :], h_mid[:, :p, :])
        out: dict[str, dict[str, torch.Tensor]] = {
            "step1": self.head_step1(act1_out, patch_out, patch_mask, mid_layer_states=mid_states_1),
        }
        if self.head_step2 is not None and self.cfg.chunk_k >= 2:
            act2_out = x[:, -1, :]
            mid_states_2: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None
            if use_iz2 and n_blocks > 0:
                mid_states_2 = {}
                for l_idx in self.head_step2.pointer.tap_layers:
                    mapped_idx = min(max(int(l_idx), 0), n_blocks - 1)
                    h_mid = block_outputs[mapped_idx]
                    mid_states_2[int(l_idx)] = (h_mid[:, -1, :], h_mid[:, :p, :])
            out["step2"] = self.head_step2(act2_out, patch_out, patch_mask, mid_layer_states=mid_states_2)
        return out


class SimpleLoRALinear(nn.Module):
    """Lightweight pure-PyTorch LoRA wrapper for mock backbones and parity testing."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0) -> None:
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(self.r, 1)
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_A = nn.Parameter(
            torch.randn(self.r, base.in_features, dtype=base.weight.dtype, device=base.weight.device)
            * (1.0 / math.sqrt(base.in_features))
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.r, dtype=base.weight.dtype, device=base.weight.device)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta

    def merged_linear(self) -> nn.Linear:
        """Return a fresh nn.Linear with LoRA delta folded into weight."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
            merged.weight.copy_((self.base.weight.float() + delta_w).to(self.base.weight.dtype))
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def apply_simple_lora(
    module: nn.Module,
    target_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"),
    r: int = 32,
    alpha: float = 64.0,
) -> int:
    """Wrap matching nn.Linear submodules with SimpleLoRALinear. Returns wrapped count."""
    wrapped = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child_name in target_names:
            setattr(module, child_name, SimpleLoRALinear(child, r=r, alpha=alpha))
            wrapped += 1
        elif not isinstance(child, SimpleLoRALinear):
            wrapped += apply_simple_lora(child, target_names=target_names, r=r, alpha=alpha)
    return wrapped


def merge_simple_lora(module: nn.Module) -> int:
    """Merge all SimpleLoRALinear layers in-place back into plain nn.Linear."""
    merged = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, SimpleLoRALinear):
            setattr(module, child_name, child.merged_linear())
            merged += 1
        else:
            merged += merge_simple_lora(child)
    return merged


def _xla_mark_step(device_type: str) -> None:
    if device_type == "xla":
        import torch_xla.core.xla_model as xm  # type: ignore
        xm.mark_step()


def _xla_wait_device_ops(device_type: str) -> None:
    if device_type == "xla":
        import torch_xla.core.xla_model as xm  # type: ignore
        xm.wait_device_ops()
    elif device_type == "cuda":
        torch.cuda.synchronize()


def install_xla_static_placeholder_bypass(inner_vl_model: nn.Module, image_token_id: int, video_token_id: int | None = None) -> None:
    """Bypass device-scalar torch_compilable_check in modeling_lfm3_vl.py:645 for static XLA runs.

    Upstream modeling_lfm3_vl.py notes:
      - line 451: get_vision_frame_shapes(grid_thw) calls .tolist() -> keep image_grid_thw on CPU!
      - line 617: get_image_features computes split_sizes with .tolist() -> keep image_grid_thw on CPU!
      - line 645: torch_compilable_check(n_image_tokens * D == image_features.numel()) triggers
        a host sync on XLA; static Stage A validates exact 208 tokens per image host-side before forward.
    """
    def _static_placeholder_mask(
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        img_mask = (input_ids == image_token_id).unsqueeze(-1).to(inputs_embeds.device)
        if video_token_id is not None:
            vid_mask = (input_ids == video_token_id).unsqueeze(-1).to(inputs_embeds.device)
        else:
            vid_mask = torch.zeros_like(img_mask)
        return img_mask, vid_mask

    setattr(inner_vl_model, "get_placeholder_mask", _static_placeholder_mask)


def precompute_static_vision_kwargs(
    batch_size: int,
    raw_grid_h: int = 26,
    raw_grid_w: int = 32,
    merge_size: int = 2,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Precompute static LFM3-VL vision rotary/attention kwargs on target device.

    Matches transformers.vision_utils.get_vision_position_ids / get_vision_cu_seqlens
    verbatim for static image grids (t=1, h=raw_grid_h, w=raw_grid_w), avoiding the
    CPU-vs-accelerator cross-device crash when image_grid_thw stays on CPU for .tolist().
    Passed to Lfm3VlModel.get_image_features via @accepts_precomputed_kwargs(modality="image").
    """
    h, w, m = int(raw_grid_h), int(raw_grid_w), int(merge_size)
    if h % m != 0 or w % m != 0:
        raise ValueError(f"grid {h}x{w} must be divisible by merge_size={m}")
    hpos_ids, wpos_ids = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.long),
        torch.arange(w, device=device, dtype=torch.long),
        indexing="ij",
    )
    block_shape = (h // m, m, w // m, m)
    hpos_flat = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
    wpos_flat = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
    single_pos = torch.stack([hpos_flat, wpos_flat], dim=-1)  # (h*w, 2)
    pos_ids = single_pos.repeat(batch_size, 1).contiguous()  # (B*h*w, 2)

    raw_per_img = h * w
    cu_seqlens = torch.arange(
        0, (batch_size + 1) * raw_per_img, step=raw_per_img, device=device, dtype=torch.int32
    )
    return {
        "image_position_ids": pos_ids,
        "image_cu_seqlens": cu_seqlens,
        "image_max_seqlen": int(raw_per_img),
    }


def extract_post_llm_patch_and_last_hidden(
    last_hidden: torch.Tensor,
    last_token_idx: torch.Tensor,
    image_token_mask: torch.Tensor | None = None,
    num_patches: int = 208,
    image_start_idx: int = 2,
    image_patch_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract POST-LLM contextualized visual patches and final NON-PAD token hidden state.

    Strictly static-shape (NO masked_select!) for TPU XLA graph stability:
      - act_hidden: gathered at explicit last_token_idx ([B]) -> [B, D]
      - patch_tokens: gathered via precomputed image_patch_indices ([B, P]) OR static slice
        last_hidden[:, image_start_idx : image_start_idx + num_patches, :] -> [B, P, D].
    """
    b, s, d = last_hidden.shape
    idx = last_token_idx.to(device=last_hidden.device, dtype=torch.long).view(b, 1, 1).expand(b, 1, d)
    act_hidden = last_hidden.gather(dim=1, index=idx).squeeze(1)  # [B, D]
    if image_patch_indices is not None:
        pidx = image_patch_indices.to(device=last_hidden.device, dtype=torch.long).unsqueeze(-1).expand(b, num_patches, d)
        patch_tokens = last_hidden.gather(dim=1, index=pidx)
    else:
        patch_tokens = last_hidden[:, image_start_idx : image_start_idx + num_patches, :]
    return patch_tokens, act_hidden



def compute_executioner_loss(
    preds: dict[str, dict[str, torch.Tensor]],
    targets: dict[str, torch.Tensor],
    chunk_aux_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Multi-head Executioner loss returning pure device tensors (NO .item() calls!)."""

    def _head_loss(pred: dict[str, torch.Tensor], suffix: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        l_ptr = F.cross_entropy(pred["pointer_logits"].float(), targets[f"pointer_idx{suffix}"])
        l_sub = F.smooth_l1_loss(pred["subpatch_xy"].float(), targets[f"subpatch_xy{suffix}"].float())
        l_md = F.smooth_l1_loss(pred["mouse_delta"].float(), targets[f"mouse_delta{suffix}"].float())
        l_hid = F.binary_cross_entropy_with_logits(pred["hid_logits"].float(), targets[f"hid_bits{suffix}"].float())
        l_slot = F.cross_entropy(pred["type_slot_logits"].float(), targets[f"type_slot{suffix}"])
        l_tr = F.cross_entropy(pred["transition_logits"].float(), targets[f"transition{suffix}"])
        total = 1.5 * l_ptr + 1.0 * l_sub + 0.8 * l_md + 1.0 * l_hid + 1.0 * l_slot + 1.2 * l_tr
        return total, {
            f"ptr{suffix}": l_ptr,
            f"sub{suffix}": l_sub,
            f"md{suffix}": l_md,
            f"hid{suffix}": l_hid,
            f"slot{suffix}": l_slot,
            f"tr{suffix}": l_tr,
        }

    total, parts = _head_loss(preds["step1"], "")
    if "step2" in preds and "pointer_idx_2" in targets:
        l2, p2 = _head_loss(preds["step2"], "_2")
        total = total + chunk_aux_weight * l2
        parts.update(p2)
    parts["total"] = total
    return total, parts


def compute_stage_a_grounding_loss(
    pred: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    grid_h: int = 13,
    grid_w: int = 16,
    sample_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Stage A grounding loss: pointer CE + Gaussian heatmap KL + subpatch L1 + bbox IoU aux.

    Pure device tensors only (ZERO .item() / .cpu() / .numpy() calls!).
    """
    logits = pred["pointer_logits"].float()  # [B, P]
    sub_xy = pred["subpatch_xy"].float()  # [B, 2] in [0, 1]
    ptr_idx = targets["pointer_idx"]  # [B]
    hm = targets["gaussian_heatmap"].float()  # [B, P]
    sub_tgt = targets["subpatch_xy"].float()  # [B, 2]
    bbox_tgt = targets["target_bbox_norm1000"].float()  # [B, 4] in [0, 1000]

    per_ce = F.cross_entropy(logits, ptr_idx, reduction="none")
    log_probs = F.log_softmax(logits, dim=-1)
    per_kl = F.kl_div(log_probs, hm.clamp_min(1e-8), reduction="none").sum(dim=-1)
    per_sub = F.l1_loss(sub_xy, sub_tgt, reduction="none").mean(dim=-1)

    # Differentiable expected (cx, cy) on the patch grid for bbox/point IoU aux
    probs = log_probs.exp()
    ys = (torch.arange(grid_h, device=logits.device, dtype=torch.float32) + 0.5) / float(grid_h) * 1000.0
    xs = (torch.arange(grid_w, device=logits.device, dtype=torch.float32) + 0.5) / float(grid_w) * 1000.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    flat_x = xx.reshape(1, -1)
    flat_y = yy.reshape(1, -1)
    pred_cx = (probs * flat_x).sum(dim=-1)
    pred_cy = (probs * flat_y).sum(dim=-1)

    # Predicted half-box sized to 1 merged patch around (pred_cx, pred_cy)
    half_w = 500.0 / float(grid_w)
    half_h = 500.0 / float(grid_h)
    px0 = pred_cx - half_w
    py0 = pred_cy - half_h
    px1 = pred_cx + half_w
    py1 = pred_cy + half_h

    tx0 = bbox_tgt[:, 0]
    ty0 = bbox_tgt[:, 1]
    tx1 = bbox_tgt[:, 2]
    ty1 = bbox_tgt[:, 3]
    ix0 = torch.maximum(px0, tx0)
    iy0 = torch.maximum(py0, ty0)
    ix1 = torch.minimum(px1, tx1)
    iy1 = torch.minimum(py1, ty1)
    inter = (ix1 - ix0).clamp_min(0.0) * (iy1 - iy0).clamp_min(0.0)
    area_p = ((px1 - px0).clamp_min(0.0) * (py1 - py0).clamp_min(0.0))
    area_t = ((tx1 - tx0).clamp_min(0.0) * (ty1 - ty0).clamp_min(0.0))
    union = (area_p + area_t - inter).clamp_min(1e-6)
    iou = inter / union
    # Combine IoU aux with normalized center L1 so point-only UGround rows remain well-conditioned
    tcx = 0.5 * (tx0 + tx1)
    tcy = 0.5 * (ty0 + ty1)
    center_l1 = (torch.abs(pred_cx - tcx) + torch.abs(pred_cy - tcy)) / 1000.0
    per_iou_aux = (1.0 - iou) + center_l1

    if sample_weight is not None:
        w = sample_weight.float()
        denom = w.sum().clamp_min(1.0)
        l_ce = (per_ce * w).sum() / denom
        l_kl = (per_kl * w).sum() / denom
        l_sub = (per_sub * w).sum() / denom
        l_iou = (per_iou_aux * w).sum() / denom
    else:
        l_ce = per_ce.mean()
        l_kl = per_kl.mean()
        l_sub = per_sub.mean()
        l_iou = per_iou_aux.mean()

    total = 1.0 * l_ce + 1.0 * l_kl + 0.5 * l_sub + 0.5 * l_iou
    return total, {
        "ptr_ce": l_ce,
        "hm_kl": l_kl,
        "sub_l1": l_sub,
        "iou_aux": l_iou,
        "total": total,
    }


def train_step(
    model: HelixExecutionerModel,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    use_bf16: bool = True,
    chunk_aux_weight: float = 0.5,
    mode: str = "executioner",
    grad_accum_steps: int = 1,
    zero_grad_before: bool = True,
    do_opt_step: bool = True,
    grid_h: int = 13,
    grid_w: int = 16,
) -> dict[str, torch.Tensor]:
    """Single micro-step (with optional grad accumulation) and ZERO host-sync calls."""
    if zero_grad_before:
        optimizer.zero_grad(set_to_none=True)
    device_type = batch["patch_embs"].device.type
    amp_enabled = use_bf16 and device_type in ("cuda", "cpu")
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp_enabled):
        preds = model(
            patch_embs=batch["patch_embs"],
            prompt_ids=batch["prompt_ids"],
            motor_hist=batch["motor_hist"],
            patch_mask=batch.get("patch_mask"),
        )
        if mode == "stage_a":
            loss, metrics = compute_stage_a_grounding_loss(
                preds["step1"],
                batch,
                grid_h=grid_h,
                grid_w=grid_w,
                sample_weight=batch.get("sample_weight"),
            )
        else:
            loss, metrics = compute_executioner_loss(preds, batch, chunk_aux_weight=chunk_aux_weight)
        scaled_loss = loss / float(max(grad_accum_steps, 1))
    scaled_loss.backward()
    if do_opt_step:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    # Return detached device tensors ONLY; caller logs periodically outside hot step
    return {k: v.detach() for k, v in metrics.items()}


def enforce_mfu_gate(requested_gate: float) -> float:
    """Strictly reject NaN/inf or any attempt to lower the MFU gate below STRICT_MFU_FLOOR."""
    if not math.isfinite(requested_gate):
        raise ValueError(f"MFU gate must be finite, got {requested_gate!r}")
    if requested_gate < STRICT_MFU_FLOOR:
        raise ValueError(
            f"MFU gate {requested_gate:.3f} is below STRICT_MFU_FLOOR={STRICT_MFU_FLOOR:.3f}; "
            "lowering the preflight MFU gate is forbidden."
        )
    return requested_gate


def assert_mfu_meets_gate(mfu: float, gate: float, detail: str = "") -> None:
    """Reject non-finite (NaN/inf) or sub-floor achieved MFU."""
    if not math.isfinite(mfu) or mfu < gate:
        raise RuntimeError(
            f"MFU preflight FAILED: achieved {mfu!r} < strict gate {gate:.3f} {detail}".strip()
        )


def estimate_step_flops(cfg: ExecutionerConfig, batch_size: int, seq_len: int) -> float:
    """Standard 6 * N * tokens approximation for full-parameter mock backbone FLOPs."""
    return 6.0 * float(cfg.approx_model_params) * float(batch_size * seq_len)


def estimate_lfm3_stage_a_flops(
    batch_size: int,
    seq_len: int,
    raw_patches_per_img: int = 832,
    merged_patches_per_img: int = 208,
    n_trainable_lora_and_heads: int = 0,
    include_vision_lora: bool = False,
    include_projector_lora: bool = True,
) -> dict[str, float]:
    """Honest dense FLOPs accounting for frozen-vision + LoRA-LLM + projector + action heads.

    - Frozen vision tower: fwd only (2 * N_vis * B * N_raw) unless include_vision_lora (6 * N_vis).
    - Projector: 4 * N_proj * B * N_merged when LoRA active (fwd + dX), else 2 * N_proj.
    - Frozen LLM non-embedding backbone: 4 * N_llm_non_emb * B * S (fwd + dX; no dW for frozen weights).
    - Trainable LoRA + heads: 6 * N_trainable * B * S (upper bound for LoRA weights + small head ops).
    """
    n_vis = float(LFM3_VL_2B_PARAM_BREAKDOWN["n_vis_non_emb"])
    n_proj = float(LFM3_VL_2B_PARAM_BREAKDOWN["n_proj_non_emb"])
    n_llm = float(LFM3_VL_2B_PARAM_BREAKDOWN["n_llm_non_emb"])
    vis_mult = 6.0 if include_vision_lora else 2.0
    proj_mult = 4.0 if include_projector_lora else 2.0
    vis_flops = vis_mult * n_vis * float(batch_size * raw_patches_per_img)
    proj_flops = proj_mult * n_proj * float(batch_size * merged_patches_per_img)
    llm_flops = 4.0 * n_llm * float(batch_size * seq_len)
    lora_flops = 6.0 * float(max(n_trainable_lora_and_heads, 0)) * float(batch_size * seq_len)
    total = vis_flops + proj_flops + llm_flops + lora_flops
    return {
        "vis_flops": vis_flops,
        "proj_flops": proj_flops,
        "llm_flops": llm_flops,
        "lora_and_heads_flops": lora_flops,
        "total_flops": total,
    }


def build_c_compatible_head_config(cfg: ExecutionerConfig) -> dict[str, int]:
    """Return integer-only head_config.json fields compatible with runtime/action_heads.c.

    runtime/action_heads.c parses uint64 keys sequentially and breaks early on float
    values like `"dropout": 0.0`. Emitting only the exact integer fields ensures clean
    parsing in both C and Python (ExecutionerConfig defaults dropout=0.0).
    """
    out = {
        "d_model": int(cfg.d_model),
        "pointer_dim": int(cfg.pointer_dim),
        "subpatch_hidden": int(cfg.subpatch_hidden),
        "motor_hist_dim": int(cfg.motor_hist_dim),
        "num_hid_bits": int(cfg.num_hid_bits),
        "num_type_slots": int(cfg.num_type_slots),
        "num_transitions": int(cfg.num_transitions),
        "num_patches_total": int(cfg.num_patches_total),
        "chunk_k": int(cfg.chunk_k),
    }
    if int(getattr(cfg, "patch_ptr_dim", 0)) > 0:
        out["patch_ptr_dim"] = int(cfg.patch_ptr_dim)
    if int(getattr(cfg, "present_hidden", 0)) > 0:
        out["present_hidden"] = int(cfg.present_hidden)
    if int(getattr(cfg, "pointer_num_heads", 1)) > 1:
        out["pointer_num_heads"] = int(cfg.pointer_num_heads)
    s1_h = int(getattr(cfg, "stage1_h", 512))
    s1_w = int(getattr(cfg, "stage1_w", 896))
    if s1_h > 0 and s1_w > 0:
        out["stage1_h"] = s1_h
        out["stage1_w"] = s1_w
    if int(getattr(cfg, "innerzoom_enabled", 0)) > 0:
        out["innerzoom_enabled"] = 1
        out["innerzoom_rank"] = int(getattr(cfg, "innerzoom_rank", 128))
        out["innerzoom_fuse_hidden"] = int(getattr(cfg, "innerzoom_fuse_hidden", 64))
    # P0-8 fix: persist all 7 integer v12 precision/uncertainty head flags so strict export+reload never crashes!
    if int(getattr(cfg, "use_subpatch_offset", 0)) > 0:
        out["use_subpatch_offset"] = 1
        out["subpatch_offset_hidden"] = int(getattr(cfg, "subpatch_offset_hidden", 128))
        out["subpatch_offset_uncertainty"] = int(getattr(cfg, "subpatch_offset_uncertainty", 0))
    if int(getattr(cfg, "use_uncertainty_cal", 0)) > 0:
        out["use_uncertainty_cal"] = 1
        out["uncertainty_hidden_dim"] = int(getattr(cfg, "uncertainty_hidden_dim", 32))
        _u_qdim = int(getattr(cfg, "uncertainty_query_dim", 0))
        if _u_qdim == -1:
            _u_qdim = int(cfg.d_model)
        elif _u_qdim < 0:
            _u_qdim = 0
        out["uncertainty_query_dim"] = _u_qdim
        out["uncertainty_query_proj_dim"] = int(getattr(cfg, "uncertainty_query_proj_dim", 8))
    return out


def load_executioner_config_from_head_config(head_cfg: dict[str, Any]) -> ExecutionerConfig:
    """Instantiate ExecutionerConfig from a persisted head_config.json dict, ignoring unknown keys cleanly."""
    valid_fields = set(ExecutionerConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in head_cfg.items() if k in valid_fields}
    filtered["pointer_num_heads"] = int(filtered.get("pointer_num_heads", 1))
    return ExecutionerConfig(**filtered)


def estimate_lfm3_stage_a_v2_flops(
    batch_images: int,
    pack_k: int,
    seq_len: int,
    raw_patches_per_img: int = 1792,
    merged_patches_per_img: int = 448,
    vision_trainable: bool = True,
    proj_trainable: bool = True,
    llm_trainable: bool = True,
    effective_queries: int | None = None,
    shared_visual_prefix: bool = False,
    prefix_len: int | None = None,
    n_full_attn_layers: int = 6,
    d_model: int = 2048,
    align_multiple: int = 1,
    n_vis_full_attn_layers: int = 6,
    d_vis: int = 1024,
    include_vision_sdpa: bool = True,
) -> dict[str, float]:
    """Honest FLOPs accounting for Stage A full-param training with K-query vision reuse.

    - vision_tower runs ONCE per unique image (batch_images), NOT batch_images * pack_k.
      Includes BOTH vision linear FLOPs AND exact 6-layer bidirectional GQA vision SDPA
      FLOPs (4 * d_vis * P_raw^2 fwd; *3 for fwd+bwd, matching FlopCounterMode to 0.000%
      rel_err — #727 fix, +1.199 TFLOPs/img at M=1008).
    - multi_modal_projector runs ONCE per unique image (batch_images).
    - Default (shared_visual_prefix=False): language_model runs on B*K sequences of length seq_len.
    - shared_visual_prefix=True (K>=2): language_model runs on B tree-packed sequences of length
      S_tree = prefix_len + K * query_len (optionally padded up to `align_multiple`), PLUS the
      quadratic SDPA attention FLOPs across the `n_full_attn_layers` full-attention layers.
    - Frozen embed_tokens and skipped 128k lm_head are strictly excluded.
    """
    n_vis = float(LFM3_VL_2B_PARAM_BREAKDOWN["n_vis_non_emb"])
    n_proj = float(LFM3_VL_2B_PARAM_BREAKDOWN["n_proj_non_emb"])
    n_llm = float(LFM3_VL_2B_PARAM_BREAKDOWN["n_llm_non_emb"])
    b_img = float(batch_images)
    b_seq = float(batch_images * pack_k)
    vis_mult = 6.0 if vision_trainable else 2.0
    proj_mult = 6.0 if proj_trainable else 2.0
    llm_mult = 6.0 if llm_trainable else 2.0
    vis_lin_flops = vis_mult * n_vis * (b_img * float(raw_patches_per_img))
    vis_sdpa_mult = 12.0 if vision_trainable else 4.0
    vis_sdpa_flops = (
        vis_sdpa_mult * float(n_vis_full_attn_layers) * b_img * (float(raw_patches_per_img) ** 2) * float(d_vis)
        if include_vision_sdpa
        else 0.0
    )
    vis_flops = vis_lin_flops + vis_sdpa_flops
    proj_flops = proj_mult * n_proj * (b_img * float(merged_patches_per_img))
    eff_q = float(b_seq if effective_queries is None else effective_queries)
    non_shared_gross_tokens = b_seq * float(seq_len)

    if shared_visual_prefix and int(pack_k) > 1:
        p_len = int(prefix_len) if prefix_len is not None else (2 + int(merged_patches_per_img) + 1)
        q_len = max(1, int(seq_len) - p_len)
        s_tree = p_len + int(pack_k) * q_len
        if int(align_multiple) > 1:
            s_tree_eff = ((s_tree + int(align_multiple) - 1) // int(align_multiple)) * int(align_multiple)
        else:
            s_tree_eff = s_tree
        s_tree_aligned_128 = ((s_tree + 127) // 128) * 128
        attn_mult = 12.0 if llm_trainable else 4.0
        eff_lin = llm_mult * n_llm * (b_img * float(s_tree_eff))
        lm_attn_flops = attn_mult * float(n_full_attn_layers) * b_img * (float(s_tree_eff) ** 2) * float(d_model)
        gross_tokens = b_img * float(s_tree_eff)
        llm_flops = eff_lin + lm_attn_flops
        q_util = eff_q / max(b_seq, 1.0)
        eff_tokens = gross_tokens * q_util
        total = vis_flops + proj_flops + llm_flops
        return {
            "vis_flops": vis_flops,
            "vis_lin_flops": vis_lin_flops,
            "vis_sdpa_flops": vis_sdpa_flops,
            "proj_flops": proj_flops,
            "llm_flops": llm_flops,
            "lm_attn_flops": lm_attn_flops,
            "total_flops": total,
            "active_tokens": eff_tokens,
            "gross_tokens": gross_tokens,
            "non_shared_gross_tokens": non_shared_gross_tokens,
            "llm_token_reduction": non_shared_gross_tokens / max(gross_tokens, 1.0),
            "s_tree": float(s_tree),
            "s_tree_eff": float(s_tree_eff),
            "s_tree_aligned_128": float(s_tree_aligned_128),
            "effective_active_tokens": eff_tokens,
            "query_utilization": q_util,
            "vision_reuse_factor": float(pack_k),
            "shared_visual_prefix": 1.0,
        }

    llm_flops = llm_mult * n_llm * (b_seq * float(seq_len))
    gross_tokens = non_shared_gross_tokens
    eff_tokens = eff_q * float(seq_len)
    total = vis_flops + proj_flops + llm_flops
    return {
        "vis_flops": vis_flops,
        "vis_lin_flops": vis_lin_flops,
        "vis_sdpa_flops": vis_sdpa_flops,
        "proj_flops": proj_flops,
        "llm_flops": llm_flops,
        "total_flops": total,
        "active_tokens": eff_tokens,
        "gross_tokens": gross_tokens,
        "effective_active_tokens": eff_tokens,
        "query_utilization": eff_tokens / max(gross_tokens, 1.0),
        "vision_reuse_factor": float(pack_k),
    }


def _classify_v2_param_kind(name: str, param: torch.Tensor) -> str:
    """Classify param into 'muon' (2D matrices), 'head_adam' (small/output heads), 'gate_adam' (InnerZoom gates), 'conv_adam' (3D/4D convs), or 'no_decay'."""
    ln = name.lower()
    # v12 P0-4 fix: route InnerZoom scalar gates (iz_gamma_h, iz_alpha_l) to dedicated
    # gate_adam (full head LR = lr_llm * lr_head_mult, wd=0.0, AdamW) instead of starving
    # them in no_decay at 0.1 * lr_llm!
    if any(tok in ln for tok in ("iz_gamma_h", "iz_alpha_l")):
        return "gate_adam"
    is_bias_or_norm = any(tok in ln for tok in ("bias", "norm", "layernorm", "rmsnorm"))
    if is_bias_or_norm:
        return "no_decay"
    # P0.4 fix: do NOT match vision_tower.patch_embed against token "embed"!
    is_token_embed = any(tok in ln for tok in ("embed_tokens", "text_embed", "token_emb", "lm_head"))
    if is_token_embed:
        return "no_decay"
    # P0-6c + P2-4 fix: route v12 precision/InnerZoom/uncertainty heads to v12_head_adam
    # (full role_lr = lr_llm * lr_head_mult, AdamW, NOT 10x starved at 0.1*role_lr and NOT Muon!).
    if any(
        tok in ln
        for tok in (
            "subpatch_offset_head",
            "uncertainty_head",
            "iz_q_projs",
            "iz_k_projs",
            "iz_fuse_mlp",
        )
    ):
        return "v12_head_adam" if param.ndim >= 2 else "no_decay"
    # P0.4 + F4: route legacy output heads to head_adam (0.1 * role_lr, AdamW, preserving v5 parity).
    if any(
        tok in ln
        for tok in (
            "subpatch_mlp",
            "present_head",
            "simcc_head",
            "off_head",
        )
    ):
        return "head_adam" if param.ndim >= 2 else "no_decay"
    if param.ndim == 2 and min(param.shape) >= 2:
        return "muon"
    if param.ndim >= 3:
        return "conv_adam"
    return "no_decay"


def _is_no_decay_or_norm(name: str, param: torch.Tensor) -> bool:
    return _classify_v2_param_kind(name, param) != "muon"


def build_stage_a_v2_param_groups(
    inner_vl_model: nn.Module,
    action_head: nn.Module,
    simcc_head: nn.Module | None = None,
    lm_head: nn.Module | None = None,
    lr_llm: float = 1e-3,
    lr_vision_mult: float = 0.1,
    lr_head_mult: float = 1.0,
    lr_1d: float | None = None,
    weight_decay: float = 0.01,
    freeze_stage_b_heads: bool = True,
) -> list[dict[str, Any]]:
    """Configure Stage A v2 full-parameter trainability and separate LR param groups.

    - Unfreezes vision_tower with separate lr = lr_llm * lr_vision_mult (default 0.1x).
    - Unfreezes multi_modal_projector and language_model (except embed_tokens).
    - Strictly freezes embed_tokens and lm_head (128k logits skipped).
    - When freeze_stage_b_heads=True (default for Stage A grounding), freezes unused
      Stage-B heads (mouse_delta, hid_bitmask, type_slot, state_transition) so 100%
      of registered optimizer params receive gradients on step 1 (fixes tpu_muon crash!).
    - Routes 2D matrices to Muon, 3D/4D Conv2d/ShortConv weights to AdamW with
      weight_decay and role LR (NOT double-scaled!), and 1D/bias/norm to no_decay AdamW.
    """
    if lr_llm <= 0.0 or not math.isfinite(lr_llm):
        raise ValueError(f"lr_llm must be positive finite, got {lr_llm!r}")
    if lr_vision_mult <= 0.0 or not math.isfinite(lr_vision_mult):
        raise ValueError(f"lr_vision_mult must be positive finite, got {lr_vision_mult!r}")
    vec_lr = float(lr_llm * 0.1 if lr_1d is None else lr_1d)

    # Set requires_grad explicitly
    if hasattr(inner_vl_model, "vision_tower"):
        for p in inner_vl_model.vision_tower.parameters():
            p.requires_grad_(True)
    if hasattr(inner_vl_model, "multi_modal_projector"):
        for p in inner_vl_model.multi_modal_projector.parameters():
            p.requires_grad_(True)
    if hasattr(inner_vl_model, "language_model"):
        for p in inner_vl_model.language_model.parameters():
            p.requires_grad_(True)
        if hasattr(inner_vl_model.language_model, "embed_tokens"):
            for p in inner_vl_model.language_model.embed_tokens.parameters():
                p.requires_grad_(False)
    if lm_head is not None:
        for p in lm_head.parameters():
            p.requires_grad_(False)
    for p in action_head.parameters():
        p.requires_grad_(True)
    if freeze_stage_b_heads:
        for attr in ("mouse_delta", "hid_bitmask", "type_slot", "state_transition"):
            sub_mod = getattr(action_head, attr, None)
            if sub_mod is not None:
                for p in sub_mod.parameters():
                    p.requires_grad_(False)
    if simcc_head is not None:
        for p in simcc_head.parameters():
            p.requires_grad_(True)

    buckets: dict[tuple[str, str], list[nn.Parameter]] = {}
    seen: set[int] = set()

    def _add(role: str, prefix: str, mod: nn.Module) -> None:
        for name, p in mod.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            full_name = f"{prefix}.{name}"
            kind = _classify_v2_param_kind(full_name, p)
            buckets.setdefault((role, kind), []).append(p)

    if hasattr(inner_vl_model, "vision_tower"):
        _add("vision", "vision_tower", inner_vl_model.vision_tower)
    if hasattr(inner_vl_model, "multi_modal_projector"):
        _add("projector", "multi_modal_projector", inner_vl_model.multi_modal_projector)
    if hasattr(inner_vl_model, "language_model"):
        _add("llm", "language_model", inner_vl_model.language_model)
    _add("head", "head_step1", action_head)
    if simcc_head is not None:
        _add("simcc", "simcc_head", simcc_head)

    role_lr = {
        "vision": float(lr_llm) * float(lr_vision_mult),
        "projector": float(lr_llm),
        "llm": float(lr_llm),
        "head": float(lr_llm) * float(lr_head_mult),
        "simcc": float(lr_llm) * float(lr_head_mult),
    }
    groups: list[dict[str, Any]] = []
    for role in ("vision", "projector", "llm", "head", "simcc"):
        for kind in ("muon", "v12_head_adam", "head_adam", "gate_adam", "conv_adam", "no_decay"):
            params = buckets.get((role, kind), [])
            if not params:
                continue
            if kind == "muon":
                lr_val = role_lr[role]
                wd_val = float(weight_decay)
                use_muon = True
            elif kind == "v12_head_adam":
                # P0-6c + P2-4 fix: v12 precision/InnerZoom/uncertainty heads get full role_lr (lr_llm * lr_head_mult).
                lr_val = role_lr[role]
                wd_val = float(weight_decay)
                use_muon = False
            elif kind == "head_adam":
                # P0-1 Audit #3 fix: legacy output heads use AdamW at 0.1 * role_lr (matching conv_adam / no_decay).
                lr_val = role_lr[role] * 0.1
                wd_val = float(weight_decay)
                use_muon = False
            elif kind == "gate_adam":
                # v12 P0-4 fix: InnerZoom gates get full head LR (lr_llm * lr_head_mult), wd=0.0, AdamW.
                lr_val = role_lr[role]
                wd_val = 0.0
                use_muon = False
            elif kind == "conv_adam":
                # P0.4 fix: 3D/4D ShortConv/Conv2d kernels use AdamW at 0.1 * role_lr!
                lr_val = role_lr[role] * 0.1
                wd_val = float(weight_decay)
                use_muon = False
            else:
                if role in ("head", "simcc"):
                    lr_val = vec_lr * float(lr_head_mult)
                elif role == "vision":
                    lr_val = vec_lr * float(lr_vision_mult)
                else:
                    lr_val = vec_lr
                wd_val = 0.0
                use_muon = False
            groups.append(
                {
                    "name": f"{role}_{kind}",
                    "role": role,
                    "params": params,
                    "lr": lr_val,
                    "weight_decay": wd_val,
                    "use_muon": use_muon,
                }
            )
    return groups


def run_mfu_preflight(
    model: HelixExecutionerModel,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    mfu_gate: float,
    hw_profile: str = "default_cuda",
    warmup: int = 2,
    iters: int = 5,
    mode: str = "executioner",
    grad_accum_steps: int = 1,
) -> dict[str, Any]:
    """Run accelerator MFU preflight and abort cleanly with breakdown if below strict gate."""
    gate = enforce_mfu_gate(mfu_gate)
    device = batch["patch_embs"].device
    if device.type == "cpu":
        return {"status": "skipped_cpu_dry_run", "mfu": None, "gate": gate}

    for _ in range(warmup):
        train_step(model, optimizer, batch, use_bf16=True, mode=mode, grad_accum_steps=1, do_opt_step=False)
        _xla_mark_step(device.type)
    _xla_wait_device_ops(device.type)
    t0 = time.perf_counter()
    for _ in range(iters):
        train_step(model, optimizer, batch, use_bf16=True, mode=mode, grad_accum_steps=1, do_opt_step=False)
        _xla_mark_step(device.type)
    _xla_wait_device_ops(device.type)
    optimizer.zero_grad(set_to_none=True)
    dt = max(time.perf_counter() - t0, 1e-9)

    b, p, _ = batch["patch_embs"].shape
    seq_len = p + batch["prompt_ids"].shape[1] + 1 + model.cfg.chunk_k
    flops_per_micro_step = estimate_step_flops(model.cfg, b, seq_len)
    achieved_tflops = (flops_per_micro_step * iters / dt) / 1e12
    peak_tflops = PEAK_BF16_TFLOPS.get(hw_profile, PEAK_BF16_TFLOPS["default_cuda"])
    mfu = achieved_tflops / peak_tflops
    ms_per_step = (dt / iters) * 1000.0
    result = {
        "status": "pass" if (math.isfinite(mfu) and mfu >= gate) else "fail",
        "mfu": round(mfu, 4) if math.isfinite(mfu) else None,
        "gate": gate,
        "hw_profile": hw_profile,
        "achieved_tflops": round(achieved_tflops, 2) if math.isfinite(achieved_tflops) else None,
        "peak_tflops": peak_tflops,
        "ms_per_micro_step": round(ms_per_step, 2),
        "ms_per_opt_step_est": round(ms_per_step * max(grad_accum_steps, 1), 2),
        "flops_per_micro_step_gflops": round(flops_per_micro_step / 1e9, 2),
        "tokens_per_micro_step": int(b * seq_len),
        "tokens_per_s": round((b * seq_len * iters) / dt, 1),
        "approx_model_params": int(model.cfg.approx_model_params),
        "grad_accum_steps": int(grad_accum_steps),
    }
    assert_mfu_meets_gate(
        mfu,
        gate,
        detail=(
            f"| {achieved_tflops:.1f}/{peak_tflops:.1f} TFLOP/s | "
            f"{ms_per_step:.2f} ms/micro-step | "
            f"{result['flops_per_micro_step_gflops']:.1f} GFLOPs/micro-step | "
            f"{result['tokens_per_s']:.1f} tok/s. Refusing to waste accelerator budget."
        ),
    )
    return result


class SyntheticExecutionerDataset(Dataset):
    """Generates deterministic synthetic Executioner batches for CPU dry-runs."""

    def __init__(self, cfg: ExecutionerConfig, num_samples: int = 16, prompt_len: int = 48, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_samples = num_samples
        self.prompt_len = prompt_len
        g = torch.Generator().manual_seed(seed)
        self.patch_embs = torch.randn(num_samples, cfg.num_patches_total, cfg.d_model, generator=g)
        self.patch_mask = torch.ones(num_samples, cfg.num_patches_total, dtype=torch.bool)
        self.prompt_ids = torch.randint(0, cfg.vocab_size, (num_samples, prompt_len), generator=g)
        self.motor_hist = torch.randn(num_samples, cfg.motor_hist_dim, generator=g)
        self.pointer_idx = torch.randint(0, cfg.num_patches_total, (num_samples,), generator=g)
        self.subpatch_xy = torch.rand(num_samples, 2, generator=g)
        self.mouse_delta = torch.randn(num_samples, 2, generator=g) * 0.25
        self.hid_bits = (torch.rand(num_samples, cfg.num_hid_bits, generator=g) > 0.85).float()
        self.type_slot = torch.randint(0, cfg.num_type_slots, (num_samples,), generator=g)
        self.transition = torch.randint(0, cfg.num_transitions, (num_samples,), generator=g)
        self.pointer_idx_2 = torch.randint(0, cfg.num_patches_total, (num_samples,), generator=g)
        self.subpatch_xy_2 = torch.rand(num_samples, 2, generator=g)
        self.mouse_delta_2 = torch.randn(num_samples, 2, generator=g) * 0.25
        self.hid_bits_2 = (torch.rand(num_samples, cfg.num_hid_bits, generator=g) > 0.85).float()
        self.type_slot_2 = torch.randint(0, cfg.num_type_slots, (num_samples,), generator=g)
        self.transition_2 = torch.randint(0, cfg.num_transitions, (num_samples,), generator=g)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "patch_embs": self.patch_embs[idx],
            "patch_mask": self.patch_mask[idx],
            "prompt_ids": self.prompt_ids[idx],
            "motor_hist": self.motor_hist[idx],
            "pointer_idx": self.pointer_idx[idx],
            "subpatch_xy": self.subpatch_xy[idx],
            "mouse_delta": self.mouse_delta[idx],
            "hid_bits": self.hid_bits[idx],
            "type_slot": self.type_slot[idx],
            "transition": self.transition[idx],
            "pointer_idx_2": self.pointer_idx_2[idx],
            "subpatch_xy_2": self.subpatch_xy_2[idx],
            "mouse_delta_2": self.mouse_delta_2[idx],
            "hid_bits_2": self.hid_bits_2[idx],
            "type_slot_2": self.type_slot_2[idx],
            "transition_2": self.transition_2[idx],
        }


def encode_step_target(
    step: dict[str, Any],
    viewport: list[int],
    num_patches: int = 208,
    grid_h: int = 13,
    grid_w: int = 16,
) -> dict[str, Any]:
    """Convert a validated schema.py step dict into tensor target fields."""
    if grid_h * grid_w != num_patches:
        raise ValueError(f"grid {grid_h}x{grid_w} != num_patches={num_patches}")
    vw, vh = float(viewport[0]), float(viewport[1])
    tx, ty = float(step["target_xy"][0]), float(step["target_xy"][1])
    if not (math.isfinite(vw) and math.isfinite(vh) and vw > 0.0 and vh > 0.0):
        raise ValueError(f"invalid viewport: {viewport!r}")
    if not (math.isfinite(tx) and math.isfinite(ty)):
        raise ValueError(f"non-finite target_xy: {step['target_xy']!r}")
    gx = min(max(tx / max(vw, 1.0), 0.0), 1.0) * float(grid_w)
    gy = min(max(ty / max(vh, 1.0), 0.0), 1.0) * float(grid_h)
    px_idx = min(int(gx), grid_w - 1)
    py_idx = min(int(gy), grid_h - 1)
    flat_idx = py_idx * grid_w + px_idx
    sub_x = min(max(gx - float(px_idx), 0.0), 1.0)
    sub_y = min(max(gy - float(py_idx), 0.0), 1.0)
    dx_norm = float(step["mouse_delta"][0]) / max(vw, 1.0)
    dy_norm = float(step["mouse_delta"][1]) / max(vh, 1.0)
    hm = int(step["hid_bitmask"])
    hid_vec = [float((hm >> i) & 1) for i in range(HID_NUM_BITS)]
    slot_raw = step["type_slot"]
    slot_id = 0 if slot_raw is None else (STRING_SLOT_NAMES.index(slot_raw) + 1)
    tr_id = STATE_TRANSITION_TO_ID[step["state_transition"]]
    return {
        "pointer_idx": flat_idx,
        "subpatch_xy": [sub_x, sub_y],
        "mouse_delta": [dx_norm, dy_norm],
        "hid_bits": hid_vec,
        "type_slot": slot_id,
        "transition": tr_id,
    }


def make_motor_hist_vector(step: dict[str, Any], prev_step: dict[str, Any] | None, viewport: list[int], cl_len: int) -> list[float]:
    vw, vh = float(viewport[0]), float(viewport[1])
    if prev_step is None:
        return [0.5, 0.5, 0.0, 0.0, 0.0] + [0.0] * HID_NUM_BITS + [0.0, 1.0]
    px = float(prev_step["target_xy"][0]) / max(vw, 1.0)
    py = float(prev_step["target_xy"][1]) / max(vh, 1.0)
    dx = float(prev_step["mouse_delta"][0]) / max(vw, 1.0)
    dy = float(prev_step["mouse_delta"][1]) / max(vh, 1.0)
    chg = float(prev_step["px_changed_pct"]) / 100.0
    hm = int(prev_step["hid_bitmask"])
    hbits = [float((hm >> i) & 1) for i in range(HID_NUM_BITS)]
    cur_norm = float(step["checklist_cursor"]) / max(float(cl_len), 1.0)
    is_kf = 1.0 if step["is_keyframe"] else 0.0
    return [px, py, dx, dy, chg] + hbits + [cur_norm, is_kf]


class ShardDataset(Dataset):
    """Loads real generated trajectories.jsonl into Executioner training samples."""

    def __init__(self, jsonl_path: Path, cfg: ExecutionerConfig, prompt_len: int = 48) -> None:
        super().__init__()
        self.cfg = cfg
        self.samples: list[dict[str, torch.Tensor]] = []
        trajs = load_jsonl(jsonl_path)
        for tr in trajs:
            vp = tr["viewport"]
            steps = tr["steps"]
            cl_len = len(tr.get("checklist", []))
            for i, s in enumerate(steps):
                prev_s = steps[i - 1] if i > 0 else None
                nxt_s = steps[i + 1] if i + 1 < len(steps) else s
                t1 = encode_step_target(s, vp, cfg.num_patches_total)
                t2 = encode_step_target(nxt_s, vp, cfg.num_patches_total)
                mh = make_motor_hist_vector(s, prev_s, vp, cl_len)
                # Placeholder token/vision features until mmproj runs on Colab GPU/TPU
                g_seed = hash((tr["traj_id"], i)) & 0xFFFFFFFF
                g = torch.Generator().manual_seed(g_seed)
                self.samples.append({
                    "patch_embs": torch.randn(cfg.num_patches_total, cfg.d_model, generator=g),
                    "patch_mask": torch.ones(cfg.num_patches_total, dtype=torch.bool),
                    "prompt_ids": torch.randint(0, cfg.vocab_size, (prompt_len,), generator=g),
                    "motor_hist": torch.tensor(mh, dtype=torch.float32),
                    "pointer_idx": torch.tensor(t1["pointer_idx"], dtype=torch.long),
                    "subpatch_xy": torch.tensor(t1["subpatch_xy"], dtype=torch.float32),
                    "mouse_delta": torch.tensor(t1["mouse_delta"], dtype=torch.float32),
                    "hid_bits": torch.tensor(t1["hid_bits"], dtype=torch.float32),
                    "type_slot": torch.tensor(t1["type_slot"], dtype=torch.long),
                    "transition": torch.tensor(t1["transition"], dtype=torch.long),
                    "pointer_idx_2": torch.tensor(t2["pointer_idx"], dtype=torch.long),
                    "subpatch_xy_2": torch.tensor(t2["subpatch_xy"], dtype=torch.float32),
                    "mouse_delta_2": torch.tensor(t2["mouse_delta"], dtype=torch.float32),
                    "hid_bits_2": torch.tensor(t2["hid_bits"], dtype=torch.float32),
                    "type_slot_2": torch.tensor(t2["type_slot"], dtype=torch.long),
                    "transition_2": torch.tensor(t2["transition"], dtype=torch.long),
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.samples[idx]


def _save_checkpoint(
    save_dir: Path,
    step_idx: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cfg: ExecutionerConfig,
    *,
    loader_gen: torch.Generator | None = None,
    loader_batch_idx: int = 0,
) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"ckpt_step_{step_idx:06d}.pt"
    payload: dict[str, Any] = {
        "step": step_idx,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "cfg": cfg.__dict__,
        "torch_rng_state": torch.get_rng_state(),
        "py_rng_state": random.getstate(),
        "loader_batch_idx": int(loader_batch_idx),
    }
    if loader_gen is not None:
        payload["loader_gen_state"] = loader_gen.get_state()
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(payload, ckpt_path)
    latest_path = save_dir / "latest.json"
    latest_path.write_text(json.dumps({"step": step_idx, "path": str(ckpt_path)}), encoding="utf-8")
    return ckpt_path


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    # Accept both --mfu-gate and --min-mfu-pct (strictly reject any value < STRICT_MFU_FLOOR)
    requested_gate = float(args.min_mfu_pct) if args.min_mfu_pct is not None else float(args.mfu_gate)
    gate = enforce_mfu_gate(requested_gate)
    if not (32 <= int(args.lora_r) <= 64):
        raise ValueError(f"--lora-r must be in [32, 64], got {args.lora_r}")
    torch.manual_seed(args.seed)

    if args.dry_run or args.device == "cpu":
        device = torch.device("cpu")
        cfg = ExecutionerConfig.tiny_mock_lfm3(chunk_k=args.chunk_k)
        use_bf16 = not args.no_bf16
    elif args.device == "xla":
        import torch_xla.core.xla_model as xm  # type: ignore
        device = xm.xla_device()
        cfg = ExecutionerConfig(chunk_k=args.chunk_k)
        use_bf16 = True
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = ExecutionerConfig(chunk_k=args.chunk_k) if device.type == "cuda" else ExecutionerConfig.tiny_mock_lfm3(chunk_k=args.chunk_k)
        use_bf16 = not args.no_bf16

    model = HelixExecutionerModel(cfg).to(device)
    if args.use_mock_lora:
        apply_simple_lora(model, r=args.lora_r, alpha=float(args.lora_alpha))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01
    )

    start_step = 0
    resumed_ckpt: dict[str, Any] | None = None
    if args.resume_from is not None:
        if not args.resume_from.is_file():
            raise FileNotFoundError(f"--resume-from checkpoint not found: {args.resume_from}")
        ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt.get("step", 0))
        resumed_ckpt = ckpt
        print(f"resumed from {args.resume_from} at step={start_step}")

    loader_gen = torch.Generator()
    loader_gen.manual_seed(int(args.seed))
    if args.mode == "stage_a":
        from stage_a_data import (
            STATIC_GRID_H,
            STATIC_GRID_W,
            StageAGroundingDataset,
            make_synthetic_stage_a_samples,
            static_pad_collate_fn,
        )
        samples = make_synthetic_stage_a_samples(num_samples=max(args.batch_size * 4, 16), seed=args.seed)
        ds: Dataset = StageAGroundingDataset(samples, prompt_len=args.prompt_len, vocab_size=cfg.vocab_size)
        data_source = "stage_a_synthetic"

        def _stage_a_collate(items: list[dict[str, Any]]) -> dict[str, Any]:
            b = static_pad_collate_fn(items, fixed_batch_size=args.batch_size)
            # Project static pixel grid deterministically into mock patch_embs for CPU dry-run
            pv = b["pixel_values"]  # [B, 3, H, W]
            bsz = pv.shape[0]
            pooled = F.adaptive_avg_pool2d(pv, (STATIC_GRID_H, STATIC_GRID_W))  # [B, 3, gh, gw]
            flat = pooled.flatten(2).transpose(1, 2)  # [B, P, 3]
            pad = torch.zeros(bsz, flat.shape[1], cfg.d_model - 3, dtype=flat.dtype)
            b["patch_embs"] = torch.cat([flat, pad], dim=-1)
            b["motor_hist"] = torch.zeros(bsz, cfg.motor_hist_dim, dtype=torch.float32)
            return b

        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False, collate_fn=_stage_a_collate, generator=loader_gen)
    elif args.data_jsonl is not None and args.data_jsonl.is_file():
        ds = ShardDataset(args.data_jsonl, cfg, prompt_len=args.prompt_len)
        data_source = str(args.data_jsonl)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False, generator=loader_gen)
    else:
        ds = SyntheticExecutionerDataset(cfg, num_samples=max(args.batch_size * 4, 16), prompt_len=args.prompt_len, seed=args.seed)
        data_source = "synthetic"
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False, generator=loader_gen)

    def _to_device(raw_batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {k: v.to(device) for k, v in raw_batch.items() if isinstance(v, torch.Tensor)}

    preflight_gen_state = loader_gen.get_state()
    first_batch = _to_device(next(iter(loader)))
    loader_gen.set_state(preflight_gen_state)
    grad_accum = max(1, int(args.grad_accum))

    # Preflight MFU check (strictly enforced on CUDA/XLA, cleanly marked skipped on CPU dry-run)
    mfu_info = run_mfu_preflight(
        model,
        optimizer,
        first_batch,
        mfu_gate=gate,
        hw_profile=args.hw_profile,
        mode=args.mode,
        grad_accum_steps=grad_accum,
    )

    model.train()
    accum_total = torch.zeros((), device=device, dtype=torch.float32)
    step_count = 0
    losses_logged: list[float] = []
    grad_norms_verified = 0
    t0 = time.perf_counter()

    # Restore exact RNG & DataLoader cursor state after preflight when resuming.
    loader_batch_idx = 0
    if resumed_ckpt is not None:
        if "loader_gen_state" in resumed_ckpt and resumed_ckpt["loader_gen_state"] is not None:
            loader_gen.set_state(resumed_ckpt["loader_gen_state"].cpu())
        loader_batch_idx = int(resumed_ckpt.get("loader_batch_idx", 0))
        if "torch_rng_state" in resumed_ckpt and resumed_ckpt["torch_rng_state"] is not None:
            torch.set_rng_state(resumed_ckpt["torch_rng_state"].cpu())
        if "py_rng_state" in resumed_ckpt and resumed_ckpt["py_rng_state"] is not None:
            random.setstate(resumed_ckpt["py_rng_state"])
        if torch.cuda.is_available() and "cuda_rng_state" in resumed_ckpt and resumed_ckpt["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in resumed_ckpt["cuda_rng_state"]])

    # Keep loop pure device tensors until log interval boundary!
    epoch_gen_state = loader_gen.get_state()
    it = iter(loader)
    for _ in range(loader_batch_idx):
        try:
            next(it)
        except StopIteration:
            epoch_gen_state = loader_gen.get_state()
            it = iter(loader)
            loader_batch_idx = 0
            break
    end_step = start_step + args.steps
    for step_idx in range(start_step + 1, end_step + 1):
        for micro in range(grad_accum):
            try:
                raw_batch = next(it)
                loader_batch_idx += 1
            except StopIteration:
                epoch_gen_state = loader_gen.get_state()
                it = iter(loader)
                raw_batch = next(it)
                loader_batch_idx = 1
            batch = _to_device(raw_batch)
            metrics = train_step(
                model,
                optimizer,
                batch,
                use_bf16=use_bf16,
                mode=args.mode,
                grad_accum_steps=grad_accum,
                zero_grad_before=(micro == 0),
                do_opt_step=(micro == grad_accum - 1),
            )
            accum_total = accum_total + metrics["total"]
            step_count += 1
        _xla_mark_step(device.type)

        if step_idx == end_step:
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None and torch.isfinite(p.grad).all():
                    grad_norms_verified += 1

        if (step_idx - start_step) % args.log_every == 0 or step_idx == end_step:
            mean_loss = float((accum_total / max(step_count, 1)).detach().cpu())
            losses_logged.append(round(mean_loss, 5))
            accum_total.zero_()
            step_count = 0
            print(f"[step {step_idx:03d}/{end_step:03d}] mean_loss={mean_loss:.5f} mode={args.mode} device={device.type}")

        if args.save_dir is not None and args.save_every > 0 and (step_idx % args.save_every == 0 or step_idx == end_step):
            save_gen = torch.Generator()
            save_gen.set_state(epoch_gen_state)
            ckpt = _save_checkpoint(
                args.save_dir,
                step_idx,
                model,
                optimizer,
                cfg,
                loader_gen=save_gen,
                loader_batch_idx=loader_batch_idx,
            )
            print(f"saved checkpoint: {ckpt}")

    elapsed_s = time.perf_counter() - t0
    report = {
        "device": str(device),
        "mode": args.mode,
        "data_source": data_source,
        "dataset_size": len(ds),
        "chunk_k": args.chunk_k,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_target_modules": list(LFM3_VL_2B_LORA_MODULES),
        "steps": args.steps,
        "start_step": start_step,
        "batch_size": args.batch_size,
        "grad_accum": grad_accum,
        "bf16": use_bf16,
        "mfu_preflight": mfu_info,
        "losses_logged": losses_logged,
        "finite_grad_params": grad_norms_verified,
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "elapsed_s": round(elapsed_s, 3),
        "lfm3_target_spec": LFM3_VL_2B_SPEC,
    }
    print(json.dumps(report, indent=2))
    return report


def save_unified_action_heads(
    model: nn.Module,
    out_dir: Path,
    cfg: ExecutionerConfig,
    save_safetensors: bool = False,
) -> dict[str, Any]:
    """Save unified action head state dict (motor_hist_enc.*, head_step1.*, head_step2.*) + head_config.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    heads_state: dict[str, torch.Tensor] = {}
    if hasattr(model, "motor_hist_enc"):
        for k, v in model.motor_hist_enc.state_dict().items():
            heads_state[f"motor_hist_enc.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
    if hasattr(model, "head_step1"):
        for k, v in model.head_step1.state_dict().items():
            heads_state[f"head_step1.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
    if getattr(model, "head_step2", None) is not None:
        for k, v in model.head_step2.state_dict().items():
            heads_state[f"head_step2.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
    pt_path = out_dir / "action_heads.fp16.pt"
    torch.save(heads_state, pt_path)
    cfg_path = out_dir / "head_config.json"
    cfg_path.write_text(json.dumps(build_c_compatible_head_config(cfg), indent=2), encoding="utf-8")
    out: dict[str, Any] = {"pt_path": str(pt_path), "head_config": str(cfg_path), "num_tensors": len(heads_state)}
    if save_safetensors:
        from safetensors.torch import save_file  # type: ignore
        st_path = out_dir / "action_heads.fp16.safetensors"
        save_file(heads_state, str(st_path))
        out["safetensors_path"] = str(st_path)
    return out


def load_unified_action_heads(model: nn.Module, heads_path: Path, device: torch.device) -> None:
    """Load unified action head state dict (supports safetensors or .pt)."""
    if heads_path.suffix == ".safetensors":
        from safetensors.torch import load_file  # type: ignore
        sd = load_file(str(heads_path), device="cpu")
    else:
        sd = torch.load(heads_path, map_location="cpu", weights_only=True)
    for prefix, mod_name in (
        ("motor_hist_enc.", "motor_hist_enc"),
        ("head_step1.", "head_step1"),
        ("head_step2.", "head_step2"),
    ):
        mod = getattr(model, mod_name, None)
        if mod is None:
            continue
        sub = {k[len(prefix):]: v.to(device=device) for k, v in sd.items() if k.startswith(prefix)}
        if sub:
            mod.load_state_dict(sub)



def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Colab-ready Executioner / Stage A trainer (LFM3-VL-2B)")
    ap.add_argument("--dry-run", action="store_true", help="CPU mock backbone smoke test")
    ap.add_argument("--use-real-lfm3", action="store_true", help="Load real HF LiquidAI/LFM3-VL-2B + PEFT LoRA")
    ap.add_argument("--mode", choices=("executioner", "stage_a"), default="executioner")
    ap.add_argument("--device", choices=("cpu", "cuda", "xla"), default="cpu")
    ap.add_argument("--hw-profile", choices=tuple(PEAK_BF16_TFLOPS.keys()), default="default_cuda")
    ap.add_argument("--mfu-gate", type=float, default=STRICT_MFU_FLOOR, help=f"Strict floor >= {STRICT_MFU_FLOOR}")
    ap.add_argument("--min-mfu-pct", type=float, default=None, help=f"Alias for --mfu-gate (strict floor >= {STRICT_MFU_FLOOR})")
    ap.add_argument("--lora-r", type=int, default=32, help="LoRA rank in [32, 64]")
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--include-vision-lora", action="store_true", help="Also adapt vision_tower linear layers")
    ap.add_argument("--use-mock-lora", action="store_true", help="Wrap mock backbone linear layers with SimpleLoRALinear")
    ap.add_argument("--sources", type=str, default="waveui,uground,mind2web")
    ap.add_argument("--osatlas-dir", type=Path, default=None, help="Local extracted OS-Atlas dir when 'osatlas' in --sources")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader workers for streaming input pipeline")
    ap.add_argument("--max-samples-per-source", type=int, default=None)
    ap.add_argument("--leakage-index", type=Path, default=None)
    ap.add_argument("--allow-empty-leakage-for-test", action="store_true")
    ap.add_argument("--data-jsonl", type=Path, default=None, help="Optional trajectories.jsonl shard")
    ap.add_argument("--chunk-k", type=int, choices=(1, 2), default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-dir", type=Path, default=None)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--no-bf16", action="store_true")
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args()
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
