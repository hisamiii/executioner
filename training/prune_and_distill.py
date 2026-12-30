#!/usr/bin/env python3
"""Minitron-style structured pruning + soft-logit/pointer-KL distillation harness
for executioner (LFM3-VL-2B hybrid Conv + GQA Attention backbone + PointerAttentionHead
+ SimCCAuxHead + present_head).

Design notes (verified against real stage_a_v5/merged_strict/merged_lfm3_vl_2b):
  - Backbone: Lfm3VlForConditionalGeneration
      * model.vision_tower.*            (14 layers, 164.21M params) -> kept intact
      * model.multi_modal_projector.*   (25.17M params)             -> kept intact
      * model.language_model.embed_tokens (262.14M, tied w/ lm_head) -> kept intact
      * model.language_model.embedding_norm (2,048)                 -> kept intact
      * model.language_model.layers.{i} (24 layers):
          - 13 "conv" layers (Lfm3ShortConv: conv, in_proj, out_proj)
          -  6 "full_attention" layers (GQA 16Q/4KV, head_dim=128, QK norm, gate_proj)
          -  5 "sliding_attention" layers (GQA 16Q/4KV, window=256, QK norm, gate_proj)
          - 24 SwiGLU MLPs (feed_forward.w1=gate, w3=up, w2=down, hidden=2048, inter=7680)
          - 4 RMSNorms per layer (use_sandwich_norm=True)
  - Lfm3Config uses a SINGLE scalar `intermediate_size` across all LM layers and a
    per-layer `layer_types` list. Therefore:
      * Depth pruning drops selected LM layers, re-indexes surviving layers 0..K-1,
        updates `layer_idx` on every conv/self_attn module, and updates
        `num_hidden_layers` + `layer_types`.
      * Width pruning slices every surviving layer's SwiGLU (w1/w3 rows, w2 cols) to
        the SAME dense `new_intermediate_size` aligned to `channel_align` (multiple
        of 32 for GGML Q4_0; default 128 for GPU/TPU tensor cores).
  - Compatible with TPU V6E1 (torch_xla/BF16, zero mandatory host syncs in loss),
    CUDA A100, and local CPU unit tests.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTENTION_LAYER_TYPES: tuple[str, ...] = ("full_attention", "sliding_attention")
VALID_LAYER_TYPES: tuple[str, ...] = ("conv", "full_attention", "sliding_attention")

DTYPE_BYTES: dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

# LFM3-VL-2B Q4_0 empirically ~4.5 bits/param (0.5625 bytes/param: 4-bit weight + fp16 scale / 32 block).
Q4_0_BYTES_PER_PARAM: float = 0.5625
BF16_BYTES_PER_PARAM: float = 2.0

GGML_COMPAT_NOTES: list[str] = [
    "uniform text_config.intermediate_size aligned to >=32 (default 128) satisfies GGML Q4_0 block size (32) and scalar feed_forward_length metadata.",
    "surviving layers are re-indexed contiguously 0..K-1 with updated self_attn.layer_idx / conv.layer_idx, num_hidden_layers, and layer_types so KV/conv caches stay dense.",
    "vision_tower and multi_modal_projector are untouched; existing mmproj-LFM3-VL-2B-Q8_0.gguf stays compatible without vision re-export.",
    "lm_head.weight is tied to embed_tokens.weight (tie_word_embeddings=true); omitting duplicate lm_head on export saves 524.29 MB BF16 on disk.",
    "dropping conv layers can make attention layers adjacent (non-periodic layer_types); verify GGUF converter (llama.cpp) handles arbitrary layer_types lists.",
    "runtime/lfm3_vision_overlay/program/model.loom encodes static 24-layer inter=7680 shapes; deploying a pruned checkpoint requires recompiling GGUF/LOOM from the pruned HF export.",
]


# ---------------------------------------------------------------------------
# Configuration & result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PruneConfig:
    """Constraints and target budget for Minitron-style structured pruning."""

    n_layers_to_prune: int = 0
    layer_prune_ratio: float | None = None
    new_intermediate_size: int | None = None
    channel_prune_ratio: float = 0.0
    channel_align: int = 128
    min_intermediate_size: int = 128
    protect_gqa: bool = True  # protects all "full_attention" layers
    protect_sliding: bool = True  # protects all "sliding_attention" layers (also GQA in LFM3)
    protect_first_last: bool = True  # always keeps layer 0 and layer L-1
    protected_layer_indices: tuple[int, ...] = ()
    min_conv_layers: int = 2
    channel_score_mode: str = "act_l2"  # "act_l2" | "weight_l2" | "act_x_weight"
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.n_layers_to_prune < 0:
            raise ValueError(f"n_layers_to_prune must be >= 0, got {self.n_layers_to_prune}")
        if self.layer_prune_ratio is not None and not (0.0 <= self.layer_prune_ratio < 1.0):
            raise ValueError(f"layer_prune_ratio must be in [0, 1), got {self.layer_prune_ratio}")
        if not (0.0 <= self.channel_prune_ratio < 1.0):
            raise ValueError(f"channel_prune_ratio must be in [0, 1), got {self.channel_prune_ratio}")
        if self.new_intermediate_size is not None and self.new_intermediate_size <= 0:
            raise ValueError(f"new_intermediate_size must be > 0, got {self.new_intermediate_size}")
        if self.channel_align <= 0 or (self.channel_align % 32) != 0:
            raise ValueError(
                f"channel_align must be a positive multiple of 32 for GGML Q4_0 compatibility, got {self.channel_align}"
            )
        if self.min_intermediate_size <= 0:
            raise ValueError(f"min_intermediate_size must be > 0, got {self.min_intermediate_size}")
        if self.channel_score_mode not in ("act_l2", "weight_l2", "act_x_weight"):
            raise ValueError(f"invalid channel_score_mode: {self.channel_score_mode!r}")


@dataclass
class DistillConfig:
    """Hyperparameters for teacher -> student soft-logit & grounding distillation."""

    temperature: float = 2.0
    pointer_kl_weight: float = 1.0
    simcc_kl_weight: float = 0.5
    present_loss_weight: float = 0.5
    present_loss_mode: str = "bce"  # "bce" | "mse" | "both"
    hidden_cos_weight: float = 0.2
    subpatch_l1_weight: float = 0.0
    gt_anchor_weight: float = 0.2
    gt_pointer_ce_weight: float = 1.0
    gt_simcc_kl_weight: float = 0.5
    gt_present_bce_weight: float = 0.5
    simcc_sigma_bins: float = 2.0

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.present_loss_mode not in ("bce", "mse", "both"):
            raise ValueError(f"present_loss_mode must be 'bce', 'mse', or 'both', got {self.present_loss_mode!r}")


@dataclass
class ImportanceReport:
    """Measured Block-Influence and SwiGLU channel importance scores."""

    layer_types: list[str]
    block_influence: list[float]  # 1 - E[cos(h_in, h_out)] per LM layer
    per_layer_channel_scores: torch.Tensor  # [L, intermediate_size] float32 CPU
    num_tokens_seen: int
    score_mode: str


@dataclass
class PrunePlan:
    """Concrete, validated pruning decision ready to apply densely."""

    kept_layers: list[int]
    pruned_layers: list[int]
    protected_layers: list[int]
    old_layer_types: list[str]
    new_layer_types: list[str]
    old_intermediate_size: int
    new_intermediate_size: int
    kept_channels_by_layer: dict[int, torch.Tensor]  # old surviving layer_idx -> sorted LongTensor [new_intermediate_size]


@dataclass
class PruneSummary:
    """JSON-serializable pruning + gfx1151 bandwidth audit summary."""

    kept_layers: list[int]
    pruned_layers: list[int]
    protected_layers: list[int]
    old_layer_types: list[str]
    new_layer_types: list[str]
    old_intermediate_size: int
    new_intermediate_size: int
    active_lm_params_before: int
    active_lm_params_after: int
    params_saved: int
    pct_lm_params_saved: float
    active_lm_bf16_mb_before: float
    active_lm_bf16_mb_after: float
    active_lm_q4_mb_before: float
    active_lm_q4_mb_after: float
    est_bs1_q4_ms_256gbs_before: float
    est_bs1_q4_ms_256gbs_after: float
    est_bs1_q4_ms_210gbs_before: float
    est_bs1_q4_ms_210gbs_after: float
    est_bs1_q4_ms_188gbs_before: float
    est_bs1_q4_ms_188gbs_after: float
    est_bs1_bf16_ms_256gbs_before: float
    est_bs1_bf16_ms_256gbs_after: float
    est_bs1_bf16_ms_210gbs_before: float
    est_bs1_bf16_ms_210gbs_after: float
    ggml_compat_notes: list[str] = field(default_factory=lambda: list(GGML_COMPAT_NOTES))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Model introspection helpers (supports Lfm3VlForConditionalGeneration & Lfm3Model)
# ---------------------------------------------------------------------------


def _get_text_config(model: nn.Module) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ValueError("model must expose `.config`")
    if hasattr(cfg, "text_config") and cfg.text_config is not None:
        return cfg.text_config
    if hasattr(cfg, "get_text_config"):
        return cfg.get_text_config()
    return cfg


def _get_language_model(model: nn.Module) -> nn.Module:
    # HF Lfm3VlForConditionalGeneration -> model.model.language_model
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "language_model"):
        return inner.language_model
    # Lfm3VlModel -> model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    # Unwrapped Lfm3Model -> model.layers
    if hasattr(model, "layers"):
        return model
    raise ValueError(
        "could not locate language model layers on model (expected "
        "model.language_model.layers, language_model.layers, or layers)"
    )


def _get_mlp_module(layer: nn.Module) -> nn.Module:
    if hasattr(layer, "feed_forward"):
        return layer.feed_forward
    if hasattr(layer, "mlp"):
        return layer.mlp
    raise ValueError(f"decoder layer {type(layer).__name__} has neither `feed_forward` nor `mlp`")


def _get_swiglu_triplet(layer: nn.Module) -> tuple[str, str, str, nn.Linear, nn.Linear, nn.Linear]:
    """Return (gate_attr, up_attr, down_attr, gate_lin, up_lin, down_lin) for a layer MLP.

    Real LFM3-VL-2B uses feed_forward.{w1=gate, w3=up, w2=down}:
        output = w2(silu(w1(x)) * w3(x))
    """
    mlp = _get_mlp_module(layer)
    if all(hasattr(mlp, n) for n in ("w1", "w3", "w2")):
        return "w1", "w3", "w2", mlp.w1, mlp.w3, mlp.w2
    if all(hasattr(mlp, n) for n in ("gate_proj", "up_proj", "down_proj")):
        return "gate_proj", "up_proj", "down_proj", mlp.gate_proj, mlp.up_proj, mlp.down_proj
    raise ValueError(f"unsupported MLP module layout: {type(mlp).__name__}")


def _get_layer_types(model: nn.Module) -> list[str]:
    text_cfg = _get_text_config(model)
    lm = _get_language_model(model)
    n_layers = len(lm.layers)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is None:
        raise ValueError("text_config must define `layer_types`")
    layer_types = list(layer_types)
    if len(layer_types) != n_layers:
        raise ValueError(
            f"len(text_config.layer_types)={len(layer_types)} != len(lm.layers)={n_layers}"
        )
    bad = [lt for lt in layer_types if lt not in VALID_LAYER_TYPES]
    if bad:
        raise ValueError(f"invalid layer_types entries {bad}; expected subset of {VALID_LAYER_TYPES}")
    return layer_types


def _count_active_lm_params(model: nn.Module) -> int:
    """Count parameters executed on every BS=1 frame inside LM layers + final norm.

    Excludes `vision_tower`, `multi_modal_projector`, `embed_tokens` lookup table,
    and tied `lm_head` (pointer/SimCC/present heads read hidden states directly).
    """
    lm = _get_language_model(model)
    total = sum(p.numel() for p in lm.layers.parameters())
    for norm_name in ("embedding_norm", "norm"):
        norm_mod = getattr(lm, norm_name, None)
        if norm_mod is not None:
            total += sum(p.numel() for p in norm_mod.parameters())
            break
    return int(total)


# ---------------------------------------------------------------------------
# Checkpoint safetensors header audit & gfx1151 bandwidth math
# ---------------------------------------------------------------------------


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read only the JSON header of a safetensors file without mapping weights."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    header.pop("__metadata__", None)
    return header


def estimate_gfx1151_ms(num_params: int, bytes_per_param: float, bandwidth_gbs: float) -> float:
    """Theoretical BS=1 weight-read latency (ms) at a given memory bandwidth (GB/s)."""
    total_bytes = float(num_params) * float(bytes_per_param)
    return (total_bytes / 1e9) / float(bandwidth_gbs) * 1000.0


def audit_checkpoint_dir(merged_strict_dir: str | Path) -> dict[str, Any]:
    """Header-only parameter & byte audit of a stage_a merged_strict directory."""
    root = Path(merged_strict_dir)
    lm_dir = root / "merged_lfm3_vl_2b" if (root / "merged_lfm3_vl_2b").is_dir() else root
    st_path = lm_dir / "model.safetensors"
    cfg_path = lm_dir / "config.json"
    if not st_path.is_file():
        raise FileNotFoundError(f"missing safetensors file: {st_path}")

    header = read_safetensors_header(st_path)
    config = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    cats: dict[str, dict[str, float | int]] = {}
    for key, meta in header.items():
        n = 1
        for d in meta["shape"]:
            n *= int(d)
        b = n * DTYPE_BYTES.get(meta["dtype"], 2)
        if key.startswith("model.vision_tower."):
            cat = "vision_tower"
        elif key.startswith("model.multi_modal_projector."):
            cat = "multi_modal_projector"
        elif key.startswith("model.language_model.embed_tokens."):
            cat = "lm_embed_tokens"
        elif key == "lm_head.weight":
            cat = "lm_head_tied_dup"
        elif key.startswith("model.language_model.embedding_norm.") or key.startswith("model.language_model.norm."):
            cat = "lm_final_norm"
        elif key.startswith("model.language_model.layers."):
            sub = key.split(".")[4]
            if sub == "conv":
                cat = "lm_conv_ops"
            elif sub == "self_attn":
                cat = "lm_attn_ops"
            elif sub == "feed_forward":
                cat = "lm_mlp_swiglu"
            else:
                cat = "lm_layer_norms"
        else:
            cat = "other"
        entry = cats.setdefault(cat, {"tensors": 0, "params": 0, "file_mb": 0.0, "bf16_mb": 0.0, "q4_mb": 0.0})
        entry["tensors"] = int(entry["tensors"]) + 1
        entry["params"] = int(entry["params"]) + n
        entry["file_mb"] = float(entry["file_mb"]) + b / 1e6
        entry["bf16_mb"] = float(entry["bf16_mb"]) + (n * BF16_BYTES_PER_PARAM) / 1e6
        entry["q4_mb"] = float(entry["q4_mb"]) + (n * Q4_0_BYTES_PER_PARAM) / 1e6

    active_keys = ("lm_conv_ops", "lm_attn_ops", "lm_mlp_swiglu", "lm_layer_norms", "lm_final_norm")
    active_lm_params = sum(int(cats.get(k, {}).get("params", 0)) for k in active_keys)
    total_params = sum(int(v["params"]) for v in cats.values())
    tied_dup = int(cats.get("lm_head_tied_dup", {}).get("params", 0))
    unique_params = total_params - (tied_dup if config.get("tie_word_embeddings", False) else 0)

    out: dict[str, Any] = {
        "checkpoint_dir": str(lm_dir),
        "num_tensors": len(header),
        "total_stored_params": total_params,
        "unique_params": unique_params,
        "active_lm_params": active_lm_params,
        "text_layer_types": config.get("text_config", {}).get("layer_types", []),
        "text_intermediate_size": config.get("text_config", {}).get("intermediate_size"),
        "categories": cats,
        "bs1_active_lm_roofline_ms": {
            "q4_256gbs": round(estimate_gfx1151_ms(active_lm_params, Q4_0_BYTES_PER_PARAM, 256.0), 3),
            "q4_210gbs": round(estimate_gfx1151_ms(active_lm_params, Q4_0_BYTES_PER_PARAM, 210.0), 3),
            "q4_188gbs_measured_eff": round(estimate_gfx1151_ms(active_lm_params, Q4_0_BYTES_PER_PARAM, 188.0), 3),
            "bf16_256gbs": round(estimate_gfx1151_ms(active_lm_params, BF16_BYTES_PER_PARAM, 256.0), 3),
            "bf16_210gbs": round(estimate_gfx1151_ms(active_lm_params, BF16_BYTES_PER_PARAM, 210.0), 3),
        },
    }

    ah_path = root / "action_heads.fp16.safetensors"
    if ah_path.is_file():
        ah = read_safetensors_header(ah_path)
        ah_params = 0
        ah_bytes = 0
        for meta in ah.values():
            n = 1
            for d in meta["shape"]:
                n *= int(d)
            ah_params += n
            ah_bytes += int(meta["data_offsets"][1]) - int(meta["data_offsets"][0])
        out["action_heads"] = {"tensors": len(ah), "params": ah_params, "fp16_mb": ah_bytes / 1e6}

    simcc_path = root / "simcc_aux_head.fp16.pt"
    if simcc_path.is_file():
        sd = torch.load(simcc_path, map_location="cpu", weights_only=True)
        sp = sum(int(t.numel()) for t in sd.values())
        sb = sum(int(t.numel() * t.element_size()) for t in sd.values())
        out["simcc_aux_head"] = {"tensors": len(sd), "params": sp, "fp16_mb": sb / 1e6}

    return out


# ---------------------------------------------------------------------------
# Importance Scorer (Block-Influence + SwiGLU activation-L2 channel scores)
# ---------------------------------------------------------------------------


def _extract_hidden_tensor(obj: Any) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)) and len(obj) > 0 and isinstance(obj[0], torch.Tensor):
        return obj[0]
    raise TypeError(f"expected Tensor or tuple starting with Tensor from decoder layer, got {type(obj).__name__}")


def compute_weight_l2_channel_scores(model: nn.Module) -> torch.Tensor:
    """Data-free fallback: per-layer L2 norm score of SwiGLU channels [L, inter]."""
    lm = _get_language_model(model)
    rows: list[torch.Tensor] = []
    for layer in lm.layers:
        _, _, _, w1, w3, w2 = _get_swiglu_triplet(layer)
        # w1: [inter, d], w3: [inter, d], w2: [d, inter]
        s_gate = w1.weight.detach().float().pow(2).sum(dim=1).sqrt()
        s_up = w3.weight.detach().float().pow(2).sum(dim=1).sqrt()
        s_down = w2.weight.detach().float().pow(2).sum(dim=0).sqrt()
        rows.append((s_gate * s_up * s_down).cpu())
    return torch.stack(rows, dim=0)


class MinitronImportanceScorer:
    """Collects Block-Influence (1 - cos(h_in, h_out)) per LM layer and
    SwiGLU gated-activation L2 importance per channel across calibration batches.
    """

    def __init__(self, model: nn.Module, score_mode: str = "act_l2", eps: float = 1e-8) -> None:
        if score_mode not in ("act_l2", "weight_l2", "act_x_weight"):
            raise ValueError(f"invalid score_mode: {score_mode!r}")
        self.model = model
        self.lm = _get_language_model(model)
        self.layer_types = _get_layer_types(model)
        self.score_mode = score_mode
        self.eps = float(eps)

        text_cfg = _get_text_config(model)
        n_layers = len(self.lm.layers)
        _, _, _, w1_0, _, _ = _get_swiglu_triplet(self.lm.layers[0])
        self.intermediate_size = int(getattr(text_cfg, "intermediate_size", w1_0.out_features))
        if w1_0.out_features != self.intermediate_size:
            raise ValueError(
                f"layer 0 MLP out_features={w1_0.out_features} != text_config.intermediate_size={self.intermediate_size}"
            )

        self._bi_sum = torch.zeros(n_layers, dtype=torch.float64)
        self._bi_count = torch.zeros(n_layers, dtype=torch.float64)
        self._ch_sq_sum = torch.zeros((n_layers, self.intermediate_size), dtype=torch.float64)
        self._ch_count = torch.zeros(n_layers, dtype=torch.float64)
        self._current_mask: torch.Tensor | None = None
        self._handles: list[Any] = []

    def _flatten_valid_tokens(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Flatten [B, S, D] (or [B, D]) to [N_valid, D] float32."""
        if x.ndim == 2:
            if mask is not None and mask.shape == (x.shape[0],):
                return x[mask.bool()].float()
            return x.float()
        if x.ndim != 3:
            return x.reshape(-1, x.shape[-1]).float()
        if mask is not None and mask.ndim == 2 and mask.shape == x.shape[:2]:
            return x[mask.bool()].float()
        return x.reshape(-1, x.shape[-1]).float()

    def _make_layer_hook(self, layer_idx: int) -> Callable[..., None]:
        def hook(_mod: nn.Module, inputs: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            raw_in = inputs[0] if inputs else kwargs.get("hidden_states")
            if raw_in is None:
                return
            h_in = _extract_hidden_tensor(raw_in).detach()
            h_out = _extract_hidden_tensor(output).detach()
            vi = self._flatten_valid_tokens(h_in, self._current_mask)
            vo = self._flatten_valid_tokens(h_out, self._current_mask)
            if vi.shape[0] == 0:
                return
            # Compute token-wise cosine similarity; handle dead/zero vectors cleanly.
            dot = (vi * vo).sum(dim=-1)
            ni = vi.norm(dim=-1)
            no = vo.norm(dim=-1)
            denom = (ni * no).clamp_min(self.eps)
            cos = (dot / denom).clamp(-1.0, 1.0)
            # If both input and output are near-zero, layer is effectively identity (BI=0).
            both_zero = (ni < self.eps) & (no < self.eps)
            cos = torch.where(both_zero, torch.ones_like(cos), cos)
            bi = 1.0 - cos
            self._bi_sum[layer_idx] += bi.double().sum().cpu()
            self._bi_count[layer_idx] += float(bi.numel())

        return hook

    def _make_mlp_down_pre_hook(self, layer_idx: int) -> Callable[..., None]:
        def pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            # Input to w2/down_proj is exact SwiGLU activation z = silu(w1(x)) * w3(x).
            z = inputs[0].detach()
            vz = self._flatten_valid_tokens(z, self._current_mask)
            if vz.shape[0] == 0:
                return
            self._ch_sq_sum[layer_idx] += vz.double().pow(2).sum(dim=0).cpu()
            self._ch_count[layer_idx] += float(vz.shape[0])

        return pre_hook

    def __enter__(self) -> "MinitronImportanceScorer":
        self._handles.clear()
        for idx, layer in enumerate(self.lm.layers):
            self._handles.append(layer.register_forward_hook(self._make_layer_hook(idx), with_kwargs=True))
            _, _, _, _, _, w2 = _get_swiglu_triplet(layer)
            self._handles.append(w2.register_forward_pre_hook(self._make_mlp_down_pre_hook(idx)))
        return self

    def __exit__(self, *_exc: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._current_mask = None

    @torch.no_grad()
    def observe_batch(
        self,
        forward_fn: Callable[[Mapping[str, Any]], Any],
        batch: Mapping[str, Any],
        attention_mask_key: str = "attention_mask",
    ) -> None:
        mask = batch.get(attention_mask_key)
        self._current_mask = mask if isinstance(mask, torch.Tensor) else None
        try:
            forward_fn(batch)
        finally:
            self._current_mask = None

    @torch.no_grad()
    def score_dataset(
        self,
        batches: Iterable[Mapping[str, Any]],
        forward_fn: Callable[[Mapping[str, Any]], Any],
        max_batches: int | None = None,
        attention_mask_key: str = "attention_mask",
    ) -> ImportanceReport:
        was_training = self.model.training
        self.model.eval()
        try:
            with self:
                for b_idx, batch in enumerate(batches):
                    if max_batches is not None and b_idx >= max_batches:
                        break
                    self.observe_batch(forward_fn, batch, attention_mask_key=attention_mask_key)
        finally:
            if was_training:
                self.model.train()
        return self.finalize()

    def finalize(self) -> ImportanceReport:
        bi = (self._bi_sum / self._bi_count.clamp_min(1.0)).float().tolist()
        ch_l2 = (self._ch_sq_sum / self._ch_count.clamp_min(1.0).unsqueeze(1)).sqrt().float()
        if self.score_mode == "weight_l2" or float(self._ch_count.sum().item()) == 0.0:
            ch_scores = compute_weight_l2_channel_scores(self.model)
        elif self.score_mode == "act_x_weight":
            ch_scores = ch_l2 * compute_weight_l2_channel_scores(self.model)
        else:
            ch_scores = ch_l2
        tokens_seen = int(self._bi_count[0].item()) if self._bi_count.numel() > 0 else 0
        return ImportanceReport(
            layer_types=list(self.layer_types),
            block_influence=bi,
            per_layer_channel_scores=ch_scores,
            num_tokens_seen=tokens_seen,
            score_mode=self.score_mode,
        )


# ---------------------------------------------------------------------------
# Pruning plan selection & dense structured slicing
# ---------------------------------------------------------------------------


def get_protected_layers(layer_types: list[str], cfg: PruneConfig) -> set[int]:
    n = len(layer_types)
    protected: set[int] = set(int(i) for i in cfg.protected_layer_indices if 0 <= int(i) < n)
    if cfg.protect_first_last and n > 0:
        protected.add(0)
        protected.add(n - 1)
    for i, lt in enumerate(layer_types):
        if cfg.protect_gqa and lt == "full_attention":
            protected.add(i)
        if cfg.protect_sliding and lt == "sliding_attention":
            protected.add(i)
    return protected


def align_channel_count(target: int, max_channels: int, align: int, min_channels: int) -> int:
    """Round target down to nearest multiple of `align`, bounded in [min_c, max_channels]."""
    min_c = min(min_channels, max_channels)
    if target >= max_channels:
        return max_channels
    aligned = max(align, (int(target) // align) * align)
    aligned = max(min_c, min(aligned, max_channels))
    # If rounding dropped slightly below min_c while max_channels is smaller, clamp.
    return min(aligned, max_channels)


def select_prune_plan(
    report: ImportanceReport,
    cfg: PruneConfig,
) -> PrunePlan:
    """Pick layers to drop (lowest Block-Influence subject to constraints) and
    uniform dense SwiGLU channels to keep across surviving layers.
    """
    layer_types = list(report.layer_types)
    n_layers = len(layer_types)
    if len(report.block_influence) != n_layers:
        raise ValueError("block_influence length does not match layer_types length")
    old_inter = int(report.per_layer_channel_scores.shape[1])

    protected = get_protected_layers(layer_types, cfg)
    prunable = [i for i in range(n_layers) if i not in protected]

    # Determine exact layer drop count.
    if cfg.n_layers_to_prune > 0:
        n_drop = cfg.n_layers_to_prune
    elif cfg.layer_prune_ratio is not None and cfg.layer_prune_ratio > 0.0:
        n_drop = int(round(len(prunable) * cfg.layer_prune_ratio))
    else:
        n_drop = 0

    if n_drop > len(prunable):
        raise ValueError(
            f"requested pruning {n_drop} layers, but only {len(prunable)} layers are prunable "
            f"(protected={sorted(protected)})"
        )

    # Sort prunable layers by (Block-Influence ascending, layer_idx ascending).
    ranked = sorted(prunable, key=lambda idx: (float(report.block_influence[idx]), idx))
    total_conv = sum(1 for lt in layer_types if lt == "conv")
    conv_kept = total_conv
    pruned: list[int] = []
    for idx in ranked:
        if len(pruned) >= n_drop:
            break
        if layer_types[idx] == "conv" and (conv_kept - 1) < cfg.min_conv_layers:
            continue
        pruned.append(idx)
        if layer_types[idx] == "conv":
            conv_kept -= 1

    if len(pruned) < n_drop:
        raise ValueError(
            f"could only prune {len(pruned)}/{n_drop} layers while respecting min_conv_layers={cfg.min_conv_layers}"
        )

    pruned_set = set(pruned)
    kept_layers = [i for i in range(n_layers) if i not in pruned_set]
    new_layer_types = [layer_types[i] for i in kept_layers]

    # Determine dense target intermediate_size.
    if cfg.new_intermediate_size is not None:
        raw_target = int(cfg.new_intermediate_size)
    elif cfg.channel_prune_ratio > 0.0:
        raw_target = int(round(old_inter * (1.0 - cfg.channel_prune_ratio)))
    else:
        raw_target = old_inter

    new_inter = align_channel_count(raw_target, old_inter, cfg.channel_align, cfg.min_intermediate_size)

    # Select top-new_inter SwiGLU channels independently per surviving layer
    # (SwiGLU intermediate channels have zero cross-layer correspondence).
    kept_channels_by_layer: dict[int, torch.Tensor] = {}
    if new_inter == old_inter:
        full_idx = torch.arange(old_inter, dtype=torch.long)
        for old_idx in kept_layers:
            kept_channels_by_layer[old_idx] = full_idx.clone()
    else:
        for old_idx in kept_layers:
            layer_scores = report.per_layer_channel_scores[old_idx].float()  # [old_inter]
            _, topk_idx = torch.topk(layer_scores, k=new_inter, largest=True, sorted=False)
            kept_channels_by_layer[old_idx] = torch.sort(topk_idx).values.long().cpu()

    return PrunePlan(
        kept_layers=kept_layers,
        pruned_layers=sorted(pruned),
        protected_layers=sorted(protected),
        old_layer_types=layer_types,
        new_layer_types=new_layer_types,
        old_intermediate_size=old_inter,
        new_intermediate_size=new_inter,
        kept_channels_by_layer=kept_channels_by_layer,
    )


def _slice_linear_rows(lin: nn.Linear, row_idx: torch.Tensor) -> nn.Linear:
    idx = row_idx.to(device=lin.weight.device, dtype=torch.long)
    new_lin = nn.Linear(
        in_features=lin.in_features,
        out_features=int(idx.numel()),
        bias=lin.bias is not None,
        device=lin.weight.device,
        dtype=lin.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(lin.weight.index_select(0, idx))
        if lin.bias is not None and new_lin.bias is not None:
            new_lin.bias.copy_(lin.bias.index_select(0, idx))
    return new_lin


def _slice_linear_cols(lin: nn.Linear, col_idx: torch.Tensor) -> nn.Linear:
    idx = col_idx.to(device=lin.weight.device, dtype=torch.long)
    new_lin = nn.Linear(
        in_features=int(idx.numel()),
        out_features=lin.out_features,
        bias=lin.bias is not None,
        device=lin.weight.device,
        dtype=lin.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(lin.weight.index_select(1, idx))
        if lin.bias is not None and new_lin.bias is not None:
            new_lin.bias.copy_(lin.bias)
    return new_lin


def _build_summary(
    plan: PrunePlan,
    active_before: int,
    active_after: int,
) -> PruneSummary:
    saved = active_before - active_after
    pct = (100.0 * saved / max(1, active_before))
    return PruneSummary(
        kept_layers=list(plan.kept_layers),
        pruned_layers=list(plan.pruned_layers),
        protected_layers=list(plan.protected_layers),
        old_layer_types=list(plan.old_layer_types),
        new_layer_types=list(plan.new_layer_types),
        old_intermediate_size=plan.old_intermediate_size,
        new_intermediate_size=plan.new_intermediate_size,
        active_lm_params_before=active_before,
        active_lm_params_after=active_after,
        params_saved=saved,
        pct_lm_params_saved=round(pct, 3),
        active_lm_bf16_mb_before=round(active_before * BF16_BYTES_PER_PARAM / 1e6, 2),
        active_lm_bf16_mb_after=round(active_after * BF16_BYTES_PER_PARAM / 1e6, 2),
        active_lm_q4_mb_before=round(active_before * Q4_0_BYTES_PER_PARAM / 1e6, 2),
        active_lm_q4_mb_after=round(active_after * Q4_0_BYTES_PER_PARAM / 1e6, 2),
        est_bs1_q4_ms_256gbs_before=round(estimate_gfx1151_ms(active_before, Q4_0_BYTES_PER_PARAM, 256.0), 3),
        est_bs1_q4_ms_256gbs_after=round(estimate_gfx1151_ms(active_after, Q4_0_BYTES_PER_PARAM, 256.0), 3),
        est_bs1_q4_ms_210gbs_before=round(estimate_gfx1151_ms(active_before, Q4_0_BYTES_PER_PARAM, 210.0), 3),
        est_bs1_q4_ms_210gbs_after=round(estimate_gfx1151_ms(active_after, Q4_0_BYTES_PER_PARAM, 210.0), 3),
        est_bs1_q4_ms_188gbs_before=round(estimate_gfx1151_ms(active_before, Q4_0_BYTES_PER_PARAM, 188.0), 3),
        est_bs1_q4_ms_188gbs_after=round(estimate_gfx1151_ms(active_after, Q4_0_BYTES_PER_PARAM, 188.0), 3),
        est_bs1_bf16_ms_256gbs_before=round(estimate_gfx1151_ms(active_before, BF16_BYTES_PER_PARAM, 256.0), 3),
        est_bs1_bf16_ms_256gbs_after=round(estimate_gfx1151_ms(active_after, BF16_BYTES_PER_PARAM, 256.0), 3),
        est_bs1_bf16_ms_210gbs_before=round(estimate_gfx1151_ms(active_before, BF16_BYTES_PER_PARAM, 210.0), 3),
        est_bs1_bf16_ms_210gbs_after=round(estimate_gfx1151_ms(active_after, BF16_BYTES_PER_PARAM, 210.0), 3),
    )


def prune_lfm3_vl_model(
    model: nn.Module,
    plan: PrunePlan,
    copy_model: bool = False,
) -> tuple[nn.Module, PruneSummary]:
    """Apply a dense structured PrunePlan to an LFM3-VL (or Lfm3Model) instance.

    - Slices surviving SwiGLU MLPs densely (zero sparse masks).
    - Re-indexes surviving layers contiguously 0..K-1 and updates `layer_idx`
      on every `self_attn` and `conv` submodule.
    - Updates `text_config.num_hidden_layers`, `layer_types`, `intermediate_size`
      and calls `validate_architecture()` if present.
    - Leaves `vision_tower`, `multi_modal_projector`, `embed_tokens`, and heads untouched.
    """
    target = copy.deepcopy(model) if copy_model else model
    active_before = _count_active_lm_params(target)
    lm = _get_language_model(target)
    text_cfg = _get_text_config(target)

    # Validate plan matches model geometry.
    if len(lm.layers) != len(plan.old_layer_types):
        raise ValueError(f"model has {len(lm.layers)} layers, plan expects {len(plan.old_layer_types)}")
    new_inter = int(plan.new_intermediate_size)
    for old_idx in plan.kept_layers:
        if old_idx not in plan.kept_channels_by_layer:
            raise ValueError(f"missing kept_channels_by_layer entry for surviving layer {old_idx}")
        if int(plan.kept_channels_by_layer[old_idx].numel()) != new_inter:
            raise ValueError(
                f"kept_channels_by_layer[{old_idx}] length "
                f"{int(plan.kept_channels_by_layer[old_idx].numel())} != new_intermediate_size {new_inter}"
            )

    kept_modules: list[nn.Module] = []
    slice_channels = new_inter < plan.old_intermediate_size
    for new_idx, old_idx in enumerate(plan.kept_layers):
        layer = lm.layers[old_idx]
        if slice_channels:
            ch_idx = plan.kept_channels_by_layer[old_idx]
            mlp = _get_mlp_module(layer)
            g_name, u_name, d_name, w_gate, w_up, w_down = _get_swiglu_triplet(layer)
            setattr(mlp, g_name, _slice_linear_rows(w_gate, ch_idx))
            setattr(mlp, u_name, _slice_linear_rows(w_up, ch_idx))
            setattr(mlp, d_name, _slice_linear_cols(w_down, ch_idx))

        # Re-bind sequential layer_idx for KV/conv caches and operator metadata.
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx
        for sub_name in ("self_attn", "conv"):
            sub = getattr(layer, sub_name, None)
            if sub is not None and hasattr(sub, "layer_idx"):
                sub.layer_idx = new_idx
        kept_modules.append(layer)

    lm.layers = nn.ModuleList(kept_modules)

    # Update config cleanly.
    text_cfg.num_hidden_layers = len(plan.new_layer_types)
    text_cfg.layer_types = list(plan.new_layer_types)
    text_cfg.intermediate_size = new_inter
    if hasattr(text_cfg, "validate_architecture"):
        text_cfg.validate_architecture()

    # Keep lm.config synchronized if it is a distinct config object.
    lm_cfg = getattr(lm, "config", None)
    if lm_cfg is not None and lm_cfg is not text_cfg:
        lm_cfg.num_hidden_layers = len(plan.new_layer_types)
        lm_cfg.layer_types = list(plan.new_layer_types)
        lm_cfg.intermediate_size = new_inter
        if hasattr(lm_cfg, "validate_architecture"):
            lm_cfg.validate_architecture()

    # Verify rotary embedding stays valid for remaining attention types.
    rotary = getattr(lm, "rotary_emb", None)
    if rotary is not None and hasattr(rotary, "layer_types"):
        surviving_attn = sorted(set(plan.new_layer_types) & set(getattr(text_cfg, "rope_parameters", {}) or {}))
        rotary.layer_types = surviving_attn

    active_after = _count_active_lm_params(target)
    summary = _build_summary(plan, active_before, active_after)
    return target, summary


# ---------------------------------------------------------------------------
# Strict export & reload parity verification
# ---------------------------------------------------------------------------


def _dealias_state_dict(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return contiguous CPU tensors with strictly unique storage pointers.

    safetensors.torch.save_file rejects tied/aliased tensors (e.g., tied lm_head.weight
    and model.language_model.embed_tokens.weight) with `RuntimeError: Some tensors share memory`.
    """
    out: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for k, v in tensors.items():
        t = v.detach().cpu().contiguous()
        if t.numel() > 0:
            ptr = t.data_ptr()
            if ptr in seen_ptrs:
                t = t.clone()
                ptr = t.data_ptr()
            seen_ptrs.add(ptr)
        out[k] = t
    return out


def _save_safetensors_compat(tensors: Mapping[str, torch.Tensor], path: Path, metadata: dict[str, str] | None = None) -> None:
    """Use safetensors.torch when installed; otherwise write spec-compliant safetensors directly."""
    unique_tensors = _dealias_state_dict(tensors)
    try:
        from safetensors.torch import save_file

        save_file(unique_tensors, str(path), metadata=metadata)
        return
    except ModuleNotFoundError:
        pass

    import ctypes

    torch_to_st = {
        torch.bool: "BOOL",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.int16: "I16",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float64: "F64",
    }
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    blobs: list[bytes] = []
    offset = 0
    for k in sorted(unique_tensors.keys()):
        t = unique_tensors[k]
        st_dt = torch_to_st.get(t.dtype)
        if st_dt is None:
            raise ValueError(f"unsupported dtype for safetensors export: {t.dtype} (key={k})")
        nbytes = t.numel() * t.element_size()
        raw = b"" if nbytes == 0 else ctypes.string_at(t.data_ptr(), nbytes)
        header[k] = {"dtype": st_dt, "shape": list(t.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


def _load_safetensors_compat(path: Path) -> dict[str, torch.Tensor]:
    """Use safetensors.torch when installed; otherwise read spec-compliant safetensors directly."""
    try:
        from safetensors.torch import load_file

        return load_file(str(path))
    except ModuleNotFoundError:
        pass

    st_to_torch = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }
    out: dict[str, torch.Tensor] = {}
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        header.pop("__metadata__", None)
        data_start = 8 + hlen
        for k, meta in header.items():
            dt = st_to_torch[meta["dtype"]]
            s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            f.seek(data_start + s)
            raw = bytearray(f.read(e - s))
            if len(raw) == 0:
                t = torch.empty(meta["shape"], dtype=dt)
            else:
                t = torch.frombuffer(raw, dtype=dt).reshape(meta["shape"]).clone()
            out[k] = t
    return out


def export_pruned_strict(
    model: nn.Module,
    output_dir: str | Path,
    summary: PruneSummary,
    source_merged_dir: str | Path | None = None,
    drop_duplicate_tied_lm_head: bool = False,
) -> dict[str, Any]:
    """Export pruned model config + safetensors + prune_report.json strictly.

    If `source_merged_dir` is provided, copies custom LFM3 modeling/tokenizer files
    (and sibling action_heads/simcc/head_config if present) without modifying source.
    """
    out = Path(output_dir)
    lm_out = out / "merged_lfm3_vl_2b"
    lm_out.mkdir(parents=True, exist_ok=True)

    # Copy auxiliary HF/tokenizer/modeling code files from source checkpoint.
    if source_merged_dir is not None:
        src_root = Path(source_merged_dir)
        src_lm = src_root / "merged_lfm3_vl_2b" if (src_root / "merged_lfm3_vl_2b").is_dir() else src_root
        for item in src_lm.iterdir():
            if item.is_file() and item.name not in ("model.safetensors", "config.json"):
                shutil.copy2(item, lm_out / item.name)
        for head_file in ("action_heads.fp16.safetensors", "simcc_aux_head.fp16.pt", "head_config.json"):
            hp = src_root / head_file
            if hp.is_file():
                shutil.copy2(hp, out / head_file)

    # Save updated config.json.
    cfg = model.config
    if hasattr(cfg, "to_json_file"):
        cfg.to_json_file(str(lm_out / "config.json"))
    else:
        cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(vars(cfg))
        (lm_out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    # Save contiguous CPU safetensors state dict with unique data_ptr() per tensor.
    filtered: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if drop_duplicate_tied_lm_head and k == "lm_head.weight" and getattr(_get_text_config(model), "tie_word_embeddings", True):
            continue
        filtered[k] = v
    sd = _dealias_state_dict(filtered)
    _save_safetensors_compat(sd, lm_out / "model.safetensors", metadata={"format": "pt", "pruner": "executioner_minitron_v1"})

    report = {
        "mode": "minitron_structured_prune_export",
        "num_tensors": len(sd),
        "dropped_duplicate_lm_head": bool(drop_duplicate_tied_lm_head),
        "summary": summary.to_dict(),
    }
    (out / "prune_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def verify_reload_parity(
    model: nn.Module,
    model_factory: Callable[[dict[str, Any]], nn.Module],
    exported_dir: str | Path,
) -> dict[str, Any]:
    """Instantiate a fresh model from exported config.json, strict-load safetensors,
    and verify zero max_abs_diff across every tensor.
    """
    root = Path(exported_dir)
    lm_dir = root / "merged_lfm3_vl_2b" if (root / "merged_lfm3_vl_2b").is_dir() else root
    cfg_dict = json.loads((lm_dir / "config.json").read_text(encoding="utf-8"))
    sd = _load_safetensors_compat(lm_dir / "model.safetensors")

    reloaded = model_factory(cfg_dict)
    missing, unexpected = reloaded.load_state_dict(sd, strict=False)
    # Only allow missing lm_head.weight when tie_word_embeddings is True.
    tie = bool(cfg_dict.get("text_config", cfg_dict).get("tie_word_embeddings", False))
    allowed_missing = {"lm_head.weight"} if tie else set()
    real_missing = [k for k in missing if k not in allowed_missing]
    if real_missing or unexpected:
        raise RuntimeError(f"strict reload mismatch: missing={real_missing}, unexpected={unexpected}")

    orig_sd = model.state_dict()
    reloaded_sd = reloaded.state_dict()
    max_diff = 0.0
    checked = 0
    non_finite_keys: list[str] = []
    for k, v in sd.items():
        if k in orig_sd and k in reloaded_sd:
            t_orig = orig_sd[k].detach().cpu().float()
            t_rel = reloaded_sd[k].detach().cpu().float()
            if (not torch.isfinite(t_orig).all()) or (not torch.isfinite(t_rel).all()):
                non_finite_keys.append(k)
                checked += 1
                continue
            d = (t_orig - t_rel).abs().max().item()
            if not math.isfinite(d):
                non_finite_keys.append(k)
            elif d > max_diff:
                max_diff = float(d)
            checked += 1

    if non_finite_keys:
        return {
            "passed": False,
            "checked_tensors": checked,
            "max_abs_diff": float("nan"),
            "non_finite_keys": non_finite_keys[:10],
        }
    return {"passed": max_diff == 0.0, "checked_tensors": checked, "max_abs_diff": max_diff}


# ---------------------------------------------------------------------------
# Soft-logit / pointer-KL distillation recovery loss
# ---------------------------------------------------------------------------


def _masked_kl_div(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample T^2 * KL(softmax(t/T) || softmax(s/T)) with strict mask exclusion.

    Returns shape [B] float32. Masked positions contribute 0 to softmax denominator
    and 0 to KL sum (no -1e4 leakage into probability tails).
    """
    t = float(temperature)
    s_scaled = student_logits.float() / t
    t_scaled = teacher_logits.float() / t
    if mask is not None:
        m = mask.bool()
        s_scaled = s_scaled.masked_fill(~m, -1e9)
        t_scaled = t_scaled.masked_fill(~m, -1e9)
    log_ps = F.log_softmax(s_scaled, dim=-1)
    log_pt = F.log_softmax(t_scaled, dim=-1)
    pt = log_pt.exp()
    if mask is not None:
        m_f = mask.float()
        kl = (pt * (log_pt - log_ps) * m_f).sum(dim=-1)
    else:
        kl = (pt * (log_pt - log_ps)).sum(dim=-1)
    return kl.clamp_min(0.0) * (t * t)


def _simcc_gaussian_kl_per_sample(
    logits_x: torch.Tensor,
    logits_y: torch.Tensor,
    target_xy_norm1000: torch.Tensor,
    sigma_bins: float = 2.0,
) -> torch.Tensor:
    """Per-sample 1D marginal Gaussian KL loss matching SimCCAuxHead."""
    nx = logits_x.shape[-1]
    ny = logits_y.shape[-1]
    bx = torch.arange(nx, device=logits_x.device, dtype=torch.float32)
    by = torch.arange(ny, device=logits_y.device, dtype=torch.float32)

    mux = (target_xy_norm1000[:, 0].float().clamp(0.0, 1000.0) / 1000.0) * float(nx - 1)
    muy = (target_xy_norm1000[:, 1].float().clamp(0.0, 1000.0) / 1000.0) * float(ny - 1)

    tx = torch.exp(-0.5 * ((bx.unsqueeze(0) - mux.unsqueeze(1)) / sigma_bins).pow(2))
    tx = tx / tx.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    ty = torch.exp(-0.5 * ((by.unsqueeze(0) - muy.unsqueeze(1)) / sigma_bins).pow(2))
    ty = ty / ty.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    kl_x = (tx * (tx.clamp_min(1e-12).log() - F.log_softmax(logits_x.float(), dim=-1))).sum(dim=-1)
    kl_y = (ty * (ty.clamp_min(1e-12).log() - F.log_softmax(logits_y.float(), dim=-1))).sum(dim=-1)
    return 0.5 * (kl_x + kl_y)


class DistillationLoss(nn.Module):
    """Dense teacher -> student recovery loss for pruned executioner models.

    Distills:
      1. pointer_logits over all M patches (masked KL * T^2, zeroed on hard negatives)
      2. simcc_x / simcc_y 1D marginal distributions (KL * T^2, zeroed on hard negatives)
      3. present_logit (soft BCE with matching temperature scaling s/T vs sig(t/T),
         MSE, or both, active on ALL valid positive + negative samples)
      4. optional hidden-state cosine alignment (1 - cos(h_s, h_t))
      5. optional subpatch_xy L1 distillation
      6. optional hard GT grounding anchor (pointer CE + SimCC Gaussian KL + present BCE)
    """

    def __init__(self, cfg: DistillConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else DistillConfig()

    def forward(
        self,
        student_out: Mapping[str, torch.Tensor | None],
        teacher_out: Mapping[str, torch.Tensor | None],
        batch: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        cfg = self.cfg
        t = float(cfg.temperature)

        # Resolve base / positive masks cleanly.
        ref = student_out.get("pointer_logits")
        if ref is None:
            ref = student_out.get("present_logit")
        if ref is None:
            ref = student_out.get("simcc_x")
        if ref is None:
            raise ValueError("student_out must contain at least one of pointer_logits, present_logit, simcc_x")
        b_size = int(ref.shape[0])
        device = ref.device

        if batch is not None and "sample_weight" in batch:
            base_w = batch["sample_weight"].float().to(device)
        else:
            base_w = torch.ones(b_size, dtype=torch.float32, device=device)

        if batch is not None and "present_target" in batch:
            pres_tgt = batch["present_target"].float().clamp(0.0, 1.0).to(device)
        else:
            pres_tgt = (base_w > 0.0).to(torch.float32)

        pos_w = base_w * pres_tgt
        all_denom = base_w.sum().clamp_min(1.0)
        pos_denom = pos_w.sum().clamp_min(1.0)
        has_pos = (pos_w.sum() > 0.0).to(torch.float32)

        patch_mask = batch.get("patch_mask") if batch is not None else None
        if patch_mask is not None:
            patch_mask = patch_mask.to(device)

        total = torch.zeros((), dtype=torch.float32, device=device)
        parts: dict[str, torch.Tensor] = {}

        # 1. Dense KL over all M pointer logits (positive crops only).
        s_ptr = student_out.get("pointer_logits")
        t_ptr = teacher_out.get("pointer_logits")
        if s_ptr is not None and t_ptr is not None and cfg.pointer_kl_weight > 0.0:
            kl_ptr_per = _masked_kl_div(s_ptr, t_ptr.detach(), t, mask=patch_mask)
            l_ptr_kl = ((kl_ptr_per * pos_w).sum() / pos_denom) * has_pos
            total = total + float(cfg.pointer_kl_weight) * l_ptr_kl
            parts["pointer_kl"] = l_ptr_kl

        # 2. Dense KL over SimCC X/Y distributions (positive crops only).
        s_sx, s_sy = student_out.get("simcc_x"), student_out.get("simcc_y")
        t_sx, t_sy = teacher_out.get("simcc_x"), teacher_out.get("simcc_y")
        if (
            s_sx is not None
            and s_sy is not None
            and t_sx is not None
            and t_sy is not None
            and cfg.simcc_kl_weight > 0.0
        ):
            kl_sx = _masked_kl_div(s_sx, t_sx.detach(), t)
            kl_sy = _masked_kl_div(s_sy, t_sy.detach(), t)
            l_simcc_kl = ((0.5 * (kl_sx + kl_sy) * pos_w).sum() / pos_denom) * has_pos
            total = total + float(cfg.simcc_kl_weight) * l_simcc_kl
            parts["simcc_kl"] = l_simcc_kl

        # 3. present_logit distillation (ALL valid positive + negative samples).
        s_pres = student_out.get("present_logit")
        t_pres = teacher_out.get("present_logit")
        if s_pres is not None and t_pres is not None and cfg.present_loss_weight > 0.0:
            s_p = s_pres.float()
            t_p = t_pres.detach().float()
            if cfg.present_loss_mode in ("bce", "both"):
                # Bernoulli KL: T^2 * (BCE(s/T, sig(t/T)) - BCE(t/T, sig(t/T))).
                # Exact same gradient w.r.t. student logit as soft BCE, with exact 0.0 minimum at s == t.
                t_prob = torch.sigmoid(t_p / t)
                bce_st = F.binary_cross_entropy_with_logits(s_p / t, t_prob, reduction="none")
                bce_tt = F.binary_cross_entropy_with_logits(t_p / t, t_prob, reduction="none")
                bce_per = (bce_st - bce_tt).clamp_min(0.0) * (t * t)
                l_pres_bce = (bce_per * base_w).sum() / all_denom
            else:
                l_pres_bce = torch.zeros((), dtype=torch.float32, device=device)
            if cfg.present_loss_mode in ("mse", "both"):
                mse_per = (s_p - t_p).pow(2)
                l_pres_mse = (mse_per * base_w).sum() / all_denom
            else:
                l_pres_mse = torch.zeros((), dtype=torch.float32, device=device)

            if cfg.present_loss_mode == "bce":
                l_pres = l_pres_bce
            elif cfg.present_loss_mode == "mse":
                l_pres = l_pres_mse
            else:
                l_pres = 0.5 * (l_pres_bce + l_pres_mse)
            total = total + float(cfg.present_loss_weight) * l_pres
            parts["present_distill"] = l_pres

        # 4. Optional subpatch_xy L1 distillation (positive crops only).
        s_sub = student_out.get("subpatch_xy")
        t_sub = teacher_out.get("subpatch_xy")
        if s_sub is not None and t_sub is not None and cfg.subpatch_l1_weight > 0.0:
            l1_per = (s_sub.float() - t_sub.detach().float()).abs().mean(dim=-1)
            l_sub = ((l1_per * pos_w).sum() / pos_denom) * has_pos
            total = total + float(cfg.subpatch_l1_weight) * l_sub
            parts["subpatch_l1"] = l_sub

        # 5. Optional hidden-state cosine alignment (act_hidden and/or patch_tokens).
        if cfg.hidden_cos_weight > 0.0:
            cos_terms: list[torch.Tensor] = []
            s_ah, t_ah = student_out.get("act_hidden"), teacher_out.get("act_hidden")
            if s_ah is not None and t_ah is not None:
                c_ah = 1.0 - F.cosine_similarity(s_ah.float(), t_ah.detach().float(), dim=-1, eps=1e-8)
                cos_terms.append((c_ah * base_w).sum() / all_denom)
            s_pt, t_pt = student_out.get("patch_tokens"), teacher_out.get("patch_tokens")
            if s_pt is not None and t_pt is not None:
                c_pt = 1.0 - F.cosine_similarity(s_pt.float(), t_pt.detach().float(), dim=-1, eps=1e-8)
                if patch_mask is not None and patch_mask.shape == c_pt.shape:
                    pm = patch_mask.float()
                    c_pt_b = (c_pt * pm).sum(dim=-1) / pm.sum(dim=-1).clamp_min(1.0)
                else:
                    c_pt_b = c_pt.mean(dim=-1)
                cos_terms.append((c_pt_b * base_w).sum() / all_denom)
            if cos_terms:
                l_cos = sum(cos_terms) / float(len(cos_terms))
                total = total + float(cfg.hidden_cos_weight) * l_cos
                parts["hidden_cos"] = l_cos

        # 6. Optional hard GT grounding anchor.
        if batch is not None and cfg.gt_anchor_weight > 0.0:
            gt_total = torch.zeros((), dtype=torch.float32, device=device)
            ptr_target = batch["pointer_idx"] if "pointer_idx" in batch else batch.get("target_patch_idx")
            if s_ptr is not None and ptr_target is not None and cfg.gt_pointer_ce_weight > 0.0:
                s_for_ce = s_ptr.float()
                if patch_mask is not None:
                    s_for_ce = s_for_ce.masked_fill(~patch_mask.bool(), -1e9)
                ce_per = F.cross_entropy(s_for_ce, ptr_target.long().to(device), reduction="none")
                l_gt_ce = ((ce_per * pos_w).sum() / pos_denom) * has_pos
                gt_total = gt_total + float(cfg.gt_pointer_ce_weight) * l_gt_ce
                parts["gt_pointer_ce"] = l_gt_ce
            if (
                s_sx is not None
                and s_sy is not None
                and "target_point_norm1000" in batch
                and cfg.gt_simcc_kl_weight > 0.0
            ):
                s_kl_per = _simcc_gaussian_kl_per_sample(
                    s_sx, s_sy, batch["target_point_norm1000"].to(device), sigma_bins=cfg.simcc_sigma_bins
                )
                l_gt_simcc = ((s_kl_per * pos_w).sum() / pos_denom) * has_pos
                gt_total = gt_total + float(cfg.gt_simcc_kl_weight) * l_gt_simcc
                parts["gt_simcc_kl"] = l_gt_simcc
            if s_pres is not None and "present_target" in batch and cfg.gt_present_bce_weight > 0.0:
                bce_gt = F.binary_cross_entropy_with_logits(s_pres.float(), pres_tgt, reduction="none")
                l_gt_pres = (bce_gt * base_w).sum() / all_denom
                gt_total = gt_total + float(cfg.gt_present_bce_weight) * l_gt_pres
                parts["gt_present_bce"] = l_gt_pres
            total = total + float(cfg.gt_anchor_weight) * gt_total
            parts["gt_anchor"] = gt_total

        parts["total"] = total
        return total, parts


def make_shared_vision_fn(
    vl_model: nn.Module,
    *,
    vis_kw_key: str = "vis_kw",
) -> Callable[[Mapping[str, Any]], torch.Tensor]:
    """Build a frozen vision_tower + multi_modal_projector forward shared by teacher and student.

    Because #688 leaves both vision_tower (164.2M) and multi_modal_projector (25.2M) unpruned
    and identical between teacher and student, computing their projected output ONCE per step
    under torch.no_grad() eliminates 100% of duplicate vision compute.
    """
    inner = getattr(vl_model, "model", vl_model)
    vis_tower = getattr(inner, "vision_tower", None)
    mm_proj = getattr(inner, "multi_modal_projector", None)
    if vis_tower is not None and hasattr(vis_tower, "eval"):
        vis_tower.eval()
    if mm_proj is not None and hasattr(mm_proj, "eval"):
        mm_proj.eval()

    def _vision_fn(batch: Mapping[str, Any]) -> torch.Tensor:
        if vis_tower is not None and getattr(vis_tower, "training", False):
            vis_tower.eval()
        if mm_proj is not None and getattr(mm_proj, "training", False):
            mm_proj.eval()
        with torch.no_grad():
            vis_kw = batch.get(vis_kw_key) or {}
            if vis_kw:
                vis_out = inner.vision_tower(
                    pixel_values=batch["pixel_values"],
                    grid_thw=batch["image_grid_thw"],
                    position_ids=vis_kw["image_position_ids"],
                    cu_seqlens=vis_kw["image_cu_seqlens"],
                    max_seqlen=vis_kw["image_max_seqlen"],
                )
            else:
                vis_out = inner.vision_tower(batch["pixel_values"])
            hs = getattr(vis_out, "last_hidden_state", vis_out)
            return inner.multi_modal_projector(hs).detach()

    return _vision_fn


def distill_recovery_loop(
    teacher_fn: Callable[[Mapping[str, Any]], Mapping[str, torch.Tensor | None]],
    student_fn: Callable[[Mapping[str, Any]], Mapping[str, torch.Tensor | None]],
    optimizer: torch.optim.Optimizer,
    batches: Iterable[Mapping[str, Any]],
    loss_fn: DistillationLoss,
    grad_clip: float = 1.0,
    trainable_params: Iterable[nn.Parameter] | None = None,
    *,
    vision_fn: Callable[[Mapping[str, Any]], Any] | None = None,
    shared_vision_key: str = "shared_vision_embeds",
    log_every: int = 10,
    on_log: Callable[[int, dict[str, float]], None] | None = None,
    aggregate_logs: bool = False,
) -> list[dict[str, float]]:
    """Device-agnostic recovery loop (CPU, CUDA A100, or TPU V5E1/V6E1) with zero per-step host sync.

    - Buffers detached device scalar metrics and transfers to CPU in ONE batched sync every
      `log_every` steps (and once at loop end).
    - When `vision_fn` is provided, computes the frozen vision_tower + multi_modal_projector
      features ONCE per batch under torch.no_grad() and attaches them under `shared_vision_key`
      for both `teacher_fn` and `student_fn`.
    """
    history: list[dict[str, float]] = []
    params = list(trainable_params) if trainable_params is not None else None
    interval = max(1, int(log_every))
    buf_keys: list[str] | None = None
    buf_rows: list[list[torch.Tensor]] = []
    buf_steps: list[int] = []

    def _flush_buffer() -> None:
        nonlocal buf_keys, buf_rows, buf_steps
        if not buf_rows or buf_keys is None:
            return
        # Single batched device->host transfer for the entire log interval.
        mat = torch.stack([torch.stack(row) for row in buf_rows], dim=0).cpu().tolist()
        if aggregate_logs:
            n_rows = float(len(mat))
            avg = {k: sum(float(r[j]) for r in mat) / n_rows for j, k in enumerate(buf_keys)}
            history.append(avg)
            if on_log is not None:
                on_log(buf_steps[-1], avg)
        else:
            for r in mat:
                history.append({k: float(r[j]) for j, k in enumerate(buf_keys)})
            if on_log is not None:
                n_rows = float(len(mat))
                avg = {k: sum(float(r[j]) for r in mat) / n_rows for j, k in enumerate(buf_keys)}
                on_log(buf_steps[-1], avg)
        buf_rows = []
        buf_steps = []

    for step_idx, batch in enumerate(batches):
        step_batch: Mapping[str, Any] = batch
        if vision_fn is not None:
            with torch.no_grad():
                shared_vis = vision_fn(batch)
            step_batch = {**batch, shared_vision_key: shared_vis}
        with torch.no_grad():
            t_out = teacher_fn(step_batch)
        s_out = student_fn(step_batch)
        loss, parts = loss_fn(s_out, t_out, batch=step_batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0.0 and params is not None:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        optimizer.step()

        cur_keys = list(parts.keys())
        if buf_keys is None:
            buf_keys = cur_keys
        elif cur_keys != buf_keys:
            _flush_buffer()
            buf_keys = cur_keys
        buf_rows.append([parts[k].detach().float() for k in buf_keys])
        buf_steps.append(step_idx + 1)
        if len(buf_rows) >= interval:
            _flush_buffer()

    _flush_buffer()
    return history


# ---------------------------------------------------------------------------
# CLI entry point (read-only audit / plan inspection / post-v6 execution)
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Minitron-style pruning & distillation harness for LFM3-VL-2B.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("audit", help="Header-only param/MB/gfx1151-roofline audit of merged_strict dir.")
    pa.add_argument("--merged-dir", type=str, required=True)
    pa.add_argument("--json-out", type=str, default=None)

    pp = sub.add_parser("plan-dry-run", help="Show theoretical pruning plan & gfx1151 savings from config.json.")
    pp.add_argument("--merged-dir", type=str, required=True)
    pp.add_argument("--n-layers-to-prune", type=int, default=5)
    pp.add_argument("--new-intermediate-size", type=int, default=5120)
    pp.add_argument("--allow-prune-sliding", action="store_true", default=False)
    pp.add_argument("--no-protect-first-last", action="store_true", default=False)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.cmd == "audit":
        rep = audit_checkpoint_dir(args.merged_dir)
        txt = json.dumps(rep, indent=2)
        if args.json_out:
            Path(args.json_out).write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0
    if args.cmd == "plan-dry-run":
        audit = audit_checkpoint_dir(args.merged_dir)
        ltypes = audit["text_layer_types"]
        inter = int(audit["text_intermediate_size"])
        dummy_bi = [0.1 if lt == "conv" else 0.9 for lt in ltypes]
        dummy_ch = torch.ones((len(ltypes), inter), dtype=torch.float32)
        rep = ImportanceReport(ltypes, dummy_bi, dummy_ch, num_tokens_seen=0, score_mode="dry_run")
        cfg = PruneConfig(
            n_layers_to_prune=args.n_layers_to_prune,
            new_intermediate_size=args.new_intermediate_size,
            protect_gqa=True,
            protect_sliding=not bool(args.allow_prune_sliding),
            protect_first_last=not bool(args.no_protect_first_last),
        )
        plan = select_prune_plan(rep, cfg)
        p_conv = 2048 * 7 + 6144 * 2048 + 2048 * 2048
        p_attn = 2048 * 2048 + 512 * 2048 + 512 * 2048 + 2048 * 2048 + 16 * 2048 + 256
        p_norm = 4 * 2048
        before = sum((p_conv if lt == "conv" else p_attn) + 3 * 2048 * inter + p_norm for lt in ltypes) + 2048
        after = sum((p_conv if lt == "conv" else p_attn) + 3 * 2048 * plan.new_intermediate_size + p_norm for lt in plan.new_layer_types) + 2048
        summary = _build_summary(plan, before, after)
        print(json.dumps(summary.to_dict(), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
