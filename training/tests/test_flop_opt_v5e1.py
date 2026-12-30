"""CPU unit + strict numerical parity tests for V5E1/GPU FLOP optimizations.

Covers all 6 deliverables:
  1. freeze_backbone_steps (no_grad backbone + detached heads + zero backbone step/grad)
  2. spatial_pack wiring + tile-routing sibling packing + HBM-aware ac_mode='auto'
  3. Causal shared-visual-prefix tree packing (K=4 vs K=1 FP32 fwd + bwd parity < 1e-4
     across Lfm3ShortConv(k=7) + full & sliding-window GQA attention + RoPE)
  4. GRPO offline FP16 ref logits + difficulty pre-filter + beta_kl=0 + ppo_epochs=2 clipping
  5. prune_and_distill zero per-step .item() sync + shared frozen vision_tower/projector
  6. Opt-in Cautious Weight Decay (--cautious-wd) in Muon + AdamW update paths
"""

from __future__ import annotations

import ast
import inspect
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import prune_and_distill as pd
import run_v6e_stage_a_v2 as v2
import run_v6e_stage_a_v2_pipeline as pl
import stage_a_data as sad
import stage_a_grpo as grpo
from optim_and_losses import MuonAdamWHybrid, SimCCAuxHead
from train_executioner import ExecutionerActionHeads, ExecutionerConfig


# ---------------------------------------------------------------------------
# Mini LFM3-VL module with ShortConv(k=7) + full & sliding GQA attn + RoPE
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


def _apply_rope(x: torch.Tensor, position_ids: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Apply rotary position embeddings to x [B, H, S, D] using position_ids [B, S]."""
    _, _, _, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    freqs = position_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)  # [B, S, half]
    cos = torch.cos(freqs).unsqueeze(1).to(x.dtype)  # [B, 1, S, half]
    sin = torch.sin(freqs).unsqueeze(1).to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class _MiniShortConv(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 7, pad_mode: str = "manual") -> None:
        super().__init__()
        self.k = kernel_size
        self.pad_mode = pad_mode
        if pad_mode == "manual":
            self.conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model, padding=0, bias=True)
        else:
            self.conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model, padding=kernel_size - 1, bias=True)
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_gate, c_gate, v = self.in_proj(x).transpose(-1, -2).chunk(3, dim=-2)
        bv = b_gate * v
        if self.pad_mode == "manual":
            h = self.conv(F.pad(bv, (self.k - 1, 0)))
        else:
            h = self.conv(bv)[..., : x.shape[1]]
        return self.out_proj((c_gate * h).transpose(-1, -2))


class _MiniGqaAttn(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_q: int = 4,
        n_kv: int = 2,
        layer_type: str = "full_attention",
        sliding_window: int | None = 256,
    ) -> None:
        super().__init__()
        self.n_q = n_q
        self.n_kv = n_kv
        self.hd = d_model // n_q
        self.scale = self.hd ** -0.5
        self.layer_type = layer_type
        self.sliding_window = sliding_window if layer_type == "sliding_attention" else None
        self.q_proj = nn.Linear(d_model, n_q * self.hd, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * self.hd, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * self.hd, bias=False)
        self.o_proj = nn.Linear(n_q * self.hd, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, n_q, bias=False)
        self.q_norm = _RMSNorm(self.hd)
        self.k_norm = _RMSNorm(self.hd)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | dict[str, torch.Tensor] | None,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.n_q, self.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, s, self.n_kv, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_kv, self.hd).transpose(1, 2)
        q = _apply_rope(q, position_ids)
        k = _apply_rope(k, position_ids)
        rep = self.n_q // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if isinstance(attention_mask, dict):
            m = attention_mask[self.layer_type]
            scores = scores + m
        elif attention_mask is not None and attention_mask.ndim == 4:
            scores = scores + attention_mask
        else:
            pos = torch.arange(s, device=x.device)
            causal = pos.unsqueeze(0) > pos.unsqueeze(1)
            if self.sliding_window is not None:
                causal = causal | ((pos.unsqueeze(1) - pos.unsqueeze(0)) >= int(self.sliding_window))
            scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), torch.finfo(scores.dtype).min)

        w = F.softmax(scores, dim=-1)
        out = torch.matmul(w, v).transpose(1, 2)
        gate = torch.sigmoid(self.gate_proj(x)).unsqueeze(-1)
        return self.o_proj((out * gate).reshape(b, s, -1))


class _MiniLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        layer_type: str,
        conv_k: int = 7,
        sliding_window: int = 256,
        pad_mode: str = "manual",
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.is_attn = layer_type in ("full_attention", "sliding_attention")
        if self.is_attn:
            self.self_attn = _MiniGqaAttn(d_model, layer_type=layer_type, sliding_window=sliding_window)
        else:
            self.conv = _MiniShortConv(d_model, kernel_size=conv_k, pad_mode=pad_mode)
        self.n1 = _RMSNorm(d_model)
        self.n2 = _RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.w3 = nn.Linear(d_model, d_model * 2, bias=False)
        self.w2 = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        attention_mask: Any,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        op_in = self.n1(h)
        op_out = self.self_attn(op_in, attention_mask, position_ids) if self.is_attn else self.conv(op_in)
        h = h + op_out
        fn = self.n2(h)
        return h + self.w2(F.silu(self.w1(fn)) * self.w3(fn))


class _MiniLfm3LM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 32,
        layer_types: tuple[str, ...] = ("conv", "full_attention", "conv", "sliding_attention", "conv"),
        conv_k: int = 7,
        sliding_window: int = 256,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            layer_types=list(layer_types),
            sliding_window=sliding_window,
            conv_L_cache=conv_k,
        )
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                _MiniLayer(
                    d_model,
                    lt,
                    conv_k=conv_k,
                    sliding_window=sliding_window,
                    pad_mode="manual" if i % 2 == 0 else "builtin",
                )
                for i, lt in enumerate(layer_types)
            ]
        )
        self.norm = _RMSNorm(d_model)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        b, s, _ = inputs_embeds.shape
        pos = (
            position_ids
            if position_ids is not None
            else torch.arange(s, device=inputs_embeds.device).unsqueeze(0).expand(b, s)
        )
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h, attention_mask, pos)
        return SimpleNamespace(last_hidden_state=self.norm(h))


class _MiniVisionTower(nn.Module):
    def __init__(self, in_dim: int = 8, out_dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.calls = 0

    def forward(self, pixel_values: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        self.calls += 1
        return SimpleNamespace(last_hidden_state=F.gelu(self.proj(pixel_values)))


class _MiniVL(nn.Module):
    def __init__(
        self,
        d_model: int = 32,
        vis_in: int = 8,
        vis_out: int = 16,
        vocab_size: int = 128,
        sliding_window: int = 256,
        layer_types: tuple[str, ...] = ("conv", "full_attention", "conv", "sliding_attention", "conv"),
    ) -> None:
        super().__init__()
        self.vision_tower = _MiniVisionTower(vis_in, vis_out)
        self.multi_modal_projector = nn.Linear(vis_out, d_model)
        self.language_model = _MiniLfm3LM(
            vocab_size=vocab_size,
            d_model=d_model,
            layer_types=layer_types,
            conv_k=7,
            sliding_window=sliding_window,
        )


def _make_mini_heads(d_model: int = 32, num_patches: int = 12) -> tuple[ExecutionerActionHeads, SimCCAuxHead]:
    ecfg = ExecutionerConfig(
        d_model=d_model,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        ffn_dim=64,
        vocab_size=128,
        num_patches_total=num_patches,
        pointer_dim=16,
        pointer_num_heads=2,
        chunk_k=1,
        present_hidden=16,
    )
    return ExecutionerActionHeads(ecfg), SimCCAuxHead(d_model=d_model, n_bins_x=32, n_bins_y=32)


def _make_vis_kw() -> dict[str, Any]:
    return {
        "image_position_ids": torch.zeros(1, dtype=torch.long),
        "image_cu_seqlens": torch.tensor([0, 1], dtype=torch.long),
        "image_max_seqlen": 1,
    }


def _make_multi_query_pack(w: int = 1920, h: int = 1080, n_q: int = 8) -> sad.MultiQueryPack:
    im = Image.new("RGB", (w, h), color=(30, 60, 90))
    jpeg = sad.encode_image_to_jpeg_bytes(im, quality=85)
    queries = []
    # Spread queries across quadrants so multiple siblings overlap every 2x2 tile.
    pts = [
        (150.0, 150.0), (220.0, 180.0),
        (820.0, 150.0), (880.0, 220.0),
        (150.0, 820.0), (220.0, 860.0),
        (820.0, 820.0), (880.0, 860.0),
    ]
    for i in range(n_q):
        cx, cy = pts[i % len(pts)]
        queries.append(
            {
                "instruction": f"click widget {i}",
                "bbox_norm1000": [cx - 20.0, cy - 20.0, cx + 20.0, cy + 20.0],
                "point_norm1000": [cx, cy],
                "is_point_only": False,
                "source_name": "osatlas_windows",
            }
        )
    return sad.MultiQueryPack(
        image_sha256="b" * 64,
        jpeg_bytes=jpeg,
        orig_w=w,
        orig_h=h,
        source_name="osatlas_windows",
        queries=queries,
    )


# ---------------------------------------------------------------------------
# Deliverable 3: MANDATORY Shared-Visual-Prefix Tree Packing Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_patches,sliding_window", [(12, 256), (268, 256), (20, 12)])
def test_shared_visual_prefix_k4_vs_k1_fwd_and_bwd_parity(num_patches: int, sliding_window: int) -> None:
    """FP32 max_abs_diff < 1e-4 between K=4 shared-prefix tree packing and K=1 forwards (fwd + bwd)."""
    torch.manual_seed(123)
    d_model = 32
    b_img = 2
    k = 4
    l_q = 14
    img_start = 2
    prefix_len = img_start + num_patches + 1
    seq_len = prefix_len + l_q

    inner_ref = _MiniVL(d_model=d_model, sliding_window=sliding_window)
    head_ref, simcc_ref = _make_mini_heads(d_model=d_model, num_patches=num_patches)

    inner_tree = _MiniVL(d_model=d_model, sliding_window=sliding_window)
    head_tree, simcc_tree = _make_mini_heads(d_model=d_model, num_patches=num_patches)
    inner_tree.load_state_dict(inner_ref.state_dict())
    head_tree.load_state_dict(head_ref.state_dict())
    simcc_tree.load_state_dict(simcc_ref.state_dict())

    pv = torch.randn(b_img * num_patches, 8)
    gthw = torch.tensor([[1, 1, num_patches]] * b_img, dtype=torch.long)
    vis_kw = _make_vis_kw()

    # Build K=4 queries with distinct lengths and right-padding (tests causal pad + tree gather).
    ids_bk = torch.zeros((b_img, k, seq_len), dtype=torch.long)
    amask_bk = torch.zeros((b_img, k, seq_len), dtype=torch.long)
    last_bk = torch.zeros((b_img, k), dtype=torch.long)
    for bi in range(b_img):
        prefix_toks = torch.randint(5, 40, (prefix_len,))
        for qi in range(k):
            valid_q = max(3, l_q - (qi * 2 + bi))
            ids_bk[bi, qi, :prefix_len] = prefix_toks
            ids_bk[bi, qi, prefix_len : prefix_len + valid_q] = torch.randint(40, 120, (valid_q,))
            amask_bk[bi, qi, : prefix_len + valid_q] = 1
            last_bk[bi, qi] = prefix_len + valid_q - 1

    # Reference: run K=1 independent forward per query (summed over all B*K queries).
    ref_pt_list, ref_ah_list, ref_ptr_list, ref_sub_list, ref_sx_list, ref_sy_list = [], [], [], [], [], []
    ref_loss = torch.zeros(())
    for bi in range(b_img):
        pv_i = pv[bi * num_patches : (bi + 1) * num_patches]
        for qi in range(k):
            b_one = {
                "pixel_values": pv_i,
                "image_grid_thw": gthw[bi : bi + 1],
                "input_ids": ids_bk[bi, qi : qi + 1],
                "attention_mask": amask_bk[bi, qi : qi + 1],
                "last_token_idx": last_bk[bi, qi : qi + 1],
                "patch_mask": torch.ones((1, num_patches), dtype=torch.bool),
            }
            p_o, s_o, pt_o, ah_o = v2.forward_k_packed_bundle(
                inner_ref, head_ref, simcc_ref, b_one, vis_kw,
                batch_images=1, pack_k=1, num_patches=num_patches, shared_visual_prefix=False,
            )
            ref_pt_list.append(pt_o)
            ref_ah_list.append(ah_o)
            ref_ptr_list.append(p_o["pointer_logits"])
            ref_sub_list.append(p_o["subpatch_xy"])
            ref_sx_list.append(s_o[0])
            ref_sy_list.append(s_o[1])
            ref_loss = ref_loss + (
                p_o["pointer_logits"].mean()
                + 0.5 * p_o["subpatch_xy"].mean()
                + 0.25 * (s_o[0].mean() + s_o[1].mean())
                + (0.3 * p_o["present_logit"].mean() if "present_logit" in p_o else 0.0)
            ) / float(b_img * k)
    ref_loss.backward()

    # Tree-packed K=4 forward.
    batch_tree = {
        "pixel_values": pv,
        "image_grid_thw": gthw,
        "input_ids": ids_bk.reshape(b_img * k, seq_len),
        "attention_mask": amask_bk.reshape(b_img * k, seq_len),
        "last_token_idx": last_bk.reshape(b_img * k),
        "patch_mask": torch.ones((b_img * k, num_patches), dtype=torch.bool),
    }
    pred_t, simcc_t, pt_t, ah_t = v2.forward_k_packed_bundle(
        inner_tree, head_tree, simcc_tree, batch_tree, vis_kw,
        batch_images=b_img, pack_k=k, num_patches=num_patches, shared_visual_prefix=True,
    )
    tree_loss = (
        pred_t["pointer_logits"].mean()
        + 0.5 * pred_t["subpatch_xy"].mean()
        + 0.25 * (simcc_t[0].mean() + simcc_t[1].mean())
        + (0.3 * pred_t["present_logit"].mean() if "present_logit" in pred_t else 0.0)
    )
    tree_loss.backward()

    # Forward parity assertions (< 1e-4 FP32).
    assert (pt_t - torch.cat(ref_pt_list, dim=0)).abs().max().item() < 1e-4
    assert (ah_t - torch.cat(ref_ah_list, dim=0)).abs().max().item() < 1e-4
    assert (pred_t["pointer_logits"] - torch.cat(ref_ptr_list, dim=0)).abs().max().item() < 1e-4
    assert (pred_t["subpatch_xy"] - torch.cat(ref_sub_list, dim=0)).abs().max().item() < 1e-4
    assert (simcc_t[0] - torch.cat(ref_sx_list, dim=0)).abs().max().item() < 1e-4
    assert (simcc_t[1] - torch.cat(ref_sy_list, dim=0)).abs().max().item() < 1e-4

    # Backward gradient parity assertions (< 1e-4 FP32) on EVERY parameter in the entire VL + head stack!
    max_grad_diff = 0.0
    max_grad_rel = 0.0
    worst_name = ""
    for prefix_name, m_ref, m_tree in (
        ("inner", inner_ref, inner_tree),
        ("head", head_ref, head_tree),
        ("simcc", simcc_ref, simcc_tree),
    ):
        ref_params = dict(m_ref.named_parameters())
        tree_params = dict(m_tree.named_parameters())
        assert set(ref_params.keys()) == set(tree_params.keys())
        for name, pr in ref_params.items():
            pt_p = tree_params[name]
            if pr.grad is None and pt_p.grad is None:
                continue
            assert pr.grad is not None and pt_p.grad is not None, f"grad presence mismatch on {prefix_name}.{name}"
            diff = (pr.grad - pt_p.grad).abs().max().item()
            rel = diff / max(pr.grad.abs().max().item(), 1e-8)
            if diff > max_grad_diff:
                max_grad_diff = diff
                worst_name = f"{prefix_name}.{name}"
            max_grad_rel = max(max_grad_rel, rel)
    assert max_grad_diff < 1e-4, f"max grad diff {max_grad_diff:.3e} on {worst_name}"
    assert max_grad_rel < 1e-5, f"max grad rel diff {max_grad_rel:.3e}"

    # Verify ShortConv modules were cleanly restored after context exit.
    for mod in inner_tree.language_model.modules():
        if hasattr(mod, "conv"):
            assert not isinstance(mod.conv, v2.SharedPrefixConv1dWrapper)
        if isinstance(mod, _MiniShortConv):
            assert isinstance(mod.conv, nn.Conv1d)


def test_shared_visual_prefix_zero_cross_query_leakage() -> None:
    """Mutating query branch q_2 MUST NOT alter act_h or outputs of q_0, q_1, q_3."""
    torch.manual_seed(7)
    d_model = 32
    num_patches = 12
    k = 4
    l_q = 12
    prefix_len = 2 + num_patches + 1
    seq_len = prefix_len + l_q

    inner = _MiniVL(d_model=d_model, sliding_window=256)
    head, simcc = _make_mini_heads(d_model=d_model, num_patches=num_patches)
    pv = torch.randn(num_patches, 8)
    gthw = torch.tensor([[1, 1, num_patches]], dtype=torch.long)
    vis_kw = _make_vis_kw()

    ids = torch.randint(5, 60, (k, seq_len))
    ids[:, :prefix_len] = ids[0:1, :prefix_len]
    amask = torch.ones((k, seq_len), dtype=torch.long)
    last_idx = torch.full((k,), seq_len - 1, dtype=torch.long)

    b1 = {
        "pixel_values": pv, "image_grid_thw": gthw, "input_ids": ids,
        "attention_mask": amask, "last_token_idx": last_idx,
        "patch_mask": torch.ones((k, num_patches), dtype=torch.bool),
    }
    ids_mut = ids.clone()
    ids_mut[2, prefix_len:] = torch.randint(61, 120, (l_q,))
    b2 = dict(b1, input_ids=ids_mut)

    with torch.no_grad():
        _, _, pt1, ah1 = v2.forward_k_packed_bundle(
            inner, head, simcc, b1, vis_kw, batch_images=1, pack_k=k, num_patches=num_patches, shared_visual_prefix=True
        )
        _, _, pt2, ah2 = v2.forward_k_packed_bundle(
            inner, head, simcc, b2, vis_kw, batch_images=1, pack_k=k, num_patches=num_patches, shared_visual_prefix=True
        )
    # Visual prefix patch tokens are 100% invariant to query text mutations.
    assert (pt1 - pt2).abs().max().item() == 0.0
    # Sibling queries 0, 1, 3 are completely isolated from mutated query 2!
    for qi in (0, 1, 3):
        assert (ah1[qi] - ah2[qi]).abs().max().item() == 0.0
    # Mutated query 2 itself DID change.
    assert (ah1[2] - ah2[2]).abs().max().item() > 1e-3


# ---------------------------------------------------------------------------
# Deliverable 1: freeze_backbone_steps
# ---------------------------------------------------------------------------


def test_freeze_backbone_forward_zero_grad_and_head_parity() -> None:
    torch.manual_seed(11)
    num_patches = 12
    inner = _MiniVL(d_model=32)
    head, simcc = _make_mini_heads(d_model=32, num_patches=num_patches)
    vis_kw = _make_vis_kw()
    seq_len = 2 + num_patches + 1 + 8
    batch = {
        "pixel_values": torch.randn(num_patches, 8),
        "image_grid_thw": torch.tensor([[1, 1, num_patches]], dtype=torch.long),
        "input_ids": torch.randint(1, 100, (2, seq_len)),
        "attention_mask": torch.ones((2, seq_len), dtype=torch.long),
        "last_token_idx": torch.full((2,), seq_len - 1, dtype=torch.long),
        "patch_mask": torch.ones((2, num_patches), dtype=torch.bool),
    }

    # Reference full grad pass
    p_ref, s_ref, pt_ref, ah_ref = v2.forward_k_packed_bundle(
        inner, head, simcc, batch, vis_kw, batch_images=1, pack_k=2, num_patches=num_patches, freeze_backbone=False
    )
    loss_ref = p_ref["pointer_logits"].sum() + s_ref[0].sum()
    loss_ref.backward()
    head_grads_ref = {k: v.grad.clone() for k, v in head.named_parameters() if v.grad is not None}
    simcc_grads_ref = {k: v.grad.clone() for k, v in simcc.named_parameters() if v.grad is not None}
    for m in (inner, head, simcc):
        m.zero_grad(set_to_none=True)

    # Frozen backbone pass
    p_fb, s_fb, pt_fb, ah_fb = v2.forward_k_packed_bundle(
        inner, head, simcc, batch, vis_kw, batch_images=1, pack_k=2, num_patches=num_patches, freeze_backbone=True
    )
    assert not pt_fb.requires_grad and not ah_fb.requires_grad
    assert torch.equal(pt_fb, pt_ref.detach())
    assert torch.equal(ah_fb, ah_ref.detach())
    loss_fb = p_fb["pointer_logits"].sum() + s_fb[0].sum()
    loss_fb.backward()

    # ZERO grads on every single backbone parameter!
    for name, p in inner.named_parameters():
        assert p.grad is None, f"frozen backbone param {name} should have grad=None"
    # Exact identical grads on head & simcc_head!
    for k, g_ref in head_grads_ref.items():
        assert torch.allclose(dict(head.named_parameters())[k].grad, g_ref, atol=1e-6)
    for k, g_ref in simcc_grads_ref.items():
        assert torch.allclose(dict(simcc.named_parameters())[k].grad, g_ref, atol=1e-6)

    # Confirm _train_run passes freeze_backbone into _micro_step AND skips frozen backbone opt.step()!
    pl_src = inspect.getsource(pl._train_run)
    assert "freeze_backbone=freeze_backbone" in pl_src
    assert "if freeze_backbone and is_bb:\n                        for _, p in active:\n                            p.grad = None\n                        continue" in pl_src
    assert "eff_scale = 0.0" not in pl_src
    assert "p_fb.grad.zero_()" not in pl_src
    assert "is_bb_frozen = opt_steps < freeze_backbone_steps" in pl_src
    assert "_opt_step(lr_scale, freeze_backbone=is_bb_frozen" in pl_src


# ---------------------------------------------------------------------------
# Deliverable 2: spatial_pack + tile-routing siblings + ac_mode="auto"
# ---------------------------------------------------------------------------


def test_spatial_pack_cli_and_repack_reduces_distance() -> None:
    ns1 = pl.parse_pipeline_args(["--spatial-pack"])
    ns2 = pl.parse_pipeline_args(["--spatial-pack"])
    assert ns1.spatial_pack is True
    assert ns2.spatial_pack is True
    assert pl._v4_cfg_overrides(ns2)["spatial_pack"] is True
    assert pl.parse_pipeline_args([]).spatial_pack is False
    assert pl.parse_pipeline_args([]).spatial_pack is False

    # Construct 2 tight clusters far apart (top-left vs bottom-right).
    jpeg = sad.encode_image_to_jpeg_bytes(Image.new("RGB", (64, 64)), quality=80)
    qs = []
    for i in range(6):
        qs.append({"instruction": f"tl{i}", "bbox_norm1000": [50, 50, 80, 80], "point_norm1000": [60 + i, 60]})
        qs.append({"instruction": f"br{i}", "bbox_norm1000": [900, 900, 940, 940], "point_norm1000": [920 - i, 920]})
    packs_orig = [sad.MultiQueryPack("c" * 64, jpeg, 1920, 1080, qs)]
    repacked = sad.repack_packs_spatially(packs_orig, pack_size_k=4, seed=0)
    assert sum(len(p.queries) for p in repacked) == 12
    # Each cluster of 4 should have small intra-pack coordinate spread.
    spreads = []
    for p in repacked:
        xs = [q["point_norm1000"][0] for q in p.queries]
        spreads.append(max(xs) - min(xs))
    assert min(spreads) < 50.0


def test_tile_routing_sibling_packing_eliminates_dummy_waste() -> None:
    pack = _make_multi_query_pack(n_q=8)
    gb = sad.build_grouped_tile_routing_batch(
        pack, stage="stage1", query_idx=0, max_tiles=4, rng=random.Random(3)
    )
    packed = sad.pack_tile_routing_siblings(
        gb, pack, primary_query_idx=0, pack_k=4, stage="stage1", allow_hard_neg_siblings=True, rng=random.Random(5)
    )
    assert packed["input_ids"].shape == (16, int(gb["input_ids"].shape[1]))
    # Slot 0 of each tile stays bit-identical to primary routing query!
    for ti in range(4):
        assert torch.equal(packed["input_ids"][ti * 4], gb["input_ids"][ti])
        assert torch.equal(packed["present_target"][ti * 4], gb["present_target"][ti])
    # Sibling slots 1..3 are ACTUALLY populated instead of zero-masked!
    assert float(packed["sample_weight"].sum().item()) > 4.0
    assert float(packed["sample_weight"].mean().item()) == pytest.approx(1.0)

    # Also test end-to-end inside ThreadedMultiqueryPrefetcher (tile_routing_prob=1.0, pack_k=4).
    pf = v2.ThreadedMultiqueryPrefetcher(
        [pack] * 4, stage="stage1", batch_images=4, pack_k=4, num_workers=1,
        tile_routing_prob=1.0, tile_routing_max_tiles=4, hard_negative_crop_prob=0.25, seed=9,
    )
    try:
        b = pf.next_batch(timeout_s=5.0)
        assert b["images_u8"].shape[0] == 4
        assert b["input_ids"].shape[0] == 16
        assert b["tile_contains_gt"].shape == (1, 4)
        # Old dummy-slot code capped eff_util at 0.25 for pack_k=4; sibling packing pushes to >0.75 (1.0 here)!
        eff_util = float((b["sample_weight"] > 0.0).float().mean().item())
        assert eff_util >= 0.75
    finally:
        pf.close()


def test_ac_mode_auto_hbm_aware() -> None:
    assert "auto" in v2.AC_MODES
    assert v2.resolve_ac_mode(True, "auto", hw_label="tpu_v6e") == "lm_half"
    assert v2.resolve_ac_mode(True, "auto", hw_label="a100") == "lm_half"
    assert v2.resolve_ac_mode(True, "auto", hw_label="h100") == "lm_half"
    assert v2.resolve_ac_mode(True, "auto", hbm_gib=28.0) == "lm_half"
    assert v2.resolve_ac_mode(True, "auto", hw_label="tpu_v5e") == "full"
    assert v2.resolve_ac_mode(True, "auto", hw_label="l4") == "full"
    assert v2.resolve_ac_mode(True, "auto", hbm_gib=16.0) == "full"
    assert v2.resolve_ac_mode(False, "auto", hw_label="a100") == "off"

    fake_inner = SimpleNamespace(
        vision_tower=nn.Module(),
        language_model=SimpleNamespace(layers=[nn.Module() for _ in range(6)]),
    )
    fake_inner.vision_tower.gradient_checkpointing = True
    for lyr in fake_inner.language_model.layers:
        lyr.gradient_checkpointing = True
    info_v6e = v2._apply_selective_ac_mode(fake_inner, "auto", hw_label="tpu_v6e")
    assert info_v6e["ac_mode"] == "lm_half"
    assert info_v6e["vis_ckpt_enabled"] is False
    assert info_v6e["lm_ckpt_layers"] == 3

    info_v5e = v2._apply_selective_ac_mode(fake_inner, "auto", hw_label="tpu_v5e")
    assert info_v5e["ac_mode"] == "full"
    assert info_v5e["vis_ckpt_enabled"] is True


# ---------------------------------------------------------------------------
# Deliverable 4: GRPO Offline Ref Logits + Filter + beta_kl=0 + ppo_epochs=2
# ---------------------------------------------------------------------------


def test_grpo_offline_ref_logits_and_difficulty_filter(tmp_path: Path) -> None:
    p = _make_multi_query_pack(n_q=3)
    k0 = grpo.make_grpo_ref_key(p.image_sha256, "stage1", p.queries[0]["instruction"])
    k1 = grpo.make_grpo_ref_key(p.image_sha256, "stage1", p.queries[1]["instruction"])
    k2 = grpo.make_grpo_ref_key(p.image_sha256, "stage1", p.queries[2]["instruction"])

    # Make q0 guaranteed hit (easy), q1 borderline frontier, q2 far miss (impossible outlier).
    gh, gw = 4, 4
    num_p = gh * gw
    logits_b = torch.full((3, num_p), -20.0)
    logits_b[0, 0] = 20.0  # hits top-left q0 bbox [130,130,170,170]
    logits_b[1, 3] = 20.0  # mixed/borderline depending on bbox
    logits_b[2, 0] = 20.0  # far away from q2 [800,800,840,840] (> 500px away!)
    sub_b = torch.full((3, 2), 0.5)
    bboxes = torch.tensor([
        [0.0, 0.0, 250.0, 250.0],    # q0: p_hit = 1.0 (easy -> dropped!)
        [0.0, 0.0, 1000.0, 1000.0],  # q1: kept if p_hit adjusted below
        [800.0, 800.0, 840.0, 840.0],  # q2: p_hit = 0, d_err > 500px (impossible -> dropped!)
    ])
    owh = torch.tensor([[1920.0, 1080.0]] * 3)
    batch = {
        "keys": [k0, k1, k2],
        "target_bbox_norm1000": bboxes,
        "orig_wh": owh,
    }
    tbl_path = tmp_path / "ref_logits.pt"
    tbl, stats = grpo.precompute_offline_ref_logits(
        lambda b: {"pointer_logits": logits_b, "subpatch_xy": sub_b},
        [batch],
        stage="stage1",
        grid_h=gh,
        grid_w=gw,
        group_size=8,
        tau=1.0,
        sub_sigma=0.01,
        out_path=tbl_path,
        seed=0,
    )
    assert tbl_path.is_file()
    assert stats["entries"] == 3
    reloaded = grpo.OfflineRefLogitTable.load(tbl_path)
    assert reloaded.ref_pointer_logits.dtype == torch.float16
    assert reloaded.ref_subpatch_xy.dtype == torch.float16

    # Set q1 to borderline frontier p_hit=0.5 to verify all 3 filter branches cleanly.
    reloaded.p_hit[1] = 0.5
    kept_packs, fstats = reloaded.filter_packs([p], max_p_hit=0.95, max_impossible_d_err_px=500.0)
    assert fstats["dropped_easy"] == 1
    assert fstats["dropped_impossible"] == 1
    assert fstats["kept_queries"] == 1
    assert len(kept_packs) == 1 and kept_packs[0].queries[0]["instruction"] == p.queries[1]["instruction"]

    # Tuple key compatibility (matching ThreadedMultiqueryPrefetcher._ref_cache_keys).
    ids_dummy = torch.tensor([1, 2, 3], dtype=torch.long)
    tk_str = grpo.make_grpo_ref_key("d" * 64, "stage1", ids_dummy)
    dig_bytes = bytes.fromhex(tk_str.rsplit(":", 1)[1])
    t2 = grpo.OfflineRefLogitTable(
        keys=[tk_str],
        ref_pointer_logits=torch.randn(1, 16),
        ref_subpatch_xy=torch.rand(1, 2),
        p_hit=torch.tensor([0.5]),
        d_box_px=torch.tensor([10.0]),
        stage="stage1",
    )
    hit = t2.lookup_batch([("d" * 64, "stage1", dig_bytes)], device=torch.device("cpu"))
    assert hit is not None and hit[0].shape == (1, 16)


def test_grpo_beta_kl_zero_skips_ref_and_hbm_deduction() -> None:
    ref_calls = 0

    def _boom_ref(_batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal ref_calls
        ref_calls += 1
        raise AssertionError("ref_forward_fn must NEVER be called when beta_kl == 0.0")

    logits = nn.Parameter(torch.randn(2, 16))
    sub = nn.Parameter(torch.full((2, 2), 0.5))
    opt = torch.optim.SGD([logits, sub], lr=0.05)
    batch = {
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 400.0, 400.0], [500.0, 500.0, 800.0, 800.0]]),
        "orig_wh": torch.tensor([[1920.0, 1080.0]] * 2),
    }
    res = grpo.run_stage_a_grpo_training(
        model_forward_fn=lambda _b: {"pointer_logits": logits, "subpatch_xy": sub},
        ref_forward_fn=_boom_ref,
        optimizer=opt,
        batch_iter_fn=lambda _s: ("stage2", batch),
        trainable_params=[logits, sub],
        grid_hw_by_stage={"stage2": (4, 4)},
        cfg=grpo.StageAGrpoConfig(beta_kl=0.0, opt_steps=2, log_every=1, sft_anchor_weight=0.0, simcc_aux_weight=0.0),
    )
    assert ref_calls == 0
    assert res["final"]["grpo_kl"] == 0.0

    # HBM budget check deducts 3.57 GiB live ref copy for beta_kl=0 and offline ref!
    _, hbm_live, _ = pl.check_stage_a_hbm_budget("tpu_v5e", "stage1", 2, 4, 2, use_rlvr_grpo=True, beta_kl=0.02)
    _, hbm_no_kl, _ = pl.check_stage_a_hbm_budget("tpu_v5e", "stage1", 2, 4, 2, use_rlvr_grpo=True, beta_kl=0.0)
    _, hbm_off, _ = pl.check_stage_a_hbm_budget("tpu_v5e", "stage1", 2, 4, 2, use_rlvr_grpo=True, beta_kl=0.02, has_offline_ref=True)
    assert hbm_live["stage1"]["ref_weights_gib"] > 3.0
    assert hbm_no_kl["stage1"].get("ref_weights_gib", 0.0) == 0.0
    assert hbm_off["stage1"].get("ref_weights_gib", 0.0) == 0.0
    assert hbm_live["stage1"]["total_gib"] - hbm_no_kl["stage1"]["total_gib"] == pytest.approx(
        hbm_live["stage1"]["ref_weights_gib"], abs=0.02
    )
    assert hbm_live["stage1"]["total_gib"] - hbm_off["stage1"]["total_gib"] == pytest.approx(
        hbm_live["stage1"]["ref_weights_gib"], abs=0.02
    )


def test_grpo_ppo_epochs_2_engages_clipping() -> None:
    torch.manual_seed(42)
    ptr = nn.Parameter(torch.randn(2, 16))
    sub = nn.Parameter(torch.full((2, 2), 0.5))
    batch = {
        "target_bbox_norm1000": torch.tensor([[0.0, 0.0, 500.0, 500.0], [500.0, 500.0, 1000.0, 1000.0]]),
        "orig_wh": torch.tensor([[1000.0, 1000.0]] * 2),
    }
    cfg = grpo.StageAGrpoConfig(group_size=8, clip_eps=0.1, beta_kl=0.0, sft_anchor_weight=0.0, simcc_aux_weight=0.0)
    gen = torch.Generator().manual_seed(1)
    rollout: dict[str, torch.Tensor] = {}
    _, p0 = grpo.run_stage_a_grpo_step(
        {"pointer_logits": ptr, "subpatch_xy": sub},
        batch,
        None,
        None,
        grid_h=4,
        grid_w=4,
        stage="stage2",
        cfg=cfg,
        generator=gen,
        rollout_out=rollout,
    )
    # Epoch 0: ratio == 1.0 -> clip_frac == 0.0.
    assert float(p0["grpo_clip_frac"].item()) == 0.0

    # Large policy shift simulating aggressive inner-step update -> clip_eps MUST engage!
    with torch.no_grad():
        ptr.add_(torch.randn_like(ptr) * 3.0)
    _, p1 = grpo.run_stage_a_grpo_step(
        {"pointer_logits": ptr, "subpatch_xy": sub},
        batch,
        None,
        None,
        grid_h=4,
        grid_w=4,
        stage="stage2",
        cfg=cfg,
        old_log_probs=rollout["old_log_probs"],
        pre_sampled_m=rollout["sampled_m"],
        pre_sampled_u=rollout["sampled_u"],
        pre_coords_norm1000=rollout["coords_norm1000"],
    )
    assert float(p1["grpo_clip_frac"].item()) > 0.0


# ---------------------------------------------------------------------------
# Deliverable 5: prune_and_distill shared vision + deferred host sync
# ---------------------------------------------------------------------------


def test_prune_and_distill_shared_vision_and_no_per_step_item_sync() -> None:
    # AST check: distill_recovery_loop MUST NOT call .item() anywhere!
    tree = ast.parse(inspect.getsource(pd.distill_recovery_loop))
    item_calls = [
        n.func.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "item"
    ]
    assert item_calls == []

    torch.manual_seed(9)
    vl = _MiniVL(d_model=16, vis_in=8, vis_out=8)
    s_head = nn.Linear(16, 8)
    t_head = nn.Linear(16, 8)
    opt = torch.optim.AdamW(s_head.parameters(), lr=1e-2)
    loss_fn = pd.DistillationLoss(pd.DistillConfig(pointer_kl_weight=1.0, gt_anchor_weight=0.0))

    vis_fn = pd.make_shared_vision_fn(vl)
    t_seen = []
    s_seen = []

    def _teacher_fn(b: dict[str, Any]) -> dict[str, torch.Tensor | None]:
        t_seen.append(b["shared_vision_embeds"])
        return {"pointer_logits": t_head(b["shared_vision_embeds"])}

    def _student_fn(b: dict[str, Any]) -> dict[str, torch.Tensor | None]:
        s_seen.append(b["shared_vision_embeds"])
        return {"pointer_logits": s_head(b["shared_vision_embeds"])}

    batches = [{"pixel_values": torch.randn(4, 8)} for _ in range(12)]
    log_events: list[tuple[int, dict[str, float]]] = []
    hist = pd.distill_recovery_loop(
        _teacher_fn,
        _student_fn,
        opt,
        batches,
        loss_fn,
        vision_fn=vis_fn,
        log_every=5,
        on_log=lambda step, metrics: log_events.append((step, metrics)),
    )
    # 12 steps -> vision_tower called EXACTLY 12 times (once/step, shared by teacher + student)!
    assert vl.vision_tower.calls == 12
    assert len(t_seen) == 12 and len(s_seen) == 12
    assert all(t is s for t, s in zip(t_seen, s_seen))
    assert len(hist) == 12
    # Deferred flush every 5 steps on 12 steps -> 3 log flushes (steps 5, 10, 12).
    assert [e[0] for e in log_events] == [5, 10, 12]


# ---------------------------------------------------------------------------
# Deliverable 6: Opt-in Cautious Weight Decay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_muon,batched,foreach_adam,use_normuon", [
    (True, False, False, False),
    (True, True, False, False),
    (True, True, False, True),
    (False, False, False, False),
    (False, False, True, False),
])
def test_cautious_weight_decay_sign_gating(use_muon: bool, batched: bool, foreach_adam: bool, use_normuon: bool) -> None:
    # Construct two params so batched / foreach paths execute too.
    p_std_1 = nn.Parameter(torch.tensor([[2.0, -2.0], [2.0, -2.0]]))
    p_std_2 = nn.Parameter(torch.tensor([[2.0, -2.0], [2.0, -2.0]]))
    p_cwd_1 = nn.Parameter(p_std_1.detach().clone())
    p_cwd_2 = nn.Parameter(p_std_2.detach().clone())

    # Opposite vs aligned signs: grad > 0 on col 0 (aligned with +2, opposed to -2 if row swapped).
    g = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    for p in (p_std_1, p_std_2, p_cwd_1, p_cwd_2):
        p.grad = g.clone()

    # Compare standard WD vs Cautious WD vs no-WD.
    p_nowd_1 = nn.Parameter(p_std_1.detach().clone())
    p_nowd_2 = nn.Parameter(p_std_2.detach().clone())
    p_nowd_1.grad = g.clone()
    p_nowd_2.grad = g.clone()

    lr = 0.05
    wd = 0.5
    o_std = MuonAdamWHybrid(
        [{"params": [p_std_1, p_std_2], "use_muon": use_muon}],
        lr=lr, weight_decay=wd, batched_muon=batched, foreach_adam=foreach_adam, use_normuon=use_normuon, cautious_wd=False,
    )
    o_cwd = MuonAdamWHybrid(
        [{"params": [p_cwd_1, p_cwd_2], "use_muon": use_muon}],
        lr=lr, weight_decay=wd, batched_muon=batched, foreach_adam=foreach_adam, use_normuon=use_normuon, cautious_wd=True,
    )
    o_nowd = MuonAdamWHybrid(
        [{"params": [p_nowd_1, p_nowd_2], "use_muon": use_muon}],
        lr=lr, weight_decay=0.0, batched_muon=batched, foreach_adam=foreach_adam, use_normuon=use_normuon, cautious_wd=False,
    )
    o_std.step()
    o_cwd.step()
    o_nowd.step()

    # Col 0: p > 0, update > 0 (aligned) -> cautious WD == standard WD (both decay!).
    assert torch.allclose(p_cwd_1[:, 0], p_std_1[:, 0], atol=1e-6)
    assert not torch.allclose(p_cwd_1[:, 0], p_nowd_1[:, 0], atol=1e-4)
    # Col 1: p < 0, update > 0 (opposed) -> cautious WD == no WD (WD masked out!).
    assert torch.allclose(p_cwd_1[:, 1], p_nowd_1[:, 1], atol=1e-6)
    assert not torch.allclose(p_cwd_1[:, 1], p_std_1[:, 1], atol=1e-4)


def test_cautious_wd_cli_defaults_false() -> None:
    assert pl.parse_pipeline_args([]).cautious_wd is False
    assert pl.parse_pipeline_args(["--cautious-wd"]).cautious_wd is True
    ns = pl.parse_pipeline_args(["--cautious-wd"])
    assert ns.cautious_wd is True
    assert pl._v4_cfg_overrides(ns)["cautious_wd"] is True
    assert pl.parse_pipeline_args([]).cautious_wd is False


# ---------------------------------------------------------------------------
# Neon-High Adversarial Gate Regression Tests (Bugs 1-5 + 4 Minor Items)
# ---------------------------------------------------------------------------


class _FaithfulLfm3ShortConv(nn.Module):
    """Mirrors real modeling_lfm3.py Lfm3ShortConv signature, padding masks, and Triton no_grad trap."""

    def __init__(self, d_model: int, kernel_size: int = 7, trap_triton_no_grad: bool = False) -> None:
        super().__init__()
        self.conv_kernel_size = kernel_size
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model, padding=kernel_size - 1, bias=True)
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.trap_triton_no_grad = trap_triton_no_grad
        self.triton_trap_hits = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Any = None,
        attention_mask: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        b_g, c_g, x = self.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
        h = b_g * x
        if attention_mask is not None:
            h = h * attention_mask[:, None, :].to(h.dtype)
        if self.trap_triton_no_grad and not torch.is_grad_enabled():
            self.triton_trap_hits += 1
            raise AssertionError("lfm3_causal_conv1d Triton no_grad bypass leaked into tree mode!")
        if seq_idx is not None:
            raise AssertionError("seq_idx document restart must NOT trigger under dict tree mask!")
        h = self.conv(h)[..., : h.shape[-1]]
        return self.out_proj((c_g * h).transpose(-1, -2).contiguous())


class _FaithfulLfm3Layer(nn.Module):
    def __init__(
        self,
        d_model: int,
        layer_type: str,
        sliding_window: int = 256,
        trap_triton_no_grad: bool = False,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.is_attn = layer_type in ("full_attention", "sliding_attention")
        if self.is_attn:
            self.self_attn = _MiniGqaAttn(d_model, layer_type=layer_type, sliding_window=sliding_window)
        else:
            self.conv = _FaithfulLfm3ShortConv(d_model, kernel_size=7, trap_triton_no_grad=trap_triton_no_grad)
        self.n1 = _RMSNorm(d_model)
        self.n2 = _RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.w3 = nn.Linear(d_model, d_model * 2, bias=False)
        self.w2 = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        attention_mask: Any,
        position_ids: torch.Tensor,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        op_in = self.n1(h)
        if self.is_attn:
            op_out = self.self_attn(op_in, attention_mask, position_ids)
        else:
            op_out = self.conv(op_in, attention_mask=attention_mask, seq_idx=seq_idx)
        h = h + op_out
        fn = self.n2(h)
        return h + self.w2(F.silu(self.w1(fn)) * self.w3(fn))


class _FaithfulLfm3LM(nn.Module):
    """Mirrors modeling_lfm3.py:678-758 mask dict indexing (including 'conv') & AC checkpointing."""

    def __init__(
        self,
        vocab_size: int = 128,
        d_model: int = 32,
        layer_types: tuple[str, ...] = ("conv", "full_attention", "conv", "sliding_attention", "conv"),
        sliding_window: int = 256,
        use_checkpoint: bool = False,
        trap_triton_no_grad: bool = False,
        attn_implementation: str = "sdpa",
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            layer_types=list(layer_types),
            sliding_window=sliding_window,
            conv_L_cache=7,
            _attn_implementation=attn_implementation,
        )
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                _FaithfulLfm3Layer(
                    d_model, lt, sliding_window=sliding_window, trap_triton_no_grad=trap_triton_no_grad
                )
                for lt in layer_types
            ]
        )
        self.norm = _RMSNorm(d_model)
        self.use_checkpoint = use_checkpoint

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        b, s, _ = inputs_embeds.shape
        pos = (
            position_ids
            if position_ids is not None
            else torch.arange(s, device=inputs_embeds.device).unsqueeze(0).expand(b, s)
        )
        seq_idx = None
        if isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
        else:
            # Mirror real modeling_lfm3.py:689-692: non-dict mask + restarting position_ids -> seq_idx!
            if position_ids is not None:
                restarts = torch.diff(position_ids, prepend=position_ids[:, :1] - 1, dim=-1) != 1
                doc_ids = restarts.cumsum(-1)
                if bool((doc_ids[..., -1] > 0).any()):
                    seq_idx = doc_ids.to(torch.int32)
            causal_mask_mapping = {
                "conv": attention_mask if (attention_mask is not None and attention_mask.ndim == 2) else None,
                "full_attention": attention_mask,
                "sliding_attention": attention_mask,
            }

        h = inputs_embeds
        for i, layer in enumerate(self.layers):
            lt = self.config.layer_types[i]
            # Strict dict indexing: raises KeyError('conv') if missing (Bug 1!).
            m_layer = causal_mask_mapping[lt]
            if self.use_checkpoint and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(
                    layer, h, m_layer, pos, seq_idx, use_reentrant=False
                )
            else:
                h = layer(h, m_layer, pos, seq_idx)
        return SimpleNamespace(last_hidden_state=self.norm(h))


def _make_faithful_vl(
    d_model: int = 32,
    use_checkpoint: bool = False,
    trap_triton_no_grad: bool = False,
    layer_types: tuple[str, ...] = ("conv", "full_attention", "conv", "sliding_attention", "conv"),
    attn_implementation: str = "sdpa",
) -> nn.Module:
    m = nn.Module()
    m.vision_tower = _MiniVisionTower(8, 16)
    m.multi_modal_projector = nn.Linear(16, d_model)
    m.language_model = _FaithfulLfm3LM(
        d_model=d_model,
        layer_types=layer_types,
        use_checkpoint=use_checkpoint,
        trap_triton_no_grad=trap_triton_no_grad,
        attn_implementation=attn_implementation,
    )
    return m


def test_gate_bug1_and_bug2_faithful_lfm3_conv_dict_and_ac_backward() -> None:
    """Bug 1 (KeyError: 'conv' + seq_idx restart) + Bug 2 (AC use_reentrant=False CheckpointError)."""
    torch.manual_seed(321)
    d_model = 32
    num_patches = 12
    b_img = 2
    k = 4
    l_q = 10
    prefix_len = 2 + num_patches + 1
    seq_len = prefix_len + l_q

    inner_ref = _make_faithful_vl(d_model=d_model, use_checkpoint=False)
    head_ref, simcc_ref = _make_mini_heads(d_model=d_model, num_patches=num_patches)
    ref_sd_keys = list(inner_ref.state_dict().keys())

    inner_ac = _make_faithful_vl(d_model=d_model, use_checkpoint=True)
    head_ac, simcc_ac = _make_mini_heads(d_model=d_model, num_patches=num_patches)
    inner_ac.load_state_dict(inner_ref.state_dict())
    head_ac.load_state_dict(head_ref.state_dict())
    simcc_ac.load_state_dict(simcc_ref.state_dict())

    pv = torch.randn(b_img * num_patches, 8)
    gthw = torch.tensor([[1, 1, num_patches]] * b_img, dtype=torch.long)
    vis_kw = _make_vis_kw()
    ids_bk = torch.zeros((b_img, k, seq_len), dtype=torch.long)
    amask_bk = torch.zeros((b_img, k, seq_len), dtype=torch.long)
    last_bk = torch.zeros((b_img, k), dtype=torch.long)
    for bi in range(b_img):
        ptok = torch.randint(5, 40, (prefix_len,))
        for qi in range(k):
            vq = max(3, l_q - qi)
            ids_bk[bi, qi, :prefix_len] = ptok
            ids_bk[bi, qi, prefix_len : prefix_len + vq] = torch.randint(40, 120, (vq,))
            amask_bk[bi, qi, : prefix_len + vq] = 1
            last_bk[bi, qi] = prefix_len + vq - 1

    # Independent K=1 reference forward + backward.
    ref_loss = torch.zeros(())
    ref_ah_list = []
    for bi in range(b_img):
        for qi in range(k):
            bo = {
                "pixel_values": pv[bi * num_patches : (bi + 1) * num_patches],
                "image_grid_thw": gthw[bi : bi + 1],
                "input_ids": ids_bk[bi, qi : qi + 1],
                "attention_mask": amask_bk[bi, qi : qi + 1],
                "last_token_idx": last_bk[bi, qi : qi + 1],
                "patch_mask": torch.ones((1, num_patches), dtype=torch.bool),
            }
            po, so, _, aho = v2.forward_k_packed_bundle(
                inner_ref, head_ref, simcc_ref, bo, vis_kw, 1, 1, num_patches, shared_visual_prefix=False
            )
            ref_ah_list.append(aho)
            ref_loss = ref_loss + (po["pointer_logits"].mean() + 0.5 * so[0].mean()) / float(b_img * k)
    ref_loss.backward()

    # Tree-packed K=4 with AC use_reentrant=False enabled (MUST NOT KeyError 'conv' OR CheckpointError!).
    bt = {
        "pixel_values": pv,
        "image_grid_thw": gthw,
        "input_ids": ids_bk.reshape(b_img * k, seq_len),
        "attention_mask": amask_bk.reshape(b_img * k, seq_len),
        "last_token_idx": last_bk.reshape(b_img * k),
        "patch_mask": torch.ones((b_img * k, num_patches), dtype=torch.bool),
    }
    po_t, so_t, _, ah_t = v2.forward_k_packed_bundle(
        inner_ac, head_ac, simcc_ac, bt, vis_kw, b_img, k, num_patches, shared_visual_prefix=True
    )
    # Persistent forward patch preserves 100% identical state_dict keys!
    assert list(inner_ac.state_dict().keys()) == ref_sd_keys
    tree_loss = po_t["pointer_logits"].mean() + 0.5 * so_t[0].mean()
    tree_loss.backward()

    assert (ah_t - torch.cat(ref_ah_list, dim=0)).abs().max().item() < 1e-4
    max_g = 0.0
    for (_, pr), (_, pa) in zip(inner_ref.named_parameters(), inner_ac.named_parameters()):
        if pr.grad is not None and pa.grad is not None:
            max_g = max(max_g, (pr.grad - pa.grad).abs().max().item())
    assert max_g < 1e-4

    # Test conv-only layer_types (no sliding_attention) STILL passes dict with 'conv' key (no seq_idx restart!).
    inner_conv_only = _make_faithful_vl(
        d_model=d_model, layer_types=("conv", "full_attention", "conv")
    )
    po_c, _, _, _ = v2.forward_k_packed_bundle(
        inner_conv_only, head_ac, simcc_ac, bt, vis_kw, b_img, k, num_patches, shared_visual_prefix=True
    )
    assert torch.isfinite(po_c["pointer_logits"]).all()


def test_gate_bug3_shortconv_no_grad_triton_bypass_blocked() -> None:
    """Bug 3: under no_grad / freeze_backbone, ShortConv MUST bypass Triton lfm3_causal_conv1d."""
    torch.manual_seed(99)
    num_patches = 12
    k = 4
    l_q = 10
    prefix_len = 2 + num_patches + 1
    seq_len = prefix_len + l_q

    inner_trap = _make_faithful_vl(d_model=32, trap_triton_no_grad=True)
    head, simcc = _make_mini_heads(d_model=32, num_patches=num_patches)
    vis_kw = _make_vis_kw()
    ids = torch.randint(5, 80, (k, seq_len))
    ids[:, :prefix_len] = ids[0:1, :prefix_len]
    batch = {
        "pixel_values": torch.randn(num_patches, 8),
        "image_grid_thw": torch.tensor([[1, 1, num_patches]], dtype=torch.long),
        "input_ids": ids,
        "attention_mask": torch.ones((k, seq_len), dtype=torch.long),
        "last_token_idx": torch.full((k,), seq_len - 1, dtype=torch.long),
        "patch_mask": torch.ones((k, num_patches), dtype=torch.bool),
    }

    # Both torch.no_grad() and freeze_backbone=True MUST route through tree ShortConv, NEVER Triton trap!
    with torch.no_grad():
        pred_ng, _, pt_ng, ah_ng = v2.forward_k_packed_bundle(
            inner_trap, head, simcc, batch, vis_kw, 1, k, num_patches, shared_visual_prefix=True
        )
    pred_fb, _, pt_fb, ah_fb = v2.forward_k_packed_bundle(
        inner_trap, head, simcc, batch, vis_kw, 1, k, num_patches, shared_visual_prefix=True, freeze_backbone=True
    )
    assert torch.allclose(ah_ng, ah_fb, atol=1e-6)
    assert torch.allclose(pt_ng, pt_fb, atol=1e-6)
    assert torch.isfinite(pred_ng["pointer_logits"]).all()
    for mod in inner_trap.language_model.modules():
        if isinstance(mod, _FaithfulLfm3ShortConv):
            assert mod.triton_trap_hits == 0


def test_gate_bug4_and_bug5_unified_offline_ref_and_stage2_skip(tmp_path: Path) -> None:
    """Bug 4 (stage2 uncached batch with ref=None) + Bug 5 (unified canonical key schema)."""
    pack = _make_multi_query_pack(n_q=3)  # 3 queries in pack_k=4 -> slot 3 is a padded dummy slot!
    gh, gw = 16, 28
    num_p = gh * gw

    # Build ONE canonical OfflineRefLogitTable from instruction strings.
    logits_all = torch.randn(3, num_p)
    sub_all = torch.rand(3, 2)
    batch_pre = {
        "image_sha256s": [pack.image_sha256] * 3,
        "instructions": [q["instruction"] for q in pack.queries],
        "target_bbox_norm1000": torch.tensor([q["bbox_norm1000"] for q in pack.queries], dtype=torch.float32),
        "orig_wh": torch.tensor([[float(pack.orig_w), float(pack.orig_h)]] * 3),
    }
    tbl, _ = grpo.precompute_offline_ref_logits(
        lambda _b: {"pointer_logits": logits_all, "subpatch_xy": sub_all},
        [batch_pre],
        stage="stage1",
        grid_h=gh,
        grid_w=gw,
        group_size=4,
        out_path=tmp_path / "unified_ref.pt",
    )
    reloaded = grpo.OfflineRefLogitTable.load(tmp_path / "unified_ref.pt")
    # Force all 3 queries into the frontier band so filter_packs keeps 100%.
    reloaded.p_hit.fill_(0.5)
    kept, fstats = reloaded.filter_packs([pack], max_p_hit=0.95, max_impossible_d_err_px=500.0)
    assert fstats["kept_queries"] == 3 and fstats["unscored_kept"] == 0

    # Serve the SAME table through ThreadedMultiqueryPrefetcher(stage="stage1") -> 100% hit rate!
    pf_s1 = v2.ThreadedMultiqueryPrefetcher(
        kept, stage="stage1", batch_images=1, pack_k=4, num_workers=1,
        emit_ref_cache_keys=True, group_full_view_batches=True, seed=0,
    )
    pf_s2 = v2.ThreadedMultiqueryPrefetcher(
        kept, stage="stage2", batch_images=1, pack_k=4, num_workers=1,
        emit_ref_cache_keys=True, group_full_view_batches=True, seed=0,
    )
    try:
        raw_s1 = pf_s1.next_batch(timeout_s=5.0)
        raw_s2 = pf_s2.next_batch(timeout_s=5.0)
    finally:
        pf_s1.close()
        pf_s2.close()

    assert "_offline_ref_keys" in raw_s1
    # Stage 1 hit with ref_head_eval=None (V5E1 mode): serves exact fp16 ref logits, skip_kl=False!
    r_ptr, r_sub, skip_s1, st_s1 = pl.resolve_grpo_offline_ref_for_batch(
        reloaded, raw_s1, beta_kl=0.02, device=torch.device("cpu"), dtype=torch.float32,
        has_live_ref=False, skip_uncached=True,
    )
    assert st_s1 == "offline_hit" and skip_s1 is False
    assert r_ptr is not None and r_ptr.shape == (4, num_p) and r_sub is not None and r_sub.shape == (4, 2)
    # Dummy padded slot 3 has zeroed ref logits (never poisoned or failing the batch!).
    assert r_ptr[3].abs().max().item() == 0.0
    assert torch.allclose(r_ptr[:3], logits_all.to(torch.float16).float(), atol=1e-6)

    # Stage 2 uncached crop batch with ref=None: cleanly skips KL (NO crash on V5E1!).
    r_ptr2, r_sub2, skip_s2, st_s2 = pl.resolve_grpo_offline_ref_for_batch(
        reloaded, raw_s2, beta_kl=0.02, device=torch.device("cpu"), dtype=torch.float32,
        has_live_ref=False, skip_uncached=True,
    )
    assert st_s2 == "skipped_uncached" and skip_s2 is True and r_ptr2 is None and r_sub2 is None

    # Verify run_stage_a_grpo_step executes cleanly on skipped stage2 batch with kl == 0.0!
    _, s2_parts = grpo.run_stage_a_grpo_step(
        {"pointer_logits": torch.randn(4, 208), "subpatch_xy": torch.rand(4, 2)},
        {"target_bbox_norm1000": raw_s2["target_bbox_norm1000"], "orig_wh": raw_s2["orig_wh"], "sample_weight": raw_s2["sample_weight"]},
        r_ptr2,
        r_sub2,
        grid_h=13,
        grid_w=16,
        stage="stage2",
        cfg=grpo.StageAGrpoConfig(beta_kl=0.02, sft_anchor_weight=0.0, simcc_aux_weight=0.0),
        skip_kl=skip_s2,
    )
    assert float(s2_parts["grpo_kl"].item()) == 0.0

    # When skip_uncached=False explicitly, missing ref fails closed with RuntimeError.
    with pytest.raises(RuntimeError, match="offline_ref_table missed"):
        pl.resolve_grpo_offline_ref_for_batch(
            reloaded, raw_s2, beta_kl=0.02, device=torch.device("cpu"), dtype=torch.float32,
            has_live_ref=False, skip_uncached=False,
        )


def test_minor_cleanups_fa2_guard_tile_decoded_size_tpu_cwd_and_eval_vis() -> None:
    # 1. flash_attention_2 guard under shared_visual_prefix=True
    inner_fa2 = _make_faithful_vl(d_model=32, attn_implementation="flash_attention_2")
    head, simcc = _make_mini_heads(d_model=32, num_patches=12)
    seq_len = 2 + 12 + 1 + 6
    b = {
        "pixel_values": torch.randn(12, 8),
        "image_grid_thw": torch.tensor([[1, 1, 12]], dtype=torch.long),
        "input_ids": torch.randint(1, 50, (2, seq_len)),
        "attention_mask": torch.ones((2, seq_len), dtype=torch.long),
        "last_token_idx": torch.full((2,), seq_len - 1, dtype=torch.long),
    }
    with pytest.raises(ValueError, match="flash_attention"):
        v2.forward_k_packed_bundle(
            inner_fa2, head, simcc, b, _make_vis_kw(), 1, 2, 12, shared_visual_prefix=True
        )

    # 2. pack_tile_routing_siblings uses decoded tile_src_size (pil.size) instead of stale pack.orig_w/h
    im = Image.new("RGB", (800, 600), color=(10, 20, 30))
    pack_stale = sad.MultiQueryPack(
        image_sha256="e" * 64,
        jpeg_bytes=sad.encode_image_to_jpeg_bytes(im, quality=85),
        orig_w=1920,  # intentionally stale vs actual 800x600 JPEG!
        orig_h=1080,
        queries=[
            {"instruction": "q0", "bbox_norm1000": [50, 50, 120, 120], "point_norm1000": [85, 85]},
            {"instruction": "q1", "bbox_norm1000": [80, 80, 150, 150], "point_norm1000": [115, 115]},
        ],
    )
    gb = sad.build_grouped_tile_routing_batch(pack_stale, stage="stage1", query_idx=0, max_tiles=4, rng=random.Random(1))
    assert gb["tile_src_size"] == (800, 600)
    packed = sad.pack_tile_routing_siblings(gb, pack_stale, primary_query_idx=0, pack_k=2, stage="stage1")
    # For any tile containing q0 (top-left), q1 MUST also be detected as positive using actual 800x600 coords!
    for ti in range(4):
        if float(gb["tile_contains_gt"][ti].item()) > 0.5:
            assert float(packed["present_target"][ti * 2 + 1].item()) == 1.0
            assert float(packed["sample_weight"][ti * 2 + 1].item()) == 1.0

    # 3. tpu_muon_split cautious_wd fails loudly if native TPU optimizer lacks cautious_wd
    import unittest.mock as mock
    fake_tpu_opts = SimpleNamespace(
        Muon=lambda lr, weight_decay, momentum, nesterov, ns_steps, use_bfloat16_moments, foreach: None,
        AdamW=lambda lr, weight_decay, use_bfloat16_moments, foreach: None,
    )
    p = nn.Parameter(torch.randn(4, 4))
    pgs = [{"name": "llm_2d", "params": [p], "lr": 1e-3, "weight_decay": 0.01, "use_muon": True}]
    fake_dev = SimpleNamespace(type="tpu")
    with mock.patch.object(torch, "tpu", SimpleNamespace(optimizers=fake_tpu_opts), create=True):
        with pytest.raises(NotImplementedError, match="cautious_wd"):
            v2.build_v2_optimizer(pgs, "tpu_muon", fake_dev, cautious_wd=True)

    # 4. make_shared_vision_fn enforces .eval() on vision_tower & multi_modal_projector
    vl = _MiniVL(d_model=16, vis_in=8, vis_out=8)
    vl.train()
    assert vl.vision_tower.training and vl.multi_modal_projector.training
    vis_fn = pd.make_shared_vision_fn(vl)
    assert not vl.vision_tower.training and not vl.multi_modal_projector.training
    vl.train()
    _ = vis_fn({"pixel_values": torch.randn(2, 8)})
    assert not vl.vision_tower.training and not vl.multi_modal_projector.training

