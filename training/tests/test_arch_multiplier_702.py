"""CPU-only unit tests for #702 algorithmic compute & accuracy multipliers:

1. Early-layer query-guided visual token pruning (`training/visual_token_pruning.py`
   + opt-in hook in `training/run_v6e_stage_a_v2.py` + honest FLOP accounting in
   `training/train_executioner.py`).
2. Test-time continuous peak-centered foveal zoom (`training/foveal_zoom.py`
   + opt-in hook in `training/eval_stage_a.py`).
"""

from __future__ import annotations

import math
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_stage_a as esa
import foveal_zoom as fz
import run_v6e_stage_a_v2 as v2
import train_executioner as te


@dataclass
class _MirrorLfm3Config:
    """Faithful config mirror of local merged_strict/merged_lfm3_vl_2b/configuration_lfm3.py."""

    vocab_size: int = 256
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 8
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    max_position_embeddings: int = 2048
    norm_eps: float = 1e-5
    conv_L_cache: int = 7
    conv_bias: bool = False
    layer_types: list[str] = field(
        default_factory=lambda: [
            "conv",
            "conv",
            "full_attention",
            "conv",
            "sliding_attention",
            "conv",
            "full_attention",
            "conv",
        ]
    )
    rope_parameters: dict = field(
        default_factory=lambda: {
            "full_attention": {"rope_type": "default", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
        }
    )
    sliding_window: int | None = 32
    use_sandwich_norm: bool = True
    use_cache: bool = False
    _attn_implementation: str = "eager"


class _MirrorLfm3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        h = hidden_states.to(torch.float32)
        var = h.pow(2).mean(-1, keepdim=True)
        return self.weight * (h * torch.rsqrt(var + self.variance_epsilon)).to(input_dtype)


class _MirrorLfm3RotaryEmbedding(nn.Module):
    """Exact mirror of Lfm3RotaryEmbedding zero-tail partial RoPE."""

    def __init__(self, config: _MirrorLfm3Config) -> None:
        super().__init__()
        self.layer_types = sorted(set(config.layer_types) & set(config.rope_parameters))
        for lt in self.layer_types:
            base = config.rope_parameters[lt]["rope_theta"]
            prf = config.rope_parameters[lt].get("partial_rotary_factor", 1.0)
            dim = config.head_dim
            rope_angles = int(prf * dim) // 2
            inv_freq = 1.0 / (base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / dim))
            inv_freq = torch.cat((inv_freq, torch.zeros(dim // 2 - rope_angles, dtype=torch.float32)))
            self.register_buffer(f"{lt}_inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, layer_type: str):
        inv_freq = getattr(self, f"{layer_type}_inv_freq")
        freqs = position_ids[..., None].float() * inv_freq.to(device=x.device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _MirrorLfm3MLP(nn.Module):
    def __init__(self, config: _MirrorLfm3Config) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w3 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def _mirror_rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


class _MirrorLfm3Attention(nn.Module):
    """Exact mirror of Lfm3Attention (QK RMSNorm, sigmoid head gate, GQA, sliding window)."""

    def __init__(self, config: _MirrorLfm3Config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = _MirrorLfm3RMSNorm(self.head_dim, eps=config.norm_eps)
        self.k_norm = _MirrorLfm3RMSNorm(self.head_dim, eps=config.norm_eps)
        self.gate_proj = nn.Linear(config.hidden_size, config.num_attention_heads, bias=False)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        c, s = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
        q = ((q.float() * c) + (_mirror_rotate_half(q.float()) * s)).to(q.dtype)
        k = ((k.float() * c) + (_mirror_rotate_half(k.float()) * s)).to(k.dtype)
        if self.num_key_value_groups > 1:
            b, h_kv, sl, hd = k.shape
            k = k[:, :, None, :, :].expand(b, h_kv, self.num_key_value_groups, sl, hd).reshape(b, -1, sl, hd)
            v = v[:, :, None, :, :].expand(b, h_kv, self.num_key_value_groups, sl, hd).reshape(b, -1, sl, hd)
        attn_w = torch.matmul(q, k.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            attn_w = attn_w + attention_mask
        attn_w = F.softmax(attn_w, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(attn_w, v).transpose(1, 2).contiguous()
        gate = torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)
        out = (out * gate).reshape(*input_shape, -1).contiguous()
        return self.o_proj(out), attn_w


class _MirrorLfm3ShortConv(nn.Module):
    """Exact mirror of Lfm3ShortConv including `_segmented_conv` with `seq_idx`."""

    def __init__(self, config: _MirrorLfm3Config, layer_idx: int) -> None:
        super().__init__()
        self.conv_kernel_size = config.conv_L_cache
        self.bias = config.conv_bias
        self.conv = nn.Conv1d(
            in_channels=config.hidden_size,
            out_channels=config.hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=config.hidden_size,
            bias=self.bias,
            padding=self.conv_kernel_size - 1,
        )
        self.in_proj = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=self.bias)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=self.bias)
        self.layer_type = config.layer_types[layer_idx]

    def forward(self, hidden_states, past_key_values=None, attention_mask=None, seq_idx=None):
        if attention_mask is not None:
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)
        bcx = self.in_proj(hidden_states).transpose(-1, -2)
        b_g, c_g, x = bcx.chunk(3, dim=-2)
        h = b_g * x
        if attention_mask is not None:
            h = h * attention_mask[:, None, :].to(h.dtype)
        if seq_idx is not None:
            ks = self.conv_kernel_size
            si = F.pad(seq_idx, (h.shape[-1] - seq_idx.shape[-1] + ks - 1, 0), value=-1)
            windows = F.pad(h, (ks - 1, 0)).unfold(-1, ks, 1)
            si_win = si.unfold(-1, ks, 1)
            same_doc = (si_win == si_win[..., -1:]).unsqueeze(1)
            h = torch.einsum("bdtk,dk->bdt", windows * same_doc.to(windows.dtype), self.conv.weight.squeeze(1))
            if self.bias and self.conv.bias is not None:
                h = h + self.conv.bias[None, :, None]
        else:
            h = self.conv(h.to(self.conv.weight.dtype))[..., : h.shape[-1]].to(h.dtype)
        return self.out_proj((c_g * h).transpose(-1, -2).contiguous())


class _MirrorLfm3DecoderLayer(nn.Module):
    def __init__(self, config: _MirrorLfm3Config, layer_idx: int) -> None:
        super().__init__()
        self.is_attention_layer = config.layer_types[layer_idx] in ("full_attention", "sliding_attention")
        self.use_sandwich_norm = config.use_sandwich_norm
        if self.is_attention_layer:
            self.self_attn = _MirrorLfm3Attention(config, layer_idx)
        else:
            self.conv = _MirrorLfm3ShortConv(config, layer_idx)
        self.feed_forward = _MirrorLfm3MLP(config)
        self.operator_norm = _MirrorLfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = _MirrorLfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
        if self.use_sandwich_norm:
            self.post_operator_norm = _MirrorLfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
            self.post_ffn_norm = _MirrorLfm3RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(
        self,
        hidden_states,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        seq_idx=None,
        **kwargs,
    ):
        residual = hidden_states
        if self.is_attention_layer:
            h, _ = self.self_attn(
                hidden_states=self.operator_norm(hidden_states),
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )
        else:
            h = self.conv(
                hidden_states=self.operator_norm(hidden_states),
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                seq_idx=seq_idx,
            )
        if self.use_sandwich_norm:
            h = self.post_operator_norm(h)
        h = h + residual
        ffn_out = self.feed_forward(self.ffn_norm(h))
        if self.use_sandwich_norm:
            ffn_out = self.post_ffn_norm(ffn_out)
        return h + ffn_out


class _MirrorLfm3Model(nn.Module):
    def __init__(self, config: _MirrorLfm3Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([_MirrorLfm3DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.rotary_emb = _MirrorLfm3RotaryEmbedding(config)
        self.embedding_norm = _MirrorLfm3RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=False,
        return_dict=True,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        b, s, _ = inputs_embeds.shape
        if position_ids is None:
            position_ids = torch.arange(s, device=inputs_embeds.device).unsqueeze(0).expand(b, s)
        masks = vtp._build_default_causal_masks(self.config, inputs_embeds, attention_mask, position_ids)
        pos_emb = {lt: self.rotary_emb(inputs_embeds, position_ids, lt) for lt in self.rotary_emb.layer_types}
        h = inputs_embeds
        for i, layer in enumerate(self.layers):
            lt = self.config.layer_types[i]
            h = layer(h, attention_mask=masks.get(lt), position_embeddings=pos_emb.get(lt), position_ids=position_ids)
        h = self.embedding_norm(h)
        return types.SimpleNamespace(last_hidden_state=h, past_key_values=past_key_values)


def _make_tiny_real_lfm3(layer_types: list[str] | None = None, hidden_size: int = 64, seed: int = 7):
    if layer_types is None:
        # Exact LFM3-VL-2B repeating pattern: conv, conv, full_attention, conv, sliding_attention, conv, full_attention, conv
        layer_types = [
            "conv",
            "conv",
            "full_attention",
            "conv",
            "sliding_attention",
            "conv",
            "full_attention",
            "conv",
        ]
    torch.manual_seed(seed)
    cfg = _MirrorLfm3Config(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        max_position_embeddings=2048,
        conv_L_cache=7,
        conv_bias=False,
        layer_types=layer_types,
        sliding_window=32,
        use_sandwich_norm=True,
        use_cache=False,
        _attn_implementation="eager",
    )
    model = _MirrorLfm3Model(cfg).float()
    return cfg, model


# ---------------------------------------------------------------------------
# Deliverable 1: Early-layer query-guided visual token pruning
# ---------------------------------------------------------------------------






# ---------------------------------------------------------------------------
# Deliverable 2: Test-time continuous peak-centered foveal zoom
# ---------------------------------------------------------------------------


def test_foveal_crop_clamping_corners_edges_and_32_9_ultrawide() -> None:
    cases = [
        (1920, 1080, 672, 672),
        (3840, 2160, 512, 512),
        (5120, 1440, 672, 672),  # 32:9 ultrawide
        (3840, 1080, 672, 672),  # 32:9 ultrawide
        (1080, 1920, 512, 512),  # portrait
    ]
    anchors = [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (1.0, 1.0),
        (0.5, 0.0),
        (0.5, 1.0),
        (0.0, 0.5),
        (1.0, 0.5),
        (0.5, 0.5),
        (0.317, 0.723),
    ]
    for iw, ih, cw, ch in cases:
        for cx, cy in anchors:
            box = fz.compute_foveal_crop_box(cx, cy, iw, ih, crop_w=cw, crop_h=ch)
            assert 0.0 <= box.x0 < box.x1 <= iw
            assert 0.0 <= box.y0 < box.y1 <= ih
            assert box.crop_w == min(cw, iw)
            assert box.crop_h == min(ch, ih)

            # Exact round-trip across interior and boundary crop points
            for u, v in ((0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (0.123456, 0.876543)):
                xf, yf = fz.map_foveal_point_to_full(u, v, box, clamp=False, coord_scale=1.0)
                u2, v2 = fz.map_full_point_to_foveal(xf, yf, box, clamp=False, coord_scale=1.0)
                assert abs(u2 - u) < 1e-6, f"u roundtrip err={abs(u2-u)}"
                assert abs(v2 - v) < 1e-6, f"v roundtrip err={abs(v2-v)}"

                xf_k, yf_k = fz.map_foveal_point_to_full(u * 1000.0, v * 1000.0, box, clamp=False, coord_scale=1000.0)
                u2_k, v2_k = fz.map_full_point_to_foveal(xf_k, yf_k, box, clamp=False, coord_scale=1000.0)
                assert abs(u2_k - u * 1000.0) < 1e-6
                assert abs(v2_k - v * 1000.0) < 1e-6

    # Small image smaller than crop shrinks gracefully
    small_box = fz.compute_foveal_crop_box(0.4, 0.6, 320, 240, crop_w=672, crop_h=672)
    assert small_box.to_int_box() == (0, 0, 320, 240)

    # Adaptive mode scales with image resolution and respects [min_crop, max_crop]
    ad_1080 = fz.compute_foveal_crop_box(0.5, 0.5, 1920, 1080, adaptive=True, adaptive_frac=0.35, min_crop=256, max_crop=1024)
    ad_4k = fz.compute_foveal_crop_box(0.5, 0.5, 3840, 2160, adaptive=True, adaptive_frac=0.35, min_crop=256, max_crop=1024)
    assert ad_4k.crop_w > ad_1080.crop_w
    assert 256 <= ad_1080.crop_w <= 1024 and 256 <= ad_4k.crop_w <= 1024

    # Aspect-preserving mode on 32:9 ultrawide stays well-proportioned around the peak
    uw_pa = fz.compute_foveal_crop_box(0.2, 0.5, 5120, 1440, crop_w=672, crop_h=672, preserve_aspect=True)
    assert uw_pa.crop_w > uw_pa.crop_h
    assert uw_pa.crop_w <= 5120 and uw_pa.crop_h <= 1440


def test_foveal_peak_selection_top1_and_gated_top2() -> None:
    gh, gw = 16, 28
    logits = np.zeros((gh, gw), dtype=np.float32)
    logits[4, 6] = 10.0
    logits[12, 22] = 9.7  # strong secondary peak (~0.74x of top-1)

    peaks_gated_on = fz.locate_heatmap_peaks(
        logits, grid_h=gh, grid_w=gw, top_k=2, is_prob=False, min_separation_patches=2.0, peak_conf_ratio=0.60
    )
    assert len(peaks_gated_on) == 2
    assert (peaks_gated_on[0].patch_row, peaks_gated_on[0].patch_col) == (4, 6)
    assert (peaks_gated_on[1].patch_row, peaks_gated_on[1].patch_col) == (12, 22)

    # Suppress top-2 when confidence ratio gate is stricter than peak2/peak1
    peaks_gated_off = fz.locate_heatmap_peaks(
        logits, grid_h=gh, grid_w=gw, top_k=2, is_prob=False, min_separation_patches=2.0, peak_conf_ratio=0.90
    )
    assert len(peaks_gated_off) == 1

    # Continuous sub-patch refinement places center strictly inside target patch
    peaks_sp = fz.locate_heatmap_peaks(
        logits, grid_h=gh, grid_w=gw, top_k=1, is_prob=False, subpatch_xy=(0.25, 0.75)
    )
    assert abs(peaks_sp[0].x_norm - (6.25 / gw)) < 1e-6
    assert abs(peaks_sp[0].y_norm - (4.75 / gh)) < 1e-6


def test_foveal_two_pass_eval_end_to_end_and_top2_rerank() -> None:
    iw, ih = 2560, 1440
    img = Image.new("RGB", (iw, ih), (20, 20, 20))
    # Paint a bright unique target pixel at peak #2 location (x=2000, y=1000)
    tx, ty = 2000, 1000
    img.putpixel((tx, ty), (255, 0, 255))

    gh, gw = 16, 28
    logits = torch.zeros(gh * gw)
    p1_r, p1_c = 3, 5
    p2_r, p2_c = int(ty / ih * gh), int(tx / iw * gw)
    logits[p1_r * gw + p1_c] = 10.0
    logits[p2_r * gw + p2_c] = 9.8  # ratio ~0.82 >= 0.60

    def stage1_fn(_im, _inst):
        return {"pointer_logits": logits, "grid_hw": (gh, gw)}

    def stage2_fn(crop_im: Image.Image, _inst: str):
        # Detect if the magenta target pixel is inside this crop
        arr = np.asarray(crop_im)
        hits = np.argwhere((arr[:, :, 0] == 255) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 255))
        if len(hits) > 0:
            hy, hx = float(hits[0, 0]), float(hits[0, 1])
            return {
                "xy_norm1000": [(hx / crop_im.size[0]) * 1000.0, (hy / crop_im.size[1]) * 1000.0],
                "present_logit": 5.0,
                "ptr_peak_conf": 0.95,
            }
        return {
            "xy_norm1000": [500.0, 500.0],
            "present_logit": -5.0,
            "ptr_peak_conf": 0.1,
        }

    res = esa.predict_foveal_two_pass_zero_gt(
        img,
        "click the magenta dot",
        stage1_fn,
        stage2_fn,
        crop_w=672,
        crop_h=672,
        top2_gate_ratio=0.60,
        letterbox_stage1=False,
    )
    assert res["num_stage2_calls"] == 2
    assert res["selected_rank"] == 1  # reranked to peak #2!
    pred_x_px = res["xy_norm01"][0] * iw
    pred_y_px = res["xy_norm01"][1] * ih
    assert abs(pred_x_px - tx) < 1e-4
    assert abs(pred_y_px - ty) < 1e-4

    # Single-pass Stage-2 when top-2 gate is disabled
    res_top1 = fz.run_foveal_two_pass_eval(
        img, "click", stage1_fn, stage2_fn, crop_w=672, crop_h=672, top2_gate_ratio=None
    )
    assert res_top1["num_stage2_calls"] == 1
    assert res_top1["selected_rank"] == 0

    # Plain (x, y) fallback works without heatmap
    res_fb = fz.run_foveal_two_pass_eval(
        img,
        "click",
        lambda _im, _q: ((tx / iw) * 1000.0, (ty / ih) * 1000.0),
        stage2_fn,
        crop_w=512,
        crop_h=512,
        top2_gate_ratio=None,
    )
    assert res_fb["num_stage2_calls"] == 1
    assert abs(res_fb["xy_norm01"][0] * iw - tx) < 1e-4
    assert abs(res_fb["xy_norm01"][1] * ih - ty) < 1e-4


# ---------------------------------------------------------------------------
# Adversarial gate regression tests (4 P0 blockers + 6 minors)
# ---------------------------------------------------------------------------





