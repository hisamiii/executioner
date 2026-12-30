"""v12_14 gated SubPatchOffsetHead closing the 16.13pp intra-patch precision gap.

Implements Pillar 3 of ``docs/V12_60PLUS_BLUEPRINT.md``:
  - Replaces ungated sigmoid sub-patch regression (which collapsed toward the 0.5
    patch center because missed patches dragged gradients) with a centered, bounded
    ``offset = max_offset * tanh(raw / max_offset)`` head in ``[-0.5, 0.5]^2`` patch
    units, zero-initialized at the output projection for exact center parity at init.
  - Supports ``soft -> hard`` and ``soft -> topk`` patch-hit gate annealing
    (:class:`SubPatchGateSchedule`) so early SFT steps get smooth probability-weighted
    signal while later steps only train sub-patch offsets on hit patches (strictly
    zero gradient on missed patches, zero NaN on all-miss batches).
  - Includes optional sigmoid-bounded uncertainty (``log_sigma``) + gated Gaussian
    NLL, exact coordinate transforms (``point_to_offset`` / ``offset_to_point``),
    3x3 local neighborhood soft-argmax decoding (``decode_local_3x3_subpatch``),
    and an end-to-end :class:`PointerWithSubPatchOffset` combiner.

Pure PyTorch, CPU/CUDA/XLA-safe, deterministic, Loom-compatible (<0.03% params).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "LOG_SIGMA_MIN",
    "LOG_SIGMA_MAX",
    "SubPatchOutput",
    "SubPatchGateSchedule",
    "SubPatchOffsetHead",
    "PointerWithSubPatchOffset",
    "bounded_log_sigma",
    "patch_centers",
    "point_to_offset",
    "offset_to_point",
    "soft_attended_token",
    "top1_patch_token",
    "make_hit_gate",
    "gated_smooth_l1",
    "gated_smooth_l1_loss",
    "gated_gaussian_nll",
    "gated_gaussian_nll_loss",
    "decode_local_3x3_subpatch",
    "is_v12_head_adam_param",
]

LOG_SIGMA_MIN: float = math.log(1e-2)
LOG_SIGMA_MAX: float = math.log(5e-1)


def bounded_log_sigma(raw: torch.Tensor) -> torch.Tensor:
    """Map unbounded ``raw`` to ``log_sigma`` in ``[LOG_SIGMA_MIN, LOG_SIGMA_MAX]``.

    Sigmoid bounding preserves smooth non-zero gradients everywhere including at
    zero initialization (where ``sigma ~= 0.0707`` patch units).
    """
    return LOG_SIGMA_MIN + (LOG_SIGMA_MAX - LOG_SIGMA_MIN) * torch.sigmoid(raw)


@dataclass
class SubPatchOutput:
    """Forward output of :class:`SubPatchOffsetHead`."""

    offset: torch.Tensor
    raw: torch.Tensor
    log_sigma: torch.Tensor | None = None


@dataclass(frozen=True)
class SubPatchGateSchedule:
    """Step scheduler annealing patch-hit gating from ``soft`` to ``hard`` or ``topk``.

    Blueprint Section 3.3 default: use ``"soft"`` for the first ``soft_frac = 0.30``
    of training steps so cold-start gradients stay alive, then transition to
    ``final_mode`` (``"hard"`` or ``"topk"``) so missed patches exert zero pull
    toward the patch center.
    """

    total_steps: int
    soft_frac: float = 0.30
    final_mode: str = "hard"
    topk: int = 3

    def __post_init__(self) -> None:
        if self.total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {self.total_steps}")
        if not (0.0 <= self.soft_frac <= 1.0):
            raise ValueError(f"soft_frac must be in [0, 1], got {self.soft_frac}")
        if self.final_mode not in ("hard", "topk", "soft"):
            raise ValueError(f"invalid final_mode {self.final_mode!r}")
        if self.topk <= 0:
            raise ValueError(f"topk must be positive, got {self.topk}")

    def mode_at_step(self, step: int) -> str:
        """Return active gate mode (``'soft'``, ``'topk'``, or ``'hard'``) at ``step``."""
        progress = float(max(0, int(step))) / float(self.total_steps)
        if progress < self.soft_frac:
            return "soft"
        return self.final_mode

    def gate_at_step(
        self,
        logits: torch.Tensor,
        gt_patch_idx: torch.Tensor,
        step: int,
        detach: bool = True,
    ) -> tuple[torch.Tensor, str]:
        """Compute the scheduled hit gate ``[B]`` and return ``(gate, active_mode)``."""
        mode = self.mode_at_step(step)
        gate = make_hit_gate(logits, gt_patch_idx, mode=mode, topk=self.topk, detach=detach)
        return gate, mode


class SubPatchOffsetHead(nn.Module):
    """Lightweight MLP regressing bounded ``(dx, dy)`` in ``[-max_offset, max_offset]^2``.

    Conditioned on ``[query_state ; attended_token]`` (``[B, 2*d_model]``). The final
    linear layer is zero-initialized so warm-start predictions start at exact
    patch-center parity (``dx = dy = 0``).
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 128,
        predict_uncertainty: bool = False,
        max_offset: float = 0.5,
        init_std: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model <= 0 or hidden_dim <= 0:
            raise ValueError("d_model and hidden_dim must be positive")
        if not (0.0 < max_offset <= 0.5):
            raise ValueError("max_offset must be in (0, 0.5]")
        if init_std < 0.0:
            raise ValueError("init_std must be non-negative")
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.predict_uncertainty = bool(predict_uncertainty)
        self.max_offset = float(max_offset)
        self.init_std = float(init_std)

        self.in_norm = nn.LayerNorm(2 * self.d_model)
        self.fc1 = nn.Linear(2 * self.d_model, self.hidden_dim)
        self.act = nn.SiLU()
        out_dim = 4 if self.predict_uncertainty else 2
        self.fc2 = nn.Linear(self.hidden_dim, out_dim)

        if self.init_std > 0.0:
            nn.init.normal_(self.fc2.weight, mean=0.0, std=self.init_std)
        else:
            nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, query_state: torch.Tensor, attended_token: torch.Tensor) -> SubPatchOutput:
        if query_state.shape != attended_token.shape:
            raise ValueError(
                f"query_state {tuple(query_state.shape)} and attended_token "
                f"{tuple(attended_token.shape)} must have identical [B, D] shapes"
            )
        if query_state.dim() != 2 or query_state.shape[-1] != self.d_model:
            raise ValueError(f"expected [B, {self.d_model}] inputs, got {tuple(query_state.shape)}")
        x = torch.cat([query_state, attended_token], dim=-1)
        h = self.act(self.fc1(self.in_norm(x)))
        out = self.fc2(h)
        raw = out[..., :2]
        offset = self.max_offset * torch.tanh(raw / self.max_offset)
        log_sigma = bounded_log_sigma(out[..., 2:]) if self.predict_uncertainty else None
        return SubPatchOutput(offset=offset, raw=raw, log_sigma=log_sigma)

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, hidden_dim={self.hidden_dim}, "
            f"predict_uncertainty={self.predict_uncertainty}, max_offset={self.max_offset}"
        )


def patch_centers(
    grid_h: int,
    grid_w: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``[P, 2]`` normalized ``(x, y)`` centers in ``[0, 1]^2``, row-major."""
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError("grid_h and grid_w must be positive")
    ys = (torch.arange(grid_h, device=device, dtype=dtype) + 0.5) / float(grid_h)
    xs = (torch.arange(grid_w, device=device, dtype=dtype) + 0.5) / float(grid_w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)


def point_to_offset(
    points_norm: torch.Tensor,
    patch_idx: torch.Tensor,
    grid_h: int,
    grid_w: int,
    clamp: bool = True,
) -> torch.Tensor:
    """Convert ``[B, 2]`` normalized ``[0, 1]^2`` points to patch-unit offsets ``[-0.5, 0.5]^2``."""
    centers = patch_centers(grid_h, grid_w, device=points_norm.device, dtype=points_norm.dtype)
    c = centers[patch_idx.long()]
    scale = points_norm.new_tensor([float(grid_w), float(grid_h)])
    off = (points_norm - c) * scale
    if clamp:
        off = off.clamp(-0.5, 0.5)
    return off


def offset_to_point(
    patch_idx: torch.Tensor,
    offset: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Convert patch indices + bounded offsets to normalized ``[0, 1]^2`` points."""
    centers = patch_centers(grid_h, grid_w, device=offset.device, dtype=offset.dtype)
    c = centers[patch_idx.long()]
    scale = offset.new_tensor([float(grid_w), float(grid_h)])
    return (c + offset / scale).clamp(0.0, 1.0)


def soft_attended_token(patch_tokens: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
    """Compute attention-weighted patch token ``[B, D]`` from ``[B, P, D]`` and ``[B, P]``."""
    return torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)


def top1_patch_token(
    patch_tokens: torch.Tensor,
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather the hard argmax patch token ``[B, D]`` and its indices ``[B]``."""
    top1_idx = logits.argmax(dim=-1)
    b = patch_tokens.shape[0]
    token = patch_tokens[torch.arange(b, device=patch_tokens.device), top1_idx]
    return token, top1_idx


def make_hit_gate(
    logits: torch.Tensor,
    gt_patch_idx: torch.Tensor,
    mode: str = "soft",
    topk: int = 3,
    detach: bool = True,
) -> torch.Tensor:
    """Compute patch-hit gate ``[B]`` in ``[0, 1]`` for ``SubPatchOffsetHead`` loss gating.

    Modes:
      - ``"hard"``: ``1.0`` iff ``argmax(logits) == gt_patch_idx``, else ``0.0``.
      - ``"soft"``: ``softmax(logits)[gt_patch_idx]`` (smooth probability of GT patch).
      - ``"topk"``: ``1.0`` iff ``gt_patch_idx`` is within top-``k`` logits, else ``0.0``.
    """
    gt = gt_patch_idx.long()
    if mode == "hard":
        gate = (logits.argmax(dim=-1) == gt).to(torch.float32)
    elif mode == "soft":
        probs = F.softmax(logits.float(), dim=-1)
        gate = probs.gather(-1, gt.unsqueeze(-1)).squeeze(-1)
    elif mode == "topk":
        k = max(1, min(int(topk), int(logits.shape[-1])))
        topk_idx = logits.topk(k, dim=-1).indices
        gate = (topk_idx == gt.unsqueeze(-1)).any(dim=-1).to(torch.float32)
    else:
        raise ValueError(f"unknown gate mode {mode!r}; expected 'hard' | 'soft' | 'topk'")
    return gate.detach() if detach else gate


def gated_smooth_l1_loss(
    offset: torch.Tensor,
    target: torch.Tensor,
    gate: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-hit-gated Smooth-L1 loss on ``(dx, dy)`` in patch units.

    Strictly zero gradient flows into ``offset[i]`` whenever ``gate[i] == 0``.
    All-miss batches (``gate.sum() == 0``) return ``0.0`` cleanly with zero NaN.

    Returns:
        ``(per_sample [B], masked_mean scalar)``.
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be positive, got {beta}")
    diff = offset.float() - target.float()
    abs_diff = diff.abs()
    per_dim = torch.where(abs_diff < beta, 0.5 * diff * diff / beta, abs_diff - 0.5 * beta)
    g = gate.float()
    per_sample = per_dim.mean(dim=-1) * g
    denom = g.sum().clamp_min(1.0)
    return per_sample, per_sample.sum() / denom


def gated_gaussian_nll_loss(
    offset: torch.Tensor,
    target: torch.Tensor,
    log_sigma: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-hit-gated per-axis Gaussian NLL loss for uncertainty-aware offset regression."""
    ls = log_sigma.float()
    sigma = ls.exp()
    err = offset.float() - target.float()
    nll = 0.5 * math.log(2.0 * math.pi) + ls + 0.5 * (err / sigma).square()
    g = gate.float()
    per_sample = nll.mean(dim=-1) * g
    denom = g.sum().clamp_min(1.0)
    return per_sample, per_sample.sum() / denom


# Canonical aliases matching training/optim_and_losses.py & training/train_executioner.py
gated_smooth_l1 = gated_smooth_l1_loss
gated_gaussian_nll = gated_gaussian_nll_loss


def decode_local_3x3_subpatch(
    logits: torch.Tensor,
    grid_h: int,
    grid_w: int,
    offset: torch.Tensor | None = None,
    blend_offset: float = 0.5,
) -> torch.Tensor:
    """Decode ``[B, P]`` logits via 3x3 local neighborhood soft-argmax + optional offset.

    Mirrors ``--use-local-3x3`` in ``train_executioner.py`` (+0.88pp on ScreenSpot-Pro),
    optionally blending the predicted sub-patch offset on the argmax patch.

    Returns:
        ``[B, 2]`` normalized ``(x, y)`` coordinates in ``[0, 1]^2``.
    """
    b, p = logits.shape
    if grid_h * grid_w != p:
        raise ValueError(f"grid {grid_h}x{grid_w} != P={p}")
    l_2d = logits.float().view(b, grid_h, grid_w)
    top1 = logits.argmax(dim=-1)
    gy = top1 // grid_w
    gx = top1 % grid_w

    # Pad logits with -inf by 1 cell on all sides so 3x3 gather is branch-free.
    padded = F.pad(l_2d, (1, 1, 1, 1), value=float("-inf"))
    offs_y = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=logits.device)
    offs_x = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=logits.device)
    ny = (gy.unsqueeze(-1) + 1 + offs_y.unsqueeze(0)).clamp(0, grid_h + 1)
    nx = (gx.unsqueeze(-1) + 1 + offs_x.unsqueeze(0)).clamp(0, grid_w + 1)
    batch_idx = torch.arange(b, device=logits.device).unsqueeze(-1)
    nb_logits = padded[batch_idx, ny, nx]  # [B, 9]
    nb_weights = F.softmax(nb_logits, dim=-1)  # [B, 9]

    cell_y = (gy.unsqueeze(-1) + offs_y.unsqueeze(0)).float().clamp(0.0, float(grid_h - 1))
    cell_x = (gx.unsqueeze(-1) + offs_x.unsqueeze(0)).float().clamp(0.0, float(grid_w - 1))
    exp_x = (nb_weights * (cell_x + 0.5)).sum(dim=-1) / float(grid_w)
    exp_y = (nb_weights * (cell_y + 0.5)).sum(dim=-1) / float(grid_h)
    pt_3x3 = torch.stack([exp_x, exp_y], dim=-1)

    if offset is not None:
        pt_off = offset_to_point(top1, offset.float(), grid_h, grid_w)
        alpha = float(max(0.0, min(1.0, blend_offset)))
        return ((1.0 - alpha) * pt_3x3 + alpha * pt_off).clamp(0.0, 1.0)
    return pt_3x3.clamp(0.0, 1.0)


def is_v12_head_adam_param(param_name: str) -> bool:
    """Return True if ``param_name`` must route to ``head_adam`` (never ``muon`` or ``0.1*lr``).

    Enforces Blueprint P0-4 / F4 so ``SubPatchOffsetHead``, ``UncertaintyCalibrationHead``,
    and ``InnerZoom`` gates (``iz_gamma_h``, ``iz_alpha_l``, ``iz_*``) always receive full
    head learning rate without weight-decay starvation.
    """
    low = str(param_name or "").lower()
    head_markers = (
        "subpatch_offset_head",
        "offset_head",
        "uncertainty_head",
        "iz_gamma_h",
        "iz_alpha_l",
        "iz_fuse",
        "iz_",
    )
    return any(m in low for m in head_markers)


class PointerWithSubPatchOffset(nn.Module):
    """End-to-end dot-product pointer + gated :class:`SubPatchOffsetHead` combiner."""

    def __init__(
        self,
        d_model: int,
        pointer_dim: int = 128,
        hidden_dim: int = 128,
        predict_uncertainty: bool = False,
        condition: str = "soft",
        max_offset: float = 0.5,
    ) -> None:
        super().__init__()
        if condition not in ("soft", "hard"):
            raise ValueError(f"condition must be 'soft' or 'hard', got {condition!r}")
        self.d_model = int(d_model)
        self.condition = condition
        self.q_proj = nn.Linear(d_model, pointer_dim, bias=False)
        self.k_proj = nn.Linear(d_model, pointer_dim, bias=False)
        self.scale = 1.0 / math.sqrt(float(pointer_dim))
        self.offset_head = SubPatchOffsetHead(
            d_model=d_model,
            hidden_dim=hidden_dim,
            predict_uncertainty=predict_uncertainty,
            max_offset=max_offset,
        )

    def forward(
        self,
        query_state: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        grid_h: int = 0,
        grid_w: int = 0,
    ) -> dict[str, torch.Tensor | None]:
        _, p, _ = patch_tokens.shape
        q = self.q_proj(query_state).unsqueeze(1)
        k = self.k_proj(patch_tokens)
        logits = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale
        if patch_mask is not None:
            pm = patch_mask.to(device=logits.device, dtype=torch.bool)
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            fill = -1e9 if logits.dtype == torch.float32 else -1e4
            logits = logits.masked_fill(~pm_safe, fill)
            attn = F.softmax(logits.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
            attn = torch.where(pm, attn, torch.zeros_like(attn)).to(patch_tokens.dtype)
        else:
            attn = F.softmax(logits.float(), dim=-1).to(patch_tokens.dtype)

        if self.condition == "soft":
            attended = soft_attended_token(patch_tokens, attn)
        else:
            attended, _ = top1_patch_token(patch_tokens, logits)
        out = self.offset_head(query_state, attended)
        top1_idx = logits.argmax(dim=-1)

        res: dict[str, torch.Tensor | None] = {
            "logits": logits,
            "attn": attn,
            "offset": out.offset,
            "raw": out.raw,
            "log_sigma": out.log_sigma,
            "top1_idx": top1_idx,
            "point_norm": None,
            "center_point_norm": None,
        }
        if grid_h > 0 and grid_w > 0:
            if grid_h * grid_w != p:
                raise ValueError(f"grid {grid_h}x{grid_w} != P={p}")
            res["point_norm"] = offset_to_point(top1_idx, out.offset, grid_h, grid_w)
            res["center_point_norm"] = offset_to_point(
                top1_idx, torch.zeros_like(out.offset), grid_h, grid_w
            )
        return res
