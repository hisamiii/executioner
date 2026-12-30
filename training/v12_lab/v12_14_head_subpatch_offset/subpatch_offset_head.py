"""Lightweight sub-patch ``(dx, dy) in [-0.5, 0.5]^2`` offset head (job ``v12_14_head_subpatch_offset``).

Motivation (ScreenSpot-Pro ``v10_grpo`` forensics, ``n=1,581``):
    pass-1 patch recall@1 is ``r1_patch = 30.23%`` while the unified pointer only hits
    ``s1_ptr = 14.11%`` -- a ``+16.12pp`` intra-patch gap. Conditional on the #1 attended
    patch being correct (478 samples), the pointer still misses ``53.35%`` of the time
    because the point falls back to the patch center instead of regressing *where inside
    the patch* the target lives. This module closes that gap with a continuous offset head.

Design:
    * Conditioned on the ``<ACT>`` query state ``h_q`` and the attended patch token
      ``v_att`` (soft attention-weighted sum, or hard top-1 gather): ``[h_q ; v_att]``.
    * Bounded output ``(dx, dy) = 0.5 * tanh(raw)`` in patch units (1.0 = one patch
      width/height), centered on the attended patch, so ``[-0.5, 0.5]^2`` exactly tiles
      the patch. ``tanh`` bounding is smooth, symmetric, and saturating (bounded
      gradients), unlike unbounded regression or sigmoid shifts.
    * Final layer is zero-initialized, so at init the head predicts exactly the patch
      center (``dx = dy = 0``): warm-starting from an existing checkpoint starts at
      exact parity with the center-only baseline.
    * Optional per-dimension log-sigma head for Gaussian NLL (uncertainty-aware
      regression); log-sigma is sigmoid-bounded to ``[LOG_SIGMA_MIN, LOG_SIGMA_MAX]``
      (sigma in ``[0.01, 0.5]`` patch units). The sigmoid bound (unlike a hard clamp)
      keeps gradients alive everywhere, including at the zero-init point.
    * Losses (smooth-L1 / Gaussian-NLL) are gated on the GT patch hit so the offset is
      only trained when the model attends the correct patch -- no gradient pollution
      from semantically wrong patches, and zero GT peeking at inference time.

Coordinate conventions (normalized image coords ``[0, 1]^2``, grid ``H x W = P`` patches):
    patch ``p`` -> row ``p // W``, col ``p % W``; center ``c_p = ((col+.5)/W, (row+.5)/H)``.
    GT target offset:  ``(dx, dy) = ((x - cx) * W, (y - cy) * H)`` clamped to ``[-.5, .5]``.
    Inference point:   ``(x, y) = ((col + .5 + dx)/W, (row + .5 + dy)/H)`` clamped to ``[0, 1]``.
    This is a centered re-parameterization of the existing ``sigmoid`` ``sub_xy in [0, 1]^2``
    in ``train_executioner.py``'s ``PointerAttentionHead`` (``dx = sub_x - 0.5``), with
    symmetric gradients and exact center parity at zero init.

CPU-only, deterministic, no GPU/NPU access. All functions are pure PyTorch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "SubPatchOffsetHead",
    "PointerWithSubPatchOffset",
    "SubPatchOutput",
    "bounded_log_sigma",
    "patch_centers",
    "point_to_offset",
    "offset_to_point",
    "soft_attended_token",
    "top1_patch_token",
    "make_hit_gate",
    "gated_smooth_l1",
    "gated_gaussian_nll",
]

# Bounds for the optional log-sigma head (patch units). sigma in [1e-2, 5e-1]
# covers sub-pixel-precise up to half-patch uncertainty.
LOG_SIGMA_MIN = math.log(1e-2)
LOG_SIGMA_MAX = math.log(5e-1)


def bounded_log_sigma(raw: torch.Tensor) -> torch.Tensor:
    """Map unbounded raw values to log-sigma in ``[LOG_SIGMA_MIN, LOG_SIGMA_MAX]``.

    Uses a scaled sigmoid rather than a hard clamp so the gradient never dies:
    ``log_sigma = MIN + (MAX - MIN) * sigmoid(raw)``. At ``raw = 0`` (zero-init)
    log-sigma sits at the midpoint, i.e. sigma ~= 0.071 patch units.
    """
    return LOG_SIGMA_MIN + (LOG_SIGMA_MAX - LOG_SIGMA_MIN) * torch.sigmoid(raw)


@dataclass
class SubPatchOutput:
    """Container for one forward pass of :class:`SubPatchOffsetHead`.

    Attributes:
        offset: Bounded ``(dx, dy)`` in ``[-0.5, 0.5]^2`` patch units, shape ``[B, 2]``.
        raw: Unbounded pre-tanh regression values, shape ``[B, 2]``.
        log_sigma: Sigmoid-bounded per-dimension log-sigma (patch units), shape
            ``[B, 2]``, or ``None`` when built with ``predict_uncertainty=False``.
    """

    offset: torch.Tensor
    raw: torch.Tensor
    log_sigma: torch.Tensor | None


class SubPatchOffsetHead(nn.Module):
    """MLP regressing a bounded sub-patch offset from query state + attended patch token.

    Args:
        d_model: Backbone hidden size ``D`` (e.g. 2048 for LFM3-VL-2B).
        hidden_dim: Bottleneck width of the head MLP (default 128 -> ~0.53M params at
            ``D=2048``, i.e. ``< 0.03%`` of a 1.88B backbone: lightweight by construction).
        predict_uncertainty: If True, add a second output pair predicting per-dimension
            ``log_sigma`` for Gaussian NLL training.
        max_offset: Bound ``m`` so ``offset = m * tanh(raw / m)``; with the default
            ``m = 0.5`` the output exactly covers ``[-0.5, 0.5]^2`` patch units.

    Input to ``forward`` is the concatenation ``[query_state ; attended_token]`` of two
    ``[B, D]`` tensors. The final linear layer is zero-initialized so the initial
    prediction is exactly the patch center (parity with the center-only baseline).
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 128,
        predict_uncertainty: bool = False,
        max_offset: float = 0.5,
    ) -> None:
        super().__init__()
        if d_model <= 0 or hidden_dim <= 0:
            raise ValueError("d_model and hidden_dim must be positive")
        if not (0.0 < max_offset <= 0.5):
            raise ValueError("max_offset must be in (0, 0.5] to stay inside one patch")
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.max_offset = float(max_offset)
        self.predict_uncertainty = bool(predict_uncertainty)

        self.in_norm = nn.LayerNorm(2 * self.d_model)
        self.fc1 = nn.Linear(2 * self.d_model, self.hidden_dim)
        self.act = nn.SiLU()
        out_dim = 4 if self.predict_uncertainty else 2
        self.fc2 = nn.Linear(self.hidden_dim, out_dim)
        # Zero-init the output layer: raw = 0 -> offset = 0 (exact patch-center parity)
        # and raw_sigma = 0 -> log_sigma at the sigmoid midpoint (sigma ~= 0.071 patch
        # units, a neutral prior) with full gradient flow through the sigmoid bound.
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, query_state: torch.Tensor, attended_token: torch.Tensor) -> SubPatchOutput:
        """Regress the bounded sub-patch offset.

        Args:
            query_state: ``<ACT>`` query hidden state, shape ``[B, D]``.
            attended_token: Attended patch token (soft or hard), shape ``[B, D]``.

        Returns:
            :class:`SubPatchOutput` with ``offset`` in ``[-max_offset, max_offset]^2``.
        """
        if query_state.shape != attended_token.shape:
            raise ValueError(
                f"query_state {tuple(query_state.shape)} and attended_token "
                f"{tuple(attended_token.shape)} must have identical [B, D] shapes"
            )
        if query_state.dim() != 2 or query_state.shape[-1] != self.d_model:
            raise ValueError(f"expected [B, {self.d_model}] inputs, got {tuple(query_state.shape)}")
        x = torch.cat([query_state, attended_token], dim=-1)  # [B, 2D]
        h = self.act(self.fc1(self.in_norm(x)))  # [B, H]
        out = self.fc2(h)  # [B, 2] or [B, 4]
        raw = out[..., :2]
        # offset = m * tanh(raw / m): exact bound, unit slope at raw = 0, symmetric.
        offset = self.max_offset * torch.tanh(raw / self.max_offset)
        log_sigma = None
        if self.predict_uncertainty:
            log_sigma = bounded_log_sigma(out[..., 2:])
        return SubPatchOutput(offset=offset, raw=raw, log_sigma=log_sigma)

    def extra_repr(self) -> str:
        return (
            f"d_model={self.d_model}, hidden_dim={self.hidden_dim}, "
            f"predict_uncertainty={self.predict_uncertainty}, max_offset={self.max_offset}"
        )


# ---------------------------------------------------------------------------
# Coordinate transforms (normalized [0, 1]^2 image coords, H x W patch grid)
# ---------------------------------------------------------------------------


def patch_centers(grid_h: int, grid_w: int, device: torch.device | None = None) -> torch.Tensor:
    """Return ``[P, 2]`` normalized ``(x, y)`` centers of every patch, row-major (``p = row * W + col``)."""
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError("grid_h and grid_w must be positive")
    ys = (torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5) / float(grid_h)
    xs = (torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5) / float(grid_w)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # [P, 2] as (x, y)


def point_to_offset(
    points_norm: torch.Tensor,
    patch_idx: torch.Tensor,
    grid_h: int,
    grid_w: int,
    clamp: bool = True,
) -> torch.Tensor:
    """Convert normalized GT points to sub-patch offset targets in patch units.

    Args:
        points_norm: ``[B, 2]`` normalized ``(x, y)`` in ``[0, 1]^2``.
        patch_idx: ``[B]`` long tensor of patch indices (row-major).
        grid_h, grid_w: Patch grid dimensions (``P = grid_h * grid_w``).
        clamp: Clamp targets to ``[-0.5, 0.5]^2`` (GT point outside its patch, e.g.
            point annotations on patch borders). Keep ``False`` only for diagnostics.

    Returns:
        ``[B, 2]`` offsets ``(dx, dy)`` with ``dx`` in units of patch width, ``dy`` of
        patch height; ``(0, 0)`` is the patch center.
    """
    centers = patch_centers(grid_h, grid_w, device=points_norm.device)  # [P, 2]
    c = centers[patch_idx.long()]  # [B, 2]
    scale = points_norm.new_tensor([float(grid_w), float(grid_h)])
    off = (points_norm - c) * scale  # patch units
    if clamp:
        off = off.clamp(-0.5, 0.5)
    return off


def offset_to_point(
    patch_idx: torch.Tensor,
    offset: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Convert patch indices + bounded offsets to normalized ``(x, y)`` points in ``[0, 1]^2``.

    Exact inverse of :func:`point_to_offset` for points inside their patch.
    """
    centers = patch_centers(grid_h, grid_w, device=offset.device)
    c = centers[patch_idx.long()]  # [B, 2]
    scale = offset.new_tensor([float(grid_w), float(grid_h)])
    pt = c + offset / scale
    return pt.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Attention conditioning helpers
# ---------------------------------------------------------------------------


def soft_attended_token(patch_tokens: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
    """Soft attention-weighted patch token: ``v_att = sum_p attn_p * V_p``.

    Args:
        patch_tokens: ``[B, P, D]`` visual patch tokens.
        attn: ``[B, P]`` attention weights (rows sum to 1 over valid patches).

    Returns:
        ``[B, D]`` attended token; differentiable w.r.t. both inputs.
    """
    return torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)


def top1_patch_token(patch_tokens: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Hard top-1 gather: token of the argmax patch.

    Returns:
        ``(token [B, D], top1_idx [B])``. Gradient flows into the gathered token only
        (argmax itself is non-differentiable, as in the existing pointer head).
    """
    top1_idx = logits.argmax(dim=-1)  # [B]
    b = patch_tokens.shape[0]
    token = patch_tokens[torch.arange(b, device=patch_tokens.device), top1_idx]  # [B, D]
    return token, top1_idx


# ---------------------------------------------------------------------------
# GT-patch-hit gates and gated losses
# ---------------------------------------------------------------------------


def make_hit_gate(
    logits: torch.Tensor,
    gt_patch_idx: torch.Tensor,
    mode: str = "soft",
    topk: int = 1,
) -> torch.Tensor:
    """Gate in ``[0, 1]`` measuring whether the model attends the GT patch.

    Args:
        logits: ``[B, P]`` pointer logits.
        gt_patch_idx: ``[B]`` long GT patch indices.
        mode:
            * ``"hard"``: 1.0 iff ``argmax(logits) == gt`` (literal patch hit; zero
              gradient signal on misses -- use for fine-tuning, not cold start).
            * ``"soft"``: ``softmax(logits)[gt]`` -- smooth probability of a hit;
              recommended during early training (avoids the cold-start dead zone).
            * ``"topk"``: 1.0 iff ``gt`` is in the top-``k`` patches.
        topk: ``k`` for ``mode="topk"``.

    Returns:
        ``[B]`` float gate. Detach it before multiplying into a loss if the gate
        itself should not receive gradients.
    """
    if mode == "hard":
        return (logits.argmax(dim=-1) == gt_patch_idx.long()).float()
    if mode == "soft":
        probs = F.softmax(logits.float(), dim=-1)
        return probs.gather(-1, gt_patch_idx.long().unsqueeze(-1)).squeeze(-1)
    if mode == "topk":
        k = min(int(topk), logits.shape[-1])
        topk_idx = logits.topk(k, dim=-1).indices  # [B, k]
        return (topk_idx == gt_patch_idx.long().unsqueeze(-1)).any(dim=-1).float()
    raise ValueError(f"unknown gate mode {mode!r}; expected 'hard' | 'soft' | 'topk'")


def _smooth_l1_per_dim(diff: torch.Tensor, beta: float) -> torch.Tensor:
    """Elementwise smooth-L1 (Huber): ``0.5 * d^2 / beta`` if ``|d| < beta`` else ``|d| - 0.5*beta``."""
    abs_diff = diff.abs()
    quadratic = 0.5 * diff * diff / beta
    linear = abs_diff - 0.5 * beta
    return torch.where(abs_diff < beta, quadratic, linear)


def gated_smooth_l1(
    offset: torch.Tensor,
    target: torch.Tensor,
    gate: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth-L1 on ``(dx, dy)`` gated on the GT patch hit.

    Args:
        offset, target: ``[B, 2]`` predicted / GT offsets in patch units.
        gate: ``[B]`` hit gate in ``[0, 1]`` (see :func:`make_hit_gate`).
        beta: Huber transition point in patch units (default 0.1 = 10% of a patch).

    Returns:
        ``(per_sample [B], masked_mean scalar)``. ``masked_mean`` divides by
        ``gate.sum()`` clamped to ``>= 1`` so all-miss batches yield exactly 0.0
        (and exactly zero gradient) instead of NaN.
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    per_dim = _smooth_l1_per_dim(offset.float() - target.float(), beta)  # [B, 2]
    per_sample = per_dim.mean(dim=-1) * gate.float()  # [B]
    denom = gate.float().sum().clamp_min(1.0)
    return per_sample, per_sample.sum() / denom


def gated_gaussian_nll(
    offset: torch.Tensor,
    target: torch.Tensor,
    log_sigma: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian negative log-likelihood on ``(dx, dy)`` gated on the GT patch hit.

    Per dimension: ``NLL = 0.5*log(2*pi) + log_sigma + 0.5 * ((offset - target)/sigma)^2``
    with ``sigma = exp(log_sigma)``. The model can reduce NLL either by shrinking the
    error or by inflating sigma on hard samples -- which is exactly the uncertainty
    signal wanted for downstream cascade routing.

    Returns:
        ``(per_sample [B], masked_mean scalar)`` with the same all-miss -> 0.0 semantics
        as :func:`gated_smooth_l1`.
    """
    sigma = log_sigma.float().exp()
    err = offset.float() - target.float()
    nll = 0.5 * math.log(2.0 * math.pi) + log_sigma.float() + 0.5 * (err / sigma) ** 2  # [B, 2]
    per_sample = nll.mean(dim=-1) * gate.float()
    denom = gate.float().sum().clamp_min(1.0)
    return per_sample, per_sample.sum() / denom


# ---------------------------------------------------------------------------
# End-to-end combiner: pointer logits -> attended token -> offset -> final point
# ---------------------------------------------------------------------------


class PointerWithSubPatchOffset(nn.Module):
    """Thin combiner wiring a dot-product pointer to :class:`SubPatchOffsetHead`.

    Mirrors the data flow of ``PointerAttentionHead.forward_rich`` in
    ``train_executioner.py`` (logits -> softmax attn -> attended token -> sub-patch MLP)
    but with the centered, bounded ``[-0.5, 0.5]^2`` offset parameterization and an
    explicit final-point decode. Use it to drop the head into the existing training
    loop: replace ``sub_xy = sigmoid(mlp([h_q; v_att]))`` with this module and decode
    ``point = offset_to_point(top1_idx, offset)`` instead of a patch-center point.

    Args:
        d_model: Backbone hidden size.
        pointer_dim: Dot-product projection dim for the pointer logits.
        hidden_dim: Offset-head bottleneck width.
        predict_uncertainty: Forwarded to :class:`SubPatchOffsetHead`.
        condition: ``"soft"`` conditions on the attention-weighted token (differentiable,
            matches existing head); ``"hard"`` conditions on the top-1 gathered token.
    """

    def __init__(
        self,
        d_model: int,
        pointer_dim: int = 128,
        hidden_dim: int = 128,
        predict_uncertainty: bool = False,
        condition: str = "soft",
    ) -> None:
        super().__init__()
        if condition not in ("soft", "hard"):
            raise ValueError("condition must be 'soft' or 'hard'")
        self.d_model = int(d_model)
        self.condition = condition
        self.q_proj = nn.Linear(d_model, pointer_dim, bias=False)
        self.k_proj = nn.Linear(d_model, pointer_dim, bias=False)
        self.scale = 1.0 / math.sqrt(float(pointer_dim))
        self.offset_head = SubPatchOffsetHead(
            d_model=d_model,
            hidden_dim=hidden_dim,
            predict_uncertainty=predict_uncertainty,
        )

    def forward(
        self,
        query_state: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        grid_h: int = 0,
        grid_w: int = 0,
    ) -> dict[str, torch.Tensor | None]:
        """Run pointer + offset head.

        Args:
            query_state: ``[B, D]`` ``<ACT>`` query state.
            patch_tokens: ``[B, P, D]`` visual patch tokens.
            patch_mask: optional ``[B, P]`` bool/0-1 mask of valid patches.
            grid_h, grid_w: patch grid; required to decode ``point_norm`` /
                ``center_point_norm`` (pass ``0`` to skip decoding, e.g. during
                loss-only training steps).

        Returns:
            Dict with ``logits [B, P]``, ``attn [B, P]``, ``offset [B, 2]``,
            ``raw [B, 2]``, ``log_sigma [B, 2] | None``, ``top1_idx [B]``, and when
            ``grid_h * grid_w == P``: ``point_norm [B, 2]`` (center + offset) and
            ``center_point_norm [B, 2]`` (center-only baseline).
        """
        b, p, _ = patch_tokens.shape
        q = self.q_proj(query_state).unsqueeze(1)  # [B, 1, Pd]
        k = self.k_proj(patch_tokens)  # [B, P, Pd]
        logits = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale  # [B, P]
        if patch_mask is not None:
            pm = patch_mask.to(device=logits.device, dtype=torch.bool)
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            logits = logits.masked_fill(~pm_safe, -1e9 if logits.dtype == torch.float32 else -1e4)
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

        result: dict[str, torch.Tensor | None] = {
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
            result["point_norm"] = offset_to_point(top1_idx, out.offset, grid_h, grid_w)
            result["center_point_norm"] = offset_to_point(
                top1_idx, torch.zeros_like(out.offset), grid_h, grid_w
            )
        return result
