"""Coarse 12x21 -> fine 24x42 pyramidal residual pointer head (job ``v12_15_head_multiscale_pyr``).

Part of the ``executioner`` v12_lab (subcat ``v12_heads_and_grpo``), CPU-only, $0 CU.
Designed as a drop-in replacement for the frozen ``PointerAttentionHead`` in
``training/train_executioner.py`` (Stage A v11 ``InnerZoomPointerHead`` lineage).

Geometry (matches the Stage A ``M=1008`` letterbox, see
``results/stage_a_v10_forensics/V10_FORENSICS_AND_V11_SPEC.md``):

* Fine grid:   ``Hf x Wf = 24 x 42 = 1008`` merged 32px patches on a 768x1344 letterbox
  (vision patch=16, merge=2). Patch tokens are row-major: ``p = r * Wf + c``.
* Coarse grid: ``Hc x Wc = 12 x 21 = 252`` cells; each cell pools a ``2x2`` block of
  fine patches (64x64 px).

Architecture (per sample, ``B`` = batch, ``D`` = d_model, ``Pd`` = pointer_dim)::

    act_hidden   [B, D]        patch_tokens [B, P=1008, D]   patch_mask [B, P] (optional)

    1. Base fine logits (bit-identical math to PointerAttentionHead, single-head path):
           z_f = (q_proj(act) @ k_proj(tokens)^T) / sqrt(Pd)                    [B, P]
    2. Coarse tokens: masked 2x2 mean-pool of patch tokens
           t_c = mean_pool_2x2(patch_tokens)                                    [B, Pc=252, D]
    3. Coarse logits (dedicated projections; coarse cells are 64px regions):
           z_c = (coarse_q_proj(act) @ coarse_k_proj(t_c)^T) / sqrt(Pd)         [B, Pc]
    4. Coarse bias field: invalid cells filled with the row-mean of valid cells
       (keeps the field finite so ``0 * bias`` is exactly ``0`` at zero-init), then
       bilinear upsample (align_corners=False) to the fine grid:
           b = bilinear_upsample_2x(z_c_filled)                                 [B, P]
    5. Gated residual fusion (``coarse_gate`` is zero-initialized => step-0 output is
       bit-identical to the base head, the same warm-start-parity pattern as
       InnerZoom's ``iz_alpha_l``):
           z = z_f + gate * b                                                   [B, P]
    6. Masked softmax attention over fine tokens -> attended vector -> sub-patch MLP
       (identical to the base head), plus a coarse-level attention map for logging.

Multi-scale deep supervision loss (``multiscale_deep_supervision_loss``):

* Fine level:   masked CE(z, ptr_idx) + KL(log_softmax(z) || hm_norm),
                following ``_masked_pointer_log_probs_and_targets`` conventions.
* Coarse level: masked CE(z_c, ptr_idx_c) + KL(log_softmax(z_c) || hm_c_norm), where
  ``ptr_idx_c`` and ``hm_c`` are derived **deterministically in-batch** from the fine
  targets (``ptr_idx_c = (r//2) * Wc + (c//2)``, ``hm_c = 2x2 sum-pool(hm)``) — no
  extra ground truth, no GT peeking.
* Consistency:  symmetric KL tying the two scales,
  ``0.5 * KL(p_c || pool(p_f)) + 0.5 * KL(p_f || upsample(p_c))`` (both directions
  differentiable, masked, NaN-safe).

All masking follows the repo convention: rows with no valid slot fall back to an
all-valid safe mask (never NaN), invalid positions get zero probability, and CE is
zeroed on rows whose GT patch was masked out (``gt_kept``).

Everything is pure device-tensor math (no ``.item()``/``.cpu()`` in the forward or
loss path), CPU-friendly, and deterministic given fixed seeds.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Fine grid: 24x42 = 1008 merged 32px patches (768x1344 letterbox, patch=16 merge=2).
FINE_GRID_HW: tuple[int, int] = (24, 42)
# Coarse grid: 12x21 = 252 cells, each pooling a 2x2 block of fine patches.
COARSE_GRID_HW: tuple[int, int] = (12, 21)
# Default pooling factor between fine and coarse grids.
POOL: int = 2

_NEG_FP32 = -1e9  # masked-fill value for fp32 logits (repo convention)
_NEG_FP16 = -1e4  # masked-fill value for fp16/bf16 logits (repo convention)
_KL_EPS = 1e-8  # target clamp for NaN-safe KL (repo convention)


# ---------------------------------------------------------------------------
# Grid geometry helpers
# ---------------------------------------------------------------------------


def fine_to_coarse_index(ptr_idx: torch.Tensor, fine_hw: tuple[int, int], pool: int = POOL) -> torch.Tensor:
    """Map fine-grid flat patch indices to coarse-grid flat cell indices.

    Fine index ``p = r * Wf + c`` maps to coarse cell ``(r // pool) * Wc + (c // pool)``
    with ``Wc = Wf // pool``. Deterministic, in-batch target derivation (no extra GT).

    Args:
        ptr_idx: Long tensor of fine flat indices, any shape.
        fine_hw: ``(Hf, Wf)`` of the fine grid.
        pool: Pooling factor (fine cells per coarse cell side).

    Returns:
        Long tensor of coarse flat indices, same shape as ``ptr_idx``.
    """
    hf, wf = int(fine_hw[0]), int(fine_hw[1])
    if hf % pool != 0 or wf % pool != 0:
        raise ValueError(f"fine grid {hf}x{wf} must be divisible by pool={pool}")
    wc = wf // pool
    r = torch.div(ptr_idx, wf, rounding_mode="floor")
    c = ptr_idx % wf
    return torch.div(r, pool, rounding_mode="floor") * wc + torch.div(c, pool, rounding_mode="floor")


def coarse_mask_from_fine(patch_mask: torch.Tensor, fine_hw: tuple[int, int], pool: int = POOL) -> torch.Tensor:
    """Derive the coarse validity mask: a coarse cell is valid iff any pooled fine patch is valid.

    Args:
        patch_mask: Bool tensor ``[B, P]`` over the fine grid (row-major).
        fine_hw: ``(Hf, Wf)`` of the fine grid.
        pool: Pooling factor.

    Returns:
        Bool tensor ``[B, Pc]`` over the coarse grid (row-major).
    """
    hf, wf = int(fine_hw[0]), int(fine_hw[1])
    hc, wc = hf // pool, wf // pool
    b = patch_mask.shape[0]
    m = patch_mask.to(dtype=torch.bool).view(b, hc, pool, wc, pool)
    # dims: (0=B, 1=Hc, 2=pool, 3=Wc, 4=pool); a cell is valid if any of its pool*pool patches is.
    return m.any(dim=4).any(dim=2).reshape(b, hc * wc)


def pool_tokens_2x2(
    patch_tokens: torch.Tensor,
    patch_mask: Optional[torch.Tensor],
    fine_hw: tuple[int, int],
    pool: int = POOL,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Mean-pool fine patch tokens into coarse tokens (mask-aware).

    With a mask, each coarse token is the mean over its *valid* fine patches only
    (cells with zero valid patches get a zero vector and are flagged invalid).

    The reduction is done in two vectorization-friendly steps (sum over the
    row-within-cell axis, then over the column-within-cell axis) instead of a single
    strided 6D ``mean(dim=(2, 4))``; this is ~2-5x faster on CPU at D=2048 and
    numerically equivalent (verified against a loop reference in ``test_module.py``).

    Args:
        patch_tokens: ``[B, P, D]`` fine tokens, row-major over ``fine_hw``.
        patch_mask: Optional bool ``[B, P]`` fine validity mask.
        fine_hw: ``(Hf, Wf)`` of the fine grid.
        pool: Pooling factor.

    Returns:
        ``(coarse_tokens, coarse_mask)``: ``[B, Pc, D]`` pooled tokens and the
        bool ``[B, Pc]`` coarse mask (``None`` when ``patch_mask is None``).
    """
    hf, wf = int(fine_hw[0]), int(fine_hw[1])
    hc, wc = hf // pool, wf // pool
    b, p, d = patch_tokens.shape
    if p != hf * wf:
        raise ValueError(f"patch_tokens has P={p} but fine grid {hf}x{wf} expects {hf * wf}")
    if patch_mask is None:
        v = patch_tokens.view(b, hc, pool, wf, d).sum(dim=2)  # [B, hc, Wf, D]
        v = v.view(b, hc, wc, pool, d).sum(dim=3)  # [B, hc, Wc, D]
        return (v / float(pool * pool)).reshape(b, hc * wc, d), None
    m = patch_mask.to(device=patch_tokens.device, dtype=torch.bool)
    # Zero invalid tokens, then sum; divide by the per-cell valid count.
    t = patch_tokens.masked_fill(~m.unsqueeze(-1), 0.0)
    v = t.view(b, hc, pool, wf, d).sum(dim=2)  # [B, hc, Wf, D]
    v = v.view(b, hc, wc, pool, d).sum(dim=3)  # [B, hc, Wc, D]
    mv = m.view(b, hc, pool, wc, pool)
    count = mv.sum(dim=(2, 4)).clamp_min(1).view(b, hc * wc, 1).to(dtype=patch_tokens.dtype)
    pooled = v.reshape(b, hc * wc, d) / count
    cm = mv.any(dim=4).any(dim=2).reshape(b, hc * wc)
    return pooled, cm


def pool_field_2x2(
    field: torch.Tensor,
    fine_hw: tuple[int, int],
    pool: int = POOL,
    patch_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sum-pool a fine-grid scalar field (heatmap / probabilities) into the coarse grid.

    Args:
        field: ``[B, P]`` fine field, row-major over ``fine_hw``.
        fine_hw: ``(Hf, Wf)`` of the fine grid.
        pool: Pooling factor.
        patch_mask: Optional bool ``[B, P]``; invalid positions are zeroed before pooling.

    Returns:
        ``[B, Pc]`` coarse field (sums, not renormalized).
    """
    hf, wf = int(fine_hw[0]), int(fine_hw[1])
    hc, wc = hf // pool, wf // pool
    b = field.shape[0]
    f = field
    if patch_mask is not None:
        f = torch.where(patch_mask.to(dtype=torch.bool), field, torch.zeros_like(field))
    return f.view(b, hc, pool, wc, pool).sum(dim=(2, 4)).reshape(b, hc * wc)


def bilinear_upsample_field(
    coarse_field: torch.Tensor,
    coarse_hw: tuple[int, int],
    fine_hw: tuple[int, int],
) -> torch.Tensor:
    """Bilinearly upsample a coarse-grid scalar field to the fine grid.

    Uses ``F.interpolate(mode="bilinear", align_corners=False)`` computed in float32
    (CPU-safe for half inputs) and cast back to the input dtype. With the default
    2x geometry each fine position interpolates the surrounding coarse cell centers,
    producing a smooth bias field.

    Args:
        coarse_field: ``[B, Pc]`` coarse field, row-major over ``coarse_hw``.
        coarse_hw: ``(Hc, Wc)`` of the coarse grid.
        fine_hw: ``(Hf, Wf)`` of the fine grid.

    Returns:
        ``[B, P]`` fine field, row-major over ``fine_hw``, same dtype as input.
    """
    hc, wc = int(coarse_hw[0]), int(coarse_hw[1])
    hf, wf = int(fine_hw[0]), int(fine_hw[1])
    b = coarse_field.shape[0]
    x = coarse_field.reshape(b, 1, hc, wc)
    # Compute in float32 for half inputs (CPU kernel support) and in the native
    # dtype otherwise (float32/float64), then cast back to the input dtype.
    calc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    up = F.interpolate(x.to(calc_dtype), size=(hf, wf), mode="bilinear", align_corners=False)
    return up.reshape(b, hf * wf).to(dtype=coarse_field.dtype)


def fill_invalid_with_row_mean(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Fill invalid (masked) positions with the per-row mean of the valid positions.

    Keeps the coarse bias field finite and smooth so that (a) bilinear upsampling never
    propagates ``-inf``/large-negative sentinels into valid fine positions and (b)
    ``gate * bias`` is exactly ``0`` when ``gate == 0`` (zero-init parity requires a
    finite bias: ``0 * inf`` would be NaN). Rows with no valid position pass through
    unchanged (they are fully masked downstream anyway, repo ``pm_safe`` convention).

    Args:
        logits: ``[B, N]`` raw logits (finite).
        mask: Bool ``[B, N]`` validity mask.

    Returns:
        ``[B, N]`` logits with invalid positions replaced by the row mean of valid ones.
    """
    valid = mask.to(dtype=torch.bool)
    row_has_any = valid.any(dim=-1, keepdim=True)
    safe = torch.where(row_has_any, valid, torch.ones_like(valid))
    masked_sum = logits.masked_fill(~safe, 0.0).sum(dim=-1, keepdim=True)
    count = safe.sum(dim=-1, keepdim=True).clamp_min(1)
    row_mean = masked_sum / count.to(dtype=logits.dtype)
    return torch.where(safe, logits, row_mean.to(dtype=logits.dtype))


def _neg_inf_value(dtype: torch.dtype) -> float:
    """Masked-fill sentinel matching the repo convention (fp32 vs half)."""
    return _NEG_FP32 if dtype == torch.float32 else _NEG_FP16


def _masked_log_probs(logits: torch.Tensor, mask: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repo-convention masked log_softmax.

    Returns ``(log_probs_safe, probs, valid)`` where invalid positions have
    ``log_probs_safe == 0`` and ``probs == 0`` (so ``0 * (-inf)`` never yields NaN),
    and rows with no valid slot fall back to an all-valid safe mask.
    """
    if mask is None:
        valid = torch.ones_like(logits, dtype=torch.bool)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return log_probs, log_probs.exp(), valid
    valid = mask.to(device=logits.device, dtype=torch.bool)
    row_has_any = valid.any(dim=-1, keepdim=True)
    safe = torch.where(row_has_any, valid, torch.ones_like(valid))
    masked_logits = logits.float().masked_fill(~safe, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = torch.where(valid, log_probs.exp(), torch.zeros_like(log_probs))
    log_probs_safe = torch.where(valid, log_probs, torch.zeros_like(log_probs))
    return log_probs_safe, probs, valid


def _masked_kl(log_probs_safe: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """NaN-safe per-row KL ``sum_i target_i * (log target_i - log_probs_i)`` over valid positions.

    Invalid positions contribute exactly 0. Targets are clamped to ``>= 1e-8`` at valid
    positions (repo convention) so ``log target`` is always finite.
    """
    tgt = torch.where(valid, target.clamp_min(_KL_EPS), torch.full_like(target, _KL_EPS))
    kl_pos = F.kl_div(log_probs_safe, tgt, reduction="none")
    return torch.where(valid, kl_pos, torch.zeros_like(kl_pos)).sum(dim=-1)


def _masked_row_mean(per_row: torch.Tensor, row_valid: torch.Tensor) -> torch.Tensor:
    """Mean of per-row values over valid rows only (0 when no row is valid)."""
    rv = row_valid.to(dtype=per_row.dtype)
    return (per_row * rv).sum() / rv.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Pyramidal residual pointer head
# ---------------------------------------------------------------------------


class PyramidalResidualPointerHead(nn.Module):
    """2-level coarse-to-fine pyramidal residual pointer head (24x42 -> 12x21 -> 24x42).

    Drop-in replacement for the frozen single-head ``PointerAttentionHead``
    (``training/train_executioner.py``): same constructor signature for the shared
    part, same ``forward() -> (logits, sub_xy, attn)`` contract, and **bit-identical
    step-0 output** when ``coarse_gate == 0`` (zero-init), so a v11 checkpoint can be
    warm-started with zero logit drift (same pattern as InnerZoom's zero-init gates).

    The coarse branch (dedicated ``coarse_q_proj``/``coarse_k_proj`` over 2x2
    mean-pooled tokens) produces coarse logits that are bilinearly upsampled into a
    fine-grid bias field and fused as ``z = z_f + coarse_gate * bias``. The gate is a
    single learned scalar initialized to exactly ``0.0``; the coarse branch is still
    trained from step 0 by the coarse deep-supervision terms of
    :func:`multiscale_deep_supervision_loss`, and ``d loss / d gate`` is non-zero at
    init, so the gate opens only when the coarse bias proves useful.

    Args:
        d_model: Backbone hidden size ``D``.
        pointer_dim: Pointer projection dim ``Pd`` (single head, like the Stage A default).
        subpatch_hidden: Hidden dim of the sub-patch offset MLP.
        fine_hw: Fine grid ``(Hf, Wf)``; default ``(24, 42)`` = 1008 patches.
        pool: Pooling factor to the coarse grid; default 2 -> ``(12, 21)`` = 252 cells.
    """

    def __init__(
        self,
        d_model: int,
        pointer_dim: int,
        subpatch_hidden: int,
        fine_hw: tuple[int, int] = FINE_GRID_HW,
        pool: int = POOL,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.pointer_dim = int(pointer_dim)
        self.fine_hw = (int(fine_hw[0]), int(fine_hw[1]))
        self.pool = int(pool)
        if self.fine_hw[0] % self.pool != 0 or self.fine_hw[1] % self.pool != 0:
            raise ValueError(f"fine grid {self.fine_hw} must be divisible by pool={self.pool}")
        self.coarse_hw = (self.fine_hw[0] // self.pool, self.fine_hw[1] // self.pool)
        self.num_patches = self.fine_hw[0] * self.fine_hw[1]
        self.num_coarse = self.coarse_hw[0] * self.coarse_hw[1]
        self.scale = 1.0 / math.sqrt(float(self.pointer_dim))

        # Base fine-level pointer projections (identical shapes to PointerAttentionHead).
        self.q_proj = nn.Linear(self.d_model, self.pointer_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.pointer_dim, bias=False)
        # Coarse-level pointer projections over pooled tokens.
        self.coarse_q_proj = nn.Linear(self.d_model, self.pointer_dim, bias=False)
        self.coarse_k_proj = nn.Linear(self.d_model, self.pointer_dim, bias=False)
        # Learned residual gate on the upsampled coarse bias; zero-init => exact parity.
        self.coarse_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        # Sub-patch offset MLP (identical to PointerAttentionHead).
        self.subpatch_mlp = nn.Sequential(
            nn.Linear(self.d_model * 2, int(subpatch_hidden)),
            nn.SiLU(),
            nn.Linear(int(subpatch_hidden), 2),
        )

    def forward_rich(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, Optional[torch.Tensor]]:
        """Full multi-scale forward.

        Args:
            act_hidden: ``[B, D]`` <ACT> query hidden state.
            patch_tokens: ``[B, P, D]`` fine patch tokens, row-major over ``fine_hw``.
            patch_mask: Optional bool ``[B, P]`` fine validity mask.

        Returns:
            Dict with keys:
              ``logits`` (masked fused fine logits ``[B, P]``, drop-in compatible),
              ``raw_logits`` (unmasked fused fine logits, for the loss),
              ``fine_logits_base`` (unmasked base fine logits ``z_f``),
              ``coarse_logits`` (raw coarse logits ``[B, Pc]``),
              ``coarse_mask`` (bool ``[B, Pc]`` or ``None``),
              ``coarse_bias_upsampled`` (fine-grid bias field ``[B, P]``),
              ``attn`` (fine attention ``[B, P]``), ``coarse_attn`` (``[B, Pc]``),
              ``sub_xy`` (sub-patch offset ``[B, 2]`` in ``[0, 1]``).
        """
        b, p, _ = patch_tokens.shape
        if p != self.num_patches:
            raise ValueError(f"patch_tokens has P={p}, expected {self.num_patches} for fine grid {self.fine_hw}")

        # 1) Base fine logits — bit-identical math to PointerAttentionHead (1-head path).
        q = self.q_proj(act_hidden).unsqueeze(1)  # [B, 1, Pd]
        k = self.k_proj(patch_tokens)  # [B, P, Pd]
        fine_logits = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale  # [B, P]

        # 2) Coarse tokens via masked 2x2 mean-pool.
        coarse_tokens, coarse_mask = pool_tokens_2x2(patch_tokens, patch_mask, self.fine_hw, self.pool)

        # 3) Coarse logits over pooled tokens.
        cq = self.coarse_q_proj(act_hidden).unsqueeze(1)  # [B, 1, Pd]
        ck = self.coarse_k_proj(coarse_tokens)  # [B, Pc, Pd]
        coarse_logits = torch.bmm(cq, ck.transpose(1, 2)).squeeze(1) * self.scale  # [B, Pc]

        # 4) Coarse bias field: finite fill + bilinear upsample to the fine grid.
        if coarse_mask is not None:
            filled = fill_invalid_with_row_mean(coarse_logits, coarse_mask)
        else:
            filled = coarse_logits
        coarse_bias = bilinear_upsample_field(filled, self.coarse_hw, self.fine_hw)  # [B, P]

        # 5) Gated residual fusion (gate == 0 at init => z == fine_logits exactly).
        logits = fine_logits + self.coarse_gate.to(dtype=fine_logits.dtype) * coarse_bias

        # 6) Fine attention + sub-patch head (repo masking convention, base-head identical).
        if patch_mask is not None:
            pm = patch_mask.to(device=logits.device, dtype=torch.bool)
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            logits_out = logits.masked_fill(~pm_safe, _neg_inf_value(logits.dtype))
            attn = F.softmax(logits_out.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
            attn = torch.where(pm, attn, torch.zeros_like(attn)).to(patch_tokens.dtype)
        else:
            logits_out = logits
            attn = F.softmax(logits.float(), dim=-1).to(patch_tokens.dtype)

        attended = torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)  # [B, D]
        sub_in = torch.cat([act_hidden, attended], dim=-1)
        sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))  # [B, 2]

        # Coarse attention map (logging / consistency diagnostics), repo convention.
        cm = coarse_mask.to(device=coarse_logits.device, dtype=torch.bool) if coarse_mask is not None else None
        if cm is not None:
            c_row_has_any = cm.any(dim=-1, keepdim=True)
            cm_safe = torch.where(c_row_has_any, cm, torch.ones_like(cm))
            c_masked = coarse_logits.masked_fill(~cm_safe, _neg_inf_value(coarse_logits.dtype))
            coarse_attn = F.softmax(c_masked.float().masked_fill(~cm_safe, float("-inf")), dim=-1)
            coarse_attn = torch.where(cm, coarse_attn, torch.zeros_like(coarse_attn)).to(patch_tokens.dtype)
        else:
            coarse_attn = F.softmax(coarse_logits.float(), dim=-1).to(patch_tokens.dtype)

        return {
            "logits": logits_out,
            "raw_logits": logits,
            "fine_logits_base": fine_logits,
            "coarse_logits": coarse_logits,
            "coarse_mask": coarse_mask,
            "coarse_bias_upsampled": coarse_bias,
            "attn": attn,
            "coarse_attn": coarse_attn,
            "sub_xy": sub_xy,
        }

    def forward(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Drop-in compatible with ``PointerAttentionHead.forward``: ``(logits, sub_xy, attn)``."""
        out = self.forward_rich(act_hidden, patch_tokens, patch_mask)
        logits = out["logits"]
        sub_xy = out["sub_xy"]
        attn = out["attn"]
        assert logits is not None and sub_xy is not None and attn is not None
        return logits, sub_xy, attn


# ---------------------------------------------------------------------------
# Multi-scale deep supervision loss
# ---------------------------------------------------------------------------


def multiscale_deep_supervision_loss(
    fine_logits: torch.Tensor,
    coarse_logits: torch.Tensor,
    ptr_idx: torch.Tensor,
    gaussian_heatmap: torch.Tensor,
    patch_mask: Optional[torch.Tensor] = None,
    fine_hw: tuple[int, int] = FINE_GRID_HW,
    pool: int = POOL,
    w_fine_ce: float = 1.0,
    w_fine_kl: float = 1.0,
    w_coarse_ce: float = 0.5,
    w_coarse_kl: float = 0.5,
    w_consistency: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Multi-scale deep supervision loss for :class:`PyramidalResidualPointerHead`.

    All coarse targets are derived **deterministically in-batch** from the fine targets
    (zero extra ground truth, zero GT peeking):

    * ``ptr_idx_c = fine_to_coarse_index(ptr_idx)`` — coarse cell containing the GT patch.
    * ``hm_c = 2x2 sum-pool(gaussian_heatmap)`` — coarse target heatmap.
    * ``coarse_mask`` — cell valid iff any pooled fine patch is valid.

    Terms (all masked, repo ``_masked_pointer_log_probs_and_targets`` conventions;
    CE zeroed on rows whose GT patch was masked out, KL zeroed on rows with no target
    mass; pure device tensors, no ``.item()``)::

        L_fce = masked_mean_rows( CE(z_fused, ptr_idx) )
        L_fkl = masked_mean_rows( KL(log_softmax(z_fused) || hm_norm) )
        L_cce = masked_mean_rows( CE(z_c, ptr_idx_c) )
        L_ckl = masked_mean_rows( KL(log_softmax(z_c) || hm_c_norm) )
        L_con = 0.5 * KL(p_c || renorm(pool(p_f))) + 0.5 * KL(p_f || renorm(upsample(p_c)))
        total = w_fine_ce*L_fce + w_fine_kl*L_fkl + w_coarse_ce*L_cce
                + w_coarse_kl*L_ckl + w_consistency*L_con

    Args:
        fine_logits: Raw (unmasked) fused fine logits ``[B, P]`` (``raw_logits``).
        coarse_logits: Raw coarse logits ``[B, Pc]``.
        ptr_idx: Long ``[B]`` fine-grid GT patch index.
        gaussian_heatmap: ``[B, P]`` fine target heatmap (any non-negative scale;
            renormalized internally per row).
        patch_mask: Optional bool ``[B, P]`` fine validity mask.
        fine_hw: Fine grid ``(Hf, Wf)``.
        pool: Pooling factor to the coarse grid.
        w_*: Term weights (defaults: fine CE/KL 1.0, coarse CE/KL 0.5, consistency 0.1).

    Returns:
        ``(total, parts)``: scalar total loss and a dict of scalar term tensors
        (``fine_ce``, ``fine_kl``, ``coarse_ce``, ``coarse_kl``, ``consistency``,
        ``total``) plus per-row tensors (``per_row_fine_ce``, ...) for logging.
    """
    hf, wf = int(fine_hw[0]), int(fine_hw[1])
    hc, wc = hf // pool, wf // pool
    b = fine_logits.shape[0]
    device = fine_logits.device

    ptr_idx = ptr_idx.to(device=device, dtype=torch.long).view(b)
    hm = gaussian_heatmap.to(device=device, dtype=torch.float32)

    # --- In-batch deterministic coarse target derivation (no extra GT) ---
    ptr_idx_c = fine_to_coarse_index(ptr_idx, fine_hw, pool)  # [B]
    if patch_mask is not None:
        pm = patch_mask.to(device=device, dtype=torch.bool)
        cm = coarse_mask_from_fine(pm, fine_hw, pool)  # [B, Pc]
    else:
        pm = None
        cm = None
    hm_c = pool_field_2x2(hm, fine_hw, pool, patch_mask=pm)  # [B, Pc]

    # --- Fine-level terms ---
    log_pf, p_f, valid_f = _masked_log_probs(fine_logits, pm)
    if pm is not None:
        gt_kept_f = valid_f.gather(dim=-1, index=ptr_idx.unsqueeze(-1)).squeeze(-1)
    else:
        gt_kept_f = torch.ones(b, device=device, dtype=torch.bool)
    per_ce_f = -log_pf.gather(dim=-1, index=ptr_idx.unsqueeze(-1)).squeeze(-1)
    per_ce_f = torch.where(gt_kept_f, per_ce_f, torch.zeros_like(per_ce_f))

    hm_f = torch.where(valid_f, hm.clamp_min(0.0), torch.zeros_like(hm))
    hm_f_sum = hm_f.sum(dim=-1, keepdim=True)
    has_hm_f = hm_f_sum.squeeze(-1) > 1e-6
    hm_f_norm = hm_f / hm_f_sum.clamp_min(1e-8)
    per_kl_f = _masked_kl(log_pf, hm_f_norm, valid_f)
    per_kl_f = torch.where(has_hm_f, per_kl_f, torch.zeros_like(per_kl_f))

    # --- Coarse-level terms ---
    log_pc, p_c, valid_c = _masked_log_probs(coarse_logits, cm)
    if cm is not None:
        gt_kept_c = valid_c.gather(dim=-1, index=ptr_idx_c.unsqueeze(-1)).squeeze(-1) & gt_kept_f
    else:
        gt_kept_c = gt_kept_f
    per_ce_c = -log_pc.gather(dim=-1, index=ptr_idx_c.unsqueeze(-1)).squeeze(-1)
    per_ce_c = torch.where(gt_kept_c, per_ce_c, torch.zeros_like(per_ce_c))

    hm_c_m = torch.where(valid_c, hm_c.clamp_min(0.0), torch.zeros_like(hm_c))
    hm_c_sum = hm_c_m.sum(dim=-1, keepdim=True)
    has_hm_c = hm_c_sum.squeeze(-1) > 1e-6
    hm_c_norm = hm_c_m / hm_c_sum.clamp_min(1e-8)
    per_kl_c = _masked_kl(log_pc, hm_c_norm, valid_c)
    per_kl_c = torch.where(has_hm_c, per_kl_c, torch.zeros_like(per_kl_c))

    # --- Cross-scale consistency (symmetric KL, both directions differentiable) ---
    # fine probs pooled to coarse, renormalized:
    pf_c = pool_field_2x2(p_f, fine_hw, pool, patch_mask=pm)  # [B, Pc]
    pf_c = torch.where(valid_c, pf_c, torch.zeros_like(pf_c))
    pf_c_sum = pf_c.sum(dim=-1, keepdim=True)
    has_pf_c = pf_c_sum.squeeze(-1) > 1e-6
    pf_c_norm = pf_c / pf_c_sum.clamp_min(1e-8)
    # coarse probs upsampled to fine, renormalized:
    if cm is not None:
        pc_fill = fill_invalid_with_row_mean(p_c, cm)
    else:
        pc_fill = p_c
    pc_f = bilinear_upsample_field(pc_fill, (hc, wc), (hf, wf))  # [B, P]
    pc_f = torch.where(valid_f, pc_f.clamp_min(0.0), torch.zeros_like(pc_f))
    pc_f_sum = pc_f.sum(dim=-1, keepdim=True)
    has_pc_f = pc_f_sum.squeeze(-1) > 1e-6
    pc_f_norm = pc_f / pc_f_sum.clamp_min(1e-8)

    per_cons_c2f = _masked_kl(log_pf, pc_f_norm, valid_f)  # KL(p_f || up(p_c))
    per_cons_c2f = torch.where(has_pc_f, per_cons_c2f, torch.zeros_like(per_cons_c2f))
    per_cons_f2c = _masked_kl(log_pc, pf_c_norm, valid_c)  # KL(p_c || pool(p_f))
    per_cons_f2c = torch.where(has_pf_c, per_cons_f2c, torch.zeros_like(per_cons_f2c))
    cons_row_valid = has_pc_f & has_pf_c
    per_cons = 0.5 * per_cons_c2f + 0.5 * per_cons_f2c

    # --- Aggregate (masked row means) ---
    l_fce = _masked_row_mean(per_ce_f, gt_kept_f)
    l_fkl = _masked_row_mean(per_kl_f, has_hm_f)
    l_cce = _masked_row_mean(per_ce_c, gt_kept_c)
    l_ckl = _masked_row_mean(per_kl_c, has_hm_c)
    l_con = _masked_row_mean(per_cons, cons_row_valid)

    total = (
        float(w_fine_ce) * l_fce
        + float(w_fine_kl) * l_fkl
        + float(w_coarse_ce) * l_cce
        + float(w_coarse_kl) * l_ckl
        + float(w_consistency) * l_con
    )
    parts = {
        "fine_ce": l_fce,
        "fine_kl": l_fkl,
        "coarse_ce": l_cce,
        "coarse_kl": l_ckl,
        "consistency": l_con,
        "total": total,
        "per_row_fine_ce": per_ce_f,
        "per_row_fine_kl": per_kl_f,
        "per_row_coarse_ce": per_ce_c,
        "per_row_coarse_kl": per_kl_c,
        "per_row_consistency": per_cons,
        "gt_kept_fine": gt_kept_f,
        "gt_kept_coarse": gt_kept_c,
    }
    return total, parts
