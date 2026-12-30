"""Sparse top-16 teacher-heatmap KD + Gaussian-smoothed anchor loss (job v12_19_grpo_kd_anchor_loss).

Self-contained, faithful implementation of the teacher-KD contract in
``optim_and_losses._masked_pointer_log_probs_and_targets`` (reference lines 355-440)
plus the sparse top-16 ``(uint16 idx, fp16 prob)`` teacher-heatmap codec specified in
``results/stage_a_v10_forensics/V10_FORENSICS_AND_V11_SPEC.md`` (Pillar 1):

* **Codec** — dense ``[B, P]`` teacher heatmap -> top-16 patch indices (uint16) +
  probabilities (fp16) = ``16 * (2 + 2) = 64 bytes/query``; unpack scatter-adds the
  sparse rows back to a dense ``[B, P]`` fp32 heatmap exactly like
  ``SparseTeacherHeatmapStore.lookup_dense_batch`` (valid iff ``0 <= idx < P`` and
  ``prob > 0``; duplicate indices sum).
* **Gaussian anchor** — ``build_gt_gaussian_heatmap`` ports
  ``train_executioner.build_2d_bbox_gaussian_target``: a normalized 2D Gaussian
  (optionally blended with soft bbox-overlap mass) over the ``24 x 42 = 1008``
  letterbox patch grid, i.e. the "Gaussian smoothing" target ``h_gt_gauss``.
* **Convex blend** — on rows where the teacher has positive mass,
  ``h_target = (1 - lambda) * h_gt_gauss + lambda * p_teacher``; otherwise
  ``h_target = h_gt_gauss``.
* **Loss** — patch-mask-safe pointer CE + ``KL(h_target || p_student)`` +
  temperature-scaled KD term ``0.5 * lambda * tau^2 * KL(p_student(tau) || p_teacher)``
  on teacher rows, with ``tau = teacher_kd_temp`` (default 1.5).

All functions are static-shape, host-sync-free, dtype-agnostic (fp32/fp64), and
CPU/CUDA/XLA safe, matching the reference hot-path constraints. The module has zero
trainable parameters.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants — M=1008 letterbox grid (24 x 42 patches), Stage A ScreenSpot-Pro.
# ---------------------------------------------------------------------------

TOP_K: int = 16
"""Sparse teacher entries kept per query (spec: top-16)."""

GRID_H: int = 24
GRID_W: int = 42
NUM_PATCHES: int = GRID_H * GRID_W  # 1008
"""Default patch count of the M=1008 letterbox grid."""

_IDX_BYTES: int = 2  # uint16 patch index
_PROB_BYTES: int = 2  # fp16 probability
BYTES_PER_QUERY: int = TOP_K * (_IDX_BYTES + _PROB_BYTES)  # 64
"""On-disk bytes per query for the top-16 (uint16 idx, fp16 prob) codec."""

UINT16_MAX: int = 65535
"""Largest patch index representable in uint16."""


# ---------------------------------------------------------------------------
# Sparse top-k teacher-heatmap codec
# ---------------------------------------------------------------------------


def pack_topk_teacher(
    hm: torch.Tensor,
    k: int = TOP_K,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack dense teacher heatmap(s) into sparse top-k ``(uint16 idx, fp16 prob)`` rows.

    Args:
        hm: ``[P]`` or ``[B, P]`` dense teacher heatmap (any float dtype). Negative
            entries are clamped to 0. ``P`` must be ``<= 65535`` (uint16 range).
        k: entries kept per row (default 16). Rows are zero-padded to width ``k``
            when ``P < k``; zero-probability entries are padding.
        renormalize: if True, the kept top-k probabilities are rescaled in fp32
            (before the fp16 cast) to sum to 1 per row, so each packed row is a
            proper distribution over its top-k support. If False, the raw top-k
            masses are stored. The loss contract renormalizes after unpack either
            way, so both modes are valid; True gives exact probability
            conservation (row sum == 1 up to fp16 rounding).

    Returns:
        ``(indices, probs)`` with ``indices`` uint16 ``[B, k]`` and ``probs``
        fp16 ``[B, k]``. Packed size is exactly ``B * k * 4`` bytes (64 B/query
        at ``k=16``).
    """
    if hm.ndim == 1:
        hm = hm.unsqueeze(0)
    if hm.ndim != 2:
        raise ValueError(f"pack_topk_teacher expects [P] or [B, P], got {tuple(hm.shape)}")
    b, p = int(hm.shape[0]), int(hm.shape[1])
    if p > UINT16_MAX:
        raise ValueError(f"pack_topk_teacher: P={p} exceeds uint16 index range (max {UINT16_MAX})")
    k = int(k)
    if k < 1:
        raise ValueError(f"pack_topk_teacher: k must be >= 1, got {k}")

    hm_f = hm.detach().to(dtype=torch.float32).clamp_min(0.0)
    kk = min(k, p)
    vals, idxs = torch.topk(hm_f, k=kk, dim=-1)
    if renormalize:
        s = vals.sum(dim=-1, keepdim=True)
        vals = torch.where(s > 1e-12, vals / s.clamp_min(1e-12), vals)
    if kk < k:  # pad to fixed width k with (idx=0, prob=0) sentinels
        pad_v = torch.zeros((b, k - kk), dtype=vals.dtype, device=vals.device)
        pad_i = torch.zeros((b, k - kk), dtype=idxs.dtype, device=idxs.device)
        vals = torch.cat([vals, pad_v], dim=-1)
        idxs = torch.cat([idxs, pad_i], dim=-1)
    return idxs.to(torch.uint16), vals.to(torch.float16)


def unpack_topk_teacher(
    indices: torch.Tensor,
    probs: torch.Tensor,
    num_patches: int,
) -> torch.Tensor:
    """Scatter-add sparse top-k rows back into a dense ``[B, P]`` fp32 heatmap.

    Mirrors ``SparseTeacherHeatmapStore.lookup_dense_batch``: an entry is valid iff
    ``0 <= idx < num_patches`` and ``prob > 0`` (zero-prob padding and out-of-range
    indices are dropped); duplicate indices sum via ``scatter_add_``.

    Args:
        indices: ``[B, k]`` or ``[k,]`` patch indices (uint16/int32/int64).
        probs: ``[B, k]`` or ``[k,]`` probabilities (fp16/fp32).
        num_patches: dense grid size ``P``.

    Returns:
        Dense fp32 tensor ``[B, num_patches]`` on ``probs``' device.
    """
    if indices.ndim == 1:
        indices = indices.unsqueeze(0)
    if probs.ndim == 1:
        probs = probs.unsqueeze(0)
    if indices.shape != probs.shape:
        raise ValueError(f"indices/probs shape mismatch: {tuple(indices.shape)} vs {tuple(probs.shape)}")
    b, _k = int(indices.shape[0]), int(indices.shape[1])
    p = int(num_patches)
    if p < 1:
        raise ValueError(f"unpack_topk_teacher: num_patches must be >= 1, got {p}")

    dev = probs.device
    idx = indices.to(device=dev, dtype=torch.long)
    pr = probs.to(device=dev, dtype=torch.float32)
    valid = (pr > 0.0) & (idx >= 0) & (idx < p)
    dense = torch.zeros((b, p), dtype=torch.float32, device=dev)
    safe_idx = idx.clamp(0, p - 1)
    dense.scatter_add_(1, safe_idx, torch.where(valid, pr, torch.zeros_like(pr)))
    return dense


def topk_codec_nbytes(indices: torch.Tensor, probs: torch.Tensor) -> int:
    """Exact packed byte size of a sparse batch: ``B * k * (2 + 2)`` (64 B/query at k=16)."""
    return int(indices.element_size() * indices.numel() + probs.element_size() * probs.numel())


def serialize_topk(indices: torch.Tensor, probs: torch.Tensor) -> bytes:
    """Raw little-endian on-disk bytes of a packed batch: uint16 indices then fp16 probs.

    ``len(serialize_topk(idx, pr)) == 64 * B`` for ``k=16`` — this is the exact
    storage layout ("16 x (uint16 idx, fp16 prob) = 64 bytes/query").
    """
    idx_np = indices.detach().cpu().numpy().astype("<u2")
    pr_np = probs.detach().cpu().numpy().astype("<f2")
    return idx_np.tobytes() + pr_np.tobytes()


def deserialize_topk(
    data: bytes,
    batch: int,
    k: int = TOP_K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`serialize_topk`; returns ``(uint16 [B, k], fp16 [B, k])``."""
    batch, k = int(batch), int(k)
    expected = batch * k * (_IDX_BYTES + _PROB_BYTES)
    if len(data) != expected:
        raise ValueError(f"deserialize_topk: expected {expected} bytes, got {len(data)}")
    n_idx = batch * k * _IDX_BYTES
    idx_np = np.frombuffer(data[:n_idx], dtype="<u2").reshape(batch, k).astype(np.int64)
    pr_np = np.frombuffer(data[n_idx:], dtype="<f2").reshape(batch, k).astype(np.float32)
    return (
        torch.from_numpy(idx_np.copy()).to(torch.uint16),
        torch.from_numpy(pr_np.copy()).to(torch.float16),
    )


class Top16TeacherCodec:
    """Fixed-shape sparse top-16 teacher-heatmap codec (64 bytes/query at k=16).

    Bundles pack/unpack/serialize with grid validation for the M=1008 letterbox
    grid; compatible with ``SparseTeacherHeatmapStore`` shard layout
    (``indices`` uint16 ``[N, K]``, ``probs`` fp16 ``[N, K]``).
    """

    def __init__(self, num_patches: int = NUM_PATCHES, k: int = TOP_K, renormalize: bool = True) -> None:
        if not (1 <= int(k) <= int(num_patches)):
            raise ValueError(f"Top16TeacherCodec: need 1 <= k <= num_patches, got k={k}, P={num_patches}")
        if int(num_patches) > UINT16_MAX:
            raise ValueError(f"Top16TeacherCodec: num_patches={num_patches} exceeds uint16 range")
        self.num_patches = int(num_patches)
        self.k = int(k)
        self.renormalize = bool(renormalize)

    def pack(self, hm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dense ``[B, P]``/``[P]`` -> ``(uint16 [B, k], fp16 [B, k])``."""
        return pack_topk_teacher(hm, k=self.k, renormalize=self.renormalize)

    def unpack(self, indices: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        """Sparse rows -> dense fp32 ``[B, num_patches]``."""
        return unpack_topk_teacher(indices, probs, self.num_patches)

    def nbytes(self, batch: int) -> int:
        """Packed bytes for ``batch`` queries: ``batch * k * 4`` (64 B/query at k=16)."""
        return int(batch) * self.k * (_IDX_BYTES + _PROB_BYTES)

    def serialize(self, indices: torch.Tensor, probs: torch.Tensor) -> bytes:
        """Raw on-disk bytes (see :func:`serialize_topk`)."""
        return serialize_topk(indices, probs)

    def deserialize(self, data: bytes, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Inverse of :meth:`serialize`."""
        return deserialize_topk(data, batch=batch, k=self.k)


# ---------------------------------------------------------------------------
# Gaussian-smoothed GT anchor target (port of build_2d_bbox_gaussian_target)
# ---------------------------------------------------------------------------


def build_gt_gaussian_heatmap(
    target_point_norm1000: torch.Tensor,
    grid_h: int = GRID_H,
    grid_w: int = GRID_W,
    sigma_patches: float = 1.0,
    target_bbox_norm1000: torch.Tensor | None = None,
    bbox_boost: float = 0.5,
) -> torch.Tensor:
    """Normalized 2D Gaussian (+ optional soft bbox-overlap boost) GT patch target ``[B, P]``.

    Faithful port of ``train_executioner.build_2d_bbox_gaussian_target``: patch
    centers are at half-integer grid coordinates, the GT point (norm-1000) is
    mapped into patch units, and ``exp(-0.5 * d^2 / sigma^2)`` is normalized to
    sum 1 per row. When ``target_bbox_norm1000`` is given and ``bbox_boost > 0``,
    the Gaussian is convex-blended with the soft cell-overlap distribution of the
    GT box (boost ``alpha = bbox_boost`` on rows whose box overlaps any cell).

    Args:
        target_point_norm1000: ``[B, 2]`` GT centers in norm-1000 coords.
        grid_h / grid_w: patch grid (default 24 x 42 = 1008).
        sigma_patches: Gaussian sigma in patch units (default 1.0).
        target_bbox_norm1000: optional ``[B, 4]`` GT boxes (x0, y0, x1, y1) norm-1000.
        bbox_boost: blend weight of the bbox-overlap distribution (default 0.5).

    Returns:
        fp32 ``[B, grid_h * grid_w]`` non-negative target, rows sum to 1.
    """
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


# ---------------------------------------------------------------------------
# Core contract: masked pointer log-probs + blended targets + CE/KL
# (faithful port of optim_and_losses._masked_pointer_log_probs_and_targets,
#  reference lines 355-440)
# ---------------------------------------------------------------------------


def masked_pointer_log_probs_and_targets(
    logits: torch.Tensor,
    ptr_idx: torch.Tensor,
    hm: torch.Tensor,
    patch_mask: torch.Tensor | None = None,
    teacher_hm: torch.Tensor | None = None,
    teacher_kd_lambda: float = 0.0,
    teacher_kd_temp: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute patch-mask-safe log_probs, probs, renormalized target heatmap, CE, KL, and valid masks.

    Faithful port of ``optim_and_losses._masked_pointer_log_probs_and_targets``
    (reference lines 355-440). Optional drop-in teacher soft-heatmap KD hook (zero
    overhead when ``teacher_hm is None`` or ``teacher_kd_lambda <= 0.0``): blends
    normalized ``hm`` with the sparse-teacher-derived dense distribution
    ``teacher_hm`` via ``(1 - lambda) * hm + lambda * p_teacher`` and adds a
    temperature-scaled KD KL ``0.5 * lambda * tau^2 * KL(p_s(tau) || p_t)`` on rows
    where ``teacher_hm`` has positive mass.

    Args:
        logits: ``[B, P]`` student pointer logits.
        ptr_idx: ``[B]`` long GT pointer patch indices.
        hm: ``[B, P]`` GT Gaussian heatmap (the anchor target ``h_gt_gauss``).
        patch_mask: optional ``[B, P]`` bool mask of valid patches. When given,
            masked slots get zero prob / zero safe-log-prob (never NaN from
            ``0 * -inf``), CE is zeroed when the GT index is masked out, and rows
            with an all-False mask fall back to an all-True safe mask.
        teacher_hm: optional ``[B, P]`` dense teacher distribution (e.g. unpacked
            from the top-16 codec); renormalized internally per row.
        teacher_kd_lambda: blend weight lambda in ``[0, 1]`` (clamped); ``<= 0``
            disables KD entirely.
        teacher_kd_temp: temperature tau (clamped to ``>= 1e-3``).

    Returns:
        ``(log_probs, probs, hm_target, per_ce_raw, per_kl, valid)`` where
        ``log_probs`` is the raw log-softmax (no mask) or the mask-safe variant
        (zeros at masked slots), ``hm_target`` is the blended target, ``per_ce_raw``
        ``[B]`` is the (mask-aware) pointer CE, ``per_kl`` ``[B]`` is
        ``KL(h_target || p_s) + 0.5 * lambda * tau^2 * KL(p_s(tau) || p_t)`` zeroed
        on rows without target mass, and ``valid`` ``[B]`` bool is the row-valid
        mask (all-True without a patch mask; ``gt_kept & has_hm`` with one).
    """
    use_kd = (teacher_hm is not None) and (float(teacher_kd_lambda) > 0.0)
    lam = float(max(0.0, min(1.0, teacher_kd_lambda))) if use_kd else 0.0
    tau = max(1e-3, float(teacher_kd_temp))

    if patch_mask is None:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        hm_f = hm.clamp_min(0.0)
        hm_sum = hm_f.sum(dim=-1, keepdim=True)
        has_hm = hm_sum.squeeze(-1) > 1e-6
        hm_norm = hm_f / hm_sum.clamp_min(1e-8)
        if use_kd and teacher_hm is not None:
            t_f = teacher_hm.to(device=logits.device, dtype=logits.dtype).clamp_min(0.0)
            t_sum = t_f.sum(dim=-1, keepdim=True)
            has_t = t_sum.squeeze(-1) > 1e-6
            t_norm = t_f / t_sum.clamp_min(1e-8)
            # F1 fix: match reference two-step blend. When GT has no mass but
            # teacher does, the target is the full teacher distribution (not
            # lam-scaled), so the teacher signal is not diluted.
            blend = torch.where(has_hm.unsqueeze(-1), (1.0 - lam) * hm_norm + lam * t_norm, t_norm)
            hm_target = torch.where(has_t.unsqueeze(-1), blend, hm_norm)
            has_hm = has_hm | has_t
        else:
            hm_target = hm_norm
            has_t = None
            t_norm = None
        per_ce_raw = F.cross_entropy(logits, ptr_idx, reduction="none")
        per_kl = F.kl_div(log_probs, hm_target.clamp_min(1e-8), reduction="none").sum(dim=-1)
        per_kl = torch.where(has_hm, per_kl, torch.zeros_like(per_kl))
        if use_kd and has_t is not None and t_norm is not None:
            log_p_tau = F.log_softmax(logits / tau, dim=-1)
            # F1 fix: distill towards the temperature-scaled teacher
            # t_tau = softmax(log(t_norm)/tau), not the raw t_norm. This is
            # the "live reference" — the teacher distribution at the same
            # temperature as the student, matching the reference implementation.
            t_logits = torch.where(t_norm > 0.0, torch.log(t_norm.clamp_min(1e-8)), torch.full_like(t_norm, float("-inf")))
            t_tau = torch.where(has_t.unsqueeze(-1), F.softmax(t_logits / tau, dim=-1), torch.zeros_like(t_norm))
            kd_kl = F.kl_div(log_p_tau, t_tau.clamp_min(1e-8), reduction="none").sum(dim=-1) * (tau * tau)
            per_kl = per_kl + torch.where(has_t, 0.5 * lam * kd_kl, torch.zeros_like(kd_kl))
        gt_kept = torch.ones((logits.shape[0],), device=logits.device, dtype=torch.bool)
        return log_probs, probs, hm_target, per_ce_raw, per_kl, gt_kept

    pm = patch_mask.to(device=logits.device, dtype=torch.bool)
    row_has_any = pm.any(dim=-1, keepdim=True)
    pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
    masked_logits = logits.masked_fill(~pm_safe, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    # Replace -inf on dropped slots strictly after masking probs so 0 * (-inf) never produces NaN.
    probs = torch.where(pm, log_probs.exp(), torch.zeros_like(logits))
    log_probs_safe = torch.where(pm, log_probs, torch.zeros_like(log_probs))

    gt_kept = pm.gather(dim=-1, index=ptr_idx.unsqueeze(-1)).squeeze(-1)
    ce_gathered = -log_probs_safe.gather(dim=-1, index=ptr_idx.unsqueeze(-1)).squeeze(-1)
    per_ce_raw = torch.where(gt_kept, ce_gathered, torch.zeros_like(ce_gathered))

    hm_m = torch.where(pm, hm.clamp_min(0.0), torch.zeros_like(hm))
    hm_sum = hm_m.sum(dim=-1, keepdim=True)
    has_hm = hm_sum.squeeze(-1) > 1e-6
    hm_norm = hm_m / hm_sum.clamp_min(1e-8)
    if use_kd and teacher_hm is not None:
        t_m = torch.where(pm, teacher_hm.to(device=logits.device, dtype=logits.dtype).clamp_min(0.0), torch.zeros_like(hm))
        t_sum = t_m.sum(dim=-1, keepdim=True)
        has_t = t_sum.squeeze(-1) > 1e-6
        t_norm = t_m / t_sum.clamp_min(1e-8)
        # F1 fix: match reference two-step blend (full teacher when GT has no mass).
        blend = torch.where(has_hm.unsqueeze(-1), (1.0 - lam) * hm_norm + lam * t_norm, t_norm)
        hm_target = torch.where(has_t.unsqueeze(-1), blend, hm_norm)
        has_hm = has_hm | has_t
    else:
        hm_target = hm_norm
        has_t = None
        t_norm = None
    kl_term = hm_target * (torch.log(hm_target.clamp_min(1e-8)) - log_probs_safe)
    kl_term = torch.where(pm & (hm_target > 0.0), kl_term, torch.zeros_like(kl_term))
    per_kl = torch.where(has_hm, kl_term.sum(dim=-1), torch.zeros_like(per_ce_raw))
    if use_kd and has_t is not None and t_norm is not None:
        log_p_tau = F.log_softmax((logits / tau).masked_fill(~pm_safe, float("-inf")), dim=-1)
        log_p_tau_safe = torch.where(pm, log_p_tau, torch.zeros_like(log_p_tau))
        # F1 fix: distill towards temperature-scaled teacher t_tau, not raw t_norm.
        t_valid = pm & (t_norm > 0.0)
        t_logits = torch.where(t_valid, torch.log(t_norm.clamp_min(1e-8)), torch.full_like(t_norm, float("-inf")))
        t_logits_safe = torch.where(has_t.unsqueeze(-1), t_logits, torch.zeros_like(t_norm))
        t_tau = torch.where(has_t.unsqueeze(-1) & t_valid, F.softmax(t_logits_safe / tau, dim=-1), torch.zeros_like(t_norm))
        kd_term = t_tau * (torch.log(t_tau.clamp_min(1e-8)) - log_p_tau_safe)
        kd_term = torch.where(pm & (t_tau > 0.0), kd_term, torch.zeros_like(kd_term))
        per_kl = per_kl + torch.where(has_t, 0.5 * lam * (tau * tau) * kd_term.sum(dim=-1), torch.zeros_like(per_ce_raw))
    return log_probs_safe, probs, hm_target, per_ce_raw, per_kl, gt_kept


# ---------------------------------------------------------------------------
# Convenience scalar loss wrapper
# ---------------------------------------------------------------------------


def kd_anchor_loss(
    logits: torch.Tensor,
    ptr_idx: torch.Tensor,
    hm_gt: torch.Tensor,
    teacher_hm: torch.Tensor | None = None,
    patch_mask: torch.Tensor | None = None,
    lambda_kd: float = 0.25,
    tau_kd: float = 1.5,
    ce_weight: float = 1.0,
    kl_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Scalar KD-anchor loss: mean over valid rows of ``ce_weight * CE + kl_weight * KL``.

    Thin wrapper around :func:`masked_pointer_log_probs_and_targets` for standalone
    use and tests. In the real training loop ``HardFocusGroundingLoss`` consumes
    ``per_ce``/``per_kl`` directly with focal weighting; this wrapper just reduces
    them with the returned ``valid`` mask.

    Args:
        logits: ``[B, P]`` student pointer logits (may require grad).
        ptr_idx: ``[B]`` long GT pointer indices.
        hm_gt: ``[B, P]`` GT Gaussian anchor heatmap.
        teacher_hm: optional ``[B, P]`` dense teacher distribution (unpacked top-16).
        patch_mask: optional ``[B, P]`` bool valid-patch mask.
        lambda_kd: teacher blend weight (0.25 GRPO anchor / 0.5 SFT per spec).
        tau_kd: KD temperature (1.5 per spec).
        ce_weight / kl_weight: term weights.

    Returns:
        Dict with ``loss`` (scalar), ``per_ce``, ``per_kl``, ``hm_target``,
        ``probs``, ``valid`` and ``num_valid``.
    """
    _log_probs, probs, hm_target, per_ce, per_kl, valid = masked_pointer_log_probs_and_targets(
        logits,
        ptr_idx,
        hm_gt,
        patch_mask=patch_mask,
        teacher_hm=teacher_hm,
        teacher_kd_lambda=lambda_kd,
        teacher_kd_temp=tau_kd,
    )
    per_row = float(ce_weight) * per_ce + float(kl_weight) * per_kl
    v = valid.to(dtype=per_row.dtype)
    num_valid = v.sum()
    loss = (per_row * v).sum() / num_valid.clamp_min(1.0)
    return {
        "loss": loss,
        "per_ce": per_ce,
        "per_kl": per_kl,
        "hm_target": hm_target,
        "probs": probs,
        "valid": valid,
        "num_valid": num_valid,
    }
