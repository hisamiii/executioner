"""Jacobian-weighted differentiable coordinate/pointer loss under FoveaFocus warp.

Job: v12_20_grpo_fovea_coord_loss (v12_lab / v12_heads_and_grpo).

Context
-------
FoveaFocus (arXiv:2612.05094) is an invertible, separable foveated density warp used
as a training-time augmentation (v11 spec, Pillar 2B) and as a Pass-2 inference view.
Per axis, with focus centers ``c_k``, normalized weights ``w_k``, strength ``alpha``
and width ``sigma``:

    density  d(x) = 1 + alpha * sum_k w_k * exp(-0.5 * ((x - c_k) / sigma)^2)   >= 1
    raw(x)   = int_0^x d(t) dt
             = x + alpha * sigma * sqrt(pi/2) * sum_k w_k * erf((x - c_k) / (sqrt(2) sigma))
    forward  F(x)  = (raw(x) - raw(0)) / (raw(1) - raw(0))          in [0, 1]
    deriv    F'(x) = d(x) / (raw(1) - raw(0))

Because ``d(x) >= 1`` the map is strictly monotone and smooth, hence invertible.
The 2D warp is separable (``W(x, y) = (F_x(x), F_y(y))``) followed by letterbox
placement, so its Jacobian is diagonal and

    |det J(x, y)| = jx * jy,
    jx = F_x'(x / 1000) * (content_w / target_w),
    jy = F_y'(y / 1000) * (content_h / target_h),

where ``jx``, ``jy`` are the per-axis derivatives of the full
original-norm1000 -> warped-letterbox-norm1000 map (the /1000 and *1000 cancel).
``|det J| > 1`` in magnified foveal regions (tiny icons get *more* warped
pixels/patches), ``|det J| < 1`` in compressed peripheral regions.  The warp is
area-preserving up to the letterbox scale: the mean of ``|det J|`` over the
original norm1000 square equals ``(content_w / target_w) * (content_h / target_h)``
because ``int_0^1 F'(u) du = F(1) - F(0) = 1`` per axis.

Why weight the loss by |det J|
------------------------------
When training on warped images the model outputs coordinates in *warped* space and
the ground truth is remapped through the forward warp, so the coordinate/pointer
loss is computed in warped space (exactly like ``HardFocusGroundingLoss`` in
``training/optim_and_losses.py``, which is warp-agnostic).  The local meaning of a
warped-space error, however, varies with the warp geometry: a target in a region
with area magnification ``|det J|`` occupies ``|det J|`` x more warped patches, so
the pointer head localizes it more precisely *in warped coordinates*; compressed
peripheral targets occupy fewer patches and their warped-space error inflates.

Model this as ``||delta_w|| ~ base_err * |det J|^{-q}`` (``q = 1``: precision
proportional to warped area / patch count; ``q = 0.5``: proportional to linear
magnification).  For an L2-style coordinate loss the per-sample gradient magnitude
w.r.t. the warped prediction then scales as

    ||dL / d pred_i||  ~  w_i * ||delta_w,i||  ~  |det J_i|^{p - q},

where ``w_i ~ |det J_i|^p`` is the Jacobian weight implemented here.  The
foveal:peripheral gradient ratio is ``(|det J_f| / |det J_p|)^{p - q}``:

* unweighted (``p = 0``)  -> ratio ``(|det J_f| / |det J_p|)^{-q}``: compressed
  peripheral targets dominate training by up to ~2 orders of magnitude for
  ``alpha = 8`` (measured: foveal ``|det J| ~ 8.8`` vs peripheral ``~ 0.11``),
  starving the magnified tiny focal icons the augmentation exists to teach;
* ``p = q``               -> ratio exactly 1: balanced gradient magnitudes.

This module implements the weight ``w_i = |det J(x_i, y_i)|^p`` (default ``p = 1``,
the area-precision balance) with optional clamping, optional per-axis weighting,
and a weighted-mean reduction that is invariant to the overall weight scale.
Weights are evaluated at the *ground-truth original* location and detached by
default (they are geometry constants, like the detached focal weights in
``HardFocusGroundingLoss``).

Zero-GT-peeking contract
------------------------
Warp focus centers must come from *model predictions* (e.g. Pass-1 NMS peaks via
``cluster_peaks_norm01`` in ``training/probes/probe_v10_foveafocus.py``), never from
ground truth.  This module only consumes the warp object and GT coordinates; it
never inspects how the warp was built.

Everything is batched, static-shape, host-sync-free and CPU/CUDA/XLA safe.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "BatchedAxisWarp1D",
    "BatchedFoveaWarp2D",
    "JacobianWeightedCoordLoss",
]

_SQRT2 = math.sqrt(2.0)
_SQRT_PI_OVER_2 = math.sqrt(math.pi / 2.0)


class BatchedAxisWarp1D(nn.Module):
    """Batched differentiable 1D foveated density warp on [0, 1] (FoveaFocus axis).

    Per-sample parameters (all buffers, no learnable parameters):
      - ``centers``: [B, K] focus centers in [0, 1]
      - ``weights``: [B, K] focus weights (normalized to sum 1 per sample)
      - ``alpha``:   [B]    warp strength (>= 0; 0 gives the identity warp)
      - ``sigma``:   [B]    Gaussian width (> 0)

    All maps are differentiable w.r.t. the input coordinate.  Warp parameters are
    treated as constants (they are derived from model predictions upstream).
    Input convention: ``forward``/``deriv``/``inverse`` accept [B] or [B, N]
    coordinates in [0, 1] and return the same shape.
    """

    def __init__(
        self,
        centers: torch.Tensor,
        weights: torch.Tensor,
        alpha: torch.Tensor,
        sigma: torch.Tensor,
    ) -> None:
        super().__init__()
        if centers.ndim != 2 or weights.ndim != 2:
            raise ValueError("centers/weights must be [B, K]")
        if centers.shape != weights.shape:
            raise ValueError("centers and weights must have the same shape")
        bsz, k = centers.shape
        if k < 1:
            raise ValueError("need at least one focus center per sample")
        alpha = torch.as_tensor(alpha, dtype=centers.dtype, device=centers.device).reshape(-1)
        sigma = torch.as_tensor(sigma, dtype=centers.dtype, device=centers.device).reshape(-1)
        if alpha.numel() == 1:
            alpha = alpha.expand(bsz)
        if sigma.numel() == 1:
            sigma = sigma.expand(bsz)
        if alpha.numel() != bsz or sigma.numel() != bsz:
            raise ValueError("alpha/sigma must be scalars or [B]")
        if bool((alpha < 0).any()):
            raise ValueError("alpha must be >= 0")
        if bool((sigma <= 0).any()):
            raise ValueError("sigma must be > 0")
        w_sum = weights.sum(dim=-1, keepdim=True)
        if bool((w_sum <= 0).any()):
            raise ValueError("weights must sum to a positive value per sample")
        weights = weights / w_sum
        centers = centers.clamp(0.0, 1.0)

        self.register_buffer("centers", centers)
        self.register_buffer("weights", weights)
        self.register_buffer("alpha", alpha)
        self.register_buffer("sigma", sigma)

        # Closed-form cumulative integral (see module docstring):
        #   raw(x) = x + coeff * sum_k w_k * erf((x - c_k) * inv_s2),
        #   coeff  = alpha * sigma * sqrt(pi/2),  inv_s2 = 1 / (sqrt(2) * sigma)
        #   F(x)   = (raw(x) - raw(0)) / (raw(1) - raw(0))
        inv_s2 = 1.0 / (_SQRT2 * sigma).unsqueeze(-1)            # [B, 1]
        coeff = (alpha * sigma * _SQRT_PI_OVER_2).unsqueeze(-1)   # [B, 1]
        erf_c = torch.erf(centers * inv_s2)                       # [B, K]
        f0 = -(coeff.squeeze(-1) * (weights * erf_c).sum(dim=-1))  # raw(0), [B]
        raw1 = 1.0 + coeff.squeeze(-1) * (weights * torch.erf((1.0 - centers) * inv_s2)).sum(dim=-1)
        denom = raw1 - f0                                         # raw(1) - raw(0) > 0, [B]
        self.register_buffer("_inv_s2", inv_s2)
        self.register_buffer("_coeff", coeff)
        self.register_buffer("_f0", f0)
        self.register_buffer("_denom", denom)

    @property
    def batch_size(self) -> int:
        return int(self.centers.shape[0])

    def _check_batch(self, x: torch.Tensor) -> None:
        if x.shape[0] != self.batch_size:
            raise ValueError(f"input batch {x.shape[0]} != warp batch {self.batch_size}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward map F(x) for x in [0, 1]. Accepts [B] or [B, N]; returns same shape."""
        squeeze = x.ndim == 1
        if squeeze:
            x = x.unsqueeze(-1)
        self._check_batch(x)
        xc = x.clamp(0.0, 1.0)  # [B, N]
        erf_term = torch.erf(
            (xc.unsqueeze(-1) - self.centers.unsqueeze(1)) * self._inv_s2.unsqueeze(1)
        )  # [B, N, K]
        s = xc + self._coeff * (self.weights.unsqueeze(1) * erf_term).sum(dim=-1)  # [B, N]
        out = (s - self._f0.unsqueeze(-1)) / self._denom.unsqueeze(-1)
        out = out.clamp(0.0, 1.0)
        return out.squeeze(-1) if squeeze else out

    def deriv(self, x: torch.Tensor) -> torch.Tensor:
        """Analytic derivative F'(x) = d(x) / denom. Same shape convention as forward."""
        squeeze = x.ndim == 1
        if squeeze:
            x = x.unsqueeze(-1)
        self._check_batch(x)
        xc = x.clamp(0.0, 1.0)  # [B, N]
        diff = (xc.unsqueeze(-1) - self.centers.unsqueeze(1)) / self.sigma.unsqueeze(1).unsqueeze(-1)
        dens = 1.0 + self.alpha.unsqueeze(1) * (
            self.weights.unsqueeze(1) * torch.exp(-0.5 * diff * diff)
        ).sum(dim=-1)  # [B, N]
        out = dens / self._denom.unsqueeze(-1)
        return out.squeeze(-1) if squeeze else out

    def inverse(self, u: torch.Tensor, max_iter: int = 32) -> torch.Tensor:
        """Differentiable bracketed Newton-Raphson inverse F^{-1}(u), fixed iterations.

        Static shape, no host syncs; gradients flow through the fixed iteration count.
        """
        squeeze = u.ndim == 1
        if squeeze:
            u = u.unsqueeze(-1)
        self._check_batch(u)
        uc = u.clamp(0.0, 1.0)
        lo = torch.zeros_like(uc)
        hi = torch.ones_like(uc)
        x = uc.clone()
        for _ in range(int(max_iter)):
            err = self.forward(x) - uc
            lo = torch.where(err < 0.0, x, lo)
            hi = torch.where(err > 0.0, x, hi)
            dfx = self.deriv(x).clamp_min(1e-12)
            cand = x - err / dfx
            x = torch.where((cand > lo) & (cand < hi), cand, 0.5 * (lo + hi))
        out = x.clamp(0.0, 1.0)
        return out.squeeze(-1) if squeeze else out


class BatchedFoveaWarp2D(nn.Module):
    """Batched separable 2D FoveaFocus warp + letterbox geometry.

    Maps original-image norm1000 coordinates to warped-letterbox norm1000
    coordinates (and back), and exposes the diagonal Jacobian / |det J| of that map.
    """

    def __init__(
        self,
        warp_x: BatchedAxisWarp1D,
        warp_y: BatchedAxisWarp1D,
        orig_w: torch.Tensor,
        orig_h: torch.Tensor,
        target_w: torch.Tensor,
        target_h: torch.Tensor,
        content_w: torch.Tensor,
        content_h: torch.Tensor,
        pad_left: torch.Tensor,
        pad_top: torch.Tensor,
    ) -> None:
        super().__init__()
        if warp_x.batch_size != warp_y.batch_size:
            raise ValueError("warp_x and warp_y batch sizes differ")
        self.warp_x = warp_x
        self.warp_y = warp_y
        for name, t in (
            ("orig_w", orig_w), ("orig_h", orig_h),
            ("target_w", target_w), ("target_h", target_h),
            ("content_w", content_w), ("content_h", content_h),
            ("pad_left", pad_left), ("pad_top", pad_top),
        ):
            t = torch.as_tensor(t, dtype=warp_x.centers.dtype, device=warp_x.centers.device).reshape(-1)
            if t.numel() == 1:
                t = t.expand(warp_x.batch_size)
            if t.numel() != warp_x.batch_size:
                raise ValueError(f"{name} must be scalar or [B]")
            self.register_buffer(name, t)

    @property
    def batch_size(self) -> int:
        return self.warp_x.batch_size

    @classmethod
    def build(
        cls,
        orig_wh: torch.Tensor,
        foci_norm01: torch.Tensor,
        target_w: int = 1344,
        target_h: int = 768,
        alpha: float = 8.0,
        sigma: float = 0.10,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> "BatchedFoveaWarp2D":
        """Build a batched warp.

        Args:
            orig_wh: [B, 2] original image (w, h) in pixels.
            foci_norm01: [B, K, 3] focus centers (cx, cy) in original [0, 1] coords
                and positive weights.  Must come from model predictions (zero GT
                peeking); a default single center focus is ``(0.5, 0.5, 1.0)``.
            target_w/target_h: letterbox canvas size (M=1008 geometry: 1344x768).
            alpha/sigma: warp strength / width (scalars or per-sample [B] tensors).
        """
        if orig_wh.ndim != 2 or orig_wh.shape[-1] != 2:
            raise ValueError("orig_wh must be [B, 2]")
        if foci_norm01.ndim != 3 or foci_norm01.shape[-1] != 3:
            raise ValueError("foci_norm01 must be [B, K, 3]")
        bsz = orig_wh.shape[0]
        if foci_norm01.shape[0] != bsz:
            raise ValueError("orig_wh and foci_norm01 batch sizes differ")
        dev = device or orig_wh.device
        ow = orig_wh[:, 0].to(dtype=dtype, device=dev).clamp_min(1.0)
        oh = orig_wh[:, 1].to(dtype=dtype, device=dev).clamp_min(1.0)
        tw = torch.full((bsz,), float(target_w), dtype=dtype, device=dev)
        th = torch.full((bsz,), float(target_h), dtype=dtype, device=dev)
        scale = torch.minimum(tw / ow, th / oh)
        content_w = (ow * scale).round().clamp(1.0, float(target_w))
        content_h = (oh * scale).round().clamp(1.0, float(target_h))
        pad_left = ((tw - content_w) / 2.0).floor()
        pad_top = ((th - content_h) / 2.0).floor()

        cx = foci_norm01[:, :, 0].to(dtype=dtype, device=dev)
        cy = foci_norm01[:, :, 1].to(dtype=dtype, device=dev)
        w = foci_norm01[:, :, 2].to(dtype=dtype, device=dev).clamp_min(0.0)
        alpha_t = torch.as_tensor(alpha, dtype=dtype, device=dev)
        sigma_t = torch.as_tensor(sigma, dtype=dtype, device=dev)
        warp_x = BatchedAxisWarp1D(cx, w, alpha_t, sigma_t)
        warp_y = BatchedAxisWarp1D(cy, w, alpha_t, sigma_t)
        return cls(warp_x, warp_y, ow, oh, tw, th, content_w, content_h, pad_left, pad_top)

    def _check(self, xy: torch.Tensor) -> None:
        if xy.ndim != 2 or xy.shape[-1] != 2:
            raise ValueError("xy must be [B, 2]")
        if xy.shape[0] != self.batch_size:
            raise ValueError(f"input batch {xy.shape[0]} != warp batch {self.batch_size}")

    def forward_points(self, xy_orig_norm1000: torch.Tensor) -> torch.Tensor:
        """Differentiable orig-norm1000 -> warped-letterbox-norm1000 map. [B, 2] -> [B, 2]."""
        self._check(xy_orig_norm1000)
        x = xy_orig_norm1000[:, 0]
        y = xy_orig_norm1000[:, 1]
        u = self.warp_x.forward(x / 1000.0)
        v = self.warp_y.forward(y / 1000.0)
        px = self.pad_left + u * self.content_w
        py = self.pad_top + v * self.content_h
        lx = px / self.target_w * 1000.0
        ly = py / self.target_h * 1000.0
        return torch.stack([lx.clamp(0.0, 1000.0), ly.clamp(0.0, 1000.0)], dim=-1)

    def inverse_points(self, xy_warped_norm1000: torch.Tensor, max_iter: int = 32) -> torch.Tensor:
        """Differentiable warped-letterbox-norm1000 -> orig-norm1000 map. [B, 2] -> [B, 2]."""
        self._check(xy_warped_norm1000)
        px = xy_warped_norm1000[:, 0] / 1000.0 * self.target_w
        py = xy_warped_norm1000[:, 1] / 1000.0 * self.target_h
        u = ((px - self.pad_left) / self.content_w).clamp(0.0, 1.0)
        v = ((py - self.pad_top) / self.content_h).clamp(0.0, 1.0)
        ox = self.warp_x.inverse(u, max_iter=max_iter) * 1000.0
        oy = self.warp_y.inverse(v, max_iter=max_iter) * 1000.0
        return torch.stack([ox.clamp(0.0, 1000.0), oy.clamp(0.0, 1000.0)], dim=-1)

    def jacobian_diag(self, xy_orig_norm1000: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-axis Jacobian diagonals (jx, jy) of forward_points at orig locations.

        jx = F_x'(x / 1000) * content_w / target_w,
        jy = F_y'(y / 1000) * content_h / target_h.
        Both strictly positive (monotone warp), each [B].
        """
        self._check(xy_orig_norm1000)
        jx = self.warp_x.deriv(xy_orig_norm1000[:, 0] / 1000.0) * (self.content_w / self.target_w)
        jy = self.warp_y.deriv(xy_orig_norm1000[:, 1] / 1000.0) * (self.content_h / self.target_h)
        return jx, jy

    def det_jacobian(self, xy_orig_norm1000: torch.Tensor) -> torch.Tensor:
        """|det J(x, y)| = jx * jy of the orig-norm1000 -> warped-norm1000 map. [B, 2] -> [B]."""
        jx, jy = self.jacobian_diag(xy_orig_norm1000)
        return jx * jy


class JacobianWeightedCoordLoss(nn.Module):
    """Coordinate/pointer loss weighted by the local FoveaFocus |det J| at the GT.

    Per sample i with GT original location ``g_i`` (orig norm1000) and warped-space
    prediction ``p_i`` (warped norm1000):

        gt_w_i   = W(g_i)                        (forward warp)
        det_i    = |det J(g_i)| = jx_i * jy_i    (diagonal Jacobian at the GT)
        w_i      = clamp(det_i ** jacobian_power, weight_min, weight_max)
        l_i      = coord_weight * coord_l(p_i, gt_w_i)
                   + ce_weight * CE(logits_i, ptr_idx_i)          (optional pointer CE)
        total    = sum_i sw_i * w_i * l_i / clamp(sum_i sw_i * w_i, min=eps)

    where ``sw_i`` is an optional external sample weight (<= 0 masks the sample out).
    The weighted-mean reduction makes the loss invariant to the overall scale of
    ``w``; only *relative* weights matter.  With ``per_axis=True`` the scalar weight
    is replaced by per-axis weights ``jx^p`` / ``jy^p`` applied to the x/y coordinate
    errors inside the per-sample term (the reduction weight is then 1; ``p = -2``
    reproduces the first-order original-space L2 loss because
    ``delta_orig ~= J^{-1} delta_warped``).

    Balancing property (see module docstring): if the model's warped-space error
    scales as ``|det J|^{-q}``, the foveal:peripheral gradient ratio is
    ``(|det J_f| / |det J_p|)^{p - q}``; ``p = q`` balances it to 1 while the
    unweighted loss (``p = 0``) leaves compressed peripheral targets dominant.

    The module has zero learnable parameters.
    """

    def __init__(
        self,
        jacobian_power: float = 1.0,
        per_axis: bool = False,
        weight_min: Optional[float] = 0.25,
        weight_max: Optional[float] = 4.0,
        coord_loss: str = "smooth_l1",
        smooth_l1_beta: float = 0.02,
        coord_weight: float = 1.0,
        ce_weight: float = 0.0,
        detach_weights: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if not math.isfinite(jacobian_power):
            raise ValueError(f"jacobian_power must be finite, got {jacobian_power!r}")
        if coord_loss not in ("l2", "smooth_l1"):
            raise ValueError(f"coord_loss must be 'l2' or 'smooth_l1', got {coord_loss!r}")
        if smooth_l1_beta <= 0.0:
            raise ValueError(f"smooth_l1_beta must be > 0, got {smooth_l1_beta!r}")
        if coord_weight < 0.0 or ce_weight < 0.0:
            raise ValueError("coord_weight/ce_weight must be >= 0")
        if coord_weight == 0.0 and ce_weight == 0.0:
            raise ValueError("at least one of coord_weight/ce_weight must be > 0")
        if weight_min is not None and weight_max is not None and weight_min > weight_max:
            raise ValueError("weight_min must be <= weight_max")
        if eps <= 0.0:
            raise ValueError("eps must be > 0")
        self.jacobian_power = float(jacobian_power)
        self.per_axis = bool(per_axis)
        self.weight_min = None if weight_min is None else float(weight_min)
        self.weight_max = None if weight_max is None else float(weight_max)
        self.coord_loss = str(coord_loss)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.coord_weight = float(coord_weight)
        self.ce_weight = float(ce_weight)
        self.detach_weights = bool(detach_weights)
        self.eps = float(eps)

    def compute_weights(
        self,
        warp: BatchedFoveaWarp2D,
        gt_xy_orig: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Jacobian weights [B], detached |det J| [B], and optional per-axis (jx^p, jy^p)."""
        jx, jy = warp.jacobian_diag(gt_xy_orig)
        det_j = (jx * jy).clamp_min(self.eps)
        if self.per_axis:
            wx = jx.clamp_min(self.eps).pow(self.jacobian_power)
            wy = jy.clamp_min(self.eps).pow(self.jacobian_power)
            per_axis: Optional[Tuple[torch.Tensor, torch.Tensor]] = (wx, wy)
            w = 0.5 * (wx + wy)  # scalar representative (logging only in per-axis mode)
        else:
            w = det_j.pow(self.jacobian_power)
            per_axis = None
        if self.weight_min is not None:
            w = w.clamp_min(self.weight_min)
            if per_axis is not None:
                per_axis = (per_axis[0].clamp_min(self.weight_min), per_axis[1].clamp_min(self.weight_min))
        if self.weight_max is not None:
            w = w.clamp_max(self.weight_max)
            if per_axis is not None:
                per_axis = (per_axis[0].clamp_max(self.weight_max), per_axis[1].clamp_max(self.weight_max))
        if sample_weight is not None:
            valid = sample_weight > 0.0
            w = torch.where(valid, w, torch.zeros_like(w))
            if per_axis is not None:
                per_axis = (
                    torch.where(valid, per_axis[0], torch.zeros_like(per_axis[0])),
                    torch.where(valid, per_axis[1], torch.zeros_like(per_axis[1])),
                )
        if self.detach_weights:
            w = w.detach()
            if per_axis is not None:
                per_axis = (per_axis[0].detach(), per_axis[1].detach())
        return w, det_j.detach(), per_axis

    def forward(
        self,
        pred_xy_warped: torch.Tensor,
        gt_xy_orig: torch.Tensor,
        warp: BatchedFoveaWarp2D,
        pred_logits: Optional[torch.Tensor] = None,
        gt_ptr_idx: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute the Jacobian-weighted loss.

        Args:
            pred_xy_warped: [B, 2] predicted coordinates in warped norm1000 (model output).
            gt_xy_orig: [B, 2] ground-truth coordinates in original norm1000.
            warp: batched FoveaFocus warp matching batch size B.
            pred_logits: optional [B, P] pointer logits (warped patch grid) for the CE term.
            gt_ptr_idx: optional [B] GT pointer indices into the warped patch grid.
            sample_weight: optional [B] external weights; entries <= 0 mask samples out.

        Returns:
            (total scalar loss, info dict with detached components and weights).
        """
        if not pred_xy_warped.is_floating_point():
            raise ValueError("pred_xy_warped must be a floating tensor")
        if pred_xy_warped.ndim != 2 or pred_xy_warped.shape[-1] != 2:
            raise ValueError("pred_xy_warped must be [B, 2]")
        if gt_xy_orig.shape != pred_xy_warped.shape:
            raise ValueError("gt_xy_orig must have the same [B, 2] shape as pred_xy_warped")
        bsz = pred_xy_warped.shape[0]
        if warp.batch_size != bsz:
            raise ValueError(f"warp batch {warp.batch_size} != input batch {bsz}")
        if self.ce_weight > 0.0 and (pred_logits is None or gt_ptr_idx is None):
            raise ValueError("ce_weight > 0 requires pred_logits and gt_ptr_idx")

        dtype = pred_xy_warped.dtype
        device = pred_xy_warped.device
        gt_xy_orig = gt_xy_orig.to(dtype=dtype, device=device)
        w, det_j, per_axis = self.compute_weights(warp, gt_xy_orig, sample_weight)
        w = w.to(dtype=dtype, device=device)

        gt_xy_warped = warp.forward_points(gt_xy_orig).to(dtype=dtype, device=device)

        # Coordinate term on normalized [0, 1] scale (repo convention: /1000, beta=0.02).
        pred_n = pred_xy_warped / 1000.0
        gt_n = gt_xy_warped / 1000.0
        if self.coord_loss == "l2":
            per_axis_err = (pred_n - gt_n).pow(2)  # [B, 2]
        else:
            per_axis_err = F.smooth_l1_loss(pred_n, gt_n, beta=self.smooth_l1_beta, reduction="none")
        if per_axis is not None:
            wx = per_axis[0].to(dtype=dtype, device=device).unsqueeze(-1)
            wy = per_axis[1].to(dtype=dtype, device=device).unsqueeze(-1)
            # Per-axis weights live inside the per-sample term; reduction weight is 1.
            coord_per_sample = 0.5 * (wx * per_axis_err[:, 0:1] + wy * per_axis_err[:, 1:2]).squeeze(-1)
            reduce_w = torch.ones(bsz, dtype=dtype, device=device)
        else:
            coord_per_sample = per_axis_err.mean(dim=-1)
            reduce_w = w

        per_sample = self.coord_weight * coord_per_sample
        ce_per_sample = torch.zeros(bsz, dtype=dtype, device=device)
        if self.ce_weight > 0.0 and pred_logits is not None and gt_ptr_idx is not None:
            ce_per_sample = F.cross_entropy(
                pred_logits.to(dtype=dtype), gt_ptr_idx.long(), reduction="none"
            )
            per_sample = per_sample + self.ce_weight * ce_per_sample

        sw = torch.ones(bsz, dtype=dtype, device=device)
        if sample_weight is not None:
            sw = sample_weight.to(dtype=dtype, device=device).clamp_min(0.0)
        combined = reduce_w * sw
        denom = combined.sum().clamp_min(self.eps)
        total = (per_sample * combined).sum() / denom

        coord_total = (self.coord_weight * coord_per_sample * combined).sum() / denom
        ce_total = (self.ce_weight * ce_per_sample * combined).sum() / denom
        info: Dict[str, torch.Tensor] = {
            "total": total.detach(),
            "coord_loss": coord_total.detach(),
            "ce_loss": ce_total.detach(),
            "det_j": det_j,
            "jacobian_weight": w.detach(),
            "per_sample_loss": per_sample.detach(),
            "mean_det_j": det_j.mean().detach(),
            "min_det_j": det_j.min().detach(),
            "max_det_j": det_j.max().detach(),
        }
        return total, info
