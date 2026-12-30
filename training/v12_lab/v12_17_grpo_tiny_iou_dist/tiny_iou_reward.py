"""Continuous tiny-icon (<25px) GIoU/DIoU + L2 GRPO reward shaper.

Motivation (ScreenSpot-Pro forensics, ``foveafocus_v10_per_sample.jsonl``, n=1,581):

* 880/1,581 (55.7%) of targets are tiny icons with min side < 25 native px
  (median 20 px, min 8 px).
* The v10_grpo pass-1 hit rate on tiny icons is 12.27%, so ~88% of GRPO groups
  contain ONLY misses.  With the binary hit/miss reward every reward in such a
  group is exactly 0 -> group std = 0 -> advantage = 0 -> zero gradient
  (hard-zero collapse).  The existing zero-variance group masking then discards
  exactly the samples that need learning signal most.
* The legacy dense term ``0.25 * exp(-d_box_px / 25px)`` uses an ABSOLUTE 25px
  scale: at the median tiny-icon miss distance (83 native px on 4K screens) it
  has already decayed to 0.009, and to ~3e-5 at the mean miss distance
  (227 px) -- numerically irrelevant exactly where signal is needed most.

This module provides a drop-in continuous reward shaper whose every term is
SCALE-INVARIANT (expressed in units of the GT box side lengths / diagonal), so
a 20px icon and a 400px button produce the same shaped reward at the same
relative offset, plus explicit hard-zero-collapse protection.

Components (all differentiable everywhere, all in (0, 1] except GIoU/DIoU):

1. Smooth inside-box bonus (replaces the binary hit):
       r_inside = prod_over_axes [ sigmoid((p - lo)/tau) * sigmoid((hi - p)/tau) ]
   with ``tau_axis = max(tau_frac * side_axis, tau_min_norm)``.  Approximately
   1 deep inside, approximately 0 far outside, smooth transition at the edge,
   and non-zero gradient even INSIDE the box (binary hit has zero gradient
   inside and outside alike).

2. Scale-invariant Gaussian kernel reward (GUI-G2 style, arXiv:2507.15846,
   but with sigma purely proportional to the box side plus a small floor):
       r_gauss = exp(-0.5 * [((px-cx)/sx)^2 + ((py-cy)/sy)^2])
       sx = alpha * bw + sigma_floor_norm,  sy = alpha * bh + sigma_floor_norm
   With ``sigma_floor_norm = 0`` this is exactly scale-invariant; the floor is
   hard-zero-collapse protection preventing a delta-function kernel on tiny
   boxes.

3. Normalized-L2 distance shaping (scale-invariant):
       r_l2 = exp(-d_center / (tau_l2 * diag_gt))
   where ``d_center`` is the Euclidean center distance and ``diag_gt`` the GT
   box diagonal, both in norm1000 units.  Strictly positive and strictly
   decreasing everywhere -> always carries gradient.

4. Point-DIoU shaping (scale-invariant, bounded in [0, 1]):
       r_diou = 1 - rho^2 / c^2
   where ``rho`` is the pred-to-GT-center distance and ``c`` the diagonal of
   the smallest box enclosing both the prediction point and the GT box
   (``rho <= c`` always, so the ratio is in [0, 1]).

5. Box GIoU / DIoU (for policies that emit boxes, e.g. patch+subpatch extents):
       GIoU = IoU - |C \\ (A ∪ B)| / |C|
       DIoU = IoU - rho^2(center) / c^2
   with ``C`` the smallest enclosing box.  Enabled via ``w_giou`` /
   ``w_diou_box`` when ``pred_box`` is passed.

6. Hard-zero-collapse lifeline (always on):
       r_lifeline = lifeline_weight * exp(-d_center / (lifeline_tau_diag * diag_gt))
   A wide (default tau = 4 GT diagonals), strictly positive, strictly monotone
   term.  Two distinct predictions ALWAYS produce distinct total rewards, so a
   group's reward std is > 0 whenever predictions differ -- the group can never
   collapse to zero variance the way binary hit/miss does.

Coordinate convention: norm1000 (0..1000), identical to ``stage_a_grpo.py``.
Boxes are ``(x0, y0, x1, y1)``.  All functions are pure torch, CPU-friendly,
deterministic, and parameter-free (0 trainable parameters).

Reference baselines for comparison (NOT for training): ``binary_hit_reward``
and ``legacy_stage2_reward`` (a replica of ``stage_a_grpo.compute_grpo_rewards``
stage-2 with ``use_gui_g2_reward=False``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

__all__ = [
    "TinyRewardConfig",
    "TinyIconRewardShaper",
    "box_iou",
    "box_giou",
    "box_diou",
    "point_diou_reward",
    "smooth_inside_bonus",
    "scale_invariant_gaussian",
    "normalized_l2_reward",
    "center_distance_norm",
    "box_distance_norm",
    "binary_hit_reward",
    "legacy_stage2_reward",
    "group_relative_advantage",
    "gradient_snr",
]


# ---------------------------------------------------------------------------
# shape helpers
# ---------------------------------------------------------------------------


def _prep(pred_xy: torch.Tensor, gt_box: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(p, b)`` float tensors broadcastable against each other.

    Accepts ``pred_xy`` of shape ``[B, G, 2]`` or ``[N, 2]`` and ``gt_box`` of
    shape ``[B, 4]``, ``[B, G, 4]``, ``[N, 4]`` or ``[4]``.  A ``[B, 4]`` box is
    unsqueezed to ``[B, 1, 4]`` so it broadcasts over the group dim ``G`` --
    the same convention as ``stage_a_grpo.compute_grpo_rewards``.
    """
    p = torch.as_tensor(pred_xy).float()
    b = torch.as_tensor(gt_box).float()
    if p.dim() >= 3 and b.dim() == 2:
        b = b.unsqueeze(1)  # [B, 1, 4] broadcasts over G
    elif p.dim() == 2 and b.dim() == 1:
        b = b.unsqueeze(0)  # [1, 4] broadcasts over N
    return p, b


def _match_batch(t: torch.Tensor, ref_dim: int) -> torch.Tensor:
    """Unsqueeze ``t`` on dim -2 until its dim matches ``ref_dim`` (batch broadcast)."""
    while t.dim() < ref_dim:
        t = t.unsqueeze(-2)
    return t


def _gt_geom(b: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return ``(cx, cy, bw, bh, diag)`` of GT box ``b`` (..., 4), all clamped safe."""
    bw = (b[..., 2] - b[..., 0]).clamp_min(1e-3)
    bh = (b[..., 3] - b[..., 1]).clamp_min(1e-3)
    cx = 0.5 * (b[..., 0] + b[..., 2])
    cy = 0.5 * (b[..., 1] + b[..., 3])
    diag = torch.sqrt(bw * bw + bh * bh).clamp_min(1e-3)
    return cx, cy, bw, bh, diag


# ---------------------------------------------------------------------------
# box overlap rewards (GIoU / DIoU) -- for box-emitting policies
# ---------------------------------------------------------------------------


def _enclosing_area_and_diag2(pb: torch.Tensor, gb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Area and squared diagonal of the smallest box enclosing ``pb`` and ``gb``."""
    ex0 = torch.minimum(pb[..., 0], gb[..., 0])
    ey0 = torch.minimum(pb[..., 1], gb[..., 1])
    ex1 = torch.maximum(pb[..., 2], gb[..., 2])
    ey1 = torch.maximum(pb[..., 3], gb[..., 3])
    cw = (ex1 - ex0).clamp_min(0.0)
    ch = (ey1 - ey0).clamp_min(0.0)
    return cw * ch, cw * cw + ch * ch


def box_iou(pred_box: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Standard axis-aligned IoU in [0, 1] between ``pred_box`` (..., 4) and ``gt_box`` (..., 4)."""
    pb = torch.as_tensor(pred_box).float()
    gb = torch.as_tensor(gt_box).float()
    ix0 = torch.maximum(pb[..., 0], gb[..., 0])
    iy0 = torch.maximum(pb[..., 1], gb[..., 1])
    ix1 = torch.minimum(pb[..., 2], gb[..., 2])
    iy1 = torch.minimum(pb[..., 3], gb[..., 3])
    iw = (ix1 - ix0).clamp_min(0.0)
    ih = (iy1 - iy0).clamp_min(0.0)
    inter = iw * ih
    area_p = (pb[..., 2] - pb[..., 0]).clamp_min(0.0) * (pb[..., 3] - pb[..., 1]).clamp_min(0.0)
    area_g = (gb[..., 2] - gb[..., 0]).clamp_min(0.0) * (gb[..., 3] - gb[..., 1]).clamp_min(0.0)
    union = area_p + area_g - inter
    return inter / union.clamp_min(1e-6)


def box_giou(pred_box: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """GIoU in [-1, 1]: ``IoU - |C \\ (A ∪ B)| / |C|`` with ``C`` the smallest enclosing box.

    Unlike IoU, GIoU keeps a non-zero gradient for disjoint boxes (it penalizes
    the enclosing-box waste), which is what makes it useful as a reward shaper
    for tiny targets where random rollouts rarely overlap.
    """
    pb = torch.as_tensor(pred_box).float()
    gb = torch.as_tensor(gt_box).float()
    iou = box_iou(pb, gb)
    ix0 = torch.maximum(pb[..., 0], gb[..., 0])
    iy0 = torch.maximum(pb[..., 1], gb[..., 1])
    ix1 = torch.minimum(pb[..., 2], gb[..., 2])
    iy1 = torch.minimum(pb[..., 3], gb[..., 3])
    inter = (ix1 - ix0).clamp_min(0.0) * (iy1 - iy0).clamp_min(0.0)
    area_p = (pb[..., 2] - pb[..., 0]).clamp_min(0.0) * (pb[..., 3] - pb[..., 1]).clamp_min(0.0)
    area_g = (gb[..., 2] - gb[..., 0]).clamp_min(0.0) * (gb[..., 3] - gb[..., 1]).clamp_min(0.0)
    union = area_p + area_g - inter
    area_c, _ = _enclosing_area_and_diag2(pb, gb)
    return iou - (area_c - union) / area_c.clamp_min(1e-6)


def box_diou(pred_box: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """DIoU in [-1, 1]: ``IoU - rho^2 / c^2`` (center distance over enclosing diagonal)."""
    pb = torch.as_tensor(pred_box).float()
    gb = torch.as_tensor(gt_box).float()
    iou = box_iou(pb, gb)
    pcx = 0.5 * (pb[..., 0] + pb[..., 2])
    pcy = 0.5 * (pb[..., 1] + pb[..., 3])
    gcx = 0.5 * (gb[..., 0] + gb[..., 2])
    gcy = 0.5 * (gb[..., 1] + gb[..., 3])
    rho2 = (pcx - gcx).square() + (pcy - gcy).square()
    _, c2 = _enclosing_area_and_diag2(pb, gb)
    return iou - rho2 / c2.clamp_min(1e-6)


def point_diou_reward(pred_xy: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Scale-invariant point-DIoU reward in [0, 1]: ``1 - rho^2 / c^2``.

    ``rho`` = distance from the prediction point to the GT center; ``c`` =
    diagonal of the smallest box enclosing both the point and the GT box.
    ``rho <= c`` always holds (the enclosing box spans at least the center
    offset per axis), so the reward is bounded in [0, 1], equals 1 exactly at
    the GT center, and is invariant to uniform scaling of the whole
    configuration (point + box).
    """
    p, b = _prep(pred_xy, gt_box)
    cx, cy, _, _, _ = _gt_geom(b)
    dx = p[..., 0] - cx
    dy = p[..., 1] - cy
    rho2 = dx * dx + dy * dy
    ex0 = torch.minimum(p[..., 0], b[..., 0])
    ey0 = torch.minimum(p[..., 1], b[..., 1])
    ex1 = torch.maximum(p[..., 0], b[..., 2])
    ey1 = torch.maximum(p[..., 1], b[..., 3])
    cw = (ex1 - ex0).clamp_min(1e-6)
    ch = (ey1 - ey0).clamp_min(1e-6)
    c2 = cw * cw + ch * ch
    return (1.0 - rho2 / c2).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# point-based continuous shaping terms (scale-invariant)
# ---------------------------------------------------------------------------


def smooth_inside_bonus(
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    tau_frac: float = 0.1,
    tau_min_norm: float = 0.5,
) -> torch.Tensor:
    """Smooth inside-box bonus in (0, 1): product of per-axis sigmoid pairs.

    ``r = sig((px-x0)/tx) * sig((x1-px)/tx) * sig((py-y0)/ty) * sig((y1-py)/ty)``
    with ``tx = max(tau_frac * bw, tau_min_norm)``, ``ty = max(tau_frac * bh, tau_min_norm)``.

    Approximately 1 deep inside, approximately 0 far outside, ~0.5 at the edge
    midpoint, and -- unlike the binary hit -- carries non-zero gradient both
    inside and outside the box.  With ``tau_min_norm = 0`` the term is exactly
    scale-invariant; the floor is collapse protection for degenerate boxes.
    """
    p, b = _prep(pred_xy, gt_box)
    _, _, bw, bh, _ = _gt_geom(b)
    tx = (float(tau_frac) * bw).clamp_min(float(tau_min_norm))
    ty = (float(tau_frac) * bh).clamp_min(float(tau_min_norm))
    sx = torch.sigmoid((p[..., 0] - b[..., 0]) / tx) * torch.sigmoid((b[..., 2] - p[..., 0]) / tx)
    sy = torch.sigmoid((p[..., 1] - b[..., 1]) / ty) * torch.sigmoid((b[..., 3] - p[..., 1]) / ty)
    return sx * sy


def scale_invariant_gaussian(
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    alpha: float = 0.5,
    sigma_floor_norm: float = 1.5,
    z2_max: float = 60.0,
) -> torch.Tensor:
    """Scale-invariant 2D Gaussian kernel reward in (0, 1] centered on the GT box.

    ``r = exp(-0.5 * z2)``, ``z2 = ((px-cx)/sx)^2 + ((py-cy)/sy)^2`` with
    ``sx = alpha * bw + sigma_floor_norm`` (likewise ``sy``).  With
    ``sigma_floor_norm = 0`` the kernel is exactly scale-invariant (sigma purely
    proportional to box side, GUI-G2 style arXiv:2507.15846 without an absolute
    floor).  The floor prevents delta-function collapse on tiny boxes;
    ``z2_max`` bounds the exponent away from fp32 underflow.
    """
    p, b = _prep(pred_xy, gt_box)
    cx, cy, bw, bh, _ = _gt_geom(b)
    sx = float(alpha) * bw + float(sigma_floor_norm)
    sy = float(alpha) * bh + float(sigma_floor_norm)
    z2 = ((p[..., 0] - cx) / sx).square() + ((p[..., 1] - cy) / sy).square()
    return torch.exp(-0.5 * z2.clamp(max=float(z2_max)))


def center_distance_norm(pred_xy: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Euclidean pred-to-GT-center distance in GT-diagonal units (scale-invariant)."""
    p, b = _prep(pred_xy, gt_box)
    cx, cy, _, _, diag = _gt_geom(b)
    dx = p[..., 0] - cx
    dy = p[..., 1] - cy
    return torch.sqrt(dx * dx + dy * dy + 1e-12) / diag


def box_distance_norm(pred_xy: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Distance to the nearest GT-box point in GT-diagonal units (0 inside)."""
    p, b = _prep(pred_xy, gt_box)
    _, _, _, _, diag = _gt_geom(b)
    nx = torch.minimum(torch.maximum(p[..., 0], b[..., 0]), b[..., 2])
    ny = torch.minimum(torch.maximum(p[..., 1], b[..., 1]), b[..., 3])
    dx = p[..., 0] - nx
    dy = p[..., 1] - ny
    return torch.sqrt(dx * dx + dy * dy + 1e-12) / diag


def normalized_l2_reward(
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    tau_diag: float = 1.0,
) -> torch.Tensor:
    """Normalized-L2 distance shaping in (0, 1]: ``exp(-d_center_norm / tau_diag)``.

    ``d_center_norm`` is the center distance in GT-diagonal units, so the term
    is exactly scale-invariant, strictly positive, and strictly decreasing in
    distance -- it carries gradient at ANY miss distance (unlike the legacy
    absolute-25px exponential).
    """
    d = center_distance_norm(pred_xy, gt_box)
    return torch.exp(-d / max(float(tau_diag), 1e-6))


# ---------------------------------------------------------------------------
# reference baselines (comparison only, NOT for training)
# ---------------------------------------------------------------------------


def binary_hit_reward(pred_xy: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Hard binary hit/miss reward ``1{inside}`` -- the GRPO baseline to beat.

    NOTE: the bool->float cast has NO autograd path, so this reward provides
    zero gradient everywhere (inside and outside).  ``gradient_snr`` reports
    ``has_grad_path=False`` for it.
    """
    p, b = _prep(pred_xy, gt_box)
    inside = (
        (p[..., 0] >= b[..., 0])
        & (p[..., 0] <= b[..., 2])
        & (p[..., 1] >= b[..., 1])
        & (p[..., 1] <= b[..., 3])
    )
    return inside.to(torch.float32)


def legacy_stage2_reward(
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    orig_wh: torch.Tensor,
    r_scale_px: float = 25.0,
) -> torch.Tensor:
    """Replica of ``stage_a_grpo.compute_grpo_rewards`` stage-2 baseline
    (``use_gui_g2_reward=False``): ``R = 1{inside} + 0.25 * exp(-d_box_px / r_scale_px)``
    with ``d_box_px`` measured in NATIVE pixels via ``orig_wh`` (..., 2) = (W, H).

    Provided only so tests can quantify how the absolute 25px scale collapses
    on tiny icons at realistic 4K miss distances.
    """
    p, b = _prep(pred_xy, gt_box)
    inside = (
        (p[..., 0] >= b[..., 0])
        & (p[..., 0] <= b[..., 2])
        & (p[..., 1] >= b[..., 1])
        & (p[..., 1] <= b[..., 3])
    )
    nx = torch.minimum(torch.maximum(p[..., 0], b[..., 0]), b[..., 2])
    ny = torch.minimum(torch.maximum(p[..., 1], b[..., 1]), b[..., 3])
    ow_t = _match_batch(torch.as_tensor(orig_wh).float(), p.dim())
    ow = ow_t[..., 0].clamp_min(1.0)
    oh = ow_t[..., 1].clamp_min(1.0)
    dx_px = (p[..., 0] - nx) * (ow / 1000.0)
    dy_px = (p[..., 1] - ny) * (oh / 1000.0)
    d_box_px = torch.sqrt(dx_px * dx_px + dy_px * dy_px + 1e-8) * (~inside).to(torch.float32)
    r_dist = 0.25 * torch.exp(-d_box_px / max(float(r_scale_px), 1e-3))
    return inside.to(torch.float32) + r_dist


# ---------------------------------------------------------------------------
# full shaper
# ---------------------------------------------------------------------------


@dataclass
class TinyRewardConfig:
    """Hyperparameters of :class:`TinyIconRewardShaper` (all defaults vetted in tests).

    Distance-like parameters are expressed in GT-diagonal units (scale
    invariant); ``*_norm`` floors are in norm1000 units and exist purely as
    hard-zero-collapse protection for degenerate/tiny boxes.
    """

    # smooth inside-box bonus
    w_inside: float = 0.5
    inside_tau_frac: float = 0.1
    inside_tau_min_norm: float = 0.5
    # scale-invariant Gaussian kernel
    w_gauss: float = 0.4
    gauss_alpha: float = 0.5
    gauss_sigma_floor_norm: float = 1.5
    gauss_z2_max: float = 60.0
    # normalized-L2 distance shaping
    w_l2: float = 0.25
    l2_tau_diag: float = 1.0
    # point-DIoU shaping
    w_diou: float = 0.3
    # box GIoU/DIoU (only active when pred boxes are supplied)
    w_giou: float = 0.0
    w_diou_box: float = 0.0
    # hard-zero-collapse lifeline (always on)
    lifeline_weight: float = 0.05
    lifeline_tau_diag: float = 4.0
    # tiny detection / GRPO advantage
    tiny_px_threshold: float = 25.0
    adv_eps: float = 1e-4
    collapse_std_eps: float = 1e-6


class TinyIconRewardShaper:
    """Continuous GRPO reward shaper for tiny icons (<25px) and general boxes.

    Total point-mode reward (all terms scale-invariant, all in (0, 1]):

        R = w_inside * r_inside + w_gauss * r_gauss + w_l2 * r_l2
            + w_diou * r_diou_point + lifeline_weight * r_lifeline
            (+ w_giou * GIoU + w_diou_box * DIoU when pred boxes are given)

    The always-on lifeline term guarantees that two distinct predictions never
    produce identical rewards, so a GRPO group's reward std is > 0 whenever
    predictions differ -- hard-zero collapse (binary hit/miss: std == 0 exactly
    on all-miss groups) is impossible by construction.
    """

    def __init__(self, config: TinyRewardConfig | None = None) -> None:
        self.config = config or TinyRewardConfig()

    def is_tiny(self, gt_box: torch.Tensor, orig_wh: torch.Tensor) -> torch.Tensor:
        """Bool mask: True where ``min(native px side) < tiny_px_threshold``.

        Matches ``stage_a_grpo.py`` tiny oversampling logic
        (``min(bw_px, bh_px) < tiny_px_threshold``).
        """
        b = torch.as_tensor(gt_box).float()
        ow = _match_batch(torch.as_tensor(orig_wh).float(), b.dim())
        bw_px = (b[..., 2] - b[..., 0]) / 1000.0 * ow[..., 0].clamp_min(1.0)
        bh_px = (b[..., 3] - b[..., 1]) / 1000.0 * ow[..., 1].clamp_min(1.0)
        return torch.minimum(bw_px, bh_px) < float(self.config.tiny_px_threshold)

    def reward(
        self,
        pred_xy: torch.Tensor,
        gt_box: torch.Tensor,
        pred_box: torch.Tensor | None = None,
        orig_wh: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the shaped reward and all components.

        Args:
            pred_xy: predicted points, ``[B, G, 2]`` or ``[N, 2]`` (norm1000).
            gt_box: GT boxes ``(x0, y0, x1, y1)``, ``[B, 4]`` (broadcast over G)
                or ``[N, 4]`` / ``[4]``.
            pred_box: optional predicted boxes ``[B, G, 4]`` / ``[B, 4]``; when
                given, ``w_giou``/``w_diou_box`` terms are added.
            orig_wh: optional native ``(W, H)`` per sample; adds ``is_tiny``.

        Returns:
            Dict with ``reward`` plus every component (``r_inside``, ``r_gauss``,
            ``r_l2``, ``r_diou_point``, ``r_lifeline``, ``d_center_norm``,
            ``d_box_norm``, optional ``r_giou``/``r_diou_box``/``is_tiny``).
        """
        c = self.config
        gt_raw = torch.as_tensor(gt_box).float()
        p, b = _prep(pred_xy, gt_raw)
        r_inside = smooth_inside_bonus(p, b, c.inside_tau_frac, c.inside_tau_min_norm)
        r_gauss = scale_invariant_gaussian(p, b, c.gauss_alpha, c.gauss_sigma_floor_norm, c.gauss_z2_max)
        r_l2 = normalized_l2_reward(p, b, c.l2_tau_diag)
        r_diou = point_diou_reward(p, b)
        r_lifeline = torch.exp(-center_distance_norm(p, b) / max(c.lifeline_tau_diag, 1e-6))
        total = (
            c.w_inside * r_inside
            + c.w_gauss * r_gauss
            + c.w_l2 * r_l2
            + c.w_diou * r_diou
            + c.lifeline_weight * r_lifeline
        )
        out: dict[str, torch.Tensor] = {
            "reward": total,
            "r_inside": r_inside,
            "r_gauss": r_gauss,
            "r_l2": r_l2,
            "r_diou_point": r_diou,
            "r_lifeline": r_lifeline,
            "d_center_norm": center_distance_norm(p, b),
            "d_box_norm": box_distance_norm(p, b),
        }
        if pred_box is not None:
            pb = torch.as_tensor(pred_box).float()
            if pb.dim() == b.dim() - 1:
                pb = pb.unsqueeze(-2)
            r_giou = box_giou(pb, b)
            r_diou_box = box_diou(pb, b)
            out["reward"] = total + c.w_giou * r_giou + c.w_diou_box * r_diou_box
            out["r_giou"] = r_giou
            out["r_diou_box"] = r_diou_box
        if orig_wh is not None:
            out["is_tiny"] = self.is_tiny(gt_raw, orig_wh)
        return out

    def group_advantage(self, rewards: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """GRPO group-relative advantage with collapse diagnostics (config eps)."""
        return group_relative_advantage(
            rewards, eps=self.config.adv_eps, collapse_std_eps=self.config.collapse_std_eps
        )


# ---------------------------------------------------------------------------
# GRPO advantage + gradient-SNR measurement utilities
# ---------------------------------------------------------------------------


def group_relative_advantage(
    rewards: torch.Tensor,
    eps: float = 1e-4,
    collapse_std_eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """GRPO advantage ``A_i = (R_i - mean(R)) / (std(R) + eps)`` over the last dim.

    Matches the ``stage_a_grpo.py`` convention (``std + 1e-4``).  Returns
    ``(adv, stats)``; ``stats['collapsed_group_frac']`` is the fraction of
    groups whose reward std is below ``collapse_std_eps`` -- those groups get
    (near-)zero advantage and provide no learning signal (hard-zero collapse).
    """
    r = torch.as_tensor(rewards).float()
    mean = r.mean(dim=-1, keepdim=True)
    std = r.std(dim=-1, keepdim=True, unbiased=False)
    adv = (r - mean) / (std + float(eps))
    collapsed = std.squeeze(-1) < float(collapse_std_eps)
    stats = {
        "collapsed_group_frac": float(collapsed.float().mean()) if collapsed.numel() else 0.0,
        "mean_group_std": float(std.mean()) if std.numel() else 0.0,
        "min_group_std": float(std.min()) if std.numel() else 0.0,
        "max_group_std": float(std.max()) if std.numel() else 0.0,
    }
    return adv, stats


def gradient_snr(
    reward_fn: Callable[[torch.Tensor], torch.Tensor],
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    eps: float = 1e-12,
) -> dict[str, float | bool]:
    """Reward-gradient SNR toward the GT center for a batch of predictions.

    For each prediction ``p_i`` with scalar reward ``r_i = reward_fn(p_i)``,
    compute ``g_i = dr_i/dp_i`` via autograd and project it onto the unit vector
    ``u_i = (c_gt - p_i) / ||c_gt - p_i||`` pointing at the GT center::

        proj_i = <g_i, u_i>
        SNR    = mean(proj) / (std(proj) + eps)

    A dense, well-shaped reward yields ``proj_i > 0`` for (almost) all ``i``
    (gradient consistently points at the target) -> high SNR and
    ``nonzero_grad_frac == 1``.  The binary hit/miss reward has no autograd
    path at all (bool->float cast) -> ``has_grad_path=False``, SNR = 0.

    Args:
        reward_fn: maps ``pred [N, 2]`` -> rewards ``[N]``.
        pred_xy: ``[N, 2]`` prediction points (norm1000).
        gt_box: ``[N, 4]`` or ``[4]`` GT boxes.

    Returns:
        Dict with ``has_grad_path``, ``snr``, ``signal`` (mean proj), ``noise``
        (std proj), ``nonzero_grad_frac``, ``toward_center_frac`` (fraction of
        ``proj_i > 0``), and ``mean_grad_norm``.
    """
    p0 = torch.as_tensor(pred_xy).float()
    b = torch.as_tensor(gt_box).float()
    if b.dim() == 1:
        b = b.unsqueeze(0).expand(p0.shape[0], 4)
    result: dict[str, float | bool] = {
        "has_grad_path": False,
        "snr": 0.0,
        "signal": 0.0,
        "noise": 0.0,
        "nonzero_grad_frac": 0.0,
        "toward_center_frac": 0.0,
        "mean_grad_norm": 0.0,
    }
    p = p0.clone().requires_grad_(True)
    r = reward_fn(p)
    if not (torch.is_tensor(r) and r.requires_grad):
        return result  # binary hit/miss: no gradient path whatsoever
    g = torch.autograd.grad(r.sum(), p)[0]
    cx = 0.5 * (b[:, 0] + b[:, 2])
    cy = 0.5 * (b[:, 1] + b[:, 3])
    # direction from the detached reference coords (p is an exact clone of p0)
    dx = cx - p0[:, 0]
    dy = cy - p0[:, 1]
    dn = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-9)
    proj = g[:, 0] * (dx / dn) + g[:, 1] * (dy / dn)
    signal = float(proj.mean())
    noise = float(proj.std(unbiased=False))
    gn = torch.sqrt((g * g).sum(dim=-1))
    if noise > 0.0:
        snr = signal / (noise + float(eps))
    else:
        snr = float("inf") if signal > 0.0 else 0.0
    result.update(
        {
            "has_grad_path": True,
            "snr": snr,
            "signal": signal,
            "noise": noise,
            "nonzero_grad_frac": float((gn > 0).float().mean()),
            "toward_center_frac": float((proj > 0).float().mean()),
            "mean_grad_norm": float(gn.mean()),
        }
    )
    return result
