"""v12_17 tiny-icon shaper + GUI-G2 Gaussian point/coverage + v12_18 AEPO/KL module.

Implements Pillar 4 of ``docs/V12_60PLUS_BLUEPRINT.md`` cleanly in vectorized PyTorch:
  1. **v12_17 TinyIconRewardShaper:** scale-invariant smooth inside-box + Gaussian +
     normalized-L2 + point-DIoU + optional box GIoU/DIoU + always-on lifeline so
     all-miss tiny-icon (<25 px) groups never suffer hard-zero variance collapse.
  2. **GUI-G2 Gaussian point + Bhattacharyya coverage reward (arXiv:2507.15846):**
     exact closed-form 2D diagonal Gaussian point similarity and Bhattacharyya
     overlap coefficient ``BC(N_pred, N_gt) in (0, 1]``.
  3. **Unified v12 blended reward (fixes Blueprint F6 & F7):** works seamlessly on
     BOTH ``stage1_m1008`` and ``stage2``, routing tiny boxes (<25 px) to
     ``TinyIconRewardShaper`` and non-tiny boxes to ``GUI-G2`` without scale mixing,
     plus optional Stage-1 ``0.35x`` crop-capture bonus.
  4. **InfiGUI-G1 AEPO multi-answer efficiency reward (arXiv:2508.05731):**
     ``eta = U / C`` rewarding concise first-try hits over redundant multi-answer outputs.
  5. **Difficulty-filtered rollout gating (POINTS-GUI-G ``0 < pass_rate < 1`` +
     Blueprint learning band ``[0.05, 0.85]`` + near-miss ``d_box_px <= 350px`` rescue).**
  6. **v12_18 AEPO advantage normalization + asymmetric PPO clip + Schulman k3 KL +
     DynamicKLController (fixes F13 standalone without legacy flags).**

Pure PyTorch, float32, static-shape, CPU/CUDA/XLA-safe, zero host syncs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = [
    "TinyRewardConfig",
    "TinyIconRewardShaper",
    "AEPOConfig",
    "DynamicKLController",
    "box_iou",
    "box_giou",
    "box_diou",
    "point_diou_reward",
    "smooth_inside_bonus",
    "scale_invariant_gaussian",
    "normalized_l2_reward",
    "center_distance_norm",
    "box_distance_norm",
    "gui_g2_gaussian_point_reward",
    "gui_g2_bhattacharyya_coverage_reward",
    "gui_g2_combined_reward",
    "compute_v12_blended_reward",
    "aepo_multi_answer_efficiency_reward",
    "difficulty_filter_mask",
    "filter_rollout_groups_by_difficulty",
    "policy_entropy_norm",
    "aepo_normalize_advantages",
    "asymmetric_clip_surrogate",
    "k3_kl",
    "aepo_grpo_loss",
]

Number = Union[float, torch.Tensor]


# ---------------------------------------------------------------------------
# Shape & geometry helpers (norm1000 coordinates, boxes = [x0, y0, x1, y1])
# ---------------------------------------------------------------------------


def _prep(pred_xy: torch.Tensor, gt_box: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    p = torch.as_tensor(pred_xy).float()
    b = torch.as_tensor(gt_box).float()
    if p.dim() >= 3 and b.dim() == 2:
        b = b.unsqueeze(1)
    elif p.dim() == 2 and b.dim() == 1:
        b = b.unsqueeze(0)
    return p, b


def _match_batch(t: torch.Tensor, ref_dim: int) -> torch.Tensor:
    while t.dim() < ref_dim:
        t = t.unsqueeze(-2)
    return t


def _gt_geom(b: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    bw = (b[..., 2] - b[..., 0]).clamp_min(1e-3)
    bh = (b[..., 3] - b[..., 1]).clamp_min(1e-3)
    cx = 0.5 * (b[..., 0] + b[..., 2])
    cy = 0.5 * (b[..., 1] + b[..., 3])
    diag = torch.sqrt(bw * bw + bh * bh).clamp_min(1e-3)
    return cx, cy, bw, bh, diag


def _enclosing_area_and_diag2(
    pb: torch.Tensor, gb: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    ex0 = torch.minimum(pb[..., 0], gb[..., 0])
    ey0 = torch.minimum(pb[..., 1], gb[..., 1])
    ex1 = torch.maximum(pb[..., 2], gb[..., 2])
    ey1 = torch.maximum(pb[..., 3], gb[..., 3])
    cw = (ex1 - ex0).clamp_min(0.0)
    ch = (ey1 - ey0).clamp_min(0.0)
    return cw * ch, cw * cw + ch * ch


# ---------------------------------------------------------------------------
# v12_17 Tiny-icon continuous scale-invariant reward shaper
# ---------------------------------------------------------------------------


def box_iou(pred_box: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Axis-aligned IoU in ``[0, 1]``."""
    pb = torch.as_tensor(pred_box).float()
    gb = torch.as_tensor(gt_box).float()
    ix0 = torch.maximum(pb[..., 0], gb[..., 0])
    iy0 = torch.maximum(pb[..., 1], gb[..., 1])
    ix1 = torch.minimum(pb[..., 2], gb[..., 2])
    iy1 = torch.minimum(pb[..., 3], gb[..., 3])
    inter = (ix1 - ix0).clamp_min(0.0) * (iy1 - iy0).clamp_min(0.0)
    area_p = (pb[..., 2] - pb[..., 0]).clamp_min(0.0) * (pb[..., 3] - pb[..., 1]).clamp_min(0.0)
    area_g = (gb[..., 2] - gb[..., 0]).clamp_min(0.0) * (gb[..., 3] - gb[..., 1]).clamp_min(0.0)
    return inter / (area_p + area_g - inter).clamp_min(1e-6)


def box_giou(pred_box: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Generalized IoU in ``[-1, 1]``."""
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
    """Distance IoU in ``[-1, 1]``."""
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
    """Scale-invariant point-DIoU reward in ``[0, 1]``: ``1 - rho^2 / c^2``."""
    p, b = _prep(pred_xy, gt_box)
    cx, cy, _, _, _ = _gt_geom(b)
    rho2 = (p[..., 0] - cx).square() + (p[..., 1] - cy).square()
    ex0 = torch.minimum(p[..., 0], b[..., 0])
    ey0 = torch.minimum(p[..., 1], b[..., 1])
    ex1 = torch.maximum(p[..., 0], b[..., 2])
    ey1 = torch.maximum(p[..., 1], b[..., 3])
    cw = (ex1 - ex0).clamp_min(1e-6)
    ch = (ey1 - ey0).clamp_min(1e-6)
    return (1.0 - rho2 / (cw * cw + ch * ch)).clamp(0.0, 1.0)


def smooth_inside_bonus(
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    tau_frac: float = 0.1,
    tau_min_norm: float = 0.5,
) -> torch.Tensor:
    """Differentiable per-axis sigmoid product inside-box bonus in ``(0, 1)``."""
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
    """Scale-invariant 2D Gaussian kernel reward in ``(0, 1]``."""
    p, b = _prep(pred_xy, gt_box)
    cx, cy, bw, bh, _ = _gt_geom(b)
    sx = float(alpha) * bw + float(sigma_floor_norm)
    sy = float(alpha) * bh + float(sigma_floor_norm)
    z2 = ((p[..., 0] - cx) / sx).square() + ((p[..., 1] - cy) / sy).square()
    return torch.exp(-0.5 * z2.clamp(max=float(z2_max)))


def center_distance_norm(pred_xy: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Euclidean center distance in GT-diagonal units."""
    p, b = _prep(pred_xy, gt_box)
    cx, cy, _, _, diag = _gt_geom(b)
    return torch.sqrt((p[..., 0] - cx).square() + (p[..., 1] - cy).square() + 1e-12) / diag


def box_distance_norm(pred_xy: torch.Tensor, gt_box: torch.Tensor) -> torch.Tensor:
    """Euclidean distance to nearest GT-box point in GT-diagonal units."""
    p, b = _prep(pred_xy, gt_box)
    _, _, _, _, diag = _gt_geom(b)
    nx = torch.minimum(torch.maximum(p[..., 0], b[..., 0]), b[..., 2])
    ny = torch.minimum(torch.maximum(p[..., 1], b[..., 1]), b[..., 3])
    return torch.sqrt((p[..., 0] - nx).square() + (p[..., 1] - ny).square() + 1e-12) / diag


def normalized_l2_reward(
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    tau_diag: float = 1.0,
) -> torch.Tensor:
    """Scale-invariant normalized-L2 exponential reward in ``(0, 1]``."""
    return torch.exp(-center_distance_norm(pred_xy, gt_box) / max(float(tau_diag), 1e-6))


@dataclass
class TinyRewardConfig:
    """Hyperparameters for :class:`TinyIconRewardShaper`."""

    w_inside: float = 0.5
    inside_tau_frac: float = 0.1
    inside_tau_min_norm: float = 0.5
    w_gauss: float = 0.4
    gauss_alpha: float = 0.5
    gauss_sigma_floor_norm: float = 1.5
    gauss_z2_max: float = 60.0
    w_l2: float = 0.25
    l2_tau_diag: float = 1.0
    w_diou: float = 0.3
    w_giou: float = 0.0
    w_diou_box: float = 0.0
    lifeline_weight: float = 0.05
    lifeline_tau_diag: float = 4.0
    tiny_px_threshold: float = 25.0
    adv_eps: float = 1e-4
    collapse_std_eps: float = 1e-6


class TinyIconRewardShaper:
    """Continuous scale-invariant GRPO reward shaper for tiny icons (<25 px)."""

    def __init__(self, config: Optional[TinyRewardConfig] = None) -> None:
        self.config = config or TinyRewardConfig()

    def is_tiny(self, gt_box: torch.Tensor, orig_wh: torch.Tensor) -> torch.Tensor:
        """Return bool mask where ``min(bw_px, bh_px) < tiny_px_threshold``."""
        b = torch.as_tensor(gt_box).float()
        ow = _match_batch(torch.as_tensor(orig_wh).float(), b.dim())
        bw_px = (b[..., 2] - b[..., 0]) / 1000.0 * ow[..., 0].clamp_min(1.0)
        bh_px = (b[..., 3] - b[..., 1]) / 1000.0 * ow[..., 1].clamp_min(1.0)
        return torch.minimum(bw_px, bh_px) < float(self.config.tiny_px_threshold)

    def reward(
        self,
        pred_xy: torch.Tensor,
        gt_box: torch.Tensor,
        pred_box: Optional[torch.Tensor] = None,
        orig_wh: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        c = self.config
        gt_raw = torch.as_tensor(gt_box).float()
        p, b = _prep(pred_xy, gt_raw)
        r_inside = smooth_inside_bonus(p, b, c.inside_tau_frac, c.inside_tau_min_norm)
        r_gauss = scale_invariant_gaussian(
            p, b, c.gauss_alpha, c.gauss_sigma_floor_norm, c.gauss_z2_max
        )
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
        out: Dict[str, torch.Tensor] = {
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

    def group_advantage(self, rewards: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Group-relative advantage with zero-variance collapse protection."""
        r = torch.as_tensor(rewards).float()
        mean = r.mean(dim=-1, keepdim=True)
        std = r.std(dim=-1, unbiased=False, keepdim=True)
        active = (std.squeeze(-1) > float(self.config.collapse_std_eps)).float()
        adv = ((r - mean) / (std + float(self.config.adv_eps))) * active.unsqueeze(-1)
        stats = {
            "active_frac": float(active.mean().item()),
            "mean_std": float(std.mean().item()),
            "mean_reward": float(r.mean().item()),
        }
        return adv.detach(), stats


# ---------------------------------------------------------------------------
# GUI-G2 Gaussian point + Bhattacharyya coverage reward (arXiv:2507.15846)
# ---------------------------------------------------------------------------


def gui_g2_gaussian_point_reward(
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    alpha: float = 0.5,
    min_sigma_norm: float = 15.0,
) -> torch.Tensor:
    """GUI-G2 Gaussian point reward ``exp(-0.5 * [((px-cx)/sx)^2 + ((py-cy)/sy)^2])``."""
    p, b = _prep(pred_xy, gt_box)
    cx, cy, bw, bh, _ = _gt_geom(b)
    sx = (float(alpha) * bw).clamp_min(float(min_sigma_norm))
    sy = (float(alpha) * bh).clamp_min(float(min_sigma_norm))
    z2 = ((p[..., 0] - cx) / sx).square() + ((p[..., 1] - cy) / sy).square()
    return torch.exp(-0.5 * z2.clamp(max=200.0))


def gui_g2_bhattacharyya_coverage_reward(
    pred_box: torch.Tensor,
    gt_box: torch.Tensor,
    alpha: float = 0.5,
    min_sigma_norm: float = 1.0,
) -> torch.Tensor:
    """Closed-form 2D diagonal Gaussian Bhattacharyya coverage coefficient in ``(0, 1]``.

    Models both ``pred_box`` and ``gt_box`` as axis-aligned 2D Gaussians with
    ``mu = box_center`` and ``sigma = max(alpha * box_wh, min_sigma_norm)``.
    The Bhattacharyya coefficient is:

        BC(N_p, N_g) = prod_{d in {x, y}} sqrt(2 * s_pd * s_gd / (s_pd^2 + s_gd^2))
                                        * exp(-0.25 * (mu_pd - mu_gd)^2 / (s_pd^2 + s_gd^2))

    Equals ``1.0`` iff ``pred_box == gt_box`` and stays smooth and strictly positive
    even for completely disjoint boxes.
    """
    pb = torch.as_tensor(pred_box).float()
    gb = torch.as_tensor(gt_box).float()
    if pb.dim() >= 3 and gb.dim() == 2:
        gb = gb.unsqueeze(1)
    elif pb.dim() == 2 and gb.dim() == 1:
        gb = gb.unsqueeze(0)

    pcx, pcy, pbw, pbh, _ = _gt_geom(pb)
    gcx, gcy, gbw, gbh, _ = _gt_geom(gb)
    spx = (float(alpha) * pbw).clamp_min(float(min_sigma_norm))
    spy = (float(alpha) * pbh).clamp_min(float(min_sigma_norm))
    sgx = (float(alpha) * gbw).clamp_min(float(min_sigma_norm))
    sgy = (float(alpha) * gbh).clamp_min(float(min_sigma_norm))

    vx_sum = spx * spx + sgx * sgx
    vy_sum = spy * spy + sgy * sgy
    coeff_x = torch.sqrt((2.0 * spx * sgx / vx_sum).clamp(1e-12, 1.0))
    coeff_y = torch.sqrt((2.0 * spy * sgy / vy_sum).clamp(1e-12, 1.0))
    exp_x = torch.exp((-0.25 * (pcx - gcx).square() / vx_sum).clamp(min=-80.0))
    exp_y = torch.exp((-0.25 * (pcy - gcy).square() / vy_sum).clamp(min=-80.0))
    return (coeff_x * coeff_y * exp_x * exp_y).clamp(0.0, 1.0)


def gui_g2_combined_reward(
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    pred_box: Optional[torch.Tensor] = None,
    *,
    alpha: float = 0.5,
    nu: float = 1.0,
    gamma: float = 1.0,
    min_sigma_norm: float = 15.0,
    include_binary_hit: bool = True,
    hit_weight: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """GUI-G2 combined Gaussian point + optional Bhattacharyya coverage reward."""
    p, b = _prep(pred_xy, gt_box)
    r_point = gui_g2_gaussian_point_reward(p, b, alpha=alpha, min_sigma_norm=min_sigma_norm)
    inside = (
        (p[..., 0] >= b[..., 0])
        & (p[..., 0] <= b[..., 2])
        & (p[..., 1] >= b[..., 1])
        & (p[..., 1] <= b[..., 3])
    ).to(torch.float32)

    if pred_box is not None:
        r_cov = gui_g2_bhattacharyya_coverage_reward(
            pred_box, b, alpha=alpha, min_sigma_norm=max(1.0, 0.1 * min_sigma_norm)
        )
        denom = max(float(nu) + float(gamma), 1e-6)
        r_dense = (float(nu) * r_point + float(gamma) * r_cov) / denom
    else:
        r_cov = torch.zeros_like(r_point)
        r_dense = r_point

    total = (float(hit_weight) * inside + (1.0 - float(hit_weight)) * r_dense) if include_binary_hit else r_dense
    return {
        "reward": total,
        "r_point": r_point,
        "r_coverage": r_cov,
        "r_hit": inside,
    }


def compute_v12_blended_reward(
    pred_xy: torch.Tensor,
    gt_box: torch.Tensor,
    orig_wh: torch.Tensor,
    *,
    stage: str = "stage1_m1008",
    pred_box: Optional[torch.Tensor] = None,
    tiny_shaper: Optional[TinyIconRewardShaper] = None,
    gui_g2_alpha: float = 0.5,
    crop_capture_scale: float = 0.35,
    stage1_crop_bonus_weight: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Unified v12 reward fixing Blueprint F6 (stage1+stage2) and F7 (is_tiny routing).

    Routes tiny targets (``min(bw_px, bh_px) < 25px``) to :class:`TinyIconRewardShaper`
    and non-tiny targets to :func:`gui_g2_combined_reward` so both regimes operate on
    well-scaled rewards without F7's 50/50 scale-mixing corruption. On Stage-1 presets,
    blends in the explicit ``0.35x`` crop-capture bonus (``0.5 * in_035_crop + 0.5 * r_dense``).
    """
    shaper = tiny_shaper or TinyIconRewardShaper()
    is_s1 = str(stage).startswith("stage1")
    min_sig = 45.0 if is_s1 else 15.0

    tiny_out = shaper.reward(pred_xy, gt_box, pred_box=pred_box, orig_wh=orig_wh)
    g2_out = gui_g2_combined_reward(
        pred_xy, gt_box, pred_box=pred_box, alpha=gui_g2_alpha, min_sigma_norm=min_sig
    )

    # Normalize tiny shaper to [0, 1] scale matching GUI-G2 before blending by is_tiny.
    c = shaper.config
    max_tiny_scale = max(c.w_inside + c.w_gauss + c.w_l2 + c.w_diou + c.lifeline_weight, 1e-6)
    r_tiny_norm = tiny_out["reward"] / max_tiny_scale
    r_g2 = g2_out["reward"]

    is_tiny = tiny_out["is_tiny"]  # [B] or [B, 1]
    while is_tiny.dim() < r_tiny_norm.dim():
        is_tiny = is_tiny.unsqueeze(-1)
    r_dense = torch.where(is_tiny, r_tiny_norm, r_g2)

    p, b = _prep(pred_xy, gt_box)
    cx, cy, _, _, _ = _gt_geom(b)
    half_crop_norm = 0.5 * float(crop_capture_scale) * 1000.0
    in_crop = (
        ((p[..., 0] - cx).abs() <= half_crop_norm)
        & ((p[..., 1] - cy).abs() <= half_crop_norm)
    ).to(torch.float32)

    if is_s1:
        w_crop = float(max(0.0, min(1.0, stage1_crop_bonus_weight)))
        total = w_crop * in_crop + (1.0 - w_crop) * r_dense
    else:
        total = r_dense

    return {
        "reward": total,
        "r_dense": r_dense,
        "r_tiny": r_tiny_norm,
        "r_gui_g2": r_g2,
        "r_hit": g2_out["r_hit"],
        "in_crop_035": in_crop,
        "is_tiny": tiny_out["is_tiny"],
    }


# ---------------------------------------------------------------------------
# InfiGUI-G1 AEPO multi-answer efficiency reward (arXiv:2508.05731)
# ---------------------------------------------------------------------------


def aepo_multi_answer_efficiency_reward(
    candidate_hits: torch.Tensor,
    valid_counts: Optional[torch.Tensor] = None,
    wrong_penalty: float = 0.0,
) -> torch.Tensor:
    """InfiGUI-G1 AEPO efficiency reward ``eta = U / C`` for multi-answer rollouts.

    Args:
        candidate_hits: ``[..., K]`` binary/float hit indicators for up to ``K``
            candidate answers emitted in one rollout.
        valid_counts: Optional ``[...]`` integer count ``C`` of answers emitted in
            each rollout (clamped to ``[1, K]``); defaults to ``K``.
        wrong_penalty: Optional penalty applied when ``U == 0`` (all answers miss).

    Returns:
        ``[...]`` efficiency rewards: ``1 / C`` if at least one emitted answer hits
        (so a single-answer hit scores ``1.0``, a 2-answer hit scores ``0.5``), and
        ``-wrong_penalty`` if all emitted answers miss.
    """
    hits = torch.as_tensor(candidate_hits).float()
    k = int(hits.shape[-1])
    if k <= 0:
        raise ValueError("candidate_hits must have last dim K >= 1")
    if valid_counts is None:
        counts = torch.full(hits.shape[:-1], float(k), device=hits.device, dtype=torch.float32)
        mask = torch.ones_like(hits, dtype=torch.bool)
    else:
        counts = torch.as_tensor(valid_counts, device=hits.device).float().clamp(1.0, float(k))
        arange_k = torch.arange(k, device=hits.device, dtype=torch.float32)
        mask = arange_k < counts.unsqueeze(-1)
    masked_hits = torch.where(mask, hits > 0.5, torch.zeros_like(mask))
    utility = masked_hits.any(dim=-1).to(torch.float32)
    eta = utility / counts
    if float(wrong_penalty) != 0.0:
        eta = torch.where(utility > 0.5, eta, -torch.full_like(eta, float(wrong_penalty)))
    return eta


# ---------------------------------------------------------------------------
# Difficulty-filtered rollout gating (POINTS-GUI-G 0 < pass_rate < 1)
# ---------------------------------------------------------------------------


def difficulty_filter_mask(
    pass_rates: torch.Tensor,
    *,
    min_pass_rate: float = 0.0,
    max_pass_rate: float = 1.0,
    strict_open_interval: bool = True,
    d_box_px: Optional[torch.Tensor] = None,
    rescue_max_dist_px: Optional[float] = None,
) -> torch.Tensor:
    """Return bool mask ``[B]`` keeping only informative rollout difficulty bands.

    - With defaults (``min=0.0, max=1.0, strict_open_interval=True``), implements
      POINTS-GUI-G's exact ``0 < pass_rate < 1`` filter (dropping both trivial
      all-hit ``pass_rate == 1`` and impossible all-miss ``pass_rate == 0`` groups).
    - With Blueprint Section 3.4 settings (``min=0.05, max=0.85, strict_open_interval=False,
      rescue_max_dist_px=350.0``), keeps ``0.05 <= pass_rate <= 0.85`` OR near-miss
      ``pass_rate == 0`` groups whose mean/min distance to the GT box is ``<= 350 px``.
    """
    pr = torch.as_tensor(pass_rates).float()
    if strict_open_interval:
        keep = (pr > float(min_pass_rate)) & (pr < float(max_pass_rate))
    else:
        keep = (pr >= float(min_pass_rate)) & (pr <= float(max_pass_rate))

    if d_box_px is not None and rescue_max_dist_px is not None:
        dist = torch.as_tensor(d_box_px, device=pr.device).float()
        near_miss_rescue = (pr == 0.0) & (dist <= float(rescue_max_dist_px))
        keep = keep | near_miss_rescue
    return keep


def filter_rollout_groups_by_difficulty(
    hits_bg: torch.Tensor,
    *,
    min_pass_rate: float = 0.0,
    max_pass_rate: float = 1.0,
    strict_open_interval: bool = True,
    d_box_px: Optional[torch.Tensor] = None,
    rescue_max_dist_px: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Compute per-group pass rates from ``[B, G]`` hits and return difficulty keep mask."""
    h = torch.as_tensor(hits_bg).float()
    if h.ndim != 2:
        raise ValueError(f"hits_bg must be [B, G], got {tuple(h.shape)}")
    pass_rates = (h > 0.5).float().mean(dim=-1)
    keep = difficulty_filter_mask(
        pass_rates,
        min_pass_rate=min_pass_rate,
        max_pass_rate=max_pass_rate,
        strict_open_interval=strict_open_interval,
        d_box_px=d_box_px,
        rescue_max_dist_px=rescue_max_dist_px,
    )
    n = max(int(pass_rates.numel()), 1)
    stats = {
        "keep_frac": float(keep.float().mean().item()),
        "all_miss_frac": float((pass_rates == 0.0).float().sum().item() / n),
        "all_hit_frac": float((pass_rates == 1.0).float().sum().item() / n),
        "mean_pass_rate": float(pass_rates.mean().item()),
    }
    return keep, pass_rates, stats


# ---------------------------------------------------------------------------
# v12_18 AEPO advantage normalization + asymmetric clip + dynamic KL
# ---------------------------------------------------------------------------


@dataclass
class AEPOConfig:
    """Hyperparameters for v12_18 AEPO advantage norm, asymmetric clip, and dynamic KL."""

    adv_eps: float = 1e-4
    zero_var_tol: float = 1e-6
    sanitize_rewards: bool = True
    target_entropy_frac: float = 0.20
    entropy_coef: float = 0.02
    max_entropy_coef: float = 0.08
    neg_adv_boost: float = 0.25
    entropy_weighted_clip: bool = True
    clip_eps_pos: float = 0.20
    clip_eps_neg: float = 0.30
    ratio_clamp: float = 10.0
    target_kl: float = 0.04
    init_beta_kl: float = 0.02
    min_beta_kl: float = 0.005
    max_beta_kl: float = 0.25
    kl_lr: float = 0.5
    kl_deadband: float = 0.25


def policy_entropy_norm(
    logits: torch.Tensor,
    tau: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(ent_norm [B] in [0, 1], ent_raw [B] in nats)``."""
    t = max(float(tau), 1e-4)
    log_p = F.log_softmax(logits.float() / t, dim=-1)
    p = log_p.exp()
    ent_raw = -(p * log_p).sum(dim=-1)
    max_ent = math.log(max(int(logits.shape[-1]), 2))
    return (ent_raw / max_ent).clamp(0.0, 1.0), ent_raw


def aepo_normalize_advantages(
    rewards: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    *,
    adv_eps: float = 1e-4,
    zero_var_tol: float = 1e-6,
    entropy_norm: Optional[torch.Tensor] = None,
    neg_adv_boost: float = 0.0,
    sanitize: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Scale-aware degenerate-safe AEPO group advantage normalization."""
    r = rewards.detach().float()
    if r.ndim != 2:
        raise ValueError(f"rewards must be [B, G], got shape {tuple(r.shape)}")
    b_sz = int(r.shape[0])
    rew_finite_row = torch.isfinite(r).all(dim=-1)
    if sanitize:
        r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        # Never propagate NaN/Inf into advantages: mask out non-finite rows cleanly!
        r = torch.where(torch.isfinite(r), r, torch.zeros_like(r))

    if valid_mask is not None:
        row_valid = (valid_mask.detach().float() > 0.0).to(torch.float32)
        if row_valid.shape != (b_sz,):
            raise ValueError(f"valid_mask must be [B]={b_sz}, got {tuple(row_valid.shape)}")
    else:
        row_valid = torch.ones(b_sz, device=r.device, dtype=torch.float32)

    if not sanitize:
        row_valid = row_valid * rew_finite_row.to(torch.float32)

    r_mean = r.mean(dim=-1, keepdim=True)
    r_std = (r - r_mean).square().mean(dim=-1, keepdim=True).sqrt()
    scale = r_mean.abs().clamp_min(1.0)
    degenerate = (r_std <= float(zero_var_tol) * scale).squeeze(-1)
    if not sanitize:
        degenerate = degenerate | (~rew_finite_row)
    active = (~degenerate).to(torch.float32) * row_valid

    adv = (r - r_mean) / (r_std + float(adv_eps))
    if entropy_norm is not None and float(neg_adv_boost) > 0.0:
        ent = entropy_norm.detach().float().clamp(0.0, 1.0)
        if ent.shape != (b_sz,):
            raise ValueError(f"entropy_norm must be [B]={b_sz}, got {tuple(ent.shape)}")
        neg_scale = 1.0 + float(neg_adv_boost) * (1.0 - ent)
        adv = torch.where(adv < 0.0, adv * neg_scale.unsqueeze(-1), adv)

    adv = adv - adv.mean(dim=-1, keepdim=True)
    adv = adv * active.unsqueeze(-1)

    with torch.no_grad():
        max_abs_center = (adv.mean(dim=-1).abs() * active).max()

    info: Dict[str, torch.Tensor] = {
        "group_mean": r_mean.squeeze(-1).detach(),
        "group_std": r_std.squeeze(-1).detach(),
        "degenerate_mask": degenerate.detach(),
        "active_mask": active.detach(),
        "max_abs_group_adv_mean": max_abs_center.detach(),
        "rewards_sanitized": r.detach(),
    }
    return adv.detach(), info


def asymmetric_clip_surrogate(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    eps_pos: Number = 0.20,
    eps_neg: Number = 0.30,
    ratio_clamp: float = 10.0,
    row_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Asymmetric PPO/GRPO clipped surrogate (wider ``eps_neg`` for ``A < 0``)."""
    new_lp = new_log_probs.float()
    old_lp = old_log_probs.detach().float()
    a = advantages.detach().float()
    if new_lp.shape != a.shape:
        raise ValueError(f"new_log_probs {tuple(new_lp.shape)} != advantages {tuple(a.shape)}")

    log_ratio = (new_lp - old_lp).clamp(-float(ratio_clamp), float(ratio_clamp))
    ratio = torch.exp(log_ratio)
    eps_p = torch.as_tensor(eps_pos, dtype=torch.float32, device=a.device).clamp_min(0.0)
    eps_n = torch.as_tensor(eps_neg, dtype=torch.float32, device=a.device).clamp_min(0.0)
    eps = torch.where(a >= 0.0, eps_p, eps_n)
    clipped = torch.maximum(torch.minimum(ratio, 1.0 + eps), 1.0 - eps)

    per = -torch.minimum(ratio * a, clipped * a)
    clip_hit = (clipped != ratio).to(torch.float32)

    per_row = per.mean(dim=-1)
    clip_row = clip_hit.mean(dim=-1)
    if row_mask is not None:
        m = row_mask.detach().float().clamp_min(0.0)
        denom = m.sum().clamp_min(1.0)
        loss = (per_row * m).sum() / denom
        clip_frac = (clip_row * m).sum() / denom
    else:
        loss = per_row.mean()
        clip_frac = clip_row.mean()
    return loss, {
        "clip_frac": clip_frac.detach(),
        "mean_ratio": ratio.mean().detach(),
        "max_ratio": ratio.max().detach(),
    }


def k3_kl(
    new_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    clamp: float = 10.0,
) -> torch.Tensor:
    """Non-negative Schulman k3 KL estimator ``exp(ref - new) - (ref - new) - 1``."""
    log_diff = (ref_log_probs.detach().float() - new_log_probs.float()).clamp(
        -float(clamp), float(clamp)
    )
    return torch.exp(log_diff) - log_diff - 1.0


class DynamicKLController:
    """Log-space proportional controller adapting ``beta_kl`` toward ``target_kl``."""

    def __init__(
        self,
        target_kl: float = 0.04,
        init_beta: float = 0.02,
        min_beta: float = 0.005,
        max_beta: float = 0.25,
        lr: float = 0.5,
        deadband: float = 0.25,
    ) -> None:
        if not (0.0 <= min_beta <= max_beta):
            raise ValueError("require 0 <= min_beta <= max_beta")
        self.target_kl = float(target_kl)
        self.min_beta = float(min_beta)
        self.max_beta = float(max_beta)
        self.lr = float(lr)
        self.deadband = float(deadband)
        self.beta = min(max(float(init_beta), self.min_beta), self.max_beta)
        self.history: list[float] = [self.beta]

    def update(self, observed_kl: float) -> float:
        kl = float(observed_kl)
        if not math.isfinite(kl):
            return self.beta
        err = (kl - self.target_kl) / max(self.target_kl, 1e-12)
        if abs(err) > self.deadband:
            gain = math.exp(max(min(self.lr * err, 50.0), -50.0))
            self.beta *= gain
        self.beta = min(max(self.beta, self.min_beta), self.max_beta)
        self.history.append(self.beta)
        return self.beta

    def state_dict(self) -> Dict[str, float]:
        return {
            "beta": self.beta,
            "target_kl": self.target_kl,
            "min_beta": self.min_beta,
            "max_beta": self.max_beta,
            "lr": self.lr,
            "deadband": self.deadband,
        }

    def load_state_dict(self, state: Dict[str, float]) -> None:
        self.beta = min(max(float(state["beta"]), self.min_beta), self.max_beta)
        self.history.append(self.beta)


def aepo_grpo_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    *,
    ref_log_probs: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    policy_logits: Optional[torch.Tensor] = None,
    policy_tau: float = 1.0,
    beta_kl: float = 0.0,
    cfg: Optional[AEPOConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Full standalone v12_18 AEPO GRPO loss (asymmetric clip + entropy bonus + k3 KL)."""
    c = cfg or AEPOConfig()
    new_lp = new_log_probs.float()
    old_lp = old_log_probs.detach().float()
    if new_lp.ndim != 2:
        raise ValueError(f"new_log_probs must be [B, G], got {tuple(new_lp.shape)}")
    b_sz = int(new_lp.shape[0])

    if valid_mask is not None:
        row_valid = (valid_mask.detach().float() > 0.0).to(torch.float32)
    else:
        row_valid = torch.ones(b_sz, device=new_lp.device, dtype=torch.float32)

    if policy_logits is not None:
        ent_norm, ent_raw = policy_entropy_norm(policy_logits, policy_tau)
    else:
        ent_norm, ent_raw = None, None

    adv, ainfo = aepo_normalize_advantages(
        rewards,
        valid_mask=row_valid,
        adv_eps=c.adv_eps,
        zero_var_tol=c.zero_var_tol,
        entropy_norm=ent_norm,
        neg_adv_boost=c.neg_adv_boost,
        sanitize=c.sanitize_rewards,
    )
    active_rows = ainfo["active_mask"]

    if c.entropy_weighted_clip and ent_norm is not None and float(c.neg_adv_boost) > 0.0:
        eps_neg: Number = (
            float(c.clip_eps_neg) * (1.0 + float(c.neg_adv_boost) * (1.0 - ent_norm.detach()))
        ).unsqueeze(-1)
    else:
        eps_neg = float(c.clip_eps_neg)

    pg_loss, cinfo = asymmetric_clip_surrogate(
        new_lp,
        old_lp,
        adv,
        eps_pos=float(c.clip_eps_pos),
        eps_neg=eps_neg,
        ratio_clamp=c.ratio_clamp,
        row_mask=active_rows,
    )

    if ent_raw is not None and float(c.entropy_coef) > 0.0:
        tgt = max(float(c.target_entropy_frac), 1e-4)
        deficit = F.relu(tgt - ent_norm.detach()) / tgt
        eff_coef = (float(c.entropy_coef) * (1.0 + 2.0 * deficit)).clamp(0.0, float(c.max_entropy_coef))
        ent_denom = row_valid.sum().clamp_min(1.0)
        ent_loss = (-(eff_coef * ent_raw) * row_valid).sum() / ent_denom
        ent_mean = ((ent_norm * row_valid).sum() / ent_denom).detach()
    else:
        ent_loss = new_lp.new_zeros(())
        ent_mean = new_lp.new_zeros(())

    if float(beta_kl) != 0.0:
        if ref_log_probs is None:
            raise ValueError("ref_log_probs must be provided when beta_kl != 0")
        kl_per = k3_kl(new_lp, ref_log_probs, clamp=c.ratio_clamp)
        kl_loss = (kl_per.mean(dim=-1) * row_valid).sum() / row_valid.sum().clamp_min(1.0)
    else:
        kl_loss = new_lp.new_zeros(())

    total = pg_loss + float(beta_kl) * kl_loss + ent_loss
    with torch.no_grad():
        valid_denom = row_valid.sum().clamp_min(1.0)
        metrics: Dict[str, torch.Tensor] = {
            "total": total.detach(),
            "pg_loss": pg_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "entropy_bonus": ent_loss.detach(),
            "entropy_norm_mean": ent_mean,
            "clip_frac": cinfo["clip_frac"],
            "mean_ratio": cinfo["mean_ratio"],
            "active_frac": (active_rows.sum() / valid_denom).detach(),
            "degenerate_frac": (
                (ainfo["degenerate_mask"].to(torch.float32) * row_valid).sum() / valid_denom
            ).detach(),
            "max_abs_group_adv_mean": ainfo["max_abs_group_adv_mean"],
            "mean_reward": (
                (ainfo["rewards_sanitized"].mean(dim=-1) * row_valid).sum() / valid_denom
            ).detach(),
            "beta_kl": new_lp.new_tensor(float(beta_kl)),
        }
    return total, metrics
