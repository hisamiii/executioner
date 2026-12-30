"""Entropy-gated selective Q4/Q5 Top-2 peak crop verification for v12 Stage A.

Implements Pillar 5 of ``docs/V12_60PLUS_BLUEPRINT.md`` & Rank 3/4 of
``docs/EXEC_PRO_FORENSICS.md`` (100% zero GT peeking at inference):
  1. **Standard / FHD (< 2000 px):** single pass at ``M=1008`` (0 extra crops),
     keeping ``ScreenSpot-v2`` fast at ~15 ms.
  2. **Confident 2K/4K (Q1-Q3):** ``H_norm <= 0.45`` (and calibrated ``p_hit >= 0.40``
     if provided) -> single ``0.35x`` crop around Peak #1 (~30 ms).
  3. **Ambiguous 2K/4K (Q4/Q5):** ``H_norm > 0.45`` (or ``p_hit < 0.40``) AND
     second NMS peak (Chebyshev radius ``r=2``) satisfies ``conf2 / conf1 >= 0.45``
     -> batch Top-2 ``0.35x`` peak crop verification (~44 ms), selecting the winner
     by ``present_logit + 0.5 * log(peak_conf)``.
  4. **Ultrawide 32:9 geometry guard (``W/H > 2.1``):** replaces squashed proportional
     ``0.35*W x 0.35*H`` windows with aspect-matched ``16:9`` zoom crops so dead
     letterbox padding does not erase vertical resolution on CAD/ultrawide screens.
  5. **Agreement-gated GroundCascade fine snap:** triggers a final cheap ``M=208``
     1:1 native snap only when ``L2_norm1000(p_pass1, p_pass2) > tau_res``
     (``16.6`` for ``< 4 MP``, ``14.3`` for ``>= 4 MP``).

Zero learned parameters, pure NumPy + PyTorch (optional PIL crop helper), deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

__all__ = [
    "Top2ZoomConfig",
    "PeakCandidate",
    "CropBox",
    "Top2ZoomDecision",
    "CropVerificationCandidate",
    "Top2VerificationResult",
    "compute_normalized_entropy",
    "extract_nms_peaks",
    "compute_zoom_crop_box",
    "compute_2x_pass2_crop_box",
    "plan_ultrawide_two_pane_crops",
    "SelectiveTop2ZoomRouter",
    "summarize_trigger_rates",
]

_EPS = 1e-12


@dataclass(frozen=True)
class Top2ZoomConfig:
    """Configuration for :class:`SelectiveTop2ZoomRouter` (Blueprint Section 3.5)."""

    grid_h: int = 24
    grid_w: int = 42
    high_res_min_dim: int = 2000
    entropy_thresh: float = 0.45
    p_hit_thresh: float = 0.40
    peak2_rel_conf_thresh: float = 0.45
    nms_radius: int = 2
    crop_scale: float = 0.35
    min_crop_w: int = 512
    min_crop_h: int = 416
    ultrawide_ar_thresh: float = 2.1
    ultrawide_target_ar: float = 16.0 / 9.0
    score_conf_weight: float = 0.5
    ground_cascade_tau_lt4mp: float = 16.6
    ground_cascade_tau_ge4mp: float = 14.3
    four_mp_pixels: int = 4_000_000
    patch_stride_px: int = 32
    unproject_letterbox: bool = True


@dataclass(frozen=True)
class PeakCandidate:
    """One NMS-extracted peak on the Stage-1 pointer grid."""

    patch_idx: int
    gy: int
    gx: int
    x_norm1000: float
    y_norm1000: float
    conf: float


@dataclass(frozen=True)
class CropBox:
    """Exact integer-pixel crop rectangle on an original screenshot with invertible mapping."""

    x0: int
    y0: int
    x1: int
    y1: int
    orig_w: int
    orig_h: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def crop_norm1000_to_orig_norm1000(self, cx_norm: float, cy_norm: float) -> tuple[float, float]:
        """Map ``[0, 1000]`` coordinates inside this crop back to full-screen ``[0, 1000]``."""
        ox_px = float(self.x0) + (float(cx_norm) / 1000.0) * float(self.width)
        oy_px = float(self.y0) + (float(cy_norm) / 1000.0) * float(self.height)
        ox_n = max(0.0, min(1000.0, (ox_px / float(self.orig_w)) * 1000.0))
        oy_n = max(0.0, min(1000.0, (oy_px / float(self.orig_h)) * 1000.0))
        return (ox_n, oy_n)

    def orig_norm1000_to_crop_norm1000(self, ox_norm: float, oy_norm: float) -> tuple[float, float]:
        """Exact inverse: map full-screen ``[0, 1000]`` coords into this crop's ``[0, 1000]``."""
        ox_px = (float(ox_norm) / 1000.0) * float(self.orig_w)
        oy_px = (float(oy_norm) / 1000.0) * float(self.orig_h)
        cx_n = ((ox_px - float(self.x0)) / max(float(self.width), 1.0)) * 1000.0
        cy_n = ((oy_px - float(self.y0)) / max(float(self.height), 1.0)) * 1000.0
        return (cx_n, cy_n)

    def crop_image(self, image: Image.Image) -> Image.Image:
        return image.crop((self.x0, self.y0, self.x1, self.y1))


@dataclass(frozen=True)
class Top2ZoomDecision:
    """Routing decision for one Stage-1 screenshot (zero GT peeking)."""

    regime: str  # "single_pass_fhd" | "single_crop_q1_q3" | "single_crop_unimodal" | "top2_verify_q4_q5"
    num_crops: int
    entropy_norm: float
    p_hit: float | None
    peaks: tuple[PeakCandidate, ...]
    crop_boxes: tuple[CropBox, ...]
    triggered_top2: bool
    peak2_rel_conf: float
    reason: str


@dataclass(frozen=True)
class CropVerificationCandidate:
    """Output of running Pass-2 on one peak crop."""

    peak: PeakCandidate
    crop_box: CropBox
    pred_crop_norm1000: tuple[float, float]
    present_logit: float
    crop_peak_conf: float | None = None


@dataclass(frozen=True)
class Top2VerificationResult:
    """Selected winner from 1- or 2-peak Pass-2 verification + GroundCascade fine-snap flag."""

    winner_idx: int
    winner_score: float
    candidate_scores: tuple[float, ...]
    pred_orig_norm1000: tuple[float, float]
    pass1_orig_norm1000: tuple[float, float]
    disagreement_norm1000: float
    escalate_fine_snap: bool


def _unproject_lb_norm1000_to_orig_norm1000(
    lx_norm1000: float,
    ly_norm1000: float,
    orig_w: int,
    orig_h: int,
    *,
    target_w: int,
    target_h: int,
    letterbox_tf: Any | None = None,
) -> tuple[float, float]:
    """Unproject letterbox norm1000 coordinates into original screen norm1000.

    Uses ``letterbox_tf`` if supplied, else computes the exact aspect-preserving
    letterbox geometry matching ``stage_a.geometry.letterbox_image_to_u8``.
    """
    if letterbox_tf is not None:
        tw = float(getattr(letterbox_tf, "target_w", target_w))
        th = float(getattr(letterbox_tf, "target_h", target_h))
        pad_x = float(getattr(letterbox_tf, "pad_left", getattr(letterbox_tf, "pad_x", 0.0)))
        pad_y = float(getattr(letterbox_tf, "pad_top", getattr(letterbox_tf, "pad_y", 0.0)))
        new_w = float(getattr(letterbox_tf, "resized_w", getattr(letterbox_tf, "new_w", tw)))
        new_h = float(getattr(letterbox_tf, "resized_h", getattr(letterbox_tf, "new_h", th)))
    else:
        ow, oh = max(int(orig_w), 1), max(int(orig_h), 1)
        tw, th = float(max(int(target_w), 1)), float(max(int(target_h), 1))
        scale = min(tw / float(ow), th / float(oh))
        new_w = float(max(1, int(round(ow * scale))))
        new_h = float(max(1, int(round(oh * scale))))
        pad_x = float((int(tw) - int(new_w)) // 2)
        pad_y = float((int(th) - int(new_h)) // 2)

    px_lb = (float(lx_norm1000) / 1000.0) * tw
    py_lb = (float(ly_norm1000) / 1000.0) * th
    ox_n = ((px_lb - pad_x) / max(new_w, 1.0)) * 1000.0
    oy_n = ((py_lb - pad_y) / max(new_h, 1.0)) * 1000.0
    return (max(0.0, min(1000.0, ox_n)), max(0.0, min(1000.0, oy_n)))


def _to_probs_2d(
    logits_or_probs: torch.Tensor | np.ndarray,
    grid_h: int,
    grid_w: int,
    *,
    from_logits: bool = True,
    patch_mask: torch.Tensor | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if isinstance(logits_or_probs, torch.Tensor):
        arr = logits_or_probs.detach().cpu().float().numpy()
    else:
        arr = np.asarray(logits_or_probs, dtype=np.float64)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != grid_h * grid_w:
            raise ValueError(f"expected {grid_h * grid_w} cells, got {arr.size}")
        arr = arr.reshape(grid_h, grid_w)
    elif arr.ndim == 2:
        if arr.shape != (grid_h, grid_w):
            raise ValueError(f"expected shape ({grid_h}, {grid_w}), got {arr.shape}")
    else:
        raise ValueError(f"expected 1D or 2D heatmap, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("heatmap contains NaN or Inf")

    mask_2d: np.ndarray | None = None
    if patch_mask is not None:
        m_arr = (
            patch_mask.detach().cpu().numpy()
            if isinstance(patch_mask, torch.Tensor)
            else np.asarray(patch_mask)
        )
        m_bool = np.asarray(m_arr, dtype=bool)
        if m_bool.ndim == 1 and m_bool.size == grid_h * grid_w:
            m_bool = m_bool.reshape(grid_h, grid_w)
        elif m_bool.shape != (grid_h, grid_w):
            raise ValueError(f"patch_mask shape {m_bool.shape} != ({grid_h}, {grid_w})")
        if np.any(m_bool):
            mask_2d = m_bool

    if from_logits:
        if mask_2d is not None:
            valid_vals = arr[mask_2d]
            z = arr - float(valid_vals.max())
            e = np.where(mask_2d, np.exp(np.clip(z, -700.0, 0.0)), 0.0)
            return e / max(float(e.sum()), _EPS), mask_2d
        z = arr - float(arr.max())
        e = np.exp(z)
        return e / max(float(e.sum()), _EPS), None
    p = np.clip(arr, 0.0, None)
    if mask_2d is not None:
        p = np.where(mask_2d, p, 0.0)
    s = float(p.sum())
    if s <= 0.0:
        if mask_2d is not None:
            n_val = max(int(mask_2d.sum()), 1)
            return np.where(mask_2d, 1.0 / float(n_val), 0.0), mask_2d
        return np.full((grid_h, grid_w), 1.0 / float(grid_h * grid_w), dtype=np.float64), None
    return p / s, mask_2d


def compute_normalized_entropy(
    logits_or_probs: torch.Tensor | np.ndarray,
    *,
    from_logits: bool = True,
) -> torch.Tensor:
    """Vectorized normalized Shannon entropy ``H(p) / log(P)`` in ``[0, 1]``.

    Accepts ``[P]``, ``[H, W]``, ``[B, P]``, or ``[B, H, W]`` arrays/tensors.
    Returns scalar tensor for unbatched 1D input or ``[B]`` for batched input.
    """
    t = (
        logits_or_probs.detach().to(torch.float64)
        if isinstance(logits_or_probs, torch.Tensor)
        else torch.as_tensor(np.asarray(logits_or_probs, dtype=np.float64))
    )
    squeeze = False
    if t.ndim == 1:
        flat = t.unsqueeze(0)
        squeeze = True
    elif t.ndim == 2:
        flat = t
    elif t.ndim == 3:
        flat = t.reshape(t.shape[0], -1)
    else:
        raise ValueError(f"expected 1D/2D/3D tensor, got shape {tuple(t.shape)}")

    if from_logits:
        log_p = flat - torch.logsumexp(flat, dim=-1, keepdim=True)
        p = torch.exp(log_p)
    else:
        p = flat.clamp_min(0.0)
        s = p.sum(dim=-1, keepdim=True)
        uni = torch.full_like(p, 1.0 / float(flat.shape[-1]))
        p = torch.where(s > 0.0, p / s.clamp_min(_EPS), uni)
        log_p = torch.log(p.clamp_min(_EPS))

    n = max(int(flat.shape[-1]), 2)
    h = (-(p * log_p).sum(dim=-1) / math.log(float(n))).clamp(0.0, 1.0)
    return h.squeeze(0) if squeeze else h


def extract_nms_peaks(
    probs_2d: np.ndarray,
    *,
    max_peaks: int = 2,
    nms_radius: int = 2,
) -> tuple[PeakCandidate, ...]:
    """Extract up to ``max_peaks`` peaks with Chebyshev radius ``r = nms_radius`` suppression."""
    grid_h, grid_w = probs_2d.shape
    work = np.array(probs_2d, dtype=np.float64, copy=True)
    r = max(0, int(nms_radius))
    peaks: list[PeakCandidate] = []
    for _ in range(max(1, int(max_peaks))):
        flat_idx = int(np.argmax(work))
        val = float(work.flat[flat_idx])
        if val <= 0.0:
            break
        gy, gx = divmod(flat_idx, grid_w)
        x_norm = ((float(gx) + 0.5) / float(grid_w)) * 1000.0
        y_norm = ((float(gy) + 0.5) / float(grid_h)) * 1000.0
        peaks.append(
            PeakCandidate(
                patch_idx=flat_idx,
                gy=gy,
                gx=gx,
                x_norm1000=x_norm,
                y_norm1000=y_norm,
                conf=val,
            )
        )
        y0 = max(0, gy - r)
        y1 = min(grid_h, gy + r + 1)
        x0 = max(0, gx - r)
        x1 = min(grid_w, gx + r + 1)
        work[y0:y1, x0:x1] = -1.0
    return tuple(peaks)


def compute_zoom_crop_box(
    orig_w: int,
    orig_h: int,
    center_x_norm1000: float,
    center_y_norm1000: float,
    *,
    crop_scale: float = 0.35,
    min_crop_w: int = 512,
    min_crop_h: int = 416,
    ultrawide_ar_thresh: float = 2.1,
    ultrawide_target_ar: float = 16.0 / 9.0,
) -> CropBox:
    """Compute edge-clamped ``0.35x`` crop box (aspect-matched ``16:9`` on ultrawide screens)."""
    ow, oh = int(orig_w), int(orig_h)
    if ow <= 0 or oh <= 0:
        raise ValueError(f"invalid screen size ({ow}, {oh})")
    ar = float(ow) / float(oh)
    if ar > float(ultrawide_ar_thresh):
        # Ultrawide 32:9 fix (Forensics Rank 3): avoid letterbox-crushed 2.6:1 crops.
        ch = min(oh, max(int(min_crop_h), int(round(oh * max(crop_scale, 0.50)))))
        cw = min(ow, max(int(min_crop_w), int(round(ch * float(ultrawide_target_ar)))))
    else:
        cw = min(ow, max(int(min_crop_w), int(round(ow * float(crop_scale)))))
        ch = min(oh, max(int(min_crop_h), int(round(oh * float(crop_scale)))))

    cx_px = (float(center_x_norm1000) / 1000.0) * float(ow)
    cy_px = (float(center_y_norm1000) / 1000.0) * float(oh)
    x0 = int(round(cx_px - 0.5 * float(cw)))
    y0 = int(round(cy_px - 0.5 * float(ch)))
    x0 = max(0, min(ow - cw, x0))
    y0 = max(0, min(oh - ch, y0))
    return CropBox(x0=x0, y0=y0, x1=x0 + cw, y1=y0 + ch, orig_w=ow, orig_h=oh)


def compute_2x_pass2_crop_box(
    orig_w: int,
    orig_h: int,
    center_x_norm1000: float,
    center_y_norm1000: float,
    *,
    crop_w: int = 672,
    crop_h: int = 384,
) -> CropBox:
    """Compute Shift-clamped Pass-2 crop sized for 2x upscale to M=1008 (672x384 -> 1344x768).

    Replaces the flawed single-step 448x256 -> M=448 proposal (which collapsed real
    v10 Pro 4K capture ceiling by -13 to -25pp) with 2.25x larger FOV area while
    still rendering 24px icons at 48px (1.50 vision tokens).
    """
    ow, oh = int(orig_w), int(orig_h)
    if ow <= 0 or oh <= 0:
        raise ValueError(f"invalid screen size ({ow}, {oh})")
    cw = min(ow, max(64, int(crop_w)))
    ch = min(oh, max(64, int(crop_h)))
    cx_px = (float(center_x_norm1000) / 1000.0) * float(ow)
    cy_px = (float(center_y_norm1000) / 1000.0) * float(oh)
    x0 = max(0, min(ow - cw, int(round(cx_px - 0.5 * float(cw)))))
    y0 = max(0, min(oh - ch, int(round(cy_px - 0.5 * float(ch)))))
    return CropBox(x0=x0, y0=y0, x1=x0 + cw, y1=y0 + ch, orig_w=ow, orig_h=oh)


def plan_ultrawide_two_pane_crops(
    orig_w: int,
    orig_h: int,
    *,
    ultrawide_ar_thresh: float = 2.1,
    overlap_frac: float = 0.08,
) -> tuple[CropBox, ...]:
    """Split 32:9 ultrawide screens (W/H > 2.1) into 2 overlapping ~16:9 panes for Stage 1.

    Eliminates 50.8% dead letterbox padding on 3840x1080 and 5120x1440 CAD/Creative
    desktops while guaranteeing boundary targets are covered by the overlap band.
    """
    ow, oh = int(orig_w), int(orig_h)
    if ow <= 0 or oh <= 0:
        raise ValueError(f"invalid screen size ({ow}, {oh})")
    if float(ow) / float(oh) <= float(ultrawide_ar_thresh):
        return (CropBox(x0=0, y0=0, x1=ow, y1=oh, orig_w=ow, orig_h=oh),)
    ov = max(0.0, min(0.25, float(overlap_frac)))
    pane_w = min(ow, max(1, int(round(float(ow) * (0.5 + 0.5 * ov)))))
    left = CropBox(x0=0, y0=0, x1=pane_w, y1=oh, orig_w=ow, orig_h=oh)
    right = CropBox(x0=ow - pane_w, y0=0, x1=ow, y1=oh, orig_w=ow, orig_h=oh)
    return (left, right)


class SelectiveTop2ZoomRouter:
    """Zero-GT entropy-gated selective Q4/Q5 Top-2 peak crop verification router."""

    def __init__(self, cfg: Top2ZoomConfig | None = None) -> None:
        self.cfg = cfg or Top2ZoomConfig()

    def plan(
        self,
        logits_or_probs: torch.Tensor | np.ndarray,
        orig_w: int,
        orig_h: int,
        *,
        p_hit: float | None = None,
        from_logits: bool = True,
        letterbox_tf: Any | None = None,
        patch_mask: torch.Tensor | np.ndarray | None = None,
        unproject_letterbox: bool | None = None,
    ) -> Top2ZoomDecision:
        """Plan Pass-2 zoom crops (0, 1, or 2) from Stage-1 pointer logits/probs only."""
        c = self.cfg
        probs_2d, mask_2d = _to_probs_2d(
            logits_or_probs, c.grid_h, c.grid_w, from_logits=from_logits, patch_mask=patch_mask
        )
        if mask_2d is not None:
            valid_p = probs_2d[mask_2d]
            ent = float(compute_normalized_entropy(valid_p, from_logits=False).item())
        else:
            ent = float(compute_normalized_entropy(probs_2d.reshape(-1), from_logits=False).item())
        raw_peaks = extract_nms_peaks(probs_2d, max_peaks=2, nms_radius=c.nms_radius)
        do_unproj = c.unproject_letterbox if unproject_letterbox is None else bool(unproject_letterbox)
        if do_unproj and raw_peaks:
            tw = int(c.grid_w) * int(c.patch_stride_px)
            th = int(c.grid_h) * int(c.patch_stride_px)
            peaks = tuple(
                PeakCandidate(
                    patch_idx=pk.patch_idx,
                    gy=pk.gy,
                    gx=pk.gx,
                    x_norm1000=_unproject_lb_norm1000_to_orig_norm1000(
                        pk.x_norm1000, pk.y_norm1000, orig_w, orig_h, target_w=tw, target_h=th, letterbox_tf=letterbox_tf
                    )[0],
                    y_norm1000=_unproject_lb_norm1000_to_orig_norm1000(
                        pk.x_norm1000, pk.y_norm1000, orig_w, orig_h, target_w=tw, target_h=th, letterbox_tf=letterbox_tf
                    )[1],
                    conf=pk.conf,
                )
                for pk in raw_peaks
            )
        else:
            peaks = raw_peaks
        p2_rel = (peaks[1].conf / max(peaks[0].conf, _EPS)) if len(peaks) >= 2 else 0.0

        # Regime 1: Standard / FHD (< 2000 px) -> 1 pass fast!
        if max(int(orig_w), int(orig_h)) < int(c.high_res_min_dim):
            return Top2ZoomDecision(
                regime="single_pass_fhd",
                num_crops=0,
                entropy_norm=ent,
                p_hit=p_hit,
                peaks=peaks[:1],
                crop_boxes=(),
                triggered_top2=False,
                peak2_rel_conf=p2_rel,
                reason="below_high_res_min_dim",
            )

        crop1 = compute_zoom_crop_box(
            orig_w,
            orig_h,
            peaks[0].x_norm1000,
            peaks[0].y_norm1000,
            crop_scale=c.crop_scale,
            min_crop_w=c.min_crop_w,
            min_crop_h=c.min_crop_h,
            ultrawide_ar_thresh=c.ultrawide_ar_thresh,
            ultrawide_target_ar=c.ultrawide_target_ar,
        )

        # Check Q4/Q5 ambiguity gate: H_norm > 0.45 OR calibrated p_hit < 0.40.
        is_ambiguous = (ent > float(c.entropy_thresh)) or (
            p_hit is not None and float(p_hit) < float(c.p_hit_thresh)
        )
        if not is_ambiguous:
            return Top2ZoomDecision(
                regime="single_crop_q1_q3",
                num_crops=1,
                entropy_norm=ent,
                p_hit=p_hit,
                peaks=peaks[:1],
                crop_boxes=(crop1,),
                triggered_top2=False,
                peak2_rel_conf=p2_rel,
                reason="confident_q1_q3_single_crop",
            )

        # Ambiguous Q4/Q5: only launch 2nd crop if Peak #2 has meaningful relative mass.
        if len(peaks) >= 2 and p2_rel >= float(c.peak2_rel_conf_thresh):
            crop2 = compute_zoom_crop_box(
                orig_w,
                orig_h,
                peaks[1].x_norm1000,
                peaks[1].y_norm1000,
                crop_scale=c.crop_scale,
                min_crop_w=c.min_crop_w,
                min_crop_h=c.min_crop_h,
                ultrawide_ar_thresh=c.ultrawide_ar_thresh,
                ultrawide_target_ar=c.ultrawide_target_ar,
            )
            return Top2ZoomDecision(
                regime="top2_verify_q4_q5",
                num_crops=2,
                entropy_norm=ent,
                p_hit=p_hit,
                peaks=peaks[:2],
                crop_boxes=(crop1, crop2),
                triggered_top2=True,
                peak2_rel_conf=p2_rel,
                reason="ambiguous_multicluster_top2_verify",
            )

        return Top2ZoomDecision(
            regime="single_crop_unimodal",
            num_crops=1,
            entropy_norm=ent,
            p_hit=p_hit,
            peaks=peaks[:1],
            crop_boxes=(crop1,),
            triggered_top2=False,
            peak2_rel_conf=p2_rel,
            reason="ambiguous_but_peak2_below_rel_thresh",
        )

    def plan_batch(
        self,
        logits_or_probs: torch.Tensor | np.ndarray,
        orig_wh: Sequence[tuple[int, int]],
        *,
        p_hit: Sequence[float | None] | None = None,
        from_logits: bool = True,
        letterbox_tfs: Sequence[Any | None] | None = None,
        patch_masks: Sequence[torch.Tensor | np.ndarray | None] | None = None,
        unproject_letterbox: bool | None = None,
    ) -> list[Top2ZoomDecision]:
        """Plan Top-2 zoom routing over a batch of Stage-1 heatmaps."""
        b = len(orig_wh)
        decisions: list[Top2ZoomDecision] = []
        for i in range(b):
            w, h = int(orig_wh[i][0]), int(orig_wh[i][1])
            ph = None if p_hit is None else p_hit[i]
            lbt = None if letterbox_tfs is None else letterbox_tfs[i]
            pm = None if patch_masks is None else patch_masks[i]
            decisions.append(
                self.plan(
                    logits_or_probs[i],
                    w,
                    h,
                    p_hit=ph,
                    from_logits=from_logits,
                    letterbox_tf=lbt,
                    patch_mask=pm,
                    unproject_letterbox=unproject_letterbox,
                )
            )
        return decisions

    def score_candidate(self, cand: CropVerificationCandidate) -> float:
        """Calibrated verification score: ``present_logit + 0.5 * log(peak_conf)`` (NaN-safe)."""
        pl = float(cand.present_logit)
        conf_raw = cand.crop_peak_conf if cand.crop_peak_conf is not None else cand.peak.conf
        conf = float(conf_raw)
        if (not math.isfinite(pl)) or (not math.isfinite(conf)):
            return -1e9
        return pl + float(self.cfg.score_conf_weight) * math.log(max(conf, 1e-8))

    def should_escalate_fine_snap(
        self,
        pass1_orig_norm1000: tuple[float, float],
        pass2_orig_norm1000: tuple[float, float],
        orig_w: int,
        orig_h: int,
    ) -> tuple[bool, float]:
        """GroundCascade agreement gate: escalate to M=208 snap iff L2 > tau_res."""
        dist = math.hypot(
            float(pass1_orig_norm1000[0]) - float(pass2_orig_norm1000[0]),
            float(pass1_orig_norm1000[1]) - float(pass2_orig_norm1000[1]),
        )
        is_ge_4mp = (int(orig_w) * int(orig_h)) >= int(self.cfg.four_mp_pixels)
        tau = (
            float(self.cfg.ground_cascade_tau_ge4mp)
            if is_ge_4mp
            else float(self.cfg.ground_cascade_tau_lt4mp)
        )
        return (dist > tau), dist

    def select_winner(
        self,
        candidates: Sequence[CropVerificationCandidate],
        pass1_orig_norm1000: tuple[float, float] | None = None,
    ) -> Top2VerificationResult:
        """Select the best verified crop candidate and map its prediction to screen coords."""
        if not candidates:
            raise ValueError("candidates must be non-empty")
        scores = tuple(self.score_candidate(c) for c in candidates)
        winner_idx = int(np.argmax(scores))
        winner = candidates[winner_idx]
        pred_orig = winner.crop_box.crop_norm1000_to_orig_norm1000(
            winner.pred_crop_norm1000[0], winner.pred_crop_norm1000[1]
        )
        p1 = pass1_orig_norm1000 or (winner.peak.x_norm1000, winner.peak.y_norm1000)
        escalate, dist = self.should_escalate_fine_snap(
            p1, pred_orig, winner.crop_box.orig_w, winner.crop_box.orig_h
        )
        return Top2VerificationResult(
            winner_idx=winner_idx,
            winner_score=scores[winner_idx],
            candidate_scores=scores,
            pred_orig_norm1000=pred_orig,
            pass1_orig_norm1000=p1,
            disagreement_norm1000=dist,
            escalate_fine_snap=escalate,
        )


def summarize_trigger_rates(decisions: Sequence[Top2ZoomDecision]) -> dict[str, Any]:
    """Compute latency-proxy & regime trigger-rate summary over a batch of decisions."""
    n = len(decisions)
    if n == 0:
        return {
            "count": 0,
            "single_pass_rate": 0.0,
            "single_crop_rate": 0.0,
            "top2_trigger_rate": 0.0,
            "avg_pass2_crops": 0.0,
            "avg_total_passes": 0.0,
        }
    n_fhd = sum(1 for d in decisions if d.num_crops == 0)
    n_1c = sum(1 for d in decisions if d.num_crops == 1)
    n_2c = sum(1 for d in decisions if d.num_crops == 2)
    avg_crops = sum(d.num_crops for d in decisions) / float(n)
    return {
        "count": n,
        "single_pass_rate": n_fhd / float(n),
        "single_crop_rate": n_1c / float(n),
        "top2_trigger_rate": n_2c / float(n),
        "avg_pass2_crops": avg_crops,
        "avg_total_passes": 1.0 + avg_crops,
    }
