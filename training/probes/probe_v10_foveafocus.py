#!/usr/bin/env python3
"""Standalone $0 CU local 8060S (gfx1151) forensics + FoveaFocus (arXiv:2612.05094)
foveated density warp + GroundCascade (arXiv:2611.13177) agreement-gate probe
for Stage A v10_grpo.

Safety constraints enforced:
  - Eager ROCm only (--no-compile, no torch.compile, no inductor, no expandable_segments).
  - Read-only against training/results/stage_a_v10/, STATUS.md, and runtime/.
  - Writes strictly inside training/results/stage_a_v10_forensics/ (or --out-dir).
  - Zero GT peeking in all Pass-1, rigid 0.35x, FoveaFocus warp, and GroundCascade predictions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from eval_stage_a import (  # noqa: E402
    TINY_ICON_PX_THRESHOLD,
    bbox_min_dim_px,
    build_real_two_stage_predict_fns,
    point_in_bbox_norm1000,
)
from stage_a_data import (  # noqa: E402
    compute_mid_zoom_transform,
    extract_mid_zoom_pil,
    get_stage_a_v2_geometry,
    letterbox_image,
    letterbox_norm1000_to_orig_norm1000,
    mid_zoom_norm1000_to_orig_norm1000,
    normalize_screenspot_pro_row,
)

AREA_BUCKETS = [
    ("tiny_lt500", 0.0, 500.0),
    ("small_500_2000", 500.0, 2000.0),
    ("medium_2000_10000", 2000.0, 10000.0),
    ("large_gt10000", 10000.0, float("inf")),
]


# ---------------------------------------------------------------------------
# Invertible 1D/2D Separable Foveated Density Warp (FoveaFocus, arXiv:2612.05094)
# ---------------------------------------------------------------------------

def _erf_vec(z: np.ndarray) -> np.ndarray:
    """Fast pure-numpy / math.erf vectorized wrapper (no scipy dependency required)."""
    flat = np.asarray(z, dtype=np.float64)
    out = np.empty_like(flat)
    it = np.nditer([flat, out], flags=["external_loop"], op_flags=[["readonly"], ["writeonly"]])
    for x_chunk, y_chunk in it:
        y_chunk[...] = [math.erf(float(v)) for v in x_chunk]
    return out


@dataclass(frozen=True)
class AxisWarp1D:
    """Smooth, strictly monotone, analytically invertible 1D foveated density warp on [0, 1].

    Density:
        d(x) = 1.0 + alpha * sum_j w_j * exp(-0.5 * ((x - c_j) / sigma)^2)
    Forward map:
        F(x) = (int_0^x d(t) dt) / (int_0^1 d(t) dt)  in [0, 1], with F(0)=0, F(1)=1.
    Because d(x) >= 1.0 everywhere, F is strictly increasing and C^inf smooth, so F^{-1}(u)
    exists uniquely for all u in [0, 1] and is solved to < 1e-10 via Newton-Raphson
    with bracketed bisection safeguard.
    """

    centers: tuple[float, ...]
    weights: tuple[float, ...]
    alpha: float
    sigma: float
    _f0: float
    _denom: float

    @classmethod
    def build(
        cls,
        centers: list[float],
        weights: list[float],
        alpha: float = 8.0,
        sigma: float = 0.10,
    ) -> "AxisWarp1D":
        if not centers or len(centers) != len(weights):
            raise ValueError("centers and weights must be non-empty and same length")
        if alpha < 0.0 or sigma <= 0.0:
            raise ValueError("alpha must be >= 0 and sigma > 0")
        w_arr = np.asarray(weights, dtype=np.float64)
        w_sum = float(w_arr.sum())
        if w_sum <= 0.0:
            raise ValueError("weights sum must be positive")
        w_norm = tuple(float(w / w_sum) for w in w_arr)
        c_clamped = tuple(float(min(1.0, max(0.0, c))) for c in centers)

        def _raw_integral(x: float) -> float:
            s = x
            inv_s2 = 1.0 / (math.sqrt(2.0) * sigma)
            coeff = alpha * sigma * math.sqrt(math.pi / 2.0)
            for c, w in zip(c_clamped, w_norm):
                s += coeff * w * math.erf((x - c) * inv_s2)
            return s

        f0 = _raw_integral(0.0)
        f1 = _raw_integral(1.0)
        denom = f1 - f0
        return cls(
            centers=c_clamped,
            weights=w_norm,
            alpha=float(alpha),
            sigma=float(sigma),
            _f0=f0,
            _denom=denom,
        )

    def forward_scalar(self, x: float) -> float:
        xc = min(1.0, max(0.0, float(x)))
        inv_s2 = 1.0 / (math.sqrt(2.0) * self.sigma)
        coeff = self.alpha * self.sigma * math.sqrt(math.pi / 2.0)
        s = xc
        for c, w in zip(self.centers, self.weights):
            s += coeff * w * math.erf((xc - c) * inv_s2)
        return min(1.0, max(0.0, (s - self._f0) / self._denom))

    def deriv_scalar(self, x: float) -> float:
        xc = min(1.0, max(0.0, float(x)))
        inv_2s2 = 0.5 / (self.sigma * self.sigma)
        d = 1.0
        for c, w in zip(self.centers, self.weights):
            diff = xc - c
            d += self.alpha * w * math.exp(-diff * diff * inv_2s2)
        return d / self._denom

    def inverse_scalar(self, u: float, tol: float = 1e-11, max_iter: int = 32) -> float:
        uc = min(1.0, max(0.0, float(u)))
        if uc <= 0.0:
            return 0.0
        if uc >= 1.0:
            return 1.0
        lo, hi = 0.0, 1.0
        x = uc
        for _ in range(max_iter):
            fx = self.forward_scalar(x)
            err = fx - uc
            if abs(err) <= tol:
                return x
            if err < 0.0:
                lo = x
            else:
                hi = x
            dfx = self.deriv_scalar(x)
            cand = x - err / max(dfx, 1e-12)
            if lo < cand < hi:
                x = cand
            else:
                x = 0.5 * (lo + hi)
        return 0.5 * (lo + hi)

    def inverse_array(self, u_arr: np.ndarray, tol: float = 1e-10, max_iter: int = 24) -> np.ndarray:
        """Vectorized bracketed Newton-Raphson inversion for 1D coordinate arrays."""
        u = np.clip(np.asarray(u_arr, dtype=np.float64), 0.0, 1.0)
        lo = np.zeros_like(u)
        hi = np.ones_like(u)
        x = u.copy()
        inv_s2 = 1.0 / (math.sqrt(2.0) * self.sigma)
        inv_2s2 = 0.5 / (self.sigma * self.sigma)
        coeff = self.alpha * self.sigma * math.sqrt(math.pi / 2.0)
        for _ in range(max_iter):
            s = x.copy()
            d = np.ones_like(x)
            for c, w in zip(self.centers, self.weights):
                diff = x - c
                s += (coeff * w) * _erf_vec(diff * inv_s2)
                d += (self.alpha * w) * np.exp(-(diff * diff) * inv_2s2)
            fx = (s - self._f0) / self._denom
            err = fx - u
            if float(np.max(np.abs(err))) <= tol:
                break
            lo = np.where(err < 0.0, x, lo)
            hi = np.where(err > 0.0, x, hi)
            dfx = d / self._denom
            cand = x - err / np.maximum(dfx, 1e-12)
            in_bracket = (cand > lo) & (cand < hi)
            x = np.where(in_bracket, cand, 0.5 * (lo + hi))
        return np.clip(x, 0.0, 1.0)


@dataclass(frozen=True)
class FoveatedWarp2D:
    """Separable 2D foveated density warp + letterbox geometry for M=1008."""

    warp_x: AxisWarp1D
    warp_y: AxisWarp1D
    orig_w: int
    orig_h: int
    target_w: int
    target_h: int
    content_w: int
    content_h: int
    pad_left: int
    pad_top: int

    @classmethod
    def build(
        cls,
        orig_w: int,
        orig_h: int,
        peaks_norm01: list[tuple[float, float, float]],
        target_w: int = 1344,
        target_h: int = 768,
        alpha: float = 8.0,
        sigma: float = 0.10,
    ) -> "FoveatedWarp2D":
        if not peaks_norm01:
            peaks_norm01 = [(0.5, 0.5, 1.0)]
        cx = [p[0] for p in peaks_norm01]
        cy = [p[1] for p in peaks_norm01]
        w = [max(1e-6, float(p[2])) for p in peaks_norm01]
        wx = AxisWarp1D.build(cx, w, alpha=alpha, sigma=sigma)
        wy = AxisWarp1D.build(cy, w, alpha=alpha, sigma=sigma)

        scale = min(float(target_w) / float(orig_w), float(target_h) / float(orig_h))
        content_w = max(1, min(target_w, int(round(orig_w * scale))))
        content_h = max(1, min(target_h, int(round(orig_h * scale))))
        pad_left = (target_w - content_w) // 2
        pad_top = (target_h - content_h) // 2
        return cls(
            warp_x=wx,
            warp_y=wy,
            orig_w=orig_w,
            orig_h=orig_h,
            target_w=target_w,
            target_h=target_h,
            content_w=content_w,
            content_h=content_h,
            pad_left=pad_left,
            pad_top=pad_top,
        )

    def orig_norm1000_to_warped_lb_norm1000(self, ox: float, oy: float) -> tuple[float, float]:
        u = self.warp_x.forward_scalar(ox / 1000.0)
        v = self.warp_y.forward_scalar(oy / 1000.0)
        px = self.pad_left + u * float(self.content_w)
        py = self.pad_top + v * float(self.content_h)
        return (
            min(1000.0, max(0.0, (px / float(self.target_w)) * 1000.0)),
            min(1000.0, max(0.0, (py / float(self.target_h)) * 1000.0)),
        )

    def warped_lb_norm1000_to_orig_norm1000(
        self, lx: float, ly: float, *, clamp: bool = True
    ) -> tuple[float, float]:
        if not (math.isfinite(float(lx)) and math.isfinite(float(ly))):
            raise ValueError(f"non-finite warped coordinates: ({lx!r}, {ly!r})")
        px = (float(lx) / 1000.0) * float(self.target_w)
        py = (float(ly) / 1000.0) * float(self.target_h)
        u_raw = (px - float(self.pad_left)) / float(self.content_w)
        v_raw = (py - float(self.pad_top)) / float(self.content_h)
        if not clamp and (u_raw < 0.0 or u_raw > 1.0 or v_raw < 0.0 or v_raw > 1.0):
            return (u_raw * 1000.0, v_raw * 1000.0)
        u = min(1.0, max(0.0, u_raw))
        v = min(1.0, max(0.0, v_raw))
        ox = self.warp_x.inverse_scalar(u) * 1000.0
        oy = self.warp_y.inverse_scalar(v) * 1000.0
        return (min(1000.0, max(0.0, ox)), min(1000.0, max(0.0, oy)))

    def apply_to_pil(self, img: Image.Image) -> Image.Image:
        """Render the foveated density-warped image into a (target_w, target_h) RGB PIL image."""
        arr = np.asarray(img, dtype=np.float32)  # [H, W, 3]
        # Normalized output pixel centers in [0, 1]
        u = (np.arange(self.content_w, dtype=np.float64) + 0.5) / float(self.content_w)
        v = (np.arange(self.content_h, dtype=np.float64) + 0.5) / float(self.content_h)
        src_x = self.warp_x.inverse_array(u)  # [content_w] in [0, 1]
        src_y = self.warp_y.inverse_array(v)  # [content_h] in [0, 1]

        # grid_sample expects [-1, 1] with align_corners=False matching (i + 0.5) / N
        gx = (src_x * 2.0 - 1.0).astype(np.float32)
        gy = (src_y * 2.0 - 1.0).astype(np.float32)
        grid_y, grid_x = np.meshgrid(gy, gx, indexing="ij")  # [content_h, content_w]
        grid = torch.from_numpy(np.stack([grid_x, grid_y], axis=-1)).unsqueeze(0)  # [1, ch, cw, 2]

        inp = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        warped = F.grid_sample(inp, grid, mode="bilinear", padding_mode="border", align_corners=False)
        warped_u8 = warped.squeeze(0).permute(1, 2, 0).clamp(0.0, 255.0).round().to(torch.uint8).numpy()

        canvas = np.full((self.target_h, self.target_w, 3), 128, dtype=np.uint8)
        canvas[
            self.pad_top : self.pad_top + self.content_h,
            self.pad_left : self.pad_left + self.content_w,
        ] = warped_u8
        return Image.fromarray(canvas, mode="RGB")


def cluster_peaks_norm01(
    peaks_norm01: list[tuple[float, float, float]],
    rel_thresh: float = 0.20,
    merge_radius: float = 0.12,
    max_clusters: int = 3,
) -> list[tuple[float, float, float]]:
    """Macro width-search peak clustering (FoveaFocus, zero GT peeking).

    Filters candidate NMS peaks by relative probability >= rel_thresh * p_top1,
    merges spatially close peaks within merge_radius (Euclidean in [0, 1]^2)
    by probability-weighted centroid, and returns up to max_clusters foci.
    """
    if not peaks_norm01:
        return [(0.5, 0.5, 1.0)]
    ordered = sorted(peaks_norm01, key=lambda t: float(t[2]), reverse=True)
    p0 = max(1e-12, float(ordered[0][2]))
    kept = [p for p in ordered if float(p[2]) >= rel_thresh * p0]
    clusters: list[list[float]] = []  # [sum_wx, sum_wy, sum_w]
    for px, py, pw in kept:
        merged = False
        for cl in clusters:
            cx = cl[0] / cl[2]
            cy = cl[1] / cl[2]
            if math.hypot(px - cx, py - cy) <= merge_radius:
                cl[0] += px * pw
                cl[1] += py * pw
                cl[2] += pw
                merged = True
                break
        if not merged:
            if len(clusters) < max_clusters:
                clusters.append([px * pw, py * pw, pw])
    out = [(cl[0] / cl[2], cl[1] / cl[2], cl[2]) for cl in clusters]
    out.sort(key=lambda t: t[2], reverse=True)
    return out


# ---------------------------------------------------------------------------
# Forensics helpers (shared with v8 probe)
# ---------------------------------------------------------------------------

def bbox_area_px2(bbox_norm1000: list[float], orig_size: list[int]) -> float:
    w_px = max(0.0, ((bbox_norm1000[2] - bbox_norm1000[0]) / 1000.0) * float(orig_size[0]))
    h_px = max(0.0, ((bbox_norm1000[3] - bbox_norm1000[1]) / 1000.0) * float(orig_size[1]))
    return w_px * h_px


def get_area_bucket(area_px2: float) -> str:
    for name, lo, hi in AREA_BUCKETS:
        if lo <= area_px2 < hi:
            return name
    return AREA_BUCKETS[-1][0]


def extract_nms_peaks(
    attn_2d: np.ndarray,
    k: int = 5,
    radius: int = 1,
) -> list[tuple[int, int, float]]:
    """Greedy 2D NMS local maxima on a [grid_h, grid_w] probability heatmap."""
    grid_h, grid_w = attn_2d.shape
    work = attn_2d.copy()
    peaks: list[tuple[int, int, float]] = []
    for _ in range(k):
        flat_idx = int(np.argmax(work))
        val = float(work.flat[flat_idx])
        if val <= 0.0:
            break
        gy = flat_idx // grid_w
        gx = flat_idx % grid_w
        peaks.append((gy, gx, val))
        y0 = max(0, gy - radius)
        y1 = min(grid_h, gy + radius + 1)
        x0 = max(0, gx - radius)
        x1 = min(grid_w, gx + radius + 1)
        work[y0:y1, x0:x1] = -2.0
    return peaks


def patch_overlaps_bbox_orig(
    gx: int,
    gy: int,
    grid_w: int,
    grid_h: int,
    lb_tf: Any,
    gt_bbox_norm1000: list[float],
) -> bool:
    px0, py0 = letterbox_norm1000_to_orig_norm1000(
        (gx / float(grid_w)) * 1000.0, (gy / float(grid_h)) * 1000.0, lb_tf, clamp=False
    )
    px1, py1 = letterbox_norm1000_to_orig_norm1000(
        ((gx + 1) / float(grid_w)) * 1000.0, ((gy + 1) / float(grid_h)) * 1000.0, lb_tf, clamp=False
    )
    if px1 <= 0.0 or px0 >= 1000.0 or py1 <= 0.0 or py0 >= 1000.0:
        return False
    px0, py0 = max(0.0, px0), max(0.0, py0)
    px1, py1 = min(1000.0, px1), min(1000.0, py1)
    bx0, by0, bx1, by1 = gt_bbox_norm1000
    return not (px1 < bx0 or px0 > bx1 or py1 < by0 or py0 > by1)


def center_err_norm1000(px: float, py: float, bbox: list[float]) -> float:
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    return math.hypot(px - cx, py - cy)


def find_screenspot_pro_snapshot() -> Path:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--likaixin--ScreenSpot-Pro" / "snapshots"
    snaps = sorted(hub_dir.glob("*"))
    if not snaps:
        raise FileNotFoundError(f"No ScreenSpot-Pro snapshot found in {hub_dir}")
    for s in reversed(snaps):
        if (s / "annotations").is_dir() and (s / "images").is_dir():
            return s
    return snaps[-1]


def load_screenspot_pro_metadata(snap_dir: Path) -> list[dict[str, Any]]:
    ann_files = sorted((snap_dir / "annotations").glob("*.json"))
    entries: list[dict[str, Any]] = []
    idx = 0
    for af in ann_files:
        rows = json.loads(af.read_text(encoding="utf-8"))
        for row in rows:
            img_path = snap_dir / "images" / row["img_filename"]
            entries.append({"idx": idx, "ann_file": af.name, "row": row, "img_path": img_path})
            idx += 1
    return entries


def _compute_crop_dims(orig_w: int, orig_h: int, scale: float) -> tuple[int, int]:
    if scale <= 0.40:
        cw = max(768, min(1344, int(round(orig_w * scale))))
        ch = max(512, min(1024, int(round(orig_h * scale))))
    else:
        cw = max(960, min(1920, int(round(orig_w * scale))))
        ch = max(640, min(1152, int(round(orig_h * scale))))
    return min(orig_w, cw), min(orig_h, ch)


# ---------------------------------------------------------------------------
# Summary & GroundCascade (arXiv:2611.13177) Agreement Gate Analysis
# ---------------------------------------------------------------------------

def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"total": 0}

    def _acc(subset: list[dict[str, Any]], key: str) -> dict[str, Any]:
        tot = len(subset)
        hits = sum(1 for r in subset if r[key])
        return {"hits": hits, "total": tot, "acc": round(hits / tot, 6) if tot else None}

    def _breakdown(key: str) -> dict[str, Any]:
        by_type = defaultdict(list)
        by_area = defaultdict(list)
        by_plat = defaultdict(list)
        by_app = defaultdict(list)
        tiny_lt25 = []
        for r in records:
            by_type[r["ui_type"]].append(r)
            by_area[r["area_bucket"]].append(r)
            by_plat[r["platform"]].append(r)
            by_app[r["application"]].append(r)
            if r["is_tiny_lt25px"]:
                tiny_lt25.append(r)
        return {
            "overall": _acc(records, key),
            "tiny_lt25px": _acc(tiny_lt25, key),
            "by_ui_type": {k: _acc(v, key) for k, v in sorted(by_type.items())},
            "by_area_bucket": {name: _acc(by_area[name], key) for name, _, _ in AREA_BUCKETS},
            "by_platform": {k: _acc(v, key) for k, v in sorted(by_plat.items())},
            "by_application": {k: _acc(v, key) for k, v in sorted(by_app.items())},
        }

    def _transitions(base_key: str, next_key: str) -> dict[str, Any]:
        def _slice(subset: list[dict[str, Any]]) -> dict[str, Any]:
            tot = len(subset)
            base_h = sum(1 for r in subset if r[base_key])
            next_h = sum(1 for r in subset if r[next_key])
            rec = sum(1 for r in subset if (not r[base_key]) and r[next_key])
            reg = sum(1 for r in subset if r[base_key] and (not r[next_key]))
            return {
                "total": tot,
                "base_hits": base_h,
                "next_hits": next_h,
                "base_acc": round(base_h / tot, 6) if tot else None,
                "next_acc": round(next_h / tot, 6) if tot else None,
                "delta_acc": round((next_h - base_h) / tot, 6) if tot else None,
                "recovered": rec,
                "regressed": reg,
                "net_gain": rec - reg,
            }

        by_type = defaultdict(list)
        by_area = defaultdict(list)
        for r in records:
            by_type[r["ui_type"]].append(r)
            by_area[r["area_bucket"]].append(r)
        return {
            "overall": _slice(records),
            "by_ui_type": {k: _slice(v) for k, v in sorted(by_type.items())},
            "by_area_bucket": {name: _slice(by_area[name],) for name, _, _ in AREA_BUCKETS},
        }

    # Confidence quintiles Q1 (lowest entropy = most confident) .. Q5 (highest entropy)
    order_ent = sorted(range(n), key=lambda i: records[i]["s1_entropy_norm"])
    quintiles: dict[str, Any] = {}
    for q in range(5):
        lo_i = (q * n) // 5
        hi_i = ((q + 1) * n) // 5
        q_recs = [records[i] for i in order_ent[lo_i:hi_i]]
        quintiles[f"Q{q + 1}"] = {
            "count": len(q_recs),
            "entropy_range": [
                round(float(q_recs[0]["s1_entropy_norm"]), 5),
                round(float(q_recs[-1]["s1_entropy_norm"]), 5),
            ] if q_recs else None,
            "s1_unified": _acc(q_recs, "s1_hit_unified"),
            "s1_fused": _acc(q_recs, "s1_hit_fused"),
            "r1_patch": _acc(q_recs, "r1_patch_nms1"),
            "r5_patch": _acc(q_recs, "r5_patch_nms1"),
            "in_crop_035": _acc(q_recs, "gt_center_in_crop_035"),
            "rigid_035_ptr": _acc(q_recs, "p2_035_hit_uni"),
            "rigid_035_fused": _acc(q_recs, "p2_035_hit_fused"),
            "fovea_top1_ptr": _acc(q_recs, "p2_fovea1_hit_uni"),
            "fovea_top1_fused": _acc(q_recs, "p2_fovea1_hit_fused"),
            "fovea_cluster_ptr": _acc(q_recs, "p2_foveac_hit_uni"),
            "fovea_cluster_fused": _acc(q_recs, "p2_foveac_hit_fused"),
            "multi_cluster_rate": round(
                sum(1 for r in q_recs if r["fovea_num_clusters"] > 1) / max(1, len(q_recs)), 6
            ),
        }

    # GroundCascade (arXiv:2611.13177) agreement gating analysis
    def _groundcascade_sweep(
        dist_key: str,
        primary_hit_key: str,
        escalated_hit_key: str,
        s1_hit_key: str = "s1_hit_unified",
    ) -> list[dict[str, Any]]:
        thresholds = [15.0, 25.0, 40.0, 60.0, 80.0, 120.0, 200.0]
        rows = []
        for tau in thresholds:
            agreed = [r for r in records if r[dist_key] <= tau]
            disagreed = [r for r in records if r[dist_key] > tau]
            # Policy A: Keep primary_hit when agreed; escalate to escalated_hit when disagreed
            hits_escalate = sum(
                1 for r in records if (r[primary_hit_key] if r[dist_key] <= tau else r[escalated_hit_key])
            )
            # Policy B: Keep s1 when agreed; use primary (pass-2) when disagreed
            hits_keep_s1 = sum(
                1 for r in records if (r[s1_hit_key] if r[dist_key] <= tau else r[primary_hit_key])
            )
            rows.append({
                "tau_norm1000": tau,
                "agreed_count": len(agreed),
                "agreed_frac": round(len(agreed) / n, 6),
                "calls_saved_frac": round(len(agreed) / n, 6),
                "agreed_primary_acc": round(
                    sum(1 for r in agreed if r[primary_hit_key]) / len(agreed), 6
                ) if agreed else None,
                "disagreed_primary_acc": round(
                    sum(1 for r in disagreed if r[primary_hit_key]) / len(disagreed), 6
                ) if disagreed else None,
                "disagreed_escalated_acc": round(
                    sum(1 for r in disagreed if r[escalated_hit_key]) / len(disagreed), 6
                ) if disagreed else None,
                "cascade_acc": round(hits_escalate / n, 6),
                "cascade_hits": hits_escalate,
                "keep_s1_on_agree_acc": round(hits_keep_s1 / n, 6),
            })
        return rows

    # Pre-Pass-2 confidence gating (skip Pass-2 when Pass-1 peak_conf >= thresh)
    def _pre_p2_conf_sweep(p1_key: str, p2_key: str) -> list[dict[str, Any]]:
        rows = []
        for thresh in [0.95, 0.85, 0.70, 0.55, 0.40, 0.25, 0.0]:
            skipped = [r for r in records if r["s1_peak_conf"] >= thresh]
            hits = sum(
                1 for r in records if (r[p1_key] if r["s1_peak_conf"] >= thresh else r[p2_key])
            )
            rows.append({
                "peak_conf_thresh": thresh,
                "p2_calls_saved_frac": round(len(skipped) / n, 6),
                "p2_calls_run_frac": round(1.0 - len(skipped) / n, 6),
                "hits": hits,
                "acc": round(hits / n, 6),
            })
        return rows

    recall_keys = [
        "s1_hit_unified",
        "s1_hit_fused",
        "s1_hit_simcc",
        "r1_exact_nms1",
        "r3_exact_nms1",
        "r5_exact_nms1",
        "r1_patch_nms1",
        "r3_patch_nms1",
        "r5_patch_nms1",
        "r1_patch_nms2",
        "r3_patch_nms2",
        "r5_patch_nms2",
    ]
    prox_keys = [
        "prox_box_15pct_ptr",
        "prox_box_25pct_ptr",
        "prox_euclid_15pct_w_ptr",
        "prox_euclid_25pct_w_ptr",
        "gt_center_in_crop_035",
    ]

    summary: dict[str, Any] = {
        "total": n,
        "pass1_unified_ptr": _breakdown("s1_hit_unified"),
        "pass1_fused_local": _breakdown("s1_hit_fused"),
        "pass1_simcc": _breakdown("s1_hit_simcc"),
        "pass1_recall": {k: _acc(records, k) for k in recall_keys},
        "pass1_recall_by_ui_type": {
            ui: {k: _acc([r for r in records if r["ui_type"] == ui], k) for k in recall_keys}
            for ui in sorted({r["ui_type"] for r in records})
        },
        "pass1_coarse_proximity": {k: _acc(records, k) for k in prox_keys},
        "pass2_rigid_035_ptr": _breakdown("p2_035_hit_uni"),
        "pass2_rigid_035_fused": _breakdown("p2_035_hit_fused"),
        "pass2_fovea_top1_ptr": _breakdown("p2_fovea1_hit_uni"),
        "pass2_fovea_top1_fused": _breakdown("p2_fovea1_hit_fused"),
        "pass2_fovea_cluster_ptr": _breakdown("p2_foveac_hit_uni"),
        "pass2_fovea_cluster_fused": _breakdown("p2_foveac_hit_fused"),
        "transitions_s1ptr_to_rigid035_ptr": _transitions("s1_hit_unified", "p2_035_hit_uni"),
        "transitions_s1ptr_to_fovea_top1_ptr": _transitions("s1_hit_unified", "p2_fovea1_hit_uni"),
        "transitions_s1ptr_to_fovea_cluster_ptr": _transitions("s1_hit_unified", "p2_foveac_hit_uni"),
        "transitions_rigid035_to_fovea_cluster_ptr": _transitions("p2_035_hit_uni", "p2_foveac_hit_uni"),
        "confidence_quintiles": quintiles,
        "conditional_hit_given_in_crop_035": {
            "rigid_035_ptr": _acc([r for r in records if r["gt_center_in_crop_035"]], "p2_035_hit_uni"),
            "rigid_035_fused": _acc([r for r in records if r["gt_center_in_crop_035"]], "p2_035_hit_fused"),
            "fovea_top1_ptr_in_crop035": _acc([r for r in records if r["gt_center_in_crop_035"]], "p2_fovea1_hit_uni"),
            "fovea_top1_ptr_out_crop035": _acc([r for r in records if not r["gt_center_in_crop_035"]], "p2_fovea1_hit_uni"),
            "fovea_cluster_ptr_out_crop035": _acc([r for r in records if not r["gt_center_in_crop_035"]], "p2_foveac_hit_uni"),
        },
        "groundcascade_agreement": {
            "s1_vs_fovea_top1_escalate_to_rigid035": _groundcascade_sweep(
                "dist_s1_fovea1", "p2_fovea1_hit_uni", "p2_035_hit_uni"
            ),
            "s1_vs_rigid035_escalate_to_fovea_cluster": _groundcascade_sweep(
                "dist_s1_rigid035", "p2_035_hit_uni", "p2_foveac_hit_uni"
            ),
            "s1_vs_fovea_cluster_escalate_to_rigid035": _groundcascade_sweep(
                "dist_s1_foveac", "p2_foveac_hit_uni", "p2_035_hit_uni"
            ),
            "rigid035_vs_fovea_cluster_oracle_union": {
                "either_hit": _acc(
                    [{"hit": bool(r["p2_035_hit_uni"] or r["p2_foveac_hit_uni"])} for r in records],
                    "hit",
                ),
                "both_hit": _acc(
                    [{"hit": bool(r["p2_035_hit_uni"] and r["p2_foveac_hit_uni"])} for r in records],
                    "hit",
                ),
            },
        },
        "pre_pass2_conf_gating": {
            "to_rigid_035_ptr": _pre_p2_conf_sweep("s1_hit_unified", "p2_035_hit_uni"),
            "to_fovea_top1_ptr": _pre_p2_conf_sweep("s1_hit_unified", "p2_fovea1_hit_uni"),
            "to_fovea_cluster_ptr": _pre_p2_conf_sweep("s1_hit_unified", "p2_foveac_hit_uni"),
        },
        "mean_center_err_norm1000": {
            "s1_unified": round(float(np.mean([r["s1_err_uni"] for r in records])), 2),
            "s1_fused": round(float(np.mean([r["s1_err_fused"] for r in records])), 2),
            "p2_rigid_035_ptr": round(float(np.mean([r["p2_035_err_uni"] for r in records])), 2),
            "p2_fovea_top1_ptr": round(float(np.mean([r["p2_fovea1_err_uni"] for r in records])), 2),
            "p2_fovea_cluster_ptr": round(float(np.mean([r["p2_foveac_err_uni"] for r in records])), 2),
        },
        "fovea_cluster_stats": {
            "multi_cluster_count": sum(1 for r in records if r["fovea_num_clusters"] > 1),
            "multi_cluster_frac": round(sum(1 for r in records if r["fovea_num_clusters"] > 1) / n, 6),
            "mean_clusters": round(float(np.mean([r["fovea_num_clusters"] for r in records])), 4),
            "reused_top1_frac": round(sum(1 for r in records if r["fovea_reused_top1"]) / n, 6),
        },
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO_ROOT / "training/results/stage_a_v10/grpo_merged_strict/merged_lfm3_vl_2b",
    )
    parser.add_argument(
        "--heads-path",
        type=Path,
        default=REPO_ROOT / "training/results/stage_a_v10/grpo_merged_strict/action_heads.fp16.safetensors",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "training/results/stage_a_v10_forensics",
    )
    parser.add_argument("--fovea-alpha", type=float, default=8.0)
    parser.add_argument("--fovea-sigma", type=float, default=0.10)
    parser.add_argument("--cluster-rel-thresh", type=float, default=0.20)
    parser.add_argument("--cluster-merge-radius", type=float, default=0.12)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-compile", dest="no_compile", action="store_true", default=True)
    parser.add_argument("--compile", dest="no_compile", action="store_false")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()

    # Enforce eager ROCm safety invariants
    os.environ.setdefault("ROCFFT_RTC_PROCESS", "0")
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    if "expandable_segments" in os.environ.get("PYTORCH_HIP_ALLOC_CONF", ""):
        raise RuntimeError("Forbidden PYTORCH_HIP_ALLOC_CONF=expandable_segments detected on gfx1151")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "foveafocus_v10_per_sample.jsonl"
    metrics_path = args.out_dir / "foveafocus_v10_metrics.json"

    t_start = time.time()
    snap_dir = find_screenspot_pro_snapshot()
    entries = load_screenspot_pro_metadata(snap_dir)
    if args.max_samples is not None:
        entries = entries[: args.max_samples]
    print(f"[fovea-probe] snapshot={snap_dir} entries={len(entries)}", flush=True)

    done_records: dict[int, dict[str, Any]] = {}
    if args.resume and jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done_records[int(rec["idx"])] = rec
        print(f"[fovea-probe] resumed {len(done_records)}/{len(entries)} completed samples", flush=True)

    remaining = [e for e in entries if e["idx"] not in done_records]

    if remaining:
        # Disable HF `kernels` plugin auto-kernelization when running eager ROCm without `kernels` pkg
        try:
            from transformers.modeling_utils import PreTrainedModel
            from transformers.utils.import_utils import is_kernels_available
            if not is_kernels_available() and hasattr(PreTrainedModel, "set_use_kernels"):
                _orig_set_use_kernels = PreTrainedModel.set_use_kernels
                PreTrainedModel.set_use_kernels = lambda self, use_kernels=False, *a, **kw: _orig_set_use_kernels(
                    self, False, *a, **kw
                )
        except Exception:
            pass
        t_load = time.time()
        s1_fn, _s2_fn = build_real_two_stage_predict_fns(
            args.model_dir,
            args.heads_path,
            return_rich=True,
            coord_mode="fused_local",
            fusion_alpha=0.5,
            stage1_preset="auto",
            return_heatmap=True,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        print(
            f"[fovea-probe] model loaded in {time.time() - t_load:.2f}s | "
            f"vram_alloc={torch.cuda.memory_allocated() / 1e9:.2f}GB",
            flush=True,
        )

        g1 = get_stage_a_v2_geometry("stage1_m1008")
        ov_h, ov_w = int(g1["image_h"]), int(g1["image_w"])
        grid_h, grid_w = int(g1["grid_h"]), int(g1["grid_w"])
        log_m = math.log(float(grid_h * grid_w))

        def _prep_entry(entry: dict[str, Any]) -> tuple[dict[str, Any], Image.Image, Any, Image.Image, Any]:
            img = Image.open(entry["img_path"]).convert("RGB")
            sample = normalize_screenspot_pro_row(entry["row"], image=img, image_path=str(entry["img_path"]))
            lb_img, lb_tf = letterbox_image(img, target_h=ov_h, target_w=ov_w)
            return entry, img, sample, lb_img, lb_tf

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool, jsonl_path.open("a", encoding="utf-8") as fout:
            futures: list[concurrent.futures.Future] = []
            prefetch_n = 4
            next_submit = 0
            while next_submit < min(prefetch_n, len(remaining)):
                futures.append(pool.submit(_prep_entry, remaining[next_submit]))
                next_submit += 1

            processed = 0
            t_loop = time.time()
            while futures:
                fut = futures.pop(0)
                if next_submit < len(remaining):
                    futures.append(pool.submit(_prep_entry, remaining[next_submit]))
                    next_submit += 1

                entry, img, sample, lb_img, lb_tf = fut.result()
                if sample is None:
                    continue
                ow, oh = img.size
                gt_bbox = sample.bbox_norm1000
                gt_cx = 0.5 * (gt_bbox[0] + gt_bbox[2])
                gt_cy = 0.5 * (gt_bbox[1] + gt_bbox[3])
                gt_cx_px = (gt_cx / 1000.0) * float(ow)
                gt_cy_px = (gt_cy / 1000.0) * float(oh)
                area_px2 = bbox_area_px2(gt_bbox, [ow, oh])
                min_dim_px = bbox_min_dim_px(gt_bbox, [ow, oh])

                # --- Pass 1: M=1008 full screen (ZERO GT peeking) ---
                t1 = time.time()
                out1 = s1_fn(lb_img, sample.instruction)
                p1_fused_lb = out1["fused_local_xy_norm1000"]
                p1_uni_lb = out1["unified_xy_norm1000"]
                p1_simcc_lb = out1["simcc_local_xy_norm1000"]

                x1_fused, y1_fused = letterbox_norm1000_to_orig_norm1000(p1_fused_lb[0], p1_fused_lb[1], lb_tf, clamp=False)
                x1_uni_eval, y1_uni_eval = letterbox_norm1000_to_orig_norm1000(p1_uni_lb[0], p1_uni_lb[1], lb_tf, clamp=False)
                x1_uni, y1_uni = max(0.0, min(1000.0, x1_uni_eval)), max(0.0, min(1000.0, y1_uni_eval))
                x1_simcc, y1_simcc = letterbox_norm1000_to_orig_norm1000(p1_simcc_lb[0], p1_simcc_lb[1], lb_tf, clamp=False)

                attn_flat = out1["pointer_attn"].numpy().astype(np.float64)
                attn_2d = attn_flat.reshape(grid_h, grid_w)
                entropy_norm = float(-np.sum(attn_flat * np.log(np.clip(attn_flat, 1e-12, 1.0))) / log_m)
                peak_conf = float(attn_flat.max())
                sub_x, sub_y = out1["subpatch_xy"]

                def _eval_nms(radius: int) -> tuple[dict[str, Any], list[tuple[float, float, float]]]:
                    peaks = extract_nms_peaks(attn_2d, k=5, radius=radius)
                    exact_hits = []
                    patch_hits = []
                    peaks_orig01: list[tuple[float, float, float]] = []
                    for rank, (gy, gx, prob) in enumerate(peaks):
                        sx = sub_x if rank == 0 else 0.5
                        sy = sub_y if rank == 0 else 0.5
                        lx = ((gx + sx) / float(grid_w)) * 1000.0
                        ly = ((gy + sy) / float(grid_h)) * 1000.0
                        ox_eval, oy_eval = letterbox_norm1000_to_orig_norm1000(lx, ly, lb_tf, clamp=False)
                        ox = max(0.0, min(1000.0, ox_eval))
                        oy = max(0.0, min(1000.0, oy_eval))
                        peaks_orig01.append((ox / 1000.0, oy / 1000.0, float(prob)))
                        exact_hits.append(point_in_bbox_norm1000(ox_eval, oy_eval, gt_bbox))
                        patch_hits.append(patch_overlaps_bbox_orig(gx, gy, grid_w, grid_h, lb_tf, gt_bbox))
                    margin = (peaks[0][2] - peaks[1][2]) if len(peaks) >= 2 else peaks[0][2]
                    return {
                        "r1_exact": any(exact_hits[:1]),
                        "r3_exact": any(exact_hits[:3]),
                        "r5_exact": any(exact_hits[:5]),
                        "r1_patch": any(patch_hits[:1]),
                        "r3_patch": any(patch_hits[:3]),
                        "r5_patch": any(patch_hits[:5]),
                        "margin": float(margin),
                    }, peaks_orig01

                nms1, _peaks_r1 = _eval_nms(1)
                nms2, peaks_r2 = _eval_nms(2)

                # Coarse proximity (around Pass-1 unified_ptr)
                px_px = (x1_uni / 1000.0) * float(ow)
                py_px = (y1_uni / 1000.0) * float(oh)
                dx_p = abs(px_px - gt_cx_px)
                dy_p = abs(py_px - gt_cy_px)
                dist_p = math.hypot(dx_p, dy_p)

                # --- Pass 2A: Rigid 0.35x crop-zoom at M=1008 (centered on unified_ptr) ---
                cw35, ch35 = _compute_crop_dims(ow, oh, 0.35)
                tf_035 = compute_mid_zoom_transform(
                    ow, oh, x1_uni, y1_uni, target_h=ov_h, target_w=ov_w, crop_w_override=cw35, crop_h_override=ch35
                )
                in_crop_035 = (tf_035.crop_x0 <= gt_cx_px <= tf_035.crop_x1) and (tf_035.crop_y0 <= gt_cy_px <= tf_035.crop_y1)
                img_035 = extract_mid_zoom_pil(img, tf_035)
                out_035 = s1_fn(img_035, sample.instruction)
                x2_035_u, y2_035_u = mid_zoom_norm1000_to_orig_norm1000(
                    out_035["unified_xy_norm1000"][0], out_035["unified_xy_norm1000"][1], tf_035, clamp=True
                )
                x2_035_f, y2_035_f = mid_zoom_norm1000_to_orig_norm1000(
                    out_035["fused_local_xy_norm1000"][0], out_035["fused_local_xy_norm1000"][1], tf_035, clamp=True
                )

                # --- Pass 2B: FoveaFocus top-1 foveated density warp at M=1008 ---
                top1_focus = [(x1_uni / 1000.0, y1_uni / 1000.0, 1.0)]
                warp_top1 = FoveatedWarp2D.build(
                    ow, oh, top1_focus, target_w=ov_w, target_h=ov_h,
                    alpha=args.fovea_alpha, sigma=args.fovea_sigma,
                )
                img_fovea1 = warp_top1.apply_to_pil(img)
                out_fovea1 = s1_fn(img_fovea1, sample.instruction)
                x2_f1_u, y2_f1_u = warp_top1.warped_lb_norm1000_to_orig_norm1000(
                    out_fovea1["unified_xy_norm1000"][0], out_fovea1["unified_xy_norm1000"][1], clamp=False
                )
                x2_f1_f, y2_f1_f = warp_top1.warped_lb_norm1000_to_orig_norm1000(
                    out_fovea1["fused_local_xy_norm1000"][0], out_fovea1["fused_local_xy_norm1000"][1], clamp=False
                )

                # --- Pass 2C: FoveaFocus multi-peak clustered density warp at M=1008 ---
                clusters = cluster_peaks_norm01(
                    peaks_r2,
                    rel_thresh=args.cluster_rel_thresh,
                    merge_radius=args.cluster_merge_radius,
                    max_clusters=3,
                )
                reused_top1 = False
                if len(clusters) == 1 and math.hypot(clusters[0][0] - x1_uni / 1000.0, clusters[0][1] - y1_uni / 1000.0) < 1e-3:
                    x2_fc_u, y2_fc_u = x2_f1_u, y2_f1_u
                    x2_fc_f, y2_fc_f = x2_f1_f, y2_f1_f
                    reused_top1 = True
                else:
                    warp_cl = FoveatedWarp2D.build(
                        ow, oh, clusters, target_w=ov_w, target_h=ov_h,
                        alpha=args.fovea_alpha, sigma=args.fovea_sigma,
                    )
                    img_foveac = warp_cl.apply_to_pil(img)
                    out_foveac = s1_fn(img_foveac, sample.instruction)
                    x2_fc_u, y2_fc_u = warp_cl.warped_lb_norm1000_to_orig_norm1000(
                        out_foveac["unified_xy_norm1000"][0], out_foveac["unified_xy_norm1000"][1], clamp=False
                    )
                    x2_fc_f, y2_fc_f = warp_cl.warped_lb_norm1000_to_orig_norm1000(
                        out_foveac["fused_local_xy_norm1000"][0], out_foveac["fused_local_xy_norm1000"][1], clamp=False
                    )

                dt_item = time.time() - t1

                rec = {
                    "idx": entry["idx"],
                    "ui_type": sample.ui_type,
                    "platform": sample.platform,
                    "application": sample.application,
                    "orig_w": ow,
                    "orig_h": oh,
                    "area_px2": round(area_px2, 2),
                    "area_bucket": get_area_bucket(area_px2),
                    "min_dim_px": round(min_dim_px, 2),
                    "is_tiny_lt25px": min_dim_px < TINY_ICON_PX_THRESHOLD,
                    "s1_hit_unified": point_in_bbox_norm1000(x1_uni_eval, y1_uni_eval, gt_bbox),
                    "s1_hit_fused": point_in_bbox_norm1000(x1_fused, y1_fused, gt_bbox),
                    "s1_hit_simcc": point_in_bbox_norm1000(x1_simcc, y1_simcc, gt_bbox),
                    "s1_err_uni": round(center_err_norm1000(x1_uni, y1_uni, gt_bbox), 2),
                    "s1_err_fused": round(center_err_norm1000(x1_fused, y1_fused, gt_bbox), 2),
                    "s1_entropy_norm": round(entropy_norm, 6),
                    "s1_peak_conf": round(peak_conf, 6),
                    "s1_peak_margin_r1": round(nms1["margin"], 6),
                    "r1_exact_nms1": nms1["r1_exact"],
                    "r3_exact_nms1": nms1["r3_exact"],
                    "r5_exact_nms1": nms1["r5_exact"],
                    "r1_patch_nms1": nms1["r1_patch"],
                    "r3_patch_nms1": nms1["r3_patch"],
                    "r5_patch_nms1": nms1["r5_patch"],
                    "r1_patch_nms2": nms2["r1_patch"],
                    "r3_patch_nms2": nms2["r3_patch"],
                    "r5_patch_nms2": nms2["r5_patch"],
                    "prox_box_15pct_ptr": dx_p <= 0.15 * ow and dy_p <= 0.15 * oh,
                    "prox_box_25pct_ptr": dx_p <= 0.25 * ow and dy_p <= 0.25 * oh,
                    "prox_euclid_15pct_w_ptr": dist_p <= 0.15 * ow,
                    "prox_euclid_25pct_w_ptr": dist_p <= 0.25 * ow,
                    "gt_center_in_crop_035": in_crop_035,
                    "p2_035_hit_uni": point_in_bbox_norm1000(x2_035_u, y2_035_u, gt_bbox),
                    "p2_035_hit_fused": point_in_bbox_norm1000(x2_035_f, y2_035_f, gt_bbox),
                    "p2_035_err_uni": round(center_err_norm1000(x2_035_u, y2_035_u, gt_bbox), 2),
                    "p2_fovea1_hit_uni": point_in_bbox_norm1000(x2_f1_u, y2_f1_u, gt_bbox),
                    "p2_fovea1_hit_fused": point_in_bbox_norm1000(x2_f1_f, y2_f1_f, gt_bbox),
                    "p2_fovea1_err_uni": round(center_err_norm1000(x2_f1_u, y2_f1_u, gt_bbox), 2),
                    "p2_foveac_hit_uni": point_in_bbox_norm1000(x2_fc_u, y2_fc_u, gt_bbox),
                    "p2_foveac_hit_fused": point_in_bbox_norm1000(x2_fc_f, y2_fc_f, gt_bbox),
                    "p2_foveac_err_uni": round(center_err_norm1000(x2_fc_u, y2_fc_u, gt_bbox), 2),
                    "fovea_num_clusters": len(clusters),
                    "fovea_reused_top1": reused_top1,
                    "dist_s1_rigid035": round(math.hypot(x1_uni - x2_035_u, y1_uni - y2_035_u), 2),
                    "dist_s1_fovea1": round(math.hypot(x1_uni - x2_f1_u, y1_uni - y2_f1_u), 2),
                    "dist_s1_foveac": round(math.hypot(x1_uni - x2_fc_u, y1_uni - y2_fc_u), 2),
                    "dist_rigid035_foveac": round(math.hypot(x2_035_u - x2_fc_u, y2_035_u - y2_fc_u), 2),
                    "dt_s": round(dt_item, 3),
                }
                fout.write(json.dumps(rec) + "\n")
                done_records[entry["idx"]] = rec
                processed += 1

                if processed % 100 == 0 or processed == len(remaining):
                    fout.flush()
                    elapsed = time.time() - t_loop
                    rate = processed / max(elapsed, 1e-6)
                    eta = (len(remaining) - processed) / max(rate, 1e-6)
                    recs_now = list(done_records.values())
                    s1_u = 100.0 * sum(r["s1_hit_unified"] for r in recs_now) / len(recs_now)
                    s1_f = 100.0 * sum(r["s1_hit_fused"] for r in recs_now) / len(recs_now)
                    p35 = 100.0 * sum(r["p2_035_hit_uni"] for r in recs_now) / len(recs_now)
                    pf1 = 100.0 * sum(r["p2_fovea1_hit_uni"] for r in recs_now) / len(recs_now)
                    pfc = 100.0 * sum(r["p2_foveac_hit_uni"] for r in recs_now) / len(recs_now)
                    vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                    print(
                        f"[fovea-probe] {len(done_records)}/{len(entries)} ({rate:.2f} img/s, ETA {eta/60:.1f}m, "
                        f"peak_vram={vram_gb:.2f}GB) | s1_ptr={s1_u:.2f}% s1_fus={s1_f:.2f}% "
                        f"0.35x={p35:.2f}% fov1={pf1:.2f}% fovC={pfc:.2f}%",
                        flush=True,
                    )

    ordered = [done_records[e["idx"]] for e in entries if e["idx"] in done_records]
    summary = summarize_records(ordered)
    summary["wall_seconds"] = round(time.time() - t_start, 2)
    summary["checkpoint"] = str(args.model_dir.parent)
    summary["fovea_config"] = {
        "alpha": args.fovea_alpha,
        "sigma": args.fovea_sigma,
        "cluster_rel_thresh": args.cluster_rel_thresh,
        "cluster_merge_radius": args.cluster_merge_radius,
    }
    summary["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else 0.0
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[fovea-probe] DONE in {summary['wall_seconds']:.1f}s -> {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
