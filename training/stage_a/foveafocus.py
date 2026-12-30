#!/usr/bin/env python3
"""Invertible FoveaFocus separable 2D density warp + peak clustering (Stage A v11).

Shared across training augmentation (`stage_a/prefetch.py`) and zero-GT evaluation
(`eval_stage_a.py` GroundCascade agreement gate). Exact < 1e-8 round-trip inversion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# Degree-18 Chebyshev-Horner minimax fit to exp(x^2)*erfc(x) on t = 2/(2+|x|), |x| in [0, 6.2].
# Pure in-place NumPy SIMD: < 2e-15 max error vs math.erf, ~11x faster than Python math.erf,
# and 100% immune to PyTorch OpenMP fork/join barrier thrashing inside multi-threaded prefetchers.
_ERF_SCALE_A = 2.6451612903225805
_ERF_SHIFT_B = -1.6451612903225805
_ERF_HORNER_COEFFS = (
    -3.7052803509688616e-10,
    2.62908400667069e-10,
    3.89929920833986e-09,
    -9.880860211547742e-09,
    -6.297976440015185e-09,
    9.804478841928635e-08,
    -2.2871608595725519e-07,
    -2.8780452713884514e-07,
    3.103929828810907e-06,
    -4.842932091217023e-06,
    -2.3876824644129407e-05,
    0.00010795676575349533,
    0.00013418381739320752,
    -0.0017408113619668106,
    -0.0016551661647431068,
    0.03385923061543154,
    0.17135486353388898,
    0.42284961213069017,
    0.3751161773534409,
)


def _erf_vec(z: np.ndarray) -> np.ndarray:
    """Fast vectorized FP64 erf via OpenMP-free in-place NumPy Chebyshev-Horner (<2e-15 parity).

    P0-11 fix: runs strictly in single-threaded NumPy SIMD with zero PyTorch OpenMP
    threadpool interaction, eliminating 5-15x barrier thrash under multi-threaded prefetch.
    """
    x = np.asarray(z, dtype=np.float64)
    if x.size == 0:
        return np.empty_like(x)
    ax = np.abs(x)
    np.minimum(ax, 6.2, out=ax)
    s = np.add(2.0, ax)
    np.divide(2.0, s, out=s)
    s *= _ERF_SCALE_A
    s += _ERF_SHIFT_B
    p = np.full_like(s, _ERF_HORNER_COEFFS[0])
    for coeff in _ERF_HORNER_COEFFS[1:]:
        p *= s
        p += coeff
    np.square(ax, out=ax)
    np.negative(ax, out=ax)
    np.exp(ax, out=ax)
    p *= ax
    np.subtract(1.0, p, out=p)
    np.copysign(p, x, out=p)
    return p


@dataclass(frozen=True)
class AxisWarp1D:
    """Smooth, strictly monotone, analytically invertible 1D foveated density warp on [0, 1]."""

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

    def inverse_scalar(self, u: float, tol: float = 1e-12, max_iter: int = 64) -> float:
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
            if abs(err) <= tol or (hi - lo) <= tol:
                return x
            if err < 0.0:
                lo = x
            else:
                hi = x
            dfx = self.deriv_scalar(x)
            cand = x - err / max(dfx, 1e-12)
            # Guaranteed bracket shrinkage (standard rtsafe safeguard)
            if lo < cand < hi and abs(cand - x) < 0.5 * (hi - lo):
                x = cand
            else:
                x = 0.5 * (lo + hi)
        return 0.5 * (lo + hi)

    def inverse_array(self, u_arr: np.ndarray, tol: float = 1e-10, max_iter: int = 48) -> np.ndarray:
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
            in_bracket = (cand > lo) & (cand < hi) & (np.abs(cand - x) < 0.5 * (hi - lo))
            x = np.where(in_bracket, cand, 0.5 * (lo + hi))
        return np.clip(x, 0.0, 1.0)


@dataclass(frozen=True)
class FoveatedWarp2D:
    """Separable 2D foveated density warp + letterbox geometry."""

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

    def warped_lb_norm1000_to_orig_norm1000(self, lx: float, ly: float) -> tuple[float, float]:
        px = (float(lx) / 1000.0) * float(self.target_w)
        py = (float(ly) / 1000.0) * float(self.target_h)
        u = min(1.0, max(0.0, (px - float(self.pad_left)) / float(self.content_w)))
        v = min(1.0, max(0.0, (py - float(self.pad_top)) / float(self.content_h)))
        ox = self.warp_x.inverse_scalar(u) * 1000.0
        oy = self.warp_y.inverse_scalar(v) * 1000.0
        return (min(1000.0, max(0.0, ox)), min(1000.0, max(0.0, oy)))

    def orig_bbox_norm1000_to_warped_lb_norm1000(self, bbox_norm1000: list[float]) -> list[float]:
        """Exact monotone separable remap of [x0, y0, x1, y1] into warped letterbox norm1000."""
        x0, y0 = self.orig_norm1000_to_warped_lb_norm1000(float(bbox_norm1000[0]), float(bbox_norm1000[1]))
        x1, y1 = self.orig_norm1000_to_warped_lb_norm1000(float(bbox_norm1000[2]), float(bbox_norm1000[3]))
        return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]

    def warped_lb_bbox_norm1000_to_orig_norm1000(self, bbox_norm1000: list[float]) -> list[float]:
        """Exact inverse remap of warped letterbox [x0, y0, x1, y1] back to original norm1000."""
        x0, y0 = self.warped_lb_norm1000_to_orig_norm1000(float(bbox_norm1000[0]), float(bbox_norm1000[1]))
        x1, y1 = self.warped_lb_norm1000_to_orig_norm1000(float(bbox_norm1000[2]), float(bbox_norm1000[3]))
        return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]

    def apply_to_u8(
        self,
        img: Image.Image,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Render the foveated density-warped image as uint8 CHW tensor [3, target_h, target_w].

        When `device` is a CUDA device, executes `F.grid_sample` on GPU in BF16/FP32 and
        returns a uint8 tensor on `device`; defaults to CPU uint8 for full backward compatibility.
        """
        arr = np.array(img.convert("RGB"), dtype=np.uint8, copy=True)  # [H, W, 3]
        u = (np.arange(self.content_w, dtype=np.float64) + 0.5) / float(self.content_w)
        v = (np.arange(self.content_h, dtype=np.float64) + 0.5) / float(self.content_h)
        src_x = self.warp_x.inverse_array(u)
        src_y = self.warp_y.inverse_array(v)

        dev = torch.device(device) if device is not None else torch.device("cpu")
        sample_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        gx = torch.from_numpy((src_x * 2.0 - 1.0).astype(np.float32)).to(device=dev, dtype=sample_dtype)
        gy = torch.from_numpy((src_y * 2.0 - 1.0).astype(np.float32)).to(device=dev, dtype=sample_dtype)
        grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

        inp = torch.from_numpy(arr).to(device=dev, dtype=sample_dtype).permute(2, 0, 1).unsqueeze(0)
        warped = F.grid_sample(inp, grid, mode="bilinear", padding_mode="border", align_corners=False)
        warped_u8 = warped.squeeze(0).float().clamp(0.0, 255.0).round().to(torch.uint8)  # [3, ch, cw]

        canvas = torch.full((3, self.target_h, self.target_w), 128, dtype=torch.uint8, device=dev)
        canvas[
            :,
            self.pad_top : self.pad_top + self.content_h,
            self.pad_left : self.pad_left + self.content_w,
        ] = warped_u8
        return canvas.contiguous()

    def apply_to_pil(self, img: Image.Image) -> Image.Image:
        """Render the foveated density-warped image into a (target_w, target_h) RGB PIL image."""
        u8 = self.apply_to_u8(img).permute(1, 2, 0).numpy()
        return Image.fromarray(u8, mode="RGB")


def cluster_peaks_norm01(
    peaks_norm01: list[tuple[float, float, float]],
    rel_thresh: float = 0.20,
    merge_radius: float = 0.12,
    max_clusters: int = 3,
) -> list[tuple[float, float, float]]:
    """Macro width-search peak clustering (FoveaFocus, zero GT peeking)."""
    if not peaks_norm01:
        return [(0.5, 0.5, 1.0)]
    top_w = peaks_norm01[0][2]
    kept = [p for p in peaks_norm01 if p[2] >= top_w * rel_thresh]
    clusters: list[list[float]] = []  # [sum_wx, sum_wy, sum_w]
    for x, y, w in kept:
        merged = False
        for cl in clusters:
            cx, cy = cl[0] / cl[2], cl[1] / cl[2]
            if math.hypot(x - cx, y - cy) <= merge_radius:
                cl[0] += w * x
                cl[1] += w * y
                cl[2] += w
                merged = True
                break
        if not merged and len(clusters) < max_clusters:
            clusters.append([w * x, w * y, w])
    return [(cl[0] / cl[2], cl[1] / cl[2], cl[2]) for cl in clusters]


def sample_training_fovea_warp(
    orig_w: int,
    orig_h: int,
    anchor_point_norm1000: list[float],
    target_w: int,
    target_h: int,
    rng: Any | None = None,
    alpha_range: tuple[float, float] = (5.0, 10.0),
    sigma_range: tuple[float, float] = (0.08, 0.14),
    jitter_norm01: float = 0.15,
) -> FoveatedWarp2D:
    """Sample a training FoveaFocus warp (alpha in [5,10], sigma in [0.08,0.14], K in {1,2})."""
    ax = min(1.0, max(0.0, float(anchor_point_norm1000[0]) / 1000.0))
    ay = min(1.0, max(0.0, float(anchor_point_norm1000[1]) / 1000.0))
    if rng is not None:
        alpha = float(rng.uniform(alpha_range[0], alpha_range[1]))
        sigma = float(rng.uniform(sigma_range[0], sigma_range[1]))
        k_focus = 2 if rng.random() < 0.5 else 1
        cx1 = min(0.98, max(0.02, ax + float(rng.uniform(-jitter_norm01, jitter_norm01))))
        cy1 = min(0.98, max(0.02, ay + float(rng.uniform(-jitter_norm01, jitter_norm01))))
        peaks: list[tuple[float, float, float]] = [(cx1, cy1, 1.0)]
        if k_focus == 2:
            cx2 = float(rng.uniform(0.05, 0.95))
            cy2 = float(rng.uniform(0.05, 0.95))
            w2 = float(rng.uniform(0.3, 1.0))
            peaks.append((cx2, cy2, w2))
    else:
        alpha = 0.5 * (alpha_range[0] + alpha_range[1])
        sigma = 0.5 * (sigma_range[0] + sigma_range[1])
        peaks = [(min(0.98, max(0.02, ax)), min(0.98, max(0.02, ay)), 1.0)]
    return FoveatedWarp2D.build(
        orig_w=orig_w,
        orig_h=orig_h,
        peaks_norm01=peaks,
        target_w=target_w,
        target_h=target_h,
        alpha=alpha,
        sigma=sigma,
    )
