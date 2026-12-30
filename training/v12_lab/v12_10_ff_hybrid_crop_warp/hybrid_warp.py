#!/usr/bin/env python3
"""Hybrid piecewise rigid-core + foveated-periphery invertible warp (v12_10).

Motivation (see ``results/stage_a_v10_forensics/V10_FORENSICS_AND_V11_SPEC.md``):
the smooth Gaussian-density FoveaFocus warp magnifies the focal region with a
*continuously varying* slope, which is out-of-distribution (OOD) for a pointer
head trained on rigid crop zooms and measurably hurts tiny icons
(``tiny_lt500``: 17.41% fovea vs 22.27% rigid 0.35x).  A pure rigid crop, on the
other hand, is perfectly in-distribution inside the crop but makes everything
outside the crop *unreachable* (36.31% of ScreenSpot-Pro targets fall outside
the 0.35x crop around the Pass-1 prediction).

This module implements a hybrid 1D separable piecewise warp that gets both
properties at once:

* **Rigid core** — inside the focal core around each predicted peak the forward
  map is *exactly linear* (constant slope = core magnification), i.e. a perfect
  rigid zoom with zero non-linear distortion, matching rigid-crop statistics.
* **Reachable periphery** — outside the core the density tapers smoothly down
  to a small edge density, so the whole ``[0, 1]`` domain stays inside the
  output (nothing is cropped away) while distant periphery is compressed.

Math (1D, normalized domain ``[0, 1]``).  The warp is defined through a
positive density ``d(x)``; the forward map is the normalized cumulative
density,

    F(x) = (int_0^x d(t) dt) / D,   D = int_0^1 d(t) dt,

so ``F(0) = 0``, ``F(1) = 1`` and ``F'(x) = d(x)/D > 0`` (strictly monotone,
therefore exactly invertible).  For a merged core interval ``[a, b]`` with core
density ``z``, edge density ``d_min`` and taper length ``L``:

    d(x) = z                                        x in [a, b]          (rigid core)
    d(x) = d_min + (z - d_min) * (1 - S((a - x)/L))  x in [a - L, a]      (left taper)
    d(x) = d_min + (z - d_min) * (1 - S((x - b)/L))  x in [b, b + L]      (right taper)
    d(x) = d_min                                     otherwise            (far periphery)

with per-side taper length clamped to the available gap (``L`` below denotes
the clamped length) and taper shape ``S`` selected by the ``taper`` argument:

* ``"smooth"``: smoothstep ``S(u) = 3u^2 - 2u^3``  -> ``d`` is C1, so ``F`` is
  C2 at every join (default; smoothest, best for image resampling).
* ``"linear"``: ``S(u) = u`` -> ``d`` is continuous but ``d'`` jumps, so ``F``
  is C1 (not C2).
* ``"step"``:   no taper (``d`` jumps from ``z`` to ``d_min`` at the core
  boundary) -> ``F`` is continuous but only C0 (kinks); the cheapest variant
  and the exact "rigid core + uniformly squeezed periphery" baseline.

All segments are polynomials of degree <= 4, so ``F`` and ``F'`` are evaluated
*analytically* (no quadrature error) and the inverse is solved with a
bracketed Newton-Raphson iteration to < 1e-12 (requirement: < 1e-7).

Core magnification.  The slope inside the core is ``M = z / D``.  With
``A = W_core + T/2`` (``W_core`` = total core width, ``T`` = total taper
length) the normalization is ``D = z*A + d_min*(1 - A)`` because every taper
integrates to ``L*(z + d_min)/2`` for all three taper shapes.  Solving
``M = z/D`` for ``z`` gives the closed form

    z = M * d_min * (1 - A) / (1 - M * A),     feasible for 1 <= M < 1/A,

which ``build(..., target_core_mag=M)`` uses, so the core zoom can be matched
exactly to e.g. the rigid 0.35x crop factor ``1/0.35 ~= 2.857``.

Multi-peak handling.  Each peak ``j`` gets a core of half-width
``r_j = core_half_width * sqrt(w_j / w_max)``.  Cores whose taper-expanded
intervals overlap are merged into a single (convex-hull) core, which
guarantees taper regions of different cores never interact and the smoothness
class above holds everywhere.

Zero GT peeking: the warp is built exclusively from model-predicted peak
coordinates ``(cx, cy, weight)``; no ground-truth bbox/center information is
read anywhere in this module (enforced by a static source-inspection unit
test in ``test_module.py``).

The 2D class :class:`HybridWarp2D` is separable (independent x/y axis warps)
and follows the same letterbox + norm1000 coordinate convention as the
reference ``FoveatedWarp2D`` in ``probes/probe_v10_foveafocus.py``, so it is a
drop-in replacement for Pass-2 foveated warping.

CPU-only, NumPy-only, deterministic.  No torch / GPU / NPU required.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np

__all__ = ["HybridAxisWarp1D", "HybridWarp2D"]

_TAPER_MODES = ("smooth", "linear", "step")
_EPS = 1e-12


# ---------------------------------------------------------------------------
# Density segments (piecewise-polynomial density with analytic integrals)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ConstSeg:
    """Constant-density segment: ``d(x) = c`` on ``[x0, x1]``."""

    x0: float
    x1: float
    c: float

    def density(self, x: float) -> float:
        return self.c

    def integral(self, x: float) -> float:
        """Analytic ``int_{x0}^{x} d(t) dt``."""
        return self.c * (x - self.x0)

    def total(self) -> float:
        return self.c * (self.x1 - self.x0)

    def min_density(self) -> float:
        return self.c

    def max_density(self) -> float:
        return self.c


@dataclass(frozen=True)
class _TaperSeg:
    """Taper segment: density eases from ``d0`` at ``x0`` to ``d1`` at ``x1``.

    ``smooth=True`` uses the smoothstep ``S(u) = 3u^2 - 2u^3`` (C1 density,
    zero slope at both ends); ``smooth=False`` uses the linear ramp ``S(u)=u``.
    Both integrate to ``(x1 - x0) * (d0 + d1) / 2`` over the full segment.
    """

    x0: float
    x1: float
    d0: float
    d1: float
    smooth: bool

    def _shape(self, u: float) -> float:
        if self.smooth:
            return u * u * (3.0 - 2.0 * u)
        return u

    def _shape_integral(self, u: float) -> float:
        # int_0^u S(t) dt
        if self.smooth:
            return u * u * u - 0.5 * u * u * u * u
        return 0.5 * u * u

    def density(self, x: float) -> float:
        length = self.x1 - self.x0
        u = (x - self.x0) / length
        return self.d0 + (self.d1 - self.d0) * self._shape(u)

    def integral(self, x: float) -> float:
        """Analytic ``int_{x0}^{x} d(t) dt``."""
        length = self.x1 - self.x0
        u = (x - self.x0) / length
        return (x - self.x0) * self.d0 + (self.d1 - self.d0) * length * self._shape_integral(u)

    def total(self) -> float:
        return (self.x1 - self.x0) * (self.d0 + self.d1) * 0.5

    def min_density(self) -> float:
        return min(self.d0, self.d1)

    def max_density(self) -> float:
        return max(self.d0, self.d1)


_Seg = Union[_ConstSeg, _TaperSeg]


# ---------------------------------------------------------------------------
# 1D hybrid axis warp
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class HybridAxisWarp1D:
    """Strictly monotone, analytically invertible hybrid 1D warp on ``[0, 1]``.

    Inside each focal core the forward map is exactly linear (rigid zoom with
    constant slope :attr:`core_magnification`); outside, the density tapers to
    ``edge_density`` so the periphery is compressed but remains reachable.

    Use :meth:`build` to construct; do not instantiate directly.
    """

    segments: Tuple[_Seg, ...]
    cores: Tuple[Tuple[float, float], ...]
    taper: str
    core_density: float
    edge_density: float
    taper_len: float
    requested_core_mag: Optional[float]
    _starts: Tuple[float, ...]  # cumulative int_0^{x0} d(t) dt per segment
    _denom: float  # D = int_0^1 d(t) dt
    _x0s: Tuple[float, ...]  # segment start coordinates (scalar lookup)
    _bounds: np.ndarray  # interior segment end coordinates (vector lookup)

    # -- construction ------------------------------------------------------

    @classmethod
    def build(
        cls,
        centers: Sequence[float],
        weights: Optional[Sequence[float]] = None,
        *,
        core_half_width: float = 0.10,
        taper_len: float = 0.075,
        edge_density: float = 0.05,
        core_density: Optional[float] = None,
        target_core_mag: Optional[float] = None,
        taper: str = "smooth",
    ) -> "HybridAxisWarp1D":
        """Build a hybrid warp from predicted peak centers on ``[0, 1]``.

        Args:
            centers: Peak center positions in normalized ``[0, 1]`` coords
                (model predictions only — never ground truth).
            weights: Optional per-peak weights; peak ``j`` gets core
                half-width ``core_half_width * sqrt(w_j / w_max)``.
                Defaults to uniform weights.
            core_half_width: Base half-width of the rigid core for the
                strongest peak (normalized units).  Default ``0.10`` matches
                the median Pass-1 error scale (~90-100 norm1000) observed on
                ScreenSpot-Pro v10 forensics.
            taper_len: Length of the periphery taper on each core side
                (normalized units), clamped to the available gap between
                neighboring cores / domain edges.  Ignored when
                ``taper="step"``.
            edge_density: Density in the far periphery (relative to
                ``core_density``); smaller = stronger periphery compression.
            core_density: Explicit core density ``z``.  Mutually exclusive
                with ``target_core_mag``.
            target_core_mag: Desired exact core magnification ``M = z/D``
                (e.g. ``1/0.35 ~= 2.857`` to match a rigid 0.35x crop).
                Solved in closed form; must satisfy ``1 <= M < 1/A`` with
                ``A = W_core + T/2``.  If both this and ``core_density`` are
                ``None``, defaults to ``min(1/0.35, 0.9/A)`` (auto-clamped to
                feasibility; the request is recorded in
                :attr:`requested_core_mag`).
            taper: ``"smooth"`` (C2 forward map), ``"linear"`` (C1), or
                ``"step"`` (C0, kinked) — see module docstring.

        Raises:
            ValueError: On invalid parameters or an infeasible explicit
                ``target_core_mag``.
        """
        if taper not in _TAPER_MODES:
            raise ValueError(f"taper must be one of {_TAPER_MODES}, got {taper!r}")
        if not centers:
            raise ValueError("centers must be non-empty")
        if core_half_width <= 0.0:
            raise ValueError("core_half_width must be > 0")
        if taper_len < 0.0:
            raise ValueError("taper_len must be >= 0")
        if edge_density <= 0.0:
            raise ValueError("edge_density must be > 0 (strict monotonicity)")
        if core_density is not None and target_core_mag is not None:
            raise ValueError("pass at most one of core_density / target_core_mag")

        c_arr = np.asarray(centers, dtype=np.float64)
        if weights is None:
            w_arr = np.ones_like(c_arr)
        else:
            w_arr = np.asarray(weights, dtype=np.float64)
            if w_arr.shape != c_arr.shape:
                raise ValueError("weights must have the same length as centers")
        if float(w_arr.max()) <= 0.0:
            raise ValueError("at least one weight must be positive")
        w_arr = np.clip(w_arr, 0.0, None)
        w_max = float(w_arr.max())

        # 1) Per-peak core intervals, clipped to [0, 1].
        raw_cores: list[Tuple[float, float]] = []
        for c, w in zip(c_arr, w_arr):
            if w <= 0.0:
                continue
            r = core_half_width * math.sqrt(float(w) / w_max)
            lo = min(1.0, max(0.0, float(c) - r))
            hi = min(1.0, max(0.0, float(c) + r))
            if hi - lo > _EPS:
                raw_cores.append((lo, hi))
        if not raw_cores:
            raise ValueError("all cores degenerated to zero width")

        # 2) Merge cores whose taper-expanded intervals overlap.  This
        #    guarantees distinct merged cores are separated by > 2*taper_len,
        #    so taper regions never interact (smoothness class holds globally).
        L = taper_len if taper != "step" else 0.0
        expanded = sorted((lo - L, hi + L, lo, hi) for lo, hi in raw_cores)
        merged: list[Tuple[float, float]] = []
        cur_lo, cur_hi = expanded[0][0], expanded[0][1]
        core_lo, core_hi = expanded[0][2], expanded[0][3]
        for e_lo, e_hi, lo, hi in expanded[1:]:
            if e_lo <= cur_hi + _EPS:
                cur_hi = max(cur_hi, e_hi)
                core_lo = min(core_lo, lo)
                core_hi = max(core_hi, hi)
            else:
                merged.append((core_lo, core_hi))
                cur_lo, cur_hi = e_lo, e_hi
                core_lo, core_hi = lo, hi
        merged.append((core_lo, core_hi))
        cores: Tuple[Tuple[float, float], ...] = tuple(merged)

        # 3) Per-side taper lengths (clamped to the available gap).
        n = len(cores)
        left_taper: list[float] = []
        right_taper: list[float] = []
        for k, (a, b) in enumerate(cores):
            prev_b = cores[k - 1][1] if k > 0 else 0.0
            next_a = cores[k + 1][0] if k < n - 1 else 1.0
            left_taper.append(min(L, a - prev_b))
            right_taper.append(min(L, next_a - b))
        w_core = sum(b - a for a, b in cores)
        t_total = sum(left_taper) + sum(right_taper)
        A = w_core + 0.5 * t_total

        # 4) Core density: explicit, or solved in closed form from target M.
        d_min = float(edge_density)
        if core_density is not None:
            z = float(core_density)
            if z < d_min:
                raise ValueError("core_density must be >= edge_density")
            requested: Optional[float] = None
        else:
            if target_core_mag is None:
                if A >= 1.0 - _EPS:
                    # BUG-08 fix: core+taper budget fills the entire domain;
                    # no periphery remains to compress, so no magnification
                    # is feasible. Fall back to uniform density (identity
                    # warp, M=1, z=d_min) instead of raising.
                    requested = 1.0
                    z = d_min
                else:
                    # BUG-08 fix: auto-clamp must also floor at 1.0 (the
                    # minimum meaningful magnification). The old code
                    # `min(1/0.35, 0.9/A)` produced 0.9/A < 1.0 when A > 0.9,
                    # which then failed the `1.0 <= M` feasibility check.
                    requested = max(1.0, min(1.0 / 0.35, 0.9 / A))
                    M = requested
                    z = M * d_min * (1.0 - A) / (1.0 - M * A)
            else:
                requested = float(target_core_mag)
                M = requested
                if not (1.0 <= M < 1.0 / A):
                    raise ValueError(
                        f"infeasible target_core_mag={M:.6g}: need 1 <= M < 1/A "
                        f"with A=W_core+T/2={A:.6f} (1/A={1.0 / A:.6f}); reduce "
                        f"core_half_width/taper_len or lower the target"
                    )
                z = M * d_min * (1.0 - A) / (1.0 - M * A)

        # 5) Assemble contiguous segments covering [0, 1].
        smooth = taper == "smooth"
        segs: list[_Seg] = []
        cursor = 0.0
        for k, (a, b) in enumerate(cores):
            lt, rt = left_taper[k], right_taper[k]
            taper_start = a - lt
            if taper_start > cursor + _EPS:
                segs.append(_ConstSeg(cursor, taper_start, d_min))
            if lt > _EPS:
                segs.append(_TaperSeg(taper_start, a, d_min, z, smooth))
            segs.append(_ConstSeg(a, b, z))
            cursor = b
            if rt > _EPS:
                segs.append(_TaperSeg(b, b + rt, z, d_min, smooth))
                cursor = b + rt
        if cursor < 1.0 - _EPS:
            segs.append(_ConstSeg(cursor, 1.0, d_min))
        elif segs and abs(segs[-1].x1 - 1.0) > 0.0:
            # Extend the final segment exactly to 1.0 (float hygiene).
            last = segs[-1]
            if isinstance(last, _ConstSeg):
                segs[-1] = _ConstSeg(last.x0, 1.0, last.c)
            else:
                segs[-1] = _TaperSeg(last.x0, 1.0, last.d0, last.d1, last.smooth)

        # Drop zero-width segments and verify contiguity.
        segs = [s for s in segs if s.x1 - s.x0 > 0.0]
        if not segs or abs(segs[0].x0) > _EPS or abs(segs[-1].x1 - 1.0) > _EPS:
            raise RuntimeError("internal error: segments do not cover [0, 1]")
        for s0, s1 in zip(segs, segs[1:]):
            if abs(s0.x1 - s1.x0) > _EPS:
                raise RuntimeError("internal error: segment gap/overlap")

        starts: list[float] = []
        cum = 0.0
        for s in segs:
            starts.append(cum)
            cum += s.total()
        denom = cum
        if denom <= 0.0:
            raise RuntimeError("internal error: non-positive density integral")

        return cls(
            segments=tuple(segs),
            cores=cores,
            taper=taper,
            core_density=z,
            edge_density=d_min,
            taper_len=float(taper_len),
            requested_core_mag=requested,
            _starts=tuple(starts),
            _denom=denom,
            _x0s=tuple(s.x0 for s in segs),
            _bounds=np.array([s.x1 for s in segs[:-1]], dtype=np.float64),
        )

    # -- properties ----------------------------------------------------------

    @property
    def core_magnification(self) -> float:
        """Exact (constant) forward slope inside every rigid core, ``z / D``."""
        return self.core_density / self._denom

    @property
    def min_slope(self) -> float:
        """Minimum forward slope anywhere (far-periphery compression)."""
        return min(s.min_density() for s in self.segments) / self._denom

    @property
    def max_slope(self) -> float:
        """Maximum forward slope anywhere (inside the rigid cores)."""
        return max(s.max_density() for s in self.segments) / self._denom

    @property
    def is_c1(self) -> bool:
        """Whether the forward map has a continuous first derivative."""
        return self.taper in ("smooth", "linear")

    @property
    def is_c2(self) -> bool:
        """Whether the forward map has a continuous second derivative."""
        return self.taper == "smooth"

    @property
    def num_parameters(self) -> int:
        """Number of scalar floats defining this warp (segment table + scalars)."""
        n = 4  # core_density, edge_density, taper_len, denom
        for s in self.segments:
            n += 3 if isinstance(s, _ConstSeg) else 5
        return n

    # -- forward / derivative (analytic) ------------------------------------

    def _locate(self, x: float) -> int:
        return max(0, min(len(self.segments) - 1, bisect_right(self._x0s, x) - 1))

    def forward_scalar(self, x: float) -> float:
        """Analytic forward map ``F(x)``; exact ``0.0``/``1.0`` at endpoints."""
        xc = min(1.0, max(0.0, float(x)))
        if xc <= 0.0:
            return 0.0
        if xc >= 1.0:
            return 1.0
        i = self._locate(xc)
        seg = self.segments[i]
        return min(1.0, max(0.0, (self._starts[i] + seg.integral(xc)) / self._denom))

    def deriv_scalar(self, x: float) -> float:
        """Analytic derivative ``F'(x) = d(x)/D``."""
        xc = min(1.0, max(0.0, float(x)))
        i = self._locate(xc)
        return self.segments[i].density(xc) / self._denom

    def forward_array(self, xs: np.ndarray) -> np.ndarray:
        """Vectorized analytic forward map for an array of coordinates."""
        x = np.clip(np.asarray(xs, dtype=np.float64), 0.0, 1.0)
        out = np.empty_like(x)
        idx = np.searchsorted(self._bounds, x, side="right")
        for i, seg in enumerate(self.segments):
            mask = idx == i
            if not np.any(mask):
                continue
            xm = x[mask]
            if isinstance(seg, _ConstSeg):
                integ = seg.c * (xm - seg.x0)
            else:
                length = seg.x1 - seg.x0
                u = (xm - seg.x0) / length
                if seg.smooth:
                    s_int = u * u * u - 0.5 * u * u * u * u
                else:
                    s_int = 0.5 * u * u
                integ = (xm - seg.x0) * seg.d0 + (seg.d1 - seg.d0) * length * s_int
            out[mask] = (self._starts[i] + integ) / self._denom
        return np.clip(out, 0.0, 1.0)

    def deriv_array(self, xs: np.ndarray) -> np.ndarray:
        """Vectorized analytic derivative ``F'(x)``."""
        x = np.clip(np.asarray(xs, dtype=np.float64), 0.0, 1.0)
        out = np.empty_like(x)
        idx = np.searchsorted(self._bounds, x, side="right")
        for i, seg in enumerate(self.segments):
            mask = idx == i
            if not np.any(mask):
                continue
            xm = x[mask]
            if isinstance(seg, _ConstSeg):
                out[mask] = seg.c / self._denom
            else:
                length = seg.x1 - seg.x0
                u = (xm - seg.x0) / length
                if seg.smooth:
                    shape = u * u * (3.0 - 2.0 * u)
                else:
                    shape = u
                out[mask] = (seg.d0 + (seg.d1 - seg.d0) * shape) / self._denom
        return out

    # -- inverse (bracketed Newton-Raphson) ----------------------------------

    def inverse_scalar(self, u: float, tol: float = 1e-12, max_iter: int = 64) -> float:
        """Inverse map ``F^{-1}(u)`` via bracketed Newton; error < ``tol``."""
        uc = min(1.0, max(0.0, float(u)))
        if uc <= 0.0:
            return 0.0
        if uc >= 1.0:
            return 1.0
        lo, hi = 0.0, 1.0
        x = uc
        for _ in range(max_iter):
            err = self.forward_scalar(x) - uc
            if abs(err) <= tol:
                return x
            if err < 0.0:
                lo = x
            else:
                hi = x
            cand = x - err / max(self.deriv_scalar(x), 1e-12)
            x = cand if lo < cand < hi else 0.5 * (lo + hi)
        return 0.5 * (lo + hi)

    def inverse_array(self, us: np.ndarray, tol: float = 1e-12, max_iter: int = 64) -> np.ndarray:
        """Vectorized bracketed Newton inversion for coordinate arrays.

        Endpoints are pinned exactly: ``u <= 0 -> 0.0`` and ``u >= 1 -> 1.0``.
        """
        u = np.clip(np.asarray(us, dtype=np.float64), 0.0, 1.0)
        interior = (u > 0.0) & (u < 1.0)
        lo = np.zeros_like(u)
        hi = np.ones_like(u)
        x = u.copy()
        for _ in range(max_iter):
            err = self.forward_array(x) - u
            err = np.where(interior, err, 0.0)  # endpoints are already exact
            if float(np.max(np.abs(err))) <= tol:
                break
            lo = np.where((err < 0.0) & interior, x, lo)
            hi = np.where((err > 0.0) & interior, x, hi)
            cand = x - err / np.maximum(self.deriv_array(x), 1e-12)
            x_new = np.where((cand > lo) & (cand < hi), cand, 0.5 * (lo + hi))
            x = np.where(interior, x_new, u)
        return np.clip(x, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 2D separable hybrid warp + letterbox geometry (drop-in for FoveatedWarp2D)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HybridWarp2D:
    """Separable 2D hybrid warp (independent x/y :class:`HybridAxisWarp1D`).

    Follows the same letterbox + norm1000 coordinate convention as the
    reference ``FoveatedWarp2D``: original-image norm1000 coordinates map to
    warped letterboxed norm1000 coordinates in a ``(target_w, target_h)``
    canvas, and back.  Round-trip error is < 1e-7 in normalized units.
    """

    warp_x: HybridAxisWarp1D
    warp_y: HybridAxisWarp1D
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
        peaks_norm01: Sequence[Tuple[float, float, float]],
        target_w: int = 1344,
        target_h: int = 768,
        **axis_kwargs,
    ) -> "HybridWarp2D":
        """Build a 2D hybrid warp from predicted peaks ``(cx, cy, weight)``.

        ``peaks_norm01`` are model-predicted focus points in normalized
        ``[0, 1]`` original-image coordinates (zero GT peeking).  Extra
        keyword arguments are forwarded to :meth:`HybridAxisWarp1D.build` for
        both axes.  An empty peak list falls back to a single center peak.
        """
        if orig_w <= 0 or orig_h <= 0:
            raise ValueError("orig_w/orig_h must be positive")
        if not peaks_norm01:
            peaks_norm01 = [(0.5, 0.5, 1.0)]
        cx = [float(p[0]) for p in peaks_norm01]
        cy = [float(p[1]) for p in peaks_norm01]
        w = [max(1e-6, float(p[2])) for p in peaks_norm01]
        wx = HybridAxisWarp1D.build(cx, w, **axis_kwargs)
        wy = HybridAxisWarp1D.build(cy, w, **axis_kwargs)

        scale = min(float(target_w) / float(orig_w), float(target_h) / float(orig_h))
        content_w = max(1, min(target_w, int(round(orig_w * scale))))
        content_h = max(1, min(target_h, int(round(orig_h * scale))))
        pad_left = (target_w - content_w) // 2
        pad_top = (target_h - content_h) // 2
        return cls(
            warp_x=wx,
            warp_y=wy,
            orig_w=int(orig_w),
            orig_h=int(orig_h),
            target_w=int(target_w),
            target_h=int(target_h),
            content_w=content_w,
            content_h=content_h,
            pad_left=pad_left,
            pad_top=pad_top,
        )

    # -- coordinate mapping (norm1000 convention, same as FoveatedWarp2D) ----

    def orig_norm1000_to_warped_lb_norm1000(self, ox: float, oy: float) -> Tuple[float, float]:
        """Map original-image norm1000 coords to warped letterbox norm1000."""
        u = self.warp_x.forward_scalar(ox / 1000.0)
        v = self.warp_y.forward_scalar(oy / 1000.0)
        px = self.pad_left + u * float(self.content_w)
        py = self.pad_top + v * float(self.content_h)
        return (
            min(1000.0, max(0.0, (px / float(self.target_w)) * 1000.0)),
            min(1000.0, max(0.0, (py / float(self.target_h)) * 1000.0)),
        )

    def warped_lb_norm1000_to_orig_norm1000(self, lx: float, ly: float) -> Tuple[float, float]:
        """Map warped letterbox norm1000 coords back to original norm1000."""
        px = (float(lx) / 1000.0) * float(self.target_w)
        py = (float(ly) / 1000.0) * float(self.target_h)
        u = min(1.0, max(0.0, (px - float(self.pad_left)) / float(self.content_w)))
        v = min(1.0, max(0.0, (py - float(self.pad_top)) / float(self.content_h)))
        ox = self.warp_x.inverse_scalar(u) * 1000.0
        oy = self.warp_y.inverse_scalar(v) * 1000.0
        return (min(1000.0, max(0.0, ox)), min(1000.0, max(0.0, oy)))

    # -- image resampling (NumPy bilinear, align_corners=False semantics) ----

    def apply_to_image(self, arr: np.ndarray) -> np.ndarray:
        """Render the hybrid-warped image into a ``(target_h, target_w, C)`` canvas.

        Args:
            arr: ``(orig_h, orig_w, C)`` image array (uint8 or float).

        Returns:
            Warped image on a zero-padded letterbox canvas of shape
            ``(target_h, target_w, C)``; uint8 in -> uint8 out (rounded),
            float in -> float32 out.  Sampling is bilinear with border
            clamping, matching ``torch.nn.functional.grid_sample`` with
            ``align_corners=False, padding_mode="border"``.
        """
        arr = np.asarray(arr)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.shape[0] != self.orig_h or arr.shape[1] != self.orig_w:
            raise ValueError(
                f"expected image of shape ({self.orig_h}, {self.orig_w}, C), got {arr.shape}"
            )
        in_dtype = arr.dtype
        work = arr.astype(np.float32)

        # Output pixel centers in [0, 1] -> source coords via the inverse warp.
        u = (np.arange(self.content_w, dtype=np.float64) + 0.5) / float(self.content_w)
        v = (np.arange(self.content_h, dtype=np.float64) + 0.5) / float(self.content_h)
        src_x = self.warp_x.inverse_array(u) * float(self.orig_w) - 0.5
        src_y = self.warp_y.inverse_array(v) * float(self.orig_h) - 0.5

        warped = _bilinear_sample(work, src_x, src_y)

        canvas = np.zeros((self.target_h, self.target_w, work.shape[2]), dtype=np.float32)
        canvas[
            self.pad_top : self.pad_top + self.content_h,
            self.pad_left : self.pad_left + self.content_w,
        ] = warped
        if in_dtype == np.uint8:
            return np.clip(canvas + 0.5, 0.0, 255.0).astype(np.uint8)
        return canvas


def _bilinear_sample(arr: np.ndarray, src_x: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    """Bilinear sample ``arr`` ([H, W, C]) at 1D pixel-coordinate grids.

    ``src_x`` has length ``W_out`` and ``src_y`` length ``H_out``; coordinates
    are in pixel units (``-0.5`` = left edge of pixel 0) and are clamped to the
    image border.  Returns ``[H_out, W_out, C]`` float32.
    """
    h, w = arr.shape[:2]
    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    wx = (src_x - x0).astype(np.float32)[None, :, None]
    wy = (src_y - y0).astype(np.float32)[:, None, None]
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)

    ia = arr[np.ix_(y0c, x0c)]
    ib = arr[np.ix_(y0c, x1c)]
    ic = arr[np.ix_(y1c, x0c)]
    id_ = arr[np.ix_(y1c, x1c)]
    top = ia * (1.0 - wx) + ib * wx
    bot = ic * (1.0 - wx) + id_ * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)
