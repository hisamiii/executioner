#!/usr/bin/env python3
"""Adaptive ``alpha_eff = f(K, entropy)`` invertible FoveaFocus density warp (v12_08 sim).

Problem statement (from `V10_FORENSICS_AND_V11_SPEC.md`, Part A takeaway 2)
---------------------------------------------------------------------------
The v10 FoveaFocus warp uses a fixed ``alpha=8.0, sigma=0.10`` density

    d(x) = 1 + alpha * sum_j w_j * exp(-0.5 * ((x - c_j) / sigma)^2)

with weights ``w_j`` normalized to sum 1.  The forward map is the normalized
cumulative density

    F(x) = (G(x) - G(0)) / (G(1) - G(0)),
    G(x) = x + alpha * sigma * sqrt(pi/2) * sum_j w_j * erf((x - c_j) / (sqrt(2) * sigma)),

so the local linear magnification is ``F'(x) = d(x) / D`` with
``D = G(1) - G(0)``.  For well-separated interior clusters,

    F'(c_top) ~= (1 + alpha * w_max) / (1 + alpha * sigma * sqrt(2*pi))

which **asymptotes to ``w_max / (sigma * sqrt(2*pi))`` as alpha -> infinity**.
With ``sigma = 0.10`` and near-equal cluster weights (``w_max ~= 1/K``) this
ceiling is ~2.0x for K=2 and ~1.33x for K=3: *no* choice of alpha alone can
preserve a >= 2.5x peak linear magnification once the density budget is split
across 2-3 clusters.  Measured on the 1,581 real ScreenSpot-Pro rows,
K in {1: 1027, 2: 219, 3: 335} with per-K mean normalized entropy
{1: 0.299, 2: 0.534, 3: 0.697}.

Adaptive design implemented here
--------------------------------
Two coupled policies driven only by model-side quantities (cluster count K and
pass-1 heatmap normalized entropy H in [0, 1]) -- zero ground-truth peeking:

1. ``alpha_eff = alpha_base * (1 + beta_K * (K - 1)) * (1 + beta_H * H)``
   scales the total density budget with cluster count and uncertainty.  At a
   fixed peak-magnification target, a larger ``alpha_eff`` buys a *wider*
   fovea (larger solved sigma), i.e. more original area covered per cluster.
2. ``M_target = M_MIN + (M_MAX - M_MIN) * (1 - H)`` sets the guaranteed peak
   linear magnification: confident low-entropy samples get up to ``M_MAX``,
   uncertain high-entropy samples still get the ``M_MIN = 2.5`` floor.
3. ``sigma_eff`` is then *solved exactly* (closed-form erf denominator +
   bracketed bisection) as the largest sigma in ``[SIGMA_MIN, SIGMA_MAX]``
   whose exact peak derivative ``max_i F'(c_i)`` still meets ``M_target``.
   Because the solve returns the feasible side of the bracket, the guarantee
   ``peak >= M_target >= 2.5`` holds by construction for any K, including
   K=2 and K=3.  A feasibility guard raises ``alpha_eff`` if ever
   ``1 + alpha_eff * w_max <= M_target`` (the sigma -> 0 limit).

The 2D warp is separable (independent x/y axis warps sharing the cluster
weights), so the 2D Jacobian is ``diag(F_x'(x), F_y'(y))`` and the peak linear
magnification (max singular value) is ``>= M_target`` at the top cluster.

Everything is float64, deterministic, training-free (0 learned parameters),
and pure NumPy / stdlib ``math`` (no torch, no PIL, no GPU/NPU).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Policy constants (tunable; defaults validated by test_module.py)
# ---------------------------------------------------------------------------

ALPHA_BASE = 8.0   # v10 baseline alpha
BETA_K = 0.5       # alpha growth per extra cluster
BETA_H = 1.0       # alpha growth per unit normalized entropy
M_MIN = 2.5        # guaranteed peak linear magnification floor (task requirement)
M_MAX = 3.2        # peak magnification for fully confident (H=0) samples
SIGMA_MIN = 0.03   # narrowest fovea allowed
SIGMA_MAX = 0.16   # widest fovea allowed

_SQRT2 = math.sqrt(2.0)
_SQRT_PI_2 = math.sqrt(math.pi / 2.0)   # sqrt(pi/2)
_SQRT_2PI = math.sqrt(2.0 * math.pi)    # sqrt(2*pi)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def _erf_vec(z: np.ndarray) -> np.ndarray:
    """Vectorized ``math.erf`` over a float64 array (no scipy dependency)."""
    flat = np.asarray(z, dtype=np.float64)
    out = np.empty_like(flat)
    it = np.nditer([flat, out], flags=["external_loop"], op_flags=[["readonly"], ["writeonly"]])
    for x_chunk, y_chunk in it:
        y_chunk[...] = [math.erf(float(v)) for v in x_chunk]
    return out


def normalized_entropy(probs: np.ndarray) -> float:
    """Normalized Shannon entropy of a probability map, in [0, 1].

    H_norm = -sum(p * log(p)) / log(M) for M = probs.size, so a uniform map
    gives 1.0 and a one-hot map gives 0.0.  This is the same entropy the v10
    probe logged as ``s1_entropy_norm`` on the 24x42 = 1008 patch grid.
    """
    p = np.asarray(probs, dtype=np.float64).ravel()
    total = float(p.sum())
    if total <= 0.0:
        return 1.0
    p = p / total
    m = p.size
    if m <= 1:
        return 0.0
    ppos = np.clip(p, 1e-12, 1.0)
    h = -float(np.sum(p * np.log(ppos)))
    return min(1.0, max(0.0, h / math.log(float(m))))


# ---------------------------------------------------------------------------
# Adaptive policies: alpha_eff = f(K, entropy), M_target = g(entropy)
# ---------------------------------------------------------------------------

def alpha_eff_policy(
    num_clusters: int,
    entropy_norm: float,
    alpha_base: float = ALPHA_BASE,
    beta_k: float = BETA_K,
    beta_h: float = BETA_H,
) -> float:
    """Effective density budget ``alpha_eff = f(K, H)``.

    alpha_eff = alpha_base * (1 + beta_k * (K - 1)) * (1 + beta_h * H)

    More clusters and higher uncertainty both widen the total density budget,
    which (after the sigma solve) translates into wider per-cluster foveae.
    """
    k = max(1, int(num_clusters))
    h = min(1.0, max(0.0, float(entropy_norm)))
    return float(alpha_base) * (1.0 + float(beta_k) * (k - 1)) * (1.0 + float(beta_h) * h)


def m_target_policy(
    entropy_norm: float,
    m_min: float = M_MIN,
    m_max: float = M_MAX,
) -> float:
    """Target peak linear magnification ``M* = m_min + (m_max - m_min) * (1 - H)``.

    Always >= m_min (= 2.5 by default), so the task's ">= 2.5x even for K=2/3"
    requirement holds for every entropy value.
    """
    h = min(1.0, max(0.0, float(entropy_norm)))
    return float(m_min) + (float(m_max) - float(m_min)) * (1.0 - h)


# ---------------------------------------------------------------------------
# Exact density / derivative math (closed form, float64)
# ---------------------------------------------------------------------------

def density_denom(
    centers: Sequence[float],
    weights: Sequence[float],
    alpha: float,
    sigma: float,
) -> float:
    """Exact ``D = integral_0^1 d(t) dt`` via the closed-form erf integral.

    D = 1 + alpha * sigma * sqrt(pi/2) * sum_j w_j * (erf((1-c_j)/(sqrt2 sigma))
        + erf(c_j/(sqrt2 sigma)))
    """
    coeff = float(alpha) * float(sigma) * _SQRT_PI_2
    inv = 1.0 / (_SQRT2 * float(sigma))
    s = 1.0
    for c, w in zip(centers, weights):
        s += coeff * float(w) * (math.erf((1.0 - float(c)) * inv) + math.erf(float(c) * inv))
    return s


def density_at(
    x: float,
    centers: Sequence[float],
    weights: Sequence[float],
    alpha: float,
    sigma: float,
) -> float:
    """Exact density ``d(x) = 1 + alpha * sum_j w_j exp(-0.5 ((x-c_j)/sigma)^2)``."""
    inv_2s2 = 0.5 / (float(sigma) * float(sigma))
    d = 1.0
    for c, w in zip(centers, weights):
        diff = float(x) - float(c)
        d += float(alpha) * float(w) * math.exp(-diff * diff * inv_2s2)
    return d


def peak_derivative_at_centers(
    centers: Sequence[float],
    weights: Sequence[float],
    alpha: float,
    sigma: float,
) -> float:
    """Exact ``max_i F'(c_i) = max_i d(c_i) / D`` (peak over cluster centers).

    The true continuous peak of F' is >= this value (overlapping cluster tails
    can only add mass between centers), so guaranteeing this lower bound
    guarantees the true peak linear magnification as well.
    """
    denom = density_denom(centers, weights, alpha, sigma)
    best = 0.0
    for c in centers:
        val = density_at(c, centers, weights, alpha, sigma) / denom
        if val > best:
            best = val
    return best


def solve_sigma_for_peak(
    centers: Sequence[float],
    weights: Sequence[float],
    alpha_eff: float,
    m_target: float,
    sigma_min: float = SIGMA_MIN,
    sigma_max: float = SIGMA_MAX,
    grid_size: int = 64,
    bisect_iters: int = 40,
) -> tuple[float, float]:
    """Solve for the widest sigma whose exact peak derivative still meets ``m_target``.

    Returns ``(sigma_eff, achieved_peak)`` where ``achieved_peak`` is the exact
    ``max_i F'(c_i)`` at ``sigma_eff`` and is guaranteed ``>= m_target`` whenever
    the problem is feasible (i.e. ``peak(sigma_min) >= m_target``); if even
    ``sigma_min`` cannot reach the target, ``(sigma_min, peak(sigma_min))`` is
    returned and the shortfall is visible in ``achieved_peak``.

    Method: log-spaced grid scan over ``[sigma_min, sigma_max]`` to bracket the
    feasibility boundary, then bisection that always keeps the feasible side,
    so the returned sigma satisfies the target by construction.
    """
    sigma_min = float(sigma_min)
    sigma_max = float(sigma_max)
    if not (0.0 < sigma_min < sigma_max):
        raise ValueError("require 0 < sigma_min < sigma_max")

    grid = np.exp(np.linspace(math.log(sigma_min), math.log(sigma_max), int(grid_size)))
    peaks = [peak_derivative_at_centers(centers, weights, alpha_eff, float(s)) for s in grid]

    feasible = [i for i, p in enumerate(peaks) if p >= m_target]
    if not feasible:
        return sigma_min, peaks[0]
    lo_idx = feasible[-1]  # largest feasible grid sigma
    if lo_idx == len(grid) - 1:
        return float(grid[-1]), peaks[-1]

    lo = float(grid[lo_idx])           # feasible
    hi = float(grid[lo_idx + 1])       # infeasible (lo_idx is the largest feasible)
    for _ in range(int(bisect_iters)):
        mid = 0.5 * (lo + hi)
        if peak_derivative_at_centers(centers, weights, alpha_eff, mid) >= m_target:
            lo = mid
        else:
            hi = mid
    achieved = peak_derivative_at_centers(centers, weights, alpha_eff, lo)
    return lo, achieved


# ---------------------------------------------------------------------------
# 1D adaptive axis warp (same proven invertible math as v10, adaptive params)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AdaptiveAxisWarp1D:
    """Smooth, strictly monotone, analytically invertible 1D foveated density warp on [0, 1].

    Density:  d(x) = 1 + alpha * sum_j w_j * exp(-0.5 * ((x - c_j) / sigma)^2)
    Forward:  F(x) = (G(x) - G(0)) / (G(1) - G(0)) in [0, 1], F(0)=0, F(1)=1.
    Inverse:  safeguarded Newton-Raphson (rtsafe) on F(x) = u, float64, tol 1e-13.

    Because d(x) >= 1 everywhere, F is strictly increasing and C^inf, so the
    inverse exists uniquely on [0, 1].

    Attributes ``alpha_eff``, ``sigma_eff``, ``m_target``, ``achieved_peak``,
    ``num_clusters`` and ``entropy_norm`` record the adaptive policy decisions
    for metrics / auditing.
    """

    centers: tuple[float, ...]
    weights: tuple[float, ...]
    alpha: float
    sigma: float
    alpha_eff: float
    sigma_eff: float
    m_target: float
    achieved_peak: float
    num_clusters: int
    entropy_norm: float
    _f0: float
    _denom: float

    @classmethod
    def build(
        cls,
        centers: Sequence[float],
        weights: Sequence[float],
        alpha: float,
        sigma: float,
        *,
        alpha_eff: float | None = None,
        sigma_eff: float | None = None,
        m_target: float = 0.0,
        achieved_peak: float = 0.0,
        entropy_norm: float = 0.0,
    ) -> "AdaptiveAxisWarp1D":
        """Build from explicit (alpha, sigma); used for baselines and the adaptive path."""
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

        coeff = float(alpha) * float(sigma) * _SQRT_PI_2
        inv = 1.0 / (_SQRT2 * float(sigma))

        def _raw_integral(x: float) -> float:
            s = x
            for c, w in zip(c_clamped, w_norm):
                s += coeff * w * math.erf((x - c) * inv)
            return s

        f0 = _raw_integral(0.0)
        f1 = _raw_integral(1.0)
        denom = f1 - f0
        return cls(
            centers=c_clamped,
            weights=w_norm,
            alpha=float(alpha),
            sigma=float(sigma),
            alpha_eff=float(alpha if alpha_eff is None else alpha_eff),
            sigma_eff=float(sigma if sigma_eff is None else sigma_eff),
            m_target=float(m_target),
            achieved_peak=float(achieved_peak),
            num_clusters=len(c_clamped),
            entropy_norm=float(entropy_norm),
            _f0=f0,
            _denom=denom,
        )

    @classmethod
    def build_adaptive(
        cls,
        centers: Sequence[float],
        weights: Sequence[float],
        entropy_norm: float,
        *,
        alpha_base: float = ALPHA_BASE,
        beta_k: float = BETA_K,
        beta_h: float = BETA_H,
        m_min: float = M_MIN,
        m_max: float = M_MAX,
        sigma_min: float = SIGMA_MIN,
        sigma_max: float = SIGMA_MAX,
    ) -> "AdaptiveAxisWarp1D":
        """Build the adaptive warp: alpha_eff = f(K, H), sigma_eff solved for M_target(H).

        Steps:
          1. K = len(centers); alpha_eff = alpha_eff_policy(K, H).
          2. Feasibility guard: raise alpha_eff so that 1 + alpha_eff * w_max
             >= 1.02 * M_target (the sigma -> 0 peak limit), guaranteeing the
             sigma solve is feasible.
          3. sigma_eff = largest sigma in [sigma_min, sigma_max] with exact
             max_i F'(c_i) >= M_target (bisection keeps the feasible side).
        """
        if not centers or len(centers) != len(weights):
            raise ValueError("centers and weights must be non-empty and same length")
        k = len(centers)
        h = min(1.0, max(0.0, float(entropy_norm)))
        w_arr = np.asarray(weights, dtype=np.float64)
        w_sum = float(w_arr.sum())
        if w_sum <= 0.0:
            raise ValueError("weights sum must be positive")
        w_max = float(w_arr.max()) / w_sum

        m_target = m_target_policy(h, m_min=m_min, m_max=m_max)
        a_eff = alpha_eff_policy(k, h, alpha_base=alpha_base, beta_k=beta_k, beta_h=beta_h)
        # Feasibility guard: even at sigma -> 0 the peak is 1 + alpha_eff * w_max.
        a_feasible_min = (1.02 * m_target - 1.0) / max(w_max, 1e-12)
        if a_eff < a_feasible_min:
            a_eff = a_feasible_min

        c_clamped = [float(min(1.0, max(0.0, c))) for c in centers]
        w_norm = [float(w / w_sum) for w in w_arr]
        s_eff, achieved = solve_sigma_for_peak(
            c_clamped, w_norm, a_eff, m_target, sigma_min=sigma_min, sigma_max=sigma_max
        )
        return cls.build(
            c_clamped,
            w_norm,
            alpha=a_eff,
            sigma=s_eff,
            alpha_eff=a_eff,
            sigma_eff=s_eff,
            m_target=m_target,
            achieved_peak=achieved,
            entropy_norm=h,
        )

    # -- forward / derivative ------------------------------------------------

    def forward_scalar(self, x: float) -> float:
        """Map original coordinate x in [0, 1] to warped coordinate F(x) in [0, 1]."""
        xc = min(1.0, max(0.0, float(x)))
        inv = 1.0 / (_SQRT2 * self.sigma)
        coeff = self.alpha * self.sigma * _SQRT_PI_2
        s = xc
        for c, w in zip(self.centers, self.weights):
            s += coeff * w * math.erf((xc - c) * inv)
        return min(1.0, max(0.0, (s - self._f0) / self._denom))

    def forward_array(self, xs: np.ndarray) -> np.ndarray:
        """Vectorized forward map for an array of coordinates in [0, 1]."""
        x = np.clip(np.asarray(xs, dtype=np.float64), 0.0, 1.0)
        inv = 1.0 / (_SQRT2 * self.sigma)
        coeff = self.alpha * self.sigma * _SQRT_PI_2
        s = x.copy()
        for c, w in zip(self.centers, self.weights):
            s += (coeff * w) * _erf_vec((x - c) * inv)
        return np.clip((s - self._f0) / self._denom, 0.0, 1.0)

    def deriv_scalar(self, x: float) -> float:
        """Exact local linear magnification F'(x) = d(x) / D."""
        xc = min(1.0, max(0.0, float(x)))
        inv_2s2 = 0.5 / (self.sigma * self.sigma)
        d = 1.0
        for c, w in zip(self.centers, self.weights):
            diff = xc - c
            d += self.alpha * w * math.exp(-diff * diff * inv_2s2)
        return d / self._denom

    def deriv_array(self, xs: np.ndarray) -> np.ndarray:
        """Vectorized exact derivative F'(x) = d(x) / D."""
        x = np.clip(np.asarray(xs, dtype=np.float64), 0.0, 1.0)
        inv_2s2 = 0.5 / (self.sigma * self.sigma)
        d = np.ones_like(x)
        for c, w in zip(self.centers, self.weights):
            diff = x - c
            d += (self.alpha * w) * np.exp(-(diff * diff) * inv_2s2)
        return d / self._denom

    # -- inverse --------------------------------------------------------------

    def inverse_scalar(self, u: float, tol: float = 1e-13, max_iter: int = 100) -> float:
        """Inverse F^{-1}(u) via safeguarded Newton-Raphson (Numerical Recipes ``rtsafe``).

        A Newton step is accepted only while it stays inside the bracket AND
        reduces ``|F(x) - u|`` fast enough (``|2*err| <= |prev_step * F'|``);
        otherwise bisection halves the bracket.  This guarantees convergence
        even for very steep adaptive foveae, where plain bracketed Newton can
        cycle forever by jumping across the root region (observed with
        alpha_eff ~ 23, sigma_eff ~ 0.086).
        """
        uc = min(1.0, max(0.0, float(u)))
        if uc <= 0.0:
            return 0.0
        if uc >= 1.0:
            return 1.0
        lo, hi = 0.0, 1.0
        x = uc
        prev_step = 1.0
        err = self.forward_scalar(x) - uc
        for _ in range(max_iter):
            if abs(err) <= tol:
                return x
            dfx = self.deriv_scalar(x)
            outside = ((x - hi) * dfx - err) * ((x - lo) * dfx - err) > 0.0
            slow = abs(2.0 * err) > abs(prev_step * dfx)
            if outside or slow:
                x_new = lo + 0.5 * (hi - lo)
            else:
                x_new = x - err / dfx
            if not (lo < x_new < hi):
                x_new = lo + 0.5 * (hi - lo)
            prev_step = abs(x_new - x)
            x = x_new
            err = self.forward_scalar(x) - uc
            if err < 0.0:
                lo = x
            else:
                hi = x
        return x

    def inverse_array(self, u_arr: np.ndarray, tol: float = 1e-13, max_iter: int = 100) -> np.ndarray:
        """Vectorized rtsafe inversion for coordinate arrays (same safeguards as scalar)."""
        u = np.clip(np.asarray(u_arr, dtype=np.float64), 0.0, 1.0)
        lo = np.zeros_like(u)
        hi = np.ones_like(u)
        x = np.where(u <= 0.0, 0.0, np.where(u >= 1.0, 1.0, u))
        err = self.forward_array(x) - u
        active = (np.abs(err) > tol) & (u > 0.0) & (u < 1.0)
        prev_step = np.ones_like(u)
        for _ in range(max_iter):
            if not bool(active.any()):
                break
            dfx = self.deriv_array(x)
            outside = (((x - hi) * dfx - err) * ((x - lo) * dfx - err)) > 0.0
            slow = np.abs(2.0 * err) > np.abs(prev_step * dfx)
            do_bisect = outside | slow
            x_newton = x - err / np.maximum(dfx, 1e-300)
            x_bisect = lo + 0.5 * (hi - lo)
            x_new = np.where(do_bisect, x_bisect, x_newton)
            inside = (x_new > lo) & (x_new < hi)
            x_new = np.where(inside, x_new, lo + 0.5 * (hi - lo))
            step = np.abs(x_new - x)
            x = np.where(active, x_new, x)
            prev_step = np.where(active, step, prev_step)
            err_new = self.forward_array(x) - u
            lo = np.where(active & (err_new < 0.0), x, lo)
            hi = np.where(active & (err_new > 0.0), x, hi)
            err = np.where(active, err_new, err)
            active = active & (np.abs(err) > tol)
        return np.clip(x, 0.0, 1.0)

    # -- magnification metrics -------------------------------------------------

    def peak_magnification(self, grid_size: int = 512) -> float:
        """True peak linear magnification: max of F' over cluster centers + fine grid."""
        xs = np.linspace(0.0, 1.0, int(grid_size))
        vals = self.deriv_array(xs)
        center_vals = np.asarray([self.deriv_scalar(c) for c in self.centers])
        return float(max(vals.max(), center_vals.max()))

    def min_magnification(self, grid_size: int = 512) -> float:
        """Minimum linear magnification (peripheral compression) over a fine grid."""
        xs = np.linspace(0.0, 1.0, int(grid_size))
        return float(self.deriv_array(xs).min())

    def foveal_coverage(self, thresh: float = 1.5, grid_size: int = 512) -> float:
        """Fraction of [0, 1] whose linear magnification F'(x) >= thresh."""
        xs = np.linspace(0.0, 1.0, int(grid_size))
        return float(np.mean(self.deriv_array(xs) >= thresh))


# ---------------------------------------------------------------------------
# 2D separable adaptive warp + letterbox geometry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AdaptiveFoveaWarp2D:
    """Separable 2D adaptive foveated density warp with letterbox geometry.

    The 2D Jacobian is diag(F_x'(x), F_y'(y)); the peak linear magnification
    (max singular value) is max(F_x', F_y') and the area magnification is the
    product F_x' * F_y'.  Each axis is built adaptively, so both axes guarantee
    peak >= M_target >= 2.5 at their top-weight cluster center.
    """

    warp_x: AdaptiveAxisWarp1D
    warp_y: AdaptiveAxisWarp1D
    orig_w: int
    orig_h: int
    target_w: int
    target_h: int
    content_w: int
    content_h: int
    pad_left: int
    pad_top: int

    @classmethod
    def build_adaptive(
        cls,
        orig_w: int,
        orig_h: int,
        peaks_norm01: Sequence[tuple[float, float, float]],
        entropy_norm: float,
        target_w: int = 1344,
        target_h: int = 768,
        **policy_kwargs: float,
    ) -> "AdaptiveFoveaWarp2D":
        """Build the adaptive 2D warp from clustered peaks [(cx, cy, weight), ...].

        ``peaks_norm01`` are model-predicted cluster centers in [0, 1]^2 with
        positive weights (e.g. from NMS + clustering of the pass-1 heatmap);
        ``entropy_norm`` is the pass-1 heatmap normalized entropy.  No
        ground-truth information is used anywhere.
        """
        if not peaks_norm01:
            peaks_norm01 = [(0.5, 0.5, 1.0)]
        cx = [float(p[0]) for p in peaks_norm01]
        cy = [float(p[1]) for p in peaks_norm01]
        w = [max(1e-6, float(p[2])) for p in peaks_norm01]
        wx = AdaptiveAxisWarp1D.build_adaptive(cx, w, entropy_norm, **policy_kwargs)
        wy = AdaptiveAxisWarp1D.build_adaptive(cy, w, entropy_norm, **policy_kwargs)

        scale = min(float(target_w) / float(orig_w), float(target_h) / float(orig_h))
        content_w = max(1, min(int(target_w), int(round(orig_w * scale))))
        content_h = max(1, min(int(target_h), int(round(orig_h * scale))))
        pad_left = (int(target_w) - content_w) // 2
        pad_top = (int(target_h) - content_h) // 2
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

    # -- coordinate maps (norm1000 <-> warped letterbox norm1000) -------------

    def orig_norm1000_to_warped_lb_norm1000(self, ox: float, oy: float) -> tuple[float, float]:
        """Forward: original norm1000 point -> warped letterbox norm1000 point."""
        u = self.warp_x.forward_scalar(ox / 1000.0)
        v = self.warp_y.forward_scalar(oy / 1000.0)
        px = self.pad_left + u * float(self.content_w)
        py = self.pad_top + v * float(self.content_h)
        return (
            min(1000.0, max(0.0, (px / float(self.target_w)) * 1000.0)),
            min(1000.0, max(0.0, (py / float(self.target_h)) * 1000.0)),
        )

    def warped_lb_norm1000_to_orig_norm1000(self, lx: float, ly: float) -> tuple[float, float]:
        """Inverse: warped letterbox norm1000 point -> original norm1000 point."""
        px = (float(lx) / 1000.0) * float(self.target_w)
        py = (float(ly) / 1000.0) * float(self.target_h)
        u = min(1.0, max(0.0, (px - float(self.pad_left)) / float(self.content_w)))
        v = min(1.0, max(0.0, (py - float(self.pad_top)) / float(self.content_h)))
        ox = self.warp_x.inverse_scalar(u) * 1000.0
        oy = self.warp_y.inverse_scalar(v) * 1000.0
        return (min(1000.0, max(0.0, ox)), min(1000.0, max(0.0, oy)))

    def forward_2d(self, x01: float, y01: float) -> tuple[float, float]:
        """Forward map in normalized [0, 1]^2 coordinates (no letterbox)."""
        return self.warp_x.forward_scalar(x01), self.warp_y.forward_scalar(y01)

    def inverse_2d(self, u01: float, v01: float) -> tuple[float, float]:
        """Inverse map in normalized [0, 1]^2 coordinates (no letterbox)."""
        return self.warp_x.inverse_scalar(u01), self.warp_y.inverse_scalar(v01)

    # -- Jacobian / magnification metrics --------------------------------------

    def jacobian_at(self, x01: float, y01: float) -> tuple[float, float]:
        """2D Jacobian diagonal (F_x'(x), F_y'(y)) at a normalized point."""
        return self.warp_x.deriv_scalar(x01), self.warp_y.deriv_scalar(y01)

    def peak_linear_magnification(self, grid_size: int = 256) -> float:
        """Peak linear magnification = max singular value of J over centers + grid."""
        return max(self.warp_x.peak_magnification(grid_size), self.warp_y.peak_magnification(grid_size))

    def magnification_profile(self, grid_size: int = 64) -> dict[str, float]:
        """Summary Jacobian metrics over a grid_size x grid_size normalized grid.

        Returns peak/mean/min linear magnification (max singular value of the
        diagonal Jacobian), mean area magnification (det J), and the fraction
        of the grid with linear magnification >= 1.5 (foveal coverage).
        """
        xs = np.linspace(0.0, 1.0, int(grid_size))
        gx = self.warp_x.deriv_array(xs)
        gy = self.warp_y.deriv_array(xs)
        lin = np.maximum(gx[:, None], gy[None, :])       # max singular value
        area = gx[:, None] * gy[None, :]                 # det J
        return {
            "peak_linear_mag": float(lin.max()),
            "mean_linear_mag": float(lin.mean()),
            "min_linear_mag": float(lin.min()),
            "mean_area_mag": float(area.mean()),
            "peak_area_mag": float(area.max()),
            "foveal_coverage_frac_ge1_5x": float(np.mean(lin >= 1.5)),
        }


# ---------------------------------------------------------------------------
# Model-side heatmap -> clusters pipeline (compact re-implementation)
# ---------------------------------------------------------------------------

def extract_nms_peaks(attn_2d: np.ndarray, k: int = 5, radius: int = 1) -> list[tuple[int, int, float]]:
    """Greedy 2D NMS local maxima on a [grid_h, grid_w] probability heatmap.

    Returns up to k peaks as (grid_y, grid_x, prob), highest probability first.
    Uses only the model-predicted heatmap (zero GT peeking).
    """
    grid_h, grid_w = attn_2d.shape
    work = np.asarray(attn_2d, dtype=np.float64).copy()
    peaks: list[tuple[int, int, float]] = []
    for _ in range(int(k)):
        flat_idx = int(np.argmax(work))
        val = float(work.flat[flat_idx])
        if val <= -1.0:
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


def cluster_peaks_norm01(
    peaks_norm01: Sequence[tuple[float, float, float]],
    rel_thresh: float = 0.20,
    merge_radius: float = 0.12,
    max_clusters: int = 3,
) -> list[tuple[float, float, float]]:
    """Cluster NMS peaks into up to ``max_clusters`` foci (zero GT peeking).

    Filters peaks by relative probability >= rel_thresh * p_top1, merges peaks
    within merge_radius (Euclidean in [0, 1]^2) by probability-weighted
    centroid, and returns [(cx, cy, weight), ...] sorted by weight descending.
    Same algorithm as the v10 probe's `cluster_peaks_norm01`.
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
            ccx = cl[0] / cl[2]
            ccy = cl[1] / cl[2]
            if math.hypot(float(px) - ccx, float(py) - ccy) <= merge_radius:
                cl[0] += float(px) * float(pw)
                cl[1] += float(py) * float(pw)
                cl[2] += float(pw)
                merged = True
                break
        if not merged and len(clusters) < max_clusters:
            clusters.append([float(px) * float(pw), float(py) * float(pw), float(pw)])
    out = [(cl[0] / cl[2], cl[1] / cl[2], cl[2]) for cl in clusters]
    out.sort(key=lambda t: t[2], reverse=True)
    return out


def heatmap_to_clusters(
    attn_2d: np.ndarray,
    k_nms: int = 5,
    nms_radius: int = 1,
    rel_thresh: float = 0.20,
    merge_radius: float = 0.12,
    max_clusters: int = 3,
) -> tuple[list[tuple[float, float, float]], float]:
    """Full model-side pipeline: heatmap -> NMS peaks -> clusters + entropy.

    Maps grid cells to [0, 1]^2 via cell centers ((gx + 0.5) / grid_w).  Returns
    (clusters, entropy_norm) where entropy_norm is the normalized Shannon
    entropy of the heatmap.  Only model-predicted quantities are used.
    """
    attn = np.asarray(attn_2d, dtype=np.float64)
    grid_h, grid_w = attn.shape
    entropy = normalized_entropy(attn)
    peaks = extract_nms_peaks(attn, k=k_nms, radius=nms_radius)
    peaks_norm01 = [
        ((gx + 0.5) / float(grid_w), (gy + 0.5) / float(grid_h), prob)
        for gy, gx, prob in peaks
    ]
    clusters = cluster_peaks_norm01(
        peaks_norm01, rel_thresh=rel_thresh, merge_radius=merge_radius, max_clusters=max_clusters
    )
    return clusters, entropy


def synth_heatmap(
    grid_h: int,
    grid_w: int,
    blobs: Sequence[tuple[float, float, float, float]],
    rng: np.random.Generator,
    noise: float = 0.002,
) -> np.ndarray:
    """Deterministic synthetic probability heatmap from Gaussian blobs.

    ``blobs`` entries are (cx01, cy01, sigma01, amplitude); a small seeded
    uniform noise floor is added, then the map is normalized to sum 1 so it
    behaves like a model pointer-attention distribution.
    """
    ys = (np.arange(grid_h, dtype=np.float64) + 0.5) / float(grid_h)
    xs = (np.arange(grid_w, dtype=np.float64) + 0.5) / float(grid_w)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    hm = np.full((grid_h, grid_w), float(noise), dtype=np.float64)
    for cx, cy, sigma, amp in blobs:
        hm += float(amp) * np.exp(
            -0.5 * (((gx - float(cx)) / float(sigma)) ** 2 + ((gy - float(cy)) / float(sigma)) ** 2)
        )
    hm += rng.uniform(0.0, float(noise), size=(grid_h, grid_w))
    total = float(hm.sum())
    if total <= 0.0:
        raise ValueError("heatmap sum must be positive")
    return hm / total
