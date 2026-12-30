#!/usr/bin/env python3
"""Zero-GT multi-peak clustering & adaptive NMS radius selector for 24x42 pointer heatmaps.

Target heatmaps are the Stage-A executioner pointer-attention distributions on the
M=1008 letterbox grid (grid_h=24, grid_w=42, 24*42=1008 cells). The module turns one
predicted heatmap into up to K focus points (foci) suitable for multi-peak FoveaFocus
density warps, using only the predicted heatmap itself -- no ground-truth information,
no learned parameters (param count = 0), fully deterministic.

Pipeline (see ``select_foci`` / ``MultiPeakNMS``):

1. **Normalize** the heatmap to a probability distribution ``p`` (softmax if logits).
2. **Entropy-based K selection**: normalized entropy
   ``H_norm = -sum(p * log p) / log(H*W)`` in [0, 1] maps to a target focus count
   ``K in {1, 2, 3}`` via two thresholds (default ``(0.45, 0.60)``, calibrated on
   prediction-only statistics of the v10 forensics validation set).
3. **Adaptive NMS radius selection**: the peak-suppression radius ``r`` (Chebyshev
   cell units) is selected from heatmap statistics, either by the half-max blob
   equivalent radius ``r_eq = sqrt(A / pi)`` (default) or by a Calinski-Harabasz
   search over candidate radii.
4. **Greedy cell-level NMS** extracts up to ``K`` seed peaks, suppressing the
   ``(2r+1) x (2r+1)`` Chebyshev block around each selected peak (same square-window
   convention as the v10 probe's ``extract_nms_peaks``) and dropping seeds below
   ``seed_rel_thresh * p_top1``.
5. **Connected-component centroid refinement**: all cells are Voronoi-partitioned
   among the seeds (nearest seed in cell-index Euclidean distance, ties to the
   earliest seed), so refinement regions are disjoint by construction and focus
   masses always sum to <= 1. Each seed is then refined to the probability-weighted
   centroid of the connected component (8-connectivity) of
   ``{cells assigned to the seed} & {p >= refine_rel * seed_value}`` containing it
   (half-max core by default), giving sub-cell focus locations.
6. **Merge**: foci closer than ``merge_radius_norm01`` (Euclidean in normalized
   [0, 1]^2 coordinates) are merged mass-weighted; the result is capped at ``K``.

Coordinate conventions
----------------------
- Cell ``(gy, gx)`` center in normalized coordinates: ``x = (gx + 0.5) / W``,
  ``y = (gy + 0.5) / H`` (matches the probe's letterbox mapping with sub-patch 0.5).
- NMS radii, Voronoi assignment, and centroid errors are expressed in *cell-index*
  units (Euclidean on ``(gy, gx)``), where cells are uniform; normalized-coordinate
  distances are used only for the final merge step (probe-consistent).

The module accepts ``numpy.ndarray`` or ``torch.Tensor`` inputs (torch is imported
lazily, only when a tensor is passed or the batched torch entropy helper is used).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

__all__ = [
    "GRID_H",
    "GRID_W",
    "DEFAULT_ENTROPY_THRESHOLDS",
    "DEFAULT_RADIUS_CANDIDATES",
    "Focus",
    "Component",
    "PeakSelection",
    "normalize_heatmap",
    "normalized_entropy",
    "normalized_entropy_batch_torch",
    "select_k_from_entropy",
    "connected_components",
    "label_components",
    "greedy_nms_peaks",
    "estimate_halfmax_radius",
    "select_nms_radius",
    "refine_seeds_voronoi",
    "merge_foci",
    "select_foci",
    "MultiPeakNMS",
]

# Default pointer-heatmap grid (M=1008 = 24 x 42).
GRID_H = 24
GRID_W = 42

# Entropy thresholds (t1, t2): H_norm < t1 -> K=1, < t2 -> K=2, else K=3.
# Calibrated on prediction-only fields (s1_entropy_norm vs fovea_num_clusters) of the
# read-only v10 forensics validation JSONL (n=1581): agreement 0.781, MAE 0.244, and
# consistent with the observed multi-cluster rate per entropy quintile
# (Q3~21%, Q4~60%, Q5~92%).
DEFAULT_ENTROPY_THRESHOLDS: tuple[float, float] = (0.45, 0.60)

# Candidate NMS suppression radii in Chebyshev cell units.
DEFAULT_RADIUS_CANDIDATES: tuple[int, ...] = (1, 2, 3)

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Focus:
    """One selected focus point (refined cluster centroid).

    Attributes:
        x: Normalized [0, 1] column coordinate, cell-center convention ``(cx + 0.5) / W``.
        y: Normalized [0, 1] row coordinate, cell-center convention ``(cy + 0.5) / H``.
        cx: Refined centroid column in cell-index units (float).
        cy: Refined centroid row in cell-index units (float).
        mass: Probability mass of the refined connected component (disjoint across
            foci before merging, so pre-merge masses sum to <= 1).
        peak_value: Probability value of the originating NMS seed peak.
        n_cells: Number of cells in the refined connected component.
    """

    x: float
    y: float
    cx: float
    cy: float
    mass: float
    peak_value: float
    n_cells: int


@dataclass(frozen=True)
class Component:
    """Statistics of one connected component of a thresholded heatmap."""

    label: int
    n_cells: int
    mass: float
    cy: float  # probability-weighted centroid row (cell-index units)
    cx: float  # probability-weighted centroid column (cell-index units)
    peak_value: float
    peak_gy: int
    peak_gx: int


@dataclass(frozen=True)
class PeakSelection:
    """Full result of the multi-peak selection pipeline for one heatmap.

    Attributes:
        foci: Selected foci sorted by descending mass (at most ``k_target``).
        k_target: Entropy-selected target focus count K in {1, 2, 3} (a cap; the
            actual number of foci may be smaller after seed filtering/merging).
        entropy_norm: Normalized entropy of the heatmap in [0, 1].
        nms_radius: Selected NMS suppression radius in Chebyshev cell units.
        seed_peaks: Greedy-NMS seed peaks as ``(gy, gx, value)`` in selection order.
        num_components: Number of connected components at
            ``seed_rel_thresh * p_max`` (diagnostic).
    """

    foci: tuple[Focus, ...]
    k_target: int
    entropy_norm: float
    nms_radius: int
    seed_peaks: tuple[tuple[int, int, float], ...]
    num_components: int


# ---------------------------------------------------------------------------
# Input handling / normalization / entropy
# ---------------------------------------------------------------------------


def _to_numpy(x: object) -> np.ndarray:
    """Convert ndarray / torch.Tensor / array-like to a numpy array (lazy torch)."""
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach") and hasattr(x, "cpu"):  # torch.Tensor without importing torch
        return x.detach().cpu().numpy()  # type: ignore[union-attr]
    return np.asarray(x)


def normalize_heatmap(heatmap: object, *, from_logits: bool = False) -> np.ndarray:
    """Normalize a 2D heatmap to a probability distribution (float64, sums to 1).

    Args:
        heatmap: 2D array-like or torch.Tensor of shape ``(H, W)``.
        from_logits: If True, apply a numerically stable softmax; otherwise negative
            values are clipped to 0 and the result is divided by its sum. An all-zero
            (or sum<=0) input falls back to the uniform distribution.

    Returns:
        ``(H, W)`` float64 probability distribution.

    Raises:
        ValueError: If the input is not 2D or contains non-finite values.
    """
    arr = np.asarray(_to_numpy(heatmap), dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D heatmap, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("heatmap contains non-finite values (NaN/inf)")
    if from_logits:
        z = arr - float(arr.max())
        e = np.exp(z)
        return e / float(e.sum())
    p = np.clip(arr, 0.0, None)
    s = float(p.sum())
    if s <= 0.0:
        return np.full(arr.shape, 1.0 / float(arr.size), dtype=np.float64)
    return p / s


def normalized_entropy(p: np.ndarray) -> float:
    """Normalized Shannon entropy ``H(p) / log(N)`` in [0, 1] of a distribution.

    ``H_norm = 0`` for a single-cell spike, ``H_norm = 1`` for the uniform
distribution over all ``N = H*W`` cells. The input is defensively renormalized.

    Raises:
        ValueError: If the distribution has zero total mass.
    """
    arr = np.asarray(p, dtype=np.float64)
    s = float(arr.sum())
    if s <= 0.0:
        raise ValueError("entropy is undefined for a zero-mass heatmap")
    arr = arr / s
    n = arr.size
    if n <= 1:
        return 0.0
    h = -float((arr * np.log(np.clip(arr, _EPS, None))).sum()) / math.log(float(n))
    return min(1.0, max(0.0, h))


def normalized_entropy_batch_torch(x: object, *, from_logits: bool = False):
    """Vectorized normalized entropy over a batch, in PyTorch.

    Args:
        x: ``[B, N]`` or ``[B, H, W]`` torch.Tensor (or array-like) of logits or
            probabilities.
        from_logits: If True, apply log-softmax over the flattened cell dim.

    Returns:
        torch.Tensor of shape ``[B]`` with normalized entropies in [0, 1].
    """
    import torch  # lazy import: module works without torch installed

    t = x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(_to_numpy(x)))
    t = t.to(torch.float64)
    flat = t.reshape(t.shape[0], -1)
    if from_logits:
        log_p = flat - torch.logsumexp(flat, dim=-1, keepdim=True)
        p = torch.exp(log_p)
    else:
        p = torch.clamp(flat, min=0.0)
        s = p.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(p, 1.0 / p.shape[-1])
        p = torch.where(s > 0, p / torch.clamp(s, min=_EPS), uniform)
        log_p = torch.log(torch.clamp(p, min=_EPS))
    n = flat.shape[-1]
    h = -(p * log_p).sum(dim=-1) / math.log(float(n))
    return torch.clamp(h, 0.0, 1.0)


def select_k_from_entropy(
    entropy_norm: float,
    thresholds: Sequence[float] = DEFAULT_ENTROPY_THRESHOLDS,
) -> int:
    """Map normalized entropy to a target focus count K in {1, 2, 3}.

    ``K = 1`` if ``e < t1``, ``K = 2`` if ``t1 <= e < t2``, else ``K = 3``.

    Raises:
        ValueError: If ``thresholds`` is not a pair ``(t1, t2)`` with
            ``0 <= t1 < t2 <= 1``.
    """
    if len(thresholds) != 2:
        raise ValueError("thresholds must be a (t1, t2) pair")
    t1, t2 = float(thresholds[0]), float(thresholds[1])
    if not (0.0 <= t1 < t2 <= 1.0):
        raise ValueError(f"require 0 <= t1 < t2 <= 1, got ({t1}, {t2})")
    e = min(1.0, max(0.0, float(entropy_norm)))
    if e < t1:
        return 1
    if e < t2:
        return 2
    return 3


# ---------------------------------------------------------------------------
# Connected components (pure NumPy union-find, deterministic labeling)
# ---------------------------------------------------------------------------


def connected_components(mask: np.ndarray, *, connectivity: int = 8) -> np.ndarray:
    """Label connected components of a boolean mask (union-find, raster-order labels).

    Args:
        mask: 2D boolean array.
        connectivity: 8 (default) or 4 connectivity.

    Returns:
        int32 label array of the same shape; ``-1`` for False cells, otherwise
        component ids ``0..C-1`` assigned in raster order of first occurrence
        (deterministic across runs).

    Raises:
        ValueError: If ``connectivity`` not in {4, 8} or mask not 2D.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"expected a 2D mask, got shape {m.shape}")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    h, w = m.shape
    labels = np.full((h, w), -1, dtype=np.int32)
    n = int(m.sum())
    if n == 0:
        return labels

    idx = np.full((h, w), -1, dtype=np.int64)
    idx[m] = np.arange(n, dtype=np.int64)
    parent = list(range(n))

    def find(a: int) -> int:
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:  # path compression
            parent[a], a = root, parent[a]
        return root

    # Neighbor offsets: each unordered adjacent pair is visited exactly once.
    offsets = [(0, 1), (1, 0)] + ([(1, 1), (1, -1)] if connectivity == 8 else [])
    for dy, dx in offsets:
        ys = slice(max(0, -dy), h - max(0, dy))
        xs = slice(max(0, -dx), w - max(0, dx))
        a = idx[ys, xs]
        b = idx[ys.start + dy : ys.stop + dy, xs.start + dx : xs.stop + dx]
        valid = (a >= 0) & (b >= 0)
        for ia, ib in zip(a[valid].tolist(), b[valid].tolist()):
            ra, rb = find(ia), find(ib)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

    # Deterministic compact relabeling in raster order of first occurrence.
    flat_idx = idx[m]
    roots = np.array([find(int(i)) for i in flat_idx], dtype=np.int64)
    remap: dict[int, int] = {}
    compact = np.empty(n, dtype=np.int32)
    for pos in range(n):
        r = int(roots[pos])
        if r not in remap:
            remap[r] = len(remap)
        compact[pos] = remap[r]
    labels[m] = compact
    return labels


def label_components(
    p: np.ndarray,
    rel_thresh: float,
    *,
    connectivity: int = 8,
) -> tuple[np.ndarray, list[Component]]:
    """Threshold a heatmap at ``rel_thresh * p.max()`` and label connected components.

    Args:
        p: 2D probability heatmap.
        rel_thresh: Relative threshold in ``[0, 1]``; cells with
            ``p >= rel_thresh * p.max()`` are active. ``rel_thresh=0`` activates all
            cells with ``p > 0`` when ``p.max() > 0``.
        connectivity: 8 (default) or 4.

    Returns:
        ``(labels, components)``: the int32 label array (see
        :func:`connected_components`) and per-component statistics with
        probability-weighted centroids in cell-index units.
    """
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D heatmap, got shape {arr.shape}")
    if not (0.0 <= float(rel_thresh) <= 1.0):
        raise ValueError("rel_thresh must be in [0, 1]")
    pmax = float(arr.max())
    if pmax <= 0.0:
        return np.full(arr.shape, -1, dtype=np.int32), []
    mask = arr >= float(rel_thresh) * pmax if rel_thresh > 0.0 else arr > 0.0
    labels = connected_components(mask, connectivity=connectivity)
    n_comp = int(labels.max()) + 1
    if n_comp == 0:
        return labels, []

    ys, xs = np.nonzero(mask)
    lab = labels[ys, xs].astype(np.int64)
    w = arr[ys, xs]
    mass = np.bincount(lab, weights=w, minlength=n_comp)
    cy = np.bincount(lab, weights=w * ys, minlength=n_comp) / np.maximum(mass, _EPS)
    cx = np.bincount(lab, weights=w * xs, minlength=n_comp) / np.maximum(mass, _EPS)
    counts = np.bincount(lab, minlength=n_comp)

    components: list[Component] = []
    for c in range(n_comp):
        sel = lab == c
        local = int(np.argmax(arr[ys[sel], xs[sel]]))
        components.append(
            Component(
                label=c,
                n_cells=int(counts[c]),
                mass=float(mass[c]),
                cy=float(cy[c]),
                cx=float(cx[c]),
                peak_value=float(arr[ys[sel][local], xs[sel][local]]),
                peak_gy=int(ys[sel][local]),
                peak_gx=int(xs[sel][local]),
            )
        )
    return labels, components


# ---------------------------------------------------------------------------
# Greedy NMS and adaptive radius selection
# ---------------------------------------------------------------------------


def _suppression_offsets(radius: int) -> list[tuple[int, int]]:
    """Chebyshev (square) suppression block offsets for the given radius."""
    r = int(radius)
    return [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]


def greedy_nms_peaks(
    p: np.ndarray,
    k: int,
    radius: int,
    *,
    min_rel_value: float = 0.0,
) -> list[tuple[int, int, float]]:
    """Greedy 2D NMS local maxima on a probability heatmap.

    Repeatedly takes the argmax cell (ties broken by raster order, deterministic),
    suppresses the ``(2*radius+1) x (2*radius+1)`` Chebyshev block around it (the
    same square-window convention as the v10 probe's ``extract_nms_peaks``), and
    stops after ``k`` peaks, when the remaining mass is zero, or when the candidate
    value drops below ``min_rel_value * value_of_first_peak``.

    Args:
        p: 2D probability heatmap (non-negative).
        k: Maximum number of peaks (``k <= 0`` returns ``[]``).
        radius: Suppression radius in Chebyshev cell units (``>= 0``).
        min_rel_value: Relative seed filter in ``[0, 1]``.

    Returns:
        List of ``(gy, gx, value)`` in selection order (descending value).
    """
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D heatmap, got shape {arr.shape}")
    if k <= 0 or float(arr.max()) <= 0.0:
        return []
    if radius < 0:
        raise ValueError("radius must be >= 0")
    if not (0.0 <= float(min_rel_value) <= 1.0):
        raise ValueError("min_rel_value must be in [0, 1]")

    h, w = arr.shape
    work = arr.copy()
    offsets = _suppression_offsets(int(radius))
    peaks: list[tuple[int, int, float]] = []
    first_val = 0.0
    for _ in range(int(k)):
        flat = int(np.argmax(work))
        val = float(work.flat[flat])
        if val <= 0.0:
            break
        if peaks and val < float(min_rel_value) * first_val:
            break
        gy, gx = divmod(flat, w)
        if not peaks:
            first_val = val
        peaks.append((gy, gx, val))
        for dy, dx in offsets:
            yy, xx = gy + dy, gx + dx
            if 0 <= yy < h and 0 <= xx < w:
                work[yy, xx] = -1.0
    return peaks


def estimate_halfmax_radius(p: np.ndarray, *, rel: float = 0.5) -> float:
    """Equivalent radius (cell units) of the top peak's half-max blob.

    Takes the connected component of ``{p >= rel * p.max()}`` containing the global
    argmax cell and returns ``r_eq = sqrt(A / pi)`` for its area ``A`` in cells.
    A single-cell peak gives ``r_eq = sqrt(1/pi) ~ 0.56``; a 5x5 plateau gives
    ``r_eq ~ 2.82``. Snapping ``r_eq`` to a Chebyshev candidate radius ``r`` always
    yields a suppression block ``(2r+1)^2 >= A``, i.e. the block conservatively
    covers the blob.

    Raises:
        ValueError: If ``rel`` not in ``(0, 1]`` or the heatmap has zero max.
    """
    arr = np.asarray(p, dtype=np.float64)
    if not (0.0 < float(rel) <= 1.0):
        raise ValueError("rel must be in (0, 1]")
    pmax = float(arr.max())
    if pmax <= 0.0:
        raise ValueError("half-max radius undefined for a zero heatmap")
    flat = int(np.argmax(arr))
    gy, gx = divmod(flat, arr.shape[1])
    mask = arr >= float(rel) * pmax
    labels = connected_components(mask)
    lab = int(labels[gy, gx])
    area = int((labels == lab).sum())
    return math.sqrt(area / math.pi)


def _round_half_up(x: float) -> int:
    """Deterministic round-half-up (avoids Python's banker's rounding)."""
    return int(math.floor(float(x) + 0.5))


def _calinski_harabasz(
    p: np.ndarray,
    peaks: Sequence[tuple[int, int, float]],
    *,
    active_rel: float = 0.10,
) -> float:
    """Weighted Calinski-Harabasz score of a Voronoi partition induced by peaks.

    Active cells (``p >= active_rel * p.max()``) are assigned to their nearest peak
    (Euclidean, cell-index units) and scored with probability weights:
    ``CH = [B / (k - 1)] / [W / (n - k)]``. Returns ``-inf`` when fewer than 2 peaks
    or too few active cells, ``+inf`` for a degenerate zero within-cluster scatter
    with positive between-cluster scatter.
    """
    k = len(peaks)
    if k < 2:
        return -math.inf
    arr = np.asarray(p, dtype=np.float64)
    pmax = float(arr.max())
    if pmax <= 0.0:
        return -math.inf
    active = arr >= float(active_rel) * pmax
    ys, xs = np.nonzero(active)
    n = len(ys)
    if n <= k:
        return -math.inf
    w = arr[ys, xs]
    coords = np.stack([ys, xs], axis=1).astype(np.float64)
    pk = np.array([(gy, gx) for gy, gx, _ in peaks], dtype=np.float64)
    d2 = ((coords[:, None, :] - pk[None, :, :]) ** 2).sum(-1)
    assign = np.argmin(d2, axis=1)
    mu = (w[:, None] * coords).sum(0) / float(w.sum())
    b_ss = 0.0
    w_ss = 0.0
    for c in range(k):
        sel = assign == c
        if not bool(sel.any()):
            continue
        wc = float(w[sel].sum())
        muc = (w[sel][:, None] * coords[sel]).sum(0) / wc
        diff = coords[sel] - muc
        w_ss += float((w[sel] * (diff**2).sum(1)).sum())
        b_ss += wc * float(((muc - mu) ** 2).sum())
    if w_ss <= 0.0:
        return math.inf if b_ss > 0.0 else 0.0
    return (b_ss / (k - 1)) / (w_ss / (n - k))


def select_nms_radius(
    p: np.ndarray,
    candidates: Sequence[int] = DEFAULT_RADIUS_CANDIDATES,
    *,
    method: str = "halfmax",
    k_target: int = 3,
) -> int:
    """Select the NMS peak-suppression radius (Chebyshev cell units) from the heatmap.

    Args:
        p: 2D probability heatmap.
        candidates: Non-empty candidate radii (ints ``>= 0``); the result is always
            one of these values.
        method: ``"halfmax"`` (default) rounds the half-max equivalent radius
            ``sqrt(A/pi)`` of the top peak's blob (half-up) and snaps to the nearest
            candidate (ties -> smaller); the resulting square block conservatively
            covers the blob. ``"ch_search"`` evaluates every candidate by running
            greedy NMS with ``k_target`` peaks and scoring the induced Voronoi
            partition with the weighted Calinski-Harabasz index (argmax; ties and
            all-``-inf`` cases -> smallest candidate).
        k_target: Peak cap used by the ``"ch_search"`` method (ignored by
            ``"halfmax"``; with ``k_target <= 1`` the radius is irrelevant and the
            smallest candidate is returned).

    Returns:
        The selected radius, always a member of ``candidates``.

    Raises:
        ValueError: For empty/invalid candidates or unknown method.
    """
    cands = sorted({int(c) for c in candidates})
    if not cands or cands[0] < 0:
        raise ValueError("candidates must be a non-empty set of ints >= 0")
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D heatmap, got shape {arr.shape}")
    if method not in ("halfmax", "ch_search"):
        raise ValueError(f"unknown method {method!r}")
    if method == "ch_search" and int(k_target) <= 1:
        return cands[0]
    if float(arr.max()) <= 0.0:
        return cands[0]

    if method == "halfmax":
        r_eq = estimate_halfmax_radius(arr)
        r_round = min(max(_round_half_up(r_eq), cands[0]), cands[-1])
        # Snap to nearest candidate; ties resolve to the smaller radius.
        return min(cands, key=lambda c: (abs(c - r_round), c))

    best_r = cands[0]
    best_score = -math.inf
    for c in cands:
        peaks = greedy_nms_peaks(arr, k=int(k_target), radius=c)
        score = _calinski_harabasz(arr, peaks)
        if score > best_score:
            best_score = score
            best_r = c
    return best_r


# ---------------------------------------------------------------------------
# Centroid refinement (Voronoi-partitioned) and focus merging
# ---------------------------------------------------------------------------


def refine_seeds_voronoi(
    p: np.ndarray,
    seeds: Sequence[tuple[int, int, float]],
    *,
    rel: float = 0.5,
    connectivity: int = 8,
) -> list[tuple[float, float, float, int]]:
    """Refine NMS seeds to disjoint connected-component probability centroids.

    All cells are Voronoi-partitioned among the seeds (nearest seed in cell-index
    Euclidean distance, ties broken toward the earliest seed), so the refinement
    regions are disjoint by construction and the returned masses sum to <= 1. For
    each seed ``i`` the refined component is the connected component containing the
    seed of ``{cells assigned to i} & {p >= rel * seed_value_i}`` (half-max core by
    default); its probability-weighted centroid gives a sub-cell focus location.

    Args:
        p: 2D probability heatmap.
        seeds: Seed peaks as ``(gy, gx, value)`` (e.g. from :func:`greedy_nms_peaks`).
        rel: Local refinement threshold relative to each seed value, in ``(0, 1]``.
        connectivity: 8 (default) or 4.

    Returns:
        One ``(cy, cx, mass, n_cells)`` tuple per seed, in seed order. A seed whose
        region is somehow empty falls back to its own cell.

    Raises:
        ValueError: If ``rel`` not in ``(0, 1]`` or a seed lies outside the heatmap.
    """
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D heatmap, got shape {arr.shape}")
    if not (0.0 < float(rel) <= 1.0):
        raise ValueError("rel must be in (0, 1]")
    h, w = arr.shape
    seeds = list(seeds)
    if not seeds:
        return []
    for gy, gx, _ in seeds:
        if not (0 <= gy < h and 0 <= gx < w):
            raise ValueError(f"seed ({gy}, {gx}) outside heatmap shape {arr.shape}")

    ys, xs = np.mgrid[0:h, 0:w]
    coords = np.stack([ys.ravel(), xs.ravel()], axis=1).astype(np.float64)
    pk = np.array([(gy, gx) for gy, gx, _ in seeds], dtype=np.float64)
    d2 = ((coords[:, None, :] - pk[None, :, :]) ** 2).sum(-1)
    assign = np.argmin(d2, axis=1).reshape(h, w)

    out: list[tuple[float, float, float, int]] = []
    for i, (gy, gx, val) in enumerate(seeds):
        region = (assign == i) & (arr >= float(rel) * float(val))
        labels = connected_components(region, connectivity=connectivity)
        lab = int(labels[gy, gx])
        if lab < 0:  # pragma: no cover - seed always satisfies region for rel <= 1
            out.append((float(gy), float(gx), float(val), 1))
            continue
        cy_i, cx_i = np.nonzero(labels == lab)
        ws = arr[cy_i, cx_i]
        mass = float(ws.sum())
        if mass <= 0.0:  # pragma: no cover - defensive
            out.append((float(gy), float(gx), float(val), 1))
            continue
        cy = float((ws * cy_i).sum() / mass)
        cx = float((ws * cx_i).sum() / mass)
        out.append((cy, cx, mass, int(len(cy_i))))
    return out


def merge_foci(
    foci: Sequence[Focus],
    merge_radius_norm01: float,
) -> list[Focus]:
    """Greedily merge foci closer than ``merge_radius_norm01`` (normalized [0,1]^2).

    Foci are processed in descending mass order; each focus is absorbed into the
    first existing cluster whose current mass-weighted centroid lies within the
    merge radius (Euclidean on normalized ``(x, y)``), updating the cluster centroid
    mass-weighted. Returns clusters sorted by descending mass.
    """
    if merge_radius_norm01 < 0.0:
        raise ValueError("merge_radius_norm01 must be >= 0")
    clusters: list[list[float]] = []  # [sum_w_x, sum_w_y, sum_w_cx, sum_w_cy, mass, peak_max, n_cells]
    for f in sorted(foci, key=lambda t: -t.mass):
        absorbed = False
        for cl in clusters:
            cl_x = cl[0] / cl[4]
            cl_y = cl[1] / cl[4]
            if math.hypot(f.x - cl_x, f.y - cl_y) <= float(merge_radius_norm01):
                cl[0] += f.x * f.mass
                cl[1] += f.y * f.mass
                cl[2] += f.cx * f.mass
                cl[3] += f.cy * f.mass
                cl[4] += f.mass
                cl[5] = max(cl[5], f.peak_value)
                cl[6] += f.n_cells
                absorbed = True
                break
        if not absorbed:
            clusters.append(
                [f.x * f.mass, f.y * f.mass, f.cx * f.mass, f.cy * f.mass, f.mass, f.peak_value, float(f.n_cells)]
            )
    out = [
        Focus(
            x=cl[0] / cl[4],
            y=cl[1] / cl[4],
            cx=cl[2] / cl[4],
            cy=cl[3] / cl[4],
            mass=cl[4],
            peak_value=cl[5],
            n_cells=int(cl[6]),
        )
        for cl in clusters
    ]
    out.sort(key=lambda t: -t.mass)
    return out


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def select_foci(
    heatmap: object,
    *,
    from_logits: bool = False,
    entropy_thresholds: Sequence[float] = DEFAULT_ENTROPY_THRESHOLDS,
    radius_candidates: Sequence[int] = DEFAULT_RADIUS_CANDIDATES,
    radius_method: str = "halfmax",
    seed_rel_thresh: float = 0.20,
    refine_rel: float = 0.5,
    merge_radius_norm01: float = 0.08,
    connectivity: int = 8,
) -> PeakSelection:
    """Run the full zero-GT multi-peak selection pipeline on one heatmap.

    Steps: normalize -> entropy -> K in {1,2,3} -> adaptive NMS radius -> greedy NMS
    seed peaks (<= K, value >= ``seed_rel_thresh * p_top1``) -> Voronoi-partitioned
    half-max connected-component centroid refinement (disjoint regions, masses sum
    to <= 1) -> mass-weighted merge of foci within ``merge_radius_norm01`` -> cap at
    K, sorted by descending mass.

    Args:
        heatmap: 2D ``(H, W)`` array-like or torch.Tensor (probabilities, or logits
            when ``from_logits=True``).
        from_logits: Apply softmax instead of clip+normalize.
        entropy_thresholds: ``(t1, t2)`` for K selection (see
            :func:`select_k_from_entropy`).
        radius_candidates: Candidate NMS radii in Chebyshev cell units.
        radius_method: ``"halfmax"`` or ``"ch_search"`` (see
            :func:`select_nms_radius`).
        seed_rel_thresh: Seed filter relative to the top-1 peak value, in ``[0, 1]``.
        refine_rel: Local refinement threshold relative to each seed value,
            in ``(0, 1]`` (0.5 = half-max).
        merge_radius_norm01: Merge radius in normalized [0, 1]^2 Euclidean distance.
        connectivity: Connected-component connectivity, 8 (default) or 4.

    Returns:
        :class:`PeakSelection` with up to K foci.
    """
    p = normalize_heatmap(heatmap, from_logits=from_logits)
    h, w = p.shape
    entropy = normalized_entropy(p)
    k_target = select_k_from_entropy(entropy, entropy_thresholds)
    radius = select_nms_radius(
        p, radius_candidates, method=radius_method, k_target=k_target
    )
    seeds = greedy_nms_peaks(p, k=k_target, radius=radius, min_rel_value=seed_rel_thresh)

    # Diagnostic: connected components at the seed filter threshold.
    _, comps = label_components(p, float(seed_rel_thresh), connectivity=connectivity)
    num_components = len(comps)

    foci: list[Focus] = []
    for (gy, gx, val), (cy, cx, mass, n_cells) in zip(
        seeds, refine_seeds_voronoi(p, seeds, rel=refine_rel, connectivity=connectivity)
    ):
        foci.append(
            Focus(
                x=(cx + 0.5) / float(w),
                y=(cy + 0.5) / float(h),
                cx=cx,
                cy=cy,
                mass=mass,
                peak_value=float(val),
                n_cells=n_cells,
            )
        )
    merged = merge_foci(foci, float(merge_radius_norm01))[:k_target]
    return PeakSelection(
        foci=tuple(merged),
        k_target=int(k_target),
        entropy_norm=float(entropy),
        nms_radius=int(radius),
        seed_peaks=tuple((int(gy), int(gx), float(v)) for gy, gx, v in seeds),
        num_components=int(num_components),
    )


class MultiPeakNMS:
    """Configurable multi-peak clustering & adaptive NMS selector (stateless calls).

    Holds the pipeline configuration and validates the expected grid shape
    (default 24x42). All configuration is fixed at construction; ``__call__`` is
    deterministic and free of global state.

    Example:
        >>> selector = MultiPeakNMS()
        >>> result = selector(predicted_heatmap_24x42)
        >>> centers_norm01 = [(f.x, f.y, f.mass) for f in result.foci]
    """

    def __init__(
        self,
        *,
        expected_shape: tuple[int, int] | None = (GRID_H, GRID_W),
        entropy_thresholds: Sequence[float] = DEFAULT_ENTROPY_THRESHOLDS,
        radius_candidates: Sequence[int] = DEFAULT_RADIUS_CANDIDATES,
        radius_method: str = "halfmax",
        seed_rel_thresh: float = 0.20,
        refine_rel: float = 0.5,
        merge_radius_norm01: float = 0.08,
        connectivity: int = 8,
    ) -> None:
        # Validate configuration eagerly by exercising the validators.
        select_k_from_entropy(0.0, entropy_thresholds)
        select_nms_radius(
            np.ones((2, 2)) / 4.0, radius_candidates, method=radius_method, k_target=2
        )
        if not (0.0 <= float(seed_rel_thresh) <= 1.0):
            raise ValueError("seed_rel_thresh must be in [0, 1]")
        if not (0.0 < float(refine_rel) <= 1.0):
            raise ValueError("refine_rel must be in (0, 1]")
        if float(merge_radius_norm01) < 0.0:
            raise ValueError("merge_radius_norm01 must be >= 0")
        if connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        self.expected_shape = expected_shape
        self.entropy_thresholds = tuple(float(t) for t in entropy_thresholds)
        self.radius_candidates = tuple(int(c) for c in radius_candidates)
        self.radius_method = str(radius_method)
        self.seed_rel_thresh = float(seed_rel_thresh)
        self.refine_rel = float(refine_rel)
        self.merge_radius_norm01 = float(merge_radius_norm01)
        self.connectivity = int(connectivity)

    def __call__(self, heatmap: object, *, from_logits: bool = False) -> PeakSelection:
        """Select foci for one heatmap; validates shape when ``expected_shape`` set."""
        arr = _to_numpy(heatmap)
        if self.expected_shape is not None and tuple(arr.shape) != tuple(self.expected_shape):
            raise ValueError(
                f"expected heatmap shape {self.expected_shape}, got {tuple(arr.shape)}"
            )
        return select_foci(
            heatmap,
            from_logits=from_logits,
            entropy_thresholds=self.entropy_thresholds,
            radius_candidates=self.radius_candidates,
            radius_method=self.radius_method,
            seed_rel_thresh=self.seed_rel_thresh,
            refine_rel=self.refine_rel,
            merge_radius_norm01=self.merge_radius_norm01,
            connectivity=self.connectivity,
        )


if __name__ == "__main__":  # pragma: no cover - smoke demo
    import json

    yy, xx = np.mgrid[0:GRID_H, 0:GRID_W]
    demo = np.exp(-((yy - 12.0) ** 2 + (xx - 10.0) ** 2) / (2 * 1.0**2)) + np.exp(
        -((yy - 12.0) ** 2 + (xx - 32.0) ** 2) / (2 * 1.0**2)
    )
    sel = MultiPeakNMS()(demo)
    print(
        json.dumps(
            {
                "k_target": sel.k_target,
                "entropy_norm": round(sel.entropy_norm, 4),
                "nms_radius": sel.nms_radius,
                "num_components": sel.num_components,
                "foci": [
                    {
                        "x": round(f.x, 4),
                        "y": round(f.y, 4),
                        "mass": round(f.mass, 4),
                        "n_cells": f.n_cells,
                    }
                    for f in sel.foci
                ],
            },
            indent=2,
        )
    )
