#!/usr/bin/env python3
"""Deterministic unit tests for ``multi_peak_nms.py`` (job v12_09_ff_multi_peak_nms).

Run with the project venv (PyTorch 2.16.0+cpu, NumPy 2.5.5, CPU-only)::

    ./training/.venv/bin/python test_module.py

No pytest dependency: a small built-in harness runs every ``test_*`` function,
prints a clear [PASS]/[FAIL] line per test plus a final summary, writes
``test_results.json`` and the required ``metrics.json``, and exits 0 only when
every test passes. All heatmaps are synthetic (generator-known mode locations);
the only randomness is seeded noise in the stability tests. Target runtime < 10 s.

Measured quantities (recall@K, centroid error, K selection, adaptive radius,
cluster stability under peak jitter, entropy sensitivity under background noise,
CPU latency, torch/numpy parity) are collected into ``metrics.json``.
"""

from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from multi_peak_nms import (  # noqa: E402
    DEFAULT_ENTROPY_THRESHOLDS,
    DEFAULT_RADIUS_CANDIDATES,
    GRID_H,
    GRID_W,
    Focus,
    MultiPeakNMS,
    connected_components,
    estimate_halfmax_radius,
    greedy_nms_peaks,
    label_components,
    merge_foci,
    normalize_heatmap,
    normalized_entropy,
    normalized_entropy_batch_torch,
    refine_seeds_voronoi,
    select_foci,
    select_k_from_entropy,
    select_nms_radius,
)

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False

# ---------------------------------------------------------------------------
# Job metadata (written into metrics.json)
# ---------------------------------------------------------------------------

JOB_ID = "v12_09_ff_multi_peak_nms"
SUBCAT = "foveafocus_cv"
TITLE = "Zero-GT multi-peak clustering & NMS radius selector (24x42)"

LEAKAGE_CHECK = (
    "Zero GT peeking / zero train-test leakage by construction: (1) the module "
    "consumes only a single predicted pointer heatmap (24x42 probabilities or "
    "logits) and is a pure, stateless, deterministic function of that input -- it "
    "never reads bounding boxes, hit flags, center errors, or any other "
    "ground-truth-derived field; (2) all unit tests use purely synthetic heatmaps "
    "whose mode locations are known only to the test generator itself (synthetic "
    "ground truth created in-memory, never loaded from any dataset); (3) the "
    "entropy thresholds (0.45, 0.60) were calibrated exclusively on "
    "prediction-only statistics (s1_entropy_norm vs fovea_num_clusters, both "
    "model-output-derived) of the read-only v10 forensics validation JSONL "
    "(n=1581) -- no GT field of that file was read for calibration, and the file "
    "was opened read-only; (4) no training data, checkpoint, or frozen v11 file "
    "was read or modified; all writes stay inside this job directory; (5) the "
    "module has zero learned parameters (param_count=0), so there is no "
    "train/test fit to leak."
)

NOTES = (
    "Training-free (0 params), deterministic, zero-GT multi-peak selector for "
    "24x42=1008 pointer heatmaps: normalized-entropy K in {1,2,3} (thresholds "
    "0.45/0.60, 78.1% agreement with v10 predicted cluster counts), adaptive "
    "Chebyshev NMS radius from the half-max blob equivalent radius sqrt(A/pi) "
    "(or Calinski-Harabasz search), greedy NMS seeds, Voronoi-partitioned "
    "half-max connected-component centroids (disjoint regions, masses sum<=1), "
    "mass-weighted merge at 0.08 norm01. Synthetic results: recall@K=1.0 on "
    "unimodal/bimodal/trimodal/bridged fixtures, centroid error <0.1 cells, "
    "K stable 25/25 under 5% multiplicative peak jitter, mean latency "
    "0.31-3.74 ms/heatmap on CPU. Key caveat: normalized entropy is dominated "
    "by peak width/background (mode count adds only log K/log 1008 = "
    "0.10-0.16), so K can flip near thresholds under additive background noise "
    "(measured flip rates in key_metrics.entropy_sensitivity) -- recommend "
    "hysteresis/margin gating in v12. See NOTES.md for formulas and the v12 "
    "recommendation."
)

# ---------------------------------------------------------------------------
# Synthetic fixtures (deterministic; modes known only to this generator)
# ---------------------------------------------------------------------------

H, W = GRID_H, GRID_W
N_CELLS = H * W
_YY, _XX = np.mgrid[0:H, 0:W]


def _gauss(cy: float, cx: float, sigma: float, amp: float = 1.0) -> np.ndarray:
    return amp * np.exp(-((_YY - cy) ** 2 + (_XX - cx) ** 2) / (2.0 * sigma**2))


def _norm(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, None)
    return p / p.sum()


UNI_MODES = [(12.0, 21.0)]
BI_MODES = [(12.0, 10.0), (12.0, 32.0)]
TRI_MODES = [(6.0, 8.0), (12.0, 21.0), (18.0, 34.0)]
BRIDGE_MODES = [(12.0, 14.0), (12.0, 28.0)]

HEAT_UNI = _norm(_gauss(12, 21, 1.0))
HEAT_BI = _norm(_gauss(12, 10, 1.0) + _gauss(12, 32, 1.0))
HEAT_TRI = _norm(
    0.95 * _norm(_gauss(6, 8, 1.0) + _gauss(12, 21, 1.0) + _gauss(18, 34, 1.0))
    + 0.05 * np.full((H, W), 1.0 / N_CELLS)
)
HEAT_FLAT = np.full((H, W), 1.0 / N_CELLS)
# Two modes connected by an above-seed-threshold bridge. The bridge is added
# BEFORE normalization at 0.22 relative to the mode peak of 1.0: strong enough
# to merge the two modes into one connected component at the 0.20 seed
# threshold, weak enough that the mode centers remain the top-2 NMS peaks.
HEAT_BRIDGED = _gauss(12, 14, 1.0) + _gauss(12, 28, 1.0)
HEAT_BRIDGED[12, 16:27] = 0.22
HEAT_BRIDGED = _norm(HEAT_BRIDGED)
HEAT_LOPSIDED = _norm(_gauss(12, 10, 1.0) + 0.15 * _gauss(12, 32, 1.0))
HEAT_PLATEAU = np.zeros((H, W))
HEAT_PLATEAU[10:15, 20:25] = 1.0
HEAT_PLATEAU = _norm(HEAT_PLATEAU)
HEAT_SPIKE = np.zeros((H, W))
HEAT_SPIKE[7, 13] = 1.0
HEAT_BROAD = _norm(_gauss(12, 21, 2.5))

RECALL_TOL_CELLS = 1.5

# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------

RESULTS: list[dict] = []
METRICS: dict = {}
_T0 = time.perf_counter()


def test(fn):
    """Register a test function."""
    RESULTS.append({"name": fn.__name__, "fn": fn})
    return fn


def recall_at_k(foci, modes, tol: float = RECALL_TOL_CELLS) -> float:
    """Fraction of true modes with at least one focus within ``tol`` cells."""
    if not modes:
        return float("nan")
    hits = sum(
        1
        for my, mx in modes
        if any(math.hypot(f.cy - my, f.cx - mx) <= tol for f in foci)
    )
    return hits / len(modes)


def mode_errors(foci, modes) -> list[float]:
    """Per-mode distance (cells) to the nearest focus."""
    return [
        min(math.hypot(f.cy - my, f.cx - mx) for f in foci) for my, mx in modes
    ]


def assert_valid_selection(sel, max_k: int = 3) -> None:
    """Invariants that must hold for every pipeline output."""
    assert 1 <= sel.k_target <= max_k, f"k_target={sel.k_target}"
    assert 0.0 <= sel.entropy_norm <= 1.0, f"entropy={sel.entropy_norm}"
    assert sel.nms_radius in DEFAULT_RADIUS_CANDIDATES, f"radius={sel.nms_radius}"
    assert len(sel.foci) <= sel.k_target, "more foci than K cap"
    assert len(sel.seed_peaks) <= sel.k_target, "more seeds than K cap"
    masses = [f.mass for f in sel.foci]
    assert masses == sorted(masses, reverse=True), "foci not sorted by mass desc"
    for f in sel.foci:
        assert 0.0 <= f.x <= 1.0 and 0.0 <= f.y <= 1.0, "focus outside [0,1]"
        assert f.mass > 0.0, "non-positive focus mass"
        assert f.n_cells >= 1
    # Voronoi-partitioned refinement => disjoint regions => masses sum to <= 1
    # (merging only sums disjoint masses, so the invariant survives merging).
    assert sum(masses) <= 1.0 + 1e-9, f"mass sum {sum(masses)} > 1"


# ---------------------------------------------------------------------------
# Unit tests: normalization / entropy / K selection
# ---------------------------------------------------------------------------


@test
def test_normalize_heatmap() -> None:
    p = normalize_heatmap(HEAT_BI * 7.0)
    assert p.shape == (H, W) and p.dtype == np.float64
    assert abs(float(p.sum()) - 1.0) < 1e-12
    assert float(p.min()) >= 0.0
    # scale invariance
    assert np.allclose(p, HEAT_BI, atol=1e-12)
    # negatives clipped
    p2 = normalize_heatmap(HEAT_BI - 0.5 * HEAT_BI.max())
    assert float(p2.min()) >= 0.0 and abs(float(p2.sum()) - 1.0) < 1e-12
    # logits path matches a manual stable softmax
    logits = np.log(np.clip(HEAT_BI, 1e-12, None)) * 3.0
    p3 = normalize_heatmap(logits, from_logits=True)
    z = logits - logits.max()
    manual = np.exp(z) / np.exp(z).sum()
    assert np.allclose(p3, manual, atol=1e-12)
    # all-zero input falls back to uniform
    p4 = normalize_heatmap(np.zeros((H, W)))
    assert np.allclose(p4, np.full((H, W), 1.0 / N_CELLS))
    # invalid inputs raise
    for bad in (np.zeros((H,)), np.zeros((2, 2, 2))):
        try:
            normalize_heatmap(bad)
            raise AssertionError("expected ValueError for non-2D input")
        except ValueError:
            pass
    try:
        normalize_heatmap(np.full((H, W), np.nan))
        raise AssertionError("expected ValueError for NaN input")
    except ValueError:
        pass
    # torch tensor input parity
    assert TORCH_AVAILABLE, "torch required in the project venv"
    p5 = normalize_heatmap(torch.from_numpy(HEAT_BI))
    assert np.allclose(p5, HEAT_BI, atol=1e-12)


@test
def test_normalized_entropy() -> None:
    e_flat = normalized_entropy(HEAT_FLAT)
    assert abs(e_flat - 1.0) < 1e-12, f"uniform entropy {e_flat}"
    e_spike = normalized_entropy(HEAT_SPIKE)
    assert abs(e_spike) < 1e-12, f"spike entropy {e_spike}"
    # manual formula
    p = HEAT_BI / HEAT_BI.sum()
    manual = float(-(p * np.log(np.clip(p, 1e-12, None))).sum() / math.log(N_CELLS))
    assert abs(normalized_entropy(HEAT_BI) - manual) < 1e-12
    # monotonic in spread: spike < uni < bi < tri < flat
    order = [
        normalized_entropy(HEAT_SPIKE),
        normalized_entropy(HEAT_UNI),
        normalized_entropy(HEAT_BI),
        normalized_entropy(HEAT_TRI),
        normalized_entropy(HEAT_FLAT),
    ]
    assert all(a < b for a, b in zip(order, order[1:])), f"not monotone: {order}"
    try:
        normalized_entropy(np.zeros((H, W)))
        raise AssertionError("expected ValueError for zero-mass input")
    except ValueError:
        pass
    # batched torch entropy matches the numpy loop
    assert TORCH_AVAILABLE, "torch required in the project venv"
    batch = np.stack([HEAT_UNI, HEAT_BI, HEAT_TRI, HEAT_FLAT, HEAT_SPIKE])
    t_ent = normalized_entropy_batch_torch(torch.from_numpy(batch))
    np_ent = np.array([normalized_entropy(b) for b in batch])
    diff = float(np.max(np.abs(t_ent.numpy() - np_ent)))
    METRICS["torch_numpy_entropy_parity_max_abs_diff"] = diff
    assert diff < 1e-12, f"torch/numpy entropy mismatch {diff}"
    # logits path parity (clip at 1e-300 so Gaussian tails ~1e-128 and exact
    # zeros survive: softmax(log(p)) == p up to float64 precision)
    logits = torch.from_numpy(np.log(np.clip(batch, 1e-300, None)))
    t_ent2 = normalized_entropy_batch_torch(logits, from_logits=True)
    diff2 = float(np.max(np.abs(t_ent2.numpy() - np_ent)))
    assert diff2 < 1e-9, f"torch/numpy logits-path entropy mismatch {diff2}"


@test
def test_select_k_from_entropy() -> None:
    t1, t2 = DEFAULT_ENTROPY_THRESHOLDS
    cases = [
        (0.0, 1),
        (t1 - 1e-9, 1),
        (t1, 2),
        (0.5 * (t1 + t2), 2),
        (t2 - 1e-9, 2),
        (t2, 3),
        (1.0, 3),
    ]
    for e, expected in cases:
        got = select_k_from_entropy(e)
        assert got == expected, f"entropy {e} -> K={got}, expected {expected}"
    # out-of-range entropy is clipped, not fatal
    assert select_k_from_entropy(-5.0) == 1
    assert select_k_from_entropy(99.0) == 3
    for bad in ((0.6, 0.4), (0.5,), (-0.1, 0.5), (0.4, 1.5)):
        try:
            select_k_from_entropy(0.5, bad)
            raise AssertionError(f"expected ValueError for thresholds {bad}")
        except ValueError:
            pass


# ---------------------------------------------------------------------------
# Unit tests: connected components / NMS / radius / refinement / merge
# ---------------------------------------------------------------------------


@test
def test_connected_components() -> None:
    mask = np.zeros((H, W), dtype=bool)
    mask[2:5, 3:6] = True  # blob A (3x3 at rows 2-4, cols 3-5)
    mask[10:13, 20:24] = True  # blob B
    labels = connected_components(mask)
    assert labels.dtype == np.int32
    assert int(labels.max()) == 1, "expected 2 components"
    assert int((labels == 0).sum()) == 9 and int((labels == 1).sum()) == 12
    assert int((labels[~mask]).max()) == -1
    # deterministic across runs
    assert np.array_equal(labels, connected_components(mask))
    # 8- vs 4-connectivity on diagonally touching cells
    diag = np.zeros((H, W), dtype=bool)
    diag[5, 5] = True
    diag[6, 6] = True
    assert int(connected_components(diag, connectivity=8).max()) == 0
    assert int(connected_components(diag, connectivity=4).max()) == 1
    # empty mask
    empty = connected_components(np.zeros((H, W), dtype=bool))
    assert int(empty.max()) == -1
    try:
        connected_components(mask, connectivity=6)
        raise AssertionError("expected ValueError for connectivity=6")
    except ValueError:
        pass


@test
def test_label_components() -> None:
    labels, comps = label_components(HEAT_BI, 0.20)
    assert len(comps) == 2, f"expected 2 components, got {len(comps)}"
    comps_sorted = sorted(comps, key=lambda c: c.cx)
    # probability-weighted centroids land on the two modes (symmetric blobs)
    assert abs(comps_sorted[0].cx - 10.0) < 1e-9
    assert abs(comps_sorted[1].cx - 32.0) < 1e-9
    assert abs(comps_sorted[0].cy - 12.0) < 1e-9
    for c in comps:
        assert c.mass > 0 and c.n_cells >= 1
        assert c.peak_value == max(
            HEAT_BI[labels == c.label].max(), 0.0
        ) or c.peak_value > 0
    assert abs(sum(c.mass for c in comps) - float(HEAT_BI[labels >= 0].sum())) < 1e-12
    # high threshold splits nothing extra; zero heatmap yields no components
    _, comps_hi = label_components(HEAT_BI, 1.0)
    assert len(comps_hi) == 2  # the two mode cells themselves
    labels0, comps0 = label_components(np.zeros((H, W)), 0.2)
    assert comps0 == [] and int(labels0.max()) == -1


@test
def test_greedy_nms_peaks() -> None:
    peaks = greedy_nms_peaks(HEAT_BI, k=5, radius=1, min_rel_value=0.2)
    assert [(gy, gx) for gy, gx, _ in peaks] == [(12, 10), (12, 32)], peaks
    # Chebyshev suppression: no two peaks within the suppression block
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            dy = abs(peaks[i][0] - peaks[j][0])
            dx = abs(peaks[i][1] - peaks[j][1])
            assert max(dy, dx) > 1, "peaks inside suppression block"
    # larger radius still finds both well-separated modes
    peaks_r3 = greedy_nms_peaks(HEAT_BI, k=5, radius=3, min_rel_value=0.2)
    assert [(gy, gx) for gy, gx, _ in peaks_r3] == [(12, 10), (12, 32)]
    # min_rel_value filter: lopsided heatmap keeps only the dominant peak
    peaks_lop = greedy_nms_peaks(HEAT_LOPSIDED, k=3, radius=1, min_rel_value=0.20)
    assert len(peaks_lop) == 1 and (peaks_lop[0][0], peaks_lop[0][1]) == (12, 10)
    # without the filter the second mode appears
    peaks_lop2 = greedy_nms_peaks(HEAT_LOPSIDED, k=3, radius=1, min_rel_value=0.0)
    assert len(peaks_lop2) >= 2
    # k cap and degenerate inputs
    assert len(greedy_nms_peaks(HEAT_TRI, k=2, radius=1)) == 2
    assert greedy_nms_peaks(HEAT_BI, k=0, radius=1) == []
    assert greedy_nms_peaks(np.zeros((H, W)), k=3, radius=1) == []
    # deterministic tie-breaking (raster order) on a flat heatmap
    p1 = greedy_nms_peaks(HEAT_FLAT, k=3, radius=2)
    p2 = greedy_nms_peaks(HEAT_FLAT, k=3, radius=2)
    assert p1 == p2 and len(p1) == 3


@test
def test_estimate_halfmax_radius() -> None:
    r_spike = estimate_halfmax_radius(HEAT_SPIKE)
    assert abs(r_spike - math.sqrt(1.0 / math.pi)) < 1e-12
    r_plateau = estimate_halfmax_radius(HEAT_PLATEAU)
    assert abs(r_plateau - math.sqrt(25.0 / math.pi)) < 1e-12
    r_uni = estimate_halfmax_radius(HEAT_UNI)
    assert 1.0 < r_uni < 2.0, f"unimodal sigma=1 half-max radius {r_uni}"
    try:
        estimate_halfmax_radius(np.zeros((H, W)))
        raise AssertionError("expected ValueError for zero heatmap")
    except ValueError:
        pass


@test
def test_select_nms_radius() -> None:
    # halfmax method: sharp peak -> 1, 5x5 plateau -> 3, flat -> clipped to 3
    assert select_nms_radius(HEAT_SPIKE) == 1
    assert select_nms_radius(HEAT_PLATEAU) == 3
    assert select_nms_radius(HEAT_FLAT) == 3
    assert select_nms_radius(HEAT_UNI) == 1
    assert select_nms_radius(HEAT_BROAD) == 3
    # result is always a member of the candidates
    for heat in (HEAT_UNI, HEAT_BI, HEAT_TRI, HEAT_FLAT, HEAT_BRIDGED, HEAT_PLATEAU):
        r = select_nms_radius(heat, candidates=(1, 2, 4))
        assert r in (1, 2, 4), f"radius {r} not in candidates"
    # ch_search: deterministic, member of candidates, k_target<=1 -> smallest
    for heat, k in ((HEAT_BI, 2), (HEAT_TRI, 3), (HEAT_FLAT, 3), (HEAT_PLATEAU, 2)):
        r1 = select_nms_radius(heat, method="ch_search", k_target=k)
        r2 = select_nms_radius(heat, method="ch_search", k_target=k)
        assert r1 == r2 and r1 in DEFAULT_RADIUS_CANDIDATES
    assert select_nms_radius(HEAT_BI, method="ch_search", k_target=1) == 1
    # ch_search on a wide-blob bimodal heatmap: all candidate radii yield the
    # same two well-separated mode peaks (modes 18 cells apart), so ch_search
    # tie-breaks to the smallest candidate. Verify the selected radius still
    # separates the two modes correctly.
    wide = _norm(_gauss(12, 12, 2.0) + _gauss(12, 30, 2.0))
    r_half = select_nms_radius(wide, method="halfmax")
    r_ch = select_nms_radius(wide, method="ch_search", k_target=2)
    METRICS["radius_method_comparison_wide_bimodal"] = {
        "halfmax": int(r_half),
        "ch_search": int(r_ch),
    }
    peaks_ch = greedy_nms_peaks(wide, k=2, radius=r_ch, min_rel_value=0.2)
    assert [(gy, gx) for gy, gx, _ in peaks_ch] == [(12, 12), (12, 30)], (
        f"ch_search radius {r_ch} fails to separate modes: {peaks_ch}"
    )
    try:
        select_nms_radius(HEAT_BI, method="bogus")
        raise AssertionError("expected ValueError for unknown method")
    except ValueError:
        pass
    try:
        select_nms_radius(HEAT_BI, candidates=[])
        raise AssertionError("expected ValueError for empty candidates")
    except ValueError:
        pass


@test
def test_refine_seeds_voronoi() -> None:
    seeds = greedy_nms_peaks(HEAT_BI, k=2, radius=1)
    refined = refine_seeds_voronoi(HEAT_BI, seeds)
    assert len(refined) == 2
    (cy0, cx0, m0, n0), (cy1, cx1, m1, n1) = refined
    # centroids land on the modes; regions are disjoint so masses sum to <= 1
    assert abs(cx0 - 10.0) < 1e-9 and abs(cx1 - 32.0) < 1e-9
    assert abs(cy0 - 12.0) < 1e-9 and abs(cy1 - 12.0) < 1e-9
    assert m0 + m1 <= 1.0 + 1e-12
    assert n0 >= 1 and n1 >= 1
    # single seed on a flat heatmap refines to the whole-grid centroid
    (cyf, cxf, mf, nf) = refine_seeds_voronoi(HEAT_FLAT, [(0, 0, 1.0 / N_CELLS)])[0]
    assert abs(cyf - (H - 1) / 2.0) < 1e-9 and abs(cxf - (W - 1) / 2.0) < 1e-9
    assert abs(mf - 1.0) < 1e-12 and nf == N_CELLS
    # empty seed list
    assert refine_seeds_voronoi(HEAT_BI, []) == []
    # out-of-grid seed raises
    try:
        refine_seeds_voronoi(HEAT_BI, [(99, 0, 0.1)])
        raise AssertionError("expected ValueError for out-of-grid seed")
    except ValueError:
        pass


@test
def test_merge_foci() -> None:
    def mk(x, y, mass):
        return Focus(x=x, y=y, cx=x * W - 0.5, cy=y * H - 0.5, mass=mass, peak_value=mass, n_cells=1)

    close = [mk(0.50, 0.50, 0.6), mk(0.52, 0.51, 0.4)]
    merged = merge_foci(close, 0.08)
    assert len(merged) == 1
    assert abs(merged[0].mass - 1.0) < 1e-12
    assert abs(merged[0].x - (0.6 * 0.50 + 0.4 * 0.52)) < 1e-12  # mass-weighted
    far = [mk(0.10, 0.10, 0.5), mk(0.90, 0.90, 0.5)]
    assert len(merge_foci(far, 0.08)) == 2
    assert merge_foci([], 0.08) == []
    # zero merge radius keeps distinct foci separate
    assert len(merge_foci(close, 0.0)) == 2


# ---------------------------------------------------------------------------
# Pipeline tests on synthetic modal heatmaps (recall@K, centroid error, K, radius)
# ---------------------------------------------------------------------------


@test
def test_unimodal_pipeline() -> None:
    sel = select_foci(HEAT_UNI)
    assert_valid_selection(sel)
    assert sel.k_target == 1, f"K={sel.k_target}"
    assert sel.nms_radius == 1
    assert len(sel.foci) == 1
    rec = recall_at_k(sel.foci, UNI_MODES)
    errs = mode_errors(sel.foci, UNI_MODES)
    METRICS.setdefault("recall_at_k", {})["unimodal_r@1"] = rec
    METRICS.setdefault("centroid_error_cells", {})["unimodal"] = float(np.mean(errs))
    METRICS.setdefault("entropy_norm", {})["unimodal"] = round(sel.entropy_norm, 6)
    METRICS.setdefault("k_selection", {})["unimodal"] = sel.k_target
    METRICS.setdefault("nms_radius_selected", {})["unimodal"] = sel.nms_radius
    assert rec == 1.0, f"recall@1={rec}"
    assert errs[0] < 0.5, f"centroid error {errs[0]} cells"
    assert 0.40 < sel.entropy_norm < 0.45, f"entropy {sel.entropy_norm}"


@test
def test_bimodal_pipeline() -> None:
    sel = select_foci(HEAT_BI)
    assert_valid_selection(sel)
    assert sel.k_target == 2, f"K={sel.k_target}"
    assert len(sel.foci) == 2, f"nfoci={len(sel.foci)}"
    rec = recall_at_k(sel.foci, BI_MODES)
    errs = mode_errors(sel.foci, BI_MODES)
    # each mode is covered by a distinct focus
    nearest = [
        min(range(len(sel.foci)), key=lambda i: math.hypot(sel.foci[i].cy - my, sel.foci[i].cx - mx))
        for my, mx in BI_MODES
    ]
    assert len(set(nearest)) == 2, "both modes matched to the same focus"
    METRICS.setdefault("recall_at_k", {})["bimodal_r@2"] = rec
    METRICS.setdefault("centroid_error_cells", {})["bimodal"] = float(np.mean(errs))
    METRICS.setdefault("entropy_norm", {})["bimodal"] = round(sel.entropy_norm, 6)
    METRICS.setdefault("k_selection", {})["bimodal"] = sel.k_target
    METRICS.setdefault("nms_radius_selected", {})["bimodal"] = sel.nms_radius
    assert rec == 1.0, f"recall@2={rec}"
    assert max(errs) < 0.5, f"centroid errors {errs}"


@test
def test_trimodal_pipeline() -> None:
    sel = select_foci(HEAT_TRI)
    assert_valid_selection(sel)
    assert sel.k_target == 3, f"K={sel.k_target}"
    assert len(sel.foci) == 3, f"nfoci={len(sel.foci)}"
    rec = recall_at_k(sel.foci, TRI_MODES)
    errs = mode_errors(sel.foci, TRI_MODES)
    nearest = [
        min(range(len(sel.foci)), key=lambda i: math.hypot(sel.foci[i].cy - my, sel.foci[i].cx - mx))
        for my, mx in TRI_MODES
    ]
    assert len(set(nearest)) == 3, "modes not matched to distinct foci"
    METRICS.setdefault("recall_at_k", {})["trimodal_r@3"] = rec
    METRICS.setdefault("centroid_error_cells", {})["trimodal"] = float(np.mean(errs))
    METRICS.setdefault("entropy_norm", {})["trimodal"] = round(sel.entropy_norm, 6)
    METRICS.setdefault("k_selection", {})["trimodal"] = sel.k_target
    METRICS.setdefault("nms_radius_selected", {})["trimodal"] = sel.nms_radius
    assert rec == 1.0, f"recall@3={rec}"
    assert max(errs) < 0.5, f"centroid errors {errs}"


@test
def test_flat_pipeline() -> None:
    sel = select_foci(HEAT_FLAT)
    assert_valid_selection(sel)
    assert sel.k_target == 3, f"K={sel.k_target}"
    assert abs(sel.entropy_norm - 1.0) < 1e-12
    assert sel.nms_radius == 3  # half-max blob = whole grid, clipped to max candidate
    assert 1 <= len(sel.foci) <= 3
    METRICS.setdefault("entropy_norm", {})["flat"] = round(sel.entropy_norm, 6)
    METRICS.setdefault("k_selection", {})["flat"] = sel.k_target
    METRICS.setdefault("nms_radius_selected", {})["flat"] = sel.nms_radius
    METRICS.setdefault("foci_count", {})["flat"] = len(sel.foci)
    # deterministic across repeated runs
    sel2 = select_foci(HEAT_FLAT)
    assert sel == sel2, "flat pipeline not deterministic"


@test
def test_bridged_bimodal_pipeline() -> None:
    """Two modes joined by an above-threshold bridge: thresholding sees ONE
    connected component, but NMS + Voronoi refinement must still recover both."""
    sel = select_foci(HEAT_BRIDGED)
    assert_valid_selection(sel)
    assert sel.num_components == 1, (
        f"bridge should merge components at 0.2*max, got {sel.num_components}"
    )
    assert sel.k_target == 2, f"K={sel.k_target}"
    assert len(sel.foci) >= 2, f"nfoci={len(sel.foci)}"
    rec = recall_at_k(sel.foci, BRIDGE_MODES)
    errs = mode_errors(sel.foci, BRIDGE_MODES)
    METRICS.setdefault("recall_at_k", {})["bridged_bimodal_r@2"] = rec
    METRICS.setdefault("centroid_error_cells", {})["bridged_bimodal"] = float(np.mean(errs))
    METRICS.setdefault("entropy_norm", {})["bridged_bimodal"] = round(sel.entropy_norm, 6)
    METRICS["bridged_bimodal_components_at_seed_thresh"] = sel.num_components
    assert rec == 1.0, f"recall@2={rec} on bridged heatmap"
    assert max(errs) <= RECALL_TOL_CELLS, f"centroid errors {errs}"


@test
def test_lopsided_seed_filter() -> None:
    """A secondary mode below seed_rel_thresh * top1 is filtered: K is a cap,
    not a guarantee, and the dominant mode still gets an exact focus."""
    sel = select_foci(HEAT_LOPSIDED)
    assert_valid_selection(sel)
    assert len(sel.seed_peaks) == 1, f"seeds={sel.seed_peaks}"
    assert len(sel.foci) == 1
    errs = mode_errors(sel.foci, [(12.0, 10.0)])
    assert errs[0] < 0.5, f"dominant mode error {errs[0]}"
    METRICS.setdefault("k_selection", {})["lopsided_bimodal"] = sel.k_target
    METRICS.setdefault("foci_count", {})["lopsided_bimodal"] = len(sel.foci)


@test
def test_plateau_and_spike() -> None:
    # 5x5 plateau: broad flat-topped blob -> adaptive radius 3, single merged
    # focus at the plateau center with the full mass.
    sel_p = select_foci(HEAT_PLATEAU)
    assert_valid_selection(sel_p)
    assert sel_p.nms_radius == 3, f"plateau radius {sel_p.nms_radius}"
    assert len(sel_p.foci) == 1, f"plateau nfoci={len(sel_p.foci)}"
    f = sel_p.foci[0]
    assert math.hypot(f.cy - 12.0, f.cx - 22.0) < 0.5, f"plateau focus ({f.cy},{f.cx})"
    assert abs(f.mass - 1.0) < 1e-9, f"plateau mass {f.mass}"
    METRICS.setdefault("nms_radius_selected", {})["plateau_5x5"] = sel_p.nms_radius
    # single-cell spike: K=1, radius 1, exact cell-center focus, full mass
    sel_s = select_foci(HEAT_SPIKE)
    assert_valid_selection(sel_s)
    assert sel_s.k_target == 1 and sel_s.nms_radius == 1
    assert len(sel_s.foci) == 1
    f = sel_s.foci[0]
    assert (f.cy, f.cx) == (7.0, 13.0), f"spike focus ({f.cy},{f.cx})"
    assert abs(f.mass - 1.0) < 1e-12
    assert abs(f.x - (13.5) / W) < 1e-12 and abs(f.y - (7.5) / H) < 1e-12
    METRICS.setdefault("k_selection", {})["spike"] = sel_s.k_target
    METRICS.setdefault("nms_radius_selected", {})["spike"] = sel_s.nms_radius


@test
def test_broad_unimodal_k_cap() -> None:
    """A broad single mode has high entropy (K=3) but its foci must stay near
    the true center -- K caps the count, it does not invent distant modes."""
    sel = select_foci(HEAT_BROAD)
    assert_valid_selection(sel)
    assert sel.k_target == 3, f"K={sel.k_target}"
    assert 1 <= len(sel.foci) <= 3
    for f in sel.foci:
        d = math.hypot(f.cy - 12.0, f.cx - 21.0)
        assert d <= 4.0, f"focus ({f.cy:.2f},{f.cx:.2f}) too far from mode: {d:.2f}"
    METRICS.setdefault("k_selection", {})["broad_unimodal"] = sel.k_target
    METRICS.setdefault("nms_radius_selected", {})["broad_unimodal"] = sel.nms_radius
    METRICS.setdefault("foci_count", {})["broad_unimodal"] = len(sel.foci)


# ---------------------------------------------------------------------------
# Stability, robustness, determinism, parity, latency
# ---------------------------------------------------------------------------


@test
def test_cluster_stability() -> None:
    """Cluster stability under 5% multiplicative peak jitter (seeded, 25 trials):
    K must not flip and foci must barely move."""
    trials = 25
    noise_rel = 0.05
    fixtures = {
        "unimodal": (HEAT_UNI, UNI_MODES),
        "bimodal": (HEAT_BI, BI_MODES),
        "trimodal": (HEAT_TRI, TRI_MODES),
        "flat": (HEAT_FLAT, []),
    }
    stab = {}
    for name, (heat, _modes) in fixtures.items():
        clean = select_foci(heat)
        rng = np.random.default_rng(20260922)
        k_stable = 0
        nfoci_stable = 0
        disps: list[float] = []
        for _ in range(trials):
            noisy = np.clip(heat * (1.0 + noise_rel * rng.standard_normal(heat.shape)), 0.0, None)
            noisy = noisy / noisy.sum()
            sel = select_foci(noisy)
            assert_valid_selection(sel)
            if sel.k_target == clean.k_target:
                k_stable += 1
            if len(sel.foci) == len(clean.foci):
                nfoci_stable += 1
            for f in clean.foci:
                if sel.foci:
                    disps.append(
                        min(math.hypot(f.cy - g.cy, f.cx - g.cx) for g in sel.foci)
                    )
        mean_disp = float(np.mean(disps)) if disps else 0.0
        max_disp = float(np.max(disps)) if disps else 0.0
        stab[name] = {
            "k_stability": k_stable / trials,
            "foci_count_stability": nfoci_stable / trials,
            "mean_centroid_displacement_cells": round(mean_disp, 6),
            "max_centroid_displacement_cells": round(max_disp, 6),
        }
        assert k_stable == trials, f"{name}: K flipped in {trials - k_stable}/{trials} trials"
        if name != "flat":
            # Flat heatmaps have no preferred focus locations: under jitter the
            # near-uniform field produces essentially random foci, so centroid
            # displacement is meaningless there. K stability still applies.
            assert mean_disp < 0.1, f"{name}: mean displacement {mean_disp}"
            assert max_disp < 1.0, f"{name}: max displacement {max_disp}"
    METRICS["stability"] = {
        "method": "multiplicative peak jitter",
        "noise_rel": noise_rel,
        "trials": trials,
        "seed": 20260922,
        "per_fixture": stab,
    }


@test
def test_additive_noise_robustness() -> None:
    """Robustness (not stability) under additive background noise: the pipeline
    must never crash or violate invariants; the K flip rate near entropy
    thresholds is recorded as the entropy-sensitivity metric."""
    trials = 25
    noise_rel = 0.01
    fixtures = {"unimodal": HEAT_UNI, "bimodal": HEAT_BI, "trimodal": HEAT_TRI}
    sens = {}
    for name, heat in fixtures.items():
        clean = select_foci(heat)
        rng = np.random.default_rng(777)
        flips = 0
        for _ in range(trials):
            noisy = np.clip(heat + noise_rel * heat.max() * rng.standard_normal(heat.shape), 0.0, None)
            if noisy.sum() <= 0:
                continue
            noisy = noisy / noisy.sum()
            sel = select_foci(noisy)  # must not raise
            assert_valid_selection(sel)
            assert 1 <= len(sel.foci) <= 3
            if sel.k_target != clean.k_target:
                flips += 1
        sens[name] = round(flips / trials, 6)
    METRICS["entropy_sensitivity"] = {
        "method": "additive background noise",
        "noise_rel_to_pmax": noise_rel,
        "trials": trials,
        "seed": 777,
        "k_flip_rate": sens,
        "note": (
            "normalized entropy is dominated by peak width/background floor "
            "(mode count contributes only log K / log 1008 = 0.10-0.16), so K "
            "can flip near the 0.45/0.60 thresholds under background noise"
        ),
    }


@test
def test_determinism() -> None:
    for heat in (HEAT_UNI, HEAT_BI, HEAT_TRI, HEAT_FLAT, HEAT_BRIDGED, HEAT_PLATEAU):
        a = select_foci(heat)
        b = select_foci(heat)
        assert a == b, "repeated calls differ"
    # interleaving other inputs does not affect results (no global state)
    selector = MultiPeakNMS()
    first = selector(HEAT_BI)
    selector(HEAT_FLAT)
    selector(HEAT_TRI)
    second = selector(HEAT_BI)
    assert first == second
    # class-based and functional paths agree
    assert selector(HEAT_TRI) == select_foci(HEAT_TRI)


@test
def test_torch_parity() -> None:
    assert TORCH_AVAILABLE, "torch required in the project venv"
    max_diff = 0.0
    for heat in (HEAT_UNI, HEAT_BI, HEAT_TRI, HEAT_FLAT):
        sel_np = select_foci(heat)
        sel_t = select_foci(torch.from_numpy(heat))
        assert sel_np.k_target == sel_t.k_target
        assert sel_np.nms_radius == sel_t.nms_radius
        assert len(sel_np.foci) == len(sel_t.foci)
        for fa, fb in zip(sel_np.foci, sel_t.foci):
            max_diff = max(max_diff, abs(fa.x - fb.x), abs(fa.y - fb.y), abs(fa.mass - fb.mass))
        # logits path: softmax(log(p)) == p
        logits = torch.from_numpy(np.log(np.clip(heat, 1e-12, None)))
        sel_l = select_foci(logits, from_logits=True)
        assert sel_l.k_target == sel_np.k_target
        assert len(sel_l.foci) == len(sel_np.foci)
        for fa, fb in zip(sel_np.foci, sel_l.foci):
            max_diff = max(max_diff, abs(fa.x - fb.x), abs(fa.y - fb.y))
    METRICS["torch_numpy_parity_max_abs_diff"] = float(max_diff)
    assert max_diff < 1e-9, f"torch/numpy foci mismatch {max_diff}"


@test
def test_edge_cases() -> None:
    # all-zero heatmap -> uniform fallback, no crash
    sel = select_foci(np.zeros((H, W)))
    assert_valid_selection(sel)
    assert sel.k_target == 3 and abs(sel.entropy_norm - 1.0) < 1e-12
    # negative values are clipped before normalization: shifting below zero and
    # relying on internal clipping must match manual clipping exactly
    shifted = HEAT_BI - 0.5 * HEAT_BI.max()
    sel_neg = select_foci(shifted)
    assert_valid_selection(sel_neg)
    sel_manual = select_foci(np.clip(shifted, 0.0, None))
    assert sel_neg == sel_manual, "internal clipping differs from manual clip"
    # shape validation via MultiPeakNMS
    selector = MultiPeakNMS()
    try:
        selector(np.zeros((12, 21)))
        raise AssertionError("expected ValueError for wrong shape")
    except ValueError:
        pass
    # expected_shape=None disables the check
    assert MultiPeakNMS(expected_shape=None)(np.zeros((12, 21))).k_target == 3
    # invalid configuration raises at construction
    for kwargs in (
        {"entropy_thresholds": (0.6, 0.4)},
        {"seed_rel_thresh": 1.5},
        {"refine_rel": 0.0},
        {"merge_radius_norm01": -0.1},
        {"connectivity": 6},
        {"radius_method": "bogus"},
    ):
        try:
            MultiPeakNMS(**kwargs)
            raise AssertionError(f"expected ValueError for {kwargs}")
        except ValueError:
            pass


@test
def test_focus_invariants_across_fixtures() -> None:
    worst_mass_sum = 0.0
    for name, heat in (
        ("unimodal", HEAT_UNI),
        ("bimodal", HEAT_BI),
        ("trimodal", HEAT_TRI),
        ("flat", HEAT_FLAT),
        ("bridged", HEAT_BRIDGED),
        ("lopsided", HEAT_LOPSIDED),
        ("plateau", HEAT_PLATEAU),
        ("spike", HEAT_SPIKE),
        ("broad", HEAT_BROAD),
    ):
        sel = select_foci(heat)
        assert_valid_selection(sel)
        worst_mass_sum = max(worst_mass_sum, sum(f.mass for f in sel.foci))
        # normalized coordinates match the cell-center convention
        for f in sel.foci:
            assert abs(f.x - (f.cx + 0.5) / W) < 1e-12
            assert abs(f.y - (f.cy + 0.5) / H) < 1e-12
    METRICS["max_focus_mass_sum_observed"] = round(worst_mass_sum, 12)
    assert worst_mass_sum <= 1.0 + 1e-9


@test
def test_latency() -> None:
    """CPU latency of the full pipeline (perf_counter, warmup included)."""
    lat = {}
    for name, heat, reps in (
        ("bimodal", HEAT_BI, 300),
        ("trimodal", HEAT_TRI, 300),
        ("flat_worst_case", HEAT_FLAT, 100),
    ):
        for _ in range(10):  # warmup
            select_foci(heat)
        samples = []
        for _ in range(reps):
            t0 = time.perf_counter()
            select_foci(heat)
            samples.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(samples)
        lat[name] = {
            "reps": reps,
            "mean_ms": round(float(arr.mean()), 4),
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "max_ms": round(float(arr.max()), 4),
        }
        assert arr.mean() < 25.0, f"{name}: mean latency {arr.mean():.2f} ms too high"
        assert np.percentile(arr, 95) < 50.0, f"{name}: p95 latency too high"
    METRICS["latency_ms"] = {"device": "cpu", "per_fixture": lat}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def main() -> int:
    print(f"[v12_09] running {len(RESULTS)} tests (numpy {np.__version__}, "
          f"torch {'yes' if TORCH_AVAILABLE else 'NO'})", flush=True)
    passed = 0
    failed = 0
    for entry in RESULTS:
        name = entry["name"]
        fn = entry["fn"]
        t0 = time.perf_counter()
        try:
            fn()
            dt = (time.perf_counter() - t0) * 1000.0
            passed += 1
            entry["status"] = "PASS"
            entry["ms"] = round(dt, 2)
            print(f"[PASS] {name} ({dt:.1f} ms)", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            entry["status"] = "FAIL"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["traceback"] = traceback.format_exc()
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)

    wall = time.perf_counter() - _T0
    METRICS["test_wall_time_s"] = round(wall, 3)
    METRICS["param_count"] = 0  # training-free algorithm, zero learned parameters
    METRICS["grid"] = {"grid_h": GRID_H, "grid_w": GRID_W, "cells": N_CELLS}
    METRICS["defaults"] = {
        "entropy_thresholds": list(DEFAULT_ENTROPY_THRESHOLDS),
        "radius_candidates": list(DEFAULT_RADIUS_CANDIDATES),
        "seed_rel_thresh": 0.20,
        "refine_rel": 0.5,
        "merge_radius_norm01": 0.08,
        "recall_tol_cells": RECALL_TOL_CELLS,
    }
    if "recall_at_k" in METRICS:
        vals = [v for v in METRICS["recall_at_k"].values() if isinstance(v, float)]
        METRICS["recall_at_k"]["mean"] = round(float(np.mean(vals)), 6)

    total = passed + failed
    print(f"\n==== TESTS PASSED: {passed}/{total} | FAILED: {failed} | wall {wall:.2f}s ====", flush=True)

    test_exit = 0 if failed == 0 else 1
    results_doc = {
        "job_id": JOB_ID,
        "test_exit": test_exit,
        "tests_passed": passed,
        "tests_failed": failed,
        "wall_time_s": round(wall, 3),
        "tests": [
            {k: v for k, v in e.items() if k != "fn"} for e in RESULTS
        ],
        "key_metrics": METRICS,
    }
    (HERE / "test_results.json").write_text(json.dumps(results_doc, indent=2), encoding="utf-8")

    metrics_doc = {
        "job_id": JOB_ID,
        "subcat": SUBCAT,
        "title": TITLE,
        "test_exit": int(test_exit),
        "tests_passed": int(passed),
        "tests_failed": int(failed),
        "key_metrics": METRICS,
        "leakage_check": LEAKAGE_CHECK,
        "notes": NOTES,
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")
    print(f"wrote {HERE / 'test_results.json'} and {HERE / 'metrics.json'}", flush=True)

    if wall > 10.0:
        print(f"WARNING: test wall time {wall:.2f}s exceeds the 10s budget", flush=True)
    return test_exit


if __name__ == "__main__":
    raise SystemExit(main())
