"""5-fold CV joint (entropy, disagree-dist) logistic gate for FoveaFocus cascades.

Job: ``v12_02_ff_cv_entropy_gate`` (category ``executioner v12_lab / foveafocus_cv``,
``$0 CU`` CPU-only).  Frozen ``v11`` files are untouched; this module only reads the
read-only per-sample probe dump and writes artifacts inside its own working directory.

Purpose
-------
The ``GroundCascade``-style inference cascade for the v10 FoveaFocus probe is

    pass 1: ``s1``            (full-screen letterbox, unified_ptr head)
    pass 2: ``foveac``        (FoveaFocus multi-cluster density warp)
    pass 3: ``rigid 0.35x``   (only when the gate says "escalate")

The fixed baseline gate escalates whenever the two zero-GT views disagree beyond a
threshold: ``dist_s1_foveac > tau`` (``tau = 15`` / ``25`` norm-1000 px).  This module
replaces that hand-set threshold with a **regularized logistic-regression gate** that
uses only zero-GT runtime features and is evaluated with **strict nested 5-fold cross
validation**:

    features (all computable after pass 2, before deciding pass 3, no GT involved):
      s1_entropy_norm, s1_peak_conf, s1_peak_margin_r1   (pass-1 attention statistics)
      dist_s1_foveac, dist_s1_fovea1                     (pass-1 vs pass-2 disagreement)
      fovea_num_clusters                                 (pass-2 cluster count)

    training label (offline only, GT-derived):
      y* = 1  iff  rigid035 hits AND foveac misses   (escalation strictly helps)
      y* = 0  otherwise                              (accept; ties save the 3rd call)

    decision: escalate to rigid 0.35x iff P(y* = 1 | x) >= threshold (default 0.5),
              otherwise accept the foveac prediction (Policy A of the v10 probe).

Everything numeric is pure NumPy: the logistic model is fit with L2-regularized
IRLS (Newton) updates with Armijo backtracking, and the regularization strength is
selected by an inner 4-fold CV inside every outer training fold (nested CV), so no
outer-test fold ever influences preprocessing, model selection, or fitting.

Run ``python module.py`` to execute the unit tests (loaded from ``test_module.py``),
run the full experiment on the read-only JSONL dump, and write ``metrics.json``.
Run ``python test_module.py`` to execute only the deterministic unit tests.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------------------
# Job constants
# --------------------------------------------------------------------------------------

JOB_ID = "v12_02_ff_cv_entropy_gate"
SUBCAT = "foveafocus_cv"
TITLE = "5-fold CV joint (entropy, disagree-dist) logistic gate"

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = (
    "./training/results/"
    "stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
)
METRICS_PATH = os.path.join(HERE, "metrics.json")
TEST_MODULE_PATH = os.path.join(HERE, "test_module.py")

# Zero-GT runtime features (available after pass 2, before the pass-3 decision).
FEATURE_NAMES: Tuple[str, ...] = (
    "s1_entropy_norm",
    "s1_peak_conf",
    "s1_peak_margin_r1",
    "dist_s1_foveac",
    "dist_s1_fovea1",
    "fovea_num_clusters",
)
# Heavy-tailed positive distances get a fixed log1p transform before standardization.
LOG1P_FEATURES = frozenset({"dist_s1_foveac", "dist_s1_fovea1"})

# GT-derived columns (offline label construction / scoring only, never features).
HIT_S1 = "s1_hit_unified"
HIT_FOVEAC = "p2_foveac_hit_uni"
HIT_RIGID035 = "p2_035_hit_uni"
DIST_S1_FOVEAC = "dist_s1_foveac"
DT_SECONDS = "dt_s"

# Fixed-tau baselines from the v10 forensics spec (norm-1000 px).
TAU_BASELINES: Tuple[float, ...] = (15.0, 25.0, 40.0)
# Published reference numbers (V10_FORENSICS_AND_V11_SPEC.md) used as reproduction checks.
PUBLISHED = {
    "n_samples": 1581,
    "s1_hits": 223,
    "rigid035_hits": 609,
    "foveac_hits": 557,
    "oracle_union_hits": 681,
    "tau15_agreed": 387,
    "tau15_hits": 619,
    "tau25_agreed": 585,
    "tau25_hits": 613,
    "tau40_agreed": 731,
    "tau40_hits": 606,
}

# CV protocol (fixed a priori; deterministic).
OUTER_FOLDS = 5
INNER_FOLDS = 4
CV_SEED = 42
LAMBDA_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
DECISION_THRESHOLD = 0.5
IRLS_MAX_ITER = 200
IRLS_TOL = 1e-12

# The v10 probe ran 4 model forwards per sample (s1, rigid 0.35x, fovea top-1,
# fovea cluster with occasional top-1 reuse), so mean(dt_s)/4 is a rough per-pass
# latency proxy used only for the latency estimate.
PROBE_FORWARDS_PER_SAMPLE = 4

# Dist bins (norm-1000 px) for the escalation-value mechanism table.
DIST_BINS: Tuple[float, ...] = (0.0, 15.0, 25.0, 40.0, 80.0, 160.0, float("inf"))


# --------------------------------------------------------------------------------------
# Small numeric helpers (pure NumPy, deterministic)
# --------------------------------------------------------------------------------------


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid, elementwise.

    Uses the branch-free-stable form ``1/(1+exp(-z))`` for ``z >= 0`` and
    ``exp(z)/(1+exp(z))`` for ``z < 0`` so extreme logits never overflow.
    """
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> float:
    """Mean binary cross-entropy of probabilities ``p`` against labels ``y``."""
    y = np.asarray(y, dtype=np.float64)
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of probabilities ``p`` against labels ``y``."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Tie-aware ROC AUC via the Mann-Whitney U statistic on average ranks.

    Returns ``nan`` when only one class is present.
    """
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n = len(p)
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0  # average rank, 1-based
        i = j + 1
    pos = y == 1.0
    n_pos = int(pos.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    u = float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (ECE) of ``p`` against ``y`` over equal-width bins."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return ece


# --------------------------------------------------------------------------------------
# Data loading and feature / label construction
# --------------------------------------------------------------------------------------


def load_records(path: str) -> List[Dict[str, Any]]:
    """Load the read-only per-sample JSONL probe dump."""
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_feature_matrix(records: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Build the zero-GT design matrix ``X`` of shape ``[n, 6]``.

    The two heavy-tailed disagreement distances are transformed with a fixed
    ``log1p`` (a deterministic, statistic-free transform, so it cannot leak
    information across folds); all other features are used raw.  Standardization
    happens later inside each CV training fold (see :class:`StandardScaler`).
    """
    cols = []
    for name in FEATURE_NAMES:
        v = np.array([float(r[name]) for r in records], dtype=np.float64)
        if name in LOG1P_FEATURES:
            v = np.log1p(v)
        cols.append(v)
    return np.column_stack(cols)


def build_outcomes(records: Sequence[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Extract GT-derived outcome arrays used for labels and scoring (offline only).

    Returns a dict with boolean hit arrays (``s1_hit``, ``foveac_hit``,
    ``rigid035_hit``), the float disagreement distance ``dist_s1_foveac``, the
    per-sample probe wall time ``dt_s``, the oracle escalation label ``y_star``
    (1 iff rigid035 hits and foveac misses), the hit labels ``y_rigid035`` /
    ``y_foveac`` used for secondary diagnostics, and the signed escalation value
    ``v = rigid035_hit - foveac_hit`` in ``{-1, 0, +1}``.
    """
    s1_hit = np.array([bool(r[HIT_S1]) for r in records], dtype=bool)
    foveac_hit = np.array([bool(r[HIT_FOVEAC]) for r in records], dtype=bool)
    rigid035_hit = np.array([bool(r[HIT_RIGID035]) for r in records], dtype=bool)
    dist = np.array([float(r[DIST_S1_FOVEAC]) for r in records], dtype=np.float64)
    dt_s = np.array([float(r[DT_SECONDS]) for r in records], dtype=np.float64)
    y_star = (rigid035_hit & ~foveac_hit).astype(np.float64)
    v = rigid035_hit.astype(np.float64) - foveac_hit.astype(np.float64)
    return {
        "s1_hit": s1_hit,
        "foveac_hit": foveac_hit,
        "rigid035_hit": rigid035_hit,
        "dist_s1_foveac": dist,
        "dt_s": dt_s,
        "y_star": y_star,
        "y_rigid035": rigid035_hit.astype(np.float64),
        "y_foveac": foveac_hit.astype(np.float64),
        "v": v,
    }


# --------------------------------------------------------------------------------------
# Preprocessing (fit on training folds only)
# --------------------------------------------------------------------------------------


class StandardScaler:
    """Z-score scaler whose statistics are fit on training data only.

    Fitting on the training fold and applying to the held-out fold is what keeps
    the CV leak-free; the scaler never sees held-out rows during ``fit``.
    """

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        """Compute per-column mean/std from ``X`` (training rows only)."""
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(sd < 1e-12, 1.0, sd)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted standardization to ``X``."""
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler.transform called before fit")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit on ``X`` and return the standardized ``X``."""
        return self.fit(X).transform(X)


# --------------------------------------------------------------------------------------
# L2-regularized logistic regression (pure NumPy, IRLS / Newton with backtracking)
# --------------------------------------------------------------------------------------


def _design_with_bias(X: np.ndarray) -> np.ndarray:
    """Append a column of ones (unregularized bias term) to ``X``."""
    X = np.asarray(X, dtype=np.float64)
    return np.column_stack([X, np.ones(len(X))])


def logistic_objective(Xb: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    """Objective minimized by :func:`fit_logistic_irls`.

    ``J(w) = mean_i[ log(1 + exp(z_i)) - y_i z_i ] + (lam/2) * ||w_features||^2``
    with ``z = Xb @ w``; the bias weight (last entry) is NOT regularized.
    """
    z = Xb @ w
    nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
    reg = 0.5 * lam * float(np.sum(w[:-1] ** 2))
    return nll + reg


def fit_logistic_irls(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    max_iter: int = IRLS_MAX_ITER,
    tol: float = IRLS_TOL,
) -> np.ndarray:
    """Fit L2-regularized logistic regression with IRLS (Newton) updates.

    Parameters
    ----------
    X : [n, d] feature matrix (already standardized by the caller).
    y : [n] binary labels in {0, 1}.
    lam : L2 penalty on the feature weights (bias excluded); the objective is
        ``mean NLL + (lam/2) * ||w_features||^2``.
    max_iter, tol : iteration cap and convergence tolerance on the Newton step.

    Returns
    -------
    w : [d + 1] weight vector (last entry is the bias).

    Notes
    -----
    Each iteration solves the Newton system ``H delta = g`` with
    ``g = Xb^T (p - y)/n + lam * reg * w`` and
    ``H = Xb^T diag(p(1-p)) Xb / n + lam * diag(reg)``, then backtracks with
    Armijo sufficient decrease, so the objective is monotone non-increasing and
    the procedure is fully deterministic.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    Xb = _design_with_bias(X)
    reg = np.concatenate([np.ones(d), [0.0]])  # bias unregularized
    w = np.zeros(d + 1, dtype=np.float64)
    for _ in range(max_iter):
        z = Xb @ w
        p = sigmoid(z)
        W = np.clip(p * (1.0 - p), 1e-12, None)
        g = (Xb.T @ (p - y)) / n + lam * reg * w
        H = ((Xb.T * W) @ Xb) / n + lam * np.diag(reg)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        cur = logistic_objective(Xb, y, w, lam)
        gstep = float(g @ step)
        for _ in range(60):
            if logistic_objective(Xb, y, w - t * step, lam) <= cur - 1e-4 * t * gstep:
                break
            t *= 0.5
        w = w - t * step
        if float(np.max(np.abs(t * step))) < tol:
            break
    return w


def predict_proba(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Predicted P(y = 1 | x) for weight vector ``w`` (bias last)."""
    return sigmoid(_design_with_bias(X) @ w)


def logistic_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    """Gradient of :func:`logistic_objective` at ``w`` (used by tests)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    Xb = _design_with_bias(X)
    reg = np.concatenate([np.ones(d), [0.0]])
    p = sigmoid(Xb @ w)
    return (Xb.T @ (p - y)) / n + lam * reg * w


# --------------------------------------------------------------------------------------
# Deterministic cross-validation
# --------------------------------------------------------------------------------------


def make_folds(n: int, k: int, seed: int) -> List[np.ndarray]:
    """Deterministic shuffled round-robin fold assignment.

    Returns ``k`` sorted index arrays that are pairwise disjoint, cover
    ``range(n)`` exactly, and differ in size by at most one.  The same ``seed``
    always yields identical folds.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds: List[List[int]] = [[] for _ in range(k)]
    for i, ix in enumerate(idx):
        folds[i % k].append(int(ix))
    return [np.array(sorted(f), dtype=np.int64) for f in folds]


def nested_cv_oof_proba(
    X: np.ndarray,
    y: np.ndarray,
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    outer_k: int = OUTER_FOLDS,
    inner_k: int = INNER_FOLDS,
    seed: int = CV_SEED,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Nested cross-validation producing out-of-fold (OOF) probabilities.

    For every outer fold ``f``:
      1. the scaler is fit on the outer-training rows only;
      2. ``lam`` is selected by an inner ``inner_k``-fold CV *inside* the outer
         training rows (inner scalers fit on inner-training rows only), minimizing
         mean inner-OOF log-loss (ties broken toward the smaller lambda);
      3. the model is refit on all outer-training rows with the selected ``lam``
         and used to predict the held-out outer fold exactly once.

    Returns
    -------
    oof : [n] OOF probability for every sample (each from a model that never
        saw that sample during fitting, scaling, or lambda selection).
    fold_info : per-outer-fold dicts with the selected lambda and inner CV
        log-losses per grid value.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(X)
    outer = make_folds(n, outer_k, seed)
    oof = np.zeros(n, dtype=np.float64)
    fold_info: List[Dict[str, Any]] = []
    for f in range(outer_k):
        test_idx = outer[f]
        train_idx = np.concatenate([outer[g] for g in range(outer_k) if g != f])
        scaler = StandardScaler().fit(X[train_idx])
        Xtr = scaler.transform(X[train_idx])
        Xte = scaler.transform(X[test_idx])
        ytr = y[train_idx]

        # Inner CV on the outer-training rows only (indices relative to train_idx).
        inner = make_folds(len(train_idx), inner_k, seed + 1000 + f)
        inner_ll = {lam: [] for lam in lambda_grid}
        for lam in lambda_grid:
            for g in range(inner_k):
                ite = inner[g]
                itr = np.concatenate([inner[h] for h in range(inner_k) if h != g])
                isc = StandardScaler().fit(Xtr[itr])
                w = fit_logistic_irls(isc.transform(Xtr[itr]), ytr[itr], lam)
                p = predict_proba(isc.transform(Xtr[ite]), w)
                inner_ll[lam].append(log_loss(ytr[ite], p))
        mean_inner_ll = {lam: float(np.mean(v)) for lam, v in inner_ll.items()}
        # Deterministic tie-break: first (smallest) lambda achieving the minimum.
        best_lam = min(lambda_grid, key=lambda lam: (mean_inner_ll[lam], lam))

        w = fit_logistic_irls(Xtr, ytr, best_lam)
        oof[test_idx] = predict_proba(Xte, w)
        fold_info.append(
            {
                "outer_fold": f,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "selected_lambda": float(best_lam),
                "inner_mean_log_loss_per_lambda": {
                    str(lam): mean_inner_ll[lam] for lam in lambda_grid
                },
            }
        )
    return oof, fold_info


def plain_cv_oof_proba(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    k: int = OUTER_FOLDS,
    seed: int = CV_SEED,
) -> np.ndarray:
    """Plain (non-nested) k-fold CV OOF probabilities at a FIXED lambda.

    Used only for the lambda-sensitivity diagnostic; the primary gate uses
    :func:`nested_cv_oof_proba`.  Scalers are fit on training folds only.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(X)
    folds = make_folds(n, k, seed)
    oof = np.zeros(n, dtype=np.float64)
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[g] for g in range(k) if g != f])
        sc = StandardScaler().fit(X[tr])
        w = fit_logistic_irls(sc.transform(X[tr]), y[tr], lam)
        oof[te] = predict_proba(sc.transform(X[te]), w)
    return oof


# --------------------------------------------------------------------------------------
# Cascade policy simulation
# --------------------------------------------------------------------------------------


def simulate_policy(
    escalate: np.ndarray, foveac_hit: np.ndarray, rigid035_hit: np.ndarray
) -> Dict[str, Any]:
    """Score a cascade policy (Policy A of the v10 probe).

    Every sample costs 2 calls (pass 1 ``s1`` + pass 2 ``foveac``); escalated
    samples pay a 3rd call (``rigid 0.35x``) and take the rigid035 prediction,
    accepted samples keep the foveac prediction.

    Returns hits, accuracy, escalation rate, 3rd-call savings rate, expected
    calls per sample, and total calls.
    """
    escalate = np.asarray(escalate, dtype=bool)
    foveac_hit = np.asarray(foveac_hit, dtype=bool)
    rigid035_hit = np.asarray(rigid035_hit, dtype=bool)
    n = len(escalate)
    final_hit = np.where(escalate, rigid035_hit, foveac_hit)
    hits = int(final_hit.sum())
    esc_rate = float(escalate.mean()) if n else 0.0
    return {
        "n": n,
        "hits": hits,
        "accuracy": hits / n if n else 0.0,
        "escalation_rate": esc_rate,
        "call_savings_rate": 1.0 - esc_rate,  # fraction of 3rd calls skipped
        "expected_calls_per_sample": 2.0 + esc_rate,
        "total_calls": int(2 * n + escalate.sum()),
    }


def fixed_tau_escalation(dist: np.ndarray, tau: float) -> np.ndarray:
    """Fixed baseline gate: escalate iff ``dist_s1_foveac > tau`` (agree otherwise)."""
    return np.asarray(dist, dtype=np.float64) > tau


def rank_matched_escalation(proba: np.ndarray, target_rate: float) -> np.ndarray:
    """Escalate the top-``k`` samples by probability, ``k = round(target_rate * n)``.

    Ties are broken deterministically by original index (stable sort on
    ``-proba``).  Used for apples-to-apples comparisons at matched call budgets.
    """
    proba = np.asarray(proba, dtype=np.float64)
    n = len(proba)
    k = int(round(target_rate * n))
    k = max(0, min(n, k))
    esc = np.zeros(n, dtype=bool)
    if k == 0:
        return esc
    order = np.argsort(-proba, kind="mergesort")  # stable: ties keep index order
    esc[order[:k]] = True
    return esc


def confusion_counts(y: np.ndarray, pred: np.ndarray) -> Dict[str, int]:
    """TP/FP/TN/FN counts of binary predictions ``pred`` against labels ``y``."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    return {
        "tp": int((pred & y).sum()),
        "fp": int((pred & ~y).sum()),
        "tn": int((~pred & ~y).sum()),
        "fn": int((~pred & y).sum()),
    }


# --------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------


def _policy_entry(
    name: str, escalate: np.ndarray, foveac_hit: np.ndarray, rigid035_hit: np.ndarray
) -> Dict[str, Any]:
    """Simulate a policy and attach its name."""
    m = simulate_policy(escalate, foveac_hit, rigid035_hit)
    m["policy"] = name
    return m


def _latency_entry(
    policy: Dict[str, Any], est_seconds_per_pass: float
) -> Dict[str, Any]:
    """Latency estimate for a simulated policy under the per-pass cost proxy."""
    calls = policy["expected_calls_per_sample"]
    return {
        "expected_calls_per_sample": calls,
        "est_seconds_per_sample": calls * est_seconds_per_pass,
        "relative_latency_vs_always_escalate": calls / 3.0,
        "third_call_savings_vs_always_escalate": 1.0 - calls / 3.0,
    }


def run_experiment(
    records: Sequence[Dict[str, Any]],
    lambda_grid: Sequence[float] = LAMBDA_GRID,
    decision_threshold: float = DECISION_THRESHOLD,
) -> Dict[str, Any]:
    """Run the full nested-CV gate experiment on ``records`` and return key metrics.

    The returned dict is the ``key_metrics`` payload of ``metrics.json``.  All
    gate numbers are out-of-fold; fixed-tau baselines are parameter-free rules
    evaluated on the full set (no fitting, hence no leakage possible).
    """
    X = build_feature_matrix(records)
    out = build_outcomes(records)
    n = len(records)
    foveac_hit = out["foveac_hit"]
    rigid035_hit = out["rigid035_hit"]
    s1_hit = out["s1_hit"]
    dist = out["dist_s1_foveac"]
    y_star = out["y_star"]
    v = out["v"]

    # ---- Primary gate: nested 5-fold CV logistic regression on y* ----------------
    oof, fold_info = nested_cv_oof_proba(X, y_star, lambda_grid=lambda_grid)
    esc_05 = oof >= decision_threshold
    primary_05 = simulate_policy(esc_05, foveac_hit, rigid035_hit)
    conf = confusion_counts(y_star, esc_05)
    tp, fp, fn = conf["tp"], conf["fp"], conf["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    # Frontier: rank-matched operating points at decile escalation rates.
    frontier = []
    for target in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        esc = rank_matched_escalation(oof, target)
        m = simulate_policy(esc, foveac_hit, rigid035_hit)
        frontier.append(
            {
                "target_escalation_rate": target,
                "escalation_rate": m["escalation_rate"],
                "call_savings_rate": m["call_savings_rate"],
                "accuracy": m["accuracy"],
                "hits": m["hits"],
            }
        )

    # ---- Fixed-tau baselines and reference policies (full-set, no fitting) --------
    baselines: Dict[str, Any] = {
        "s1_alone": _policy_entry("s1_alone", np.zeros(n, bool), foveac_hit, rigid035_hit)
        | {"accuracy": float(s1_hit.mean()), "hits": int(s1_hit.sum())},
        "foveac_alone_accept_all": _policy_entry(
            "foveac_alone_accept_all", np.zeros(n, bool), foveac_hit, rigid035_hit
        ),
        "rigid035_alone_escalate_all": _policy_entry(
            "rigid035_alone_escalate_all", np.ones(n, bool), foveac_hit, rigid035_hit
        ),
    }
    # s1_alone is a 1-call policy; overwrite the call model for clarity.
    baselines["s1_alone"].update(
        {
            "escalation_rate": 0.0,
            "call_savings_rate": None,
            "expected_calls_per_sample": 1.0,
            "total_calls": n,
            "note": "single pass-1 prediction; not a cascade policy",
        }
    )
    tau_entries: Dict[str, Any] = {}
    for tau in TAU_BASELINES:
        esc = fixed_tau_escalation(dist, tau)
        m = _policy_entry(f"tau_{int(tau)}", esc, foveac_hit, rigid035_hit)
        m["tau_norm1000"] = tau
        m["agreed_count"] = int((~esc).sum())
        tau_entries[f"tau_{int(tau)}"] = m
        baselines[f"tau_{int(tau)}"] = m
    oracle_esc = (rigid035_hit & ~foveac_hit)
    baselines["oracle_escalate_iff_strictly_helps"] = _policy_entry(
        "oracle_escalate_iff_strictly_helps", oracle_esc, foveac_hit, rigid035_hit
    )

    # Reproduction check against the published v10 forensics numbers.
    reproduction = {
        "n_samples_expected": PUBLISHED["n_samples"],
        "n_samples_observed": n,
        "s1_hits_expected": PUBLISHED["s1_hits"],
        "s1_hits_observed": int(s1_hit.sum()),
        "rigid035_hits_expected": PUBLISHED["rigid035_hits"],
        "rigid035_hits_observed": int(rigid035_hit.sum()),
        "foveac_hits_expected": PUBLISHED["foveac_hits"],
        "foveac_hits_observed": int(foveac_hit.sum()),
        "oracle_union_hits_expected": PUBLISHED["oracle_union_hits"],
        "oracle_union_hits_observed": int((rigid035_hit | foveac_hit).sum()),
    }
    for tau in TAU_BASELINES:
        key = f"tau{int(tau)}"
        reproduction[f"{key}_agreed_expected"] = PUBLISHED[f"{key}_agreed"]
        reproduction[f"{key}_agreed_observed"] = tau_entries[f"tau_{int(tau)}"]["agreed_count"]
        reproduction[f"{key}_hits_expected"] = PUBLISHED[f"{key}_hits"]
        reproduction[f"{key}_hits_observed"] = tau_entries[f"tau_{int(tau)}"]["hits"]
    reproduction["all_match"] = all(
        reproduction[f"{k}_expected"] == reproduction[f"{k}_observed"]
        for k in (
            "n_samples",
            "s1_hits",
            "rigid035_hits",
            "foveac_hits",
            "oracle_union_hits",
            "tau15_agreed",
            "tau15_hits",
            "tau25_agreed",
            "tau25_hits",
            "tau40_agreed",
            "tau40_hits",
        )
    )

    # ---- Rank-matched comparison: gate vs fixed tau at identical call budgets ----
    rank_matched = {}
    for tau in TAU_BASELINES:
        tau_m = tau_entries[f"tau_{int(tau)}"]
        target = tau_m["escalation_rate"]
        esc = rank_matched_escalation(oof, target)
        g = simulate_policy(esc, foveac_hit, rigid035_hit)
        rank_matched[f"vs_tau_{int(tau)}"] = {
            "target_escalation_rate": target,
            "gate_escalation_rate": g["escalation_rate"],
            "gate_call_savings_rate": g["call_savings_rate"],
            "gate_accuracy": g["accuracy"],
            "gate_hits": g["hits"],
            "tau_accuracy": tau_m["accuracy"],
            "tau_hits": tau_m["hits"],
            "tau_call_savings_rate": tau_m["call_savings_rate"],
            "accuracy_delta_pp": 100.0 * (g["accuracy"] - tau_m["accuracy"]),
            "hits_delta": g["hits"] - tau_m["hits"],
        }

    # ---- Secondary diagnostics (same nested-CV protocol) --------------------------
    oof_rigid, _ = nested_cv_oof_proba(X, out["y_rigid035"], lambda_grid=lambda_grid)
    oof_foveac, _ = nested_cv_oof_proba(X, out["y_foveac"], lambda_grid=lambda_grid)
    auc_rigid = roc_auc(out["y_rigid035"], oof_rigid)
    auc_foveac = roc_auc(out["y_foveac"], oof_foveac)

    # Alternative single-logistic formulation: escalate iff P(foveac hit) is LOW.
    alt_frontier = {}
    for tau in TAU_BASELINES:
        target = tau_entries[f"tau_{int(tau)}"]["escalation_rate"]
        k = int(round(target * n))
        esc = np.zeros(n, dtype=bool)
        if k > 0:
            order = np.argsort(oof_foveac, kind="mergesort")  # lowest P(foveac hit) first
            esc[order[:k]] = True
        m = simulate_policy(esc, foveac_hit, rigid035_hit)
        alt_frontier[f"at_tau_{int(tau)}_budget"] = {
            "escalation_rate": m["escalation_rate"],
            "accuracy": m["accuracy"],
            "tau_accuracy": tau_entries[f"tau_{int(tau)}"]["accuracy"],
            "accuracy_delta_pp": 100.0
            * (m["accuracy"] - tau_entries[f"tau_{int(tau)}"]["accuracy"]),
        }

    # Lambda sensitivity: plain 5-fold CV at each fixed grid lambda (diagnostic only,
    # shows whether ANY regularization strength recovers ranking signal for y*).
    lambda_sensitivity = []
    for lam in lambda_grid:
        oof_lam = plain_cv_oof_proba(X, y_star, lam)
        lambda_sensitivity.append(
            {
                "lambda": float(lam),
                "oof_roc_auc": roc_auc(y_star, oof_lam),
                "oof_log_loss": log_loss(y_star, oof_lam),
            }
        )

    # Random-escalation reference: expected accuracy if the escalated subset were
    # chosen uniformly at random at the same rate (chance-level gate behavior).
    foveac_acc = float(foveac_hit.mean())
    rigid_acc = float(rigid035_hit.mean())
    random_reference = {}
    for tau in TAU_BASELINES:
        q = tau_entries[f"tau_{int(tau)}"]["escalation_rate"]
        random_reference[f"at_tau_{int(tau)}_rate"] = {
            "escalation_rate": q,
            "expected_accuracy_if_random": (1.0 - q) * foveac_acc + q * rigid_acc,
            "gate_accuracy_rank_matched": rank_matched[f"vs_tau_{int(tau)}"]["gate_accuracy"],
            "tau_accuracy": tau_entries[f"tau_{int(tau)}"]["accuracy"],
        }

    # Mechanism table: escalation value E[v] and P(y*) across dist_s1_foveac bins.
    mechanism = []
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        if lo == 0.0:
            mask = dist <= hi
        else:
            mask = (dist > lo) & (dist <= hi)
        if not mask.any():
            continue
        mechanism.append(
            {
                "dist_bin": f"({lo:g}, {hi:g}]" if np.isfinite(hi) else f"({lo:g}, inf)",
                "n": int(mask.sum()),
                "foveac_acc": float(foveac_hit[mask].mean()),
                "rigid035_acc": float(rigid035_hit[mask].mean()),
                "escalation_value_E[v]_pp": 100.0 * float(v[mask].mean()),
                "P(y_star)": float(y_star[mask].mean()),
                "P(v=-1)": float((v[mask] == -1.0).mean()),
            }
        )

    # ---- Latency estimate ----------------------------------------------------------
    est_seconds_per_pass = float(out["dt_s"].mean()) / PROBE_FORWARDS_PER_SAMPLE
    d = X.shape[1]
    gate_flops = 2 * d + 5  # d mults + d adds for z, + bias add, + exp + div (approx)
    latency_policies = {
        "gate_at_threshold_0.5": _latency_entry(primary_05, est_seconds_per_pass),
        "gate_rank_matched_tau15": _latency_entry(
            simulate_policy(
                rank_matched_escalation(oof, tau_entries["tau_15"]["escalation_rate"]),
                foveac_hit,
                rigid035_hit,
            ),
            est_seconds_per_pass,
        ),
        "tau_15": _latency_entry(tau_entries["tau_15"], est_seconds_per_pass),
        "tau_25": _latency_entry(tau_entries["tau_25"], est_seconds_per_pass),
        "always_escalate_rigid035": _latency_entry(
            baselines["rigid035_alone_escalate_all"], est_seconds_per_pass
        ),
        "always_accept_foveac": _latency_entry(
            baselines["foveac_alone_accept_all"], est_seconds_per_pass
        ),
    }

    n_models = OUTER_FOLDS * (1 + INNER_FOLDS * len(lambda_grid))
    key_metrics: Dict[str, Any] = {
        "dataset": {
            "n_samples": n,
            "source": DEFAULT_DATA_PATH,
            "n_features": d,
            "feature_names": list(FEATURE_NAMES),
            "log1p_features": sorted(LOG1P_FEATURES),
            "zero_gt_features": True,
        },
        "label": {
            "name": "oracle_escalation_y_star",
            "definition": "1 iff rigid035 hit AND foveac miss (escalation strictly helps); 0 otherwise (accept; ties save the 3rd call)",
            "prevalence": float(y_star.mean()),
            "n_positive": int(y_star.sum()),
            "value_counts": {
                "v_plus1_escalation_helps": int((v == 1.0).sum()),
                "v_zero_tie": int((v == 0.0).sum()),
                "v_minus1_escalation_hurts": int((v == -1.0).sum()),
            },
        },
        "cv_protocol": {
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "seed": CV_SEED,
            "lambda_grid": list(lambda_grid),
            "lambda_selection": "inner 4-fold CV on outer-train only, min mean inner-OOF log-loss (ties -> smaller lambda)",
            "standardization": "z-score fit on outer-train rows only",
            "decision_threshold": decision_threshold,
            "selected_lambda_per_outer_fold": [fi["selected_lambda"] for fi in fold_info],
            "fold_info": fold_info,
        },
        "param_count": {
            "features_per_model": d,
            "bias_per_model": 1,
            "params_per_model": d + 1,
            "models_trained_total": n_models,
            "total_params_fit_across_cv": n_models * (d + 1),
            "gate_inference_flops_per_sample_approx": gate_flops,
        },
        "primary_gate_y_star": {
            "oof_log_loss": log_loss(y_star, oof),
            "oof_brier_score": brier_score(y_star, oof),
            "oof_roc_auc": roc_auc(y_star, oof),
            "oof_ece_10bin": expected_calibration_error(y_star, oof),
            "oof_proba_min": float(oof.min()),
            "oof_proba_max": float(oof.max()),
            "at_decision_threshold": {
                "threshold": decision_threshold,
                "accuracy": primary_05["accuracy"],
                "hits": primary_05["hits"],
                "escalation_rate": primary_05["escalation_rate"],
                "call_savings_rate": primary_05["call_savings_rate"],
                "expected_calls_per_sample": primary_05["expected_calls_per_sample"],
                "confusion_vs_y_star": conf,
                "precision": precision,
                "recall": recall,
            },
            "frontier_rank_matched_deciles": frontier,
            "rank_matched_vs_fixed_tau": rank_matched,
        },
        "baselines": baselines,
        "baseline_reproduction_vs_published_spec": reproduction,
        "secondary_diagnostics": {
            "hit_likelihood_oof_auc": {
                "rigid035_hit": auc_rigid,
                "foveac_hit": auc_foveac,
                "note": "same nested-CV protocol; measures whether the features predict pass success at all",
            },
            "alternative_foveac_failure_gate": {
                "rule": "escalate iff OOF P(foveac hit) among the lowest k (rank-matched to tau budget)",
                "oof_auc_foveac_hit": auc_foveac,
                "rank_matched": alt_frontier,
            },
            "lambda_sensitivity_plain_5fold_cv": {
                "note": "plain (non-nested) 5-fold CV at each fixed grid lambda; diagnostic for whether any regularization strength recovers y* ranking signal",
                "per_lambda": lambda_sensitivity,
            },
            "random_escalation_reference": {
                "note": "expected accuracy if the escalated subset were chosen uniformly at random at the same rate; a gate at chance level matches this line",
                "foveac_acc": foveac_acc,
                "rigid035_acc": rigid_acc,
                "at_tau_rates": random_reference,
            },
            "escalation_value_by_dist_bin": mechanism,
        },
        "latency_est": {
            "model_assumption": (
                "per-pass seconds = mean(dt_s)/4 because the v10 probe ran 4 forwards per "
                "sample (s1, rigid035, fovea top-1, fovea cluster); rough proxy only"
            ),
            "probe_forwards_per_sample": PROBE_FORWARDS_PER_SAMPLE,
            "mean_dt_s_per_sample": float(out["dt_s"].mean()),
            "est_seconds_per_pass": est_seconds_per_pass,
            "gate_inference": {
                "params": d + 1,
                "flops_per_sample_approx": gate_flops,
                "note": "negligible (<0.01 ms) next to a model forward pass",
            },
            "policies": latency_policies,
        },
    }
    return key_metrics


# --------------------------------------------------------------------------------------
# Test loading + metrics.json assembly
# --------------------------------------------------------------------------------------


def load_test_module() -> Any:
    """Import ``test_module.py`` from this directory (works when run as a script)."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location("test_module", TEST_MODULE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load test module from {TEST_MODULE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_unit_tests() -> Dict[str, Any]:
    """Execute the unittest suite in ``test_module.py`` programmatically.

    Returns ``tests_run``, ``tests_passed``, ``tests_failed`` (failures+errors),
    ``tests_skipped`` and ``exit`` (0 iff nothing failed).
    """
    mod = load_test_module()
    suite = unittest.TestLoader().loadTestsFromModule(mod)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    failed = len(result.failures) + len(result.errors)
    skipped = len(result.skipped)
    run = result.testsRun
    return {
        "tests_run": run,
        "tests_passed": run - failed - skipped,
        "tests_failed": failed,
        "tests_skipped": skipped,
        "exit": 0 if failed == 0 else 1,
        "output": stream.getvalue(),
    }


def build_metrics_payload(test_result: Dict[str, Any], key_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble the exact top-level ``metrics.json`` schema."""
    gate = key_metrics["primary_gate_y_star"]
    rm = gate["rank_matched_vs_fixed_tau"]
    notes = (
        "Nested 5-fold CV (inner 4-fold lambda selection) L2-logistic gate on 6 zero-GT "
        "features predicting the oracle escalation label y*=1{rigid035 hit & foveac miss}. "
        f"OOF AUC={gate['oof_roc_auc']:.4f} (near chance): the binary escalation label is "
        "barely predictable from these features, so at threshold 0.5 the gate never "
        f"escalates (acc={gate['at_decision_threshold']['accuracy']*100:.2f}%, 100% of 3rd "
        "calls saved). At call budgets rank-matched to the fixed gates the learned gate "
        f"trails them: vs tau=15 {rm['vs_tau_15']['gate_accuracy']*100:.2f}% vs "
        f"{rm['vs_tau_15']['tau_accuracy']*100:.2f}% "
        f"({rm['vs_tau_15']['accuracy_delta_pp']:+.2f}pp), vs tau=25 "
        f"{rm['vs_tau_25']['gate_accuracy']*100:.2f}% vs "
        f"{rm['vs_tau_25']['tau_accuracy']*100:.2f}% "
        f"({rm['vs_tau_25']['accuracy_delta_pp']:+.2f}pp). Hit likelihood itself IS "
        "predictable (OOF AUC rigid035="
        f"{key_metrics['secondary_diagnostics']['hit_likelihood_oof_auc']['rigid035_hit']:.3f}, "
        "foveac="
        f"{key_metrics['secondary_diagnostics']['hit_likelihood_oof_auc']['foveac_hit']:.3f}) "
        "but the escalation delta is not; E[v] flips sign near dist_s1_foveac~15-25, which "
        "the fixed tau rule captures exactly and no linear gate on these features "
        "reproduces. Recommendation for v12: keep the fixed tau=15 (accuracy-first) or "
        "tau=25 (savings-first) disagreement gate; see NOTES.md."
    )
    leakage_check = (
        "Zero GT peeking: the 6 features (s1_entropy_norm, s1_peak_conf, "
        "s1_peak_margin_r1, dist_s1_foveac, dist_s1_fovea1, fovea_num_clusters) are all "
        "runtime quantities computed from model outputs after pass 2 (pass-1 attention "
        "statistics + pass-1/pass-2 prediction disagreements + cluster count); the GT "
        "bbox never enters the feature matrix. GT is used ONLY offline to (a) build the "
        "training label y* and (b) score hit outcomes. Strict CV: every sample's OOF "
        "probability comes from a model whose outer-training fold excluded that sample; "
        "z-score standardization is fit on outer-train rows only; the L2 lambda is chosen "
        "by an inner 4-fold CV inside the outer-train rows only (nested CV), so no "
        "held-out fold influences preprocessing, model selection, or fitting. Verified "
        "by unit test: flipping one sample's label leaves its own OOF probability "
        "bit-identical. Fixed-tau baselines are parameter-free rules evaluated on the "
        "full set (no fitting, so no leakage is possible). All folds/seeds are fixed "
        "(seed=42) and the IRLS solver is deterministic, so the whole pipeline is "
        "bit-reproducible."
    )
    return {
        "job_id": JOB_ID,
        "subcat": SUBCAT,
        "title": TITLE,
        "test_exit": int(test_result["exit"]),
        "tests_passed": int(test_result["tests_passed"]),
        "tests_failed": int(test_result["tests_failed"]),
        "key_metrics": key_metrics,
        "leakage_check": leakage_check,
        "notes": notes,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run tests + experiment and write ``metrics.json``; returns process exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    data_path = argv[0] if argv else DEFAULT_DATA_PATH
    print(f"[ {JOB_ID} ] loading records from {data_path}")
    records = load_records(data_path)
    print(f"[ {JOB_ID} ] n={len(records)} samples; running unit tests ...")
    test_result = run_unit_tests()
    print(test_result["output"])
    print(
        f"[ {JOB_ID} ] tests: run={test_result['tests_run']} "
        f"passed={test_result['tests_passed']} failed={test_result['tests_failed']} "
        f"skipped={test_result['tests_skipped']} exit={test_result['exit']}"
    )
    print(f"[ {JOB_ID} ] running nested-CV experiment ...")
    key_metrics = run_experiment(records)
    payload = build_metrics_payload(test_result, key_metrics)
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")
    gate = key_metrics["primary_gate_y_star"]
    print(f"[ {JOB_ID} ] wrote {METRICS_PATH}")
    print(
        f"[ {JOB_ID} ] OOF AUC={gate['oof_roc_auc']:.4f} "
        f"logloss={gate['oof_log_loss']:.4f} "
        f"acc@0.5={gate['at_decision_threshold']['accuracy']*100:.2f}% "
        f"esc@0.5={gate['at_decision_threshold']['escalation_rate']*100:.2f}%"
    )
    for k, v in gate["rank_matched_vs_fixed_tau"].items():
        print(
            f"[ {JOB_ID} ] {k}: gate={v['gate_accuracy']*100:.2f}% vs tau="
            f"{v['tau_accuracy']*100:.2f}% ({v['accuracy_delta_pp']:+.2f}pp) "
            f"at esc={v['target_escalation_rate']*100:.2f}%"
        )
    return int(test_result["exit"])


if __name__ == "__main__":
    sys.exit(main())
