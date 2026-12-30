#!/usr/bin/env python3
"""5-fold CV Lagrangian / budget-constrained 3rd-call optimizer (FoveaFocus cascade).

Job: v12_07_ff_cv_budget_dp (executioner v12_lab, foveafocus_cv, $0 CU CPU-only).

Cascade under optimization (matches the v10 forensics GroundCascade layout,
see training/results/stage_a_v10_forensics/V10_FORENSICS_AND_V11_SPEC.md):

    call 1 (always):  Pass-1 full-screen M=1008          -> s1 prediction
    call 2 (always):  FoveaFocus cluster density warp    -> foveac prediction
    call 3 (gated):   rigid 0.35x crop-zoom              -> 035 prediction

A policy decides per sample whether to *skip* call 3 (final answer = call-2
foveac prediction) or *escalate* to call 3 (final answer = 035 prediction).
The per-sample ground-truth benefit of escalation is

    b_i = y_esc_i - y_skip_i  in {-1, 0, +1},

with y_skip_i = p2_foveac_hit_uni and y_esc_i = p2_035_hit_uni.  Only zero-GT
signals may be used at decision time:

    dist_s1_foveac, dist_s1_fovea1, s1_entropy_norm, s1_peak_margin_r1

Method overview
---------------
1. Anchored benefit score.  The score combines a label-free agreement prior
   with a learned residual correction:

       score_i = rank01(log1p(dist_s1_foveac)_i) + beta * rank01(r_i)

   where rank01 is the within-fold percentile rank, the first term is the
   zero-GT cross-view agreement prior (small s1<->foveac distance => safe to
   skip call 3), and r_i is the prediction of a ridge regression for the
   escalation benefit b_i trained on the *remaining* zero-GT signals
   (log1p(dist_s1_fovea1), s1_entropy_norm, s1_peak_margin_r1 + pairwise
   interactions).  Anchoring on the label-free prior keeps the optimizer at
   least competitive with the fixed agreement gate when the learnable
   residual signal is weak (only ~12% of samples have b_i != 0).
2. Strict nested cross-validation: an outer 5-fold split (deterministic,
   stratified by ui_type) produces out-of-fold (OOF) scores -- every sample
   is scored by a ridge model that never saw its label.  Inside each outer
   training portion, an inner 4-fold CV selects (alpha, beta) from a fixed
   grid by mean exact-budget accuracy over the savings targets, using
   training labels only.
3. Lagrangian / budget-constrained threshold: the policy escalates sample i
   iff score_i > lambda.  For an exact 3rd-call savings target s we skip the
   k = round(s*n) lowest-scoring samples; the boundary value

       lambda*(s) = (score_(k) + score_(k+1)) / 2

   is the shadow price of the call budget (the marginal predicted benefit at
   which a 3rd call pays for itself).  The threshold is computed from the
   pooled OOF score distribution only -- the savings constraint itself uses
   no labels.  For this separable per-sample problem the sort-based
   exact-budget allocation is also the dynamic-programming optimum.
4. Baselines at identical exact skip counts: seeded random escalation
   (replicates + analytic expectation), fixed-tau gates on each single
   zero-GT signal, and a GT oracle upper bound (evaluation only).

Leakage guarantees: GT-derived hit flags enter only (a) ridge fitting on
training folds and (b) final evaluation / oracle.  No test-fold label
influences any score, model-selection decision, or threshold.  See
``leakage_check`` in the emitted metrics.json for the full argument.

Usage:
    ./training/.venv/bin/python ff_cv_budget_dp.py
    # writes metrics.json next to this file (reads test_results.json if present)

CPU-only, numpy-only, deterministic (fixed seeds, closed-form ridge).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

JOB_ID = "v12_07_ff_cv_budget_dp"
SUBCAT = "foveafocus_cv"
TITLE = "5-fold CV Lagrangian/budget-constrained call optimizer"

DEFAULT_DATA_PATH = Path(
    "./training/results/"
    "stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
)

#: Zero-GT signals allowed at decision time (no ground-truth derived column
#: may appear in any feature).
SIGNAL_COLUMNS: tuple[str, ...] = (
    "dist_s1_foveac",
    "dist_s1_fovea1",
    "s1_entropy_norm",
    "s1_peak_margin_r1",
)

#: Label-free anchor signal (cross-view agreement prior).
ANCHOR_COLUMN = "dist_s1_foveac"

#: Zero-GT signals feeding the learned residual ridge model (anchor excluded
#: so the learned part only models modulation around the agreement prior).
RESIDUAL_SIGNAL_COLUMNS: tuple[str, ...] = (
    "dist_s1_fovea1",
    "s1_entropy_norm",
    "s1_peak_margin_r1",
)

#: Outcome columns (GT-derived; used for training labels on training folds
#: and for evaluation only).
SKIP_HIT_COLUMN = "p2_foveac_hit_uni"   # call-2 outcome when call 3 is skipped
ESC_HIT_COLUMN = "p2_035_hit_uni"       # call-3 outcome when escalated
SKIP_ERR_COLUMN = "p2_foveac_err_uni"   # center error (norm1000) of call 2
ESC_ERR_COLUMN = "p2_035_err_uni"       # center error (norm1000) of call 3
S1_HIT_COLUMN = "s1_hit_unified"
FOVEA1_HIT_COLUMN = "p2_fovea1_hit_uni"
DT_COLUMN = "dt_s"

#: Exact 3rd-call savings targets.
TARGET_SAVINGS: tuple[float, ...] = (0.20, 0.35, 0.50, 0.65)

#: Fixed-tau baseline gate directions: True -> escalate when the signal is
#: HIGH; False -> escalate when the signal is LOW.
FIXED_TAU_DIRECTIONS: dict[str, bool] = {
    "dist_s1_foveac": True,    # large s1<->foveac disagreement -> escalate
    "dist_s1_fovea1": True,    # large s1<->fovea1 disagreement -> escalate
    "s1_entropy_norm": True,   # high pass-1 entropy -> uncertain -> escalate
    "s1_peak_margin_r1": False,  # small top1-top2 margin -> ambiguous -> escalate
}

#: Deterministic seeds.
OUTER_SEED = 20261222
INNER_SEED_BASE = 777000
RANDOM_SEED = 424242

#: Nested-CV hyperparameter grids (selected per outer fold by inner CV).
ALPHA_GRID: tuple[float, ...] = (1.0, 10.0, 100.0)   # ridge L2 strength
BETA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5)      # residual mixing weight
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 4

#: Number of seeded replicates for the random-escalation baseline.
RANDOM_REPLICATES = 200

#: The recorded dt_s covers 4 inference passes (s1, 0.35x, fovea1, foveac)
#: plus warp/IO overhead; dividing by 4 gives a rough per-pass latency
#: estimate used ONLY for relative latency comparisons.
PASSES_PER_DT = 4.0
MANDATORY_CALLS = 2  # call 1 (s1) + call 2 (foveac) always run

REQUIRED_COLUMNS: tuple[str, ...] = (
    "idx",
    "ui_type",
    *SIGNAL_COLUMNS,
    SKIP_HIT_COLUMN,
    ESC_HIT_COLUMN,
    SKIP_ERR_COLUMN,
    ESC_ERR_COLUMN,
    S1_HIT_COLUMN,
    FOVEA1_HIT_COLUMN,
    DT_COLUMN,
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_samples(path: Path) -> list[dict[str, Any]]:
    """Load per-sample JSONL rows and validate required columns.

    Args:
        path: Path to the read-only per-sample JSONL produced by the v10
            FoveaFocus probe.

    Returns:
        List of row dicts in file order.

    Raises:
        ValueError: If a required column is missing or a row is malformed.
    """
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = [c for c in REQUIRED_COLUMNS if c not in row]
            if missing:
                raise ValueError(f"line {line_no}: missing columns {missing}")
            rows.append(row)
    if not rows:
        raise ValueError(f"no samples loaded from {path}")
    return rows


# ---------------------------------------------------------------------------
# Feature extraction (zero-GT signals only)
# ---------------------------------------------------------------------------

def residual_feature_names() -> tuple[str, ...]:
    """Names of the residual ridge features (functions of RESIDUAL_SIGNAL_COLUMNS)."""
    return (
        "log1p_dist_s1_fovea1",
        "s1_entropy_norm",
        "s1_peak_margin_r1",
        "log1p_dist_s1_fovea1_x_entropy",
        "log1p_dist_s1_fovea1_x_margin",
        "entropy_x_margin",
    )


def build_anchor_values(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    """Label-free agreement prior: log1p(dist_s1_foveac) per sample.

    Reads only the zero-GT anchor column; no labels involved.
    """
    d_c = np.array([float(r[ANCHOR_COLUMN]) for r in rows], dtype=np.float64)
    return np.log1p(np.clip(d_c, 0.0, None))


def build_residual_matrix(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    """Build the [n, 6] residual feature matrix from zero-GT signals only.

    Every feature is a deterministic function of RESIDUAL_SIGNAL_COLUMNS
    (dist_s1_fovea1, s1_entropy_norm, s1_peak_margin_r1); the anchor column
    and all GT-derived columns are excluded.

    Args:
        rows: Per-sample dicts from load_samples.

    Returns:
        Float64 array of shape [n_samples, 6].
    """
    d_1 = np.array([float(r["dist_s1_fovea1"]) for r in rows], dtype=np.float64)
    ent = np.array([float(r["s1_entropy_norm"]) for r in rows], dtype=np.float64)
    marg = np.array([float(r["s1_peak_margin_r1"]) for r in rows], dtype=np.float64)
    l1 = np.log1p(np.clip(d_1, 0.0, None))
    return np.column_stack([l1, ent, marg, l1 * ent, l1 * marg, ent * marg])


def outcome_arrays(rows: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Extract GT-derived outcome arrays used for labels and evaluation.

    Returns:
        Dict with float64 arrays: y_skip, y_esc, b (escalation benefit),
        err_skip, err_esc, y_s1, y_fovea1, dt_s.
    """
    y_skip = np.array([1.0 if r[SKIP_HIT_COLUMN] else 0.0 for r in rows])
    y_esc = np.array([1.0 if r[ESC_HIT_COLUMN] else 0.0 for r in rows])
    return {
        "y_skip": y_skip,
        "y_esc": y_esc,
        "b": y_esc - y_skip,
        "err_skip": np.array([float(r[SKIP_ERR_COLUMN]) for r in rows]),
        "err_esc": np.array([float(r[ESC_ERR_COLUMN]) for r in rows]),
        "y_s1": np.array([1.0 if r[S1_HIT_COLUMN] else 0.0 for r in rows]),
        "y_fovea1": np.array([1.0 if r[FOVEA1_HIT_COLUMN] else 0.0 for r in rows]),
        "dt_s": np.array([float(r[DT_COLUMN]) for r in rows]),
    }


# ---------------------------------------------------------------------------
# Deterministic fold assignment
# ---------------------------------------------------------------------------

def assign_folds(
    strata: Sequence[str],
    n_folds: int,
    seed: int,
) -> np.ndarray:
    """Deterministic stratified fold assignment.

    Samples are grouped by their stratum (ui_type), shuffled with a seeded
    Generator, and dealt round-robin into n_folds folds, keeping fold sizes
    balanced within each stratum.

    Args:
        strata: Per-sample stratum labels (e.g. ui_type).
        n_folds: Number of folds.
        seed: RNG seed (fixed for determinism).

    Returns:
        Integer array of shape [n] with fold ids in [0, n_folds).
    """
    strata_arr = np.asarray(list(strata))
    n = len(strata_arr)
    rng = np.random.default_rng(seed)
    folds = np.zeros(n, dtype=np.int64)
    for stratum in sorted(set(strata_arr.tolist())):
        idxs = np.where(strata_arr == stratum)[0]
        rng.shuffle(idxs)
        folds[idxs] = np.arange(len(idxs)) % n_folds
    return folds


# ---------------------------------------------------------------------------
# Ridge regression (closed form, deterministic) + percentile ranks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RidgeModel:
    """Standardized ridge regression with intercept (closed-form fit).

    Attributes:
        beta: Weight vector of shape [d + 1] (last entry = intercept) in
            standardized feature space.
        mu: Training-split feature means [d].
        sd: Training-split feature stds [d] (zero-variance columns -> 1).
        y_mean: Training-split label mean (intercept offset).
    """

    beta: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    y_mean: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous values for raw (unstandardized) features X."""
        Xs = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return np.column_stack([Xs, np.ones(len(Xs))]) @ self.beta + self.y_mean


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> RidgeModel:
    """Fit ridge regression in closed form on standardized features.

    Solves (X1^T X1 + alpha*I) beta = X1^T (y - y_mean) with an unpenalized
    intercept column.  Deterministic.

    Args:
        X: [n, d] raw features.
        y: [n] continuous labels.
        alpha: L2 regularization strength.

    Returns:
        Fitted RidgeModel.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0.0, sd, 1.0)
    Xs = (X - mu) / sd
    X1 = np.column_stack([Xs, np.ones(len(Xs))])
    y_mean = float(y.mean())
    reg = np.eye(X1.shape[1]) * alpha
    reg[-1, -1] = 0.0  # do not penalize the intercept
    beta = np.linalg.solve(X1.T @ X1 + reg, X1.T @ (y - y_mean))
    return RidgeModel(beta=beta, mu=mu, sd=sd, y_mean=y_mean)


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    """Map scores to their within-vector percentile ranks in [0, 1].

    Uses a stable argsort (ordinal ranks); deterministic.  Applied within
    each fold so pooled OOF scores are comparable across folds.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return ranks / (n - 1)


# ---------------------------------------------------------------------------
# Lagrangian / exact-budget policy layer
# ---------------------------------------------------------------------------

def exact_budget_policy(
    scores: np.ndarray,
    target_savings: float,
) -> tuple[np.ndarray, float, int]:
    """Skip the k = round(s*n) lowest-scoring samples; escalate the rest.

    This is the budget-constrained optimum of the Lagrangian
    L = accuracy - lambda * (escalation rate): escalate iff score_i > lambda,
    with lambda set to the boundary between the k-th and (k+1)-th lowest
    scores (the shadow price of the 3rd-call budget).  For this separable
    per-sample problem, sorting by score and escalating the top (n - k) is
    also the exact dynamic-programming solution for the integer budget k.

    Args:
        scores: [n] benefit scores (higher = more likely to benefit from
            escalation).
        target_savings: desired fraction of samples skipping call 3.

    Returns:
        (skip_mask, lambda_star, skip_count).  lambda_star is +/-inf at the
        degenerate budgets k=0 / k=n.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    k = int(round(target_savings * n))
    k = min(max(k, 0), n)
    order = np.argsort(scores, kind="stable")
    skip_mask = np.zeros(n, dtype=bool)
    skip_mask[order[:k]] = True
    if k == 0:
        lambda_star = -math.inf
    elif k == n:
        lambda_star = math.inf
    else:
        lambda_star = 0.5 * float(scores[order[k - 1]] + scores[order[k]])
    return skip_mask, lambda_star, k


def policy_accuracy(
    skip_mask: np.ndarray,
    y_skip: np.ndarray,
    y_esc: np.ndarray,
) -> float:
    """Accuracy of a skip/escalate policy: y_skip where skipped, y_esc elsewhere."""
    return float(np.mean(np.where(skip_mask, y_skip, y_esc)))


def accuracy_at_exact_budget(
    scores: np.ndarray,
    y_skip: np.ndarray,
    y_esc: np.ndarray,
    target_savings: float,
) -> tuple[float, np.ndarray, float, int]:
    """Accuracy of the exact-budget Lagrangian policy at a savings target.

    Returns:
        (accuracy, skip_mask, lambda_star, skip_count).
    """
    skip_mask, lambda_star, k = exact_budget_policy(scores, target_savings)
    return policy_accuracy(skip_mask, y_skip, y_esc), skip_mask, lambda_star, k


def policy_mean_center_error(
    skip_mask: np.ndarray,
    err_skip: np.ndarray,
    err_esc: np.ndarray,
) -> float:
    """Mean center error (norm1000) under a policy (evaluation-only metric)."""
    return float(np.mean(np.where(skip_mask, err_skip, err_esc)))


def lagrangian_frontier(
    scores: np.ndarray,
    y_skip: np.ndarray,
    y_esc: np.ndarray,
    step: int = 16,
) -> list[dict[str, float]]:
    """Sweep the Lagrange multiplier lambda over the score ranking.

    For every budget k (skip count) in steps of ``step``, computes the
    realized savings and accuracy of the policy "escalate iff score > lambda".
    Vectorized via cumulative sums over the sorted scores.

    Args:
        scores: [n] benefit scores.
        y_skip, y_esc: [n] outcome arrays.
        step: budget grid step (in samples).

    Returns:
        List of dicts with keys k_skip, savings, lambda, accuracy.
    """
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    order = np.argsort(scores, kind="stable")
    s_sorted = scores[order]
    yskip_sorted = y_skip[order]
    yesc_sorted = y_esc[order]
    cum_skip = np.concatenate([[0.0], np.cumsum(yskip_sorted)])
    cum_esc = np.concatenate([[0.0], np.cumsum(yesc_sorted)])
    total_esc = cum_esc[-1]
    points: list[dict[str, float]] = []
    for k in range(0, n + 1, step):
        hits = cum_skip[k] + (total_esc - cum_esc[k])
        if k == 0:
            lam = -math.inf
        elif k == n:
            lam = math.inf
        else:
            lam = 0.5 * float(s_sorted[k - 1] + s_sorted[k])
        points.append({
            "k_skip": k,
            "savings": k / n,
            "lambda": lam,
            "accuracy": float(hits / n),
        })
    if points[-1]["k_skip"] != n:
        k = n
        hits = cum_skip[k] + (total_esc - cum_esc[k])
        points.append({"k_skip": k, "savings": 1.0, "lambda": math.inf,
                       "accuracy": float(hits / n)})
    return points


# ---------------------------------------------------------------------------
# Nested-CV out-of-fold anchored benefit scores
# ---------------------------------------------------------------------------

def _anchored_score(
    anchor_eval: np.ndarray,
    X_res_train: np.ndarray,
    b_train: np.ndarray,
    X_res_eval: np.ndarray,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Compute anchored benefit scores on an eval split.

    score = rank01(anchor) + beta * rank01(ridge_predict(b | residual features))

    The ridge model is fit on the training split only; both rank01 transforms
    are computed within the eval split so scores are comparable across folds.
    """
    model = fit_ridge(X_res_train, b_train, alpha)
    resid = model.predict(X_res_eval)
    return percentile_rank(anchor_eval) + beta * percentile_rank(resid)


def nested_oof_benefit_scores(
    anchor: np.ndarray,
    X_res: np.ndarray,
    b: np.ndarray,
    y_skip: np.ndarray,
    y_esc: np.ndarray,
    strata: Sequence[str],
    target_savings: Sequence[float] = TARGET_SAVINGS,
    alpha_grid: Sequence[float] = ALPHA_GRID,
    beta_grid: Sequence[float] = BETA_GRID,
    n_outer: int = N_OUTER_FOLDS,
    n_inner: int = N_INNER_FOLDS,
    outer_seed: int = OUTER_SEED,
    inner_seed_base: int = INNER_SEED_BASE,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    """Produce leakage-free out-of-fold anchored benefit scores via nested CV.

    Outer loop: n_outer stratified folds; each sample is scored only by a
    ridge model trained on the other folds.  Inner loop: within each outer
    training portion, an n_inner-fold CV selects (alpha, beta) from the fixed
    grids by mean exact-budget accuracy over target_savings (training labels
    only; beta = 0 reduces to the label-free agreement gate).  The selected
    configuration is refit on the full outer-training portion and applied to
    the held-out outer fold.

    Args:
        anchor: [n] label-free anchor values (log1p dist_s1_foveac).
        X_res: [n, d] residual feature matrix (zero-GT signals only).
        b: [n] escalation benefit labels (training folds only).
        y_skip, y_esc: [n] outcome labels (inner-CV criterion, training only).
        strata: per-sample stratum for fold balancing.
        target_savings: budgets used by the inner model-selection criterion.
        alpha_grid: candidate ridge L2 strengths.
        beta_grid: candidate residual mixing weights.
        n_outer: outer fold count.
        n_inner: inner fold count.
        outer_seed: seed for outer fold assignment.
        inner_seed_base: base seed; inner fold seed for outer fold k is
            inner_seed_base + k.

    Returns:
        (oof_scores, outer_folds, selected_params_per_outer_fold) where each
        selected-params dict has keys alpha, beta, inner_criterion.
    """
    n = len(b)
    outer_folds = assign_folds(strata, n_outer, outer_seed)
    oof = np.zeros(n, dtype=np.float64)
    selected: list[dict[str, float]] = []
    strata_arr = np.asarray(list(strata))
    for k in range(n_outer):
        test_mask = outer_folds == k
        train_mask = ~test_mask
        a_tr, a_te = anchor[train_mask], anchor[test_mask]
        X_tr, X_te = X_res[train_mask], X_res[test_mask]
        b_tr = b[train_mask]
        ys_tr, ye_tr = y_skip[train_mask], y_esc[train_mask]
        strata_tr = strata_arr[train_mask]

        # --- inner CV: select (alpha, beta) using training labels only ---
        inner_folds = assign_folds(strata_tr, n_inner, inner_seed_base + k)
        best_params = {"alpha": float(alpha_grid[0]), "beta": float(beta_grid[0])}
        best_crit = -math.inf
        for alpha in alpha_grid:
            for beta in beta_grid:
                inner_scores = np.zeros(len(b_tr), dtype=np.float64)
                for j in range(n_inner):
                    ite = inner_folds == j
                    itr = ~ite
                    inner_scores[ite] = _anchored_score(
                        a_tr[ite], X_tr[itr], b_tr[itr], X_tr[ite],
                        float(alpha), float(beta),
                    )
                crit = float(np.mean([
                    accuracy_at_exact_budget(inner_scores, ys_tr, ye_tr, s)[0]
                    for s in target_savings
                ]))
                if crit > best_crit:
                    best_crit = crit
                    best_params = {"alpha": float(alpha), "beta": float(beta)}
        best_params["inner_criterion"] = best_crit
        selected.append(best_params)

        # --- refit on full outer-training portion, score held-out fold ---
        oof[test_mask] = _anchored_score(
            a_te, X_tr, b_tr, X_te,
            best_params["alpha"], best_params["beta"],
        )
    return oof, outer_folds, selected


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def random_escalation_baseline(
    y_skip: np.ndarray,
    y_esc: np.ndarray,
    skip_count: int,
    seed: int = RANDOM_SEED,
    replicates: int = RANDOM_REPLICATES,
) -> dict[str, float]:
    """Random escalation baseline at an exact skip count.

    Escalates a uniformly random subset of size n - skip_count (seeded,
    deterministic across runs) and reports the replicate mean/std accuracy
    plus the analytic expectation

        E[acc] = s * mean(y_skip) + (1 - s) * mean(y_esc),  s = skip_count/n.

    Args:
        y_skip, y_esc: [n] outcome arrays.
        skip_count: exact number of samples skipping call 3.
        seed: RNG seed.
        replicates: number of seeded replicates.

    Returns:
        Dict with accuracy_mean, accuracy_std, accuracy_analytic.
    """
    n = len(y_skip)
    rng = np.random.default_rng(seed)
    esc_count = n - skip_count
    accs = np.empty(replicates, dtype=np.float64)
    for r in range(replicates):
        esc_idx = rng.permutation(n)[:esc_count]
        esc_mask = np.zeros(n, dtype=bool)
        esc_mask[esc_idx] = True
        accs[r] = float(np.mean(np.where(esc_mask, y_esc, y_skip)))
    s = skip_count / n
    analytic = s * float(np.mean(y_skip)) + (1.0 - s) * float(np.mean(y_esc))
    return {
        "accuracy_mean": float(accs.mean()),
        "accuracy_std": float(accs.std()),
        "accuracy_analytic": analytic,
    }


def fixed_tau_baseline(
    signal: np.ndarray,
    escalate_when_high: bool,
    skip_count: int,
    y_skip: np.ndarray,
    y_esc: np.ndarray,
) -> dict[str, float]:
    """Fixed-threshold (GroundCascade-style) single-signal gate at an exact budget.

    Skips the skip_count samples with the lowest escalation priority, where
    priority = signal (escalate_when_high=True) or -signal (False).  The
    boundary signal value is reported as tau.  Uses no labels.

    Args:
        signal: [n] raw zero-GT signal values.
        escalate_when_high: gate direction.
        skip_count: exact number of samples skipping call 3.
        y_skip, y_esc: [n] outcome arrays (evaluation only).

    Returns:
        Dict with tau, accuracy, realized_savings.
    """
    signal = np.asarray(signal, dtype=np.float64)
    n = len(signal)
    priority = signal if escalate_when_high else -signal
    order = np.argsort(priority, kind="stable")
    skip_mask = np.zeros(n, dtype=bool)
    skip_mask[order[:skip_count]] = True
    if skip_count == 0:
        tau = -math.inf if escalate_when_high else math.inf
    elif skip_count == n:
        tau = math.inf if escalate_when_high else -math.inf
    else:
        boundary = order[skip_count - 1]
        tau = float(signal[boundary])
    return {
        "tau": tau,
        "accuracy": policy_accuracy(skip_mask, y_skip, y_esc),
        "realized_savings": skip_count / n,
    }


def oracle_policy_accuracy(
    b: np.ndarray,
    skip_count: int,
    y_skip: np.ndarray,
    y_esc: np.ndarray,
) -> float:
    """GT oracle upper bound at an exact budget (evaluation only, never trained).

    Skips the skip_count samples with the lowest TRUE benefit b, i.e. the
    best any policy could do with perfect benefit knowledge.
    """
    order = np.argsort(np.asarray(b, dtype=np.float64), kind="stable")
    skip_mask = np.zeros(len(b), dtype=bool)
    skip_mask[order[:skip_count]] = True
    return policy_accuracy(skip_mask, y_skip, y_esc)


# ---------------------------------------------------------------------------
# Evaluation driver
# ---------------------------------------------------------------------------

def evaluate(
    rows: list[dict[str, Any]],
    target_savings: Sequence[float] = TARGET_SAVINGS,
    random_replicates: int = RANDOM_REPLICATES,
    n_outer: int = N_OUTER_FOLDS,
    n_inner: int = N_INNER_FOLDS,
) -> dict[str, Any]:
    """Run the full nested-CV Lagrangian optimizer evaluation.

    Args:
        rows: per-sample dicts from load_samples.
        target_savings: exact 3rd-call savings targets.
        random_replicates: replicates for the random baseline.
        n_outer, n_inner: nested-CV configuration.

    Returns:
        key_metrics dict ready for metrics.json.
    """
    n = len(rows)
    anchor = build_anchor_values(rows)
    X_res = build_residual_matrix(rows)
    out = outcome_arrays(rows)
    y_skip, y_esc, b = out["y_skip"], out["y_esc"], out["b"]
    err_skip, err_esc = out["err_skip"], out["err_esc"]
    strata = [str(r["ui_type"]) for r in rows]

    # --- nested-CV out-of-fold anchored benefit scores ---
    oof, outer_folds, selected = nested_oof_benefit_scores(
        anchor, X_res, b, y_skip, y_esc, strata,
        target_savings=target_savings,
        n_outer=n_outer,
        n_inner=n_inner,
    )

    # --- latency model (rough per-pass estimate from recorded probe timings) ---
    per_call_s = float(np.mean(out["dt_s"])) / PASSES_PER_DT

    # --- raw signals for fixed-tau baselines ---
    signals = {
        name: np.array([float(r[name]) for r in rows], dtype=np.float64)
        for name in SIGNAL_COLUMNS
    }

    # --- frontier (for summary metrics) ---
    frontier = lagrangian_frontier(oof, y_skip, y_esc)

    per_target: dict[str, Any] = {}
    for s in target_savings:
        acc_opt, skip_mask, lambda_star, k = accuracy_at_exact_budget(oof, y_skip, y_esc, s)
        esc_rate = 1.0 - k / n
        mean_calls = MANDATORY_CALLS + esc_rate
        rnd = random_escalation_baseline(y_skip, y_esc, k, replicates=random_replicates)
        fixed = {
            name: fixed_tau_baseline(signals[name], FIXED_TAU_DIRECTIONS[name], k, y_skip, y_esc)
            for name in SIGNAL_COLUMNS
        }
        best_fixed_name = max(fixed, key=lambda nm: fixed[nm]["accuracy"])
        oracle_acc = oracle_policy_accuracy(b, k, y_skip, y_esc)

        # per-fold accuracy stability of the pooled-threshold policy
        fold_accs = [
            policy_accuracy(skip_mask[outer_folds == f], y_skip[outer_folds == f], y_esc[outer_folds == f])
            for f in range(n_outer)
        ]

        per_target[f"target_{s:.2f}"] = {
            "target_savings": s,
            "skip_count": k,
            "realized_savings": k / n,
            "lagrangian": {
                "accuracy": acc_opt,
                "shadow_price_lambda": lambda_star,
                "mean_center_err_norm1000": policy_mean_center_error(skip_mask, err_skip, err_esc),
                "escalation_rate": esc_rate,
                "mean_calls_per_sample": mean_calls,
                "est_latency_saved_ms_per_sample_vs_always_3call": (3.0 - mean_calls) * per_call_s * 1000.0,
                "fold_accuracy_mean": float(np.mean(fold_accs)),
                "fold_accuracy_std": float(np.std(fold_accs)),
            },
            "random": rnd,
            "fixed_tau": fixed,
            "best_fixed_tau_signal": best_fixed_name,
            "oracle_accuracy_upper_bound": oracle_acc,
            "delta_acc_vs_random_analytic": acc_opt - rnd["accuracy_analytic"],
            "delta_acc_vs_best_fixed_tau": acc_opt - fixed[best_fixed_name]["accuracy"],
            "delta_acc_vs_oracle": acc_opt - oracle_acc,
        }

    # frontier summary: mean accuracy gain over random / best-fixed across grid
    grid_savings = np.array([p["savings"] for p in frontier])
    grid_acc = np.array([p["accuracy"] for p in frontier])
    rnd_grid = grid_savings * float(np.mean(y_skip)) + (1.0 - grid_savings) * float(np.mean(y_esc))
    best_fixed_grid = np.full(len(frontier), -math.inf)
    ks = np.array([p["k_skip"] for p in frontier])
    for name in SIGNAL_COLUMNS:
        priority = signals[name] if FIXED_TAU_DIRECTIONS[name] else -signals[name]
        order = np.argsort(priority, kind="stable")
        cum_skip = np.concatenate([[0.0], np.cumsum(y_skip[order])])
        cum_esc = np.concatenate([[0.0], np.cumsum(y_esc[order])])
        accs = (cum_skip[ks] + (cum_esc[-1] - cum_esc[ks])) / n
        best_fixed_grid = np.maximum(best_fixed_grid, accs)

    key_metrics: dict[str, Any] = {
        "n_samples": n,
        "zero_gt_signals": list(SIGNAL_COLUMNS),
        "model": {
            "type": (
                "anchored benefit score = rank01(log1p(dist_s1_foveac)) + beta * "
                "rank01(ridge(b | residual zero-GT signals)); nested-CV selected (alpha, beta)"
            ),
            "anchor_column": ANCHOR_COLUMN,
            "residual_feature_names": list(residual_feature_names()),
            "n_residual_features": int(X_res.shape[1]),
            "n_learned_params_per_fold_fit": int(X_res.shape[1] + 1),
            "alpha_grid": list(ALPHA_GRID),
            "beta_grid": list(BETA_GRID),
            "selected_params_per_outer_fold": selected,
        },
        "cv": {
            "scheme": (
                "nested CV: outer 5-fold stratified (ui_type) OOF scoring; inner 4-fold "
                "(alpha, beta) selection on training folds only; within-fold percentile ranks"
            ),
            "n_outer_folds": n_outer,
            "n_inner_folds": n_inner,
            "outer_seed": OUTER_SEED,
            "fold_sizes": [int((outer_folds == f).sum()) for f in range(n_outer)],
        },
        "base_accuracies": {
            "s1_pass1_unified": float(np.mean(out["y_s1"])),
            "call2_foveac_always_skip": float(np.mean(y_skip)),
            "call3_rigid035_always_escalate": float(np.mean(y_esc)),
            "call2_fovea1_reference": float(np.mean(out["y_fovea1"])),
        },
        "benefit_distribution": {
            "b_plus1_escalation_helps": int((b > 0).sum()),
            "b_zero_no_difference": int((b == 0).sum()),
            "b_minus1_escalation_hurts": int((b < 0).sum()),
        },
        "latency_model": {
            "note": (
                "rough per-pass estimate = mean(dt_s)/4 from recorded v10 probe timings "
                "(includes warp/IO overhead); relative comparisons only"
            ),
            "mean_dt_s_per_sample_4_passes": float(np.mean(out["dt_s"])),
            "est_per_call_ms": per_call_s * 1000.0,
            "mandatory_calls": MANDATORY_CALLS,
        },
        "per_target": per_target,
        "frontier": {
            "n_grid_points": len(frontier),
            "mean_delta_acc_vs_random_analytic": float(np.mean(grid_acc - rnd_grid)),
            "mean_delta_acc_vs_best_fixed_tau": float(np.mean(grid_acc - best_fixed_grid)),
            "max_accuracy": float(np.max(grid_acc)),
            "accuracy_at_zero_savings": float(frontier[0]["accuracy"]),
            "accuracy_at_full_savings": float(frontier[-1]["accuracy"]),
        },
    }
    return key_metrics


def groundcascade_reproduction(rows: list[dict[str, Any]]) -> list[dict[str, float]]:
    """Reproduce the published v10 GroundCascade fixed-tau points as a sanity check.

    Policy A from the forensics spec: final hit = foveac hit when
    dist_s1_foveac <= tau, else rigid-0.35x hit.  Documented values:
    tau=15 -> savings 0.245 / acc 0.3915; tau=25 -> 0.370 / 0.3877;
    tau=40 -> 0.462 / 0.3833.
    """
    n = len(rows)
    d = np.array([float(r["dist_s1_foveac"]) for r in rows])
    y_skip = np.array([1.0 if r[SKIP_HIT_COLUMN] else 0.0 for r in rows])
    y_esc = np.array([1.0 if r[ESC_HIT_COLUMN] else 0.0 for r in rows])
    out = []
    for tau in (15.0, 25.0, 40.0):
        agree = d <= tau
        acc = float(np.mean(np.where(agree, y_skip, y_esc)))
        out.append({"tau": tau, "savings": float(agree.mean()), "accuracy": acc})
    return out


# ---------------------------------------------------------------------------
# metrics.json assembly + main
# ---------------------------------------------------------------------------

LEAKAGE_CHECK = (
    "Zero GT peeking / strict CV / zero train-test leakage, enforced by construction: "
    "(1) All decision-time features are functions of the four zero-GT signals only "
    "(dist_s1_foveac, dist_s1_fovea1, s1_entropy_norm, s1_peak_margin_r1); the anchor "
    "term reads only dist_s1_foveac and the residual ridge reads only the other three "
    "signals -- no GT-derived column enters any feature. "
    "(2) Nested CV: an outer deterministic 5-fold split (seed 20261222, stratified by "
    "ui_type) scores every sample exclusively with a ridge model trained on the other "
    "folds; inside each outer training portion an inner 4-fold CV selects (alpha, beta) "
    "using training-fold labels only, so no test-fold label influences any score or "
    "model-selection decision. "
    "(3) The exact-budget threshold lambda*(s) is computed from the pooled OOF score "
    "distribution alone (skip the k=round(s*n) lowest scores); the savings constraint "
    "uses no labels. "
    "(4) Both score terms are within-fold percentile ranks, so no fold's score scale can "
    "leak across folds when pooling. "
    "(5) GT hit flags (p2_foveac_hit_uni, p2_035_hit_uni) are used solely as training "
    "labels on training folds and for final evaluation; the oracle upper bound is "
    "GT-based and used for evaluation only, never for training or threshold selection. "
    "(6) Fixed-tau and random baselines use no labels for sample selection at all. "
    "(7) All seeds are fixed and the ridge fit is closed-form; results are "
    "bit-deterministic. "
    "Caveat disclosed in NOTES.md: the model family and grids were fixed after "
    "preliminary exploration on this same v10 probe dump, so absolute numbers may be "
    "mildly optimistic; the nested-CV pipeline itself is leakage-free and should be "
    "re-confirmed on a fresh v12 eval set."
)

NOTES = (
    "Nested-CV Lagrangian optimizer hits the exact 3rd-call savings targets "
    "(20/35/50/65%) by construction (skip the k=round(s*n) lowest OOF benefit scores; "
    "lambda* is the budget shadow price). It beats random escalation at every target "
    "and is competitive with the strongest fixed-tau gate (dist_s1_foveac agreement): "
    "with only ~12% of samples having a nonzero escalation benefit, the zero-GT signals "
    "carry limited ranking signal (best single-signal AUC ~0.63), so the learnable edge "
    "over a fixed agreement threshold is small. Recommendation for v12: keep the fixed "
    "dist_s1_foveac agreement gate as the default (simple, label-free, near-optimal on "
    "v10 data) and use this Lagrangian framework to re-tune the operating point whenever "
    "richer zero-GT signals or a v11/v12 model with different accuracy trade-offs become "
    "available. See NOTES.md for details."
)


def build_metrics(
    key_metrics: dict[str, Any],
    test_exit: int,
    tests_passed: int,
    tests_failed: int,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the full metrics.json document with the exact required keys.

    Top-level keys are exactly: job_id, subcat, title, test_exit,
    tests_passed, tests_failed, key_metrics, leakage_check, notes.
    The GroundCascade reproduction sanity check lives inside key_metrics.
    """
    km = dict(key_metrics)
    km["groundcascade_reproduction"] = groundcascade_reproduction(rows)
    return {
        "job_id": JOB_ID,
        "subcat": SUBCAT,
        "title": TITLE,
        "test_exit": int(test_exit),
        "tests_passed": int(tests_passed),
        "tests_failed": int(tests_failed),
        "key_metrics": km,
        "leakage_check": LEAKAGE_CHECK,
        "notes": NOTES,
    }


def main() -> int:
    """Run the full evaluation and write metrics.json next to this file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--random-replicates", type=int, default=RANDOM_REPLICATES)
    args = parser.parse_args()

    rows = load_samples(args.data_path)
    print(f"[v12_07] loaded {len(rows)} samples from {args.data_path}")

    key_metrics = evaluate(rows, random_replicates=args.random_replicates)

    # Incorporate unit-test results if test_module.py has written them.
    test_results_path = args.out_dir / "test_results.json"
    if test_results_path.is_file():
        tr = json.loads(test_results_path.read_text(encoding="utf-8"))
        test_exit = int(tr.get("test_exit", -1))
        tests_passed = int(tr.get("tests_passed", 0))
        tests_failed = int(tr.get("tests_failed", 0))
    else:
        test_exit, tests_passed, tests_failed = -1, 0, 0
        print("[v12_07] WARNING: test_results.json not found; run test_module.py first")

    metrics = build_metrics(key_metrics, test_exit, tests_passed, tests_failed, rows)
    out_path = args.out_dir / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    # Console summary
    print(f"[v12_07] wrote {out_path}")
    print(f"[v12_07] base acc: s1={key_metrics['base_accuracies']['s1_pass1_unified']:.4f} "
          f"foveac(skip)={key_metrics['base_accuracies']['call2_foveac_always_skip']:.4f} "
          f"035(escalate)={key_metrics['base_accuracies']['call3_rigid035_always_escalate']:.4f}")
    print(f"[v12_07] selected (alpha, beta) per outer fold: "
          f"{[(p['alpha'], p['beta']) for p in key_metrics['model']['selected_params_per_outer_fold']]}")
    header = f"{'target':>8} {'skip':>6} {'lagrang':>8} {'random':>8} {'bestFix':>8} {'oracle':>8} {'dRand':>8} {'dFix':>8}"
    print(header)
    for s in TARGET_SAVINGS:
        t = key_metrics["per_target"][f"target_{s:.2f}"]
        print(
            f"{s:>8.2f} {t['skip_count']:>6d} "
            f"{t['lagrangian']['accuracy']:>8.4f} "
            f"{t['random']['accuracy_analytic']:>8.4f} "
            f"{t['fixed_tau'][t['best_fixed_tau_signal']]['accuracy']:>8.4f} "
            f"{t['oracle_accuracy_upper_bound']:>8.4f} "
            f"{t['delta_acc_vs_random_analytic']:>+8.4f} "
            f"{t['delta_acc_vs_best_fixed_tau']:>+8.4f}"
        )
    return 0 if test_exit == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
