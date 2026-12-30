#!/usr/bin/env python3
"""Zero-GT 5-fold CV resolution/entropy-quintile routing policy (v12_05_ff_cv_area_proxy).

Implements a strictly zero-GT routing policy for Stage A FoveaFocus / GroundCascade
pass-2 strategy selection on ScreenSpot-Pro (n=1,581). The policy routes each
sample to one of four strategies using ONLY runtime-observable (zero-GT) features:

    orig_w, orig_h, s1_entropy_norm, dist_s1_foveac, fovea_num_clusters

GT fields (area_px2, area_bucket, min_dim_px, is_tiny_lt25px, gt_center_in_crop_035)
are NEVER used as policy inputs. They appear only in post-hoc evaluation
breakdowns, after the policy is frozen.

Strategies (action space):
    0 = "s1"       : trust Pass-1 unified pointer only (1 forward pass, cheapest)
    1 = "rigid035" : Pass-2 rigid 0.35x crop around s1 prediction (2 passes)
    2 = "fovea1"   : Pass-2 FoveaFocus top-1 density warp (2 passes)
    3 = "foveac"   : Pass-2 FoveaFocus cluster density warp (2 passes)

Policy: two-level entropy-quintile routing (pure NumPy, no sklearn).

  Level 1 -- entropy-quintile gate: split samples into LOW-entropy (confident,
    Q1-Q2) vs HIGH-entropy (uncertain, Q3-Q5) using quintile boundaries fit on
    the training fold only. The gate threshold is selected from the train-fold
    quintile boundaries by exhaustive search.
  Level 2 -- cross-view agreement gate: within each entropy group, learn a
    dist_s1_foveac threshold tau and two strategy assignments (below/above tau)
    by exhaustive search on the training fold to maximize routed hits.

All parameters are fit on the training fold only and applied frozen to the
held-out fold. Ties in strategy selection are broken by (a) lower compute cost,
then (b) higher global strategy accuracy from v10 forensics
(rigid035 > fovea1 > foveac > s1).

Usage:
    python module.py [--data PATH] [--out-dir DIR] [--seed SEED]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants: feature allowlist, GT blocklist, strategy definitions
# ---------------------------------------------------------------------------

# THE ONLY five runtime-observable (zero-GT) raw features permitted as input.
ZERO_GT_RAW_FEATURES: tuple[str, ...] = (
    "orig_w",
    "orig_h",
    "s1_entropy_norm",
    "dist_s1_foveac",
    "fovea_num_clusters",
)

# GT fields that MUST NOT appear in any policy input. Used only for post-hoc
# evaluation breakdowns and unit-test leakage verification.
GT_BLOCKLIST: tuple[str, ...] = (
    "area_px2",
    "area_bucket",
    "min_dim_px",
    "is_tiny_lt25px",
    "gt_center_in_crop_035",
)

# Strategy action space. Index = action id used by the policy.
STRATEGY_NAMES: tuple[str, ...] = ("s1", "rigid035", "fovea1", "foveac")

# Maps strategy index -> per-sample hit field in the JSONL (the reward signal).
STRATEGY_HIT_FIELD: tuple[str, ...] = (
    "s1_hit_unified",      # 0: s1
    "p2_035_hit_uni",      # 1: rigid035
    "p2_fovea1_hit_uni",   # 2: fovea1
    "p2_foveac_hit_uni",   # 3: foveac
)

# Maps strategy index -> per-sample center-error field (reference only).
STRATEGY_ERR_FIELD: tuple[str, ...] = (
    "s1_err_uni",
    "p2_035_err_uni",
    "p2_fovea1_err_uni",
    "p2_foveac_err_uni",
)

# Relative compute cost per strategy (in forward-pass units). s1 = 1 pass;
# all pass-2 strategies require s1 first, so 2 passes total.
STRATEGY_COST: tuple[int, ...] = (1, 2, 2, 2)

# Global accuracy rank for cost-tie breaking (from v10 forensics):
# rigid035 (38.52%) > fovea1 (35.61%) > foveac (35.23%) > s1 (14.10%).
# Lower rank = preferred among equal-cost strategies.
GLOBAL_ACC_RANK: tuple[int, ...] = (3, 0, 1, 2)  # s1, rigid035, fovea1, foveac

# Engine ordered feature names produced by extract_features().
ENGINEERED_FEATURE_NAMES: tuple[str, ...] = (
    "log_pixels",        # log2(orig_w * orig_h)          [resolution scale]
    "aspect_ratio",      # orig_w / orig_h                [resolution shape]
    "entropy",           # s1_entropy_norm                [raw confidence]
    "entropy_quintile",  # 0..4 from train-fold quintiles [entropy bucket]
    "dist_raw",          # dist_s1_foveac                 [cross-view agreement, px]
    "dist_norm",         # dist_s1_foveac / screen_diag   [normalized agreement]
    "n_clusters",        # fovea_num_clusters             [fovea fragmentation]
    "is_multi_cluster",  # fovea_num_clusters > 1         [binary flag]
)

AREA_BUCKET_ORDER: tuple[str, ...] = (
    "tiny_lt500",
    "small_500_2000",
    "medium_2000_10000",
    "large_gt10000",
)

DEFAULT_DATA_PATH = Path(
    "./training/results/"
    "stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load per-sample JSONL rows. Read-only; never writes to the source."""
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Zero-GT feature extraction
# ---------------------------------------------------------------------------

def compute_entropy_quintile_bounds(entropy: np.ndarray) -> np.ndarray:
    """Compute 20/40/60/80th percentile boundaries from TRAINING data only.

    These boundaries define the entropy-quintile routing buckets (Q1..Q5).
    Must be fit on the training fold and frozen for the held-out fold to
    prevent any train-test leakage.
    """
    return np.percentile(entropy, [20.0, 40.0, 60.0, 80.0])


def extract_features(
    rows: list[dict[str, Any]],
    fit_params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the engineered zero-GT feature matrix from raw rows.

    All engineered features derive EXCLUSIVELY from ZERO_GT_RAW_FEATURES.
    No GT field is read here. When ``fit_params`` is None (training mode),
    preprocessing statistics (entropy-quintile boundaries) are computed from
    the given rows and returned in the output fit_params. When ``fit_params``
    is provided (inference mode), those frozen statistics are applied as-is.

    Args:
        rows: List of per-sample dicts from the JSONL.
        fit_params: Frozen preprocessing params from the training fold, or
            None to compute them from ``rows`` (training mode).

    Returns:
        (X, fit_params) where X has shape (n_rows, len(ENGINEERED_FEATURE_NAMES)).
    """
    # --- Read ONLY the five allowed zero-GT raw fields ---
    orig_w = np.array([float(r["orig_w"]) for r in rows], dtype=np.float64)
    orig_h = np.array([float(r["orig_h"]) for r in rows], dtype=np.float64)
    entropy = np.array([float(r["s1_entropy_norm"]) for r in rows], dtype=np.float64)
    dist = np.array([float(r["dist_s1_foveac"]) for r in rows], dtype=np.float64)
    n_clusters = np.array([float(r["fovea_num_clusters"]) for r in rows], dtype=np.float64)

    # --- Engineered features (all derivable from the 5 raw zero-GT fields) ---
    log_pixels = np.log2(np.maximum(orig_w * orig_h, 1.0))
    aspect_ratio = orig_w / np.maximum(orig_h, 1.0)
    screen_diag = np.sqrt(orig_w**2 + orig_h**2)
    dist_norm = dist / np.maximum(screen_diag, 1.0)
    is_multi = (n_clusters > 1.0).astype(np.float64)

    # --- Entropy quintile: fit on train, apply frozen on test ---
    if fit_params is None:
        q_bounds = compute_entropy_quintile_bounds(entropy)
        fit_params = {"entropy_quintile_bounds": q_bounds.tolist()}
    else:
        q_bounds = np.array(fit_params["entropy_quintile_bounds"], dtype=np.float64)
    entropy_quintile = np.digitize(entropy, q_bounds).astype(np.float64)  # 0..4

    X = np.column_stack(
        [
            log_pixels,
            aspect_ratio,
            entropy,
            entropy_quintile,
            dist,
            dist_norm,
            n_clusters,
            is_multi,
        ]
    )
    return X, fit_params


# Feature index constants for policy learning.
IDX_LOG_PIXELS = 0
IDX_ASPECT_RATIO = 1
IDX_ENTROPY = 2
IDX_ENTROPY_QUINTILE = 3
IDX_DIST_RAW = 4
IDX_DIST_NORM = 5
IDX_N_CLUSTERS = 6
IDX_IS_MULTI = 7


# ---------------------------------------------------------------------------
# Hit matrix: rewards for every (sample, strategy) pair
# ---------------------------------------------------------------------------

def build_hit_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    """Build the (n_samples, 4) binary hit matrix from outcome fields.

    Entry [i, s] = 1 if strategy s hits on sample i, else 0. Reads ONLY
    reward (outcome) fields -- never GT fields. Used on TRAINING folds for
    policy learning and on TEST folds for evaluation.
    """
    H = np.zeros((len(rows), 4), dtype=np.float64)
    for i, r in enumerate(rows):
        for s in range(4):
            H[i, s] = 1.0 if bool(r[STRATEGY_HIT_FIELD[s]]) else 0.0
    return H


# ---------------------------------------------------------------------------
# Best-strategy selection with cost/accuracy tie-breaking
# ---------------------------------------------------------------------------

def best_strategy_from_hits(hit_counts: np.ndarray) -> int:
    """Pick the strategy with the most hits, tie-broken by (cost, global acc).

    Args:
        hit_counts: (4,) array of hit counts per strategy.

    Returns:
        Strategy index in {0, 1, 2, 3}.
    """
    best_count = hit_counts.max()
    candidates = [s for s in range(4) if hit_counts[s] >= best_count - 1e-9]
    return min(candidates, key=lambda s: (STRATEGY_COST[s], GLOBAL_ACC_RANK[s]))


# ---------------------------------------------------------------------------
# Two-level entropy-quintile routing policy
# ---------------------------------------------------------------------------

class EntropyDistRoutingPolicy:
    """Two-level zero-GT routing policy: entropy gate -> agreement gate.

    Structure:
      Level 1 (entropy gate): split on s1_entropy_norm at a threshold chosen
        from the train-fold entropy-quintile boundaries (Q1/Q2, Q2/Q3, Q3/Q4,
        Q4/Q5). This is the "entropy-quintile routing" level.
      Level 2 (agreement gate): within each entropy side, split on
        dist_s1_foveac at a learned threshold tau. Samples below tau (s1 and
        foveac predictions agree) route to strategy ``s_low``; samples at or
        above tau (disagreement) route to strategy ``s_high``.

    All thresholds and strategy assignments are learned by exhaustive search
    on the TRAINING fold to maximize the number of routed hits. The policy
    has at most 1 + 2 * 3 = 7 scalar parameters, making it highly
    interpretable and resistant to overfitting on n=1,581 samples.

    Resolution features (orig_w, orig_h -> log_pixels, aspect_ratio) and
    fovea_num_clusters are available as alternative Level-1 gate features;
    the gate feature itself is selected from {entropy, log_pixels} by
    train-fold search when ``gate_feature`` is "auto".

    Attributes after fit:
        gate_feature_: str          -- which feature the Level-1 gate uses
        gate_threshold_: float      -- Level-1 split threshold
        sides_: dict                -- per-side {tau, s_low, s_high, n, hit_rate}
        fit_params_: dict           -- frozen preprocessing (quintile bounds)
    """

    GATE_FEATURE_CANDIDATES: tuple[str, ...] = ("entropy", "log_pixels")

    def __init__(
        self,
        gate_feature: str = "auto",
        min_side_samples: int = 40,
        min_leaf_samples: int = 15,
        n_tau_candidates: int = 19,
    ) -> None:
        if gate_feature not in ("auto", "entropy", "log_pixels"):
            raise ValueError(f"Invalid gate_feature: {gate_feature}")
        self.gate_feature = gate_feature
        self.min_side_samples = min_side_samples
        self.min_leaf_samples = min_leaf_samples
        self.n_tau_candidates = n_tau_candidates

        self.gate_feature_: str | None = None
        self.gate_threshold_: float | None = None
        self.sides_: dict[str, dict[str, Any]] = {}
        self.fit_params_: dict[str, Any] | None = None
        self.train_hit_rate_: float = 0.0

    # -- Level 2: learn (tau, s_low, s_high) for one side -----------------
    def _fit_side(
        self,
        dist: np.ndarray,
        H: np.ndarray,
    ) -> dict[str, Any]:
        """Learn the agreement-gate parameters for one entropy side.

        Exhaustively searches candidate tau thresholds (percentiles of the
        side's dist_s1_foveac values) and picks the (tau, s_low, s_high)
        triple maximizing routed hits on this side's training samples.
        """
        n = len(dist)
        # Fallback: no split, route all to the side's best single strategy.
        fallback_strategy = best_strategy_from_hits(H.sum(axis=0))
        fallback = {
            "tau": float("inf"),
            "s_low": fallback_strategy,
            "s_high": fallback_strategy,
            "n": n,
            "hit_rate": float(H[:, fallback_strategy].mean()) if n > 0 else 0.0,
        }
        if n < 2 * self.min_leaf_samples:
            return fallback

        # Candidate taus: percentiles of this side's dist values.
        pcts = np.linspace(
            100.0 / (self.n_tau_candidates + 1),
            100.0 - 100.0 / (self.n_tau_candidates + 1),
            self.n_tau_candidates,
        )
        candidate_taus = np.unique(np.percentile(dist, pcts))

        best_hits = -1.0
        best: dict[str, Any] | None = None
        for tau in candidate_taus:
            low_mask = dist < tau
            n_low = int(low_mask.sum())
            n_high = n - n_low
            if n_low < self.min_leaf_samples or n_high < self.min_leaf_samples:
                continue
            hits_low = H[low_mask].sum(axis=0)
            hits_high = H[~low_mask].sum(axis=0)
            s_low = best_strategy_from_hits(hits_low)
            s_high = best_strategy_from_hits(hits_high)
            total = float(hits_low[s_low] + hits_high[s_high])
            if total > best_hits + 1e-9:
                best_hits = total
                best = {
                    "tau": float(tau),
                    "s_low": s_low,
                    "s_high": s_high,
                    "n": n,
                    "hit_rate": total / n,
                }
        return best if best is not None else fallback

    # -- Full policy fit ----------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        H: np.ndarray,
        fit_params: dict[str, Any],
    ) -> "EntropyDistRoutingPolicy":
        """Fit the two-level policy on training data.

        Args:
            X: (n, d) engineered zero-GT feature matrix (training fold).
            H: (n, 4) binary hit matrix (training fold rewards).
            fit_params: Frozen preprocessing params (entropy quintile bounds)
                computed from the SAME training fold.

        Returns:
            self, with gate_feature_, gate_threshold_, sides_ populated.
        """
        self.fit_params_ = fit_params
        n = len(X)

        entropy = X[:, IDX_ENTROPY]
        log_pixels = X[:, IDX_LOG_PIXELS]
        dist = X[:, IDX_DIST_RAW]
        q_bounds = np.array(fit_params["entropy_quintile_bounds"])

        # Candidate gate configurations: (feature_name, feature_column, threshold).
        gate_candidates: list[tuple[str, np.ndarray, float]] = []
        # Entropy gate: thresholds at quintile boundaries (Q1/Q2 ... Q4/Q5).
        for qb in q_bounds:
            gate_candidates.append(("entropy", entropy, float(qb)))
        # Resolution gate: thresholds at log_pixels quartiles.
        for pct in (25.0, 50.0, 75.0):
            gate_candidates.append(
                ("log_pixels", log_pixels, float(np.percentile(log_pixels, pct)))
            )

        if self.gate_feature == "entropy":
            gate_candidates = [c for c in gate_candidates if c[0] == "entropy"]
        elif self.gate_feature == "log_pixels":
            gate_candidates = [c for c in gate_candidates if c[0] == "log_pixels"]

        best_total_hits = -1.0
        best_config: tuple[str, float, dict[str, dict[str, Any]]] | None = None

        for feat_name, feat_col, thresh in gate_candidates:
            low_mask = feat_col < thresh
            n_low = int(low_mask.sum())
            n_high = n - n_low
            if n_low < self.min_side_samples or n_high < self.min_side_samples:
                continue

            side_low = self._fit_side(dist[low_mask], H[low_mask])
            side_high = self._fit_side(dist[~low_mask], H[~low_mask])

            total_hits = side_low["hit_rate"] * side_low["n"] + side_high["hit_rate"] * side_high["n"]
            if total_hits > best_total_hits + 1e-9:
                best_total_hits = total_hits
                best_config = (feat_name, thresh, {"low": side_low, "high": side_high})

        if best_config is None:
            # Fallback: no gate, single agreement gate on all data.
            side = self._fit_side(dist, H)
            best_config = ("none", 0.0, {"low": side, "high": side})
            self.gate_feature_ = "none"
            self.gate_threshold_ = 0.0
            self.sides_ = {"all": side}
            self.train_hit_rate_ = side["hit_rate"]
            return self

        feat_name, thresh, sides = best_config
        self.gate_feature_ = feat_name
        self.gate_threshold_ = thresh
        self.sides_ = sides
        self.train_hit_rate_ = best_total_hits / n
        return self

    # -- Inference ----------------------------------------------------------
    def _gate_side(self, x: np.ndarray) -> str:
        """Determine which entropy side a sample falls into."""
        if self.gate_feature_ == "none":
            return "all"
        if self.gate_feature_ == "entropy":
            col = x[IDX_ENTROPY]
        elif self.gate_feature_ == "log_pixels":
            col = x[IDX_LOG_PIXELS]
        else:
            col = x[IDX_ENTROPY]
        return "low" if col < self.gate_threshold_ else "high"

    def predict_one(self, x: np.ndarray) -> int:
        """Route a single sample (engineered feature vector) to a strategy."""
        side_key = self._gate_side(x)
        if side_key == "all":
            side = self.sides_["all"]
        else:
            side = self.sides_[side_key]
        dist = x[IDX_DIST_RAW]
        return int(side["s_low"] if dist < side["tau"] else side["s_high"])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Route all samples to strategy indices."""
        X = np.asarray(X, dtype=np.float64)
        return np.array([self.predict_one(x) for x in X], dtype=np.int64)

    # -- Introspection ------------------------------------------------------
    def count_parameters(self) -> int:
        """Count scalar parameters: 1 gate threshold + per-side (tau + 2 strategies)."""
        n_params = 1 if self.gate_feature_ != "none" else 0
        for side in self.sides_.values():
            n_params += 3  # tau, s_low, s_high
        return n_params

    def to_dict(self) -> dict[str, Any]:
        """Serializable policy representation for metrics.json."""
        def side_dict(side: dict[str, Any]) -> dict[str, Any]:
            return {
                "tau": round(side["tau"], 4) if side["tau"] != float("inf") else "inf",
                "route_below_tau": STRATEGY_NAMES[side["s_low"]],
                "route_at_or_above_tau": STRATEGY_NAMES[side["s_high"]],
                "n_train": side["n"],
                "train_hit_rate": round(side["hit_rate"], 6),
            }

        if self.gate_feature_ == "none":
            return {
                "gate": "none",
                "all": side_dict(self.sides_["all"]),
            }
        return {
            "gate_feature": self.gate_feature_,
            "gate_threshold": round(self.gate_threshold_, 6),
            "side_below_gate": side_dict(self.sides_["low"]),
            "side_at_or_above_gate": side_dict(self.sides_["high"]),
        }


# ---------------------------------------------------------------------------
# Routing policy wrapper (feature extraction + policy)
# ---------------------------------------------------------------------------

class RoutingPolicy:
    """Zero-GT routing policy: raw rows -> strategy action.

    Wraps feature extraction (with frozen preprocessing params) and an
    EntropyDistRoutingPolicy. The policy is fully determined by:
      (a) the frozen entropy-quintile boundaries (fit on train fold),
      (b) the gate feature + threshold, and
      (c) the per-side agreement-gate parameters.
    None of these read any GT field at inference time.
    """

    def __init__(
        self,
        gate_feature: str = "auto",
        min_side_samples: int = 40,
        min_leaf_samples: int = 15,
    ) -> None:
        self.gate_feature = gate_feature
        self.min_side_samples = min_side_samples
        self.min_leaf_samples = min_leaf_samples
        self.fit_params_: dict[str, Any] | None = None
        self.policy_: EntropyDistRoutingPolicy | None = None

    def fit(self, rows: list[dict[str, Any]]) -> "RoutingPolicy":
        """Fit the full policy on training rows (zero-GT features + rewards)."""
        X, self.fit_params_ = extract_features(rows, fit_params=None)
        H = build_hit_matrix(rows)
        self.policy_ = EntropyDistRoutingPolicy(
            gate_feature=self.gate_feature,
            min_side_samples=self.min_side_samples,
            min_leaf_samples=self.min_leaf_samples,
        ).fit(X, H, self.fit_params_)
        return self

    def predict(self, rows: list[dict[str, Any]]) -> np.ndarray:
        """Route each row to a strategy index in {0,1,2,3}. Zero-GT only."""
        if self.policy_ is None or self.fit_params_ is None:
            raise RuntimeError("RoutingPolicy must be fit before predict().")
        X, _ = extract_features(rows, fit_params=self.fit_params_)
        return self.policy_.predict(X)

    def predict_names(self, rows: list[dict[str, Any]]) -> list[str]:
        idx = self.predict(rows)
        return [STRATEGY_NAMES[i] for i in idx]

    def to_dict(self) -> dict[str, Any]:
        if self.policy_ is None:
            return {}
        return self.policy_.to_dict()

    def count_parameters(self) -> int:
        if self.policy_ is None:
            return 0
        return self.policy_.count_parameters()


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def compute_hit_rate(rows: list[dict[str, Any]], strategy_idx: np.ndarray) -> float:
    """Fraction of rows where the routed strategy actually hits (reward)."""
    if len(rows) == 0:
        return 0.0
    hits = sum(
        1
        for r, s in zip(rows, strategy_idx)
        if bool(r[STRATEGY_HIT_FIELD[int(s)]])
    )
    return hits / len(rows)


def compute_mean_cost(strategy_idx: np.ndarray) -> float:
    """Mean compute cost (forward-pass units) of the routed strategies."""
    if len(strategy_idx) == 0:
        return 0.0
    return float(np.mean([STRATEGY_COST[int(s)] for s in strategy_idx]))


def ground_cascade_predictions(rows: list[dict[str, Any]], tau: float = 15.0) -> np.ndarray:
    """GroundCascade baseline (arXiv:2611.13177) for comparison.

    Uses only zero-GT fields: run s1 + foveac; if dist_s1_foveac < tau they
    agree -> accept foveac; else escalate to rigid035. Returns strategy
    index per row (3=foveac on agreement, 1=rigid035 on disagreement).
    """
    preds = np.zeros(len(rows), dtype=np.int64)
    for i, r in enumerate(rows):
        if float(r["dist_s1_foveac"]) < tau:
            preds[i] = 3  # foveac (agreement)
        else:
            preds[i] = 1  # rigid035 (escalation)
    return preds


def oracle_hit_rate(rows: list[dict[str, Any]]) -> float:
    """Upper bound: fraction of rows where ANY strategy hits (GT-free reward)."""
    if not rows:
        return 0.0
    return float(
        np.mean(
            [
                any(bool(r[STRATEGY_HIT_FIELD[s]]) for s in range(4))
                for r in rows
            ]
        )
    )


def evaluate_breakdown(
    rows: list[dict[str, Any]],
    strategy_idx: np.ndarray,
) -> dict[str, Any]:
    """Post-hoc evaluation breakdown across GT fields.

    GT fields (area_bucket, is_tiny_lt25px) are read HERE ONLY, after the
    policy is frozen. They never influence feature extraction, training,
    or routing decisions.
    """
    result: dict[str, Any] = {
        "overall": {
            "n": len(rows),
            "hit_rate": round(compute_hit_rate(rows, strategy_idx), 6),
            "mean_cost": round(compute_mean_cost(strategy_idx), 6),
        }
    }

    # --- Breakdown by GT area_bucket (post-hoc only) ---
    by_area: dict[str, Any] = {}
    for bucket in AREA_BUCKET_ORDER:
        idxs = [i for i, r in enumerate(rows) if r.get("area_bucket") == bucket]
        if idxs:
            sub_rows = [rows[i] for i in idxs]
            sub_preds = strategy_idx[idxs]
            by_area[bucket] = {
                "n": len(idxs),
                "hit_rate": round(compute_hit_rate(sub_rows, sub_preds), 6),
            }
    result["by_area_bucket"] = by_area

    # --- Breakdown by GT is_tiny_lt25px (post-hoc only) ---
    by_tiny: dict[str, Any] = {}
    for tiny_val, key in ((True, "tiny_lt25px"), (False, "not_tiny")):
        idxs = [i for i, r in enumerate(rows) if bool(r.get("is_tiny_lt25px")) == tiny_val]
        if idxs:
            sub_rows = [rows[i] for i in idxs]
            sub_preds = strategy_idx[idxs]
            by_tiny[key] = {
                "n": len(idxs),
                "hit_rate": round(compute_hit_rate(sub_rows, sub_preds), 6),
            }
    result["by_is_tiny_lt25px"] = by_tiny

    # --- Strategy usage distribution ---
    usage: dict[str, int] = {name: 0 for name in STRATEGY_NAMES}
    for s in strategy_idx:
        usage[STRATEGY_NAMES[int(s)]] += 1
    result["strategy_usage"] = usage

    return result


# ---------------------------------------------------------------------------
# Strict 5-fold cross-validation
# ---------------------------------------------------------------------------

def run_five_fold_cv(
    rows: list[dict[str, Any]],
    n_splits: int = 5,
    seed: int = 42,
    gate_feature: str = "auto",
    min_side_samples: int = 40,
    min_leaf_samples: int = 15,
) -> dict[str, Any]:
    """Run strict 5-fold CV for the zero-GT routing policy.

    Guarantees:
      - Disjoint train/test folds (no index overlap).
      - Entropy-quintile boundaries fit on TRAIN fold only, frozen for test.
      - All policy parameters (gate threshold, per-side tau, strategies)
        learned on TRAIN fold only.
      - Deterministic given ``seed`` (numpy RandomState permutation).

    Returns a dict with per-fold metrics, out-of-fold predictions for every
    sample, the final policy (trained on 100% of data for deployment), and
    the feature names.
    """
    n = len(rows)
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n)

    fold_sizes = np.full(n_splits, n // n_splits, dtype=np.int64)
    fold_sizes[: n % n_splits] += 1

    oof_preds = np.zeros(n, dtype=np.int64)   # out-of-fold strategy per sample
    oof_fold = np.zeros(n, dtype=np.int64)     # which fold each sample was tested in
    fold_metrics: list[dict[str, Any]] = []
    fold_policies: list[dict[str, Any]] = []

    start = 0
    for fold in range(n_splits):
        stop = start + int(fold_sizes[fold])
        test_idx = indices[start:stop]
        train_idx = np.concatenate([indices[:start], indices[stop:]])
        start = stop

        # Strict disjointness assertion.
        assert len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0, (
            f"Fold {fold}: train/test overlap detected!"
        )

        train_rows = [rows[i] for i in train_idx]
        test_rows = [rows[i] for i in test_idx]

        # Fit policy on TRAIN only (quintile bounds + all thresholds).
        policy = RoutingPolicy(
            gate_feature=gate_feature,
            min_side_samples=min_side_samples,
            min_leaf_samples=min_leaf_samples,
        )
        policy.fit(train_rows)

        # Frozen policy routes TEST fold.
        preds = policy.predict(test_rows)

        oof_preds[test_idx] = preds
        oof_fold[test_idx] = fold

        hit_rate = compute_hit_rate(test_rows, preds)
        fold_metrics.append(
            {
                "fold": fold,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "hit_rate": round(hit_rate, 6),
                "mean_cost": round(compute_mean_cost(preds), 6),
                "quintile_bounds": [
                    round(b, 6) for b in policy.fit_params_["entropy_quintile_bounds"]
                ],
                "gate_feature": policy.policy_.gate_feature_,
                "gate_threshold": (
                    round(policy.policy_.gate_threshold_, 6)
                    if policy.policy_.gate_threshold_ is not None
                    else None
                ),
            }
        )
        fold_policies.append(policy.to_dict())

    # Final deployment policy: trained on 100% of data.
    final_policy = RoutingPolicy(
        gate_feature=gate_feature,
        min_side_samples=min_side_samples,
        min_leaf_samples=min_leaf_samples,
    )
    final_policy.fit(rows)

    overall_hit = compute_hit_rate(rows, oof_preds)
    overall_cost = compute_mean_cost(oof_preds)

    return {
        "n_splits": n_splits,
        "seed": seed,
        "n_samples": n,
        "oof_predictions": oof_preds,
        "oof_fold_ids": oof_fold,
        "fold_metrics": fold_metrics,
        "fold_policies": fold_policies,
        "overall_oof_hit_rate": round(overall_hit, 6),
        "overall_oof_mean_cost": round(overall_cost, 6),
        "final_policy": final_policy,
        "final_policy_dict": final_policy.to_dict(),
        "final_param_count": final_policy.count_parameters(),
        "final_quintile_bounds": final_policy.fit_params_["entropy_quintile_bounds"],
    }


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    data_path: Path = DEFAULT_DATA_PATH,
    seed: int = 42,
    gate_feature: str = "auto",
    min_side_samples: int = 40,
    min_leaf_samples: int = 15,
) -> dict[str, Any]:
    """Run the full experiment: load data, 5-fold CV, baselines, breakdowns."""
    t0 = time.perf_counter()
    rows = load_rows(data_path)
    n = len(rows)

    # --- Strict 5-fold CV ---
    cv = run_five_fold_cv(
        rows,
        n_splits=5,
        seed=seed,
        gate_feature=gate_feature,
        min_side_samples=min_side_samples,
        min_leaf_samples=min_leaf_samples,
    )
    oof_preds = cv["oof_predictions"]

    # --- Baselines (all zero-GT or reward-only, no GT input) ---
    always_s1 = np.zeros(n, dtype=np.int64)
    always_rigid = np.ones(n, dtype=np.int64)
    always_fovea1 = np.full(n, 2, dtype=np.int64)
    always_foveac = np.full(n, 3, dtype=np.int64)
    gc_tau15 = ground_cascade_predictions(rows, tau=15.0)
    gc_tau25 = ground_cascade_predictions(rows, tau=25.0)

    baselines = {
        "always_s1": round(compute_hit_rate(rows, always_s1), 6),
        "always_rigid035": round(compute_hit_rate(rows, always_rigid), 6),
        "always_fovea1": round(compute_hit_rate(rows, always_fovea1), 6),
        "always_foveac": round(compute_hit_rate(rows, always_foveac), 6),
        "ground_cascade_tau15": round(compute_hit_rate(rows, gc_tau15), 6),
        "ground_cascade_tau25": round(compute_hit_rate(rows, gc_tau25), 6),
        "oracle_any_hit": round(oracle_hit_rate(rows), 6),
    }

    # --- Post-hoc GT breakdowns (policy frozen; GT read here ONLY) ---
    breakdown_cv = evaluate_breakdown(rows, oof_preds)
    breakdown_rigid = evaluate_breakdown(rows, always_rigid)
    breakdown_gc15 = evaluate_breakdown(rows, gc_tau15)

    # --- Per-fold hit rates ---
    fold_hit_rates = [fm["hit_rate"] for fm in cv["fold_metrics"]]
    fold_mean = float(np.mean(fold_hit_rates))
    fold_std = float(np.std(fold_hit_rates))

    # --- Latency estimation ---
    # Cost model: s1=1 pass, pass-2 strategies=2 passes. Baseline always-
    # rigid035 costs 2 passes/sample. Savings = (2 - policy_mean_cost) / 2.
    policy_mean_cost = cv["overall_oof_mean_cost"]
    baseline_cost = 2.0
    latency_savings_vs_rigid = (baseline_cost - policy_mean_cost) / baseline_cost

    # Strategy usage under CV policy.
    usage = breakdown_cv["strategy_usage"]
    s1_share = usage["s1"] / n

    wall_time = time.perf_counter() - t0

    # --- Assemble key metrics ---
    key_metrics: dict[str, Any] = {
        "n_samples": n,
        "n_features_engineered": len(ENGINEERED_FEATURE_NAMES),
        "n_raw_zero_gt_features": len(ZERO_GT_RAW_FEATURES),
        "cv_overall_hit_rate": cv["overall_oof_hit_rate"],
        "cv_fold_hit_rates": fold_hit_rates,
        "cv_fold_mean_hit_rate": round(fold_mean, 6),
        "cv_fold_std_hit_rate": round(fold_std, 6),
        "cv_mean_cost_passes": round(policy_mean_cost, 6),
        "baseline_hit_rates": baselines,
        "delta_vs_always_rigid035_pp": round(
            100.0 * (cv["overall_oof_hit_rate"] - baselines["always_rigid035"]), 4
        ),
        "delta_vs_ground_cascade_tau15_pp": round(
            100.0 * (cv["overall_oof_hit_rate"] - baselines["ground_cascade_tau15"]), 4
        ),
        "gap_to_oracle_pp": round(
            100.0 * (baselines["oracle_any_hit"] - cv["overall_oof_hit_rate"]), 4
        ),
        "latency_est_savings_vs_always_rigid035": round(latency_savings_vs_rigid, 6),
        "latency_est_s1_only_share": round(s1_share, 6),
        "policy_param_count_final": cv["final_param_count"],
        "policy_gate_feature_final": cv["final_policy"].policy_.gate_feature_,
        "policy_gate_threshold_final": (
            round(cv["final_policy"].policy_.gate_threshold_, 6)
            if cv["final_policy"].policy_.gate_threshold_ is not None
            else None
        ),
        "post_hoc_by_area_bucket": breakdown_cv["by_area_bucket"],
        "post_hoc_by_is_tiny_lt25px": breakdown_cv["by_is_tiny_lt25px"],
        "post_hoc_strategy_usage": usage,
        "reference_rigid035_by_area_bucket": breakdown_rigid["by_area_bucket"],
        "reference_gc15_by_area_bucket": breakdown_gc15["by_area_bucket"],
        "final_quintile_bounds": [round(b, 6) for b in cv["final_quintile_bounds"]],
        "final_policy": cv["final_policy_dict"],
        "fold_policies": cv["fold_policies"],
        "fold_metrics": cv["fold_metrics"],
        "wall_time_s": round(wall_time, 4),
    }

    return {
        "key_metrics": key_metrics,
        "cv_result": cv,
        "rows": rows,
        "oof_predictions": oof_preds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gate-feature", type=str, default="auto",
                        choices=["auto", "entropy", "log_pixels"])
    parser.add_argument("--min-side-samples", type=int, default=40)
    parser.add_argument("--min-leaf-samples", type=int, default=15)
    args = parser.parse_args()

    result = run_experiment(
        data_path=args.data,
        seed=args.seed,
        gate_feature=args.gate_feature,
        min_side_samples=args.min_side_samples,
        min_leaf_samples=args.min_leaf_samples,
    )
    km = result["key_metrics"]

    print("=" * 72)
    print("v12_05_ff_cv_area_proxy: Zero-GT 5-fold CV routing policy")
    print("=" * 72)
    print(f"  Samples:            {km['n_samples']}")
    print(f"  CV hit rate (OOF):  {km['cv_overall_hit_rate']:.4f} "
          f"(folds: {[f'{h:.4f}' for h in km['cv_fold_hit_rates']]})")
    print(f"  Fold mean +/- std:  {km['cv_fold_mean_hit_rate']:.4f} +/- {km['cv_fold_std_hit_rate']:.4f}")
    print()
    print("  Baselines:")
    for name, val in km["baseline_hit_rates"].items():
        print(f"    {name:28s} {val:.4f}")
    print()
    print(f"  Delta vs always_rigid035:       {km['delta_vs_always_rigid035_pp']:+.2f} pp")
    print(f"  Delta vs GroundCascade(tau=15): {km['delta_vs_ground_cascade_tau15_pp']:+.2f} pp")
    print(f"  Gap to oracle:                  {km['gap_to_oracle_pp']:.2f} pp")
    print(f"  Latency savings vs rigid035:    {100*km['latency_est_savings_vs_always_rigid035']:.1f}%")
    print(f"  Policy params (final):          {km['policy_param_count_final']}")
    print(f"  Gate feature (final):           {km['policy_gate_feature_final']}")
    print(f"  Gate threshold (final):         {km['policy_gate_threshold_final']}")
    print()
    print("  Final policy:")
    print(json.dumps(km["final_policy"], indent=4))
    print()
    print("  Post-hoc by area_bucket (CV policy):")
    for bucket, stats in km["post_hoc_by_area_bucket"].items():
        ref = km["reference_rigid035_by_area_bucket"].get(bucket, {})
        ref_hr = ref.get("hit_rate", 0.0)
        print(f"    {bucket:22s} n={stats['n']:5d}  hit={stats['hit_rate']:.4f}  (rigid035: {ref_hr:.4f})")
    print("  Post-hoc by is_tiny_lt25px (CV policy):")
    for key, stats in km["post_hoc_by_is_tiny_lt25px"].items():
        print(f"    {key:22s} n={stats['n']:5d}  hit={stats['hit_rate']:.4f}")
    print()
    print("  Strategy usage (CV policy):")
    for name, cnt in km["post_hoc_strategy_usage"].items():
        print(f"    {name:10s} {cnt:5d}  ({100*cnt/km['n_samples']:.1f}%)")
    print(f"\n  Wall time: {km['wall_time_s']:.2f}s")
    print("=" * 72)

    # Write raw experiment output for metrics.json assembly.
    out_path = args.out_dir / "experiment_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(km, f, indent=2)
    print(f"  Wrote {out_path}")


if __name__ == "__main__":
    main()
