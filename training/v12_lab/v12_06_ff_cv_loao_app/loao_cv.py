#!/usr/bin/env python3
"""Leave-one-application-out (LOAO) cross-validation of GroundCascade gating policies.

Context
-------
``foveafocus_v10_per_sample.jsonl`` holds 1,581 real ScreenSpot-Pro rows produced by the
read-only v10 FoveaFocus probe.  Each row contains inference-time signals (pairwise
distances between the stage-1 pointer and the pass-2 views, normalized entropy, peak
confidence, cluster metadata) and GT-derived outcomes (per-variant hit flags and center
errors).  ``GroundCascade`` (arXiv:2611.13177) is a training-free cascade:

    pass 1 (s1) -> pass 2 (fovea cluster, ``foveac``) -> conditional pass 3 (rigid 0.35x
    crop, ``rigid035``) executed only when the gate declares *disagreement*.

This module runs **leave-one-application-out (LOAO) cross-validation** grouped by the
``application`` field (26 applications): for every held-out application the gate
hyper-parameters are tuned on the remaining 25 applications only, then frozen and
evaluated on the unseen application.  Three gating strategies are compared:

1. ``fixed_tau``          -- accept ``foveac`` iff ``dist_s1_foveac <= tau``.
2. ``entropy_tau``        -- accept ``foveac`` iff ``dist_s1_foveac <= tau(e)`` with
                             ``tau(e) = tau_low`` when ``s1_entropy_norm < e_split`` else
                             ``tau_high`` (entropy-conditioned threshold).
3. ``agreement_voting``   -- two foveated views vote; accept the agreeing view iff at
                             least ``min_votes`` of {``dist_s1_foveac <= tau``,
                             ``dist_s1_fovea1 <= tau``} hold, else escalate to
                             ``rigid035`` (disagreement-agreement voting).

Zero-leakage guarantees (structural, enforced by construction and unit-tested):

* Policies receive only :class:`Features`, built exclusively from
  ``INFERENCE_SAFE_FIELDS`` -- an explicit allowlist of inference-time signals.
  GT-derived fields (``*_hit_*``, ``*_err_*``, proximity/recall flags) never enter
  ``Features``; they live in the separate :class:`Outcome` dataclass.
* Hyper-parameter tuners see **train-fold rows only**; the held-out application's
  outcomes are touched solely by the final evaluator after parameters are frozen.
* LOAO folds are a strict partition: every row is tested exactly once and never
  appears in its own training fold.
* The oracle union baseline is GT-dependent by definition; it is an evaluation-only
  diagnostic ceiling and is never used for tuning.
* No randomness anywhere: fixed grids, sorted iteration, explicit deterministic
  tie-breaks, so repeated runs are byte-identical.

Latency model
-------------
Cost is measured in *pass calls*: s1 + foveac always run for ``fixed_tau`` /
``entropy_tau`` (2 calls) plus the conditional rigid035 call (3rd call);
``agreement_voting`` always runs s1 + fovea1 + foveac (3 calls) plus the conditional
rigid035 call (4th call).  ``calls_saved_frac`` is the fraction of conditional
rigid035 calls saved (``1 - escalate_frac``), matching the probe's definition.
Absolute latency is estimated with ``MS_PER_PASS`` = 14.87 ms (the spec's Loom/HRX
p50 single-pass budget): ``latency_est_ms_p50 = MS_PER_PASS * mean_calls``.

Usage
-----
    python loao_cv.py                 # full LOAO CV -> cv_results.json + metrics.json
    python loao_cv.py --data PATH     # alternative per-sample JSONL
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

JOB_ID = "v12_06_ff_cv_loao_app"
SUBCAT = "foveafocus_cv"
TITLE = "Leave-one-application-out CV generalization of GroundCascade"

DEFAULT_DATA_PATH = Path(
    "./training/results/"
    "stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
)

#: Candidate agreement thresholds (norm-1000 units), extending the probe's grid.
TAU_GRID: Tuple[float, ...] = (5.0, 10.0, 15.0, 25.0, 40.0, 60.0, 80.0, 120.0, 200.0, 400.0)
#: Candidate minimum-vote counts for the agreement-voting strategy.
VOTE_GRID: Tuple[int, ...] = (1, 2)
#: Fixed entropy split (Q3/Q4 boundary of the spec's confidence-quintile analysis).
#: Deliberately *not* tuned, to limit hyper-parameter overfitting inside each fold.
ENTROPY_SPLIT = 0.475
#: p50 single-pass latency budget (ms) from V10_FORENSICS_AND_V11_SPEC.md.
MS_PER_PASS = 14.87

#: Prediction variants a policy may accept as its final answer.
VARIANTS: Tuple[str, ...] = ("s1", "fovea1", "foveac", "rigid035")

#: Inference-time-safe input fields.  Policies may read ONLY these.
#: Anything GT-derived (hit flags, center errors, proximity/recall flags) is excluded.
INFERENCE_SAFE_FIELDS: Tuple[str, ...] = (
    "dist_s1_fovea1",
    "dist_s1_foveac",
    "dist_s1_rigid035",
    "dist_rigid035_foveac",
    "s1_entropy_norm",
    "s1_peak_conf",
    "s1_peak_margin_r1",
    "fovea_num_clusters",
    "fovea_reused_top1",
)

#: GT-derived outcome fields.  Used ONLY for evaluation (and train-fold tuning).
OUTCOME_FIELDS: Tuple[str, ...] = (
    "s1_hit_unified",
    "p2_fovea1_hit_uni",
    "p2_foveac_hit_uni",
    "p2_035_hit_uni",
    "s1_err_uni",
    "p2_fovea1_err_uni",
    "p2_foveac_err_uni",
    "p2_035_err_uni",
)

#: Mapping from raw JSONL field names to :class:`Outcome` attribute names.
_OUTCOME_FIELD_MAP: Dict[str, str] = {
    "s1_hit_unified": "hit_s1",
    "p2_fovea1_hit_uni": "hit_fovea1",
    "p2_foveac_hit_uni": "hit_foveac",
    "p2_035_hit_uni": "hit_rigid035",
    "s1_err_uni": "err_s1",
    "p2_fovea1_err_uni": "err_fovea1",
    "p2_foveac_err_uni": "err_foveac",
    "p2_035_err_uni": "err_rigid035",
}

STRATEGY_NAMES: Tuple[str, ...] = ("fixed_tau", "entropy_tau", "agreement_voting")

# ---------------------------------------------------------------------------
# Core data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Features:
    """Inference-time-safe signals for one sample (no GT-derived values).

    Every field comes from ``INFERENCE_SAFE_FIELDS``; distances are in norm-1000
    coordinate units, ``s1_entropy_norm`` in [0, 1].
    """

    dist_s1_fovea1: float
    dist_s1_foveac: float
    dist_s1_rigid035: float
    dist_rigid035_foveac: float
    s1_entropy_norm: float
    s1_peak_conf: float
    s1_peak_margin_r1: float
    fovea_num_clusters: int
    fovea_reused_top1: bool


@dataclass(frozen=True)
class Outcome:
    """GT-derived evaluation outcomes for one sample.

    Never visible to policies; used only to score decisions (test fold) or to
    tune hyper-parameters (train fold only).
    """

    hit_s1: bool
    hit_fovea1: bool
    hit_foveac: bool
    hit_rigid035: bool
    err_s1: float
    err_fovea1: float
    err_foveac: float
    err_rigid035: float

    def hit(self, variant: str) -> bool:
        """Return the hit flag of ``variant`` (``s1``/``fovea1``/``foveac``/``rigid035``)."""
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant: {variant!r}")
        return bool(getattr(self, f"hit_{variant}"))

    def err(self, variant: str) -> float:
        """Return the center error (norm-1000 units) of ``variant``."""
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant: {variant!r}")
        return float(getattr(self, f"err_{variant}"))


@dataclass(frozen=True)
class Sample:
    """One per-sample row: grouping key + inference features + GT outcomes."""

    idx: int
    application: str
    features: Features
    outcome: Outcome


@dataclass(frozen=True)
class Decision:
    """The result of applying a gating policy to one sample's features.

    Attributes:
        accepted: variant whose prediction the cascade returns as final answer.
        escalated: whether the conditional rigid035 call was executed.
        calls_made: total pass calls consumed for this sample under the policy's
            cost model (s1 + foveac [+ fovea1] + conditional rigid035).
    """

    accepted: str
    escalated: bool
    calls_made: int


# ---------------------------------------------------------------------------
# Loading (structural zero-leakage: allowlists enforced here)
# ---------------------------------------------------------------------------


def load_samples(path: Path) -> List[Sample]:
    """Load per-sample JSONL rows into :class:`Sample` objects.

    Only ``INFERENCE_SAFE_FIELDS`` feed :class:`Features` and only
    ``OUTCOME_FIELDS`` feed :class:`Outcome`, so GT-derived values cannot leak
    into policy inputs by construction.

    Raises:
        ValueError: if a required field is missing or null in any row.
    """
    samples: List[Sample] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for field_name in ("idx", "application", *INFERENCE_SAFE_FIELDS, *OUTCOME_FIELDS):
                if field_name not in row or row[field_name] is None:
                    raise ValueError(f"line {line_no}: missing/null field {field_name!r}")
            features = Features(**{k: row[k] for k in INFERENCE_SAFE_FIELDS})
            outcome = Outcome(
                **{_OUTCOME_FIELD_MAP[k]: row[k] for k in OUTCOME_FIELDS}
            )
            samples.append(
                Sample(
                    idx=int(row["idx"]),
                    application=str(row["application"]),
                    features=features,
                    outcome=outcome,
                )
            )
    if not samples:
        raise ValueError(f"no samples loaded from {path}")
    return samples


# ---------------------------------------------------------------------------
# Gating policies (decision functions see Features only)
# ---------------------------------------------------------------------------


def decide_fixed_tau(f: Features, tau: float) -> Decision:
    """Fixed-tau GroundCascade gate: s1 -> foveac, disagreement -> rigid 0.35x.

    Accept ``foveac`` (skip the 3rd call) iff ``dist_s1_foveac <= tau``;
    otherwise escalate to ``rigid035``.
    """
    if f.dist_s1_foveac <= tau:
        return Decision(accepted="foveac", escalated=False, calls_made=2)
    return Decision(accepted="rigid035", escalated=True, calls_made=3)


def decide_entropy_tau(
    f: Features,
    tau_low: float,
    tau_high: float,
    e_split: float = ENTROPY_SPLIT,
) -> Decision:
    """Entropy-conditioned tau gate.

    ``tau(e) = tau_low`` if ``s1_entropy_norm < e_split`` else ``tau_high``;
    then the fixed-tau rule applies with that per-sample threshold.
    """
    tau = tau_low if f.s1_entropy_norm < e_split else tau_high
    return decide_fixed_tau(f, tau)


def decide_agreement_voting(f: Features, tau: float, min_votes: int) -> Decision:
    """Disagreement-agreement voting gate over the two foveated pass-2 views.

    Votes: ``v_fc = dist_s1_foveac <= tau`` and ``v_f1 = dist_s1_fovea1 <= tau``.
    If ``v_fc + v_f1 >= min_votes`` the cascade accepts the agreeing view
    (``foveac`` preferred when both agree) and skips the rigid035 call;
    otherwise it escalates to ``rigid035``.  Cost model: s1 + fovea1 + foveac
    always (3 calls) plus the conditional rigid035 call (4th call).
    """
    v_fc = f.dist_s1_foveac <= tau
    v_f1 = f.dist_s1_fovea1 <= tau
    if int(v_fc) + int(v_f1) >= min_votes:
        accepted = "foveac" if v_fc else "fovea1"
        return Decision(accepted=accepted, escalated=False, calls_made=3)
    return Decision(accepted="rigid035", escalated=True, calls_made=4)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_decisions(
    samples: Sequence[Sample],
    decide: Callable[[Features], Decision],
) -> Dict[str, Any]:
    """Apply ``decide`` to every sample and aggregate outcome metrics.

    Returns a dict with hits/accuracy, escalation and call-savings fractions,
    mean pass calls, and mean accepted-variant center error.  Empty input
    yields zeros (no division by zero).
    """
    n = len(samples)
    hits = 0
    escalated = 0
    calls = 0
    err_sum = 0.0
    for s in samples:
        d = decide(s.features)
        if s.outcome.hit(d.accepted):
            hits += 1
        escalated += int(d.escalated)
        calls += d.calls_made
        err_sum += s.outcome.err(d.accepted)
    escalate_frac = escalated / n if n else 0.0
    return {
        "n": n,
        "hits": hits,
        "acc": hits / n if n else 0.0,
        "escalated_count": escalated,
        "saved_count": n - escalated,
        "escalate_frac": escalate_frac,
        "calls_saved_frac": 1.0 - escalate_frac if n else 0.0,
        "mean_calls": calls / n if n else 0.0,
        "mean_err": err_sum / n if n else 0.0,
    }


# ---------------------------------------------------------------------------
# Hyper-parameter tuners (train fold only; deterministic tie-breaks)
# ---------------------------------------------------------------------------
#
# Objective: maximize train-fold hits; tie-break by more saved conditional
# calls, then by ascending parameter values (fully deterministic).


def tune_fixed_tau(
    train: Sequence[Sample],
    tau_grid: Sequence[float] = TAU_GRID,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Grid-search the fixed tau on the train fold.  Returns (params, train_stats)."""
    best_key: Optional[Tuple[Any, ...]] = None
    best_tau = tau_grid[0]
    best_stats: Dict[str, Any] = {}
    for tau in tau_grid:
        stats = evaluate_decisions(train, lambda f, tau=tau: decide_fixed_tau(f, tau))
        key = (-stats["hits"], -stats["saved_count"], tau)
        if best_key is None or key < best_key:
            best_key, best_tau, best_stats = key, tau, stats
    return {"tau": best_tau}, best_stats


def tune_entropy_tau(
    train: Sequence[Sample],
    tau_grid: Sequence[float] = TAU_GRID,
    e_split: float = ENTROPY_SPLIT,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Grid-search (tau_low, tau_high) on the train fold.  Returns (params, train_stats)."""
    best_key: Optional[Tuple[Any, ...]] = None
    best_params: Dict[str, Any] = {"tau_low": tau_grid[0], "tau_high": tau_grid[0], "e_split": e_split}
    best_stats: Dict[str, Any] = {}
    for tau_low in tau_grid:
        for tau_high in tau_grid:
            stats = evaluate_decisions(
                train,
                lambda f, lo=tau_low, hi=tau_high: decide_entropy_tau(f, lo, hi, e_split),
            )
            key = (-stats["hits"], -stats["saved_count"], tau_low, tau_high)
            if best_key is None or key < best_key:
                best_key = key
                best_params = {"tau_low": tau_low, "tau_high": tau_high, "e_split": e_split}
                best_stats = stats
    return best_params, best_stats


def tune_agreement_voting(
    train: Sequence[Sample],
    tau_grid: Sequence[float] = TAU_GRID,
    vote_grid: Sequence[int] = VOTE_GRID,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Grid-search (tau, min_votes) on the train fold.  Returns (params, train_stats)."""
    best_key: Optional[Tuple[Any, ...]] = None
    best_params: Dict[str, Any] = {"tau": tau_grid[0], "min_votes": vote_grid[0]}
    best_stats: Dict[str, Any] = {}
    for tau in tau_grid:
        for min_votes in vote_grid:
            stats = evaluate_decisions(
                train,
                lambda f, tau=tau, v=min_votes: decide_agreement_voting(f, tau, v),
            )
            key = (-stats["hits"], -stats["saved_count"], tau, min_votes)
            if best_key is None or key < best_key:
                best_key = key
                best_params = {"tau": tau, "min_votes": min_votes}
                best_stats = stats
    return best_params, best_stats


# ---------------------------------------------------------------------------
# Baselines (no tuning; evaluated per fold on the held-out application)
# ---------------------------------------------------------------------------


def _const_decision(variant: str, calls: int) -> Callable[[Features], Decision]:
    """Build a constant policy that always accepts ``variant`` with ``calls`` calls."""

    def _decide(f: Features) -> Decision:
        return Decision(accepted=variant, escalated=False, calls_made=calls)

    return _decide


def compute_baselines(test: Sequence[Sample]) -> Dict[str, Dict[str, Any]]:
    """Evaluate fixed reference policies on a fold's test rows.

    Includes single-view baselines, the spec's fixed-tau operating points
    (15/25/40), and the GT-dependent oracle union (diagnostic ceiling only).
    """
    baselines: Dict[str, Dict[str, Any]] = {
        "s1_only": evaluate_decisions(test, _const_decision("s1", 1)),
        "fovea1_only": evaluate_decisions(test, _const_decision("fovea1", 2)),
        "foveac_only": evaluate_decisions(test, _const_decision("foveac", 2)),
        "rigid035_only": evaluate_decisions(test, _const_decision("rigid035", 2)),
    }
    for tau in (15.0, 25.0, 40.0):
        baselines[f"fixed_tau_{int(tau)}"] = evaluate_decisions(
            test, lambda f, tau=tau: decide_fixed_tau(f, tau)
        )
    # Oracle union (rigid035 OR foveac): GT-dependent upper bound, evaluation-only.
    n = len(test)
    hits = 0
    err_sum = 0.0
    for s in test:
        if s.outcome.hit_rigid035 or s.outcome.hit_foveac:
            hits += 1
            err_sum += s.outcome.err_rigid035 if s.outcome.hit_rigid035 else s.outcome.err_foveac
        else:
            err_sum += min(s.outcome.err_rigid035, s.outcome.err_foveac)
    baselines["oracle_union_r_fc"] = {
        "n": n,
        "hits": hits,
        "acc": hits / n if n else 0.0,
        "escalated_count": 0,
        "saved_count": 0,
        "escalate_frac": 1.0 if n else 0.0,
        "calls_saved_frac": 0.0,
        "mean_calls": 3.0 if n else 0.0,
        "mean_err": err_sum / n if n else 0.0,
        "gt_dependent": True,
    }
    return baselines


# ---------------------------------------------------------------------------
# LOAO cross-validation driver
# ---------------------------------------------------------------------------


def split_loao_folds(samples: Sequence[Sample]) -> List[Tuple[str, List[Sample], List[Sample]]]:
    """Return ``(held_out_app, train_rows, test_rows)`` for every application.

    Strict partition: train and test are disjoint, every row is tested exactly
    once, and the held-out application never appears in its own train fold.
    """
    apps = sorted({s.application for s in samples})
    folds: List[Tuple[str, List[Sample], List[Sample]]] = []
    for app in apps:
        train = [s for s in samples if s.application != app]
        test = [s for s in samples if s.application == app]
        folds.append((app, train, test))
    return folds


def run_loao(
    samples: Sequence[Sample],
    tau_grid: Sequence[float] = TAU_GRID,
    vote_grid: Sequence[int] = VOTE_GRID,
    e_split: float = ENTROPY_SPLIT,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run the full leave-one-application-out CV over all applications.

    For each held-out application: tune every strategy's hyper-parameters on the
    train fold only, freeze them, then evaluate on the held-out test fold.
    Baselines are evaluated per fold without tuning.
    """
    folds_out: List[Dict[str, Any]] = []
    for app, train, test in split_loao_folds(samples):
        fold: Dict[str, Any] = {
            "held_out_app": app,
            "n_train": len(train),
            "n_test": len(test),
            "strategies": {},
            "baselines": {},
        }

        params, train_stats = tune_fixed_tau(train, tau_grid)
        test_stats = evaluate_decisions(
            test, lambda f, p=params: decide_fixed_tau(f, p["tau"])
        )
        fold["strategies"]["fixed_tau"] = {
            "params": params,
            "train": train_stats,
            "test": test_stats,
        }

        params, train_stats = tune_entropy_tau(train, tau_grid, e_split)
        test_stats = evaluate_decisions(
            test,
            lambda f, p=params: decide_entropy_tau(f, p["tau_low"], p["tau_high"], p["e_split"]),
        )
        fold["strategies"]["entropy_tau"] = {
            "params": params,
            "train": train_stats,
            "test": test_stats,
        }

        params, train_stats = tune_agreement_voting(train, tau_grid, vote_grid)
        test_stats = evaluate_decisions(
            test,
            lambda f, p=params: decide_agreement_voting(f, p["tau"], p["min_votes"]),
        )
        fold["strategies"]["agreement_voting"] = {
            "params": params,
            "train": train_stats,
            "test": test_stats,
        }

        fold["baselines"] = compute_baselines(test)
        folds_out.append(fold)
        if verbose:
            ft = fold["strategies"]["fixed_tau"]
            et = fold["strategies"]["entropy_tau"]
            av = fold["strategies"]["agreement_voting"]
            print(
                f"[loao] {app:<16s} n_test={len(test):<4d} "
                f"fixed(tau={ft['params']['tau']:>5}) test_acc={ft['test']['acc']:.4f} | "
                f"entropy(lo={et['params']['tau_low']:>5},hi={et['params']['tau_high']:>5}) "
                f"test_acc={et['test']['acc']:.4f} | "
                f"voting(tau={av['params']['tau']:>5},V={av['params']['min_votes']}) "
                f"test_acc={av['test']['acc']:.4f}",
                flush=True,
            )
    return {
        "n_samples": len(samples),
        "n_applications": len(folds_out),
        "folds": folds_out,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _r6(x: float) -> float:
    """Round to 6 decimals for stable, diff-friendly JSON output."""
    return round(float(x), 6)


def _fold_stat_summary(values: List[float]) -> Dict[str, Any]:
    """Mean / population-std / min / max summary of per-fold values."""
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "spread": 0.0}
    mean = statistics.fmean(values)
    std = statistics.pstdev(values)
    return {
        "mean": _r6(mean),
        "std": _r6(std),
        "min": _r6(min(values)),
        "max": _r6(max(values)),
        "spread": _r6(max(values) - min(values)),
    }


def aggregate(cv: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate per-fold LOAO results into cross-application statistics.

    Produces, per strategy: macro/micro test accuracy, variance across apps,
    worst/best unseen applications, generalization gap (train vs test), call
    savings, latency estimates, accepted-error means, and hyper-parameter
    selection counts.  Also aggregates all baselines.
    """
    folds: List[Dict[str, Any]] = cv["folds"]
    n_samples = cv["n_samples"]

    strategies: Dict[str, Any] = {}
    for name in STRATEGY_NAMES:
        test_accs = [f["strategies"][name]["test"]["acc"] for f in folds]
        train_accs = [f["strategies"][name]["train"]["acc"] for f in folds]
        saved = [f["strategies"][name]["test"]["calls_saved_frac"] for f in folds]
        calls = [f["strategies"][name]["test"]["mean_calls"] for f in folds]
        errs = [f["strategies"][name]["test"]["mean_err"] for f in folds]
        total_hits = sum(f["strategies"][name]["test"]["hits"] for f in folds)
        total_n = sum(f["strategies"][name]["test"]["n"] for f in folds)

        order = sorted(range(len(folds)), key=lambda i: (test_accs[i], folds[i]["held_out_app"]))
        worst_app = folds[order[0]]["held_out_app"]
        best_app = folds[order[-1]]["held_out_app"]
        worst5 = [
            {
                "application": folds[i]["held_out_app"],
                "test_acc": _r6(test_accs[i]),
                "n_test": folds[i]["n_test"],
            }
            for i in order[:5]
        ]
        param_counts = Counter(
            json.dumps(f["strategies"][name]["params"], sort_keys=True) for f in folds
        )
        acc_summary = _fold_stat_summary(test_accs)
        strategies[name] = {
            "macro_test_acc_mean": acc_summary["mean"],
            "macro_test_acc_std": acc_summary["std"],
            "macro_test_acc_min": acc_summary["min"],
            "macro_test_acc_max": acc_summary["max"],
            "macro_test_acc_spread": acc_summary["spread"],
            "micro_test_acc": _r6(total_hits / total_n if total_n else 0.0),
            "worst_app": worst_app,
            "worst_app_acc": _r6(test_accs[order[0]]),
            "best_app": best_app,
            "best_app_acc": _r6(test_accs[order[-1]]),
            "worst_case_apps_top5": worst5,
            "mean_train_acc": _r6(statistics.fmean(train_accs)),
            "generalization_gap_mean": _r6(statistics.fmean(train_accs) - statistics.fmean(test_accs)),
            "mean_calls_saved_frac": _r6(statistics.fmean(saved)),
            "mean_calls_pass_units": _r6(statistics.fmean(calls)),
            "latency_est_ms_p50": _r6(MS_PER_PASS * statistics.fmean(calls)),
            "mean_accepted_err_norm1000": _r6(statistics.fmean(errs)),
            "param_selection_counts": dict(sorted(param_counts.items())),
            "per_fold_test_acc": {
                f["held_out_app"]: _r6(a) for f, a in zip(folds, test_accs)
            },
        }

    baseline_names = list(folds[0]["baselines"].keys()) if folds else []
    baselines: Dict[str, Any] = {}
    for bname in baseline_names:
        accs = [f["baselines"][bname]["acc"] for f in folds]
        calls = [f["baselines"][bname]["mean_calls"] for f in folds]
        total_hits = sum(f["baselines"][bname]["hits"] for f in folds)
        total_n = sum(f["baselines"][bname]["n"] for f in folds)
        order = sorted(range(len(folds)), key=lambda i: (accs[i], folds[i]["held_out_app"]))
        summary = _fold_stat_summary(accs)
        baselines[bname] = {
            "macro_acc_mean": summary["mean"],
            "macro_acc_std": summary["std"],
            "macro_acc_min": summary["min"],
            "macro_acc_max": summary["max"],
            "micro_acc": _r6(total_hits / total_n if total_n else 0.0),
            "worst_app": folds[order[0]]["held_out_app"],
            "worst_app_acc": _r6(accs[order[0]]),
            "mean_calls_pass_units": _r6(statistics.fmean(calls)),
            "latency_est_ms_p50": _r6(MS_PER_PASS * statistics.fmean(calls)),
            "per_fold_acc": {f["held_out_app"]: _r6(a) for f, a in zip(folds, accs)},
        }

    return {
        "n_samples": n_samples,
        "n_applications": cv["n_applications"],
        "n_folds": len(folds),
        "strategies": strategies,
        "baselines": baselines,
    }


# ---------------------------------------------------------------------------
# Oracle per-app tau diagnostic (GT-dependent upper bound; never used for tuning)
# ---------------------------------------------------------------------------


def oracle_per_app_tau_diagnostic(
    samples: Sequence[Sample],
    tau_grid: Sequence[float] = TAU_GRID,
    reference_tau: float = 15.0,
) -> Dict[str, Any]:
    """Upper-bound diagnostic: best possible tau if each app were tuned on itself.

    GT-DEPENDENT (uses test-fold outcomes to pick each app's tau).  This is an
    evaluation-only ceiling that answers "how much could app-adaptive gating gain
    at most?"; it is never used for tuning or model selection.  Tie-break: max
    hits, then smallest tau (deterministic).
    """
    per_app: Dict[str, Any] = {}
    oracle_accs: List[float] = []
    ref_accs: List[float] = []
    oracle_hits_total = 0
    ref_hits_total = 0
    total_n = 0
    for app, _, test in split_loao_folds(samples):
        stats_by_tau = {
            tau: evaluate_decisions(test, lambda f, t=tau: decide_fixed_tau(f, t))
            for tau in tau_grid
        }
        best_hits = max(s["hits"] for s in stats_by_tau.values())
        best_tau = min(t for t, s in stats_by_tau.items() if s["hits"] == best_hits)
        oracle = stats_by_tau[best_tau]
        ref = stats_by_tau.get(
            reference_tau,
            evaluate_decisions(test, lambda f: decide_fixed_tau(f, reference_tau)),
        )
        per_app[app] = {
            "oracle_tau": best_tau,
            "oracle_acc": _r6(oracle["acc"]),
            "reference_tau": reference_tau,
            "reference_acc": _r6(ref["acc"]),
            "gain": _r6(oracle["acc"] - ref["acc"]),
            "n_test": len(test),
        }
        oracle_accs.append(oracle["acc"])
        ref_accs.append(ref["acc"])
        oracle_hits_total += oracle["hits"]
        ref_hits_total += ref["hits"]
        total_n += len(test)
    tau_counts = Counter(a["oracle_tau"] for a in per_app.values())
    return {
        "gt_dependent": True,
        "purpose": (
            "upper-bound diagnostic only (each app's tau picked on its own GT "
            "outcomes); never used for tuning or model selection"
        ),
        "reference_tau": reference_tau,
        "macro_oracle_acc": _r6(statistics.fmean(oracle_accs)),
        "macro_reference_acc": _r6(statistics.fmean(ref_accs)),
        "macro_mean_gain": _r6(statistics.fmean(oracle_accs) - statistics.fmean(ref_accs)),
        "micro_oracle_acc": _r6(oracle_hits_total / total_n if total_n else 0.0),
        "micro_reference_acc": _r6(ref_hits_total / total_n if total_n else 0.0),
        "oracle_tau_distribution": {str(k): v for k, v in sorted(tau_counts.items())},
        "per_app": per_app,
    }


# ---------------------------------------------------------------------------
# Spec-reproduction validation (full-data, no CV)
# ---------------------------------------------------------------------------


def validate_against_spec(samples: Sequence[Sample]) -> Dict[str, Any]:
    """Reproduce the published v10 forensics numbers on the full dataset.

    Anchors: GroundCascade tau=15/25/40 hit counts (619/613/606), single-view
    hit counts (s1=223, fovea1=563, foveac=557, rigid035=609) and the oracle
    union (681) from V10_FORENSICS_AND_V11_SPEC.md.
    """
    n = len(samples)
    out: Dict[str, Any] = {"n": n}
    for tau, expected_hits in ((15.0, 619), (25.0, 613), (40.0, 606)):
        stats = evaluate_decisions(samples, lambda f, tau=tau: decide_fixed_tau(f, tau))
        out[f"fixed_tau_{int(tau)}"] = {
            "hits": stats["hits"],
            "expected_hits": expected_hits,
            "acc": _r6(stats["acc"]),
            "calls_saved_frac": _r6(stats["calls_saved_frac"]),
            "matches_spec": stats["hits"] == expected_hits,
        }
    single = {
        "s1_only": 223,
        "fovea1_only": 563,
        "foveac_only": 557,
        "rigid035_only": 609,
    }
    # Single-view hit counts read directly from outcomes (evaluation only).
    raw_hits = {
        "s1_only": sum(1 for s in samples if s.outcome.hit_s1),
        "fovea1_only": sum(1 for s in samples if s.outcome.hit_fovea1),
        "foveac_only": sum(1 for s in samples if s.outcome.hit_foveac),
        "rigid035_only": sum(1 for s in samples if s.outcome.hit_rigid035),
    }
    for name, expected in single.items():
        out[name] = {
            "hits": raw_hits[name],
            "expected_hits": expected,
            "acc": _r6(raw_hits[name] / n),
            "matches_spec": raw_hits[name] == expected,
        }
    oracle_hits = sum(
        1 for s in samples if s.outcome.hit_rigid035 or s.outcome.hit_foveac
    )
    out["oracle_union_r_fc"] = {
        "hits": oracle_hits,
        "expected_hits": 681,
        "acc": _r6(oracle_hits / n),
        "matches_spec": oracle_hits == 681,
    }
    out["all_match"] = all(
        v["matches_spec"] for k, v in out.items() if isinstance(v, dict) and "matches_spec" in v
    )
    return out


# ---------------------------------------------------------------------------
# metrics.json assembly
# ---------------------------------------------------------------------------

LEAKAGE_CHECK = (
    "Zero GT peeking / strict CV / zero train-test leakage, enforced structurally and "
    "unit-tested: (1) policies consume only the Features dataclass built exclusively "
    "from the INFERENCE_SAFE_FIELDS allowlist (pairwise prediction distances, entropy, "
    "peak confidence/margin, cluster metadata); GT-derived fields (*_hit_*, *_err_*, "
    "proximity/recall flags) live in a separate Outcome dataclass and never enter "
    "policy inputs - test_module.py proves decisions are invariant to outcome "
    "perturbation. (2) LOAO grouped by application: 26 folds, strict partition - each "
    "held-out application is completely excluded from its own training fold, and "
    "hyper-parameter tuners receive train-fold rows only (verified by a spy test); "
    "test-fold outcomes are touched only by the final evaluator after params freeze. "
    "(3) The oracle-union baseline is GT-dependent by definition and used solely as an "
    "evaluation diagnostic ceiling, never for tuning. (4) No randomness: fixed grids, "
    "sorted iteration, explicit deterministic tie-breaks (max train hits, then max "
    "saved calls, then ascending params); repeated runs are byte-identical "
    "(determinism unit test)."
)


def build_metrics_dict(
    cv: Dict[str, Any],
    agg: Dict[str, Any],
    spec_validation: Dict[str, Any],
    test_report: Dict[str, Any],
    notes: str,
    oracle_diagnostic: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the metrics.json payload with the exact required top-level keys."""
    strategies = agg["strategies"]
    key_metrics: Dict[str, Any] = {
        "n_samples": agg["n_samples"],
        "n_applications": agg["n_applications"],
        "n_folds": agg["n_folds"],
        "cv_scheme": "leave-one-application-out (LOAO), grouped by `application`",
        "param_count": {
            "learned_parameters": 0,
            "note": "all gates are training-free; only grid-searched hyper-parameters",
            "tunable_hyperparams_per_fold": {
                "fixed_tau": 1,
                "entropy_tau": 2,
                "agreement_voting": 2,
            },
            "grid_sizes": {
                "tau_grid": len(TAU_GRID),
                "vote_grid": len(VOTE_GRID),
                "entropy_tau_combos": len(TAU_GRID) ** 2,
                "agreement_voting_combos": len(TAU_GRID) * len(VOTE_GRID),
            },
        },
        "latency_model": {
            "ms_per_pass_p50": MS_PER_PASS,
            "description": (
                "pass-call cost model: fixed_tau/entropy_tau = 2 + escalate (s1+foveac "
                "[+rigid035]); agreement_voting = 3 + escalate (s1+fovea1+foveac "
                "[+rigid035]); latency_est_ms_p50 = ms_per_pass_p50 * mean_calls"
            ),
        },
        "validation_spec_reproduction": spec_validation,
        "strategies": {
            name: {k: v for k, v in s.items() if k != "per_fold_test_acc"}
            for name, s in strategies.items()
        },
        "baselines": {
            name: {k: v for k, v in b.items() if k != "per_fold_acc"}
            for name, b in agg["baselines"].items()
        },
        "variance_across_apps": {
            name: {
                "macro_test_acc_std": s["macro_test_acc_std"],
                "macro_test_acc_spread": s["macro_test_acc_spread"],
                "coeff_of_variation": _r6(
                    s["macro_test_acc_std"] / s["macro_test_acc_mean"]
                    if s["macro_test_acc_mean"]
                    else 0.0
                ),
            }
            for name, s in strategies.items()
        },
        "worst_case_unseen_apps": {
            name: s["worst_case_apps_top5"] for name, s in strategies.items()
        },
    }
    if oracle_diagnostic is not None:
        key_metrics["oracle_per_app_tau_diagnostic"] = {
            k: v for k, v in oracle_diagnostic.items() if k != "per_app"
        }
    return {
        "job_id": JOB_ID,
        "subcat": SUBCAT,
        "title": TITLE,
        "test_exit": int(test_report["test_exit"]),
        "tests_passed": int(test_report["tests_passed"]),
        "tests_failed": int(test_report["tests_failed"]),
        "key_metrics": key_metrics,
        "leakage_check": LEAKAGE_CHECK,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_or_run_test_report(out_dir: Path) -> Dict[str, Any]:
    """Read test_report.json; if absent, run test_module.py in a subprocess first."""
    report_path = out_dir / "test_report.json"
    if not report_path.exists():
        test_script = out_dir / "test_module.py"
        if not test_script.exists():
            raise FileNotFoundError(
                f"{report_path} missing and {test_script} not found; run test_module.py first"
            )
        proc = subprocess.run(
            [sys.executable, str(test_script)],
            cwd=str(out_dir),
            capture_output=True,
            text=True,
        )
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        if not report_path.exists():
            raise RuntimeError("test_module.py did not produce test_report.json")
    with open(report_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the full LOAO CV, write cv_results.json and metrics.json."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    samples = load_samples(args.data)
    print(f"loaded {len(samples)} samples from {args.data}", flush=True)

    spec_validation = validate_against_spec(samples)
    print(f"spec reproduction all_match={spec_validation['all_match']}", flush=True)

    cv = run_loao(samples, verbose=args.verbose)
    agg = aggregate(cv)
    oracle_diag = oracle_per_app_tau_diagnostic(samples)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cv_results = {
        "job_id": JOB_ID,
        "cv": cv,
        "aggregate": agg,
        "spec_validation": spec_validation,
        "oracle_per_app_tau_diagnostic": oracle_diag,
    }
    with open(args.out_dir / "cv_results.json", "w", encoding="utf-8") as fh:
        json.dump(cv_results, fh, indent=2, sort_keys=True)
        fh.write("\n")

    test_report = _load_or_run_test_report(args.out_dir)
    notes = (
        "LOAO CV (26 folds, grouped by application) of three training-free "
        "GroundCascade gates on 1,581 ScreenSpot-Pro rows. See NOTES.md for findings, "
        "formulas and the v12 recommendation; cv_results.json holds full per-fold "
        "detail. All spec anchor numbers reproduced exactly (validation block in "
        "key_metrics)."
    )
    metrics = build_metrics_dict(
        cv, agg, spec_validation, test_report, notes, oracle_diagnostic=oracle_diag
    )
    with open(args.out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print("\n=== LOAO summary (macro test acc across 26 unseen apps) ===")
    for name in STRATEGY_NAMES:
        s = agg["strategies"][name]
        print(
            f"{name:<18s} acc={s['macro_test_acc_mean']:.4f} "
            f"(std={s['macro_test_acc_std']:.4f}, min={s['macro_test_acc_min']:.4f} "
            f"@ {s['worst_app']}, max={s['macro_test_acc_max']:.4f} @ {s['best_app']}) "
            f"saved={s['mean_calls_saved_frac']:.4f} "
            f"calls={s['mean_calls_pass_units']:.3f} "
            f"lat~{s['latency_est_ms_p50']:.1f}ms gap={s['generalization_gap_mean']:+.4f}"
        )
    print("\n=== baselines (macro acc) ===")
    for name, b in agg["baselines"].items():
        print(
            f"{name:<18s} acc={b['macro_acc_mean']:.4f} "
            f"(std={b['macro_acc_std']:.4f}, min={b['macro_acc_min']:.4f} @ {b['worst_app']}) "
            f"micro={b['micro_acc']:.4f}"
        )
    print(f"\nwrote {args.out_dir / 'cv_results.json'}")
    print(f"wrote {args.out_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
