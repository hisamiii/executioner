#!/usr/bin/env python3
"""Strict 5-fold stratified CV for GroundCascade agreement-gate ``tau`` selection.

Job: ``v12_01_ff_cv_tau`` (executioner ``v12_lab`` / ``foveafocus_cv``, $0 CU, CPU-only).

Implements the GroundCascade (arXiv:2611.13177) cross-view agreement gate on the
frozen v10 FoveaFocus per-sample forensics (1,581 ScreenSpot-Pro rows,
``foveafocus_v10_per_sample.jsonl``)::

    Pass 1 (always):  s1 full-screen pointer            -> s1_hit_unified
    Pass 2 (always):  FoveaFocus cluster warp around s1  -> p2_foveac_hit_uni
    Gate:             dist_s1_foveac <= tau   (s1 vs fovea-cluster agreement)
        agree    -> ACCEPT the pass-2 fovea-cluster answer   (3rd call SAVED)
        disagree -> ESCALATE to pass 3, rigid 0.35x crop      -> p2_035_hit_uni

Strict CV protocol (zero test peeking / zero train-test leakage):
  * Fold assignment uses ONLY the (ui_type, area_bucket) stratum, the row
    ``idx`` and a fixed seed -- never hit labels, never ``dist`` values.
  * The candidate ``tau`` grid is a fixed a-priori constant (TAU_GRID), not
    derived from any data distribution.
  * For each fold, ``tau`` is selected on the TRAIN partition only
    (``select_tau`` never receives held-out rows); the held-out fold is then
    scored exactly once with that ``tau`` (out-of-fold prediction).
  * Fixed-``tau`` evaluation involves no fitting, so the pooled out-of-fold
    curve at any fixed ``tau`` equals the full-data curve exactly (asserted in
    ``test_module.py``). CV honesty therefore matters only for the tau
    SELECTION step, which is why the headline number is the out-of-fold
    accuracy of the selection procedure itself. The full-data argmax tau is
    reported separately and explicitly labeled optimistically biased.

Outputs (written ONLY inside this script's own directory):
  ``cv_details.json``  full per-fold detail + complete Pareto curves (``run``)
  ``metrics.json``     finalized job metrics (``finalize``, after tests pass)

Usage:
    python groundcascade_cv.py run        # compute CV, write cv_details.json
    python groundcascade_cv.py finalize   # merge test_report.json -> metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Job constants
# ---------------------------------------------------------------------------

JOB_ID = "v12_01_ff_cv_tau"
SUBCAT = "foveafocus_cv"
TITLE = "5-fold CV GroundCascade tau Pareto frontier"

WORK_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = (
    "./training/results/"
    "stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
)

N_FOLDS = 5
SEED = 20261222

# GroundCascade gate wiring (matches probe_v10_foveafocus.py Policy A,
# sweep "s1_vs_fovea_cluster_escalate_to_rigid035").
DIST_KEY = "dist_s1_foveac"
PRIMARY_HIT_KEY = "p2_foveac_hit_uni"    # accepted on agreement (pass 2)
ESCALATED_HIT_KEY = "p2_035_hit_uni"     # pass 3 on disagreement (rigid 0.35x)
S1_HIT_KEY = "s1_hit_unified"
STRATA_KEYS = ("ui_type", "area_bucket")

# Fixed a-priori candidate grid (norm-1000 px). Includes every canonical tau
# used by the v10 probe (15/25/40/60/80/120/200), a dense low end where the
# dist_s1_foveac mass sits (median ~47), and both endpoints: tau=0 (nothing
# agrees -> always escalate -> reproduces the rigid 0.35x baseline accuracy)
# and tau=2000 (> max observed dist 1258.1 -> everything agrees -> fovea-only).
TAU_GRID: tuple[float, ...] = (
    0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0,
    60.0, 70.0, 80.0, 100.0, 120.0, 150.0, 200.0, 300.0, 500.0, 1000.0, 2000.0,
)

REQUIRED_RECORD_KEYS = (
    DIST_KEY, PRIMARY_HIT_KEY, ESCALATED_HIT_KEY, S1_HIT_KEY,
    "idx", "dt_s", "fovea_reused_top1", *STRATA_KEYS,
)

# Published full-data values from the frozen v10 probe
# (results/stage_a_v10_forensics/foveafocus_v10_metrics.json, produced by
# probes/probe_v10_foveafocus.py). Used only to cross-check this module's
# implementation fidelity -- never as an input to any selection.
REFERENCE_PUBLISHED: dict[str, Any] = {
    "source": (
        "results/stage_a_v10_forensics/foveafocus_v10_metrics.json "
        "(probes/probe_v10_foveafocus.py, frozen v10 forensics)"
    ),
    "n": 1581,
    "s1_hits": 223,
    "rigid_035_hits": 609,
    "foveac_hits": 557,
    "oracle_union_hits": 681,
    "oracle_both_hits": 485,
    # sweep "s1_vs_fovea_cluster_escalate_to_rigid035": tau -> counts
    "groundcascade": {
        "15.0": {"agreed_count": 387, "cascade_hits": 619},
        "25.0": {"agreed_count": 585, "cascade_hits": 613},
        "40.0": {"agreed_count": 731, "cascade_hits": 606},
        "60.0": {"agreed_count": 867, "cascade_hits": 597},
        "80.0": {"agreed_count": 958, "cascade_hits": 598},
        "120.0": {"agreed_count": 1108, "cascade_hits": 586},
        "200.0": {"agreed_count": 1279, "cascade_hits": 574},
    },
}

LEAKAGE_CHECK = (
    "Strict 5-fold stratified CV with zero GT peeking and zero train-test "
    "leakage: (1) fold assignment uses only the (ui_type, area_bucket) "
    "stratum, row idx and fixed seed 20261222 -- never hit labels and never "
    "dist_s1_foveac values; (2) the candidate tau grid is a fixed a-priori "
    "constant (TAU_GRID), not derived from any data distribution; (3) for "
    "each fold tau is selected on the TRAIN partition only -- select_tau "
    "never receives held-out rows (verified by a poison test that flips all "
    "held-out labels/distances and confirms the selected tau is unchanged); "
    "(4) every held-out sample is scored exactly once with its own fold's "
    "train-selected tau, giving pooled out-of-fold accuracy; (5) fixed-tau "
    "curves are selection-free (pooled OOF == full-data, asserted in tests), "
    "and the full-data argmax tau is reported separately as optimistically "
    "biased, never mixed into OOF numbers. Stratification is preserved per "
    "fold by round-robin dealing within each stratum."
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate per-sample JSONL records.

    Args:
        path: Path to the JSONL file (opened read-only).

    Returns:
        List of record dicts in file order.

    Raises:
        ValueError: If a line is not valid JSON, not an object, or misses a
            required key.
    """
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError(f"line {lineno}: not a JSON object")
            missing = [k for k in REQUIRED_RECORD_KEYS if k not in rec]
            if missing:
                raise ValueError(f"line {lineno}: missing keys {missing}")
            records.append(rec)
    if not records:
        raise ValueError(f"no records loaded from {path}")
    return records


def sha256_of_file(path: str | Path) -> str:
    """Return the hex SHA-256 of a file (for reproducibility logging)."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Stratified fold assignment
# ---------------------------------------------------------------------------

def stratum_of(rec: Mapping[str, Any]) -> tuple[str, str]:
    """Return the (ui_type, area_bucket) stratification key of a record."""
    return (str(rec[STRATA_KEYS[0]]), str(rec[STRATA_KEYS[1]]))


def assign_folds(
    records: Sequence[Mapping[str, Any]],
    n_folds: int = N_FOLDS,
    seed: int = SEED,
) -> list[list[int]]:
    """Deterministic stratified fold assignment (no label/distance peeking).

    Within each (ui_type, area_bucket) stratum, members are sorted by ``idx``,
    shuffled with a seeded RNG, then dealt round-robin into the folds with a
    per-stratum rotating start offset (so per-stratum remainders spread across
    folds). Only stratum keys, ``idx`` and the seed influence the assignment.

    Args:
        records: All records (file order).
        n_folds: Number of folds (>= 2).
        seed: RNG seed for the within-stratum shuffle.

    Returns:
        List of ``n_folds`` folds; each fold is a sorted list of row indices.
        Folds are disjoint and their union covers every row exactly once.

    Raises:
        ValueError: If ``n_folds < 2`` or a stratum has fewer members than
            ``n_folds`` (stratification would be impossible).
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[int]] = {}
    for i, rec in enumerate(records):
        strata.setdefault(stratum_of(rec), []).append(i)
    for key, members in strata.items():
        if len(members) < n_folds:
            raise ValueError(
                f"stratum {key} has {len(members)} members < n_folds={n_folds}"
            )
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for s_i, key in enumerate(sorted(strata)):
        members = sorted(strata[key], key=lambda i: (records[i]["idx"], i))
        rng.shuffle(members)  # deterministic given (seed, file order)
        start = s_i % n_folds  # rotate so remainders spread across folds
        for j, i in enumerate(members):
            folds[(start + j) % n_folds].append(i)
    for fold in folds:
        fold.sort()
    return folds


# ---------------------------------------------------------------------------
# GroundCascade gate
# ---------------------------------------------------------------------------

def cascade_hit(rec: Mapping[str, Any], tau: float) -> bool:
    """GroundCascade final hit for one record at threshold ``tau``.

    Policy A (agreement gate): if ``dist_s1_foveac <= tau`` the s1 and
    fovea-cluster views AGREE, so the pass-2 fovea-cluster answer
    (``p2_foveac_hit_uni``) is accepted and the 3rd call is saved; otherwise
    the gate DISAGREES and escalates to the pass-3 rigid 0.35x crop
    (``p2_035_hit_uni``).
    """
    if float(rec[DIST_KEY]) <= tau:
        return bool(rec[PRIMARY_HIT_KEY])
    return bool(rec[ESCALATED_HIT_KEY])


def cascade_hits(records: Sequence[Mapping[str, Any]], tau: float) -> list[bool]:
    """Return the GroundCascade final hit of every record at threshold ``tau``."""
    return [cascade_hit(rec, tau) for rec in records]


def evaluate_tau(records: Sequence[Mapping[str, Any]], tau: float) -> dict[str, Any]:
    """Evaluate the GroundCascade gate at a fixed ``tau`` on ``records``.

    Args:
        records: Records to score (train partition, test fold, or full data).
        tau: Agreement threshold on ``dist_s1_foveac`` (norm-1000 px).

    Returns:
        Dict with hits/accuracy, agreement (3rd-call savings) statistics,
        per-branch accuracies and the mean model calls per sample
        (2 calls always: s1 + fovea-cluster; +1 rigid 0.35x call on
        disagreement).

    Raises:
        ValueError: If ``records`` is empty.
    """
    n = len(records)
    if n == 0:
        raise ValueError("evaluate_tau requires at least one record")
    hits = 0
    agreed = 0
    agreed_hits = 0
    dis_primary_hits = 0
    dis_escalated_hits = 0
    for rec in records:
        if float(rec[DIST_KEY]) <= tau:
            agreed += 1
            hit = bool(rec[PRIMARY_HIT_KEY])
            agreed_hits += int(hit)
            hits += int(hit)
        else:
            dis_primary_hits += int(bool(rec[PRIMARY_HIT_KEY]))
            esc_hit = bool(rec[ESCALATED_HIT_KEY])
            dis_escalated_hits += int(esc_hit)
            hits += int(esc_hit)
    disagreed = n - agreed
    return {
        "tau": float(tau),
        "n": n,
        "hits": hits,
        "acc": hits / n,
        "agreed_count": agreed,
        "agreed_frac": agreed / n,
        "third_call_savings_frac": agreed / n,  # 3rd call skipped on agreement
        "disagreed_count": disagreed,
        "disagreed_frac": disagreed / n,
        "calls_per_sample": 2.0 + disagreed / n,
        "agreed_acc": (agreed_hits / agreed) if agreed else None,
        "disagreed_primary_acc": (
            dis_primary_hits / disagreed if disagreed else None
        ),
        "disagreed_escalated_acc": (
            dis_escalated_hits / disagreed if disagreed else None
        ),
    }


def full_data_sweep(
    records: Sequence[Mapping[str, Any]],
    grid: Sequence[float] = TAU_GRID,
) -> list[dict[str, Any]]:
    """Evaluate every grid tau on the full dataset (the raw Pareto curve)."""
    return [evaluate_tau(records, tau) for tau in grid]


# ---------------------------------------------------------------------------
# Tau selection (TRAIN partition only)
# ---------------------------------------------------------------------------

def select_tau(
    train_records: Sequence[Mapping[str, Any]],
    grid: Sequence[float] = TAU_GRID,
    rule: str = "argmax",
) -> dict[str, Any]:
    """Select the operating ``tau`` using ONLY the given (train) records.

    Args:
        train_records: The training partition. Held-out rows must never be
            passed here (leakage guarantee).
        grid: Candidate tau values (fixed a-priori grid).
        rule: Selection rule:
            ``"argmax"``  -- maximize train accuracy; ties broken by most
              3rd-call savings (larger agreed count), then smallest tau.
            ``"one_se"``  -- one-standard-error rule: among taus whose train
              accuracy is within 1 binomial SE of the best, pick the most
              3rd-call savings (then smallest tau).

    Returns:
        Dict with the selected ``tau``, its train metrics, the eligible set
        and the full candidate evaluation list.

    Raises:
        ValueError: If ``train_records`` is empty or ``rule`` is unknown.
    """
    if not train_records:
        raise ValueError("select_tau requires a non-empty train partition")
    if rule not in ("argmax", "one_se"):
        raise ValueError(f"unknown selection rule {rule!r}")
    n = len(train_records)
    evals = [evaluate_tau(train_records, tau) for tau in grid]
    best_hits = max(e["hits"] for e in evals)
    best_acc = best_hits / n
    if rule == "argmax":
        eligible = [e for e in evals if e["hits"] == best_hits]
    else:  # one_se
        se = math.sqrt(best_acc * (1.0 - best_acc) / n)
        eligible = [e for e in evals if e["acc"] >= best_acc - se - 1e-12]
    # Deterministic tie-break: most 3rd-call savings, then smallest tau.
    chosen = min(eligible, key=lambda e: (-e["agreed_count"], e["tau"]))
    return {
        "rule": rule,
        "tau": chosen["tau"],
        "train_acc": chosen["acc"],
        "train_hits": chosen["hits"],
        "train_n": n,
        "train_agreed_frac": chosen["agreed_frac"],
        "best_train_acc": best_acc,
        "n_eligible": len(eligible),
        "eligible_taus": [e["tau"] for e in eligible],
        "candidates": [
            {
                "tau": e["tau"],
                "hits": e["hits"],
                "acc": e["acc"],
                "agreed_frac": e["agreed_frac"],
            }
            for e in evals
        ],
    }


# ---------------------------------------------------------------------------
# Cross-validation driver
# ---------------------------------------------------------------------------

def run_cv(
    records: Sequence[Mapping[str, Any]],
    n_folds: int = N_FOLDS,
    seed: int = SEED,
    grid: Sequence[float] = TAU_GRID,
    rule: str = "argmax",
) -> dict[str, Any]:
    """Run strict stratified K-fold CV of the tau-selection procedure.

    For each fold: select tau on the train partition (``rule``), then score
    the held-out fold exactly once with that tau. Also records the held-out
    fold's accuracy at every FIXED grid tau (selection-free curve).

    Args:
        records: All records.
        n_folds: Number of folds.
        seed: Fold-assignment seed.
        grid: Candidate tau grid.
        rule: Selection rule (see :func:`select_tau`).

    Returns:
        Dict with per-fold rows, pooled out-of-fold (OOF) metrics of the
        selection procedure, and the pooled fixed-tau OOF curve (which equals
        the full-data sweep exactly -- no fitting happens at fixed tau).
    """
    n = len(records)
    folds = assign_folds(records, n_folds, seed)
    all_idx = set(range(n))
    oof_hit = [False] * n
    oof_agreed = [False] * n
    fold_rows: list[dict[str, Any]] = []
    for k in range(n_folds):
        test_idx = folds[k]
        test_set = set(test_idx)
        train_idx = sorted(all_idx - test_set)
        train_recs = [records[i] for i in train_idx]
        test_recs = [records[i] for i in test_idx]
        selection = select_tau(train_recs, grid, rule)
        tau = selection["tau"]
        test_eval = evaluate_tau(test_recs, tau)
        hits = cascade_hits(test_recs, tau)
        for pos, i in enumerate(test_idx):
            oof_hit[i] = hits[pos]
            oof_agreed[i] = float(records[i][DIST_KEY]) <= tau
        test_curve = [
            {
                "tau": e["tau"],
                "hits": e["hits"],
                "acc": e["acc"],
                "agreed_count": e["agreed_count"],
                "agreed_frac": e["agreed_frac"],
            }
            for e in (evaluate_tau(test_recs, t) for t in grid)
        ]
        fold_rows.append(
            {
                "fold": k,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "tau_selected": tau,
                "selection": selection,
                "test_eval_at_selected_tau": test_eval,
                "test_curve_fixed_taus": test_curve,
            }
        )
    oof_acc = sum(oof_hit) / n
    oof_savings = sum(oof_agreed) / n
    fold_accs = [fr["test_eval_at_selected_tau"]["acc"] for fr in fold_rows]
    fold_savings = [
        fr["test_eval_at_selected_tau"]["agreed_frac"] for fr in fold_rows
    ]
    tau_counts: dict[str, int] = {}
    for fr in fold_rows:
        key = str(fr["tau_selected"])
        tau_counts[key] = tau_counts.get(key, 0) + 1
    # Pooled fixed-tau OOF curve: each sample scored once per fixed tau, so
    # this must equal the full-data sweep exactly (selection-free invariance).
    pooled_curve = []
    for gi, tau in enumerate(grid):
        hits = sum(fr["test_curve_fixed_taus"][gi]["hits"] for fr in fold_rows)
        agreed = sum(
            fr["test_curve_fixed_taus"][gi]["agreed_count"] for fr in fold_rows
        )
        pooled_curve.append(
            {
                "tau": float(tau),
                "hits": hits,
                "acc": hits / n,
                "agreed_count": agreed,
                "agreed_frac": agreed / n,
            }
        )
    return {
        "rule": rule,
        "n_folds": n_folds,
        "seed": seed,
        "grid": [float(t) for t in grid],
        "folds": fold_rows,
        "oof": {
            "n": n,
            "acc_pooled": oof_acc,
            "hits_pooled": sum(oof_hit),
            "third_call_savings_pooled": oof_savings,
            "calls_per_sample_pooled": 3.0 - oof_savings,
            "fold_accs": fold_accs,
            "fold_acc_mean": statistics.fmean(fold_accs),
            "fold_acc_std_ddof1": (
                statistics.stdev(fold_accs) if len(fold_accs) > 1 else 0.0
            ),
            "fold_savings": fold_savings,
            "per_fold_tau": [fr["tau_selected"] for fr in fold_rows],
            "tau_selection_counts": tau_counts,
        },
        "oof_fixed_tau_curve_pooled": pooled_curve,
    }


# ---------------------------------------------------------------------------
# Baselines, Pareto frontier, latency, error metrics
# ---------------------------------------------------------------------------

def baseline_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute single-pass and pass-2 baseline accuracies on ``records``."""
    n = len(records)

    def hits(key: str) -> int:
        return sum(1 for r in records if bool(r[key]))

    s1 = hits(S1_HIT_KEY)
    r035 = hits(ESCALATED_HIT_KEY)
    foveac = hits(PRIMARY_HIT_KEY)
    either = sum(
        1
        for r in records
        if bool(r[PRIMARY_HIT_KEY]) or bool(r[ESCALATED_HIT_KEY])
    )
    both = sum(
        1
        for r in records
        if bool(r[PRIMARY_HIT_KEY]) and bool(r[ESCALATED_HIT_KEY])
    )
    return {
        "n": n,
        "s1_hits": s1,
        "s1_acc": s1 / n,
        "rigid_035_hits": r035,
        "rigid_035_acc": r035 / n,
        "foveac_hits": foveac,
        "foveac_acc": foveac / n,
        "oracle_union_hits": either,
        "oracle_union_acc": either / n,
        "oracle_both_hits": both,
        "oracle_both_acc": both / n,
    }


def pareto_frontier(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the non-dominated rows (maximize acc AND 3rd-call savings).

    A row is dominated when another row has both >= accuracy and >= savings
    with at least one strict. Returns frontier rows sorted by savings.
    """
    frontier: list[dict[str, Any]] = []
    for i, a in enumerate(rows):
        dominated = False
        for j, b in enumerate(rows):
            if i == j:
                continue
            if (
                b["acc"] >= a["acc"]
                and b["agreed_frac"] >= a["agreed_frac"]
                and (b["acc"] > a["acc"] or b["agreed_frac"] > a["agreed_frac"])
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(dict(a))
    frontier.sort(key=lambda r: (r["agreed_frac"], r["acc"]))
    return frontier


def dist_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Summary statistics of ``dist_s1_foveac`` over ``records``."""
    dists = sorted(float(r[DIST_KEY]) for r in records)
    n = len(dists)

    def pct(p: float) -> float:
        pos = min(n - 1, max(0, int(math.ceil(p / 100.0 * n)) - 1))
        return dists[pos]

    return {
        "min": dists[0],
        "max": dists[-1],
        "mean": statistics.fmean(dists),
        "median": statistics.median(dists),
        "p90": pct(90),
        "p99": pct(99),
    }


def error_metrics_at(
    records: Sequence[Mapping[str, Any]], tau: float
) -> dict[str, Any]:
    """Error/decomposition metrics of the gate at a fixed ``tau``."""
    ev = evaluate_tau(records, tau)
    return {
        "tau": float(tau),
        "cascade_acc": ev["acc"],
        "disagree_rate": ev["disagreed_frac"],
        "agreed_acc": ev["agreed_acc"],
        "disagreed_primary_acc": ev["disagreed_primary_acc"],
        "disagreed_escalated_acc": ev["disagreed_escalated_acc"],
    }


def latency_estimate(
    records: Sequence[Mapping[str, Any]], cascade_calls_per_sample: float
) -> dict[str, Any]:
    """Rough call-based latency model (hardware-independent primary metric).

    The probe's per-item ``dt_s`` covers 3 always-run forwards (s1, rigid
    0.35x, fovea-top1) plus the fovea-cluster forward when its result is not
    reused from top-1, and it INCLUDES image I/O and warp overhead -- so the
    derived seconds/call is a rough upper-bound estimate on the probe
    hardware. Model calls per sample is the primary, hardware-independent
    metric.
    """
    mean_dt = statistics.fmean(float(r["dt_s"]) for r in records)
    reused_frac = statistics.fmean(
        1.0 if bool(r["fovea_reused_top1"]) else 0.0 for r in records
    )
    mean_forwards = 3.0 + (1.0 - reused_frac)
    sec_per_call = mean_dt / mean_forwards
    baseline_calls = 2.0  # s1 + rigid 0.35x
    return {
        "model_calls_per_sample": {
            "rigid_035_baseline": baseline_calls,
            "groundcascade_at_operating_point": cascade_calls_per_sample,
            "always_escalate_tau0": 3.0,
            "always_agree_foveac_only": 2.0,
        },
        "est_seconds_per_call": sec_per_call,
        "est_seconds_per_sample": {
            "rigid_035_baseline": baseline_calls * sec_per_call,
            "groundcascade_at_operating_point": (
                cascade_calls_per_sample * sec_per_call
            ),
        },
        "extra_calls_vs_baseline_per_sample": (
            cascade_calls_per_sample - baseline_calls
        ),
        "mean_dt_s_probe_item": mean_dt,
        "mean_forwards_per_probe_item": mean_forwards,
        "assumptions": (
            "sec/call = mean(dt_s) / mean forwards per probe item; dt_s "
            "includes image I/O + FoveaFocus warp overhead, so seconds are a "
            "rough upper-bound estimate on the probe GPU (Radeon 8060S). "
            "Calls/sample is the hardware-independent primary metric: "
            "baseline = 2 (s1 + rigid 0.35x); GroundCascade = 2 + "
            "disagree_frac (s1 + fovea-cluster always, + rigid 0.35x on "
            "disagreement)."
        ),
    }


def reference_crosscheck(
    records: Sequence[Mapping[str, Any]],
    sweep: Sequence[Mapping[str, Any]],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    """Cross-check this module against the frozen probe's published values."""
    pub = REFERENCE_PUBLISHED
    checks: list[dict[str, Any]] = []
    all_match = True

    def chk(name: str, got: Any, want: Any) -> None:
        nonlocal all_match
        match = got == want
        all_match = all_match and match
        checks.append(
            {"check": name, "got": got, "published": want, "match": match}
        )

    chk("n", len(records), pub["n"])
    chk("s1_hits", baseline["s1_hits"], pub["s1_hits"])
    chk("rigid_035_hits", baseline["rigid_035_hits"], pub["rigid_035_hits"])
    chk("foveac_hits", baseline["foveac_hits"], pub["foveac_hits"])
    chk("oracle_union_hits", baseline["oracle_union_hits"], pub["oracle_union_hits"])
    chk("oracle_both_hits", baseline["oracle_both_hits"], pub["oracle_both_hits"])
    by_tau = {row["tau"]: row for row in sweep}
    for tau_str, want in pub["groundcascade"].items():
        tau = float(tau_str)
        row = by_tau.get(tau)
        if row is None:
            chk(f"tau={tau}_present_in_grid", False, True)
            continue
        chk(f"tau={tau}_agreed_count", row["agreed_count"], want["agreed_count"])
        chk(f"tau={tau}_cascade_hits", row["hits"], want["cascade_hits"])
    return {
        "all_match": all_match,
        "source": pub["source"],
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Details assembly
# ---------------------------------------------------------------------------

def _stratification_report(
    records: Sequence[Mapping[str, Any]], folds: Sequence[Sequence[int]]
) -> dict[str, Any]:
    """Per-fold stratum counts and deviation from proportional share."""
    n = len(records)
    n_folds = len(folds)
    strata = sorted({stratum_of(r) for r in records})
    totals = {s: sum(1 for r in records if stratum_of(r) == s) for s in strata}
    per_fold: list[dict[str, Any]] = []
    max_dev = 0.0
    for k, fold in enumerate(folds):
        counts = {s: 0 for s in strata}
        for i in fold:
            counts[stratum_of(records[i])] += 1
        devs = {
            f"{s[0]}|{s[1]}": counts[s] - totals[s] / n_folds for s in strata
        }
        max_dev = max(max_dev, max(abs(d) for d in devs.values()))
        per_fold.append(
            {
                "fold": k,
                "size": len(fold),
                "stratum_counts": {f"{s[0]}|{s[1]}": counts[s] for s in strata},
            }
        )
    return {
        "n_strata": len(strata),
        "stratum_totals": {f"{s[0]}|{s[1]}": totals[s] for s in strata},
        "per_fold": per_fold,
        "fold_sizes": [len(f) for f in folds],
        "max_abs_deviation_from_proportional": max_dev,
        "note": (
            "Round-robin dealing within each stratum guarantees every fold "
            "gets floor(s/K) or ceil(s/K) members of a stratum of size s."
        ),
    }


def build_details(
    records: Sequence[Mapping[str, Any]],
    data_path: str | Path = DEFAULT_DATA_PATH,
    n_folds: int = N_FOLDS,
    seed: int = SEED,
    grid: Sequence[float] = TAU_GRID,
) -> dict[str, Any]:
    """Run the full pipeline and assemble the ``cv_details.json`` payload."""
    n = len(records)
    folds = assign_folds(records, n_folds, seed)
    sweep = full_data_sweep(records, grid)
    baseline = baseline_metrics(records)
    sel_full_argmax = select_tau(records, grid, "argmax")
    sel_full_one_se = select_tau(records, grid, "one_se")
    cv_argmax = run_cv(records, n_folds, seed, grid, "argmax")
    cv_one_se = run_cv(records, n_folds, seed, grid, "one_se")

    # Selection-free invariance: pooled fixed-tau OOF curve == full-data sweep.
    pooled = cv_argmax["oof_fixed_tau_curve_pooled"]
    invariance_ok = all(
        p["hits"] == s["hits"] and p["agreed_count"] == s["agreed_count"]
        for p, s in zip(pooled, sweep)
    )

    frontier = pareto_frontier(sweep)
    frontier_taus = {row["tau"] for row in frontier}
    pareto_curve = [
        {
            "tau": row["tau"],
            "third_call_savings_pct": 100.0 * row["agreed_frac"],
            "full_data_acc": row["acc"],
            "full_data_hits": row["hits"],
            "pooled_oof_fixed_tau_acc": pooled[gi]["acc"],
            "delta_vs_rigid035_pp": 100.0 * (row["acc"] - baseline["rigid_035_acc"]),
            "calls_per_sample": row["calls_per_sample"],
            "pareto_optimal": row["tau"] in frontier_taus,
        }
        for gi, row in enumerate(sweep)
    ]

    oof_tau_argmax = cv_argmax["oof"]["per_fold_tau"]
    oof_savings_argmax = cv_argmax["oof"]["third_call_savings_pooled"]
    oof_calls_argmax = cv_argmax["oof"]["calls_per_sample_pooled"]

    details: dict[str, Any] = {
        "job_id": JOB_ID,
        "subcat": SUBCAT,
        "title": TITLE,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "data": {
            "path": str(data_path),
            "sha256": sha256_of_file(data_path),
            "n_samples": n,
            "dist_s1_foveac_stats": dist_stats(records),
        },
        "protocol": {
            "n_folds": n_folds,
            "seed": seed,
            "grid": [float(t) for t in grid],
            "selection_rules": ["argmax", "one_se"],
            "dist_key": DIST_KEY,
            "primary_hit_key": PRIMARY_HIT_KEY,
            "escalated_hit_key": ESCALATED_HIT_KEY,
            "strata_keys": list(STRATA_KEYS),
            "policy": (
                "dist_s1_foveac <= tau -> accept p2_foveac_hit_uni (3rd call "
                "saved); else escalate to p2_035_hit_uni (3rd call run)"
            ),
        },
        "stratification": _stratification_report(records, folds),
        "baseline": baseline,
        "full_data": {
            "sweep": sweep,
            "selection_argmax": sel_full_argmax,
            "selection_one_se": sel_full_one_se,
            "pareto_frontier": frontier,
            "note": (
                "Full-data selections are OPTIMISTICALLY BIASED (selected and "
                "evaluated on the same rows); use the CV out-of-fold numbers "
                "for honest estimates."
            ),
        },
        "cv": {"argmax": cv_argmax, "one_se": cv_one_se},
        "invariance_pooled_oof_equals_full_data": invariance_ok,
        "pareto_curve": pareto_curve,
        "error_metrics": {
            "at_full_data_argmax_tau": error_metrics_at(
                records, sel_full_argmax["tau"]
            ),
            "at_full_data_one_se_tau": error_metrics_at(
                records, sel_full_one_se["tau"]
            ),
            "note": (
                "OOF operating point is a per-fold mixture of taus "
                f"{oof_tau_argmax}; pooled OOF savings "
                f"{oof_savings_argmax:.6f}."
            ),
        },
        "latency": latency_estimate(records, oof_calls_argmax),
        "param_count": {
            "added_trainable_params": 0,
            "inference_time_scalars": 1,
            "note": (
                "GroundCascade gating adds zero model parameters; tau is one "
                "fixed inference-time threshold on dist_s1_foveac "
                "(norm-1000 px)."
            ),
        },
        "reference_crosscheck": reference_crosscheck(records, sweep, baseline),
    }
    return details


# ---------------------------------------------------------------------------
# metrics.json assembly (finalize step)
# ---------------------------------------------------------------------------

METRICS_TOP_LEVEL_KEYS = (
    "job_id",
    "subcat",
    "title",
    "test_exit",
    "tests_passed",
    "tests_failed",
    "key_metrics",
    "leakage_check",
    "notes",
)


def _cv_summary(cv: Mapping[str, Any]) -> dict[str, Any]:
    """Condense a run_cv result into a compact summary dict."""
    oof = cv["oof"]
    return {
        "rule": cv["rule"],
        "per_fold_tau": oof["per_fold_tau"],
        "per_fold_test_acc": oof["fold_accs"],
        "per_fold_test_savings": oof["fold_savings"],
        "oof_acc_pooled": oof["acc_pooled"],
        "oof_hits_pooled": oof["hits_pooled"],
        "oof_acc_fold_mean": oof["fold_acc_mean"],
        "oof_acc_fold_std_ddof1": oof["fold_acc_std_ddof1"],
        "oof_third_call_savings_pooled": oof["third_call_savings_pooled"],
        "oof_calls_per_sample_pooled": oof["calls_per_sample_pooled"],
        "tau_selection_counts": oof["tau_selection_counts"],
    }


def condense_key_metrics(details: Mapping[str, Any]) -> dict[str, Any]:
    """Build the ``key_metrics`` dict for metrics.json from full details."""
    cv_argmax = details["cv"]["argmax"]
    cv_one_se = details["cv"]["one_se"]
    return {
        "data": {
            "n_samples": details["data"]["n_samples"],
            "sha256": details["data"]["sha256"],
            "n_strata": details["stratification"]["n_strata"],
            "stratum_totals": details["stratification"]["stratum_totals"],
            "fold_sizes": details["stratification"]["fold_sizes"],
            "dist_s1_foveac_stats": details["data"]["dist_s1_foveac_stats"],
        },
        "protocol": details["protocol"],
        "baseline": details["baseline"],
        "full_data_selection_optimistic": {
            "argmax": {
                "tau": details["full_data"]["selection_argmax"]["tau"],
                "train_acc": details["full_data"]["selection_argmax"]["train_acc"],
                "agreed_frac": details["full_data"]["selection_argmax"][
                    "train_agreed_frac"
                ],
            },
            "one_se": {
                "tau": details["full_data"]["selection_one_se"]["tau"],
                "train_acc": details["full_data"]["selection_one_se"]["train_acc"],
                "agreed_frac": details["full_data"]["selection_one_se"][
                    "train_agreed_frac"
                ],
            },
            "note": details["full_data"]["note"],
        },
        "cv_argmax": _cv_summary(cv_argmax),
        "cv_one_se": _cv_summary(cv_one_se),
        "invariance_pooled_oof_equals_full_data": details[
            "invariance_pooled_oof_equals_full_data"
        ],
        "pareto_curve": details["pareto_curve"],
        "pareto_frontier": details["full_data"]["pareto_frontier"],
        "error_metrics": details["error_metrics"],
        "latency_est": details["latency"],
        "param_count": details["param_count"],
        "reference_crosscheck": details["reference_crosscheck"],
    }


def build_notes(details: Mapping[str, Any]) -> str:
    """One-paragraph headline summary for metrics.json ``notes``."""
    base = details["baseline"]
    cv = details["cv"]["argmax"]["oof"]
    cv1 = details["cv"]["one_se"]["oof"]
    full = details["full_data"]["selection_argmax"]
    return (
        f"Strict 5-fold stratified CV (seed {details['protocol']['seed']}) on "
        f"n={details['data']['n_samples']} ScreenSpot-Pro rows. Rigid 0.35x "
        f"baseline acc {base['rigid_035_acc']:.4f} "
        f"({base['rigid_035_hits']}/{base['n']}). Full-data argmax tau="
        f"{full['tau']} gives acc {full['train_acc']:.4f} at "
        f"{100 * full['train_agreed_frac']:.1f}% 3rd-call savings "
        f"(optimistic, same-data selection). Honest out-of-fold procedure: "
        f"argmax rule acc {cv['acc_pooled']:.4f} at "
        f"{100 * cv['third_call_savings_pooled']:.1f}% savings (per-fold "
        f"taus {cv['per_fold_tau']}); one-SE rule acc "
        f"{cv1['acc_pooled']:.4f} at "
        f"{100 * cv1['third_call_savings_pooled']:.1f}% savings (per-fold "
        f"taus {cv1['per_fold_tau']}). Implementation cross-checked against "
        f"the frozen v10 probe: "
        f"{'ALL MATCH' if details['reference_crosscheck']['all_match'] else 'MISMATCH'}. "
        f"See NOTES.md for the full Pareto curve and v12 recommendation."
    )


def cmd_run(args: argparse.Namespace) -> int:
    """Run the CV pipeline and write cv_details.json."""
    records = load_records(args.data)
    details = build_details(
        records, data_path=args.data, n_folds=args.folds, seed=args.seed
    )
    out_path = WORK_DIR / "cv_details.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(details, fh, indent=2)
        fh.write("\n")
    base = details["baseline"]
    cv = details["cv"]["argmax"]["oof"]
    cv1 = details["cv"]["one_se"]["oof"]
    full = details["full_data"]["selection_argmax"]
    print(f"[run] data: {args.data} (n={details['data']['n_samples']})")
    print(f"[run] baseline rigid 0.35x acc: {base['rigid_035_acc']:.6f} "
          f"({base['rigid_035_hits']}/{base['n']})")
    print(f"[run] full-data argmax tau={full['tau']} acc={full['train_acc']:.6f} "
          f"savings={100 * full['train_agreed_frac']:.2f}% (optimistic)")
    print(f"[run] CV argmax  OOF acc={cv['acc_pooled']:.6f} "
          f"savings={100 * cv['third_call_savings_pooled']:.2f}% "
          f"taus={cv['per_fold_tau']}")
    print(f"[run] CV one_se  OOF acc={cv1['acc_pooled']:.6f} "
          f"savings={100 * cv1['third_call_savings_pooled']:.2f}% "
          f"taus={cv1['per_fold_tau']}")
    print(f"[run] invariance pooled-OOF==full-data: "
          f"{details['invariance_pooled_oof_equals_full_data']}")
    print(f"[run] reference crosscheck all_match: "
          f"{details['reference_crosscheck']['all_match']}")
    print(f"[run] wrote {out_path}")
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    """Merge cv_details.json + test_report.json into final metrics.json."""
    details_path = WORK_DIR / "cv_details.json"
    report_path = WORK_DIR / "test_report.json"
    if not details_path.exists():
        print("[finalize] ERROR: cv_details.json missing; run `run` first",
              file=sys.stderr)
        return 1
    if not report_path.exists():
        print("[finalize] ERROR: test_report.json missing; run test_module.py",
              file=sys.stderr)
        return 1
    with open(details_path, "r", encoding="utf-8") as fh:
        details = json.load(fh)
    with open(report_path, "r", encoding="utf-8") as fh:
        report = json.load(fh)
    if int(report.get("exit", 1)) != 0 or int(report.get("failed", 1)) != 0:
        print(f"[finalize] ERROR: tests did not pass: {report}", file=sys.stderr)
        return 1
    metrics = {
        "job_id": JOB_ID,
        "subcat": SUBCAT,
        "title": TITLE,
        "test_exit": int(report["exit"]),
        "tests_passed": int(report["passed"]),
        "tests_failed": int(report["failed"]),
        "key_metrics": condense_key_metrics(details),
        "leakage_check": LEAKAGE_CHECK,
        "notes": build_notes(details),
    }
    if tuple(metrics.keys()) != METRICS_TOP_LEVEL_KEYS:
        print("[finalize] ERROR: internal key-order mismatch", file=sys.stderr)
        return 1
    out_path = WORK_DIR / "metrics.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
        fh.write("\n")
    print(f"[finalize] tests: exit={metrics['test_exit']} "
          f"passed={metrics['tests_passed']} failed={metrics['tests_failed']}")
    print(f"[finalize] wrote {out_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="run CV pipeline, write cv_details.json")
    p_run.add_argument("--data", default=DEFAULT_DATA_PATH)
    p_run.add_argument("--folds", type=int, default=N_FOLDS)
    p_run.add_argument("--seed", type=int, default=SEED)
    p_run.set_defaults(func=cmd_run)
    p_fin = sub.add_parser("finalize", help="write final metrics.json")
    p_fin.set_defaults(func=cmd_finalize)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
