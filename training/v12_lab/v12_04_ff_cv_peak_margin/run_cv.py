#!/usr/bin/env python3
"""Driver: strict 5-fold CV of the 2-stage zero-GT confidence router (v12_04).

Runs test_module.py (subprocess, same interpreter), loads the read-only
v10_grpo FoveaFocus per-sample JSONL (1,581 real ScreenSpot-Pro rows), runs the
strict 5-fold out-of-fold CV over a lambda grid with the production CV_GRID,
computes baselines, random-gate counterfactuals and skip opportunity-cost
diagnostics, and writes:

  * metrics.json       — required deliverable (validated against the schema)
  * cv_curve_oof.json  — supporting artifact: full OOF curve + per-fold configs

Usage:
    ./training/.venv/bin/python run_cv.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ff_router as R  # noqa: E402

# Dense lambda sweep around the accuracy/call tradeoff region (marginal rates
# on this data are ~0.15-0.30 acc per call), plus endpoints.
LAMBDAS = [0.0, 0.08, 0.12, 0.14, 0.16, 0.18, 0.19, 0.20, 0.21, 0.22,
           0.24, 0.26, 0.30, 0.50, 1.00, 5.00]
ACC_TOLERANCE = 0.005  # recommendation rule: max OOF acc minus 0.5pp
CALL_BUDGETS = (1.95, 1.90)  # reference operating-point budgets (calls/sample)


def run_tests() -> tuple[int, int, int]:
    """Run test_module.py in a subprocess; return (exit_code, passed, failed)."""
    proc = subprocess.run(
        [sys.executable, str(HERE / "test_module.py")],
        cwd=str(HERE), capture_output=True, text=True, timeout=300,
    )
    out = proc.stdout + proc.stderr
    m = re.search(r"TESTSUMMARY (\{.*?\})", out)
    if m:
        summary = json.loads(m.group(1))
        return proc.returncode, int(summary["passed"]), int(summary["failed"])
    return proc.returncode, 0, 1


def _point_row(p: R.CVPoint, n: int) -> dict[str, Any]:
    skip_frac = p.action_counts["skip"] / n
    return {
        "lam": p.lam,
        "accuracy": round(p.accuracy, 6),
        "calls_per_sample": round(p.calls_per_sample, 6),
        "est_ms_per_sample": round(p.calls_per_sample * R.MS_PER_FORWARD, 3),
        "accuracy_fold_std": round(p.accuracy_fold_std, 6),
        "per_fold_accuracy": [round(v, 6) for v in p.per_fold_accuracy],
        "skip_fraction": round(skip_frac, 6),
        "foveac_fraction": round(p.action_counts["foveac"] / n, 6),
        "rigid035_fraction": round(p.action_counts["rigid035"] / n, 6),
        "both_fraction": round(p.action_counts["both"] / n, 6),
        "action_counts": dict(p.action_counts),
        "train_accuracy_mean": round(p.train_accuracy_mean, 6),
    }


def _pick_max_acc(curve: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Highest-OOF-accuracy point (ties -> lower calls)."""
    if not curve:
        return None
    best = max(curve, key=lambda c: (c["accuracy"], -c["calls_per_sample"]))
    return dict(best)


def _pick_within_tolerance(curve: list[dict[str, Any]], tol: float) -> dict[str, Any] | None:
    """Recommendation rule: among points within `tol` accuracy of the best OOF
    accuracy, pick the lowest call count (ties -> higher accuracy)."""
    best = _pick_max_acc(curve)
    if best is None:
        return None
    thresh = best["accuracy"] - tol
    cands = [c for c in curve if c["accuracy"] >= thresh - 1e-12]
    pick = min(cands, key=lambda c: (c["calls_per_sample"], -c["accuracy"]))
    return dict(pick)


def _pick_budget(curve: list[dict[str, Any]], budget: float) -> dict[str, Any] | None:
    """Highest-accuracy point with calls_per_sample <= budget (ties -> lower calls)."""
    cands = [c for c in curve if c["calls_per_sample"] <= budget + 1e-12]
    if not cands:
        return None
    best = max(cands, key=lambda c: (c["accuracy"], -c["calls_per_sample"]))
    return dict(best)


def _dedupe_frontier(curve: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse curve rows with identical (calls, accuracy, action_counts)."""
    seen: set[tuple] = set()
    out: list[dict[str, Any]] = []
    for c in sorted(curve, key=lambda c: (c["calls_per_sample"], -c["accuracy"])):
        key = (c["calls_per_sample"], c["accuracy"],
               tuple(sorted(c["action_counts"].items())))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def main() -> int:
    test_exit, tests_passed, tests_failed = run_tests()
    print(f"[run_cv] tests: exit={test_exit} passed={tests_passed} failed={tests_failed}")

    samples = R.load_samples(R.DEFAULT_DATA_PATH)
    n = len(samples)
    print(f"[run_cv] loaded {n} samples from {R.DEFAULT_DATA_PATH}")

    print(f"[run_cv] running strict {R.DEFAULT_N_FOLDS}-fold CV over {len(LAMBDAS)} lambdas "
          f"(CV_GRID={R.CV_GRID.size()} configs/fit) ...")
    cv = R.five_fold_cv(samples, LAMBDAS, n_folds=R.DEFAULT_N_FOLDS,
                        seed=R.DEFAULT_SEED, grid=R.CV_GRID)

    baselines = R.compute_baselines(samples)
    curve = [_point_row(p, n) for p in cv.points]
    curve_sorted = sorted(curve, key=lambda c: (c["calls_per_sample"], -c["accuracy"]))
    frontier = _dedupe_frontier(curve)

    # --- Operating points (deterministic rules) -----------------------------
    max_acc = _pick_max_acc(curve_sorted)
    recommended = _pick_within_tolerance(curve_sorted, ACC_TOLERANCE)
    budget_points = {f"best_calls_le_{b:.2f}": _pick_budget(curve_sorted, b)
                     for b in CALL_BUDGETS}

    # --- Per-lambda OOF diagnostics from pooled out-of-fold actions ----------
    s1_hit = np.array([bool(s["s1_hit_unified"]) for s in samples])
    r_hit = np.array([bool(s["p2_035_hit_uni"]) for s in samples])
    f_hit = np.array([bool(s["p2_foveac_hit_uni"]) for s in samples])
    skip_code = 0  # Action.SKIP code in oof_actions
    diag_per_lam: list[dict[str, Any]] = []
    for li, lam in enumerate(cv.lambdas):
        acts = cv.oof_actions[li]
        skipped = acts == skip_code
        n_sk = int(skipped.sum())
        d: dict[str, Any] = {"lam": lam, "oof_skip_fraction": round(n_sk / n, 6)}
        if n_sk > 0:
            d["skipped_s1_accuracy"] = round(float(s1_hit[skipped].mean()), 6)
            d["skipped_rigid035_accuracy"] = round(float(r_hit[skipped].mean()), 6)
            d["skipped_foveac_accuracy"] = round(float(f_hit[skipped].mean()), 6)
            # Opportunity cost of skipping = pass-2 accuracy given up per skipped sample.
            d["skip_opportunity_cost_pp"] = round(
                100.0 * float((r_hit[skipped] & ~s1_hit[skipped]).sum()) / n_sk
                - 100.0 * float((~r_hit[skipped] & s1_hit[skipped]).sum()) / n_sk, 3)
            d["s1_precision_lift_pp"] = round(
                100.0 * (float(s1_hit[skipped].mean()) - float(s1_hit.mean())), 3)
        if n_sk < n:
            ns = ~skipped
            d["nonskipped_s1_accuracy"] = round(float(s1_hit[ns].mean()), 6)
            d["nonskipped_rigid035_accuracy"] = round(float(r_hit[ns].mean()), 6)
        diag_per_lam.append(d)
    pop_cost_pp = round(100.0 * float((r_hit & ~s1_hit).sum()) / n
                        - 100.0 * float((~r_hit & s1_hit).sum()) / n, 3)

    # --- Random-gate counterfactual at matched skip fractions ----------------
    # Reference policy: never-skip config whose non-skipped branch is always
    # rigid035 (the dominant branch on this data; OOF foveac/both fractions are
    # ~0 at every lambda, so this matches the routed policy closely).
    rigid_rest_cfg = R.RouterConfig()
    counterfactuals: list[dict[str, Any]] = []
    for c in curve_sorted:
        f = c["skip_fraction"]
        if f <= 0.0:
            continue
        rb = R.random_gate_baseline(samples, rigid_rest_cfg, f, n_draws=25, seed=R.DEFAULT_SEED)
        counterfactuals.append({
            "lam": c["lam"],
            "skip_fraction": f,
            "oof_accuracy": c["accuracy"],
            "random_gate_mean_accuracy": rb["mean_accuracy"],
            "random_gate_std_accuracy": rb["std_accuracy"],
            "signal_gate_minus_random_pp": round(100.0 * (c["accuracy"] - rb["mean_accuracy"]), 3),
            "calls_per_sample": c["calls_per_sample"],
        })

    # --- Deployment reference: fit on FULL data at the recommended lambda ----
    rec_lam = float(recommended["lam"]) if recommended else 0.0
    full_fit = R.fit_config(samples, rec_lam, grid=R.CV_GRID)
    full_ev = R.evaluate_config(samples, full_fit.config)

    # --- Assemble metrics.json ------------------------------------------------
    key_metrics: dict[str, Any] = {
        "n_samples": n,
        "n_folds": cv.n_folds,
        "cv_seed": cv.seed,
        "lambda_grid": cv.lambdas,
        "grid_configs_per_fit": R.CV_GRID.size(),
        "router_param_count": R.RouterConfig().param_count,
        "ms_per_forward_assumed": R.MS_PER_FORWARD,
        "latency_model": "est_ms_per_sample = calls_per_sample * ms_per_forward_assumed",
        "baselines": baselines,
        "oof_curve": curve_sorted,
        "oof_frontier_deduplicated": frontier,
        "operating_points": {
            "max_accuracy": max_acc,
            **budget_points,
            "recommended": recommended,
            "selection_rule": (
                "recommended = lowest-calls OOF point within "
                f"{ACC_TOLERANCE} ({ACC_TOLERANCE*100:.1f}pp) of the max OOF accuracy "
                "(ties -> higher accuracy); max_accuracy = highest OOF accuracy "
                "(ties -> lower calls); best_calls_le_* = highest OOF accuracy under "
                "the stated calls/sample budget"
            ),
            "accuracy_tolerance": ACC_TOLERANCE,
        },
        "skip_gate_diagnostics_per_lambda": diag_per_lam,
        "population_skip_opportunity_cost_pp": pop_cost_pp,
        "random_gate_counterfactuals": counterfactuals,
        "deployment_config_full_data_fit": {
            "note": "fit on ALL 1581 samples at the recommended lambda; its accuracy/calls "
                    "are TRAIN-set (in-sample) numbers, not OOF — use oof_curve for honest estimates",
            "lam": rec_lam,
            "config": full_fit.config.to_dict(),
            "train_accuracy": round(full_fit.train_accuracy, 6),
            "train_calls_per_sample": round(full_fit.train_calls_per_sample, 6),
            "train_eval": full_ev.to_dict(),
        },
    }

    leakage_check = (
        "Zero-GT routing: route_action() consumes only a PeakSignals object built from "
        "s1_peak_conf / s1_peak_margin_r1 / s1_entropy_norm (PeakSignals.from_row reads no "
        "other field); the BOTH arbitrator uses only prediction-vs-prediction distances "
        "(dist_s1_rigid035, dist_s1_foveac). GT hit flags (s1_hit_unified, p2_035_hit_uni, "
        "p2_foveac_hit_uni) are read exclusively by the offline scorer and by fit_config on "
        "TRAINING folds. Strict CV: deterministic seeded folds (seed=20261222, fold = "
        "position % 5 after rng.permutation); for each fold k and lambda, thresholds are "
        "grid-fit on the other 4 folds only, then applied to fold k; each sample is scored "
        "exactly once out-of-fold and OOF decisions are pooled per lambda. Unit tests "
        "verify: (1) fixed-config decisions/calls are bit-identical when all GT flags are "
        "flipped; (2) the config routing fold k is invariant to fold k's GT; (3) fold "
        "assignment is deterministic, disjoint, and covering. No sample's GT influences "
        "its own routing thresholds; no train/test leakage."
    )

    notes = (
        "2-stage zero-GT cascade router on 1,581 real ScreenSpot-Pro rows (v10_grpo "
        "FoveaFocus probe). Stage 1 skips Pass-2 when all three Pass-1 signals are "
        "ultra-confident (peak_conf >= t_c AND peak_margin_r1 >= t_m AND entropy_norm <= "
        "t_e); Stage 2 routes the rest to foveac / rigid035 / both(3 calls, closer-to-s1 "
        "arbitration). Thresholds (6 params) are fit per fold by grid search maximizing "
        "accuracy - lambda * E[calls]; E[calls] = 1 + P(not skip) + P(both). Headline "
        "findings (see NOTES.md): with the weak v10 Pass-1 (14.11%), the OOF frontier has "
        "only ~3 vertices — never-skip (2.0 calls, 38.52%), one gate point (~1.95 calls, "
        "~37.6%), skip-all (1.0 call, 14.11%) — because pass-2 uplift is positively "
        "correlated with pass-1 confidence, so most gate regions are dominated by random "
        "skipping; rigid035 dominates foveac in nearly every signal bin (OOF foveac/both "
        "fractions ~0 at every lambda); BOTH arbitration (37.63%) trails always-rigid035 "
        "(38.52%). The gate is informative (OOF-skipped samples show +35pp s1-accuracy "
        "lift) but skipping costs the most exactly where it triggers. Framework is "
        "checkpoint-agnostic — refit thresholds on v11/v12 probe data where Pass-1 is "
        "targeted at 35-45%."
    )

    metrics: dict[str, Any] = {
        "job_id": R.JOB_ID,
        "subcat": "foveafocus_cv",
        "title": "5-fold CV peak confidence & margin cascade router",
        "test_exit": int(test_exit),
        "tests_passed": int(tests_passed),
        "tests_failed": int(tests_failed),
        "key_metrics": key_metrics,
        "leakage_check": leakage_check,
        "notes": notes,
    }
    errors = R.validate_metrics_dict(metrics)
    if errors:
        print(f"[run_cv] METRICS SCHEMA ERRORS: {errors}")
        return 2

    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    # Supporting artifact: full OOF curve with per-fold fitted configs.
    cv_artifact = {
        "job_id": R.JOB_ID,
        "n_samples": n,
        "n_folds": cv.n_folds,
        "seed": cv.seed,
        "lambdas": cv.lambdas,
        "grid_configs_per_fit": R.CV_GRID.size(),
        "curve": [
            {**p.to_dict(), "est_ms_per_sample": round(p.calls_per_sample * R.MS_PER_FORWARD, 3)}
            for p in sorted(cv.points, key=lambda p: (p.calls_per_sample, -p.accuracy))
        ],
    }
    (HERE / "cv_curve_oof.json").write_text(json.dumps(cv_artifact, indent=2) + "\n", encoding="utf-8")

    # --- Console summary -------------------------------------------------------
    print("\n[run_cv] OOF frontier (deduplicated, sorted by calls/sample):")
    print(f"  {'lam':>6} {'calls':>6} {'acc':>7} {'fold_std':>8} {'skip%':>6} {'fovC%':>6} {'both%':>6} {'est_ms':>7}")
    for c in frontier:
        print(f"  {c['lam']:>6} {c['calls_per_sample']:>6.3f} {c['accuracy']:>7.4f} "
              f"{c['accuracy_fold_std']:>8.4f} {100*c['skip_fraction']:>5.1f} "
              f"{100*c['foveac_fraction']:>5.1f} {100*c['both_fraction']:>5.1f} "
              f"{c['est_ms_per_sample']:>7.2f}")
    print("\n[run_cv] baselines:")
    for k, v in baselines.items():
        if isinstance(v, dict) and "accuracy" in v:
            print(f"  {k:>45}: acc={v['accuracy']:.4f} calls={v['calls_per_sample']:.1f} "
                  f"est_ms={v['est_ms_per_sample']:.2f}")
    print("\n[run_cv] skip-gate diagnostics (per lambda, OOF):")
    for d in diag_per_lam:
        if d.get("oof_skip_fraction", 0) > 0:
            print(f"  lam={d['lam']:>5}: skip={100*d['oof_skip_fraction']:5.1f}% "
                  f"skipped_s1={d.get('skipped_s1_accuracy')} "
                  f"skipped_r035={d.get('skipped_rigid035_accuracy')} "
                  f"opp_cost={d.get('skip_opportunity_cost_pp')}pp "
                  f"(population {pop_cost_pp}pp) lift={d.get('s1_precision_lift_pp')}pp")
    print(f"\n[run_cv] recommended operating point: {json.dumps(recommended)}")
    print(f"[run_cv] deployment config (full-data fit, lam={rec_lam}): "
          f"{json.dumps(full_fit.config.to_dict())}")
    print("[run_cv] wrote metrics.json and cv_curve_oof.json")
    return 0 if test_exit == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
