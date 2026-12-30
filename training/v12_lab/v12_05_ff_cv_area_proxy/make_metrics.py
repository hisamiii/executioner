#!/usr/bin/env python3
"""Generate metrics.json for v12_05_ff_cv_area_proxy.

Runs the unit test suite, runs the full 5-fold CV experiment, and assembles
metrics.json with the exact required keys. Exit 0 on success.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
VENV_PYTHON = "./training/.venv/bin/python"


def run_tests() -> tuple[int, int, int]:
    """Run test_module.py, return (exit_code, tests_passed, tests_failed)."""
    result = subprocess.run(
        [VENV_PYTHON, str(WORK_DIR / "test_module.py")],
        capture_output=True,
        text=True,
        cwd=str(WORK_DIR),
        env={"HIP_VISIBLE_DEVICES": "", "NPUVK_DISABLE": "1", "PATH": "/usr/bin:/bin"},
    )
    output = result.stdout + result.stderr

    # Parse the TEST SUMMARY line: "TEST SUMMARY: X passed, Y failed (of Z total)"
    tests_passed = 0
    tests_failed = 0
    for line in output.splitlines():
        if line.startswith("TEST SUMMARY:"):
            # Format: "TEST SUMMARY: 39 passed, 0 failed (of 39 total)"
            parts = line.replace("TEST SUMMARY:", "").strip()
            # "39 passed, 0 failed (of 39 total)"
            passed_str = parts.split("passed")[0].strip()
            tests_passed = int(passed_str)
            failed_part = parts.split("passed,")[1].strip()
            failed_str = failed_part.split("failed")[0].strip()
            tests_failed = int(failed_str)
            break

    return result.returncode, tests_passed, tests_failed


def run_experiment() -> dict:
    """Run module.py and load experiment_result.json."""
    result = subprocess.run(
        [VENV_PYTHON, str(WORK_DIR / "module.py")],
        capture_output=True,
        text=True,
        cwd=str(WORK_DIR),
        env={"HIP_VISIBLE_DEVICES": "", "NPUVK_DISABLE": "1", "PATH": "/usr/bin:/bin"},
    )
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"module.py failed with exit code {result.returncode}")

    with open(WORK_DIR / "experiment_result.json") as f:
        return json.load(f)


def main() -> int:
    print("Running unit tests...")
    test_exit, tests_passed, tests_failed = run_tests()
    print(f"  exit={test_exit}, passed={tests_passed}, failed={tests_failed}")

    if test_exit != 0:
        print("ERROR: Tests failed. Aborting metrics.json generation.")
        return 1

    print("Running 5-fold CV experiment...")
    km = run_experiment()
    print(f"  CV hit rate: {km['cv_overall_hit_rate']:.4f}")

    # Assemble metrics.json with EXACT required keys.
    metrics = {
        "job_id": "v12_05_ff_cv_area_proxy",
        "subcat": "foveafocus_cv",
        "title": "5-fold CV resolution/entropy-quintile routing policy",
        "test_exit": int(test_exit),
        "tests_passed": int(tests_passed),
        "tests_failed": int(tests_failed),
        "key_metrics": km,
        "leakage_check": (
            "Zero GT leakage guaranteed by: (1) Feature extraction reads ONLY the 5 "
            "allowlisted zero-GT raw fields (orig_w, orig_h, s1_entropy_norm, "
            "dist_s1_foveac, fovea_num_clusters) -- verified by a TrackingDict test "
            "that records every accessed key and asserts the set equals the allowlist. "
            "(2) GT fields (area_px2, area_bucket, min_dim_px, is_tiny_lt25px, "
            "gt_center_in_crop_035) are never read during feature extraction, policy "
            "fitting, or inference -- verified by mutation tests: randomizing ALL GT "
            "fields leaves feature matrices, policy parameters, and CV out-of-fold "
            "predictions bit-identical. (3) Strict 5-fold CV: disjoint train/test "
            "indices asserted per fold; entropy-quintile boundaries and all policy "
            "thresholds (gate threshold, per-side dist tau, strategy assignments) are "
            "fit on the training fold only and applied frozen to the held-out fold. "
            "(4) GT fields appear ONLY in post-hoc evaluation breakdowns "
            "(evaluate_breakdown), called after the policy is frozen. "
            "(5) area_px2 is GT and is NEVER used as a runtime feature."
        ),
        "notes": (
            f"Two-level zero-GT routing policy (7 params) learned via strict 5-fold CV "
            f"on n=1,581 ScreenSpot-Pro samples. Level 1 gates on resolution "
            f"(log2(orig_w*orig_h) < {km['policy_gate_threshold_final']:.2f}); Level 2 "
            f"gates on cross-view agreement (dist_s1_foveac < tau per side). "
            f"CV hit rate {km['cv_overall_hit_rate']:.4f} vs always-rigid035 "
            f"{km['baseline_hit_rates']['always_rigid035']:.4f} "
            f"({km['delta_vs_always_rigid035_pp']:+.2f}pp) and GroundCascade tau=15 "
            f"{km['baseline_hit_rates']['ground_cascade_tau15']:.4f} "
            f"({km['delta_vs_ground_cascade_tau15_pp']:+.2f}pp). "
            f"Oracle ceiling {km['baseline_hit_rates']['oracle_any_hit']:.4f} "
            f"(gap {km['gap_to_oracle_pp']:.2f}pp). Key finding: rigid035 dominates "
            f"across nearly all zero-GT feature bins because v10 was trained on rigid "
            f"crops; fovea strategies only win in the narrow s1-foveac agreement "
            f"region (dist_s1_foveac < ~15px). Recommendation: bake foveated warps "
            f"into v12 training (fovea_warm_prob>0) so fovea strategies become "
            f"competitive beyond the agreement region. See NOTES.md for details."
        ),
    }

    out_path = WORK_DIR / "metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote {out_path}")

    # Verify exact keys.
    required = {"job_id", "subcat", "title", "test_exit", "tests_passed",
                "tests_failed", "key_metrics", "leakage_check", "notes"}
    actual = set(metrics.keys())
    assert actual == required, f"Key mismatch: missing={required-actual}, extra={actual-required}"
    print("Key verification: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
