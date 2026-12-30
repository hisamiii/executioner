#!/usr/bin/env python3
"""Deterministic unit tests for loao_cv.py (stdlib unittest, no pytest needed).

Run with:
    ./training/.venv/bin/python test_module.py

Writes test_report.json (test_exit / tests_passed / tests_failed + per-test
status) next to this script, prints a clear PASS/FAIL summary, and exits 0 only
when every test passes.  All tests are deterministic (no RNG) and fast (<10 s
on CPU): real-data tests share one cached load of the 1,581-row JSONL.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import loao_cv  # noqa: E402
from loao_cv import (  # noqa: E402
    ENTROPY_SPLIT,
    INFERENCE_SAFE_FIELDS,
    OUTCOME_FIELDS,
    Decision,
    Features,
    Outcome,
    Sample,
    aggregate,
    build_metrics_dict,
    decide_agreement_voting,
    decide_entropy_tau,
    decide_fixed_tau,
    evaluate_decisions,
    load_samples,
    run_loao,
    split_loao_folds,
    tune_agreement_voting,
    tune_entropy_tau,
    tune_fixed_tau,
    validate_against_spec,
)

DATA_PATH = loao_cv.DEFAULT_DATA_PATH


def make_features(
    d_fc: float,
    d_f1: float = 50.0,
    entropy: float = 0.3,
    d_r: float = 50.0,
    d_rfc: float = 50.0,
) -> Features:
    """Build a Features object with the given key distances (rest defaults)."""
    return Features(
        dist_s1_fovea1=d_f1,
        dist_s1_foveac=d_fc,
        dist_s1_rigid035=d_r,
        dist_rigid035_foveac=d_rfc,
        s1_entropy_norm=entropy,
        s1_peak_conf=0.5,
        s1_peak_margin_r1=0.1,
        fovea_num_clusters=1,
        fovea_reused_top1=False,
    )


def make_outcome(
    hit_s1: bool = False,
    hit_fovea1: bool = False,
    hit_foveac: bool = False,
    hit_rigid035: bool = False,
) -> Outcome:
    """Build an Outcome; hit variants get err 5.0, misses get err 100.0."""
    return Outcome(
        hit_s1=hit_s1,
        hit_fovea1=hit_fovea1,
        hit_foveac=hit_foveac,
        hit_rigid035=hit_rigid035,
        err_s1=5.0 if hit_s1 else 100.0,
        err_fovea1=5.0 if hit_fovea1 else 100.0,
        err_foveac=5.0 if hit_foveac else 100.0,
        err_rigid035=5.0 if hit_rigid035 else 100.0,
    )


def make_sample(idx: int, app: str, features: Features, outcome: Outcome) -> Sample:
    """Build a Sample from parts."""
    return Sample(idx=idx, application=app, features=features, outcome=outcome)


class TestRealData(unittest.TestCase):
    """Tests anchored to the real 1,581-row ScreenSpot-Pro per-sample JSONL."""

    samples: List[Sample] = []

    @classmethod
    def setUpClass(cls) -> None:
        cls.samples = load_samples(DATA_PATH)

    def test_load_real_data(self) -> None:
        """1,581 rows, 26 applications, all required fields present."""
        self.assertEqual(len(self.samples), 1581)
        apps = {s.application for s in self.samples}
        self.assertEqual(len(apps), 26)
        self.assertIn("solidworks", apps)
        self.assertIn("vscode", apps)
        idxs = [s.idx for s in self.samples]
        self.assertEqual(len(set(idxs)), len(idxs), "idx values must be unique")

    def test_spec_reproduction(self) -> None:
        """Full-data numbers reproduce V10_FORENSICS_AND_V11_SPEC.md exactly."""
        val = validate_against_spec(self.samples)
        self.assertTrue(val["all_match"], json.dumps(val, indent=2))
        self.assertEqual(val["fixed_tau_15"]["hits"], 619)
        self.assertEqual(val["fixed_tau_25"]["hits"], 613)
        self.assertEqual(val["fixed_tau_40"]["hits"], 606)
        self.assertAlmostEqual(val["fixed_tau_15"]["acc"], 0.391526, places=5)
        self.assertAlmostEqual(val["fixed_tau_15"]["calls_saved_frac"], 0.244782, places=5)
        self.assertEqual(val["s1_only"]["hits"], 223)
        self.assertEqual(val["fovea1_only"]["hits"], 563)
        self.assertEqual(val["foveac_only"]["hits"], 557)
        self.assertEqual(val["rigid035_only"]["hits"], 609)
        self.assertEqual(val["oracle_union_r_fc"]["hits"], 681)

    def test_inference_safe_allowlist(self) -> None:
        """No GT-derived field may appear in the policy-input allowlist."""
        banned_substrings = ("hit", "err", "gt", "prox", "nms", "r1_", "r3_", "r5_", "crop")
        for field_name in INFERENCE_SAFE_FIELDS:
            for bad in banned_substrings:
                self.assertNotIn(
                    bad,
                    field_name,
                    f"GT-derived substring {bad!r} in inference-safe field {field_name!r}",
                )
        # Outcome fields must be disjoint from inference-safe fields.
        self.assertTrue(set(INFERENCE_SAFE_FIELDS).isdisjoint(set(OUTCOME_FIELDS)))
        # Features dataclass exposes no hit/err attributes.
        f = make_features(d_fc=10.0)
        for attr in dir(f):
            self.assertNotIn("hit", attr)
            self.assertNotIn("err", attr)

    def test_decisions_invariant_to_outcomes(self) -> None:
        """Zero GT peeking: policy decisions depend only on Features, never Outcome."""
        f = make_features(d_fc=12.0, d_f1=30.0, entropy=0.2)
        outcome_a = make_outcome(hit_foveac=True)
        outcome_b = make_outcome(hit_rigid035=True, hit_s1=True)
        sa = make_sample(0, "app_a", f, outcome_a)
        sb = make_sample(1, "app_b", f, outcome_b)
        self.assertNotEqual(sa.outcome, sb.outcome)
        policies = [
            lambda feats: decide_fixed_tau(feats, 15.0),
            lambda feats: decide_fixed_tau(feats, 400.0),
            lambda feats: decide_entropy_tau(feats, 10.0, 60.0),
            lambda feats: decide_agreement_voting(feats, 25.0, 1),
            lambda feats: decide_agreement_voting(feats, 25.0, 2),
        ]
        for policy in policies:
            self.assertEqual(policy(sa.features), policy(sb.features))

    def test_loao_partition(self) -> None:
        """LOAO folds: strict partition, held-out app absent from its train fold."""
        folds = split_loao_folds(self.samples)
        self.assertEqual(len(folds), 26)
        tested_idx: List[int] = []
        for app, train, test in folds:
            self.assertTrue(test, f"empty test fold for {app}")
            self.assertTrue(train, f"empty train fold for {app}")
            train_apps = {s.application for s in train}
            self.assertNotIn(app, train_apps, f"{app} leaked into its own train fold")
            train_ids = {s.idx for s in train}
            test_ids = {s.idx for s in test}
            self.assertTrue(train_ids.isdisjoint(test_ids))
            self.assertTrue(all(s.application == app for s in test))
            tested_idx.extend(s.idx for s in test)
        self.assertEqual(sorted(tested_idx), sorted(s.idx for s in self.samples))

    def test_tuner_sees_only_train_fold(self) -> None:
        """Spy test: tuners never receive rows of the held-out application."""
        subset_apps = sorted({s.application for s in self.samples})[:4]
        subset = [s for s in self.samples if s.application in subset_apps]
        seen_per_call: List[set] = []

        originals = {
            "tune_fixed_tau": loao_cv.tune_fixed_tau,
            "tune_entropy_tau": loao_cv.tune_entropy_tau,
            "tune_agreement_voting": loao_cv.tune_agreement_voting,
        }

        def make_spy(fn):
            def spy(train, *args, **kwargs):
                seen_per_call.append({s.application for s in train})
                return fn(train, *args, **kwargs)

            return spy

        try:
            for name, fn in originals.items():
                setattr(loao_cv, name, make_spy(fn))
            cv = run_loao(subset)
        finally:
            for name, fn in originals.items():
                setattr(loao_cv, name, fn)

        self.assertEqual(len(cv["folds"]), 4)
        # 3 tuner calls per fold, in fold order.
        self.assertEqual(len(seen_per_call), 12)
        for fold_idx, fold in enumerate(cv["folds"]):
            held_out = fold["held_out_app"]
            for call_idx in range(3):
                apps_seen = seen_per_call[fold_idx * 3 + call_idx]
                self.assertNotIn(
                    held_out,
                    apps_seen,
                    f"tuner saw held-out app {held_out} in fold {fold_idx}",
                )

    def test_tuner_evaluator_consistency(self) -> None:
        """Tuner-reported train hits equal re-evaluation via decision functions."""
        app, train, _ = split_loao_folds(self.samples)[0]
        params, train_stats = tune_fixed_tau(train)
        re_stats = evaluate_decisions(
            train, lambda f: decide_fixed_tau(f, params["tau"])
        )
        self.assertEqual(train_stats["hits"], re_stats["hits"])

        params, train_stats = tune_entropy_tau(train)
        re_stats = evaluate_decisions(
            train,
            lambda f: decide_entropy_tau(f, params["tau_low"], params["tau_high"], params["e_split"]),
        )
        self.assertEqual(train_stats["hits"], re_stats["hits"])

        params, train_stats = tune_agreement_voting(train)
        re_stats = evaluate_decisions(
            train,
            lambda f: decide_agreement_voting(f, params["tau"], params["min_votes"]),
        )
        self.assertEqual(train_stats["hits"], re_stats["hits"])

    def test_determinism(self) -> None:
        """Two identical run_loao calls produce byte-identical JSON."""
        subset_apps = sorted({s.application for s in self.samples})[:4]
        subset = [s for s in self.samples if s.application in subset_apps]
        cv1 = run_loao(subset)
        cv2 = run_loao(subset)
        self.assertEqual(
            json.dumps(cv1, sort_keys=True),
            json.dumps(cv2, sort_keys=True),
        )


class TestSyntheticTuners(unittest.TestCase):
    """Synthetic datasets with known optima; tuners must recover them."""

    def test_fixed_tau_tuner_synthetic(self) -> None:
        """fc hits at d=10, rigid035 hits at d=30 -> best tau in [10, 30)."""
        rows = []
        for i in range(3):
            rows.append(
                make_sample(i, "app_x", make_features(d_fc=10.0), make_outcome(hit_foveac=True))
            )
        for i in range(3, 5):
            rows.append(
                make_sample(i, "app_x", make_features(d_fc=30.0), make_outcome(hit_rigid035=True))
            )
        params, stats = tune_fixed_tau(rows)
        self.assertEqual(stats["hits"], 5)
        self.assertAlmostEqual(stats["acc"], 1.0)
        # tau in {10, 15, 25} all give 5 hits and 3 saved; tie-break -> smallest tau.
        self.assertEqual(params["tau"], 10.0)

    def test_entropy_tuner_synthetic(self) -> None:
        """Low-entropy rows want small tau, high-entropy rows want large tau."""
        rows = [
            # low entropy (e=0.2): fc hits at d=10, rigid035 hits at d=30
            make_sample(0, "app_x", make_features(d_fc=10.0, entropy=0.2), make_outcome(hit_foveac=True)),
            make_sample(1, "app_x", make_features(d_fc=30.0, entropy=0.2), make_outcome(hit_rigid035=True)),
            # high entropy (e=0.8): fc hits at d=10 and d=30, rigid035 hits at d=80
            make_sample(2, "app_x", make_features(d_fc=10.0, entropy=0.8), make_outcome(hit_foveac=True)),
            make_sample(3, "app_x", make_features(d_fc=30.0, entropy=0.8), make_outcome(hit_foveac=True)),
            make_sample(4, "app_x", make_features(d_fc=80.0, entropy=0.8), make_outcome(hit_rigid035=True)),
        ]
        params, stats = tune_entropy_tau(rows)
        self.assertEqual(stats["hits"], 5)
        self.assertAlmostEqual(stats["acc"], 1.0)
        self.assertLess(params["tau_low"], params["tau_high"])
        self.assertIn(params["tau_low"], (10.0, 15.0, 25.0))
        self.assertIn(params["tau_high"], (40.0, 60.0))
        self.assertEqual(params["e_split"], ENTROPY_SPLIT)
        # Deterministic tie-break: ascending (tau_low, tau_high) among equal optima.
        self.assertEqual(params["tau_low"], 10.0)
        self.assertEqual(params["tau_high"], 40.0)

    def test_voting_tuner_synthetic(self) -> None:
        """Consensus->foveac, single-agreement->fovea1, none->rigid035; V=1 wins."""
        rows = []
        idx = 0
        for _ in range(2):  # both views agree with s1 -> foveac hits
            rows.append(
                make_sample(idx, "app_x", make_features(d_fc=10.0, d_f1=10.0), make_outcome(hit_foveac=True))
            )
            idx += 1
        for _ in range(2):  # only fovea1 agrees -> fovea1 hits
            rows.append(
                make_sample(idx, "app_x", make_features(d_fc=100.0, d_f1=10.0), make_outcome(hit_fovea1=True))
            )
            idx += 1
        for _ in range(2):  # no agreement -> rigid035 hits
            rows.append(
                make_sample(idx, "app_x", make_features(d_fc=100.0, d_f1=100.0), make_outcome(hit_rigid035=True))
            )
            idx += 1
        params, stats = tune_agreement_voting(rows)
        self.assertEqual(stats["hits"], 6)
        self.assertAlmostEqual(stats["acc"], 1.0)
        self.assertEqual(params["min_votes"], 1)
        self.assertEqual(params["tau"], 10.0)  # smallest tau in the optimal plateau

    def test_oracle_per_app_tau_synthetic(self) -> None:
        """Oracle diagnostic recovers each app's own best tau (GT-dependent ceiling)."""
        rows = [
            # app_a: fc hits at d=10, rigid035 hits at d=12 -> only tau=10 is optimal
            make_sample(0, "app_a", make_features(d_fc=10.0), make_outcome(hit_foveac=True)),
            make_sample(1, "app_a", make_features(d_fc=12.0), make_outcome(hit_rigid035=True)),
            # app_b: fc hits at d=10 and d=30, rigid035 hits at d=80 -> tau in [30, 80)
            make_sample(2, "app_b", make_features(d_fc=10.0), make_outcome(hit_foveac=True)),
            make_sample(3, "app_b", make_features(d_fc=30.0), make_outcome(hit_foveac=True)),
            make_sample(4, "app_b", make_features(d_fc=80.0), make_outcome(hit_rigid035=True)),
        ]
        diag = loao_cv.oracle_per_app_tau_diagnostic(rows, reference_tau=15.0)
        self.assertTrue(diag["gt_dependent"])
        self.assertEqual(diag["per_app"]["app_a"]["oracle_tau"], 10.0)
        self.assertAlmostEqual(diag["per_app"]["app_a"]["gain"], 0.5)
        self.assertEqual(diag["per_app"]["app_b"]["oracle_tau"], 40.0)
        self.assertGreater(diag["macro_mean_gain"], 0.0)
        self.assertGreaterEqual(diag["macro_oracle_acc"], diag["macro_reference_acc"])
        self.assertEqual(sum(diag["oracle_tau_distribution"].values()), 2)


class TestEdgeCases(unittest.TestCase):
    """Boundary behaviour of decisions, evaluation, and loading."""

    def test_empty_evaluation(self) -> None:
        stats = evaluate_decisions([], lambda f: decide_fixed_tau(f, 15.0))
        self.assertEqual(stats["n"], 0)
        self.assertEqual(stats["acc"], 0.0)
        self.assertEqual(stats["calls_saved_frac"], 0.0)
        self.assertEqual(stats["mean_calls"], 0.0)

    def test_extreme_taus(self) -> None:
        f = make_features(d_fc=10.0)
        # tau=0: min real distance is > 0, so always escalate.
        d = decide_fixed_tau(f, 0.0)
        self.assertEqual((d.accepted, d.escalated, d.calls_made), ("rigid035", True, 3))
        # huge tau: always accept foveac, never escalate.
        d = decide_fixed_tau(f, 1e9)
        self.assertEqual((d.accepted, d.escalated, d.calls_made), ("foveac", False, 2))
        # entropy gate delegates to the per-sample tau.
        f_low = make_features(d_fc=10.0, entropy=0.1)
        f_high = make_features(d_fc=10.0, entropy=0.9)
        self.assertEqual(
            decide_entropy_tau(f_low, 5.0, 50.0).accepted, "rigid035"
        )
        self.assertEqual(
            decide_entropy_tau(f_high, 5.0, 50.0).accepted, "foveac"
        )

    def test_voting_edges(self) -> None:
        f_both = make_features(d_fc=10.0, d_f1=10.0)
        f_fc_only = make_features(d_fc=10.0, d_f1=100.0)
        f_f1_only = make_features(d_fc=100.0, d_f1=10.0)
        f_none = make_features(d_fc=100.0, d_f1=100.0)
        # min_votes=1: any agreement accepts the agreeing view.
        self.assertEqual(decide_agreement_voting(f_both, 25.0, 1).accepted, "foveac")
        self.assertEqual(decide_agreement_voting(f_fc_only, 25.0, 1).accepted, "foveac")
        self.assertEqual(decide_agreement_voting(f_f1_only, 25.0, 1).accepted, "fovea1")
        d = decide_agreement_voting(f_none, 25.0, 1)
        self.assertEqual((d.accepted, d.escalated, d.calls_made), ("rigid035", True, 4))
        # min_votes=2: consensus required.
        self.assertEqual(decide_agreement_voting(f_both, 25.0, 2).accepted, "foveac")
        self.assertEqual(decide_agreement_voting(f_fc_only, 25.0, 2).accepted, "rigid035")
        self.assertEqual(decide_agreement_voting(f_f1_only, 25.0, 2).accepted, "rigid035")

    def test_outcome_invalid_variant(self) -> None:
        o = make_outcome(hit_foveac=True)
        with self.assertRaises(ValueError):
            o.hit("not_a_variant")
        with self.assertRaises(ValueError):
            o.err("not_a_variant")

    def test_load_rejects_missing_fields(self) -> None:
        bad_row = {"idx": 0, "application": "app_x"}  # missing everything else
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", dir=SCRIPT_DIR, delete=False
        ) as fh:
            fh.write(json.dumps(bad_row) + "\n")
            tmp_path = Path(fh.name)
        try:
            with self.assertRaises(ValueError):
                load_samples(tmp_path)
        finally:
            tmp_path.unlink()


class TestAggregationAndMetrics(unittest.TestCase):
    """Aggregate output shape and exact metrics.json top-level keys."""

    @classmethod
    def setUpClass(cls) -> None:
        samples = load_samples(DATA_PATH)
        subset_apps = sorted({s.application for s in samples})[:4]
        cls.subset = [s for s in samples if s.application in subset_apps]
        cls.cv = run_loao(cls.subset)
        cls.agg = aggregate(cls.cv)

    def test_aggregate_shape(self) -> None:
        agg = self.agg
        self.assertEqual(agg["n_folds"], 4)
        for name in ("fixed_tau", "entropy_tau", "agreement_voting"):
            s = agg["strategies"][name]
            for key in (
                "macro_test_acc_mean",
                "macro_test_acc_std",
                "macro_test_acc_min",
                "macro_test_acc_max",
                "micro_test_acc",
                "worst_app",
                "best_app",
                "mean_train_acc",
                "generalization_gap_mean",
                "mean_calls_saved_frac",
                "mean_calls_pass_units",
                "latency_est_ms_p50",
                "mean_accepted_err_norm1000",
                "param_selection_counts",
                "worst_case_apps_top5",
            ):
                self.assertIn(key, s, f"{name} missing {key}")
            self.assertEqual(len(s["worst_case_apps_top5"]), 4)
            self.assertEqual(len(s["per_fold_test_acc"]), 4)
        for bname in (
            "s1_only",
            "fovea1_only",
            "foveac_only",
            "rigid035_only",
            "fixed_tau_15",
            "fixed_tau_25",
            "fixed_tau_40",
            "oracle_union_r_fc",
        ):
            self.assertIn(bname, agg["baselines"])

    def test_metrics_dict_exact_keys(self) -> None:
        spec_val = validate_against_spec(self.subset)
        oracle_diag = loao_cv.oracle_per_app_tau_diagnostic(self.subset)
        test_report = {"test_exit": 0, "tests_passed": 99, "tests_failed": 0}
        metrics = build_metrics_dict(
            self.cv, self.agg, spec_val, test_report, "notes", oracle_diagnostic=oracle_diag
        )
        self.assertEqual(
            set(metrics.keys()),
            {
                "job_id",
                "subcat",
                "title",
                "test_exit",
                "tests_passed",
                "tests_failed",
                "key_metrics",
                "leakage_check",
                "notes",
            },
        )
        self.assertEqual(metrics["job_id"], "v12_06_ff_cv_loao_app")
        self.assertEqual(metrics["subcat"], "foveafocus_cv")
        self.assertEqual(metrics["test_exit"], 0)
        self.assertEqual(metrics["tests_passed"], 99)
        self.assertEqual(metrics["tests_failed"], 0)
        km = metrics["key_metrics"]
        for key in (
            "n_samples",
            "n_applications",
            "n_folds",
            "param_count",
            "latency_model",
            "validation_spec_reproduction",
            "strategies",
            "baselines",
            "variance_across_apps",
            "worst_case_unseen_apps",
            "oracle_per_app_tau_diagnostic",
        ):
            self.assertIn(key, km, f"key_metrics missing {key}")
        self.assertEqual(km["param_count"]["learned_parameters"], 0)
        self.assertIsInstance(metrics["leakage_check"], str)
        self.assertGreater(len(metrics["leakage_check"]), 100)

    def test_oracle_diagnostic_real_data_sanity(self) -> None:
        """On real data the per-app oracle can never be worse than the reference."""
        diag = loao_cv.oracle_per_app_tau_diagnostic(self.subset)
        self.assertTrue(diag["gt_dependent"])
        self.assertGreaterEqual(diag["macro_oracle_acc"], diag["macro_reference_acc"])
        self.assertGreaterEqual(diag["micro_oracle_acc"], diag["micro_reference_acc"])
        self.assertEqual(sum(diag["oracle_tau_distribution"].values()), 4)
        self.assertEqual(len(diag["per_app"]), 4)


def main() -> int:
    """Run the suite, write test_report.json, print a PASS/FAIL summary."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    test_ids = _iter_test_ids(suite)
    runner = unittest.TextTestRunner(verbosity=2)
    start = time.perf_counter()
    result = runner.run(suite)
    duration = time.perf_counter() - start

    tests_run = result.testsRun
    failed = len(result.failures) + len(result.errors)
    passed = tests_run - failed
    test_exit = 0 if result.wasSuccessful() else 1

    per_test: List[Dict[str, Any]] = []
    failed_ids = {case.id() for case, _ in result.failures + result.errors}
    for case_id in test_ids:
        per_test.append(
            {
                "test": case_id,
                "status": "FAIL" if case_id in failed_ids else "PASS",
            }
        )

    report = {
        "test_exit": test_exit,
        "tests_passed": passed,
        "tests_failed": failed,
        "tests_run": tests_run,
        "duration_s": round(duration, 3),
        "tests": per_test,
        "failure_details": [
            {"test": case.id(), "traceback": tb} for case, tb in result.failures + result.errors
        ],
    }
    report_path = SCRIPT_DIR / "test_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print("")
    print("=" * 68)
    if test_exit == 0:
        print(f"PASS: {passed}/{tests_run} tests passed, {failed} failed ({duration:.2f}s)")
    else:
        print(f"FAIL: {passed}/{tests_run} tests passed, {failed} failed ({duration:.2f}s)")
    print(f"report written to {report_path}")
    print("=" * 68)
    return test_exit


def _iter_test_ids(suite: unittest.TestSuite) -> List[str]:
    """Flatten a test suite into test ids in deterministic order."""
    ids: List[str] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            ids.extend(_iter_test_ids(item))
        else:
            ids.append(item.id())
    return ids


if __name__ == "__main__":
    raise SystemExit(main())
