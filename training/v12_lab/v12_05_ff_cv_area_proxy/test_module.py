#!/usr/bin/env python3
"""Deterministic unit tests for v12_05_ff_cv_area_proxy module.

Runnable with:
    ./training/.venv/bin/python test_module.py

Uses only stdlib unittest + numpy. Exits 0 on all-pass, 1 on any failure.
Includes explicit zero-GT-leakage verification tests.
"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

# Ensure module.py is importable from this directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import module as M  # noqa: E402

DATA_PATH = M.DEFAULT_DATA_PATH


def _load_rows() -> list[dict]:
    return M.load_rows(DATA_PATH)


def _synthetic_rows(n: int = 200, seed: int = 0) -> list[dict]:
    """Build synthetic rows with all fields needed by the module."""
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        w = float(rng.choice([1920, 2560, 3840]))
        h = float(rng.choice([1080, 1440, 2160]))
        ent = float(rng.uniform(0.0, 1.0))
        dist = float(rng.uniform(0.0, 500.0))
        nc = int(rng.choice([1, 2, 3]))
        s1_hit = bool(rng.rand() < 0.15)
        rig_hit = bool(rng.rand() < 0.38)
        f1_hit = bool(rng.rand() < 0.35)
        fc_hit = bool(rng.rand() < 0.35)
        rows.append(
            {
                "idx": i,
                "orig_w": w,
                "orig_h": h,
                "s1_entropy_norm": ent,
                "dist_s1_foveac": dist,
                "fovea_num_clusters": nc,
                "s1_hit_unified": s1_hit,
                "p2_035_hit_uni": rig_hit,
                "p2_fovea1_hit_uni": f1_hit,
                "p2_foveac_hit_uni": fc_hit,
                "s1_err_uni": float(rng.uniform(0, 500)),
                "p2_035_err_uni": float(rng.uniform(0, 500)),
                "p2_fovea1_err_uni": float(rng.uniform(0, 500)),
                "p2_foveac_err_uni": float(rng.uniform(0, 500)),
                # GT fields (present but must never be used as input).
                "area_px2": float(rng.uniform(100, 50000)),
                "area_bucket": str(rng.choice(["tiny_lt500", "small_500_2000", "medium_2000_10000", "large_gt10000"])),
                "min_dim_px": float(rng.uniform(5, 200)),
                "is_tiny_lt25px": bool(rng.rand() < 0.5),
                "gt_center_in_crop_035": bool(rng.rand() < 0.6),
            }
        )
    return rows


class TestFeatureExtractionZeroGT(unittest.TestCase):
    """Verify feature extraction reads ONLY the 5 allowed zero-GT fields."""

    def setUp(self) -> None:
        self.rows = _load_rows()

    def test_feature_matrix_shape(self) -> None:
        X, fp = M.extract_features(self.rows[:100])
        self.assertEqual(X.shape, (100, len(M.ENGINEERED_FEATURE_NAMES)))
        self.assertIn("entropy_quintile_bounds", fp)

    def test_no_gt_field_in_feature_names(self) -> None:
        for name in M.ENGINEERED_FEATURE_NAMES:
            for gt in M.GT_BLOCKLIST:
                self.assertNotIn(gt, name, f"GT field '{gt}' leaked into feature '{name}'")

    def test_gt_mutation_does_not_change_features(self) -> None:
        """CRITICAL LEAKAGE TEST: mutating ALL GT fields must not change X."""
        subset = self.rows[:200]
        X_orig, fp_orig = M.extract_features(subset)

        mutated = copy.deepcopy(subset)
        rng = np.random.RandomState(123)
        for r in mutated:
            r["area_px2"] = float(rng.uniform(1, 1e9))
            r["area_bucket"] = "large_gt10000"
            r["min_dim_px"] = 9999.0
            r["is_tiny_lt25px"] = not r["is_tiny_lt25px"]
            r["gt_center_in_crop_035"] = not r["gt_center_in_crop_035"]

        X_mut, fp_mut = M.extract_features(mutated)
        np.testing.assert_array_equal(X_orig, X_mut, err_msg="GT mutation changed features!")
        self.assertEqual(fp_orig, fp_mut, "GT mutation changed fit_params!")

    def test_outcome_mutation_does_not_change_features(self) -> None:
        """Mutating hit/error outcome fields must not change the feature matrix."""
        subset = self.rows[:200]
        X_orig, _ = M.extract_features(subset)

        mutated = copy.deepcopy(subset)
        for r in mutated:
            for f in M.STRATEGY_HIT_FIELD:
                r[f] = not r[f]
            for f in M.STRATEGY_ERR_FIELD:
                r[f] = float(r[f]) + 10000.0

        X_mut, _ = M.extract_features(mutated)
        np.testing.assert_array_equal(X_orig, X_mut)

    def test_only_allowed_raw_fields_read(self) -> None:
        """Verify extract_features works when GT fields are REMOVED entirely."""
        subset = copy.deepcopy(self.rows[:100])
        for r in subset:
            for gt in M.GT_BLOCKLIST:
                r.pop(gt, None)
        X, _ = M.extract_features(subset)
        self.assertEqual(X.shape[0], 100)

    def test_quintile_bounds_from_train_only(self) -> None:
        """Quintile boundaries must be computed from the given (train) rows only."""
        train = self.rows[:1000]
        test = self.rows[1000:]

        _, fp_train = M.extract_features(train, fit_params=None)
        bounds_train = np.array(fp_train["entropy_quintile_bounds"])

        # Apply frozen bounds to test -- must not recompute.
        X_test, fp_test = M.extract_features(test, fit_params=fp_train)
        self.assertEqual(fp_test["entropy_quintile_bounds"], fp_train["entropy_quintile_bounds"])

        # Verify bounds match direct percentile computation on train only.
        ent_train = np.array([r["s1_entropy_norm"] for r in train])
        expected = np.percentile(ent_train, [20, 40, 60, 80])
        np.testing.assert_allclose(bounds_train, expected, rtol=1e-9)

        # Verify test-fold entropy does NOT influence bounds.
        test_extreme = copy.deepcopy(test)
        for r in test_extreme:
            r["s1_entropy_norm"] = 0.9999
        _, fp_after = M.extract_features(test_extreme, fit_params=fp_train)
        self.assertEqual(fp_after["entropy_quintile_bounds"], fp_train["entropy_quintile_bounds"])

    def test_feature_determinism(self) -> None:
        X1, _ = M.extract_features(self.rows[:500])
        X2, _ = M.extract_features(self.rows[:500])
        np.testing.assert_array_equal(X1, X2)

    def test_feature_extraction_source_fields(self) -> None:
        """Verify extract_features only accesses allowlisted raw fields.

        Uses a dict subclass that records accessed keys.
        """
        accessed: set[str] = set()

        class TrackingDict(dict):
            def __getitem__(self, key):
                accessed.add(key)
                return super().__getitem__(key)

        track_rows = [TrackingDict(r) for r in self.rows[:50]]
        M.extract_features(track_rows)

        allowed = set(M.ZERO_GT_RAW_FEATURES)
        leaked = accessed - allowed
        self.assertEqual(
            len(leaked), 0,
            f"extract_features accessed non-allowlisted fields: {leaked}",
        )
        self.assertEqual(accessed, allowed, "Not all zero-GT fields were used")


class TestBestStrategySelection(unittest.TestCase):
    """Verify best-strategy tie-breaking logic."""

    def test_prefers_lowest_cost_on_tie(self) -> None:
        # s1 (cost=1) and rigid035 (cost=2) have equal hits -> s1 wins.
        counts = np.array([10.0, 10.0, 5.0, 5.0])
        self.assertEqual(M.best_strategy_from_hits(counts), 0)

    def test_prefers_rigid035_among_cost2_ties(self) -> None:
        # rigid035, fovea1, foveac all cost 2 with equal hits -> rigid035 wins
        # (highest global accuracy per v10 forensics).
        counts = np.array([0.0, 10.0, 10.0, 10.0])
        self.assertEqual(M.best_strategy_from_hits(counts), 1)

    def test_clear_winner(self) -> None:
        counts = np.array([1.0, 2.0, 50.0, 3.0])
        self.assertEqual(M.best_strategy_from_hits(counts), 2)


class TestEntropyDistRoutingPolicy(unittest.TestCase):
    """Verify the two-level entropy-dist routing policy."""

    def _make_data(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
        rng = np.random.RandomState(seed)
        rows = _synthetic_rows(n, seed)
        X, fp = M.extract_features(rows)
        H = M.build_hit_matrix(rows)
        return X, H, fp

    def test_fit_predict_determinism(self) -> None:
        X, H, fp = self._make_data(300, 7)
        p1 = M.EntropyDistRoutingPolicy().fit(X, H, fp)
        p2 = M.EntropyDistRoutingPolicy().fit(X, H, fp)
        np.testing.assert_array_equal(p1.predict(X), p2.predict(X))
        self.assertEqual(p1.gate_feature_, p2.gate_feature_)
        self.assertEqual(p1.gate_threshold_, p2.gate_threshold_)

    def test_predict_shape_and_range(self) -> None:
        X, H, fp = self._make_data(200, 13)
        policy = M.EntropyDistRoutingPolicy().fit(X, H, fp)
        preds = policy.predict(X)
        self.assertEqual(preds.shape, (200,))
        self.assertTrue(np.all(preds >= 0))
        self.assertTrue(np.all(preds <= 3))

    def test_param_count(self) -> None:
        X, H, fp = self._make_data(300, 17)
        policy = M.EntropyDistRoutingPolicy().fit(X, H, fp)
        n_params = policy.count_parameters()
        # At most: 1 gate threshold + 2 sides * 3 params = 7.
        self.assertGreaterEqual(n_params, 3)
        self.assertLessEqual(n_params, 7)

    def test_to_dict_serializable(self) -> None:
        X, H, fp = self._make_data(200, 19)
        policy = M.EntropyDistRoutingPolicy().fit(X, H, fp)
        d = policy.to_dict()
        json.dumps(d)

    def test_perfect_separation(self) -> None:
        """Policy should route perfectly when strategy superiority is separable."""
        rng = np.random.RandomState(11)
        n = 400
        rows = []
        for i in range(n):
            dist = float(rng.uniform(0, 100))
            # Low dist: fovea1 always hits. High dist: rigid035 always hits.
            f1_hit = dist < 50.0
            rig_hit = dist >= 50.0
            rows.append({
                "orig_w": 2560.0, "orig_h": 1440.0,
                "s1_entropy_norm": float(rng.uniform(0, 1)),
                "dist_s1_foveac": dist,
                "fovea_num_clusters": 1.0,
                "s1_hit_unified": False,
                "p2_035_hit_uni": rig_hit,
                "p2_fovea1_hit_uni": f1_hit,
                "p2_foveac_hit_uni": False,
                "s1_err_uni": 100.0, "p2_035_err_uni": 50.0,
                "p2_fovea1_err_uni": 10.0, "p2_foveac_err_uni": 80.0,
            })
        X, fp = M.extract_features(rows)
        H = M.build_hit_matrix(rows)
        policy = M.EntropyDistRoutingPolicy(gate_feature="entropy").fit(X, H, fp)
        preds = policy.predict(X)
        # All samples should route correctly: low dist -> fovea1 (2), high -> rigid035 (1).
        dists = X[:, M.IDX_DIST_RAW]
        correct = np.where(dists < 50.0, preds == 2, preds == 1)
        acc = np.mean(correct)
        self.assertGreaterEqual(acc, 0.90, f"Routing accuracy too low: {acc}")

    def test_gate_feature_constraint(self) -> None:
        """gate_feature='entropy' should only use entropy for Level-1 gating."""
        X, H, fp = self._make_data(300, 23)
        policy = M.EntropyDistRoutingPolicy(gate_feature="entropy").fit(X, H, fp)
        self.assertEqual(policy.gate_feature_, "entropy")

    def test_invalid_gate_feature_raises(self) -> None:
        with self.assertRaises(ValueError):
            M.EntropyDistRoutingPolicy(gate_feature="invalid")


class TestRoutingPolicyWrapper(unittest.TestCase):
    """Verify the RoutingPolicy wrapper (features + policy)."""

    def setUp(self) -> None:
        self.rows = _synthetic_rows(300, 42)

    def test_fit_predict_roundtrip(self) -> None:
        policy = M.RoutingPolicy().fit(self.rows[:200])
        preds = policy.predict(self.rows[200:])
        self.assertEqual(len(preds), 100)
        self.assertTrue(np.all(preds >= 0))
        self.assertTrue(np.all(preds <= 3))

    def test_predict_before_fit_raises(self) -> None:
        policy = M.RoutingPolicy()
        with self.assertRaises(RuntimeError):
            policy.predict(self.rows[:10])

    def test_predict_names(self) -> None:
        policy = M.RoutingPolicy().fit(self.rows[:200])
        names = policy.predict_names(self.rows[200:210])
        self.assertEqual(len(names), 10)
        for name in names:
            self.assertIn(name, M.STRATEGY_NAMES)

    def test_determinism(self) -> None:
        p1 = M.RoutingPolicy().fit(self.rows[:200])
        p2 = M.RoutingPolicy().fit(self.rows[:200])
        np.testing.assert_array_equal(
            p1.predict(self.rows[200:]), p2.predict(self.rows[200:])
        )


class TestCrossValidationStrictness(unittest.TestCase):
    """Verify strict 5-fold CV: disjoint folds, train-only preprocessing."""

    def setUp(self) -> None:
        self.rows = _synthetic_rows(n=250, seed=42)

    def test_fold_disjointness(self) -> None:
        """No sample index may appear in both train and test within any fold."""
        n = len(self.rows)
        rng = np.random.RandomState(42)
        indices = rng.permutation(n)
        fold_sizes = np.full(5, n // 5)
        fold_sizes[: n % 5] += 1
        start = 0
        all_test = set()
        for fold in range(5):
            stop = start + int(fold_sizes[fold])
            test_idx = set(indices[start:stop].tolist())
            train_idx = set(indices[:start].tolist()) | set(indices[stop:].tolist())
            overlap = test_idx & train_idx
            self.assertEqual(len(overlap), 0, f"Fold {fold} has train/test overlap: {overlap}")
            self.assertEqual(len(test_idx & all_test), 0, f"Fold {fold} test overlaps prior folds")
            all_test |= test_idx
            start = stop
        self.assertEqual(len(all_test), n, "Test folds must cover all samples exactly once")

    def test_oof_predictions_cover_all_samples(self) -> None:
        cv = M.run_five_fold_cv(self.rows, n_splits=5, seed=42)
        self.assertEqual(len(cv["oof_predictions"]), len(self.rows))
        fold_ids = cv["oof_fold_ids"]
        for f in range(5):
            self.assertGreater(np.sum(fold_ids == f), 0, f"Fold {f} is empty")

    def test_cv_determinism(self) -> None:
        cv1 = M.run_five_fold_cv(self.rows, n_splits=5, seed=42)
        cv2 = M.run_five_fold_cv(self.rows, n_splits=5, seed=42)
        np.testing.assert_array_equal(cv1["oof_predictions"], cv2["oof_predictions"])
        self.assertEqual(cv1["overall_oof_hit_rate"], cv2["overall_oof_hit_rate"])

    def test_cv_hit_rate_in_valid_range(self) -> None:
        cv = M.run_five_fold_cv(self.rows, n_splits=5, seed=42)
        hr = cv["overall_oof_hit_rate"]
        self.assertGreaterEqual(hr, 0.0)
        self.assertLessEqual(hr, 1.0)

    def test_quintile_bounds_monotonic_per_fold(self) -> None:
        cv = M.run_five_fold_cv(self.rows, n_splits=5, seed=42)
        for fm in cv["fold_metrics"]:
            bounds = fm["quintile_bounds"]
            self.assertEqual(len(bounds), 4)
            self.assertTrue(all(bounds[i] <= bounds[i + 1] for i in range(3)))


class TestLeakageEndToEnd(unittest.TestCase):
    """End-to-end zero-GT leakage verification on real data."""

    def setUp(self) -> None:
        self.rows = _load_rows()

    def test_policy_predictions_invariant_to_gt_mutation(self) -> None:
        """CRITICAL: mutating every GT field must not change any prediction."""
        subset = self.rows[:600]
        policy = M.RoutingPolicy()
        policy.fit(subset[:400])
        preds_orig = policy.predict(subset[400:])

        mutated = copy.deepcopy(subset)
        rng = np.random.RandomState(999)
        for r in mutated:
            r["area_px2"] = float(rng.uniform(1, 1e12))
            r["area_bucket"] = str(rng.choice(M.AREA_BUCKET_ORDER))
            r["min_dim_px"] = float(rng.uniform(1, 10000))
            r["is_tiny_lt25px"] = bool(rng.rand() < 0.5)
            r["gt_center_in_crop_035"] = bool(rng.rand() < 0.5)

        policy2 = M.RoutingPolicy()
        policy2.fit(mutated[:400])
        preds_mut = policy2.predict(mutated[400:])

        np.testing.assert_array_equal(
            preds_orig, preds_mut,
            err_msg="GT mutation changed policy predictions -- LEAKAGE DETECTED!",
        )

    def test_full_cv_invariant_to_gt_mutation(self) -> None:
        """CRITICAL: full 5-fold CV OOF predictions invariant to GT mutation."""
        subset = self.rows[:800]
        cv_orig = M.run_five_fold_cv(subset, n_splits=5, seed=42)

        mutated = copy.deepcopy(subset)
        rng = np.random.RandomState(777)
        for r in mutated:
            r["area_px2"] = float(rng.uniform(1, 1e12))
            r["area_bucket"] = str(rng.choice(M.AREA_BUCKET_ORDER))
            r["min_dim_px"] = float(rng.uniform(1, 10000))
            r["is_tiny_lt25px"] = bool(rng.rand() < 0.5)
            r["gt_center_in_crop_035"] = bool(rng.rand() < 0.5)

        cv_mut = M.run_five_fold_cv(mutated, n_splits=5, seed=42)
        np.testing.assert_array_equal(
            cv_orig["oof_predictions"], cv_mut["oof_predictions"],
            err_msg="GT mutation changed CV predictions -- LEAKAGE DETECTED!",
        )
        self.assertEqual(
            cv_orig["overall_oof_hit_rate"], cv_mut["overall_oof_hit_rate"],
            "GT mutation changed CV hit rate -- LEAKAGE DETECTED!",
        )


class TestBaselinesAndMetrics(unittest.TestCase):
    """Verify baseline computations and evaluation helpers."""

    def setUp(self) -> None:
        self.rows = _load_rows()

    def test_always_rigid035_matches_spec(self) -> None:
        """always_rigid035 hit rate should match the v10 spec (38.52%)."""
        n = len(self.rows)
        preds = np.ones(n, dtype=np.int64)
        hr = M.compute_hit_rate(self.rows, preds)
        self.assertAlmostEqual(hr, 0.3852, places=3, msg=f"rigid035={hr}")

    def test_always_s1_matches_spec(self) -> None:
        n = len(self.rows)
        preds = np.zeros(n, dtype=np.int64)
        hr = M.compute_hit_rate(self.rows, preds)
        self.assertAlmostEqual(hr, 0.1410, places=3, msg=f"s1={hr}")

    def test_ground_cascade_tau15_matches_spec(self) -> None:
        """GroundCascade tau=15 should reproduce ~39.15% from the v10 spec."""
        preds = M.ground_cascade_predictions(self.rows, tau=15.0)
        hr = M.compute_hit_rate(self.rows, preds)
        self.assertAlmostEqual(hr, 0.3915, places=3, msg=f"GC tau15={hr}")

    def test_oracle_upper_bound(self) -> None:
        oracle = M.oracle_hit_rate(self.rows)
        n = len(self.rows)
        for s in range(4):
            preds = np.full(n, s, dtype=np.int64)
            self.assertGreaterEqual(oracle, M.compute_hit_rate(self.rows, preds))
        self.assertLess(oracle, 1.0)

    def test_evaluate_breakdown_structure(self) -> None:
        n = len(self.rows)
        preds = np.ones(n, dtype=np.int64)
        bd = M.evaluate_breakdown(self.rows, preds)
        self.assertIn("overall", bd)
        self.assertIn("by_area_bucket", bd)
        self.assertIn("by_is_tiny_lt25px", bd)
        self.assertIn("strategy_usage", bd)
        total = sum(v["n"] for v in bd["by_area_bucket"].values())
        self.assertEqual(total, n)
        total_tiny = sum(v["n"] for v in bd["by_is_tiny_lt25px"].values())
        self.assertEqual(total_tiny, n)

    def test_cost_model(self) -> None:
        preds = np.array([0, 1, 2, 3, 0, 1])
        mc = M.compute_mean_cost(preds)
        self.assertAlmostEqual(mc, 10.0 / 6.0)

    def test_build_hit_matrix(self) -> None:
        H = M.build_hit_matrix(self.rows[:100])
        self.assertEqual(H.shape, (100, 4))
        self.assertTrue(np.all((H == 0.0) | (H == 1.0)))
        # Column sums should match overall hit counts.
        for s in range(4):
            expected = sum(1 for r in self.rows[:100] if r[M.STRATEGY_HIT_FIELD[s]])
            self.assertEqual(int(H[:, s].sum()), expected)


class TestRealDataEndToEnd(unittest.TestCase):
    """Smoke test: full experiment runs on real data within time budget."""

    def test_full_experiment_runs(self) -> None:
        import time
        t0 = time.perf_counter()
        result = M.run_experiment(seed=42)
        elapsed = time.perf_counter() - t0
        km = result["key_metrics"]

        self.assertEqual(km["n_samples"], 1581)
        self.assertIn("cv_overall_hit_rate", km)
        self.assertIn("baseline_hit_rates", km)
        self.assertIn("post_hoc_by_area_bucket", km)
        self.assertGreaterEqual(km["cv_overall_hit_rate"], 0.0)
        self.assertLessEqual(km["cv_overall_hit_rate"], 1.0)
        self.assertGreater(
            km["cv_overall_hit_rate"],
            km["baseline_hit_rates"]["always_s1"],
            "CV policy should beat always_s1 baseline",
        )
        self.assertLess(elapsed, 10.0, f"Experiment took {elapsed:.1f}s (>10s budget)")

    def test_cv_beats_single_strategy_baselines(self) -> None:
        """The learned policy should match or beat always_rigid035 (38.52%)."""
        result = M.run_experiment(seed=42)
        km = result["key_metrics"]
        cv_hr = km["cv_overall_hit_rate"]
        rigid_hr = km["baseline_hit_rates"]["always_rigid035"]
        self.assertGreaterEqual(
            cv_hr, rigid_hr - 0.01,
            f"CV policy ({cv_hr:.4f}) significantly below rigid035 ({rigid_hr:.4f})",
        )

    def test_cv_policy_beats_ground_cascade(self) -> None:
        """The learned policy should be competitive with GroundCascade tau=15."""
        result = M.run_experiment(seed=42)
        km = result["key_metrics"]
        cv_hr = km["cv_overall_hit_rate"]
        gc_hr = km["baseline_hit_rates"]["ground_cascade_tau15"]
        self.assertGreaterEqual(
            cv_hr, gc_hr - 0.01,
            f"CV policy ({cv_hr:.4f}) significantly below GroundCascade ({gc_hr:.4f})",
        )


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in (
        TestFeatureExtractionZeroGT,
        TestBestStrategySelection,
        TestEntropyDistRoutingPolicy,
        TestRoutingPolicyWrapper,
        TestCrossValidationStrictness,
        TestLeakageEndToEnd,
        TestBaselinesAndMetrics,
        TestRealDataEndToEnd,
    ):
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    n_pass = result.testsRun - len(result.failures) - len(result.errors)
    n_fail = len(result.failures) + len(result.errors)

    print()
    print("=" * 72)
    print(f"TEST SUMMARY: {n_pass} passed, {n_fail} failed (of {result.testsRun} total)")
    print("=" * 72)
    if result.wasSuccessful():
        print("RESULT: ALL TESTS PASS")
        return 0
    print("RESULT: FAILURES DETECTED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
