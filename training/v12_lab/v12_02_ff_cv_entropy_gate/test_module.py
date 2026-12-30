"""Deterministic unit tests for ``module.py`` (job v12_02_ff_cv_entropy_gate).

Run with:

    ./training/.venv/bin/python test_module.py

Uses only ``unittest`` + NumPy (no pytest dependency).  Exit code is 0 iff every
test passes; a clear PASS/FAIL summary is printed at the end.  Tests that need the
read-only real-data JSONL dump are skipped (not failed) when the file is absent.
"""

from __future__ import annotations

import json
import os
import sys
import unittest

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import module as M  # noqa: E402

DATA_PATH = M.DEFAULT_DATA_PATH
DATA_AVAILABLE = os.path.exists(DATA_PATH)


def make_synthetic_records(n: int, seed: int = 0) -> list[dict]:
    """Build synthetic probe-style records with a learnable escalation rule.

    The zero-GT features are random; the GT hits are generated so that
    ``y_star = 1{rigid hit & foveac miss}`` depends strongly on feature 0
    (``s1_entropy_norm``), giving the CV machinery a real signal to recover.
    """
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        entropy = float(rng.uniform(0.0, 1.0))
        peak_conf = float(rng.uniform(0.0, 1.0))
        margin = float(rng.uniform(0.0, 1.0))
        dist_fc = float(rng.uniform(0.0, 300.0))
        dist_f1 = float(rng.uniform(0.0, 300.0))
        clusters = int(rng.integers(1, 4))
        # Latent rule: high entropy -> rigid more likely to hit, foveac less likely.
        p_rigid = 1.0 / (1.0 + np.exp(-(6.0 * entropy - 3.0)))
        p_foveac = 1.0 / (1.0 + np.exp(-(3.0 - 6.0 * entropy)))
        rigid_hit = bool(rng.uniform() < p_rigid)
        foveac_hit = bool(rng.uniform() < p_foveac)
        records.append(
            {
                "idx": i,
                "s1_entropy_norm": entropy,
                "s1_peak_conf": peak_conf,
                "s1_peak_margin_r1": margin,
                "dist_s1_foveac": dist_fc,
                "dist_s1_fovea1": dist_f1,
                "fovea_num_clusters": clusters,
                "s1_hit_unified": bool(rng.uniform() < 0.15),
                "p2_foveac_hit_uni": foveac_hit,
                "p2_035_hit_uni": rigid_hit,
                "dt_s": float(rng.uniform(1.0, 3.0)),
            }
        )
    return records


class TestSigmoid(unittest.TestCase):
    def test_extreme_values_are_stable(self) -> None:
        z = np.array([-1000.0, -100.0, 0.0, 100.0, 1000.0])
        p = M.sigmoid(z)
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertAlmostEqual(float(p[0]), 0.0, places=15)
        self.assertAlmostEqual(float(p[4]), 1.0, places=15)
        self.assertAlmostEqual(float(p[2]), 0.5, places=15)

    def test_matches_naive_formula(self) -> None:
        z = np.linspace(-20.0, 20.0, 401)
        naive = 1.0 / (1.0 + np.exp(-z))
        np.testing.assert_allclose(M.sigmoid(z), naive, rtol=1e-12, atol=1e-12)

    def test_monotone_and_bounded(self) -> None:
        z = np.linspace(-50.0, 50.0, 1001)
        p = M.sigmoid(z)
        self.assertTrue(np.all(np.diff(p) >= 0.0))
        # float64 saturates to exactly 0.0/1.0 beyond |z| ~ 37; strict inside.
        self.assertTrue(np.all((p >= 0.0) & (p <= 1.0)))
        z_mod = np.linspace(-30.0, 30.0, 601)
        p_mod = M.sigmoid(z_mod)
        self.assertTrue(np.all((p_mod > 0.0) & (p_mod < 1.0)))


class TestMetrics(unittest.TestCase):
    def test_log_loss_hand_computed(self) -> None:
        y = np.array([1.0, 0.0, 1.0, 0.0])
        p = np.array([0.9, 0.1, 0.8, 0.2])
        expected = -np.mean(
            [np.log(0.9), np.log(0.9), np.log(0.8), np.log(0.8)]
        )
        self.assertAlmostEqual(M.log_loss(y, p), float(expected), places=12)

    def test_log_loss_perfect_and_worst(self) -> None:
        y = np.array([1.0, 0.0])
        self.assertAlmostEqual(M.log_loss(y, np.array([1.0, 0.0])), 0.0, places=12)
        self.assertGreater(M.log_loss(y, np.array([0.0, 1.0])), 10.0)

    def test_brier_hand_computed(self) -> None:
        y = np.array([1.0, 0.0, 1.0])
        p = np.array([0.5, 0.5, 1.0])
        self.assertAlmostEqual(M.brier_score(y, p), (0.25 + 0.25 + 0.0) / 3.0, places=12)

    def test_roc_auc_perfect_and_reversed(self) -> None:
        y = np.array([0.0, 0.0, 1.0, 1.0])
        self.assertAlmostEqual(M.roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(M.roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)

    def test_roc_auc_all_ties_is_half(self) -> None:
        y = np.array([0.0, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(M.roc_auc(y, np.full(4, 0.5)), 0.5)

    def test_roc_auc_single_class_is_nan(self) -> None:
        self.assertTrue(np.isnan(M.roc_auc(np.ones(5), np.linspace(0, 1, 5))))

    def test_ece_perfect_calibration_is_zero(self) -> None:
        rng = np.random.default_rng(0)
        p = rng.uniform(0.0, 1.0, 2000)
        y = (rng.uniform(0.0, 1.0, 2000) < p).astype(float)
        # Empirical calibration of sampled labels is close but not exact; use exact case.
        y_exact = p.copy()  # perfectly calibrated "soft" labels
        self.assertAlmostEqual(M.expected_calibration_error(y_exact, p), 0.0, places=12)
        self.assertLess(M.expected_calibration_error(y, p), 0.05)


class TestStandardScaler(unittest.TestCase):
    def test_train_only_statistics(self) -> None:
        rng = np.random.default_rng(1)
        X_train = rng.normal(0.0, 1.0, (50, 3))
        X_test = rng.normal(0.0, 1.0, (10, 3))
        sc = M.StandardScaler().fit(X_train)
        mean_before = sc.mean_.copy()
        scale_before = sc.scale_.copy()
        train_transformed_before = sc.transform(X_train)
        # Perturb held-out rows wildly: training statistics must not move.
        X_test_perturbed = X_test + 1e6
        sc.transform(X_test_perturbed)
        np.testing.assert_array_equal(sc.mean_, mean_before)
        np.testing.assert_array_equal(sc.scale_, scale_before)
        np.testing.assert_array_equal(sc.transform(X_train), train_transformed_before)

    def test_fit_transform_standardizes(self) -> None:
        rng = np.random.default_rng(2)
        X = rng.normal(5.0, 2.0, (200, 4))
        Z = M.StandardScaler().fit_transform(X)
        np.testing.assert_allclose(Z.mean(axis=0), np.zeros(4), atol=1e-12)
        np.testing.assert_allclose(Z.std(axis=0), np.ones(4), atol=1e-12)

    def test_zero_variance_column_is_safe(self) -> None:
        X = np.column_stack([np.ones(10), np.arange(10.0)])
        Z = M.StandardScaler().fit_transform(X)
        self.assertTrue(np.all(np.isfinite(Z)))
        np.testing.assert_allclose(Z[:, 0], np.zeros(10), atol=1e-12)

    def test_transform_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            M.StandardScaler().transform(np.zeros((3, 2)))


class TestFolds(unittest.TestCase):
    def test_deterministic_same_seed(self) -> None:
        a = M.make_folds(101, 5, 42)
        b = M.make_folds(101, 5, 42)
        for fa, fb in zip(a, b):
            np.testing.assert_array_equal(fa, fb)

    def test_disjoint_complete_balanced(self) -> None:
        n, k = 1581, 5
        folds = M.make_folds(n, k, 42)
        all_idx = np.concatenate(folds)
        np.testing.assert_array_equal(np.sort(all_idx), np.arange(n))
        sizes = [len(f) for f in folds]
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        seen = set()
        for f in folds:
            s = set(int(i) for i in f)
            self.assertTrue(seen.isdisjoint(s))
            seen |= s

    def test_different_seed_gives_different_folds(self) -> None:
        a = np.concatenate(M.make_folds(100, 5, 42))
        b = np.concatenate(M.make_folds(100, 5, 43))
        self.assertFalse(np.array_equal(a, b))


class TestIRLS(unittest.TestCase):
    def _toy_problem(self, n: int = 400, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        X = rng.normal(0.0, 1.0, (n, 4))
        true_w = np.array([1.5, -2.0, 0.5, 0.0, -0.3])  # last entry = bias
        z = M._design_with_bias(X) @ true_w
        y = (rng.uniform(0.0, 1.0, n) < M.sigmoid(z)).astype(float)
        return X, y

    def test_first_order_optimality(self) -> None:
        X, y = self._toy_problem()
        lam = 0.1
        w = M.fit_logistic_irls(X, y, lam)
        g = M.logistic_gradient(X, y, w, lam)
        self.assertLess(float(np.max(np.abs(g))), 1e-8)

    def test_objective_beats_zero_init(self) -> None:
        X, y = self._toy_problem()
        lam = 0.1
        w = M.fit_logistic_irls(X, y, lam)
        Xb = M._design_with_bias(X)
        j_w = M.logistic_objective(Xb, y, w, lam)
        j_0 = M.logistic_objective(Xb, y, np.zeros(X.shape[1] + 1), lam)
        self.assertLess(j_w, j_0)

    def test_matches_long_gradient_descent(self) -> None:
        """Cross-check IRLS against an independent plain gradient-descent solver."""
        X, y = self._toy_problem(n=300, seed=7)
        lam = 0.05
        w_irls = M.fit_logistic_irls(X, y, lam)
        n, d = X.shape
        Xb = M._design_with_bias(X)
        reg = np.concatenate([np.ones(d), [0.0]])
        w = np.zeros(d + 1)
        lr = 0.5
        for _ in range(60000):
            p = M.sigmoid(Xb @ w)
            g = (Xb.T @ (p - y)) / n + lam * reg * w
            w = w - lr * g
        np.testing.assert_allclose(w_irls, w, atol=1e-4)

    def test_regularization_shrinks_weights(self) -> None:
        X, y = self._toy_problem()
        w_small = M.fit_logistic_irls(X, y, 0.001)
        w_large = M.fit_logistic_irls(X, y, 100.0)
        self.assertLess(
            float(np.sum(w_large[:-1] ** 2)), float(np.sum(w_small[:-1] ** 2))
        )

    def test_recovers_generating_weights(self) -> None:
        rng = np.random.default_rng(11)
        n = 20000
        X = rng.normal(0.0, 1.0, (n, 3))
        true_w = np.array([2.0, -1.0, 0.5, 0.25])
        z = M._design_with_bias(X) @ true_w
        y = (rng.uniform(0.0, 1.0, n) < M.sigmoid(z)).astype(float)
        w = M.fit_logistic_irls(X, y, 1e-6)
        np.testing.assert_allclose(w, true_w, atol=0.05)

    def test_predict_proba_bounds(self) -> None:
        X, y = self._toy_problem(n=100)
        w = M.fit_logistic_irls(X, y, 0.1)
        p = M.predict_proba(X, w)
        self.assertTrue(np.all((p >= 0.0) & (p <= 1.0)))

    def test_deterministic_repeated_fit(self) -> None:
        X, y = self._toy_problem()
        w1 = M.fit_logistic_irls(X, y, 0.1)
        w2 = M.fit_logistic_irls(X, y, 0.1)
        np.testing.assert_array_equal(w1, w2)


class TestFeatureAndLabelConstruction(unittest.TestCase):
    def test_feature_matrix_log1p(self) -> None:
        records = make_synthetic_records(5, seed=5)
        X = M.build_feature_matrix(records)
        self.assertEqual(X.shape, (5, len(M.FEATURE_NAMES)))
        for j, name in enumerate(M.FEATURE_NAMES):
            raw = np.array([r[name] for r in records], dtype=float)
            expected = np.log1p(raw) if name in M.LOG1P_FEATURES else raw
            np.testing.assert_allclose(X[:, j], expected, rtol=1e-12)

    def test_outcomes_label_definition(self) -> None:
        records = make_synthetic_records(50, seed=6)
        out = M.build_outcomes(records)
        rigid = out["rigid035_hit"]
        foveac = out["foveac_hit"]
        np.testing.assert_array_equal(
            out["y_star"], (rigid & ~foveac).astype(float)
        )
        np.testing.assert_array_equal(
            out["v"], rigid.astype(float) - foveac.astype(float)
        )
        self.assertEqual(set(np.unique(out["v"])).issubset({-1.0, 0.0, 1.0}), True)


class TestPolicySimulation(unittest.TestCase):
    def test_hand_example(self) -> None:
        foveac = np.array([True, True, False, False])
        rigid = np.array([True, False, True, False])
        # escalate samples 1 and 2 (0-based): final = [foveac0, rigid1, rigid2, foveac3]
        esc = np.array([False, True, True, False])
        m = M.simulate_policy(esc, foveac, rigid)
        self.assertEqual(m["hits"], 2)  # sample0 foveac hit, sample2 rigid hit
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["escalation_rate"], 0.5)
        self.assertAlmostEqual(m["call_savings_rate"], 0.5)
        self.assertAlmostEqual(m["expected_calls_per_sample"], 2.5)
        self.assertEqual(m["total_calls"], 10)

    def test_fixed_tau_boundary(self) -> None:
        dist = np.array([10.0, 15.0, 15.0001, 25.0, 25.0001])
        esc = M.fixed_tau_escalation(dist, 15.0)
        np.testing.assert_array_equal(esc, [False, False, True, True, True])
        esc25 = M.fixed_tau_escalation(dist, 25.0)
        np.testing.assert_array_equal(esc25, [False, False, False, False, True])

    def test_rank_matched_counts_and_tie_break(self) -> None:
        proba = np.array([0.5, 0.5, 0.9, 0.1, 0.5])
        esc = M.rank_matched_escalation(proba, 0.4)  # k = 2
        self.assertEqual(int(esc.sum()), 2)
        # Highest proba first; ties broken by lower original index.
        np.testing.assert_array_equal(esc, [True, False, True, False, False])
        esc_all = M.rank_matched_escalation(proba, 1.0)
        self.assertEqual(int(esc_all.sum()), 5)
        esc_none = M.rank_matched_escalation(proba, 0.0)
        self.assertEqual(int(esc_none.sum()), 0)

    def test_rank_matched_deterministic(self) -> None:
        rng = np.random.default_rng(9)
        proba = rng.uniform(0, 1, 500)
        a = M.rank_matched_escalation(proba, 0.37)
        b = M.rank_matched_escalation(proba, 0.37)
        np.testing.assert_array_equal(a, b)

    def test_confusion_counts(self) -> None:
        y = np.array([1, 1, 0, 0, 1])
        pred = np.array([1, 0, 1, 0, 1])
        c = M.confusion_counts(y, pred)
        self.assertEqual(c, {"tp": 2, "fp": 1, "tn": 1, "fn": 1})


class TestNestedCV(unittest.TestCase):
    def test_label_flip_leaves_own_oof_bit_identical(self) -> None:
        """Leakage guard: a sample's label must not influence its own OOF prediction."""
        records = make_synthetic_records(240, seed=21)
        X = M.build_feature_matrix(records)
        y = M.build_outcomes(records)["y_star"]
        oof1, info1 = M.nested_cv_oof_proba(X, y, outer_k=5, inner_k=4, seed=42)
        i = 57
        y2 = y.copy()
        y2[i] = 1.0 - y2[i]
        oof2, info2 = M.nested_cv_oof_proba(X, y2, outer_k=5, inner_k=4, seed=42)
        # Sample i is in the held-out fold of exactly one outer model; that model
        # never saw y[i] during scaling, lambda selection, or fitting.
        self.assertEqual(float(oof1[i]), float(oof2[i]))
        # ...while other samples' OOF probs (whose training folds contain i) may move.
        others = np.arange(len(y)) != i
        self.assertTrue(np.any(oof1[others] != oof2[others]))

    def test_determinism(self) -> None:
        records = make_synthetic_records(200, seed=22)
        X = M.build_feature_matrix(records)
        y = M.build_outcomes(records)["y_star"]
        oof1, info1 = M.nested_cv_oof_proba(X, y, seed=42)
        oof2, info2 = M.nested_cv_oof_proba(X, y, seed=42)
        np.testing.assert_allclose(oof1, oof2, rtol=0.0, atol=1e-12)
        self.assertEqual(
            [f["selected_lambda"] for f in info1],
            [f["selected_lambda"] for f in info2],
        )

    def test_recovers_separable_signal(self) -> None:
        rng = np.random.default_rng(23)
        n = 600
        X = rng.normal(0.0, 1.0, (n, 6))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(float)
        oof, _ = M.nested_cv_oof_proba(X, y, seed=42)
        self.assertGreater(M.roc_auc(y, oof), 0.95)
        self.assertTrue(np.all((oof >= 0.0) & (oof <= 1.0)))

    def test_oof_covers_every_sample_once(self) -> None:
        records = make_synthetic_records(137, seed=24)
        X = M.build_feature_matrix(records)
        y = M.build_outcomes(records)["y_star"]
        oof, info = M.nested_cv_oof_proba(X, y, seed=42)
        self.assertEqual(oof.shape, (137,))
        self.assertEqual(len(info), 5)
        self.assertEqual(sum(f["n_test"] for f in info), 137)

    def test_plain_cv_fixed_lambda(self) -> None:
        rng = np.random.default_rng(25)
        n = 400
        X = rng.normal(0.0, 1.0, (n, 6))
        y = (X[:, 2] > 0.0).astype(float)
        oof1 = M.plain_cv_oof_proba(X, y, 0.1, seed=42)
        oof2 = M.plain_cv_oof_proba(X, y, 0.1, seed=42)
        np.testing.assert_allclose(oof1, oof2, rtol=0.0, atol=1e-12)
        self.assertGreater(M.roc_auc(y, oof1), 0.95)
        self.assertEqual(oof1.shape, (n,))


@unittest.skipUnless(DATA_AVAILABLE, "read-only real-data JSONL not present")
class TestRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = M.load_records(DATA_PATH)
        cls.X = M.build_feature_matrix(cls.records)
        cls.out = M.build_outcomes(cls.records)

    def test_published_baselines_reproduce(self) -> None:
        """The fixed-tau cascade semantics must reproduce the v10 spec numbers."""
        out = self.out
        n = len(self.records)
        self.assertEqual(n, M.PUBLISHED["n_samples"])
        self.assertEqual(int(out["s1_hit"].sum()), M.PUBLISHED["s1_hits"])
        self.assertEqual(int(out["rigid035_hit"].sum()), M.PUBLISHED["rigid035_hits"])
        self.assertEqual(int(out["foveac_hit"].sum()), M.PUBLISHED["foveac_hits"])
        self.assertEqual(
            int((out["rigid035_hit"] | out["foveac_hit"]).sum()),
            M.PUBLISHED["oracle_union_hits"],
        )
        for tau, key in ((15.0, "tau15"), (25.0, "tau25"), (40.0, "tau40")):
            esc = M.fixed_tau_escalation(out["dist_s1_foveac"], tau)
            m = M.simulate_policy(esc, out["foveac_hit"], out["rigid035_hit"])
            self.assertEqual(int((~esc).sum()), M.PUBLISHED[f"{key}_agreed"])
            self.assertEqual(m["hits"], M.PUBLISHED[f"{key}_hits"])

    def test_feature_matrix_finite(self) -> None:
        self.assertEqual(self.X.shape, (len(self.records), 6))
        self.assertTrue(np.all(np.isfinite(self.X)))

    def test_end_to_end_experiment_schema(self) -> None:
        km = M.run_experiment(self.records)
        # Top-level sections.
        for key in (
            "dataset",
            "label",
            "cv_protocol",
            "param_count",
            "primary_gate_y_star",
            "baselines",
            "baseline_reproduction_vs_published_spec",
            "secondary_diagnostics",
            "latency_est",
        ):
            self.assertIn(key, km)
        self.assertTrue(km["baseline_reproduction_vs_published_spec"]["all_match"])
        gate = km["primary_gate_y_star"]
        self.assertTrue(0.0 <= gate["oof_roc_auc"] <= 1.0)
        self.assertGreater(gate["oof_log_loss"], 0.0)
        self.assertEqual(gate["at_decision_threshold"]["threshold"], 0.5)
        for k in ("vs_tau_15", "vs_tau_25", "vs_tau_40"):
            self.assertIn(k, gate["rank_matched_vs_fixed_tau"])
        self.assertEqual(km["param_count"]["params_per_model"], 7)
        self.assertEqual(km["dataset"]["n_samples"], 1581)

    def test_experiment_deterministic(self) -> None:
        km1 = M.run_experiment(self.records)
        km2 = M.run_experiment(self.records)
        self.assertEqual(
            km1["primary_gate_y_star"]["oof_roc_auc"],
            km2["primary_gate_y_star"]["oof_roc_auc"],
        )
        self.assertEqual(
            km1["cv_protocol"]["selected_lambda_per_outer_fold"],
            km2["cv_protocol"]["selected_lambda_per_outer_fold"],
        )


class TestPayloadSchema(unittest.TestCase):
    def test_job_constants(self) -> None:
        self.assertEqual(M.JOB_ID, "v12_02_ff_cv_entropy_gate")
        self.assertEqual(M.SUBCAT, "foveafocus_cv")
        self.assertEqual(M.TITLE, "5-fold CV joint (entropy, disagree-dist) logistic gate")

    def test_metrics_payload_exact_keys(self) -> None:
        records = make_synthetic_records(120, seed=31)
        km = M.run_experiment(records)
        fake_tests = {
            "tests_run": 10,
            "tests_passed": 10,
            "tests_failed": 0,
            "tests_skipped": 0,
            "exit": 0,
            "output": "",
        }
        payload = M.build_metrics_payload(fake_tests, km)
        self.assertEqual(
            set(payload.keys()),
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
        self.assertEqual(payload["job_id"], "v12_02_ff_cv_entropy_gate")
        self.assertEqual(payload["test_exit"], 0)
        self.assertIsInstance(payload["tests_passed"], int)
        self.assertIsInstance(payload["tests_failed"], int)
        self.assertIsInstance(payload["leakage_check"], str)
        self.assertIsInstance(payload["notes"], str)
        # Round-trips through JSON.
        json.dumps(payload)


def main() -> int:
    """Run the full suite and print a clear PASS/FAIL summary; exit 0 iff all pass."""
    suite = unittest.TestLoader().loadTestsFromModule(sys.modules["__main__"])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    failed = len(result.failures) + len(result.errors)
    skipped = len(result.skipped)
    passed = result.testsRun - failed - skipped
    print("=" * 64)
    if failed == 0:
        msg = f"PASS: {passed}/{result.testsRun} tests passed"
        if skipped:
            msg += f" ({skipped} skipped: real-data file absent)"
        print(msg)
        return 0
    print(f"FAIL: {failed} failed, {passed} passed, {skipped} skipped")
    return 1


if __name__ == "__main__":
    sys.exit(main())
