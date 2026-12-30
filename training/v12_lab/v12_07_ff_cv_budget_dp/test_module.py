#!/usr/bin/env python3
"""Deterministic unit + integration tests for ff_cv_budget_dp.py.

Job: v12_07_ff_cv_budget_dp (executioner v12_lab, foveafocus_cv, $0 CU CPU-only).

Run with the project venv (no pytest dependency):

    ./training/.venv/bin/python test_module.py

The suite uses stdlib ``unittest`` only, is fully deterministic (fixed seeds,
closed-form ridge), and finishes in a few seconds on CPU.  It writes
``test_results.json`` next to this file with keys ``test_exit``,
``tests_passed``, ``tests_failed``; ``ff_cv_budget_dp.py`` reads that file
when assembling ``metrics.json``.  Exit code is 0 iff every test passes.

Coverage highlights:
  * data loading + column validation (real 1,581-row v10 probe dump),
  * deterministic stratified fold assignment,
  * closed-form ridge correctness,
  * percentile ranks,
  * exact-budget Lagrangian policy (skip counts, shadow price lambda*,
    degenerate budgets),
  * frontier endpoints, random / fixed-tau / oracle baselines,
  * a brute-force proof that the oracle policy is budget-optimal,
  * a label-permutation leakage test: OOF scores of a held-out fold must be
    bit-identical when that fold's own labels are permuted,
  * end-to-end ``evaluate`` on synthetic rows and on the real dump,
  * exact top-level key set of the emitted metrics.json document.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ff_cv_budget_dp as m  # noqa: E402

DATA_PATH = m.DEFAULT_DATA_PATH
REQUIRED_TOP_KEYS = {
    "job_id", "subcat", "title", "test_exit", "tests_passed",
    "tests_failed", "key_metrics", "leakage_check", "notes",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_row(i: int, rng: np.random.Generator) -> dict:
    """One synthetic per-sample row with every REQUIRED_COLUMNS entry."""
    d_c = float(rng.uniform(0.0, 120.0))
    d_1 = float(rng.uniform(0.0, 120.0))
    ent = float(rng.uniform(0.0, 1.0))
    marg = float(rng.uniform(0.0, 1.0))
    y_skip = bool(rng.random() < 0.35)
    y_esc = bool(rng.random() < 0.39)
    return {
        "idx": i,
        "ui_type": ["icon", "text", "widget"][i % 3],
        "dist_s1_foveac": d_c,
        "dist_s1_fovea1": d_1,
        "s1_entropy_norm": ent,
        "s1_peak_margin_r1": marg,
        "p2_foveac_hit_uni": y_skip,
        "p2_035_hit_uni": y_esc,
        "p2_foveac_err_uni": float(rng.uniform(0.0, 400.0)),
        "p2_035_err_uni": float(rng.uniform(0.0, 400.0)),
        "s1_hit_unified": bool(rng.random() < 0.14),
        "p2_fovea1_hit_uni": bool(rng.random() < 0.36),
        "dt_s": float(rng.uniform(1.0, 2.0)),
    }


def make_rows(n: int, seed: int = 7) -> list[dict]:
    """n synthetic rows from a fixed seed (deterministic)."""
    rng = np.random.default_rng(seed)
    return [make_row(i, rng) for i in range(n)]


def synthetic_arrays(n: int, seed: int = 11) -> dict[str, np.ndarray]:
    """Synthetic feature/label arrays for policy-layer tests."""
    rng = np.random.default_rng(seed)
    return {
        "scores": rng.normal(size=n),
        "y_skip": (rng.random(n) < 0.35).astype(np.float64),
        "y_esc": (rng.random(n) < 0.39).astype(np.float64),
        "signal": rng.uniform(0.0, 100.0, size=n),
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

class TestDataLoading(unittest.TestCase):
    def test_real_dump_loads(self) -> None:
        rows = m.load_samples(DATA_PATH)
        self.assertEqual(len(rows), 1581)
        for col in m.REQUIRED_COLUMNS:
            self.assertIn(col, rows[0])

    def test_missing_column_raises(self) -> None:
        tmp = HERE / "_tmp_test_bad_row.jsonl"
        row = make_row(0, np.random.default_rng(0))
        del row["s1_entropy_norm"]
        try:
            tmp.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                m.load_samples(tmp)
        finally:
            tmp.unlink(missing_ok=True)

    def test_empty_file_raises(self) -> None:
        tmp = HERE / "_tmp_test_empty.jsonl"
        try:
            tmp.write_text("", encoding="utf-8")
            with self.assertRaises(ValueError):
                m.load_samples(tmp)
        finally:
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Feature extraction: zero-GT only
# ---------------------------------------------------------------------------

class TestFeatures(unittest.TestCase):
    def test_features_ignore_gt_columns(self) -> None:
        """Flipping every GT-derived column must not change any feature."""
        rows = make_rows(50)
        flipped = []
        for r in rows:
            r2 = dict(r)
            for col in (m.SKIP_HIT_COLUMN, m.ESC_HIT_COLUMN, m.S1_HIT_COLUMN,
                        m.FOVEA1_HIT_COLUMN):
                r2[col] = not r2[col]
            for col in (m.SKIP_ERR_COLUMN, m.ESC_ERR_COLUMN, m.DT_COLUMN):
                r2[col] = -float(r2[col])
            flipped.append(r2)
        np.testing.assert_array_equal(
            m.build_anchor_values(rows), m.build_anchor_values(flipped))
        np.testing.assert_array_equal(
            m.build_residual_matrix(rows), m.build_residual_matrix(flipped))

    def test_residual_matrix_manual(self) -> None:
        rows = make_rows(10)
        X = m.build_residual_matrix(rows)
        self.assertEqual(X.shape, (10, 6))
        d1 = np.array([r["dist_s1_fovea1"] for r in rows])
        ent = np.array([r["s1_entropy_norm"] for r in rows])
        marg = np.array([r["s1_peak_margin_r1"] for r in rows])
        l1 = np.log1p(d1)
        expected = np.column_stack([l1, ent, marg, l1 * ent, l1 * marg, ent * marg])
        np.testing.assert_allclose(X, expected, rtol=1e-12, atol=1e-12)

    def test_anchor_is_log1p_of_anchor_column(self) -> None:
        rows = make_rows(10)
        a = m.build_anchor_values(rows)
        d = np.array([r["dist_s1_foveac"] for r in rows])
        np.testing.assert_allclose(a, np.log1p(d), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Fold assignment
# ---------------------------------------------------------------------------

class TestFolds(unittest.TestCase):
    def test_deterministic_and_balanced(self) -> None:
        strata = [f"s{i % 5}" for i in range(103)]
        f1 = m.assign_folds(strata, 5, seed=42)
        f2 = m.assign_folds(strata, 5, seed=42)
        np.testing.assert_array_equal(f1, f2)
        self.assertEqual(int(f1.min()), 0)
        self.assertEqual(int(f1.max()), 4)
        sizes = [int((f1 == k).sum()) for k in range(5)]
        self.assertEqual(sum(sizes), 103)
        # documented behavior: round-robin dealing keeps sizes balanced
        # *within each stratum* (global sizes may differ by more than 1)
        strata_arr = np.asarray(strata)
        for s in sorted(set(strata)):
            counts = [int(((f1 == k) & (strata_arr == s)).sum()) for k in range(5)]
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_stratification_spreads_each_stratum(self) -> None:
        strata = ["a"] * 20 + ["b"] * 20
        f = m.assign_folds(strata, 4, seed=1)
        for s in ("a", "b"):
            counts = [int(((f == k) & (np.asarray(strata) == s)).sum()) for k in range(4)]
            self.assertEqual(counts, [5, 5, 5, 5])

    def test_seed_changes_assignment(self) -> None:
        strata = [f"s{i % 3}" for i in range(60)]
        f1 = m.assign_folds(strata, 3, seed=1)
        f2 = m.assign_folds(strata, 3, seed=2)
        self.assertFalse(np.array_equal(f1, f2))


# ---------------------------------------------------------------------------
# Ridge regression
# ---------------------------------------------------------------------------

class TestRidge(unittest.TestCase):
    def test_recovers_noiseless_linear_relation(self) -> None:
        rng = np.random.default_rng(3)
        X = rng.normal(size=(200, 4))
        w = np.array([1.5, -2.0, 0.5, 3.0])
        y = X @ w + 0.7
        model = m.fit_ridge(X, y, alpha=1e-8)
        pred = model.predict(X)
        np.testing.assert_allclose(pred, y, atol=1e-6)

    def test_predict_matches_closed_form(self) -> None:
        rng = np.random.default_rng(5)
        X = rng.normal(size=(80, 3))
        y = rng.normal(size=80)
        model = m.fit_ridge(X, y, alpha=2.0)
        Xs = (X - model.mu) / model.sd
        manual = np.column_stack([Xs, np.ones(len(Xs))]) @ model.beta + model.y_mean
        np.testing.assert_allclose(model.predict(X), manual, rtol=1e-12, atol=1e-12)

    def test_zero_variance_column_is_safe(self) -> None:
        X = np.column_stack([np.ones(50), np.arange(50, dtype=float)])
        y = np.arange(50, dtype=float)
        model = m.fit_ridge(X, y, alpha=1.0)  # must not raise / produce NaN
        self.assertTrue(np.all(np.isfinite(model.predict(X))))

    def test_stronger_alpha_shrinks_weights(self) -> None:
        rng = np.random.default_rng(9)
        X = rng.normal(size=(100, 5))
        y = X @ np.array([1.0, 1.0, 1.0, 1.0, 1.0]) + rng.normal(scale=0.1, size=100)
        small = m.fit_ridge(X, y, alpha=0.01)
        large = m.fit_ridge(X, y, alpha=1000.0)
        self.assertLess(float(np.abs(large.beta[:-1]).sum()),
                        float(np.abs(small.beta[:-1]).sum()))


# ---------------------------------------------------------------------------
# Percentile ranks
# ---------------------------------------------------------------------------

class TestPercentileRank(unittest.TestCase):
    def test_known_values(self) -> None:
        r = m.percentile_rank(np.array([30.0, 10.0, 20.0]))
        np.testing.assert_allclose(r, [1.0, 0.0, 0.5])

    def test_range_and_monotonicity(self) -> None:
        rng = np.random.default_rng(13)
        x = rng.normal(size=500)
        r = m.percentile_rank(x)
        self.assertGreaterEqual(float(r.min()), 0.0)
        self.assertLessEqual(float(r.max()), 1.0)
        order = np.argsort(x, kind="stable")
        self.assertTrue(np.all(np.diff(r[order]) >= 0.0))

    def test_single_element(self) -> None:
        np.testing.assert_array_equal(m.percentile_rank(np.array([5.0])), [0.0])


# ---------------------------------------------------------------------------
# Exact-budget Lagrangian policy
# ---------------------------------------------------------------------------

class TestExactBudgetPolicy(unittest.TestCase):
    def test_skip_count_and_lambda_boundary(self) -> None:
        scores = np.array([0.1, 0.4, 0.2, 0.9, 0.5])
        skip_mask, lam, k = m.exact_budget_policy(scores, 0.4)
        self.assertEqual(k, 2)  # round(0.4 * 5)
        self.assertEqual(int(skip_mask.sum()), 2)
        # lowest two scores are 0.1 (idx 0) and 0.2 (idx 2)
        self.assertTrue(skip_mask[0] and skip_mask[2])
        self.assertFalse(skip_mask[1] or skip_mask[3] or skip_mask[4])
        self.assertAlmostEqual(lam, 0.5 * (0.2 + 0.4))  # boundary = 0.3

    def test_degenerate_budgets(self) -> None:
        scores = np.array([0.3, 0.1, 0.2])
        mask0, lam0, k0 = m.exact_budget_policy(scores, 0.0)
        self.assertEqual(k0, 0)
        self.assertEqual(lam0, -math.inf)
        self.assertFalse(mask0.any())
        maskn, lamn, kn = m.exact_budget_policy(scores, 1.0)
        self.assertEqual(kn, 3)
        self.assertEqual(lamn, math.inf)
        self.assertTrue(maskn.all())

    def test_realized_savings_exact(self) -> None:
        rng = np.random.default_rng(17)
        scores = rng.normal(size=1581)
        for s in m.TARGET_SAVINGS:
            mask, _, k = m.exact_budget_policy(scores, s)
            self.assertEqual(k, int(round(s * 1581)))
            self.assertAlmostEqual(k / 1581, float(mask.sum()) / 1581)
            self.assertLessEqual(abs(k / 1581 - s), 0.5 / 1581 + 1e-12)

    def test_policy_accuracy_hand_computed(self) -> None:
        y_skip = np.array([1.0, 0.0, 1.0, 0.0])
        y_esc = np.array([0.0, 1.0, 1.0, 1.0])
        skip_mask = np.array([True, True, False, False])
        # skipped -> y_skip[0:2] = [1,0]; escalated -> y_esc[2:4] = [1,1]
        self.assertAlmostEqual(m.policy_accuracy(skip_mask, y_skip, y_esc), 0.75)

    def test_accuracy_at_exact_budget_consistent(self) -> None:
        arr = synthetic_arrays(200)
        acc, mask, lam, k = m.accuracy_at_exact_budget(
            arr["scores"], arr["y_skip"], arr["y_esc"], 0.35)
        self.assertEqual(k, 70)
        self.assertAlmostEqual(acc, m.policy_accuracy(mask, arr["y_skip"], arr["y_esc"]))
        self.assertTrue(np.isfinite(lam))


# ---------------------------------------------------------------------------
# Frontier
# ---------------------------------------------------------------------------

class TestFrontier(unittest.TestCase):
    def test_endpoints_and_grid(self) -> None:
        arr = synthetic_arrays(100, seed=19)
        pts = m.lagrangian_frontier(arr["scores"], arr["y_skip"], arr["y_esc"], step=16)
        ks = [p["k_skip"] for p in pts]
        self.assertEqual(ks[0], 0)
        self.assertEqual(ks[-1], 100)
        self.assertAlmostEqual(pts[0]["accuracy"], float(arr["y_esc"].mean()))
        self.assertAlmostEqual(pts[-1]["accuracy"], float(arr["y_skip"].mean()))
        for p in pts:
            self.assertAlmostEqual(p["savings"], p["k_skip"] / 100)

    def test_matches_direct_policy(self) -> None:
        arr = synthetic_arrays(100, seed=23)
        pts = m.lagrangian_frontier(arr["scores"], arr["y_skip"], arr["y_esc"], step=25)
        for p in pts:
            if p["k_skip"] in (0, 100):
                continue
            acc, _, _, _ = m.accuracy_at_exact_budget(
                arr["scores"], arr["y_skip"], arr["y_esc"], p["k_skip"] / 100)
            self.assertAlmostEqual(p["accuracy"], acc)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

class TestBaselines(unittest.TestCase):
    def test_random_baseline_matches_analytic(self) -> None:
        arr = synthetic_arrays(1000, seed=29)
        out = m.random_escalation_baseline(
            arr["y_skip"], arr["y_esc"], skip_count=500, seed=101, replicates=200)
        self.assertAlmostEqual(
            out["accuracy_analytic"],
            0.5 * float(arr["y_skip"].mean()) + 0.5 * float(arr["y_esc"].mean()))
        # replicate mean must sit close to the analytic expectation
        self.assertLess(abs(out["accuracy_mean"] - out["accuracy_analytic"]), 0.01)
        self.assertGreater(out["accuracy_std"], 0.0)

    def test_random_baseline_deterministic(self) -> None:
        arr = synthetic_arrays(300, seed=31)
        a = m.random_escalation_baseline(arr["y_skip"], arr["y_esc"], 150, seed=5, replicates=50)
        b = m.random_escalation_baseline(arr["y_skip"], arr["y_esc"], 150, seed=5, replicates=50)
        self.assertEqual(a, b)

    def test_fixed_tau_high_direction(self) -> None:
        signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_skip = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
        y_esc = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
        out = m.fixed_tau_baseline(signal, True, 2, y_skip, y_esc)
        # escalate-when-high: skip the two LOWEST signals (1.0, 2.0)
        self.assertAlmostEqual(out["tau"], 2.0)
        self.assertAlmostEqual(out["realized_savings"], 0.4)
        # skipped idx 0,1 -> y_skip = [1,1]; escalated idx 2,3,4 -> y_esc = [1,1,1]
        self.assertAlmostEqual(out["accuracy"], 1.0)

    def test_fixed_tau_low_direction(self) -> None:
        signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_skip = np.zeros(5)
        y_esc = np.ones(5)
        out = m.fixed_tau_baseline(signal, False, 2, y_skip, y_esc)
        # escalate-when-low: skip the two HIGHEST signals (5.0, 4.0)
        self.assertAlmostEqual(out["tau"], 4.0)
        self.assertAlmostEqual(out["accuracy"], 0.6)  # 3 escalated hits / 5

    def test_oracle_is_brute_force_optimal(self) -> None:
        """Oracle accuracy equals the best achievable accuracy over all subsets."""
        rng = np.random.default_rng(37)
        n, k = 8, 3
        y_skip = (rng.random(n) < 0.5).astype(np.float64)
        y_esc = (rng.random(n) < 0.5).astype(np.float64)
        b = y_esc - y_skip
        oracle = m.oracle_policy_accuracy(b, k, y_skip, y_esc)
        best = -1.0
        for combo in itertools.combinations(range(n), k):
            mask = np.zeros(n, dtype=bool)
            mask[list(combo)] = True
            best = max(best, m.policy_accuracy(mask, y_skip, y_esc))
        self.assertAlmostEqual(oracle, best)

    def test_oracle_dominates_score_policy(self) -> None:
        arr = synthetic_arrays(400, seed=41)
        b = arr["y_esc"] - arr["y_skip"]
        for s in (0.2, 0.5, 0.8):
            k = int(round(s * 400))
            acc, _, _, _ = m.accuracy_at_exact_budget(
                arr["scores"], arr["y_skip"], arr["y_esc"], s)
            oracle = m.oracle_policy_accuracy(b, k, arr["y_skip"], arr["y_esc"])
            self.assertGreaterEqual(oracle + 1e-12, acc)


# ---------------------------------------------------------------------------
# Nested CV: determinism + leakage
# ---------------------------------------------------------------------------

class TestNestedCV(unittest.TestCase):
    def _toy(self, n: int = 240, seed: int = 43) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 6))
        b = (X[:, 0] > 0).astype(float) - (X[:, 1] > 0).astype(float)
        b = b + rng.normal(scale=0.05, size=n)
        y_skip = (rng.random(n) < 0.4).astype(np.float64)
        y_esc = np.clip(y_skip + b, 0.0, 1.0)
        return {
            "anchor": rng.normal(size=n),
            "X": X,
            "b": b,
            "y_skip": y_skip,
            "y_esc": y_esc,
            "strata": np.array([f"s{i % 4}" for i in range(n)]),
        }

    def test_deterministic(self) -> None:
        t = self._toy()
        args = (t["anchor"], t["X"], t["b"], t["y_skip"], t["y_esc"], t["strata"])
        oof1, folds1, sel1 = m.nested_oof_benefit_scores(*args, n_outer=5, n_inner=3)
        oof2, folds2, sel2 = m.nested_oof_benefit_scores(*args, n_outer=5, n_inner=3)
        np.testing.assert_array_equal(oof1, oof2)
        np.testing.assert_array_equal(folds1, folds2)
        self.assertEqual(sel1, sel2)

    def test_own_fold_labels_do_not_affect_own_scores(self) -> None:
        """Leakage test: permuting a held-out fold's labels must leave that
        fold's OOF scores bit-identical (its model trains on other folds only),
        while other folds' scores do change (sensitivity check)."""
        t = self._toy()
        oof1, folds, _ = m.nested_oof_benefit_scores(
            t["anchor"], t["X"], t["b"], t["y_skip"], t["y_esc"], t["strata"],
            n_outer=5, n_inner=3)
        rng = np.random.default_rng(99)
        idx0 = np.where(folds == 0)[0]
        perm = rng.permutation(len(idx0))
        b2 = t["b"].copy()
        ys2 = t["y_skip"].copy()
        ye2 = t["y_esc"].copy()
        b2[idx0] = t["b"][idx0][perm]
        ys2[idx0] = t["y_skip"][idx0][perm]
        ye2[idx0] = t["y_esc"][idx0][perm]
        oof2, folds2, _ = m.nested_oof_benefit_scores(
            t["anchor"], t["X"], b2, ys2, ye2, t["strata"],
            n_outer=5, n_inner=3)
        np.testing.assert_array_equal(folds, folds2)
        np.testing.assert_array_equal(oof1[idx0], oof2[idx0])  # no leakage
        rest = folds != 0
        self.assertFalse(np.allclose(oof1[rest], oof2[rest]))  # test is sensitive

    def test_beta_zero_reduces_to_anchor_ranking(self) -> None:
        """With beta=0 the score is rank01(anchor) alone (label-free gate)."""
        t = self._toy(n=120)
        oof, folds, _ = m.nested_oof_benefit_scores(
            t["anchor"], t["X"], t["b"], t["y_skip"], t["y_esc"], t["strata"],
            n_outer=4, n_inner=2, alpha_grid=(1.0,), beta_grid=(0.0,))
        for k in range(4):
            idx = np.where(folds == k)[0]
            np.testing.assert_allclose(
                oof[idx], m.percentile_rank(t["anchor"][idx]), atol=1e-12)


# ---------------------------------------------------------------------------
# End-to-end evaluate
# ---------------------------------------------------------------------------

class TestEvaluate(unittest.TestCase):
    def test_synthetic_end_to_end(self) -> None:
        rows = make_rows(120, seed=47)
        km = m.evaluate(rows, target_savings=(0.25, 0.50), random_replicates=20,
                        n_outer=3, n_inner=2)
        self.assertEqual(km["n_samples"], 120)
        self.assertEqual(sum(km["cv"]["fold_sizes"]), 120)
        self.assertEqual(len(km["cv"]["fold_sizes"]), 3)
        out = m.outcome_arrays(rows)
        self.assertAlmostEqual(km["base_accuracies"]["call2_foveac_always_skip"],
                               float(out["y_skip"].mean()))
        self.assertAlmostEqual(km["base_accuracies"]["call3_rigid035_always_escalate"],
                               float(out["y_esc"].mean()))
        for s in (0.25, 0.50):
            t = km["per_target"][f"target_{s:.2f}"]
            self.assertEqual(t["skip_count"], int(round(s * 120)))
            self.assertAlmostEqual(t["realized_savings"], t["skip_count"] / 120)
            for key in ("lagrangian", "random", "fixed_tau"):
                self.assertIn(key, t)
            acc = t["lagrangian"]["accuracy"]
            self.assertGreaterEqual(acc, 0.0)
            self.assertLessEqual(acc, 1.0)
            self.assertGreaterEqual(t["oracle_accuracy_upper_bound"] + 1e-12, acc)
            self.assertEqual(set(t["fixed_tau"].keys()), set(m.SIGNAL_COLUMNS))

    def test_real_dump_end_to_end(self) -> None:
        """Integration regression on the real 1,581-row v10 probe dump."""
        rows = m.load_samples(DATA_PATH)
        km = m.evaluate(rows, random_replicates=50)
        n = km["n_samples"]
        self.assertEqual(n, 1581)
        self.assertEqual(sum(km["cv"]["fold_sizes"]), n)
        self.assertEqual(len(km["cv"]["fold_sizes"]), m.N_OUTER_FOLDS)
        self.assertEqual(len(km["model"]["selected_params_per_outer_fold"]),
                         m.N_OUTER_FOLDS)
        for s in m.TARGET_SAVINGS:
            t = km["per_target"][f"target_{s:.2f}"]
            self.assertEqual(t["skip_count"], int(round(s * n)))
            self.assertLessEqual(abs(t["realized_savings"] - s), 0.5 / n + 1e-12)
            lag = t["lagrangian"]["accuracy"]
            # regression: the optimizer beat random escalation at every target
            self.assertGreaterEqual(lag + 1e-12, t["random"]["accuracy_analytic"])
            # and never exceeded the GT oracle upper bound
            self.assertLessEqual(lag, t["oracle_accuracy_upper_bound"] + 1e-12)
            self.assertAlmostEqual(
                t["lagrangian"]["mean_calls_per_sample"],
                m.MANDATORY_CALLS + t["lagrangian"]["escalation_rate"])


# ---------------------------------------------------------------------------
# metrics.json document shape
# ---------------------------------------------------------------------------

class TestMetricsDocument(unittest.TestCase):
    def test_exact_top_level_keys(self) -> None:
        rows = make_rows(10, seed=53)
        doc = m.build_metrics({"n_samples": 10}, test_exit=0,
                              tests_passed=7, tests_failed=0, rows=rows)
        self.assertEqual(set(doc.keys()), REQUIRED_TOP_KEYS)
        self.assertEqual(doc["job_id"], "v12_07_ff_cv_budget_dp")
        self.assertEqual(doc["subcat"], "foveafocus_cv")
        self.assertEqual(doc["title"],
                         "5-fold CV Lagrangian/budget-constrained call optimizer")
        self.assertIsInstance(doc["test_exit"], int)
        self.assertIsInstance(doc["tests_passed"], int)
        self.assertIsInstance(doc["tests_failed"], int)
        self.assertIsInstance(doc["leakage_check"], str)
        self.assertIsInstance(doc["notes"], str)
        self.assertIn("groundcascade_reproduction", doc["key_metrics"])

    def test_groundcascade_reproduction_values(self) -> None:
        rows = m.load_samples(DATA_PATH)
        repro = m.groundcascade_reproduction(rows)
        self.assertEqual([p["tau"] for p in repro], [15.0, 25.0, 40.0])
        for p in repro:
            self.assertGreaterEqual(p["savings"], 0.0)
            self.assertLessEqual(p["savings"], 1.0)
            self.assertGreaterEqual(p["accuracy"], 0.0)
            self.assertLessEqual(p["accuracy"], 1.0)
        # documented v10 forensics values (spec sanity check, loose tolerance)
        self.assertAlmostEqual(repro[0]["savings"], 0.245, delta=0.01)
        self.assertAlmostEqual(repro[0]["accuracy"], 0.3915, delta=0.01)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> int:
    """Run the full suite, print a PASS/FAIL summary, write test_results.json."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    failed = len(result.failures) + len(result.errors)
    passed = result.testsRun - failed
    test_exit = 0 if result.wasSuccessful() else 1

    out_path = HERE / "test_results.json"
    out_path.write_text(json.dumps({
        "test_exit": int(test_exit),
        "tests_passed": int(passed),
        "tests_failed": int(failed),
        "tests_run": int(result.testsRun),
    }, indent=2) + "\n", encoding="utf-8")

    print()
    if test_exit == 0:
        print(f"PASS: all {passed} tests passed (exit 0); wrote {out_path}")
    else:
        print(f"FAIL: {passed} passed, {failed} failed (exit {test_exit}); wrote {out_path}")
    return test_exit


if __name__ == "__main__":
    raise SystemExit(main())
