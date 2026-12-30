#!/usr/bin/env python3
"""Deterministic unit tests for ff_router.py (v12_04_ff_cv_peak_margin).

Run with:
    ./training/.venv/bin/python test_module.py

No pytest dependency: plain unittest + a final machine-readable TESTSUMMARY line.
Exit code 0 iff every test passes.  All tests are synthetic and fast (<10 s);
the only read-only touch of the real JSONL is one skipUnless-guarded loader test.
Temporary files are created inside the current working directory only.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ff_router as R  # noqa: E402

INF = float("inf")


# ---------------------------------------------------------------------------
# Synthetic data helpers (deterministic)
# ---------------------------------------------------------------------------

def make_row(pc, pm, en, s1, r, f, d_r=100.0, d_f=200.0, idx=0):
    """One synthetic per-sample row with all required fields."""
    return {
        "idx": idx,
        "s1_peak_conf": float(pc),
        "s1_peak_margin_r1": float(pm),
        "s1_entropy_norm": float(en),
        "s1_hit_unified": bool(s1),
        "p2_035_hit_uni": bool(r),
        "p2_foveac_hit_uni": bool(f),
        "dist_s1_rigid035": float(d_r),
        "dist_s1_foveac": float(d_f),
    }


def make_separable_samples(n: int, seed: int = 7) -> list[dict]:
    """Synthetic set where the skip gate has something real to learn.

    Mixture of two regimes (40/60):
      * confident: pc~U(0.70,1), pm~U(0.60,1), en~U(0,0.30); Pass-1 right
        w.p. 0.95, rigid035 right w.p. 0.90 -> skipping is accuracy-positive.
      * ambiguous: pc~U(0,0.65), pm~U(0,0.55), en~U(0.35,1); Pass-1 right
        w.p. 0.10, rigid035 right w.p. 0.90 -> never skip.
    foveac is right w.p. 0.70 everywhere (weaker branch, as in the real data).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        if rng.uniform() < 0.40:  # confident regime
            pc = float(rng.uniform(0.70, 1.0))
            pm = float(rng.uniform(0.60, 1.0))
            en = float(rng.uniform(0.0, 0.30))
            s1 = bool(rng.uniform() < 0.95)
            r = bool(rng.uniform() < 0.90)
        else:                     # ambiguous regime
            pc = float(rng.uniform(0.0, 0.65))
            pm = float(rng.uniform(0.0, 0.55))
            en = float(rng.uniform(0.35, 1.0))
            s1 = bool(rng.uniform() < 0.10)
            r = bool(rng.uniform() < 0.90)
        f = bool(rng.uniform() < 0.70)
        rows.append(make_row(pc, pm, en, s1, r, f,
                             d_r=float(rng.uniform(0, 500)),
                             d_f=float(rng.uniform(0, 500)), idx=i))
    return rows


# ---------------------------------------------------------------------------
# Stage-1 skip gate / Stage-2 router decision logic
# ---------------------------------------------------------------------------

class TestRouteAction(unittest.TestCase):
    def test_skip_when_ultra_confident(self):
        cfg = R.RouterConfig(skip_conf=0.7, skip_margin=0.5, skip_entropy=0.3)
        sig = R.PeakSignals(peak_conf=0.9, peak_margin_r1=0.8, entropy_norm=0.1)
        self.assertEqual(R.route_action(sig, cfg), R.Action.SKIP)

    def test_skip_gate_requires_all_three_signals(self):
        cfg = R.RouterConfig(skip_conf=0.7, skip_margin=0.5, skip_entropy=0.3)
        base = dict(peak_conf=0.9, peak_margin_r1=0.8, entropy_norm=0.1)
        # Each signal alone failing must veto the skip.
        for bad in (
            dict(base, peak_conf=0.69),       # conf too low
            dict(base, peak_margin_r1=0.49),  # margin too low
            dict(base, entropy_norm=0.31),    # entropy too high
        ):
            self.assertNotEqual(R.route_action(R.PeakSignals(**bad), cfg), R.Action.SKIP)
        # Boundary values are inclusive for the skip gate (>= / <=).
        edge = R.PeakSignals(peak_conf=0.7, peak_margin_r1=0.5, entropy_norm=0.3)
        self.assertEqual(R.route_action(edge, cfg), R.Action.SKIP)

    def test_rigid035_is_default_branch(self):
        cfg = R.RouterConfig()  # all sentinels: never skip, never foveac, never both
        sig = R.PeakSignals(peak_conf=0.2, peak_margin_r1=0.1, entropy_norm=0.8)
        self.assertEqual(R.route_action(sig, cfg), R.Action.RIGID035)

    def test_route_foveac_low_conf_low_margin(self):
        cfg = R.RouterConfig(route_conf=0.30, route_margin=0.40)
        low = R.PeakSignals(peak_conf=0.10, peak_margin_r1=0.10, entropy_norm=0.5)
        self.assertEqual(R.route_action(low, cfg), R.Action.FOVEAC)
        # Margin too high -> rigid035 (strict < on margin).
        hi_m = R.PeakSignals(peak_conf=0.10, peak_margin_r1=0.40, entropy_norm=0.5)
        self.assertEqual(R.route_action(hi_m, cfg), R.Action.RIGID035)
        # Conf too high -> rigid035.
        hi_c = R.PeakSignals(peak_conf=0.30, peak_margin_r1=0.10, entropy_norm=0.5)
        self.assertEqual(R.route_action(hi_c, cfg), R.Action.RIGID035)

    def test_both_takes_precedence_over_foveac(self):
        cfg = R.RouterConfig(both_conf=0.20, route_conf=0.30, route_margin=0.40)
        sig = R.PeakSignals(peak_conf=0.10, peak_margin_r1=0.10, entropy_norm=0.5)
        self.assertEqual(R.route_action(sig, cfg), R.Action.BOTH)

    def test_never_skip_sentinel(self):
        cfg = R.RouterConfig(skip_conf=INF)  # pc >= inf is always False
        sig = R.PeakSignals(peak_conf=1.0, peak_margin_r1=1.0, entropy_norm=0.0)
        self.assertNotEqual(R.route_action(sig, cfg), R.Action.SKIP)

    def test_skip_all_sentinel(self):
        cfg = R.RouterConfig(skip_conf=0.0, skip_margin=0.0, skip_entropy=INF)
        for pc, pm, en in ((0.0, 0.0, 1.0), (0.5, 0.5, 0.5), (1.0, 1.0, 0.0)):
            self.assertEqual(
                R.route_action(R.PeakSignals(pc, pm, en), cfg), R.Action.SKIP
            )

    def test_signals_from_row_reads_only_signal_fields(self):
        # A row with ONLY the three signal keys must be sufficient (zero-GT).
        row = {"s1_peak_conf": 0.5, "s1_peak_margin_r1": 0.4, "s1_entropy_norm": 0.3}
        sig = R.PeakSignals.from_row(row)
        self.assertEqual((sig.peak_conf, sig.peak_margin_r1, sig.entropy_norm), (0.5, 0.4, 0.3))
        # Missing signal key -> KeyError (GT keys cannot substitute).
        with self.assertRaises(KeyError):
            R.PeakSignals.from_row({"s1_peak_conf": 0.5, "s1_hit_unified": True})


class TestArbitration(unittest.TestCase):
    def test_closer_to_s1_wins(self):
        self.assertEqual(R.arbitrate_both(10.0, 50.0), R.Action.RIGID035)
        self.assertEqual(R.arbitrate_both(50.0, 10.0), R.Action.FOVEAC)

    def test_tie_breaks_to_rigid035(self):
        self.assertEqual(R.arbitrate_both(25.0, 25.0), R.Action.RIGID035)


# ---------------------------------------------------------------------------
# Call accounting and offline scoring
# ---------------------------------------------------------------------------

class TestEvaluation(unittest.TestCase):
    def test_calls_per_action(self):
        self.assertEqual(R.CALLS_PER_ACTION[R.Action.SKIP], 1)
        self.assertEqual(R.CALLS_PER_ACTION[R.Action.FOVEAC], 2)
        self.assertEqual(R.CALLS_PER_ACTION[R.Action.RIGID035], 2)
        self.assertEqual(R.CALLS_PER_ACTION[R.Action.BOTH], 3)

    def test_calls_accounting_hand_computed(self):
        # 4 samples routed to SKIP, FOVEAC, RIGID035, BOTH respectively.
        cfg = R.RouterConfig(skip_conf=0.8, skip_margin=0.8, skip_entropy=0.2,
                             both_conf=0.1, route_conf=0.5, route_margin=0.5)
        rows = [
            make_row(0.9, 0.9, 0.1, 1, 1, 1),   # SKIP      -> 1 call
            make_row(0.3, 0.3, 0.5, 0, 1, 1),   # FOVEAC    -> 2 calls
            make_row(0.6, 0.6, 0.5, 0, 1, 0),   # RIGID035  -> 2 calls
            make_row(0.05, 0.9, 0.5, 0, 1, 0),  # BOTH      -> 3 calls
        ]
        ev = R.evaluate_config(rows, cfg)
        self.assertEqual(ev.action_counts,
                         {"skip": 1, "foveac": 1, "rigid035": 1, "both": 1})
        self.assertAlmostEqual(ev.calls_per_sample, (1 + 2 + 2 + 3) / 4.0)
        # Expected calls formula: E[calls] = 1 + P(not skip) + P(both).
        self.assertAlmostEqual(ev.calls_per_sample, 1.0 + 0.75 + 0.25)

    def test_accuracy_hand_computed(self):
        cfg = R.RouterConfig(skip_conf=0.8, skip_margin=0.8, skip_entropy=0.2,
                             both_conf=0.1, route_conf=0.5, route_margin=0.5)
        rows = [
            make_row(0.9, 0.9, 0.1, s1=1, r=0, f=0, d_r=5.0, d_f=50.0),   # SKIP, hit
            make_row(0.3, 0.3, 0.5, s1=0, r=0, f=1),                      # FOVEAC, hit
            make_row(0.6, 0.6, 0.5, s1=0, r=0, f=1),                      # RIGID035, miss
            make_row(0.05, 0.9, 0.5, s1=0, r=1, f=0, d_r=5.0, d_f=50.0),  # BOTH->rigid, hit
            make_row(0.05, 0.9, 0.5, s1=0, r=0, f=1, d_r=90.0, d_f=5.0),  # BOTH->fovea, hit
        ]
        ev = R.evaluate_config(rows, cfg)
        self.assertAlmostEqual(ev.accuracy, 4.0 / 5.0)
        self.assertAlmostEqual(ev.calls_per_sample, (1 + 2 + 2 + 3 + 3) / 5.0)
        self.assertAlmostEqual(ev.skip_fraction, 0.2)
        self.assertAlmostEqual(ev.skipped_accuracy, 1.0)

    def test_evaluate_empty_raises(self):
        with self.assertRaises(ValueError):
            R.evaluate_config([], R.RouterConfig())


# ---------------------------------------------------------------------------
# Fitting (supervised, train-only)
# ---------------------------------------------------------------------------

class TestFit(unittest.TestCase):
    def test_fit_recovers_skip_rule_on_separable_data(self):
        rows = make_separable_samples(600, seed=11)
        fit = R.fit_config(rows, lam=0.05)
        ev = R.evaluate_config(rows, fit.config)
        # The gate must actually skip a non-trivial fraction (confident regime
        # is 40% of the mixture)...
        self.assertGreater(ev.skip_fraction, 0.20)
        self.assertLess(ev.skip_fraction, 0.60)
        # ...and skipping must be accuracy-positive here (confident => s1 right).
        self.assertGreaterEqual(ev.accuracy, 0.85)
        self.assertLess(ev.calls_per_sample, 1.95)
        # Skipped samples are exactly the high-confidence ones (gate precision).
        self.assertGreaterEqual(ev.skipped_accuracy, 0.85)

    def test_fit_generalizes_to_fresh_sample(self):
        train = make_separable_samples(600, seed=11)
        test = make_separable_samples(400, seed=99)
        fit = R.fit_config(train, lam=0.05)
        ev = R.evaluate_config(test, fit.config)
        self.assertGreaterEqual(ev.accuracy, 0.80)
        self.assertLess(ev.calls_per_sample, 1.95)

    def test_fit_deterministic(self):
        rows = make_separable_samples(300, seed=3)
        f1 = R.fit_config(rows, lam=0.1)
        f2 = R.fit_config(rows, lam=0.1)
        self.assertEqual(f1.config, f2.config)
        self.assertEqual(f1.objective, f2.objective)

    def test_fit_lambda_monotone_calls(self):
        # Larger lambda must not increase the fitted call count (weaker
        # accuracy pressure => weakly fewer calls), on this synthetic set.
        rows = make_separable_samples(400, seed=5)
        calls = [R.fit_config(rows, lam=lam).train_calls_per_sample
                 for lam in (0.0, 0.1, 0.5, 2.0)]
        for a, b in zip(calls, calls[1:]):
            self.assertGreaterEqual(a + 1e-12, b)

    def test_fit_rejects_negative_lambda(self):
        with self.assertRaises(ValueError):
            R.fit_config(make_separable_samples(50), lam=-0.1)

    def test_fit_extreme_lambdas(self):
        rows = make_separable_samples(300, seed=13)
        huge = R.fit_config(rows, lam=1e6)
        self.assertAlmostEqual(huge.train_calls_per_sample, 1.0)  # skip everything
        zero = R.fit_config(rows, lam=0.0)
        self.assertGreaterEqual(zero.train_accuracy, huge.train_accuracy)


# ---------------------------------------------------------------------------
# Fold assignment and strict CV / leakage
# ---------------------------------------------------------------------------

class TestFolds(unittest.TestCase):
    def test_folds_deterministic(self):
        f1 = R.make_folds(100, n_folds=5, seed=123)
        f2 = R.make_folds(100, n_folds=5, seed=123)
        np.testing.assert_array_equal(f1, f2)

    def test_folds_seed_sensitivity(self):
        f1 = R.make_folds(200, n_folds=5, seed=1)
        f2 = R.make_folds(200, n_folds=5, seed=2)
        self.assertFalse(np.array_equal(f1, f2))

    def test_folds_disjoint_covering_balanced(self):
        n, k = 1581, 5
        folds = R.make_folds(n, n_folds=k, seed=R.DEFAULT_SEED)
        self.assertEqual(sorted(np.unique(folds).tolist()), list(range(k)))
        counts = np.bincount(folds, minlength=k)
        self.assertEqual(int(counts.sum()), n)
        self.assertLessEqual(int(counts.max()) - int(counts.min()), 1)

    def test_folds_invalid_args(self):
        with self.assertRaises(ValueError):
            R.make_folds(0)
        with self.assertRaises(ValueError):
            R.make_folds(10, n_folds=1)
        with self.assertRaises(ValueError):
            R.make_folds(10, n_folds=11)


class TestCrossValidation(unittest.TestCase):
    def test_fixed_config_decisions_invariant_to_gt(self):
        """At a FIXED config, routing decisions/calls never depend on GT flags.

        Flipping every GT hit flag must leave action counts, skip fraction and
        calls untouched; only the offline accuracy score may change.  (The
        supervised *fit* legitimately uses train-fold GT — that is training,
        not inference-time peeking; see the held-out-fold test below.)
        """
        rows = make_separable_samples(150, seed=21)
        cfg = R.RouterConfig(skip_conf=0.65, skip_margin=0.6, skip_entropy=0.4,
                             route_conf=0.3, route_margin=0.35, both_conf=0.08)
        ev1 = R.evaluate_config(rows, cfg)
        mutated = [dict(r, s1_hit_unified=not r["s1_hit_unified"],
                        p2_035_hit_uni=not r["p2_035_hit_uni"],
                        p2_foveac_hit_uni=not r["p2_foveac_hit_uni"]) for r in rows]
        ev2 = R.evaluate_config(mutated, cfg)
        self.assertEqual(ev1.action_counts, ev2.action_counts)
        self.assertAlmostEqual(ev1.calls_per_sample, ev2.calls_per_sample)
        self.assertAlmostEqual(ev1.skip_fraction, ev2.skip_fraction)
        self.assertNotAlmostEqual(ev1.accuracy, ev2.accuracy)  # scoring did change

    def test_cv_fold_config_invariant_to_heldout_gt(self):
        """The config used to route fold k is fit without fold k's GT.

        Mutating ONLY fold-0 GT must leave (a) the config fitted on folds 1-4
        and (b) the OOF routing decisions on fold 0 bit-identical, while the
        fold-0 accuracy score changes (GT is used for scoring only).
        """
        rows = make_separable_samples(150, seed=31)
        lambdas = [0.1]
        cv1 = R.five_fold_cv(rows, lambdas, n_folds=5, seed=77)
        folds = cv1.folds
        mutated = [dict(r) for r in rows]
        for i, r in enumerate(mutated):
            if folds[i] == 0:  # flip GT of held-out fold 0 only
                r["s1_hit_unified"] = not r["s1_hit_unified"]
                r["p2_035_hit_uni"] = not r["p2_035_hit_uni"]
                r["p2_foveac_hit_uni"] = not r["p2_foveac_hit_uni"]
        cv2 = R.five_fold_cv(mutated, lambdas, n_folds=5, seed=77)
        # Config fitted on folds 1-4 (used to route fold 0) must be identical.
        self.assertEqual(cv1.points[0].configs[0], cv2.points[0].configs[0])
        # OOF decisions on fold 0 must be identical.
        mask = folds == 0
        np.testing.assert_array_equal(
            cv1.oof_actions[0][mask], cv2.oof_actions[0][mask]
        )
        # ...but fold-0 scored accuracy changes (GT flipped).
        self.assertNotAlmostEqual(cv1.points[0].per_fold_accuracy[0],
                                  cv2.points[0].per_fold_accuracy[0])

    def test_cv_end_to_end_synthetic(self):
        rows = make_separable_samples(250, seed=41)
        lambdas = [0.0, 0.05, 1e6]
        cv = R.five_fold_cv(rows, lambdas, n_folds=5, seed=77)
        self.assertEqual(cv.oof_actions.shape, (len(lambdas), len(rows)))
        by_lam = {p.lam: p for p in cv.points}
        # Huge lambda -> skip-all policy: 1 call/sample, accuracy == Pass-1 acc.
        s1_acc = float(np.mean([r["s1_hit_unified"] for r in rows]))
        self.assertAlmostEqual(by_lam[1e6].calls_per_sample, 1.0)
        self.assertAlmostEqual(by_lam[1e6].accuracy, s1_acc)
        # Small lambda -> gate skips confident samples: high acc, < 2 calls.
        self.assertGreaterEqual(by_lam[0.0].accuracy, 0.85)
        self.assertLess(by_lam[0.0].calls_per_sample, 1.95)
        self.assertGreaterEqual(by_lam[0.05].accuracy, 0.85)
        # Every sample is scored exactly once per lambda (OOF pooling).
        for p in cv.points:
            self.assertEqual(sum(p.action_counts.values()), len(rows))
        # Curve is sorted by calls and spans the call range.
        curve = cv.curve()
        calls = [c["calls_per_sample"] for c in curve]
        self.assertEqual(calls, sorted(calls))
        self.assertAlmostEqual(min(calls), 1.0)
        self.assertLessEqual(max(calls), 3.0)

    def test_cv_deterministic(self):
        rows = make_separable_samples(120, seed=51)
        cv1 = R.five_fold_cv(rows, [0.1, 0.3], n_folds=5, seed=77)
        cv2 = R.five_fold_cv(rows, [0.1, 0.3], n_folds=5, seed=77)
        np.testing.assert_array_equal(cv1.oof_actions, cv2.oof_actions)
        for p1, p2 in zip(cv1.points, cv2.points):
            self.assertEqual(p1.to_dict(), p2.to_dict())


# ---------------------------------------------------------------------------
# Baselines, random-gate counterfactual, serialization, schema
# ---------------------------------------------------------------------------

class TestBaselinesAndUtils(unittest.TestCase):
    def test_baselines_hand_computed(self):
        rows = [
            make_row(0.5, 0.5, 0.5, s1=1, r=1, f=0, d_r=1.0, d_f=2.0),
            make_row(0.5, 0.5, 0.5, s1=0, r=1, f=1, d_r=3.0, d_f=1.0),
            make_row(0.5, 0.5, 0.5, s1=0, r=0, f=1, d_r=2.0, d_f=2.0),
            make_row(0.5, 0.5, 0.5, s1=0, r=0, f=0, d_r=9.0, d_f=1.0),
        ]
        b = R.compute_baselines(rows)
        self.assertAlmostEqual(b["s1_only"]["accuracy"], 0.25)
        self.assertAlmostEqual(b["always_rigid035"]["accuracy"], 0.5)
        self.assertAlmostEqual(b["always_foveac"]["accuracy"], 0.5)
        # closer-to-s1 arbitration: rows pick rigid, fovea, rigid(tie), fovea
        # -> hits: r=1, f=1, r=0, f=0 -> 2/4
        self.assertAlmostEqual(
            b["always_both_closer_to_s1_arbitration"]["accuracy"], 0.5
        )
        # oracle union: r|f = 1,1,1,0 -> 3/4
        self.assertAlmostEqual(
            b["oracle_union_rigid035_or_foveac_NOT_DEPLOYABLE"]["accuracy"], 0.75
        )
        self.assertEqual(b["s1_only"]["calls_per_sample"], 1.0)
        self.assertEqual(b["always_rigid035"]["calls_per_sample"], 2.0)
        self.assertAlmostEqual(
            b["always_rigid035"]["est_ms_per_sample"], 2.0 * R.MS_PER_FORWARD
        )

    def test_random_gate_baseline_extremes_and_determinism(self):
        rows = make_separable_samples(200, seed=61)
        cfg = R.RouterConfig()  # never skip; all non-skipped -> rigid035
        r0 = R.random_gate_baseline(rows, cfg, 0.0, n_draws=5, seed=1)
        r0b = R.random_gate_baseline(rows, cfg, 0.0, n_draws=5, seed=1)
        self.assertEqual(r0, r0b)  # deterministic
        s1_acc = float(np.mean([r["s1_hit_unified"] for r in rows]))
        r_acc = float(np.mean([r["p2_035_hit_uni"] for r in rows]))
        self.assertAlmostEqual(r0["mean_accuracy"], r_acc)       # skip nobody
        r1 = R.random_gate_baseline(rows, cfg, 1.0, n_draws=5, seed=1)
        self.assertAlmostEqual(r1["mean_accuracy"], s1_acc)      # skip everybody
        self.assertAlmostEqual(r1["calls_per_sample"], 1.0)
        r_half = R.random_gate_baseline(rows, cfg, 0.5, n_draws=40, seed=1)
        self.assertAlmostEqual(r_half["mean_accuracy"], 0.5 * (s1_acc + r_acc), places=2)
        with self.assertRaises(ValueError):
            R.random_gate_baseline(rows, cfg, 1.5)

    def test_config_serialization_roundtrip(self):
        cfg = R.RouterConfig(skip_conf=INF, skip_margin=0.4, skip_entropy=0.25,
                             route_conf=0.15, route_margin=INF, both_conf=0.0)
        d = cfg.to_dict()
        json.dumps(d)  # must be JSON-safe
        self.assertEqual(R.RouterConfig.from_dict(d), cfg)
        self.assertEqual(R.RouterConfig.from_dict(R.RouterConfig().to_dict()),
                         R.RouterConfig())
        self.assertEqual(cfg.param_count, 6)

    def test_validate_metrics_dict(self):
        good = {
            "job_id": R.JOB_ID, "subcat": "foveafocus_cv", "title": "t",
            "test_exit": 0, "tests_passed": 3, "tests_failed": 0,
            "key_metrics": {}, "leakage_check": "x", "notes": "y",
        }
        self.assertEqual(R.validate_metrics_dict(good), [])
        bad = dict(good)
        del bad["notes"]
        bad["test_exit"] = 1
        bad["tests_failed"] = 2
        bad["key_metrics"] = []
        errs = R.validate_metrics_dict(bad)
        self.assertTrue(any("notes" in e for e in errs))
        self.assertTrue(any("test_exit" in e for e in errs))
        self.assertTrue(any("tests_failed" in e for e in errs))
        self.assertTrue(any("key_metrics" in e for e in errs))
        wrong_id = dict(good, job_id="nope")
        self.assertTrue(R.validate_metrics_dict(wrong_id))


# ---------------------------------------------------------------------------
# Loader (real read-only JSONL when present + synthetic rejection cases)
# ---------------------------------------------------------------------------

class TestLoader(unittest.TestCase):
    def _write_tmp(self, text: str) -> str:
        fd, path = tempfile.mkstemp(dir=".", prefix="._test_", suffix=".jsonl")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        self.addCleanup(lambda: os.path.exists(path) and os.remove(path))
        return path

    def test_load_rejects_missing_field(self):
        row = make_row(0.5, 0.5, 0.5, 1, 1, 1)
        del row["s1_peak_margin_r1"]
        path = self._write_tmp(json.dumps(row) + "\n")
        with self.assertRaises(ValueError):
            R.load_samples(path)

    def test_load_rejects_out_of_range_signal(self):
        path = self._write_tmp(json.dumps(make_row(1.5, 0.5, 0.5, 1, 1, 1)) + "\n")
        with self.assertRaises(ValueError):
            R.load_samples(path)

    def test_load_rejects_empty(self):
        path = self._write_tmp("\n\n")
        with self.assertRaises(ValueError):
            R.load_samples(path)

    def test_load_roundtrip_synthetic(self):
        rows = [make_row(0.1 * i, 0.2, 0.3, i % 2, 1, 0, idx=i) for i in range(1, 6)]
        path = self._write_tmp("".join(json.dumps(r) + "\n" for r in rows))
        loaded = R.load_samples(path)
        self.assertEqual(len(loaded), 5)
        self.assertEqual(loaded[0]["idx"], 1)

    @unittest.skipUnless(R.DEFAULT_DATA_PATH.is_file(), "reference JSONL not present")
    def test_load_real_reference_jsonl(self):
        rows = R.load_samples(R.DEFAULT_DATA_PATH)
        self.assertEqual(len(rows), 1581)
        for r in rows[:50]:
            sig = R.PeakSignals.from_row(r)
            self.assertTrue(0.0 <= sig.peak_conf <= 1.0)
            self.assertTrue(0.0 <= sig.peak_margin_r1 <= 1.0)
            self.assertTrue(0.0 <= sig.entropy_norm <= 1.0)
        # Known v10_grpo reference numbers (from V10_FORENSICS_AND_V11_SPEC.md).
        s1_acc = float(np.mean([r["s1_hit_unified"] for r in rows]))
        r_acc = float(np.mean([r["p2_035_hit_uni"] for r in rows]))
        self.assertAlmostEqual(s1_acc, 0.1411, places=3)
        self.assertAlmostEqual(r_acc, 0.3852, places=3)


# ---------------------------------------------------------------------------
# Main: unittest runner + machine-readable summary
# ---------------------------------------------------------------------------

def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    failed = len(result.failures) + len(result.errors)
    skipped = len(result.skipped)
    passed = result.testsRun - failed - skipped
    summary = {"run": result.testsRun, "passed": passed, "failed": failed, "skipped": skipped}
    print(f"TESTSUMMARY {json.dumps(summary)}")
    if result.wasSuccessful():
        print(f"PASS: {passed}/{result.testsRun} tests passed"
              + (f" ({skipped} skipped)" if skipped else ""))
        return 0
    print(f"FAIL: {failed} failed, {passed} passed, {skipped} skipped")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
