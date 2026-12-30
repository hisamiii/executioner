#!/usr/bin/env python3
"""Deterministic unit tests for groundcascade_cv.py (job v12_01_ff_cv_tau).

Runs with the project venv python, no pytest required:

    ./training/.venv/bin/python test_module.py

Uses stdlib unittest only. Exit code 0 iff every test passes (skips are
allowed and reported). Writes test_report.json next to this script for the
``groundcascade_cv.py finalize`` step. All tests are deterministic and fast
(< 10 s on CPU); tests that need the frozen reference JSONL skip cleanly if
it is unavailable.
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import groundcascade_cv as gc  # noqa: E402

WORK_DIR = Path(__file__).resolve().parent
DATA_PATH = Path(gc.DEFAULT_DATA_PATH)
DATA_EXISTS = DATA_PATH.exists()
METRICS_PATH = WORK_DIR / "metrics.json"

SKIP_NO_DATA = unittest.skipUnless(DATA_EXISTS, f"reference data missing: {DATA_PATH}")
SKIP_NO_METRICS = unittest.skipUnless(METRICS_PATH.exists(), "metrics.json not finalized yet")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_rec(
    idx: int,
    dist: float,
    foveac_hit: bool,
    r035_hit: bool,
    ui_type: str = "text",
    area_bucket: str = "medium_2000_10000",
    s1_hit: bool = False,
    dt_s: float = 1.0,
    reused: bool = False,
) -> dict:
    """Build a minimal synthetic record with the keys the module requires."""
    return {
        "idx": idx,
        "ui_type": ui_type,
        "area_bucket": area_bucket,
        "dist_s1_foveac": float(dist),
        "p2_foveac_hit_uni": bool(foveac_hit),
        "p2_035_hit_uni": bool(r035_hit),
        "s1_hit_unified": bool(s1_hit),
        "dt_s": float(dt_s),
        "fovea_reused_top1": bool(reused),
    }


def make_selection_dataset() -> list[dict]:
    """Synthetic 1000-record dataset with a known argmax/one-SE divergence.

    Group layout (dist, foveac_hit, r035_hit, count):
      A: (10,  T, F, 400)   agree->hit,  disagree->miss
      B: (100, T, T, 400)   always hit
      C: (200, mixed, mixed, 100)  foveac hit rate 49%, r035 hit rate 51%
      D: (300, F, T, 100)   agree->miss, disagree->hit

    Accuracy by region: tau<10 -> 0.551; [10,100) -> 0.951 (agreed 400);
    [100,200) -> 0.951 (agreed 800); [200,300) -> 0.949 (agreed 900);
    >=300 -> 0.849 (agreed 1000). best=0.951, SE~=0.00682, so the one-SE
    rule additionally admits tau=200 (0.949) and prefers its higher savings.
    """
    recs: list[dict] = []
    idx = 0
    for _ in range(400):  # A
        recs.append(make_rec(idx, 10.0, True, False)); idx += 1
    for _ in range(400):  # B
        recs.append(make_rec(idx, 100.0, True, True)); idx += 1
    for i in range(100):  # C: foveac hit iff i<49, r035 hit iff i<51
        recs.append(make_rec(idx, 200.0, i < 49, i < 51)); idx += 1
    for _ in range(100):  # D
        recs.append(make_rec(idx, 300.0, False, True)); idx += 1
    return recs


def make_cv_dataset(n_per_stratum: int = 50) -> list[dict]:
    """Synthetic dataset spanning all 8 (ui_type, area_bucket) strata."""
    ui_types = ["icon", "text"]
    buckets = ["tiny_lt500", "small_500_2000", "medium_2000_10000", "large_gt10000"]
    recs: list[dict] = []
    idx = 0
    for ui in ui_types:
        for bucket in buckets:
            for j in range(n_per_stratum):
                dist = float((idx * 37 + j * 11) % 250 + 1)
                recs.append(
                    make_rec(
                        idx,
                        dist,
                        foveac_hit=(idx % 3 == 0),
                        r035_hit=(idx % 4 == 0),
                        ui_type=ui,
                        area_bucket=bucket,
                        s1_hit=(idx % 7 == 0),
                        dt_s=1.0 + (idx % 5) * 0.1,
                        reused=(idx % 2 == 0),
                    )
                )
                idx += 1
    return recs


# ---------------------------------------------------------------------------
# Fold assignment
# ---------------------------------------------------------------------------

class TestFoldAssignment(unittest.TestCase):
    def setUp(self) -> None:
        self.records = make_cv_dataset()

    def test_partition_disjoint_and_complete(self) -> None:
        folds = gc.assign_folds(self.records)
        self.assertEqual(len(folds), gc.N_FOLDS)
        flat = [i for fold in folds for i in fold]
        self.assertEqual(len(flat), len(self.records))
        self.assertEqual(sorted(flat), list(range(len(self.records))))

    def test_deterministic_same_seed(self) -> None:
        a = gc.assign_folds(self.records, seed=123)
        b = gc.assign_folds(self.records, seed=123)
        self.assertEqual(a, b)

    def test_different_seed_changes_assignment(self) -> None:
        a = gc.assign_folds(self.records, seed=1)
        b = gc.assign_folds(self.records, seed=2)
        self.assertNotEqual(a, b)

    def test_stratification_round_robin_invariant(self) -> None:
        """Each fold gets floor(s/K) or ceil(s/K) members of each stratum."""
        n_folds = gc.N_FOLDS
        folds = gc.assign_folds(self.records)
        strata: dict[tuple[str, str], int] = {}
        for rec in self.records:
            key = gc.stratum_of(rec)
            strata[key] = strata.get(key, 0) + 1
        for key, total in strata.items():
            lo, hi = total // n_folds, -(-total // n_folds)
            for fold in folds:
                count = sum(1 for i in fold if gc.stratum_of(self.records[i]) == key)
                self.assertIn(count, (lo, hi), f"stratum {key} fold count {count}")

    def test_every_fold_contains_every_stratum(self) -> None:
        folds = gc.assign_folds(self.records)
        all_strata = {gc.stratum_of(r) for r in self.records}
        for fold in folds:
            fold_strata = {gc.stratum_of(self.records[i]) for i in fold}
            self.assertEqual(fold_strata, all_strata)

    def test_fold_size_balance(self) -> None:
        folds = gc.assign_folds(self.records)
        sizes = [len(f) for f in folds]
        self.assertLessEqual(max(sizes) - min(sizes), 2)

    def test_assignment_ignores_labels_and_dist(self) -> None:
        """Flipping every label/dist must not change fold assignment."""
        poisoned = []
        for rec in self.records:
            p = dict(rec)
            p["p2_foveac_hit_uni"] = not p["p2_foveac_hit_uni"]
            p["p2_035_hit_uni"] = not p["p2_035_hit_uni"]
            p["s1_hit_unified"] = not p["s1_hit_unified"]
            p["dist_s1_foveac"] = p["dist_s1_foveac"] + 10000.0
            poisoned.append(p)
        self.assertEqual(
            gc.assign_folds(self.records), gc.assign_folds(poisoned)
        )

    def test_invalid_n_folds_raises(self) -> None:
        with self.assertRaises(ValueError):
            gc.assign_folds(self.records, n_folds=1)

    def test_stratum_smaller_than_folds_raises(self) -> None:
        recs = [make_rec(0, 1.0, True, False, ui_type="icon", area_bucket="tiny_lt500")]
        recs += [make_rec(i + 1, 1.0, True, False) for i in range(10)]
        with self.assertRaises(ValueError):
            gc.assign_folds(recs, n_folds=5)

    @SKIP_NO_DATA
    def test_real_data_fold_sizes_and_strata(self) -> None:
        records = gc.load_records(DATA_PATH)
        folds = gc.assign_folds(records)
        self.assertEqual([len(f) for f in folds], [317, 316, 317, 316, 315])
        report = gc._stratification_report(records, folds)
        self.assertEqual(report["n_strata"], 8)
        self.assertLessEqual(report["max_abs_deviation_from_proportional"], 1.0)
        for fold_row in report["per_fold"]:
            self.assertEqual(len(fold_row["stratum_counts"]), 8)
            self.assertTrue(all(v >= 1 for v in fold_row["stratum_counts"].values()))


# ---------------------------------------------------------------------------
# GroundCascade gate logic
# ---------------------------------------------------------------------------

class TestCascadeLogic(unittest.TestCase):
    def test_agree_accepts_foveac(self) -> None:
        rec = make_rec(0, dist=10.0, foveac_hit=True, r035_hit=False)
        self.assertTrue(gc.cascade_hit(rec, tau=15.0))
        rec2 = make_rec(0, dist=10.0, foveac_hit=False, r035_hit=True)
        self.assertFalse(gc.cascade_hit(rec2, tau=15.0))

    def test_disagree_escalates_to_rigid035(self) -> None:
        rec = make_rec(0, dist=100.0, foveac_hit=True, r035_hit=False)
        self.assertFalse(gc.cascade_hit(rec, tau=15.0))  # escalated answer used
        rec2 = make_rec(0, dist=100.0, foveac_hit=False, r035_hit=True)
        self.assertTrue(gc.cascade_hit(rec2, tau=15.0))

    def test_boundary_dist_equal_tau_agrees(self) -> None:
        rec = make_rec(0, dist=15.0, foveac_hit=True, r035_hit=False)
        self.assertTrue(gc.cascade_hit(rec, tau=15.0))  # <= is inclusive

    def test_tau_zero_escalates_everything(self) -> None:
        recs = [make_rec(i, dist=0.5 + i, foveac_hit=True, r035_hit=(i % 2 == 0))
                for i in range(20)]
        ev = gc.evaluate_tau(recs, 0.0)
        self.assertEqual(ev["agreed_count"], 0)
        self.assertEqual(ev["hits"], sum(1 for r in recs if r["p2_035_hit_uni"]))
        self.assertEqual(ev["calls_per_sample"], 3.0)

    def test_tau_huge_accepts_everything(self) -> None:
        recs = [make_rec(i, dist=float(i), foveac_hit=(i % 2 == 0), r035_hit=False)
                for i in range(20)]
        ev = gc.evaluate_tau(recs, 10 ** 9)
        self.assertEqual(ev["agreed_count"], len(recs))
        self.assertEqual(ev["hits"], sum(1 for r in recs if r["p2_foveac_hit_uni"]))
        self.assertEqual(ev["calls_per_sample"], 2.0)
        self.assertEqual(ev["third_call_savings_frac"], 1.0)

    def test_calls_per_sample_formula(self) -> None:
        recs = [make_rec(i, dist=float(i * 10), foveac_hit=True, r035_hit=True)
                for i in range(10)]
        ev = gc.evaluate_tau(recs, 25.0)  # dists 0,10,20 agree; 30..90 disagree
        self.assertEqual(ev["agreed_count"], 3)
        self.assertAlmostEqual(ev["calls_per_sample"], 2.0 + 0.7)
        self.assertAlmostEqual(ev["third_call_savings_frac"], 0.3)

    def test_evaluate_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            gc.evaluate_tau([], 15.0)

    def test_branch_accuracies(self) -> None:
        recs = [
            make_rec(0, 5.0, True, False),    # agree, hit
            make_rec(1, 5.0, False, True),    # agree, miss
            make_rec(2, 50.0, True, False),   # disagree: foveac hit, esc miss
            make_rec(3, 50.0, False, True),   # disagree: foveac miss, esc hit
        ]
        ev = gc.evaluate_tau(recs, 15.0)
        self.assertEqual(ev["hits"], 2)  # rec0 agree-hit + rec3 escalated-hit
        self.assertAlmostEqual(ev["acc"], 0.5)
        self.assertAlmostEqual(ev["agreed_acc"], 0.5)
        self.assertAlmostEqual(ev["disagreed_primary_acc"], 0.5)
        self.assertAlmostEqual(ev["disagreed_escalated_acc"], 0.5)


# ---------------------------------------------------------------------------
# Tau selection rules
# ---------------------------------------------------------------------------

class TestSelectTau(unittest.TestCase):
    def setUp(self) -> None:
        self.recs = make_selection_dataset()

    def test_argmax_recovers_designed_optimum(self) -> None:
        sel = gc.select_tau(self.recs, rule="argmax")
        self.assertEqual(sel["tau"], 100.0)
        self.assertAlmostEqual(sel["train_acc"], 0.951)
        self.assertAlmostEqual(sel["best_train_acc"], 0.951)

    def test_one_se_prefers_savings_within_one_se(self) -> None:
        sel = gc.select_tau(self.recs, rule="one_se")
        self.assertEqual(sel["tau"], 200.0)
        self.assertAlmostEqual(sel["train_acc"], 0.949)
        # sanity: 200 is within 1 SE of the best train acc
        best = sel["best_train_acc"]
        se = math.sqrt(best * (1.0 - best) / len(self.recs))
        self.assertGreaterEqual(sel["train_acc"], best - se)

    def test_rules_diverge_on_designed_data(self) -> None:
        a = gc.select_tau(self.recs, rule="argmax")
        b = gc.select_tau(self.recs, rule="one_se")
        self.assertNotEqual(a["tau"], b["tau"])
        self.assertGreater(b["train_agreed_frac"], a["train_agreed_frac"])

    def test_tie_break_prefers_savings_then_smaller_tau(self) -> None:
        # tau=10 and tau=20 give identical predictions (all dists are 5);
        # the smaller tau must win the final tie-break.
        recs = [make_rec(i, 5.0, True, False) for i in range(50)]
        sel = gc.select_tau(recs, grid=(0.0, 10.0, 20.0), rule="argmax")
        self.assertEqual(sel["tau"], 10.0)
        self.assertAlmostEqual(sel["train_acc"], 1.0)

    def test_tie_break_prefers_more_savings_at_equal_acc(self) -> None:
        # Group X (dist 10): agree hit / disagree miss.
        # Group Y (dist 50): always hit. tau in [10,50) and tau>=50 tie on
        # accuracy; the larger tau agrees more, so it must win.
        recs = [make_rec(i, 10.0, True, False) for i in range(50)]
        recs += [make_rec(50 + i, 50.0, True, True) for i in range(50)]
        sel = gc.select_tau(recs, grid=(0.0, 10.0, 50.0), rule="argmax")
        self.assertEqual(sel["tau"], 50.0)

    def test_empty_train_raises(self) -> None:
        with self.assertRaises(ValueError):
            gc.select_tau([])

    def test_unknown_rule_raises(self) -> None:
        with self.assertRaises(ValueError):
            gc.select_tau(self.recs, rule="bogus")

    def test_selection_is_deterministic(self) -> None:
        a = gc.select_tau(self.recs)
        b = gc.select_tau(self.recs)
        self.assertEqual(a, b)


# ---------------------------------------------------------------------------
# CV driver mechanics
# ---------------------------------------------------------------------------

class TestRunCV(unittest.TestCase):
    def setUp(self) -> None:
        self.records = make_cv_dataset()

    def test_oof_covers_every_sample_once(self) -> None:
        cv = gc.run_cv(self.records)
        oof = cv["oof"]
        self.assertEqual(oof["n"], len(self.records))
        fold_hit_sum = sum(
            fr["test_eval_at_selected_tau"]["hits"] for fr in cv["folds"]
        )
        self.assertEqual(oof["hits_pooled"], fold_hit_sum)
        self.assertAlmostEqual(
            oof["acc_pooled"], oof["hits_pooled"] / len(self.records)
        )
        for fr in cv["folds"]:
            self.assertEqual(fr["n_train"] + fr["n_test"], len(self.records))

    def test_pooled_fixed_tau_curve_equals_full_data_sweep(self) -> None:
        """Selection-free invariance: fixed-tau OOF == full-data evaluation."""
        cv = gc.run_cv(self.records)
        sweep = gc.full_data_sweep(self.records)
        pooled = cv["oof_fixed_tau_curve_pooled"]
        self.assertEqual(len(pooled), len(sweep))
        for p, s in zip(pooled, sweep):
            self.assertEqual(p["tau"], s["tau"])
            self.assertEqual(p["hits"], s["hits"])
            self.assertEqual(p["agreed_count"], s["agreed_count"])

    def test_deterministic(self) -> None:
        a = gc.run_cv(self.records)
        b = gc.run_cv(self.records)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_train_test_disjoint_per_fold(self) -> None:
        folds = gc.assign_folds(self.records)
        all_idx = set(range(len(self.records)))
        for fold in folds:
            test_set = set(fold)
            train_set = all_idx - test_set
            self.assertEqual(len(test_set & train_set), 0)
            self.assertEqual(len(test_set) + len(train_set), len(self.records))

    @SKIP_NO_DATA
    def test_leakage_poison_test(self) -> None:
        """Flipping held-out labels/dist must not change that fold's tau.

        For each fold k: poison ONLY fold-k rows (flip both hit labels, the
        s1 label, and push dist out of range), re-run the full CV, and check
        that fold k's selected tau is unchanged while its test evaluation
        genuinely changes (non-vacuous poison).
        """
        records = gc.load_records(DATA_PATH)
        folds = gc.assign_folds(records)
        clean = gc.run_cv(records)
        for k in range(gc.N_FOLDS):
            poisoned = [dict(r) for r in records]
            for i in folds[k]:
                poisoned[i]["p2_foveac_hit_uni"] = not poisoned[i]["p2_foveac_hit_uni"]
                poisoned[i]["p2_035_hit_uni"] = not poisoned[i]["p2_035_hit_uni"]
                poisoned[i]["s1_hit_unified"] = not poisoned[i]["s1_hit_unified"]
                poisoned[i]["dist_s1_foveac"] = poisoned[i]["dist_s1_foveac"] + 10000.0
            self.assertEqual(folds, gc.assign_folds(poisoned))  # assignment blind
            dirty = gc.run_cv(poisoned)
            self.assertEqual(
                clean["folds"][k]["tau_selected"],
                dirty["folds"][k]["tau_selected"],
                f"fold {k}: held-out poisoning changed the selected tau",
            )
            self.assertNotEqual(
                clean["folds"][k]["test_eval_at_selected_tau"]["hits"],
                dirty["folds"][k]["test_eval_at_selected_tau"]["hits"],
                f"fold {k}: poison was vacuous (test eval unchanged)",
            )

    @SKIP_NO_DATA
    def test_real_data_cv_regression(self) -> None:
        """Regression lock on the frozen dataset's CV outcome."""
        records = gc.load_records(DATA_PATH)
        cv = gc.run_cv(records, rule="argmax")
        self.assertEqual(cv["oof"]["per_fold_tau"], [15.0] * gc.N_FOLDS)
        self.assertEqual(cv["oof"]["hits_pooled"], 619)
        self.assertAlmostEqual(cv["oof"]["acc_pooled"], 619 / 1581, places=12)
        self.assertAlmostEqual(
            cv["oof"]["third_call_savings_pooled"], 387 / 1581, places=12
        )


# ---------------------------------------------------------------------------
# Pareto frontier
# ---------------------------------------------------------------------------

class TestParetoFrontier(unittest.TestCase):
    def test_dominated_points_removed(self) -> None:
        rows = [
            {"tau": 0.0, "acc": 0.50, "agreed_frac": 0.0},
            {"tau": 1.0, "acc": 0.60, "agreed_frac": 0.2},   # dominates tau=0
            {"tau": 2.0, "acc": 0.55, "agreed_frac": 0.4},   # frontier
            {"tau": 3.0, "acc": 0.55, "agreed_frac": 0.3},   # dominated by tau=2
            {"tau": 4.0, "acc": 0.50, "agreed_frac": 0.9},   # frontier
        ]
        frontier = gc.pareto_frontier(rows)
        self.assertEqual([r["tau"] for r in frontier], [1.0, 2.0, 4.0])

    def test_empty_and_single(self) -> None:
        self.assertEqual(gc.pareto_frontier([]), [])
        one = [{"tau": 1.0, "acc": 0.5, "agreed_frac": 0.5}]
        self.assertEqual(len(gc.pareto_frontier(one)), 1)


# ---------------------------------------------------------------------------
# Baselines / latency / stats helpers
# ---------------------------------------------------------------------------

class TestHelpers(unittest.TestCase):
    def test_baseline_metrics(self) -> None:
        recs = [
            make_rec(0, 1.0, True, False, s1_hit=True),
            make_rec(1, 2.0, False, True, s1_hit=False),
            make_rec(2, 3.0, True, True, s1_hit=False),
            make_rec(3, 4.0, False, False, s1_hit=False),
        ]
        b = gc.baseline_metrics(recs)
        self.assertEqual(b["n"], 4)
        self.assertEqual(b["s1_hits"], 1)
        self.assertEqual(b["rigid_035_hits"], 2)
        self.assertEqual(b["foveac_hits"], 2)
        self.assertEqual(b["oracle_union_hits"], 3)
        self.assertEqual(b["oracle_both_hits"], 1)
        self.assertAlmostEqual(b["rigid_035_acc"], 0.5)

    def test_latency_estimate_calls_model(self) -> None:
        recs = [
            make_rec(0, 1.0, True, False, dt_s=2.0, reused=True),
            make_rec(1, 2.0, True, False, dt_s=4.0, reused=False),
        ]
        # mean dt = 3.0; mean forwards = 3 + (1 - 0.5) = 3.5; sec/call = 3/3.5
        lat = gc.latency_estimate(recs, cascade_calls_per_sample=2.5)
        self.assertAlmostEqual(lat["mean_dt_s_probe_item"], 3.0)
        self.assertAlmostEqual(lat["mean_forwards_per_probe_item"], 3.5)
        self.assertAlmostEqual(lat["est_seconds_per_call"], 3.0 / 3.5)
        self.assertEqual(
            lat["model_calls_per_sample"]["rigid_035_baseline"], 2.0
        )
        self.assertEqual(
            lat["model_calls_per_sample"]["groundcascade_at_operating_point"], 2.5
        )
        self.assertAlmostEqual(lat["extra_calls_vs_baseline_per_sample"], 0.5)

    def test_dist_stats(self) -> None:
        recs = [make_rec(i, float(i + 1), True, False) for i in range(100)]
        st = gc.dist_stats(recs)
        self.assertEqual(st["min"], 1.0)
        self.assertEqual(st["max"], 100.0)
        self.assertAlmostEqual(st["mean"], 50.5)
        self.assertAlmostEqual(st["median"], 50.5)

    def test_load_records_validates(self) -> None:
        bad = WORK_DIR / "_tmp_bad.jsonl"
        try:
            bad.write_text('{"idx": 0}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                gc.load_records(bad)
        finally:
            bad.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Cross-check against the frozen v10 probe's published numbers
# ---------------------------------------------------------------------------

@SKIP_NO_DATA
class TestReferenceCrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = gc.load_records(DATA_PATH)
        cls.sweep = gc.full_data_sweep(cls.records)
        cls.baseline = gc.baseline_metrics(cls.records)

    def test_n_and_baselines_match_published(self) -> None:
        pub = gc.REFERENCE_PUBLISHED
        self.assertEqual(len(self.records), pub["n"])
        self.assertEqual(self.baseline["s1_hits"], pub["s1_hits"])
        self.assertEqual(self.baseline["rigid_035_hits"], pub["rigid_035_hits"])
        self.assertEqual(self.baseline["foveac_hits"], pub["foveac_hits"])
        self.assertEqual(self.baseline["oracle_union_hits"], pub["oracle_union_hits"])
        self.assertEqual(self.baseline["oracle_both_hits"], pub["oracle_both_hits"])

    def test_groundcascade_sweep_matches_published(self) -> None:
        by_tau = {row["tau"]: row for row in self.sweep}
        for tau_str, want in gc.REFERENCE_PUBLISHED["groundcascade"].items():
            row = by_tau[float(tau_str)]
            self.assertEqual(row["agreed_count"], want["agreed_count"], f"tau={tau_str}")
            self.assertEqual(row["hits"], want["cascade_hits"], f"tau=tau={tau_str}")

    def test_tau_zero_reproduces_rigid035_baseline(self) -> None:
        by_tau = {row["tau"]: row for row in self.sweep}
        self.assertEqual(by_tau[0.0]["hits"], self.baseline["rigid_035_hits"])
        self.assertEqual(by_tau[0.0]["agreed_count"], 0)

    def test_tau_above_max_dist_reproduces_foveac_only(self) -> None:
        by_tau = {row["tau"]: row for row in self.sweep}
        top = by_tau[max(gc.TAU_GRID)]
        self.assertEqual(top["hits"], self.baseline["foveac_hits"])
        self.assertEqual(top["agreed_count"], len(self.records))

    def test_module_crosscheck_function_all_match(self) -> None:
        xcheck = gc.reference_crosscheck(self.records, self.sweep, self.baseline)
        self.assertTrue(xcheck["all_match"], xcheck["checks"])


# ---------------------------------------------------------------------------
# metrics.json schema (active after finalize)
# ---------------------------------------------------------------------------

@SKIP_NO_METRICS
class TestMetricsSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with open(METRICS_PATH, "r", encoding="utf-8") as fh:
            cls.metrics = json.load(fh)

    def test_exact_top_level_keys(self) -> None:
        self.assertEqual(
            set(self.metrics.keys()), set(gc.METRICS_TOP_LEVEL_KEYS)
        )

    def test_identity_fields(self) -> None:
        self.assertEqual(self.metrics["job_id"], "v12_01_ff_cv_tau")
        self.assertEqual(self.metrics["subcat"], "foveafocus_cv")
        self.assertEqual(
            self.metrics["title"], "5-fold CV GroundCascade tau Pareto frontier"
        )

    def test_test_fields(self) -> None:
        self.assertIsInstance(self.metrics["test_exit"], int)
        self.assertEqual(self.metrics["test_exit"], 0)
        self.assertIsInstance(self.metrics["tests_passed"], int)
        self.assertGreater(self.metrics["tests_passed"], 0)
        self.assertIsInstance(self.metrics["tests_failed"], int)
        self.assertEqual(self.metrics["tests_failed"], 0)

    def test_key_metrics_structure(self) -> None:
        km = self.metrics["key_metrics"]
        self.assertIsInstance(km, dict)
        for key in (
            "data", "protocol", "baseline", "full_data_selection_optimistic",
            "cv_argmax", "cv_one_se", "pareto_curve", "pareto_frontier",
            "error_metrics", "latency_est", "param_count", "reference_crosscheck",
        ):
            self.assertIn(key, km, f"key_metrics missing {key!r}")
        self.assertIsInstance(km["pareto_curve"], list)
        self.assertGreater(len(km["pareto_curve"]), 0)
        for row in km["pareto_curve"]:
            for field in (
                "tau", "third_call_savings_pct", "full_data_acc",
                "delta_vs_rigid035_pp", "calls_per_sample", "pareto_optimal",
            ):
                self.assertIn(field, row)
        self.assertEqual(km["param_count"]["added_trainable_params"], 0)
        self.assertTrue(km["reference_crosscheck"]["all_match"])

    def test_strings_non_empty(self) -> None:
        self.assertIsInstance(self.metrics["leakage_check"], str)
        self.assertGreater(len(self.metrics["leakage_check"]), 50)
        self.assertIsInstance(self.metrics["notes"], str)
        self.assertGreater(len(self.metrics["notes"]), 50)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    failed = len(result.failures) + len(result.errors)
    skipped = len(result.skipped)
    passed = result.testsRun - failed - skipped
    report = {
        "exit": 0 if result.wasSuccessful() else 1,
        "tests_run": result.testsRun,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
    }
    report_path = WORK_DIR / "test_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print("=" * 70)
    if result.wasSuccessful():
        print(
            f"PASS: {passed}/{result.testsRun} tests passed "
            f"({failed} failed, {skipped} skipped) -> exit 0"
        )
    else:
        print(
            f"FAIL: {failed} failed, {passed} passed, {skipped} skipped "
            f"-> exit 1"
        )
    print(f"report written to {report_path}")
    print("=" * 70)
    return report["exit"]


if __name__ == "__main__":
    sys.exit(main())
