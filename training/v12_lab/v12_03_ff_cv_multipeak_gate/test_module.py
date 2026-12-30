#!/usr/bin/env python3
"""Deterministic unit tests for ``fovea_cv_router.py`` (job v12_03_ff_cv_multipeak_gate).

Run with:
    ./training/.venv/bin/python test_module.py

Design notes:
* Fully deterministic: fixed seeds, no wall-clock, no network, no GPU/NPU.
* Fast: all synthetic suites use n <= 600 samples; the whole file runs in
  well under 10 s on CPU. The real-data invariant suite is skipped cleanly
  when the read-only probe dump is unavailable.
* Leakage is tested behaviorally: OOF predictions on a held-out fold must be
  bit-identical when that fold's labels are flipped, while flipping training
  labels must change predictions (control).
* Exit code 0 only when every test passes; a clear PASS/FAIL summary is
  printed at the end.
"""

from __future__ import annotations

import json
import random
import sys
import unittest

import fovea_cv_router as M


# ---------------------------------------------------------------------------
# Synthetic data helpers (deterministic)
# ---------------------------------------------------------------------------


def make_record(
    idx: int,
    clusters: int,
    reused: bool,
    d_f1: float,
    d_fc: float,
    entropy: float,
    hits: dict[str, bool],
) -> dict:
    """Build one synthetic probe record with exactly the required keys."""
    rec = {
        "idx": idx,
        M.ENTROPY_KEY: entropy,
        "fovea_num_clusters": clusters,
        "fovea_reused_top1": reused,
        "dist_s1_fovea1": d_f1,
        "dist_s1_foveac": d_fc,
    }
    for arm in M.ARMS:
        rec[M.ARM_HIT_KEY[arm]] = bool(hits.get(arm, False))
    return rec


def make_synthetic(n: int, seed: int = 123) -> list[dict]:
    """Random-but-seeded synthetic records with varied features and labels."""
    rng = random.Random(seed)
    recs = []
    for i in range(n):
        clusters = rng.choice([1, 1, 1, 2, 3])
        reused = clusters == 1 and rng.random() < 0.7
        d_fc = round(rng.uniform(0.0, 400.0), 3)
        d_f1 = round(abs(d_fc + rng.uniform(-20.0, 20.0)), 3)
        entropy = round(rng.uniform(0.01, 0.90), 6)
        hits = {
            "s1": rng.random() < 0.15,
            "rigid035": rng.random() < 0.40,
            "fovea1": rng.random() < 0.35,
            "foveac": rng.random() < 0.33,
        }
        recs.append(make_record(i, clusters, reused, d_f1, d_fc, entropy, hits))
    return recs


def flip_labels(recs: list[dict], idxs: set[int]) -> list[dict]:
    """Return a copy of ``recs`` with every arm hit flag inverted on ``idxs``."""
    out = [dict(r) for r in recs]
    for i in idxs:
        for arm in M.ARMS:
            key = M.ARM_HIT_KEY[arm]
            out[i][key] = not out[i][key]
    return out


# ---------------------------------------------------------------------------
# Fold assignment
# ---------------------------------------------------------------------------


class TestFoldAssignment(unittest.TestCase):
    """Fold assignment must be deterministic, balanced, and label-independent."""

    def test_deterministic_same_seed(self) -> None:
        f1 = M.assign_folds(1581)
        f2 = M.assign_folds(1581)
        self.assertEqual(f1, f2)

    def test_different_seed_differs(self) -> None:
        f1 = M.assign_folds(1581, seed=1)
        f2 = M.assign_folds(1581, seed=2)
        self.assertNotEqual(f1, f2)

    def test_balanced_and_complete(self) -> None:
        for n in (100, 250, 1581):
            folds = M.assign_folds(n)
            self.assertEqual(len(folds), n)
            self.assertEqual(sorted(set(folds)), list(range(M.N_FOLDS)))
            sizes = [folds.count(k) for k in range(M.N_FOLDS)]
            self.assertLessEqual(max(sizes) - min(sizes), 1)
            self.assertEqual(sum(sizes), n)

    def test_probe_quintile_chunk_sizes(self) -> None:
        # n=1581 must chunk as [316, 316, 316, 316, 317] (Q5 largest), matching
        # the v10 probe's published quintile table.
        recs = [make_record(i, 1, False, 0.0, 0.0, i / 1581.0, {}) for i in range(1581)]
        quint = M.entropy_quintiles(recs)
        sizes = [quint.count(q) for q in range(1, 6)]
        self.assertEqual(sizes, [316, 316, 316, 316, 317])

    def test_label_independence(self) -> None:
        # Folds depend only on (n, seed): flipping every label changes nothing.
        recs = make_synthetic(250, seed=7)
        folds_a = M.assign_folds(len(recs))
        flipped = flip_labels(recs, set(range(len(recs))))
        folds_b = M.assign_folds(len(flipped))
        self.assertEqual(folds_a, folds_b)

    def test_invalid_args(self) -> None:
        with self.assertRaises(ValueError):
            M.assign_folds(10, n_folds=1)
        with self.assertRaises(ValueError):
            M.assign_folds(-1)


# ---------------------------------------------------------------------------
# Leakage behavior
# ---------------------------------------------------------------------------


class TestLeakage(unittest.TestCase):
    """Behavioral proof of strict CV: no held-out label may influence its own
    predictions, while training labels must genuinely drive the fit."""

    def _run(self, factory, records, folds, quint):
        return M.evaluate_policy_cv("p", factory, "cv", records, folds, quint)

    def test_no_leakage_label_flip_invariance(self) -> None:
        recs = make_synthetic(250, seed=11)
        folds = M.assign_folds(len(recs))
        quint = M.entropy_quintiles(recs)
        fold0 = {i for i in range(len(recs)) if folds[i] == 0}
        recs_flipped = flip_labels(recs, fold0)
        factories = [
            lambda: M.BinnedRouterPolicy("dist_s1_foveac"),
            lambda: M.BinnedRouterPolicy("dist_s1_fovea1"),
            lambda: M.GreedyPolicyTree(max_depth=3),
            lambda: M.BestSingleArmPolicy(),
        ]
        for factory in factories:
            ev_a = self._run(factory, recs, folds, quint)
            ev_b = self._run(factory, recs_flipped, folds, quint)
            for i in sorted(fold0):
                self.assertEqual(
                    ev_a.oof_arms[i],
                    ev_b.oof_arms[i],
                    f"held-out fold-0 prediction changed after flipping fold-0 labels "
                    f"(sample {i}, policy {factory()})",
                )

    def test_no_leakage_train_labels_do_matter(self) -> None:
        # Control: when TRAINING labels flip, predictions must change (proves
        # the invariance above is not due to policies ignoring labels).
        n = 250
        recs = []
        for i in range(n):
            # One shared cell so the learned arm is unambiguous.
            hits = {"foveac": True}  # foveac-only hits everywhere
            recs.append(make_record(i, 1, True, 10.0, 10.0, 0.5, hits))
        folds = M.assign_folds(n)
        quint = M.entropy_quintiles(recs)
        factory = lambda: M.BinnedRouterPolicy("dist_s1_foveac")
        ev_a = self._run(factory, recs, folds, quint)
        train_idx = {i for i in range(n) if folds[i] != 0}
        recs_flipped = flip_labels(recs, train_idx)  # foveac hit->miss, others miss->hit
        ev_b = self._run(factory, recs_flipped, folds, quint)
        fold0 = [i for i in range(n) if folds[i] == 0]
        self.assertTrue(all(ev_a.oof_arms[i] == "foveac" for i in fold0))
        # After the flip, s1/rigid035/fovea1 all hit 100% in train; the
        # documented cheapest-arm tie-break selects s1. Key point: predictions
        # changed, proving the fit is genuinely label-driven.
        self.assertTrue(all(ev_b.oof_arms[i] == "s1" for i in fold0))
        self.assertNotEqual(
            [ev_a.oof_arms[i] for i in fold0], [ev_b.oof_arms[i] for i in fold0]
        )

    def test_oof_covers_each_sample_exactly_once(self) -> None:
        recs = make_synthetic(120, seed=3)
        folds = M.assign_folds(len(recs))
        quint = M.entropy_quintiles(recs)
        ev = self._run(lambda: M.GreedyPolicyTree(max_depth=2), recs, folds, quint)
        self.assertEqual(len(ev.oof_arms), len(recs))
        self.assertTrue(all(a in M.ARMS for a in ev.oof_arms))
        self.assertEqual(sum(ev.arm_distribution.values()), len(recs))
        self.assertEqual(len(ev.fold_accs), M.N_FOLDS)

    def test_misaligned_inputs_raise(self) -> None:
        recs = make_synthetic(50, seed=5)
        folds = M.assign_folds(len(recs))
        with self.assertRaises(ValueError):
            M.evaluate_policy_cv("p", lambda: M.FixedArmPolicy("s1"), "fixed",
                                 recs, folds[:-1], [1] * len(recs))


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


class TestPolicies(unittest.TestCase):
    """Each policy family must learn the rules it is constructed to capture."""

    def test_binned_router_learns_cluster_rule(self) -> None:
        # Rule: clusters==1 -> only rigid035 hits; clusters>=2 -> only foveac hits.
        n = 600
        recs = []
        for i in range(n):
            clusters = i % 3 + 1
            d_fc = float((i * 37) % 400)
            hits = {"rigid035": True} if clusters == 1 else {"foveac": True}
            recs.append(make_record(i, clusters, False, d_fc, d_fc, (i % 100) / 100.0, hits))
        folds = M.assign_folds(n)
        quint = M.entropy_quintiles(recs)
        ev = M.evaluate_policy_cv(
            "cv:binned_dfc", lambda: M.BinnedRouterPolicy("dist_s1_foveac"),
            "cv", recs, folds, quint,
        )
        self.assertEqual(ev.oof_acc, 1.0)
        self.assertEqual(ev.arm_distribution.get("rigid035", 0), 200)
        self.assertEqual(ev.arm_distribution.get("foveac", 0), 400)

    def test_binned_router_backoff(self) -> None:
        # Sparse fine cell must back off to the coarser (cluster, reused) cell;
        # an unseen cluster bucket must back off to the global best arm.
        recs = []
        # 100 samples in (cb=1, reused=False) spread over dist buckets, rigid035 best.
        for i in range(100):
            d_fc = float(i * 4 % 400)
            hits = {"rigid035": i % 2 == 0, "s1": i % 5 == 0}
            recs.append(make_record(i, 1, False, d_fc, d_fc, 0.5, hits))
        # 5 samples in a single fine cell (cb=2, reused=False, db=0), fovea1 best.
        for i in range(100, 105):
            hits = {"fovea1": True}
            recs.append(make_record(i, 2, False, 5.0, 5.0, 0.5, hits))
        policy = M.BinnedRouterPolicy("dist_s1_foveac", min_cell=20)
        policy.fit(recs)
        # Fine cell (2, False, bucket of 5.0) has only 5 samples -> backoff to
        # (cb=2, reused=False) which also has 5 < 20 -> backoff to (cb=2,)
        # which has 5 < 20 -> global best arm (rigid035: 50 hits vs s1 20).
        self.assertEqual(policy.predict(M.Features(2, False, 5.0, 5.0)), "rigid035")
        # Dense coarser cell (cb=1, reused=False) has 100 samples -> learned there.
        self.assertEqual(policy.predict(M.Features(1, False, 10.0, 10.0)), "rigid035")
        # Unseen cluster bucket 3 -> global arm.
        self.assertEqual(policy.predict(M.Features(3, False, 10.0, 10.0)), "rigid035")
        self.assertGreater(policy.param_count(), 1)

    def test_tree_learns_threshold_rule(self) -> None:
        # Rule: dist_s1_foveac <= 100 -> only fovea1 hits; else only rigid035.
        n = 400
        recs = []
        for i in range(n):
            d_fc = round(i * 0.9995, 4)
            hits = {"fovea1": True} if d_fc <= 100.0 else {"rigid035": True}
            recs.append(make_record(i, 1, False, d_fc, d_fc, i / n, hits))
        folds = M.assign_folds(n)
        quint = M.entropy_quintiles(recs)
        ev = M.evaluate_policy_cv(
            "cv:tree_d3", lambda: M.GreedyPolicyTree(max_depth=3),
            "cv", recs, folds, quint,
        )
        self.assertGreaterEqual(ev.oof_acc, 0.90)
        self.assertGreaterEqual(ev.param_count_max, 4)  # >= 1 split + 2 leaves

    def test_tree_depth0_single_leaf(self) -> None:
        recs = make_synthetic(100, seed=9)
        tree = M.GreedyPolicyTree(max_depth=0)
        tree.fit(recs)
        self.assertEqual(tree.param_count(), 1)
        arms = {tree.predict(M.Features.from_record(r)) for r in recs}
        self.assertEqual(len(arms), 1)

    def test_select_arm_tiebreak_and_cost_delta(self) -> None:
        counts = {"s1": 200, "rigid035": 204, "fovea1": 0, "foveac": 0}
        # No delta: best rate wins (rigid035 0.51 > s1 0.50).
        self.assertEqual(M.select_arm(counts, 400, 0.0), "rigid035")
        # 2pp delta: s1 (0.50) is within 2pp of 0.51 and is cheaper -> s1.
        self.assertEqual(M.select_arm(counts, 400, 2.0), "s1")
        # Exact tie between rigid035 and fovea1 -> cheaper rigid035.
        tie = {"s1": 0, "rigid035": 100, "fovea1": 100, "foveac": 0}
        self.assertEqual(M.select_arm(tie, 200, 0.0), "rigid035")
        # All-zero rates -> cheapest arm (s1) wins the tie.
        zero = {a: 0 for a in M.ARMS}
        self.assertEqual(M.select_arm(zero, 50, 0.0), "s1")
        with self.assertRaises(ValueError):
            M.select_arm(counts, 0, 0.0)

    def test_cost_aware_tree_leaf(self) -> None:
        # One leaf over the full set: rigid035 rate 0.51, s1 rate 0.50.
        recs = []
        for i in range(400):
            hits = {}
            if i < 200:
                hits = {"s1": True, "rigid035": True}
            elif i < 204:
                hits = {"rigid035": True}
            recs.append(make_record(i, 1, True, 10.0, 10.0, 0.5, hits))
        feats = M.Features(1, True, 10.0, 10.0)
        tree_plain = M.GreedyPolicyTree(max_depth=0, cost_delta_pp=0.0)
        tree_plain.fit(recs)
        self.assertEqual(tree_plain.predict(feats), "rigid035")
        tree_cost = M.GreedyPolicyTree(max_depth=0, cost_delta_pp=2.0)
        tree_cost.fit(recs)
        self.assertEqual(tree_cost.predict(feats), "s1")

    def test_fixed_and_best_single_arm(self) -> None:
        n = 300
        recs = []
        for i in range(n):
            hits = {"rigid035": i % 2 == 0, "fovea1": i % 3 == 0, "s1": False, "foveac": False}
            recs.append(make_record(i, 1, False, 50.0, 50.0, 0.5, hits))
        folds = M.assign_folds(n)
        quint = M.entropy_quintiles(recs)
        ev_fixed = M.evaluate_policy_cv(
            "fixed:rigid035", lambda: M.FixedArmPolicy("rigid035"),
            "fixed", recs, folds, quint,
        )
        self.assertAlmostEqual(ev_fixed.oof_acc, 0.5, places=6)
        ev_best = M.evaluate_policy_cv(
            "cv:best_single_arm", M.BestSingleArmPolicy, "cv", recs, folds, quint,
        )
        # rigid035 (0.5) beats fovea1 (1/3) on every train fold.
        self.assertTrue(all(a == "rigid035" for a in ev_best.oof_arms))
        self.assertAlmostEqual(ev_best.oof_acc, 0.5, places=6)

    def test_hand_gate_rules(self) -> None:
        gate = M.HandMultipeakGate(tau_agree=15.0, tau_multi=150.0)
        gate.fit([])  # no-op fit must not fail
        self.assertEqual(gate.param_count(), 2)
        # multi-peak + far disagreement -> foveac
        self.assertEqual(gate.predict(M.Features(2, False, 0.0, 200.0)), "foveac")
        # multi-peak + near -> rigid035
        self.assertEqual(gate.predict(M.Features(3, False, 0.0, 100.0)), "rigid035")
        # single-peak + agreement -> foveac
        self.assertEqual(gate.predict(M.Features(1, True, 5.0, 10.0)), "foveac")
        # single-peak + disagreement -> rigid035
        self.assertEqual(gate.predict(M.Features(1, False, 0.0, 50.0)), "rigid035")
        # determinism
        self.assertEqual(gate.predict(M.Features(2, False, 0.0, 200.0)),
                         gate.predict(M.Features(2, False, 0.0, 200.0)))

    def test_features_validation(self) -> None:
        with self.assertRaises(ValueError):
            M.Features.from_record(make_record(0, 0, False, 1.0, 1.0, 0.5, {}))
        with self.assertRaises(ValueError):
            M.Features.from_record(make_record(0, 1, False, -1.0, 1.0, 0.5, {}))
        f = M.Features.from_record(make_record(0, 2, True, 3.0, 4.0, 0.5, {}))
        self.assertEqual(f.vector(), (2.0, 1.0, 3.0, 4.0))
        self.assertEqual(f.dist("dist_s1_fovea1"), 3.0)
        self.assertEqual(f.dist("dist_s1_foveac"), 4.0)
        with self.assertRaises(ValueError):
            f.dist("nope")
        with self.assertRaises(ValueError):
            M.BinnedRouterPolicy("nope")
        with self.assertRaises(ValueError):
            M.FixedArmPolicy("nope")

    def test_cost_model_and_latency(self) -> None:
        recs = make_synthetic(100, seed=13)
        folds = M.assign_folds(len(recs))
        quint = M.entropy_quintiles(recs)
        ev_s1 = M.evaluate_policy_cv(
            "fixed:s1", lambda: M.FixedArmPolicy("s1"), "fixed", recs, folds, quint)
        self.assertEqual(ev_s1.extra_call_frac, 0.0)
        self.assertEqual(ev_s1.est_added_latency_ms, 0.0)
        ev_r = M.evaluate_policy_cv(
            "fixed:rigid035", lambda: M.FixedArmPolicy("rigid035"),
            "fixed", recs, folds, quint)
        self.assertEqual(ev_r.extra_call_frac, 1.0)
        self.assertAlmostEqual(ev_r.est_added_latency_ms, M.NOMINAL_PASS_LATENCY_MS, places=4)
        self.assertEqual(ev_r.warp_op_frac, 0.0)
        ev_f = M.evaluate_policy_cv(
            "fixed:foveac", lambda: M.FixedArmPolicy("foveac"),
            "fixed", recs, folds, quint)
        self.assertEqual(ev_f.warp_op_frac, 1.0)


# ---------------------------------------------------------------------------
# Quintile / error-mode analysis
# ---------------------------------------------------------------------------


class TestAnalysis(unittest.TestCase):
    """Quintile strata and error-mode partition must be exact and stable."""

    def test_quintile_assignment_distinct_entropies(self) -> None:
        n = 100
        recs = [make_record(i, 1, False, 0.0, 0.0, i / 100.0, {}) for i in range(n)]
        quint = M.entropy_quintiles(recs)
        self.assertEqual([quint.count(q) for q in range(1, 6)], [20] * 5)
        # Q1 holds the 20 lowest entropies.
        q1 = sorted(i for i in range(n) if quint[i] == 1)
        self.assertEqual(q1, list(range(20)))
        # Permuting record order must not change per-record strata (distinct values).
        order = list(range(n))
        random.Random(99).shuffle(order)
        recs_perm = [recs[i] for i in order]
        quint_perm = M.entropy_quintiles(recs_perm)
        for new_pos, old_idx in enumerate(order):
            self.assertEqual(quint_perm[new_pos], quint[old_idx])

    def test_error_mode_partition(self) -> None:
        recs = [
            make_record(0, 2, False, 0.0, 0.0, 0.1, {}),                                   # none
            make_record(1, 2, False, 0.0, 0.0, 0.2, {"s1": True}),                          # only_s1
            make_record(2, 2, False, 0.0, 0.0, 0.3, {"rigid035": True}),                    # only_rigid035
            make_record(3, 2, False, 0.0, 0.0, 0.4, {"fovea1": True}),                      # only_fovea1
            make_record(4, 2, False, 0.0, 0.0, 0.5, {"foveac": True}),                      # only_foveac
            make_record(5, 2, False, 0.0, 0.0, 0.6, {"s1": True, "foveac": True}),          # multi
        ]
        modes = [M.error_mode(r) for r in recs]
        self.assertEqual(
            modes,
            ["none_hit", "only_s1", "only_rigid035", "only_fovea1", "only_foveac", "multi_arm_hit"],
        )
        # All records are multi-cluster (K=2), so the overall multi subset is
        # non-empty and its error-mode fractions must sum to 1.
        overall = M.quintile_error_mode_analysis(recs, [1] * 6)
        frac = overall["multi_cluster_overall"]["error_mode_frac"]
        # Fractions are rounded to 6 decimals each, so allow rounding drift.
        self.assertAlmostEqual(sum(frac.values()), 1.0, delta=1e-5)
        self.assertEqual(overall["multi_cluster_overall"]["n"], 6)
        # A quintile whose multi-cluster subset is empty reports n=0 only.
        single_only = [make_record(i, 1, False, 0.0, 0.0, 0.1 * i, {}) for i in range(6)]
        analysis = M.quintile_error_mode_analysis(single_only, [1] * 6)
        self.assertEqual(analysis["quintiles"]["Q1"]["multi_cluster_subset"], {"n": 0})

    def test_subset_overlap_metrics(self) -> None:
        # fovea_unique_vs_rigid: fovea hits while rigid misses.
        recs = [
            make_record(0, 2, False, 0.0, 0.0, 0.1, {"foveac": True}),
            make_record(1, 2, False, 0.0, 0.0, 0.2, {"rigid035": True}),
            make_record(2, 2, False, 0.0, 0.0, 0.3, {"rigid035": True, "fovea1": True}),
            make_record(3, 2, False, 0.0, 0.0, 0.4, {}),
        ]
        block = M.quintile_error_mode_analysis(recs, [1, 1, 1, 1])["multi_cluster_overall"]
        self.assertEqual(block["n"], 4)
        self.assertAlmostEqual(block["fovea_unique_vs_rigid_frac"], 0.25, places=6)
        self.assertAlmostEqual(block["rigid_unique_vs_fovea_frac"], 0.25, places=6)
        self.assertAlmostEqual(block["acc"]["rigid035"], 0.5, places=6)
        self.assertAlmostEqual(block["acc"]["foveac"], 0.25, places=6)
        self.assertAlmostEqual(block["oracle_union4"], 0.75, places=6)


# ---------------------------------------------------------------------------
# Metrics assembly
# ---------------------------------------------------------------------------


class TestMetricsAssembly(unittest.TestCase):
    """build_metrics must emit exactly the required schema, JSON-serializable."""

    REQUIRED_TOP_KEYS = {
        "job_id", "subcat", "title", "test_exit", "tests_passed",
        "tests_failed", "key_metrics", "leakage_check", "notes",
    }

    def test_exact_top_level_keys(self) -> None:
        recs = make_synthetic(100, seed=17)
        metrics = M.build_metrics(recs, test_exit=0, tests_passed=7, tests_failed=0, notes="n")
        self.assertEqual(set(metrics.keys()), self.REQUIRED_TOP_KEYS)
        self.assertEqual(metrics["job_id"], "v12_03_ff_cv_multipeak_gate")
        self.assertEqual(metrics["subcat"], "foveafocus_cv")
        self.assertEqual(metrics["title"], "5-fold CV cluster-count-aware routing policy")
        self.assertEqual(metrics["test_exit"], 0)
        self.assertEqual(metrics["tests_passed"], 7)
        self.assertEqual(metrics["tests_failed"], 0)
        self.assertIsInstance(metrics["leakage_check"], str)
        self.assertIsInstance(metrics["notes"], str)
        km = metrics["key_metrics"]
        for key in ("n_samples", "n_folds", "fold_seed", "fold_sizes", "arms",
                    "oracle_union4", "policies", "latency_model", "cost_model",
                    "cv_protocol", "quintile_error_modes"):
            self.assertIn(key, km)
        self.assertEqual(km["n_samples"], 100)
        self.assertEqual(len(km["policies"]), len(M.policy_registry()))
        self.assertEqual(set(km["quintile_error_modes"]["quintiles"].keys()),
                         {"Q1", "Q2", "Q3", "Q4", "Q5"})
        # Must be JSON-serializable with plain types only.
        json.dumps(metrics)

    def test_registry_names_unique(self) -> None:
        names = [name for name, _, _ in M.policy_registry()]
        self.assertEqual(len(names), len(set(names)))
        kinds = {kind for _, _, kind in M.policy_registry()}
        self.assertEqual(kinds, {"fixed", "cv", "hand"})


class TestPairedComparison(unittest.TestCase):
    """McNemar paired OOF comparison must produce exact discordant counts."""

    def test_mcnemar_counts_and_chi2(self) -> None:
        n = 100
        recs = []
        for i in range(n):
            hits = {"fovea1": i < 60, "rigid035": 30 <= i < 70}
            recs.append(make_record(i, 1, False, 0.0, 0.0, 0.5, hits))
        folds = M.assign_folds(n)
        quint = M.entropy_quintiles(recs)
        ev_f = M.evaluate_policy_cv("fixed:fovea1", lambda: M.FixedArmPolicy("fovea1"),
                                    "fixed", recs, folds, quint)
        ev_r = M.evaluate_policy_cv("fixed:rigid035", lambda: M.FixedArmPolicy("rigid035"),
                                    "fixed", recs, folds, quint)
        paired = M.paired_mcnemar(ev_f, ev_r, recs)
        self.assertEqual(paired["both_hit"], 30)        # idx 30..59
        self.assertEqual(paired["policy_only_hit"], 30)  # idx 0..29
        self.assertEqual(paired["baseline_only_hit"], 10)  # idx 60..69
        self.assertEqual(paired["neither_hit"], 30)      # idx 70..99
        self.assertAlmostEqual(paired["mcnemar_chi2"], 10.0, places=4)  # (30-10)^2/40
        self.assertLess(paired["p_value_approx"], 0.01)

    def test_mcnemar_no_discordance(self) -> None:
        recs = make_synthetic(80, seed=21)
        folds = M.assign_folds(len(recs))
        quint = M.entropy_quintiles(recs)
        ev_a = M.evaluate_policy_cv("fixed:s1", lambda: M.FixedArmPolicy("s1"),
                                    "fixed", recs, folds, quint)
        paired = M.paired_mcnemar(ev_a, ev_a, recs)
        self.assertEqual(paired["policy_only_hit"], 0)
        self.assertEqual(paired["baseline_only_hit"], 0)
        self.assertEqual(paired["mcnemar_chi2"], 0.0)
        self.assertEqual(paired["p_value_approx"], 1.0)


# ---------------------------------------------------------------------------
# Real-data invariants (skipped when the read-only dump is unavailable)
# ---------------------------------------------------------------------------


@unittest.skipUnless(M.DATA_PATH.exists(), "read-only probe dump not available")
class TestRealDataInvariants(unittest.TestCase):
    """Anchors against the published v10 forensics numbers (regression guard)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.records = M.load_records(M.DATA_PATH)

    def test_scale_and_arm_hits(self) -> None:
        self.assertEqual(len(self.records), 1581)
        expected = {"s1": 223, "rigid035": 609, "fovea1": 563, "foveac": 557}
        for arm, hits in expected.items():
            got = sum(1 for r in self.records if M.hit_of(r, arm))
            self.assertEqual(got, hits, f"arm {arm} hit count drifted")

    def test_reused_top1_invariant(self) -> None:
        # When fovea_reused_top1 is True the cluster warp reuses the top-1 warp
        # output exactly: hits, errors, and distances must coincide.
        reused = [r for r in self.records if r["fovea_reused_top1"]]
        self.assertTrue(reused)
        for r in reused:
            self.assertEqual(r["fovea_num_clusters"], 1)
            self.assertEqual(r["p2_foveac_hit_uni"], r["p2_fovea1_hit_uni"])
            self.assertEqual(r["p2_foveac_err_uni"], r["p2_fovea1_err_uni"])
            self.assertEqual(r["dist_s1_foveac"], r["dist_s1_fovea1"])

    def test_quintiles_match_published_spec(self) -> None:
        quint = M.entropy_quintiles(self.records)
        analysis = M.quintile_error_mode_analysis(self.records, quint)
        # Published multi-cluster rates per quintile (v10 spec, Part A section 2).
        expected_multi = {"Q1": 0.0, "Q2": 0.016, "Q3": 0.215, "Q4": 0.595, "Q5": 0.924}
        for q, rate in expected_multi.items():
            got = analysis["quintiles"][q]["multi_cluster_rate"]
            self.assertAlmostEqual(got, rate, delta=0.001, msg=f"{q} multi-cluster rate")
        # Published Q1 s1 accuracy 42.09% (133/316).
        q1_s1 = analysis["quintiles"]["Q1"]["acc_all"]["s1"]
        self.assertAlmostEqual(q1_s1, 0.4209, delta=0.001)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_suite(verbosity: int = 2) -> tuple[int, int, int, int]:
    """Run the full suite; return (exit_code, passed, failed, skipped)."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    failed = len(result.failures) + len(result.errors)
    skipped = len(result.skipped)
    passed = result.testsRun - failed - skipped
    exit_code = 0 if (result.testsRun > 0 and failed == 0) else 1
    return exit_code, passed, failed, skipped


if __name__ == "__main__":
    code, passed, failed, skipped = run_suite(verbosity=2)
    total = passed + failed + skipped
    status = "PASS" if code == 0 else "FAIL"
    print("=" * 60)
    print(f"TEST SUMMARY [{status}]: passed={passed} failed={failed} "
          f"skipped={skipped} total={total} exit={code}")
    print("=" * 60)
    sys.exit(code)
