#!/usr/bin/env python3
"""Deterministic unit tests for traj_packer.py (v12_23_sb_traj_packer).

Run with:
    ./training/.venv/bin/python test_module.py

No pytest dependency: plain unittest + a final PASS/FAIL summary. Exit code 0
iff all tests pass (skips are allowed and reported separately). All synthetic
data is generated from fixed seeds; no wall-clock or unseeded randomness
affects pass/fail. A machine-readable metrics block is printed between
===METRICS_BEGIN=== / ===METRICS_END=== for metrics.json composition.

Leakage tests use intentionally leaked synthetic splits (app overlap, exact
SHA-256 screenshot overlap, pHash near-duplicate overlap that SHA-256 misses,
goal-text overlap, task_id overlap) and assert every leak is detected while a
clean split produces zero findings.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

WORK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_DIR))

import traj_packer as tp  # noqa: E402

REAL_JSONL = Path(
    "./training/results/"
    "stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
)

# Quantitative metrics collected during the run (emitted as JSON at the end).
METRICS: dict = {}


# ===========================================================================
# Synthetic data generators (fixed seeds -> fully deterministic)
# ===========================================================================

def make_structured_image(seed: int, size: int = 64) -> np.ndarray:
    """Deterministic structured RGB image: gradients + rects + checker noise."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), dtype=np.uint8)
    grad = np.linspace(0, 255, size).astype(np.uint8)
    img[:, :, 0] = grad[None, :]
    img[:, :, 1] = grad[:, None]
    img[:, :, 2] = (255 - grad)[None, :]
    for _ in range(5):
        x0 = int(rng.integers(0, size - 12))
        y0 = int(rng.integers(0, size - 12))
        w = int(rng.integers(4, 12))
        h = int(rng.integers(4, 12))
        img[y0 : y0 + h, x0 : x0 + w] = rng.integers(0, 256, size=3).astype(np.uint8)
    cb = ((np.arange(size)[:, None] // 4 + np.arange(size)[None, :] // 4) % 2) * 255
    mask = rng.integers(0, 2, size=(size, size)).astype(bool)
    img[mask] = cb[mask][:, None].astype(np.uint8)
    return img


def add_noise(img: np.ndarray, seed: int, sigma: float = 3.0) -> np.ndarray:
    """Seeded Gaussian noise — simulates a re-encode/mild perturbation."""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def make_constant_image(value: int, size: int = 64) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def make_traj(
    traj_id: str,
    app_name: str = "app_a",
    task_id: str = "",
    goal: str = "goal",
    n_steps: int = 4,
    terminal: str = "done",
) -> dict:
    """Build a schema-valid helix-exec-v1 trajectory dict (cursor held at 0)."""
    checklist = [
        {"index": 0, "text": "Open File", "status": "pending"},
        {"index": 1, "text": "Click Save", "status": "pending"},
    ]
    steps = []
    for i in range(n_steps):
        is_kf = i == 0
        steps.append(
            {
                "step_idx": i,
                "timestamp_ms": 100.0 * i,
                "keyframe": f"kf_{traj_id}_0.png",
                "is_keyframe": is_kf,
                "dirty_bbox_crop": None if is_kf else f"crop_{traj_id}_{i}.png",
                "dirty_bbox_px": [0, 0, 32, 32],
                "patch_coords": [0, 0, 1, 1],
                "padded_tokens": tp.KEYFRAME_TOKENS if is_kf else 32,
                "px_changed_pct": 5.0,
                "checklist_cursor": 0,
                "checklist_state": ["pending", "pending"],
                "string_slots": {f"$S{j}": "" for j in range(8)},
                "target_xy": [10.0, 10.0],
                "target_xy_norm1000": [10.0, 10.0],
                "mouse_delta": [0.0, 0.0],
                "hid_bitmask": 0,
                "type_slot": None,
                "state_transition": terminal if i == n_steps - 1 else "stay",
                "reversible": True,
                "perturbation": "none",
                "note": "",
            }
        )
    return {
        "traj_id": traj_id,
        "task_id": task_id or f"task_{traj_id}",
        "app_name": app_name,
        "goal": goal,
        "provenance": "human_demo",
        "viewport": [1024, 768],
        "checklist": checklist,
        "string_slots_init": {f"$S{j}": "" for j in range(8)},
        "steps": steps,
        "oracle_verified": True,
        "oracle_details": {},
        "schema_version": "helix-exec-v1",
    }


def make_record(
    record_id: str,
    app_name: str,
    img: np.ndarray | None = None,
    task_id: str = "",
    goal: str = "",
) -> tp.SplitRecord:
    """SplitRecord with an optional screenshot fingerprint attached."""
    if img is None:
        return tp.SplitRecord(record_id=record_id, app_name=app_name, task_id=task_id, goal=goal)
    fp = tp.fingerprint_image(record_id, img)
    return tp.SplitRecord(
        record_id=record_id,
        app_name=app_name,
        task_id=task_id,
        goal=goal,
        screen_sha256=(fp.sha256,),
        screen_phash=(fp.phash,),
        screen_luma=(fp.luma,),
    )


# ===========================================================================
# 1. Hashing primitives
# ===========================================================================

class TestHashing(unittest.TestCase):
    def test_sha256_known_vector(self):
        self.assertEqual(
            tp.sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )

    def test_sha256_file_matches_bytes(self):
        payload = bytes(range(256)) * 7
        with tempfile.TemporaryDirectory(dir=WORK_DIR) as td:
            p = Path(td) / "blob.bin"
            p.write_bytes(payload)
            self.assertEqual(tp.sha256_file(p), tp.sha256_bytes(payload))

    def test_sha256_array_shape_and_dtype_sensitive(self):
        a = np.zeros((4, 4), dtype=np.uint8)
        b = np.zeros((16,), dtype=np.uint8)  # same bytes, different shape
        c = np.zeros((4, 4), dtype=np.float64)
        self.assertNotEqual(tp.sha256_array(a), tp.sha256_array(b))
        self.assertNotEqual(tp.sha256_array(a), tp.sha256_array(c))
        self.assertEqual(tp.sha256_array(a), tp.sha256_array(a.copy()))

    def test_hamming_distance_known_values(self):
        self.assertEqual(tp.hamming_distance(0b1010, 0b0101), 4)
        self.assertEqual(tp.hamming_distance(0, 0), 0)
        self.assertEqual(tp.hamming_distance(0xFFFFFFFFFFFFFFFF, 0), 64)

    def test_phash_identical_zero_distance(self):
        img = make_structured_image(0)
        self.assertEqual(tp.hamming_distance(tp.perceptual_hash(img), tp.perceptual_hash(img)), 0)

    def test_phash_dtype_robust(self):
        img = make_structured_image(1)
        self.assertEqual(tp.perceptual_hash(img), tp.perceptual_hash(img.astype(np.float64)))

    def test_phash_noise_stays_near(self):
        """Mild noise (re-encode simulation) must keep hamming <= threshold."""
        base = make_structured_image(0)
        h0 = tp.perceptual_hash(base)
        dists = [
            tp.hamming_distance(h0, tp.perceptual_hash(add_noise(base, 1000 + s, sigma=3.0)))
            for s in range(10)
        ]
        METRICS["phash_noise_max_distance_sigma3"] = max(dists)
        METRICS["phash_noise_mean_distance_sigma3"] = round(sum(dists) / len(dists), 3)
        self.assertLessEqual(max(dists), tp.DEFAULT_PHASH_THRESHOLD)

    def test_phash_distinct_images_far(self):
        """Distinct synthetic scenes must exceed the near-dup threshold."""
        hs = [tp.perceptual_hash(make_structured_image(s)) for s in range(10)]
        min_d = min(
            tp.hamming_distance(hs[i], hs[j]) for i in range(10) for j in range(i + 1, 10)
        )
        METRICS["phash_distinct_min_pairwise_distance"] = min_d
        self.assertGreater(min_d, tp.DEFAULT_PHASH_THRESHOLD)

    def test_phash_one_pixel_shift_recorded(self):
        base = make_structured_image(0)
        d = tp.hamming_distance(
            tp.perceptual_hash(base), tp.perceptual_hash(np.roll(base, 1, axis=1))
        )
        METRICS["phash_one_px_shift_distance"] = d
        self.assertLessEqual(d, 12)  # observed 6; generous bound, metric only

    def test_constant_color_collision_needs_luma_gate(self):
        """pHash alone collides on constant colors; the luma gate must separate."""
        c50, c200 = make_constant_image(50), make_constant_image(200)
        d = tp.hamming_distance(tp.perceptual_hash(c50), tp.perceptual_hash(c200))
        luma_diff = abs(tp.mean_luma(c50) - tp.mean_luma(c200))
        METRICS["constant_collision_phash_distance"] = d
        METRICS["constant_collision_luma_diff"] = luma_diff
        self.assertEqual(d, 0)  # documented pHash weakness
        self.assertGreater(luma_diff, tp.DEFAULT_LUMA_TOL)  # gate catches it

    def test_fingerprint_latency_estimate(self):
        imgs = [make_structured_image(s, size=384) for s in range(48)]  # keyframe size
        t0 = time.perf_counter()
        for im in imgs:
            tp.fingerprint_image("x", im)
        dt = time.perf_counter() - t0
        ms_per_img = dt / len(imgs) * 1000.0
        METRICS["fingerprint_ms_per_image_384px"] = round(ms_per_img, 3)
        METRICS["fingerprint_est_s_per_10k_images"] = round(ms_per_img * 10_000 / 1000.0, 2)
        self.assertLess(dt, 10.0)  # sanity bound, not a perf assert


# ===========================================================================
# 2. Deduplication
# ===========================================================================

class TestDedup(unittest.TestCase):
    def _corpus(self):
        base = make_structured_image(0)
        other = make_structured_image(1)
        fps = [
            tp.fingerprint_image("a0", base),
            tp.fingerprint_image("a1", base),  # exact dup of a0
            tp.fingerprint_image("a2", add_noise(base, 11)),  # near dup of a0
            tp.fingerprint_image("a3", add_noise(base, 12)),  # near dup of a0
            tp.fingerprint_image("b0", other),
            tp.fingerprint_image("b1", other),  # exact dup of b0
            tp.fingerprint_image("c0", make_structured_image(2)),  # unique
        ]
        return fps

    def test_exact_groups(self):
        rep = tp.deduplicate_images(self._corpus())
        self.assertEqual(rep.exact_groups, [["a0", "a1"], ["b0", "b1"]])
        self.assertEqual(rep.n_unique_exact, 5)  # a0/a1, a2, a3, b0/b1, c0

    def test_near_groups_chain_noise_variants(self):
        rep = tp.deduplicate_images(self._corpus())
        self.assertIn(["a0", "a1", "a2", "a3"], rep.near_groups)
        self.assertIn(["b0", "b1"], rep.near_groups)
        self.assertEqual(rep.n_unique_near, 3)  # {a*}, {b*}, {c0}
        METRICS["dedup_synthetic_n_images"] = 7
        METRICS["dedup_synthetic_n_unique_exact"] = rep.n_unique_exact
        METRICS["dedup_synthetic_n_unique_near"] = rep.n_unique_near
        METRICS["dedup_synthetic_near_pairs"] = len(rep.near_pairs)

    def test_distinct_images_not_grouped(self):
        fps = [tp.fingerprint_image(f"u{s}", make_structured_image(100 + s)) for s in range(6)]
        rep = tp.deduplicate_images(fps)
        self.assertEqual(rep.exact_groups, [])
        self.assertEqual(rep.near_groups, [])
        self.assertEqual(rep.near_pairs, [])

    def test_luma_gate_blocks_constant_collision(self):
        fps = [
            tp.fingerprint_image("dark", make_constant_image(50)),
            tp.fingerprint_image("bright", make_constant_image(200)),
        ]
        rep = tp.deduplicate_images(fps)
        self.assertEqual(rep.near_groups, [])  # phash dist 0 but luma diff 150 > tol
        self.assertEqual(rep.near_pairs, [])

    def test_order_invariance(self):
        fps = self._corpus()
        rep_a = tp.deduplicate_images(fps).to_dict()
        shuffled = list(fps)
        random.Random(7).shuffle(shuffled)
        rep_b = tp.deduplicate_images(shuffled).to_dict()
        self.assertEqual(rep_a, rep_b)
        METRICS["dedup_order_invariant"] = True


# ===========================================================================
# 3. Episode boundary verification
# ===========================================================================

class TestEpisodeBoundaries(unittest.TestCase):
    def test_valid_episode_passes(self):
        self.assertEqual(tp.verify_episode_boundaries(make_traj("t0")), [])

    def test_noncontiguous_step_idx_fails(self):
        traj = make_traj("t1")
        traj["steps"][2]["step_idx"] = 5
        errs = tp.verify_episode_boundaries(traj)
        self.assertTrue(any("non-contiguous" in e for e in errs))

    def test_terminal_before_last_fails(self):
        traj = make_traj("t2", n_steps=4)
        traj["steps"][1]["state_transition"] = "done"
        errs = tp.verify_episode_boundaries(traj)
        self.assertTrue(any("before final step" in e for e in errs))

    def test_missing_terminal_fails(self):
        traj = make_traj("t3", n_steps=4, terminal="stay")
        errs = tp.verify_episode_boundaries(traj)
        self.assertTrue(any("must be terminal" in e for e in errs))

    def test_timestamp_decrease_fails(self):
        traj = make_traj("t4")
        traj["steps"][2]["timestamp_ms"] = 50.0  # < step 1's 100.0
        errs = tp.verify_episode_boundaries(traj)
        self.assertTrue(any("non-decreasing" in e for e in errs))

    def test_keyframe_forward_reference_fails(self):
        traj = make_traj("t5")
        traj["steps"][1]["keyframe"] = "kf_t5_9.png"  # never seen earlier
        errs = tp.verify_episode_boundaries(traj)
        self.assertTrue(any("not seen at an earlier step" in e for e in errs))

    def test_keyframe_token_rule_fails(self):
        traj = make_traj("t6")
        traj["steps"][0]["padded_tokens"] = 32  # keyframe must be 208
        errs = tp.verify_episode_boundaries(traj)
        self.assertTrue(any("keyframe padded_tokens" in e for e in errs))

    def test_dirty_tier_token_rule_fails(self):
        traj = make_traj("t7")
        traj["steps"][1]["padded_tokens"] = 17  # not 32-aligned tier
        errs = tp.verify_episode_boundaries(traj)
        self.assertTrue(any("dirty-tier padded_tokens" in e for e in errs))

    def test_bbox_out_of_viewport_fails(self):
        traj = make_traj("t8")
        traj["steps"][1]["dirty_bbox_px"] = [0, 0, 2000, 32]  # viewport is 1024 wide
        errs = tp.verify_episode_boundaries(traj)
        self.assertTrue(any("out of viewport" in e for e in errs))

    def test_cursor_out_of_range_fails(self):
        traj = make_traj("t9")
        traj["steps"][1]["checklist_cursor"] = 5  # checklist len is 2
        errs = tp.verify_episode_boundaries(traj)
        self.assertTrue(any("checklist_cursor" in e for e in errs))

    def test_cursor_transition_warnings(self):
        traj = make_traj("t10", n_steps=3)
        traj["steps"][0]["state_transition"] = "advance_checklist"  # cursor stays 0 -> warn
        warns = tp.check_cursor_transitions(traj)
        self.assertTrue(any("advance_checklist" in w for w in warns))
        traj["steps"][1]["checklist_cursor"] = 1  # now 0->1 matches advance -> no warn
        warns2 = tp.check_cursor_transitions(traj)
        self.assertEqual([w for w in warns2 if "step 0" in w], [])

    def test_boundary_detection_accuracy(self):
        """1 valid + 9 invalid episodes must be classified 10/10 correctly."""
        cases = [("valid", make_traj("v0"), True)]
        mutators = [
            lambda t: t["steps"][2].update(step_idx=9),
            lambda t: t["steps"][1].update(state_transition="done"),
            lambda t: t["steps"][-1].update(state_transition="stay"),
            lambda t: t["steps"][2].update(timestamp_ms=-1.0),
            lambda t: t["steps"][1].update(keyframe="nope.png"),
            lambda t: t["steps"][0].update(padded_tokens=64),
            lambda t: t["steps"][1].update(padded_tokens=100),
            lambda t: t["steps"][1].update(dirty_bbox_px=[0, 0, 99999, 5]),
            lambda t: t["steps"][1].update(checklist_cursor=99),
        ]
        for i, mut in enumerate(mutators):
            traj = make_traj(f"bad{i}", n_steps=4)
            mut(traj)
            cases.append((f"bad{i}", traj, False))
        correct = sum(
            (len(tp.verify_episode_boundaries(t)) == 0) == expect_ok for _, t, expect_ok in cases
        )
        METRICS["episode_boundary_cases"] = len(cases)
        METRICS["episode_boundary_detection_accuracy"] = round(correct / len(cases), 4)
        self.assertEqual(correct, len(cases))

    def test_find_duplicate_episodes(self):
        a = make_traj("da", task_id="taskX", goal="Click Save")
        b = make_traj("db", task_id="taskX", goal="  click   save ")  # same normalized goal
        c = make_traj("dc", task_id="taskY", goal="Open File")
        dups = tp.find_duplicate_episodes([a, b, c])
        self.assertEqual(dups["duplicate_task_goals"], [["da", "db"]])
        self.assertEqual(dups["duplicate_traj_ids"], [])
        dups2 = tp.find_duplicate_episodes([a, a, c])
        self.assertEqual(dups2["duplicate_traj_ids"], [["da", "da"]])


# ===========================================================================
# 4. Train/val split leakage detection (intentionally leaked synthetic splits)
# ===========================================================================

class TestSplitLeakage(unittest.TestCase):
    def _clean_splits(self):
        train = [
            make_record("tr0", "app_a", make_structured_image(0), task_id="t0", goal="Open File"),
            make_record("tr1", "app_b", make_structured_image(1), task_id="t1", goal="Click Save"),
        ]
        val = [
            make_record("va0", "app_c", make_structured_image(2), task_id="t2", goal="Close Window"),
            make_record("va1", "app_d", make_structured_image(3), task_id="t3", goal="Press Enter"),
        ]
        return train, val

    def test_clean_split_passes(self):
        train, val = self._clean_splits()
        rep = tp.check_split_leakage(train, val)
        self.assertTrue(rep.ok, rep.to_dict())
        METRICS["leakage_clean_split_findings"] = 0

    def test_app_leak_detected(self):
        train, val = self._clean_splits()
        val.append(make_record("va2", "app_a", make_structured_image(4)))  # app_a also in train
        rep = tp.check_split_leakage(train, val)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.app_overlap, ["app_a"])

    def test_exact_sha_leak_detected(self):
        train, val = self._clean_splits()
        leaked_img = make_structured_image(0)  # byte-identical to tr0's screenshot
        val.append(make_record("va2", "app_e", leaked_img))
        rep = tp.check_split_leakage(train, val)
        self.assertFalse(rep.ok)
        self.assertEqual(len(rep.sha_overlap), 1)
        self.assertEqual(rep.sha_overlap[0]["train_ids"], ["tr0"])
        self.assertEqual(rep.sha_overlap[0]["val_ids"], ["va2"])

    def test_near_phash_leak_detected_while_sha_misses(self):
        """Re-encoded screenshot: SHA-256 differs, pHash must catch it."""
        train, val = self._clean_splits()
        base = make_structured_image(0)
        reencoded = add_noise(base, 77, sigma=3.0)
        self.assertNotEqual(tp.sha256_array(base), tp.sha256_array(reencoded))  # sanity
        val.append(make_record("va2", "app_e", reencoded))
        rep = tp.check_split_leakage(train, val)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.sha_overlap, [])  # SHA-256 alone misses this leak
        self.assertEqual(len(rep.phash_near_pairs), 1)
        self.assertEqual(rep.phash_near_pairs[0]["train_id"], "tr0")
        self.assertEqual(rep.phash_near_pairs[0]["val_id"], "va2")
        METRICS["leakage_sha_missed_near_dup"] = True
        METRICS["leakage_near_dup_hamming"] = rep.phash_near_pairs[0]["hamming"]

    def test_goal_leak_detected(self):
        train, val = self._clean_splits()
        val.append(
            make_record("va2", "app_e", make_structured_image(5), goal="  open   FILE ")
        )  # normalizes to train's "Open File"
        rep = tp.check_split_leakage(train, val)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.goal_overlap, ["open file"])

    def test_task_id_leak_detected(self):
        train, val = self._clean_splits()
        val.append(make_record("va2", "app_e", make_structured_image(5), task_id="t0"))
        rep = tp.check_split_leakage(train, val)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.task_id_overlap, ["t0"])

    def test_intentional_leak_suite_tpr_fpr(self):
        """5 intentional leak types must all be caught; clean split: 0 findings."""
        train, val = self._clean_splits()
        detections = []

        t2, v2 = self._clean_splits()
        v2.append(make_record("x", "app_a", make_structured_image(9)))
        detections.append(not tp.check_split_leakage(t2, v2).ok)  # app leak

        t3, v3 = self._clean_splits()
        v3.append(make_record("x", "app_e", make_structured_image(0)))
        detections.append(not tp.check_split_leakage(t3, v3).ok)  # exact sha leak

        t4, v4 = self._clean_splits()
        v4.append(make_record("x", "app_e", add_noise(make_structured_image(0), 5)))
        detections.append(not tp.check_split_leakage(t4, v4).ok)  # near phash leak

        t5, v5 = self._clean_splits()
        v5.append(make_record("x", "app_e", make_structured_image(9), goal="open file"))
        detections.append(not tp.check_split_leakage(t5, v5).ok)  # goal leak

        t6, v6 = self._clean_splits()
        v6.append(make_record("x", "app_e", make_structured_image(9), task_id="t0"))
        detections.append(not tp.check_split_leakage(t6, v6).ok)  # task_id leak

        clean_rep = tp.check_split_leakage(train, val)
        tpr = sum(detections) / len(detections)
        fpr = 0.0 if clean_rep.ok else 1.0
        METRICS["leakage_detection_true_positive_rate"] = tpr
        METRICS["leakage_detection_false_positive_rate"] = fpr
        METRICS["leakage_intentional_leak_types"] = len(detections)
        self.assertEqual(tpr, 1.0)
        self.assertEqual(fpr, 0.0)


# ===========================================================================
# 5. Strict-CV app-disjoint folds
# ===========================================================================

class TestStrictCVFolds(unittest.TestCase):
    def _records(self, n_apps: int = 26, per_app: int = 3):
        return [
            make_record(f"r{a}_{k}", f"app_{a:02d}")
            for a in range(n_apps)
            for k in range(per_app)
        ]

    def test_folds_app_disjoint(self):
        folds = tp.assign_app_folds(self._records(), n_folds=5, seed=123)
        self.assertEqual(tp.verify_folds_disjoint(folds), [])
        METRICS["strict_cv_n_folds"] = 5
        METRICS["strict_cv_folds_disjoint"] = True

    def test_folds_deterministic_same_seed(self):
        recs = self._records()
        fa = tp.assign_app_folds(recs, n_folds=5, seed=42)
        fb = tp.assign_app_folds(recs, n_folds=5, seed=42)
        self.assertEqual(
            [[r.record_id for r in f] for f in fa], [[r.record_id for r in f] for f in fb]
        )
        METRICS["strict_cv_deterministic_same_seed"] = True

    def test_folds_cover_all_records_exactly_once(self):
        recs = self._records()
        folds = tp.assign_app_folds(recs, n_folds=5, seed=7)
        flat = sorted(r.record_id for f in folds for r in f)
        self.assertEqual(flat, sorted(r.record_id for r in recs))


# ===========================================================================
# 6. Token-budget packing
# ===========================================================================

class TestTokenPacking(unittest.TestCase):
    def test_text_token_formula(self):
        self.assertEqual(tp.estimate_text_tokens(""), 0)
        self.assertEqual(tp.estimate_text_tokens("abcd"), 1)  # ceil(4/4)
        self.assertEqual(tp.estimate_text_tokens("abcde"), 2)  # ceil(5/4)
        self.assertEqual(tp.estimate_text_tokens("abcdefgh"), 2)
        METRICS["token_chars_per_token"] = tp.CHARS_PER_TOKEN

    def test_step_cost_hand_computed(self):
        step = {
            "padded_tokens": 64,
            "note": "abcdefgh",  # 8 chars -> 2 tokens
            "string_slots": {"$S0": "xy", "$S1": ""},
            "type_slot": "$S0",
        }
        # text = "abcdefgh xy $S0" = 15 chars -> ceil(15/4) = 4; cost = 64 + 4
        self.assertEqual(tp.estimate_step_tokens(step), 68)

    def test_traj_cost_hand_computed(self):
        traj = {
            "traj_id": "hand",
            "goal": "abcd",  # 1 token
            "checklist": [{"text": "abcdefgh"}],  # 2 tokens
            "steps": [
                {"padded_tokens": 32, "note": "abcd", "string_slots": {}, "type_slot": None}
            ],  # 32 + 1
        }
        self.assertEqual(tp.estimate_trajectory_tokens(traj), 1 + 2 + 33)
        METRICS["token_sample_traj_cost"] = 36

    def _packing_set(self):
        # cost(k) = 1 (goal) + 3+3 (checklist) + 208 + (k-1)*32 = 216 + (k-1)*32
        return [make_traj(f"p{k:02d}", n_steps=k) for k in range(1, 13)]

    def test_pack_respects_budget_and_integrity(self):
        trajs = self._packing_set()
        budget = 600
        packs, overflow = tp.pack_token_budget(trajs, budget)
        by_id = {t["traj_id"]: t for t in trajs}
        self.assertEqual(overflow, [])
        self.assertEqual(tp.verify_packs(packs, by_id, budget), [])
        for p in packs:
            self.assertLessEqual(p.total_tokens, budget)
        utils = [p.utilization for p in packs]
        METRICS["packing_n_trajs"] = len(trajs)
        METRICS["packing_budget_tokens"] = budget
        METRICS["packing_n_packs"] = len(packs)
        METRICS["packing_mean_utilization"] = round(sum(utils) / len(utils), 4)
        METRICS["packing_min_utilization"] = round(min(utils), 4)
        METRICS["packing_max_utilization"] = round(max(utils), 4)
        METRICS["packing_overflow_count"] = len(overflow)

    def test_pack_deterministic_under_shuffle(self):
        trajs = self._packing_set()
        packs_a, ov_a = tp.pack_token_budget(trajs, 600)
        shuffled = list(trajs)
        random.Random(99).shuffle(shuffled)
        packs_b, ov_b = tp.pack_token_budget(shuffled, 600)
        self.assertEqual([p.to_dict() for p in packs_a], [p.to_dict() for p in packs_b])
        self.assertEqual(ov_a, ov_b)
        METRICS["packing_order_invariant"] = True

    def test_overflow_flagged_not_split(self):
        trajs = self._packing_set()
        big = make_traj("huge", n_steps=12)  # cost 568 > budget 500
        packs, overflow = tp.pack_token_budget([big] + trajs[:3], 500)
        self.assertIn("huge", overflow)
        packed_ids = [tid for p in packs for tid in p.traj_ids]
        self.assertNotIn("huge", packed_ids)  # never fragmented to fit

    def test_verify_packs_catches_corruption_and_double_packing(self):
        trajs = self._packing_set()
        packs, _ = tp.pack_token_budget(trajs, 600)
        by_id = {t["traj_id"]: t for t in trajs}
        # corrupt one packed episode -> boundary error surfaced
        by_id[packs[0].traj_ids[0]]["steps"][1]["step_idx"] = 77
        errs = tp.verify_packs(packs, by_id, 600)
        self.assertTrue(any("non-contiguous" in e for e in errs))
        # double-pack the same traj -> error
        bad_packs = [packs[0], tp.Pack(pack_id=99, traj_ids=[packs[0].traj_ids[0]],
                                       total_tokens=0, budget_tokens=600)]
        errs2 = tp.verify_packs(bad_packs, {t["traj_id"]: t for t in trajs}, 600)
        self.assertTrue(any("packed twice" in e for e in errs2))

    def test_packing_latency_estimate(self):
        trajs = [make_traj(f"lat{i:03d}", n_steps=1 + (i % 8)) for i in range(200)]
        t0 = time.perf_counter()
        packs, overflow = tp.pack_token_budget(trajs, 2048)
        dt = time.perf_counter() - t0
        METRICS["packing_ms_for_200_trajs"] = round(dt * 1000.0, 2)
        METRICS["packing_latency_n_packs_200"] = len(packs)
        self.assertLess(dt, 5.0)


# ===========================================================================
# 7. Real-data integration (read-only ScreenSpot-Pro per-sample rows)
# ===========================================================================

@unittest.skipUnless(REAL_JSONL.is_file(), "real per-sample JSONL not present")
class TestRealDataIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = tp.load_jsonl(REAL_JSONL)
        cls.records = [
            tp.SplitRecord(record_id=str(r["idx"]), app_name=str(r["application"]))
            for r in cls.rows
        ]

    def test_real_rows_loaded(self):
        apps = sorted({r.app_name for r in self.records})
        METRICS["real_n_rows"] = len(self.rows)
        METRICS["real_n_apps"] = len(apps)
        self.assertEqual(len(self.rows), 1581)
        self.assertEqual(len(apps), 26)

    def test_real_app_disjoint_split_clean(self):
        folds = tp.assign_app_folds(self.records, n_folds=5, seed=123)
        self.assertEqual(tp.verify_folds_disjoint(folds), [])
        train = [r for f in folds[:4] for r in f]
        val = list(folds[4])
        t0 = time.perf_counter()
        rep = tp.check_split_leakage(train, val)
        dt = time.perf_counter() - t0
        self.assertTrue(rep.ok, rep.to_dict())
        METRICS["real_fold_sizes"] = [len(f) for f in folds]
        METRICS["real_train_n"] = len(train)
        METRICS["real_val_n"] = len(val)
        METRICS["real_val_apps"] = sorted({r.app_name for r in val})
        METRICS["split_check_ms_real_1581_records"] = round(dt * 1000.0, 2)

    def test_real_intentional_app_leak_detected(self):
        folds = tp.assign_app_folds(self.records, n_folds=5, seed=123)
        train = [r for f in folds[:4] for r in f]
        val = list(folds[4])
        leaked_app = val[0].app_name
        train_leaked = train + [val[0]]  # intentional app leakage
        rep = tp.check_split_leakage(train_leaked, val)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.app_overlap, [leaked_app])
        METRICS["real_intentional_leak_detected"] = True
        METRICS["real_intentional_leak_app"] = leaked_app


# ===========================================================================
# Runner
# ===========================================================================

def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules["__main__"])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    n_run = result.testsRun
    n_fail = len(result.failures) + len(result.errors)
    n_skip = len(result.skipped)
    n_pass = n_run - n_fail - n_skip

    print()
    print("=" * 70)
    if result.wasSuccessful():
        print(f"PASS: {n_pass}/{n_run} tests passed, {n_fail} failed, {n_skip} skipped")
    else:
        print(f"FAIL: {n_pass}/{n_run} passed, {n_fail} failed, {n_skip} skipped")
    print("=" * 70)
    print("===METRICS_BEGIN===")
    print(json.dumps(METRICS, indent=2, sort_keys=True))
    print("===METRICS_END===")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
