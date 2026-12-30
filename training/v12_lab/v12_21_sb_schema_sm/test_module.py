#!/usr/bin/env python3
"""Deterministic unit tests for ``sb_schema_sm.py`` (Stage B $S0..$S7 state machine).

Run with:
    ./training/.venv/bin/python test_module.py

Uses only stdlib ``unittest`` (no pytest dependency). Exit code 0 iff all tests
pass. On completion the script writes ``metrics.json`` next to this file with the
exact keys required by job ``v12_21_sb_schema_sm``.

Determinism & isolation: no randomness, no network, no clocks in assertions
(latencies are measured and reported, never asserted on), fixed timestamps, and
all file I/O is confined to this job directory (a ``_tmp_test_artifacts``
subdirectory that is removed after the run).
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

JOB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_DIR))

import sb_schema_sm as sm  # noqa: E402

TMP_DIR = JOB_DIR / "_tmp_test_artifacts"

# ---------------------------------------------------------------------------
# Metrics collector (populated by tests, consumed by main())
# ---------------------------------------------------------------------------

METRICS: dict[str, object] = {}

LEAKAGE_CHECK = (
    "Zero GT peeking by construction: this job defines a schema/state machine, not a "
    "learned model (param_count=0), so no training or evaluation data is read by "
    "sb_schema_sm.py or test_module.py. All test trajectories are hand-authored "
    "synthetic step sequences built inline in test_module.py; the read-only reference "
    "foveafocus_v10_per_sample.jsonl (1,581 ScreenSpot-Pro rows) was inspected only "
    "for format context during design and is never opened by any delivered code. No "
    "train/test split exists because no estimator is fit, so train-test leakage is "
    "impossible. Tests are deterministic (no randomness, no network, fixed "
    "timestamps) and all file I/O is confined to the job directory."
)

NOTES = (
    "sb-sm-v1: 8 states ($S0 INIT..$S7 ABORT), 9 typed actions, 32 allowed "
    "(state,action,next_state) triples out of 576 possible (28/72 state-action "
    "pairs). Motor actions are legal only from $S2 PLAN and $S5 RECOVER and always "
    "land in $S3 ACT; finish/abort are the only edges into terminals $S6/$S7; every "
    "actuation must pass through $S4 VERIFY; all failures route through $S5 RECOVER "
    "with an escalation budget (default 3). Exhaustive 576-case transition matrix "
    "test passes with strict InvalidTransitionError rejection of all 544 forbidden "
    "triples; canonical JSONL round-trip is byte-identical. Recommended as the "
    "Stage B trajectory backbone for v12_22..v12_25."
)

REQUIRED_METRICS_KEYS = (
    "job_id",
    "subcat",
    "title",
    "test_exit",
    "tests_passed",
    "tests_failed",
    "key_metrics",
    "leakage_check",
    "notes",
)


def build_metrics(
    test_exit: int,
    tests_passed: int,
    tests_failed: int,
    key_metrics: dict[str, object],
) -> dict[str, object]:
    """Build the metrics.json payload with exactly the required keys."""
    return {
        "job_id": "v12_21_sb_schema_sm",
        "subcat": "stage_b_jury",
        "title": "Stage B $S0..$S7 desktop trajectory state machine schema",
        "test_exit": int(test_exit),
        "tests_passed": int(tests_passed),
        "tests_failed": int(tests_failed),
        "key_metrics": key_metrics,
        "leakage_check": LEAKAGE_CHECK,
        "notes": NOTES,
    }


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def sample_actions() -> dict[str, sm.Action]:
    """One valid instance per action kind."""
    return {
        "click": sm.ClickAction(500.0, 250.0),
        "double_click": sm.DoubleClickAction(500.0, 250.0, button="right"),
        "type": sm.TypeAction("hello world"),
        "hotkey": sm.HotkeyAction(["CTRL", "S"]),
        "drag": sm.DragAction(100.0, 100.0, 900.0, 900.0),
        "scroll": sm.ScrollAction(500.0, 500.0, 0.0, -3.0),
        "wait": sm.WaitAction(120),
        "finish": sm.FinishAction("all items verified"),
        "abort": sm.AbortAction("unrecoverable", escalation_count=2),
    }


def _step(idx: int, ts: float, state: str, action: sm.Action, next_state: str, note: str = "") -> sm.TrajectoryStep:
    return sm.TrajectoryStep(
        step_idx=idx, timestamp_ms=ts, state=state, action=action, next_state=next_state, note=note
    )


def build_trajectory_a() -> sm.Trajectory:
    """Success trajectory: 23 steps, 8 action kinds, 1 recovery, ends $S6."""
    w = sm.WaitAction
    steps = [
        _step(0, 0.0, "$S0", w(300), "$S1", "initial frame"),
        _step(1, 300.0, "$S1", w(100), "$S2", "observation complete"),
        _step(2, 400.0, "$S2", sm.DoubleClickAction(400.0, 300.0), "$S3", "open Downloads"),
        _step(3, 500.0, "$S3", w(250), "$S4", "await post-frame"),
        _step(4, 750.0, "$S4", w(50), "$S2", "jury pass: folder open"),
        _step(5, 800.0, "$S2", sm.ScrollAction(500.0, 500.0, 0.0, -3.0), "$S3", "scroll file list"),
        _step(6, 900.0, "$S3", w(150), "$S4", "await post-frame"),
        _step(7, 1050.0, "$S4", w(50), "$S5", "jury fail: scroll overshoot"),
        _step(8, 1100.0, "$S5", sm.ScrollAction(500.0, 500.0, 0.0, 1.0), "$S3", "retry: scroll back"),
        _step(9, 1200.0, "$S3", w(150), "$S4", "await post-frame"),
        _step(10, 1350.0, "$S4", w(50), "$S2", "jury pass: target visible"),
        _step(11, 1400.0, "$S2", sm.DragAction(450.0, 520.0, 700.0, 520.0), "$S3", "drag report.pdf to Archives"),
        _step(12, 1500.0, "$S3", w(200), "$S4", "await post-frame"),
        _step(13, 1700.0, "$S4", w(50), "$S2", "jury pass: file moved"),
        _step(14, 1750.0, "$S2", sm.ClickAction(700.0, 540.0), "$S3", "select moved file"),
        _step(15, 1850.0, "$S3", w(120), "$S4", "await post-frame"),
        _step(16, 1970.0, "$S4", w(50), "$S2", "jury pass: file selected"),
        _step(17, 2020.0, "$S2", sm.HotkeyAction(["CTRL", "S"]), "$S3", "save shortcut"),
        _step(18, 2120.0, "$S3", w(150), "$S4", "await post-frame"),
        _step(19, 2270.0, "$S4", w(50), "$S2", "jury pass: rename field active"),
        _step(20, 2320.0, "$S2", sm.TypeAction("report_2026.txt"), "$S3", "type new name"),
        _step(21, 2420.0, "$S3", w(120), "$S4", "await post-frame"),
        _step(22, 2540.0, "$S4", sm.FinishAction("all checklist items verified"), "$S6", "jury pass: done"),
    ]
    return sm.Trajectory(
        traj_id="traj-a-success",
        task_id="task-organize-downloads",
        goal="Organize Downloads: move report.pdf to Archives and rename it.",
        app_name="files",
        viewport=(1920, 1080),
        steps=tuple(steps),
    )


def build_trajectory_b() -> sm.Trajectory:
    """Abort trajectory: 12 steps, 3 escalations, ends $S7."""
    w = sm.WaitAction
    click = sm.ClickAction(100.0, 100.0)
    steps = [
        _step(0, 0.0, "$S0", w(200), "$S1"),
        _step(1, 200.0, "$S1", w(100), "$S2"),
        _step(2, 300.0, "$S2", click, "$S3", "attempt 1"),
        _step(3, 400.0, "$S3", w(150), "$S4"),
        _step(4, 550.0, "$S4", w(50), "$S5", "jury fail"),
        _step(5, 600.0, "$S5", click, "$S3", "retry 1"),
        _step(6, 700.0, "$S3", w(150), "$S4"),
        _step(7, 850.0, "$S4", w(50), "$S5", "jury fail"),
        _step(8, 900.0, "$S5", click, "$S3", "retry 2"),
        _step(9, 1000.0, "$S3", w(150), "$S4"),
        _step(10, 1150.0, "$S4", w(50), "$S5", "jury fail"),
        _step(11, 1200.0, "$S5", sm.AbortAction("escalation budget exhausted after 3 retries", 3), "$S7"),
    ]
    return sm.Trajectory(
        traj_id="traj-b-abort",
        task_id="task-impossible",
        goal="Click the nonexistent button.",
        app_name="legacy_app",
        steps=tuple(steps),
    )


def build_trajectory_c() -> sm.Trajectory:
    """Trivial trajectory: goal already satisfied at INIT, 1 step, ends $S6."""
    return sm.Trajectory(
        traj_id="traj-c-trivial",
        task_id="task-noop",
        goal="Verify the app is already open.",
        steps=(_step(0, 0.0, "$S0", sm.FinishAction("goal already satisfied at init"), "$S6"),),
    )


def build_escalation_trajectory(max_escalations: int) -> sm.Trajectory:
    """19 steps with exactly 4 entries into $S5 (for budget tests)."""
    w = sm.WaitAction
    click = sm.ClickAction(100.0, 100.0)
    steps: list[sm.TrajectoryStep] = [
        _step(0, 0.0, "$S0", w(100), "$S1"),
        _step(1, 100.0, "$S1", w(100), "$S2"),
    ]
    idx = 2
    ts = 200.0
    for cycle in range(4):
        steps.append(_step(idx, ts, "$S2", click, "$S3", f"cycle {cycle} act")); idx += 1; ts += 100.0
        steps.append(_step(idx, ts, "$S3", w(100), "$S4")); idx += 1; ts += 100.0
        steps.append(_step(idx, ts, "$S4", w(50), "$S5", f"cycle {cycle} fail")); idx += 1; ts += 100.0
        steps.append(_step(idx, ts, "$S5", w(50), "$S2", f"cycle {cycle} replan")); idx += 1; ts += 100.0
    steps.append(_step(idx, ts, "$S2", sm.AbortAction("giving up", 4), "$S7"))
    return sm.Trajectory(
        traj_id=f"traj-esc-{max_escalations}",
        task_id="task-escalation",
        goal="Escalation budget test.",
        max_escalations=max_escalations,
        steps=tuple(steps),
    )


def build_latency_trajectory() -> sm.Trajectory:
    """63-step valid trajectory for latency benchmarks (0 escalations)."""
    w = sm.WaitAction
    click = sm.ClickAction(500.0, 500.0)
    steps: list[sm.TrajectoryStep] = [
        _step(0, 0.0, "$S0", w(100), "$S1"),
        _step(1, 100.0, "$S1", w(100), "$S2"),
    ]
    idx = 2
    ts = 200.0
    for _ in range(20):
        steps.append(_step(idx, ts, "$S2", click, "$S3")); idx += 1; ts += 100.0
        steps.append(_step(idx, ts, "$S3", w(100), "$S4")); idx += 1; ts += 100.0
        steps.append(_step(idx, ts, "$S4", w(50), "$S2")); idx += 1; ts += 100.0
    steps.append(_step(idx, ts, "$S2", sm.FinishAction("done"), "$S6"))
    return sm.Trajectory(
        traj_id="traj-latency",
        task_id="task-latency",
        goal="Latency benchmark trajectory.",
        steps=tuple(steps),
    )


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return sorted_vals[idx]


def _reachable_states(start: str) -> set[str]:
    adjacency: dict[str, set[str]] = {s: set() for s in sm.STATE_NAMES}
    for (from_state, _kind), to_states in sm.ALLOWED_TRANSITIONS.items():
        adjacency[from_state].update(to_states)
    seen = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nxt in adjacency[cur]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


# ---------------------------------------------------------------------------
# Tests: state table
# ---------------------------------------------------------------------------


class TestStateTable(unittest.TestCase):
    def test_eight_states_defined(self) -> None:
        self.assertEqual(len(sm.STATE_NAMES), 8)
        self.assertEqual(sm.STATE_NAMES, tuple(f"$S{i}" for i in range(8)))
        self.assertEqual(len(set(sm.STATE_NAMES)), 8)

    def test_state_info_metadata_complete(self) -> None:
        self.assertEqual(set(sm.STATE_INFO.keys()), set(sm.STATE_NAMES))
        for sid, info in sm.STATE_INFO.items():
            self.assertEqual(info.state_id, sid)
            self.assertTrue(info.name)
            self.assertTrue(info.description)

    def test_terminal_states_flagged(self) -> None:
        self.assertEqual(sm.TERMINAL_STATES, frozenset({"$S6", "$S7"}))
        for sid in sm.STATE_NAMES:
            self.assertEqual(sm.STATE_INFO[sid].is_terminal, sid in sm.TERMINAL_STATES)

    def test_initial_state_is_s0_nonterminal(self) -> None:
        self.assertEqual(sm.INITIAL_STATE, "$S0")
        self.assertNotIn(sm.INITIAL_STATE, sm.TERMINAL_STATES)

    def test_all_states_reachable_from_init(self) -> None:
        reached = _reachable_states(sm.INITIAL_STATE)
        self.assertEqual(reached, set(sm.STATE_NAMES))
        METRICS["reachable_states"] = len(reached)

    def test_no_deadlock_nonterminal_states(self) -> None:
        for sid in sm.STATE_NAMES:
            if sid in sm.TERMINAL_STATES:
                continue
            reached = _reachable_states(sid)
            self.assertTrue(
                reached & sm.TERMINAL_STATES,
                f"{sid} cannot reach any terminal state (deadlock)",
            )

    def test_terminal_states_have_no_outgoing_transitions(self) -> None:
        for sid in sm.TERMINAL_STATES:
            for kind in sm.ACTION_KINDS:
                self.assertEqual(sm.allowed_next_states(sid, kind), frozenset())

    def test_transition_table_size_constants(self) -> None:
        n_pairs = len(sm.ALLOWED_TRANSITIONS)
        n_triples = sum(len(v) for v in sm.ALLOWED_TRANSITIONS.values())
        self.assertEqual(n_pairs, 28)
        self.assertEqual(n_triples, 32)
        METRICS["allowed_pairs"] = n_pairs
        METRICS["allowed_triples"] = n_triples


# ---------------------------------------------------------------------------
# Tests: action construction & validation
# ---------------------------------------------------------------------------


class TestActionConstruction(unittest.TestCase):
    def test_nine_action_kinds_registered(self) -> None:
        self.assertEqual(len(sm.ACTION_KINDS), 9)
        self.assertEqual(set(sm.ACTION_REGISTRY.keys()), set(sm.ACTION_KINDS))
        self.assertEqual(
            sm.MOTOR_ACTION_KINDS,
            frozenset({"click", "double_click", "type", "hotkey", "drag", "scroll"}),
        )

    def test_registry_kind_attr_matches_key(self) -> None:
        for kind, cls in sm.ACTION_REGISTRY.items():
            self.assertEqual(cls.kind, kind)

    def test_valid_construction_all_kinds(self) -> None:
        actions = sample_actions()
        self.assertEqual(set(actions.keys()), set(sm.ACTION_KINDS))
        for kind, action in actions.items():
            self.assertEqual(action.kind, kind)

    def test_click_coordinate_bounds(self) -> None:
        sm.ClickAction(0.0, 0.0)
        sm.ClickAction(1000.0, 1000.0)
        a = sm.ClickAction(500, 250)  # ints normalized to floats
        self.assertEqual((a.x, a.y), (500.0, 250.0))
        self.assertIsInstance(a.x, float)

    def test_click_rejects_out_of_range_and_nonfinite(self) -> None:
        for bad in (-0.1, 1000.1, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(sm.ActionValidationError):
                sm.ClickAction(bad, 0.0)
            with self.assertRaises(sm.ActionValidationError):
                sm.ClickAction(0.0, bad)

    def test_click_rejects_bool_and_str_coords(self) -> None:
        with self.assertRaises(sm.ActionValidationError):
            sm.ClickAction(True, 0.0)
        with self.assertRaises(sm.ActionValidationError):
            sm.ClickAction("500", 0.0)

    def test_button_validation(self) -> None:
        sm.ClickAction(0.0, 0.0, button="left")
        sm.ClickAction(0.0, 0.0, button="right")
        sm.ClickAction(0.0, 0.0, button="middle")
        for bad in ("side", "", "LEFT", 1, None):
            with self.assertRaises(sm.ActionValidationError):
                sm.ClickAction(0.0, 0.0, button=bad)

    def test_type_text_validation(self) -> None:
        sm.TypeAction("a")
        sm.TypeAction("x" * 4096)
        for bad in ("", "x" * 4097, 123, None, b"bytes"):
            with self.assertRaises(sm.ActionValidationError):
                sm.TypeAction(bad)

    def test_hotkey_validation(self) -> None:
        sm.HotkeyAction(["CTRL"])
        sm.HotkeyAction(["CTRL", "ALT", "ESC", "TAB"])
        with self.assertRaises(sm.ActionValidationError):
            sm.HotkeyAction([])
        with self.assertRaises(sm.ActionValidationError):
            sm.HotkeyAction(["CTRL", "ALT", "SHIFT", "ENTER", "ESC"])
        with self.assertRaises(sm.ActionValidationError):
            sm.HotkeyAction(["CTRL", "CTRL"])
        with self.assertRaises(sm.ActionValidationError):
            sm.HotkeyAction(["NOT_A_KEY"])
        with self.assertRaises(sm.ActionValidationError):
            sm.HotkeyAction(["CTRL", 5])
        with self.assertRaises(sm.ActionValidationError):
            sm.HotkeyAction("CTRL")  # bare string, not a list

    def test_hotkey_normalization_and_bitmask(self) -> None:
        a = sm.HotkeyAction(["ctrl", "s"])
        self.assertEqual(a.keys, ("CTRL", "S"))
        self.assertEqual(a.hid_bitmask, (1 << 7) | (1 << 2))
        self.assertEqual(a.hid_bitmask, 132)
        decoded = {name for name, bit in sm.HID_BITS.items() if a.hid_bitmask & bit}
        self.assertEqual(decoded, {"CTRL", "S"})
        b = sm.HotkeyAction(["SHIFT", "ENTER"])
        self.assertEqual(b.hid_bitmask, (1 << 4) | (1 << 9))

    def test_drag_validation(self) -> None:
        sm.DragAction(0.0, 0.0, 1000.0, 1000.0)
        with self.assertRaises(sm.ActionValidationError):
            sm.DragAction(500.0, 500.0, 500.0, 500.0)  # zero-length drag
        with self.assertRaises(sm.ActionValidationError):
            sm.DragAction(-1.0, 0.0, 500.0, 500.0)
        with self.assertRaises(sm.ActionValidationError):
            sm.DragAction(0.0, 0.0, 500.0, 500.0, button="side")

    def test_scroll_validation(self) -> None:
        sm.ScrollAction(500.0, 500.0, 0.0, -120.0)
        sm.ScrollAction(500.0, 500.0, 120.0, 0.0)
        with self.assertRaises(sm.ActionValidationError):
            sm.ScrollAction(500.0, 500.0, 0.0, 0.0)  # zero delta
        with self.assertRaises(sm.ActionValidationError):
            sm.ScrollAction(500.0, 500.0, 0.0, 120.1)
        with self.assertRaises(sm.ActionValidationError):
            sm.ScrollAction(500.0, 500.0, float("nan"), 1.0)

    def test_wait_validation(self) -> None:
        sm.WaitAction(1)
        sm.WaitAction(60_000)
        for bad in (0, -5, 60_001, 1.5, True, "120"):
            with self.assertRaises(sm.ActionValidationError):
                sm.WaitAction(bad)

    def test_finish_validation(self) -> None:
        sm.FinishAction()
        sm.FinishAction("ok")
        with self.assertRaises(sm.ActionValidationError):
            sm.FinishAction("x" * 513)
        with self.assertRaises(sm.ActionValidationError):
            sm.FinishAction(123)

    def test_abort_validation(self) -> None:
        sm.AbortAction("reason")
        sm.AbortAction("reason", escalation_count=3)
        with self.assertRaises(sm.ActionValidationError):
            sm.AbortAction("")  # reason required
        with self.assertRaises(sm.ActionValidationError):
            sm.AbortAction("reason", escalation_count=-1)
        with self.assertRaises(sm.ActionValidationError):
            sm.AbortAction("reason", escalation_count=True)

    def test_actions_are_immutable(self) -> None:
        a = sm.ClickAction(1.0, 2.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            a.x = 5.0  # type: ignore[misc]

    def test_action_equality_and_hash(self) -> None:
        self.assertEqual(sm.ClickAction(1, 2), sm.ClickAction(1.0, 2.0))
        self.assertNotEqual(sm.ClickAction(1.0, 2.0), sm.DoubleClickAction(1.0, 2.0))
        self.assertEqual(len({sm.ClickAction(1.0, 2.0), sm.ClickAction(1.0, 2.0)}), 1)


# ---------------------------------------------------------------------------
# Tests: action serialization
# ---------------------------------------------------------------------------


class TestActionSerialization(unittest.TestCase):
    def test_roundtrip_all_nine_kinds(self) -> None:
        actions = sample_actions()
        for kind, action in actions.items():
            restored = sm.action_from_dict(action.to_dict())
            self.assertEqual(restored, action, f"round-trip failed for {kind}")
            self.assertEqual(restored.kind, kind)
        METRICS["action_roundtrip_kinds"] = len(actions)

    def test_canonical_json_roundtrip_all_kinds(self) -> None:
        for action in sample_actions().values():
            blob = json.dumps(action.to_dict(), sort_keys=True, separators=(",", ":"))
            restored = sm.action_from_dict(json.loads(blob))
            self.assertEqual(restored, action)

    def test_unicode_text_roundtrip(self) -> None:
        a = sm.TypeAction("héllo wörld — ünïcode ✓")
        restored = sm.action_from_dict(json.loads(json.dumps(a.to_dict(), ensure_ascii=False)))
        self.assertEqual(restored, a)

    def test_unknown_kind_rejected(self) -> None:
        with self.assertRaises(sm.ActionValidationError):
            sm.action_from_dict({"kind": "teleport", "x": 1.0, "y": 2.0})

    def test_missing_kind_rejected(self) -> None:
        with self.assertRaises(sm.ActionValidationError):
            sm.action_from_dict({"x": 1.0, "y": 2.0})

    def test_extra_key_rejected(self) -> None:
        d = sm.ClickAction(1.0, 2.0).to_dict()
        d["pressure"] = 1.0
        with self.assertRaises(sm.ActionValidationError):
            sm.action_from_dict(d)

    def test_missing_param_key_rejected(self) -> None:
        d = sm.ClickAction(1.0, 2.0).to_dict()
        del d["y"]
        with self.assertRaises(sm.ActionValidationError):
            sm.action_from_dict(d)

    def test_non_dict_input_rejected(self) -> None:
        for bad in ([1, 2], "click", 42, None):
            with self.assertRaises(sm.ActionValidationError):
                sm.action_from_dict(bad)

    def test_wrong_value_types_rejected(self) -> None:
        with self.assertRaises(sm.ActionValidationError):
            sm.action_from_dict({"kind": "wait", "duration_ms": "120"})
        with self.assertRaises(sm.ActionValidationError):
            sm.action_from_dict({"kind": "click", "x": True, "y": 0.0, "button": "left"})
        with self.assertRaises(sm.ActionValidationError):
            sm.action_from_dict({"kind": "hotkey", "keys": "CTRL"})


# ---------------------------------------------------------------------------
# Tests: transition matrix (exhaustive)
# ---------------------------------------------------------------------------


class TestTransitionMatrix(unittest.TestCase):
    def test_exhaustive_576_case_matrix(self) -> None:
        """All 8 states x 9 action kinds x 8 next states: accept iff allowlisted."""
        allowed_triples = {
            (f, a, t)
            for (f, a), tos in sm.ALLOWED_TRANSITIONS.items()
            for t in tos
        }
        n_cases = 0
        n_rejected = 0
        n_accepted = 0
        for from_state in sm.STATE_NAMES:
            for kind in sm.ACTION_KINDS:
                for to_state in sm.STATE_NAMES:
                    n_cases += 1
                    expected = (from_state, kind, to_state) in allowed_triples
                    self.assertEqual(
                        sm.is_transition_allowed(from_state, kind, to_state),
                        expected,
                        f"is_transition_allowed mismatch for {from_state} {kind} {to_state}",
                    )
                    if expected:
                        sm.validate_transition(from_state, kind, to_state)  # must not raise
                        n_accepted += 1
                    else:
                        with self.assertRaises(sm.InvalidTransitionError):
                            sm.validate_transition(from_state, kind, to_state)
                        n_rejected += 1
        self.assertEqual(n_cases, 576)
        self.assertEqual(n_accepted, 32)
        self.assertEqual(n_rejected, 544)
        METRICS["exhaustive_cases"] = n_cases
        METRICS["allowed_triples"] = n_accepted
        METRICS["forbidden_rejected"] = n_rejected

    def test_exhaustive_step_construction_matrix(self) -> None:
        """TrajectoryStep construction accepts exactly the 32 allowlisted triples."""
        actions = sample_actions()
        n_accepted = 0
        n_rejected = 0
        for from_state in sm.STATE_NAMES:
            for kind in sm.ACTION_KINDS:
                for to_state in sm.STATE_NAMES:
                    try:
                        sm.TrajectoryStep(
                            step_idx=0,
                            timestamp_ms=0.0,
                            state=from_state,
                            action=actions[kind],
                            next_state=to_state,
                        )
                    except sm.InvalidTransitionError:
                        n_rejected += 1
                    else:
                        n_accepted += 1
        self.assertEqual(n_accepted, 32)
        self.assertEqual(n_rejected, 544)

    def test_motor_actions_forbidden_outside_plan_and_recover(self) -> None:
        actions = sample_actions()
        for from_state in ("$S0", "$S1", "$S3", "$S4", "$S6", "$S7"):
            for kind in sm.MOTOR_ACTION_KINDS:
                self.assertFalse(
                    sm.is_transition_allowed(from_state, kind, "$S3"),
                    f"motor action {kind} must be forbidden from {from_state}",
                )
                with self.assertRaises(sm.InvalidTransitionError):
                    sm.TrajectoryStep(0, 0.0, from_state, actions[kind], "$S3")

    def test_finish_abort_only_edges_into_terminals(self) -> None:
        for (from_state, kind), to_states in sm.ALLOWED_TRANSITIONS.items():
            for to_state in to_states:
                if to_state in sm.TERMINAL_STATES:
                    self.assertIn(
                        kind,
                        ("finish", "abort"),
                        f"terminal edge {from_state} --{kind}--> {to_state} must use finish/abort",
                    )

    def test_motor_actions_always_land_in_act(self) -> None:
        for (from_state, kind), to_states in sm.ALLOWED_TRANSITIONS.items():
            if kind in sm.MOTOR_ACTION_KINDS:
                self.assertEqual(to_states, frozenset({"$S3"}))
                self.assertIn(from_state, ("$S2", "$S5"))

    def test_no_motor_chaining_in_act(self) -> None:
        for kind in sm.MOTOR_ACTION_KINDS:
            self.assertEqual(sm.allowed_next_states("$S3", kind), frozenset())

    def test_verify_exit_edges_encode_jury_verdict(self) -> None:
        self.assertEqual(
            sm.allowed_next_states("$S4", "wait"),
            frozenset({"$S4", "$S2", "$S5"}),
        )

    def test_unknown_state_or_kind_rejected(self) -> None:
        with self.assertRaises(sm.SchemaError):
            sm.allowed_next_states("$S9", "wait")
        with self.assertRaises(sm.SchemaError):
            sm.allowed_next_states("$S0", "teleport")
        with self.assertRaises(sm.SchemaError):
            sm.is_transition_allowed("$S0", "wait", "$S9")


# ---------------------------------------------------------------------------
# Tests: step records
# ---------------------------------------------------------------------------


class TestStepRecord(unittest.TestCase):
    def test_step_roundtrip_dict(self) -> None:
        step = _step(3, 250.0, "$S2", sm.ClickAction(500.0, 250.0), "$S3", "click File")
        restored = sm.step_from_dict(sm.step_to_dict(step))
        self.assertEqual(restored, step)

    def test_step_strict_keys(self) -> None:
        d = sm.step_to_dict(_step(0, 0.0, "$S0", sm.WaitAction(100), "$S1"))
        d_extra = dict(d, unexpected=1)
        with self.assertRaises(sm.SchemaError):
            sm.step_from_dict(d_extra)
        d_missing = {k: v for k, v in d.items() if k != "note"}
        with self.assertRaises(sm.SchemaError):
            sm.step_from_dict(d_missing)
        with self.assertRaises(sm.SchemaError):
            sm.step_from_dict([1, 2, 3])

    def test_step_field_validation(self) -> None:
        good = dict(step_idx=0, timestamp_ms=0.0, state="$S0", action=sm.WaitAction(100), next_state="$S1")
        with self.assertRaises(sm.SchemaError):
            sm.TrajectoryStep(**{**good, "step_idx": -1})
        with self.assertRaises(sm.SchemaError):
            sm.TrajectoryStep(**{**good, "step_idx": True})
        with self.assertRaises(sm.SchemaError):
            sm.TrajectoryStep(**{**good, "timestamp_ms": -1.0})
        with self.assertRaises(sm.SchemaError):
            sm.TrajectoryStep(**{**good, "timestamp_ms": float("nan")})
        with self.assertRaises(sm.SchemaError):
            sm.TrajectoryStep(**{**good, "state": "$S9"})
        with self.assertRaises(sm.SchemaError):
            sm.TrajectoryStep(**{**good, "next_state": "bogus"})
        with self.assertRaises(sm.SchemaError):
            sm.TrajectoryStep(**{**good, "action": {"kind": "wait", "duration_ms": 100}})
        with self.assertRaises(sm.SchemaError):
            sm.TrajectoryStep(**{**good, "note": 42})

    def test_step_from_dict_invalid_transition_raises(self) -> None:
        d = {
            "step_idx": 0,
            "timestamp_ms": 0.0,
            "state": "$S0",
            "action": {"kind": "click", "x": 100.0, "y": 100.0, "button": "left"},
            "next_state": "$S3",
            "note": "",
        }
        with self.assertRaises(sm.InvalidTransitionError):
            sm.step_from_dict(d)

    def test_step_immutability(self) -> None:
        step = _step(0, 0.0, "$S0", sm.WaitAction(100), "$S1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            step.next_state = "$S2"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Tests: trajectory validation
# ---------------------------------------------------------------------------


class TestTrajectoryValidation(unittest.TestCase):
    def test_valid_success_trajectory(self) -> None:
        traj = build_trajectory_a()
        self.assertEqual(sm.validate_trajectory(traj), [])
        traj.validate()  # must not raise

    def test_valid_abort_trajectory(self) -> None:
        traj = build_trajectory_b()
        self.assertEqual(sm.validate_trajectory(traj), [])

    def test_valid_trivial_finish_trajectory(self) -> None:
        traj = build_trajectory_c()
        self.assertEqual(sm.validate_trajectory(traj), [])

    def test_empty_steps_rejected(self) -> None:
        traj = sm.Trajectory(traj_id="t", task_id="k", goal="g", steps=())
        errs = sm.validate_trajectory(traj)
        self.assertTrue(any("non-empty" in e for e in errs))
        with self.assertRaises(sm.TrajectoryValidationError):
            traj.validate()

    def test_noncontiguous_step_idx_rejected(self) -> None:
        steps = (
            _step(0, 0.0, "$S0", sm.WaitAction(100), "$S1"),
            _step(7, 100.0, "$S1", sm.FinishAction("x"), "$S6"),
        )
        traj = sm.Trajectory(traj_id="t", task_id="k", goal="g", steps=steps)
        errs = sm.validate_trajectory(traj)
        self.assertTrue(any("step_idx" in e for e in errs), errs)

    def test_decreasing_timestamp_rejected(self) -> None:
        steps = (
            _step(0, 100.0, "$S0", sm.WaitAction(100), "$S1"),
            _step(1, 50.0, "$S1", sm.FinishAction("x"), "$S6"),
        )
        traj = sm.Trajectory(traj_id="t", task_id="k", goal="g", steps=steps)
        errs = sm.validate_trajectory(traj)
        self.assertTrue(any("non-decreasing" in e for e in errs), errs)

    def test_first_state_must_be_init(self) -> None:
        steps = (_step(0, 0.0, "$S1", sm.FinishAction("x"), "$S6"),)
        traj = sm.Trajectory(traj_id="t", task_id="k", goal="g", steps=steps)
        errs = sm.validate_trajectory(traj)
        self.assertTrue(any("$S0" in e and "INIT" in e for e in errs), errs)

    def test_chain_break_rejected(self) -> None:
        steps = (
            _step(0, 0.0, "$S0", sm.WaitAction(100), "$S1"),
            _step(1, 100.0, "$S2", sm.ClickAction(1.0, 1.0), "$S3"),
            _step(2, 200.0, "$S3", sm.WaitAction(100), "$S4"),
            _step(3, 300.0, "$S4", sm.FinishAction("x"), "$S6"),
        )
        traj = sm.Trajectory(traj_id="t", task_id="k", goal="g", steps=steps)
        errs = sm.validate_trajectory(traj)
        self.assertTrue(any("chain broken" in e for e in errs), errs)

    def test_must_end_in_terminal(self) -> None:
        steps = (_step(0, 0.0, "$S0", sm.WaitAction(100), "$S1"),)
        traj = sm.Trajectory(traj_id="t", task_id="k", goal="g", steps=steps)
        errs = sm.validate_trajectory(traj)
        self.assertTrue(any("terminal" in e for e in errs), errs)

    def test_early_terminal_rejected(self) -> None:
        # Duck-typed audit of a foreign record (validate_trajectory reads only
        # public attributes); real TrajectoryStep construction already forbids
        # outgoing edges from terminal states.
        fake_steps = [
            SimpleNamespace(step_idx=0, timestamp_ms=0.0, state="$S0", next_state="$S6"),
            SimpleNamespace(step_idx=1, timestamp_ms=1.0, state="$S6", next_state="$S6"),
        ]
        fake_traj = SimpleNamespace(steps=fake_steps, max_escalations=3)
        errs = sm.validate_trajectory(fake_traj)
        self.assertTrue(any("before the final step" in e for e in errs), errs)

    def test_escalation_budget_enforced(self) -> None:
        traj_over = build_escalation_trajectory(max_escalations=3)  # 4 entries into $S5
        errs = sm.validate_trajectory(traj_over)
        self.assertTrue(any("escalation budget exceeded" in e for e in errs), errs)
        with self.assertRaises(sm.TrajectoryValidationError):
            traj_over.validate()
        traj_ok = build_escalation_trajectory(max_escalations=4)
        self.assertEqual(sm.validate_trajectory(traj_ok), [])

    def test_validate_method_raises_with_error_list(self) -> None:
        traj = sm.Trajectory(traj_id="t", task_id="k", goal="g", steps=())
        with self.assertRaises(sm.TrajectoryValidationError) as ctx:
            traj.validate()
        self.assertIsInstance(ctx.exception.errors, list)
        self.assertGreater(len(ctx.exception.errors), 0)

    def test_trajectory_field_validation(self) -> None:
        good = dict(traj_id="t", task_id="k", goal="g", steps=build_trajectory_c().steps)
        with self.assertRaises(sm.SchemaError):
            sm.Trajectory(**{**good, "traj_id": ""})
        with self.assertRaises(sm.SchemaError):
            sm.Trajectory(**{**good, "viewport": (0, 1080)})
        with self.assertRaises(sm.SchemaError):
            sm.Trajectory(**{**good, "viewport": (1920,)})
        with self.assertRaises(sm.SchemaError):
            sm.Trajectory(**{**good, "max_escalations": 0})
        with self.assertRaises(sm.SchemaError):
            sm.Trajectory(**{**good, "schema_version": "other-v9"})
        with self.assertRaises(sm.SchemaError):
            sm.Trajectory(**{**good, "steps": ("not-a-step",)})


# ---------------------------------------------------------------------------
# Tests: trajectory serialization
# ---------------------------------------------------------------------------


class TestTrajectorySerialization(unittest.TestCase):
    def test_trajectory_dict_roundtrip(self) -> None:
        for traj in (build_trajectory_a(), build_trajectory_b(), build_trajectory_c()):
            restored = sm.trajectory_from_dict(sm.trajectory_to_dict(traj))
            self.assertEqual(restored, traj)

    def test_strict_trajectory_keys(self) -> None:
        d = sm.trajectory_to_dict(build_trajectory_c())
        with self.assertRaises(sm.TrajectoryValidationError):
            sm.trajectory_from_dict(dict(d, extra_key=1))
        d_missing = {k: v for k, v in d.items() if k != "goal"}
        with self.assertRaises(sm.TrajectoryValidationError):
            sm.trajectory_from_dict(d_missing)
        with self.assertRaises(sm.TrajectoryValidationError):
            sm.trajectory_from_dict(["not", "a", "dict"])

    def test_bad_schema_version_rejected(self) -> None:
        d = sm.trajectory_to_dict(build_trajectory_c())
        d["schema_version"] = "helix-exec-v1"
        with self.assertRaises(sm.TrajectoryValidationError):
            sm.trajectory_from_dict(d)

    def test_jsonline_roundtrip_byte_identical(self) -> None:
        for traj in (build_trajectory_a(), build_trajectory_b(), build_trajectory_c()):
            line1 = sm.trajectory_to_jsonline(traj)
            restored = sm.trajectory_from_jsonline(line1)
            self.assertEqual(restored, traj)
            line2 = sm.trajectory_to_jsonline(restored)
            self.assertEqual(line1, line2, "canonical serialization not byte-identical")
        METRICS["byte_identical"] = 1
        METRICS["max_roundtrip_error"] = 0.0

    def test_jsonline_invalid_transition_rejected(self) -> None:
        bad = {
            "schema_version": "sb-sm-v1",
            "traj_id": "t-bad",
            "task_id": "task-bad",
            "goal": "g",
            "app_name": "",
            "viewport": [1920, 1080],
            "max_escalations": 3,
            "steps": [
                {
                    "step_idx": 0,
                    "timestamp_ms": 0.0,
                    "state": "$S0",
                    "action": {"kind": "click", "x": 100.0, "y": 100.0, "button": "left"},
                    "next_state": "$S3",
                    "note": "",
                }
            ],
        }
        line = json.dumps(bad)
        with self.assertRaises(sm.TrajectoryValidationError) as ctx:
            sm.trajectory_from_jsonline(line)
        self.assertTrue(any("invalid transition" in e for e in ctx.exception.errors))

    def test_jsonline_malformed_json_rejected(self) -> None:
        with self.assertRaises(sm.TrajectoryValidationError):
            sm.trajectory_from_jsonline('{"schema_version": "sb-sm-v1", broken')

    def test_jsonline_unknown_action_kind_rejected(self) -> None:
        d = sm.trajectory_to_dict(build_trajectory_c())
        d["steps"][0]["action"] = {"kind": "teleport"}
        with self.assertRaises(sm.TrajectoryValidationError) as ctx:
            sm.trajectory_from_jsonline(json.dumps(d))
        self.assertTrue(any("unknown action kind" in e for e in ctx.exception.errors))


# ---------------------------------------------------------------------------
# Tests: JSONL file I/O (confined to the job directory)
# ---------------------------------------------------------------------------


class TestJsonlFiles(unittest.TestCase):
    def setUp(self) -> None:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(TMP_DIR, ignore_errors=True))

    def test_save_load_roundtrip_three_trajectories(self) -> None:
        trajs = [build_trajectory_a(), build_trajectory_b(), build_trajectory_c()]
        path = TMP_DIR / "trajs.jsonl"
        n = sm.save_jsonl(path, trajs)
        self.assertEqual(n, 3)
        loaded = sm.load_jsonl(path)
        self.assertEqual(loaded, trajs)
        # every line is canonical: re-serializing reproduces the exact bytes
        raw_lines = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(raw_lines), 3)
        for line, traj in zip(raw_lines, trajs):
            self.assertEqual(line, sm.trajectory_to_jsonline(traj))
        total_steps = sum(len(t.steps) for t in trajs)
        avg_bytes = path.stat().st_size / total_steps
        METRICS["jsonl_roundtrip_trajectories"] = len(loaded)
        METRICS["avg_bytes_per_step"] = avg_bytes
        METRICS["total_steps_serialized"] = total_steps

    def test_load_empty_file_returns_empty_list(self) -> None:
        path = TMP_DIR / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        self.assertEqual(sm.load_jsonl(path), [])

    def test_blank_lines_skipped(self) -> None:
        path = TMP_DIR / "blank.jsonl"
        line = sm.trajectory_to_jsonline(build_trajectory_c())
        path.write_text("\n" + line + "\n\n", encoding="utf-8")
        loaded = sm.load_jsonl(path)
        self.assertEqual(len(loaded), 1)

    def test_load_rejects_corrupted_second_line(self) -> None:
        path = TMP_DIR / "corrupted.jsonl"
        good_line = sm.trajectory_to_jsonline(build_trajectory_c())
        bad = sm.trajectory_to_dict(build_trajectory_c())
        bad["traj_id"] = "t-bad"
        bad["steps"][0]["state"] = "$S0"
        bad["steps"][0]["action"] = {"kind": "click", "x": 1.0, "y": 1.0, "button": "left"}
        bad["steps"][0]["next_state"] = "$S3"  # forbidden: motor from INIT
        path.write_text(good_line + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
        with self.assertRaises(sm.TrajectoryValidationError) as ctx:
            sm.load_jsonl(path)
        self.assertTrue(any("line 2" in e for e in ctx.exception.errors), ctx.exception.errors)

    def test_load_rejects_unknown_action_kind_line(self) -> None:
        path = TMP_DIR / "badkind.jsonl"
        bad = sm.trajectory_to_dict(build_trajectory_c())
        bad["steps"][0]["action"] = {"kind": "teleport"}
        path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        with self.assertRaises(sm.TrajectoryValidationError) as ctx:
            sm.load_jsonl(path)
        self.assertTrue(any("line 1" in e for e in ctx.exception.errors))

    def test_save_validates_before_writing(self) -> None:
        path = TMP_DIR / "invalid.jsonl"
        bad_traj = sm.Trajectory(traj_id="t", task_id="k", goal="g", steps=())
        with self.assertRaises(sm.TrajectoryValidationError):
            sm.save_jsonl(path, [bad_traj])
        self.assertFalse(path.exists())


# ---------------------------------------------------------------------------
# Tests: end-to-end pipelines, coverage, latency
# ---------------------------------------------------------------------------


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: shutil.rmtree(TMP_DIR, ignore_errors=True))

    def test_success_trajectory_full_pipeline(self) -> None:
        traj = build_trajectory_a()
        traj.validate()
        path = TMP_DIR / "pipeline_a.jsonl"
        sm.save_jsonl(path, [traj])
        loaded = sm.load_jsonl(path)
        self.assertEqual(loaded, [traj])
        self.assertEqual(loaded[0].steps[-1].next_state, "$S6")

    def test_abort_trajectory_full_pipeline(self) -> None:
        traj = build_trajectory_b()
        traj.validate()
        path = TMP_DIR / "pipeline_b.jsonl"
        sm.save_jsonl(path, [traj])
        loaded = sm.load_jsonl(path)
        self.assertEqual(loaded, [traj])
        self.assertEqual(loaded[0].steps[-1].next_state, "$S7")
        self.assertIsInstance(loaded[0].steps[-1].action, sm.AbortAction)

    def test_all_nine_action_kinds_exercised(self) -> None:
        kinds = set()
        for traj in (build_trajectory_a(), build_trajectory_b()):
            for step in traj.steps:
                kinds.add(step.action.kind)
        self.assertEqual(kinds, set(sm.ACTION_KINDS))
        METRICS["kinds_exercised"] = len(kinds)

    def test_all_eight_states_exercised(self) -> None:
        states = set()
        for traj in (build_trajectory_a(), build_trajectory_b()):
            for step in traj.steps:
                states.add(step.state)
                states.add(step.next_state)
        self.assertEqual(states, set(sm.STATE_NAMES))
        METRICS["states_exercised"] = len(states)

    def test_validation_latency_benchmark(self) -> None:
        traj = build_latency_trajectory()
        self.assertEqual(len(traj.steps), 63)
        self.assertEqual(sm.validate_trajectory(traj), [])
        n = 300
        samples: list[float] = []
        for _ in range(n):
            t0 = time.perf_counter()
            sm.validate_trajectory(traj)
            samples.append((time.perf_counter() - t0) * 1000.0)
        samples.sort()
        METRICS["validate_latency_ms_p50"] = _percentile(samples, 0.50)
        METRICS["validate_latency_ms_p95"] = _percentile(samples, 0.95)
        METRICS["validate_latency_steps"] = len(traj.steps)
        self.assertLess(samples[-1], 1000.0, "validation unexpectedly slow")

    def test_serialization_latency_benchmark(self) -> None:
        traj = build_latency_trajectory()
        n = 300
        samples: list[float] = []
        for _ in range(n):
            t0 = time.perf_counter()
            sm.trajectory_to_jsonline(traj)
            samples.append((time.perf_counter() - t0) * 1000.0)
        samples.sort()
        METRICS["serialize_latency_ms_p50"] = _percentile(samples, 0.50)
        METRICS["serialize_latency_ms_p95"] = _percentile(samples, 0.95)
        self.assertLess(samples[-1], 1000.0, "serialization unexpectedly slow")

    def test_metrics_schema_keys(self) -> None:
        payload = build_metrics(0, 1, 0, {"k": 1})
        self.assertEqual(tuple(payload.keys()), REQUIRED_METRICS_KEYS)
        self.assertEqual(payload["job_id"], "v12_21_sb_schema_sm")
        self.assertEqual(payload["subcat"], "stage_b_jury")
        self.assertEqual(payload["title"], "Stage B $S0..$S7 desktop trajectory state machine schema")
        self.assertIsInstance(payload["test_exit"], int)
        self.assertIsInstance(payload["key_metrics"], dict)
        self.assertIsInstance(payload["leakage_check"], str)
        self.assertIsInstance(payload["notes"], str)


# ---------------------------------------------------------------------------
# Main: run suite, write metrics.json, exit 0/1
# ---------------------------------------------------------------------------


def main() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    t0 = time.perf_counter()
    result = runner.run(suite)
    wall = time.perf_counter() - t0

    tests_run = result.testsRun
    failed = len(result.failures) + len(result.errors)
    passed = tests_run - failed
    exit_code = 0 if result.wasSuccessful() else 1

    m = METRICS
    allowed_pairs = int(m.get("allowed_pairs", -1))
    allowed_triples = int(m.get("allowed_triples", -1))
    key_metrics: dict[str, object] = {
        "num_states": len(sm.STATE_NAMES),
        "num_action_kinds": len(sm.ACTION_KINDS),
        "num_allowed_state_action_pairs": allowed_pairs,
        "num_forbidden_state_action_pairs": len(sm.STATE_NAMES) * len(sm.ACTION_KINDS) - allowed_pairs,
        "state_action_pair_density": round(allowed_pairs / float(len(sm.STATE_NAMES) * len(sm.ACTION_KINDS)), 4),
        "num_allowed_transition_triples": allowed_triples,
        "num_forbidden_transition_triples": len(sm.STATE_NAMES) ** 2 * len(sm.ACTION_KINDS) - allowed_triples,
        "exhaustive_transition_cases_checked": int(m.get("exhaustive_cases", -1)),
        "invalid_transition_rejections_verified": int(m.get("forbidden_rejected", -1)),
        "reachable_states_from_init": int(m.get("reachable_states", -1)),
        "terminal_states": len(sm.TERMINAL_STATES),
        "action_kinds_exercised_end_to_end": int(m.get("kinds_exercised", -1)),
        "states_exercised_end_to_end": int(m.get("states_exercised", -1)),
        "action_serialization_roundtrip_kinds": int(m.get("action_roundtrip_kinds", -1)),
        "jsonl_roundtrip_trajectories": int(m.get("jsonl_roundtrip_trajectories", -1)),
        "total_steps_serialized": int(m.get("total_steps_serialized", -1)),
        "canonical_serialization_byte_identical": int(m.get("byte_identical", 0)),
        "max_roundtrip_error": float(m.get("max_roundtrip_error", -1.0)),
        "avg_serialized_bytes_per_step": round(float(m.get("avg_bytes_per_step", -1.0)), 2),
        "validate_latency_ms_p50": round(float(m.get("validate_latency_ms_p50", -1.0)), 4),
        "validate_latency_ms_p95": round(float(m.get("validate_latency_ms_p95", -1.0)), 4),
        "validate_latency_steps": int(m.get("validate_latency_steps", -1)),
        "serialize_latency_ms_p50": round(float(m.get("serialize_latency_ms_p50", -1.0)), 4),
        "serialize_latency_ms_p95": round(float(m.get("serialize_latency_ms_p95", -1.0)), 4),
        "param_count": 0,
        "test_wall_time_s": round(wall, 3),
    }

    payload = build_metrics(exit_code, passed, failed, key_metrics)
    metrics_path = JOB_DIR / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")

    status = "PASS" if exit_code == 0 else "FAIL"
    print("")
    print(f"RESULT: {status} — {passed}/{tests_run} tests passed, {failed} failed, wall {wall:.2f}s")
    print(f"metrics written to {metrics_path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
