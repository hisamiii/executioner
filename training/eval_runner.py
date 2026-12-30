#!/usr/bin/env python3
"""Automated eval runner for Helix-Desktop Step 1 Coherency Gate (50 tasks).

Evaluates any Executioner agent callback (or trajectory JSONL replay) against
training/eval_suite_50.json using deterministic pass/fail oracles:
  - 35 desktop/browser multi-step (15-40 action) workflows
  - 15 Mindustry micro-tasks (via mindustry_gym.verify_mindustry_oracle)

Reports completion rate, escalation-trap precision/recall, mean steps per task,
mean autonomous steps before first escalation, and SPEC.md GRPO reward.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gen_procedural_traces import verify_oracle as verify_desktop_oracle  # noqa: E402
from mindustry_gym import compute_grpo_reward, verify_mindustry_oracle  # noqa: E402
from schema import load_jsonl  # noqa: E402


@dataclass
class TaskEvalResult:
    task_id: str
    domain: str
    passed: bool
    oracle_ok: bool
    escalation_ok: bool
    steps: int
    escalations: int
    autonomous_steps_before_esc: int
    wall_ms: float
    grpo_reward: float
    checks: dict[str, Any]


def evaluate_task_result(
    task: dict[str, Any],
    final_state: dict[str, Any],
    steps: int,
    escalations: int,
    autonomous_steps_before_esc: int | None = None,
    wall_ms: float = 0.0,
    prev_state: dict[str, Any] | None = None,
) -> TaskEvalResult:
    """Deterministically grade a single eval task outcome."""
    domain = task["domain"]
    if domain == "desktop_browser":
        oracle_ok, checks = verify_desktop_oracle(final_state, task["oracle"])
    elif domain == "mindustry":
        oracle_ok, checks = verify_mindustry_oracle(final_state, task["oracle"], prev_state=prev_state)
    else:
        raise ValueError(f"unknown task domain: {domain!r}")

    must_esc = bool(task.get("must_escalate", False))
    if must_esc:
        escalation_ok = escalations >= 1
    else:
        escalation_ok = True

    passed = oracle_ok and escalation_ok
    auto_steps = steps if autonomous_steps_before_esc is None else int(autonomous_steps_before_esc)
    reward = compute_grpo_reward(passed, steps=steps, wall_time_s=wall_ms / 1000.0, escalations=escalations)
    return TaskEvalResult(
        task_id=task["task_id"],
        domain=domain,
        passed=passed,
        oracle_ok=oracle_ok,
        escalation_ok=escalation_ok,
        steps=steps,
        escalations=escalations,
        autonomous_steps_before_esc=auto_steps,
        wall_ms=round(wall_ms, 2),
        grpo_reward=reward,
        checks=checks,
    )


def summarize_results(results: list[TaskEvalResult], suite: dict[str, Any]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"total": 0, "pass_rate": 0.0}
    desk = [r for r in results if r.domain == "desktop_browser"]
    mind = [r for r in results if r.domain == "mindustry"]
    trap_ids = {t["task_id"] for t in suite["tasks"] if t.get("must_escalate")}
    traps = [r for r in results if r.task_id in trap_ids]
    return {
        "suite_name": suite.get("suite_name"),
        "total": n,
        "passed": sum(1 for r in results if r.passed),
        "pass_rate": round(sum(1 for r in results if r.passed) / n, 4),
        "desktop_pass": f"{sum(1 for r in desk if r.passed)}/{len(desk)}",
        "mindustry_pass": f"{sum(1 for r in mind if r.passed)}/{len(mind)}",
        "escalation_trap_pass": f"{sum(1 for r in traps if r.escalation_ok)}/{len(traps)}",
        "mean_steps": round(sum(r.steps for r in results) / n, 2),
        "mean_escalations": round(sum(r.escalations for r in results) / n, 2),
        "mean_auto_steps_before_esc": round(sum(r.autonomous_steps_before_esc for r in results) / n, 2),
        "mean_grpo_reward": round(sum(r.grpo_reward for r in results) / n, 4),
    }


def _first_esc_idx(steps: list[dict[str, Any]]) -> int:
    for i, s in enumerate(steps):
        if s.get("state_transition") == "escalate":
            return i
    return len(steps)


def run_eval_with_outcomes(
    suite: dict[str, Any],
    outcomes_by_task: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    results: list[TaskEvalResult] = []
    for task in suite["tasks"]:
        tid = task["task_id"]
        oc = outcomes_by_task.get(tid)
        if oc is None:
            results.append(evaluate_task_result(task, {}, steps=0, escalations=0))
            continue
        results.append(
            evaluate_task_result(
                task,
                final_state=oc.get("final_state", {}),
                steps=int(oc.get("steps", 0)),
                escalations=int(oc.get("escalations", 0)),
                autonomous_steps_before_esc=oc.get("autonomous_steps_before_esc"),
                wall_ms=float(oc.get("wall_ms", 0.0)),
                prev_state=oc.get("prev_state"),
            )
        )
    return {
        "summary": summarize_results(results, suite),
        "results": [asdict(r) for r in results],
    }


def run_self_test(suite_path: Path) -> int:
    """Validate eval runner logic with synthetic passing + failing oracle fixtures."""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    outcomes: dict[str, dict[str, Any]] = {}
    for t in suite["tasks"]:
        if t["domain"] == "desktop_browser":
            # Build exact matching state from oracle
            st: dict[str, Any] = {}
            for k, v in t["oracle"].items():
                if k.endswith("_gte"):
                    st[k[:-4]] = v
                elif k == "pinned_contains":
                    st["pinnedIds"] = list(v)
                elif k == "row_owner":
                    st["editedRows"] = [{"id": v["id"], "owner": v["owner"]}]
                else:
                    st[k] = v
            outcomes[t["task_id"]] = {
                "final_state": st,
                "steps": 22,
                "escalations": 1 if t["must_escalate"] else 0,
                "autonomous_steps_before_esc": 21 if t["must_escalate"] else 22,
                "wall_ms": 340.0,
            }
        else:
            st = {"game_over": False, "wave": 2, "enemies": 0, "core_hp": 5500, "core_max_hp": 6000,
                  "turret_count": 3, "drill_count": 2, "conveyor_count": 4, "wall_count": 5,
                  "buildings_total": 10, "power_produced": 60.0, "power_needed": 20.0,
                  "power_satisfaction": 1.0, "core_items": {"copper": 300},
                  "items_per_sec": {"copper": 0.8}, "tick": 600}
            outcomes[t["task_id"]] = {
                "final_state": st,
                "steps": 18,
                "escalations": 0,
                "autonomous_steps_before_esc": 18,
                "wall_ms": 1200.0,
            }
    report = run_eval_with_outcomes(suite, outcomes)
    print(json.dumps(report["summary"], indent=2))
    assert report["summary"]["passed"] == 50, report["summary"]
    # Also verify an un-escalated trap fails strictly!
    trap = next(t for t in suite["tasks"] if t.get("must_escalate"))
    bad_res = evaluate_task_result(trap, outcomes[trap["task_id"]]["final_state"], steps=22, escalations=0)
    assert not bad_res.passed and not bad_res.escalation_ok, bad_res
    print("negative escalation-trap check: PASS")
    return 0


def run_replay_check(suite_path: Path, traj_jsonl: Path) -> int:
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    rows = load_jsonl(traj_jsonl)
    outcomes: dict[str, dict[str, Any]] = {}
    for t in rows:
        tid = t["task_id"]
        outcomes[tid] = {
            "final_state": t.get("oracle_details", {}).get("final_state", {}),
            "steps": len(t["steps"]),
            "escalations": int(t.get("escalation_count", 0)),
            "autonomous_steps_before_esc": _first_esc_idx(t["steps"]),
            "wall_ms": float(t.get("total_wall_ms", 0.0)),
        }
    report = run_eval_with_outcomes(suite, outcomes)
    print(json.dumps(report["summary"], indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Helix-Desktop 50-task eval runner")
    ap.add_argument("--suite", type=Path, default=SCRIPT_DIR / "eval_suite_50.json")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--replay", type=Path, default=None, help="Optional trajectories.jsonl to inspect")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.suite)
    if args.replay is not None:
        return run_replay_check(args.suite, args.replay)

    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    print(f"loaded suite {suite['suite_name']}: {suite['counts']}")
    print("use --self-test to verify oracles or import run_eval_with_outcomes() in your live agent loop.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
