#!/usr/bin/env python3
"""Deterministic unit tests for ``credit_assign.py`` (job v12_25_sb_credit_assign).

Run with:
    ./training/.venv/bin/python test_module.py

Uses stdlib ``unittest`` only (no pytest dependency).  All randomness comes
from explicitly seeded ``random.Random`` instances; torch tensors are built
from Python lists (no torch RNG).  Exit code 0 iff every test passes.
Writes ``metrics.json`` next to this file before exiting.

Test highlights
---------------
* Telescoping identity  sum_t gamma^t F_t == gamma^T Phi(s_T) - Phi(s_0)
  on seeded random trajectories (exact PBRS algebra).
* Optimal-policy invariance on an enumerated MDP: 729 exhaustive
  deterministic policies + 200 seeded history-dependent policies, checking
  (a) per-step return shift == gamma^(T-t) Phi(s_T) - Phi(s_t) exactly,
  (b) constant trajectory shift -Phi(s_0) for terminated episodes,
  (c) pairwise return-difference preservation,
  (d) identical argmax policy sets (shaped vs unshaped),
  (e) bounded boundary deviation for truncated episodes.
* Demonstration that a NON-zero terminal potential breaks invariance
  (validates that the terminal_potential == 0 enforcement is load-bearing).
* Loop penalties: sign checks, credit redistribution, invariance of totals.
* DPO pair construction (margin filtering, ties, determinism, validation)
  and DPO loss (log-2 at reference, monotonicity, numerical stability,
  torch batch parity, gradient signs).
* Zero-GT-peeking source scan of the shaping path.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import random
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import credit_assign as ca  # noqa: E402

# Metrics collected across tests; written into metrics.json by main().
METRICS: dict[str, object] = {}

TOL = 1e-9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_state(
    done: int,
    total: int = 3,
    slots: int = 0,
    px: float = 5.0,
    trans: str = "advance_checklist",
    rev: bool = True,
    terminal: bool = False,
) -> ca.StepState:
    return ca.StepState(
        checklist_done=done,
        checklist_total=total,
        slots_filled=slots,
        px_changed_pct=px,
        state_transition=trans,
        reversible=rev,
        terminal=terminal,
    )


def make_verdict(score: float, n_steps: int, wall: float = 0.0, esc: int = 0, unsafe: int = 0) -> ca.JuryVerdict:
    return ca.JuryVerdict(
        score=score,
        n_steps=n_steps,
        wall_seconds=wall,
        escalations=esc,
        unsafe_clicks=unsafe,
        success=score > 0.0,
    )


def base_returns_to_go(st: ca.ShapedTrajectory, cfg: ca.ShapingConfig) -> list[float]:
    """Per-step returns-to-go of the SAME episode without shaping."""
    T = len(st.step_rewards)
    return ca.returns_to_go([cfg.step_cost] * T, st.terminal_reward, cfg.gamma)


# ---------------------------------------------------------------------------
# ChecklistChain MDP used for the enumerated invariance test.
#
# Levels 0..3 (3 = terminal goal).  Actions at level < 3:
#   advance -> level+1 (px=5.0, visible progress)
#   stall   -> same level (px=0.0, below loop_px_epsilon -> stall counter++)
#   back    -> level-1 (px=5.0, revisits earlier signature -> visit counter++)
# Episodes truncate at T_MAX steps (verdict fail).  Start state has
# slots_filled=2 so Phi(s_0) != 0 and the invariance shift is non-trivial.
# ---------------------------------------------------------------------------

MDP_TOTAL = 3
MDP_GOAL = 3
MDP_T_MAX = 12
MDP_START_SLOTS = 2
MDP_ACTIONS = ("advance", "stall", "back")

CFG_MDP = ca.ShapingConfig(
    gamma=0.97,
    w_progress=1.0,
    w_slots=0.15,
    lambda_stall=0.05,
    lambda_visit=0.03,
    stall_cap=8,
    visit_cap=4,
    loop_px_epsilon=0.5,
    w_success=1.0,
    alpha_steps=0.02,
    beta_wall=0.0,
    gamma_escalations=0.0,
    delta_unsafe=0.0,
    step_cost=0.0,
)


def mdp_rollout(policy_fn, cfg: ca.ShapingConfig):
    """Roll out one ChecklistChain episode.

    ``policy_fn(level, stall, prior_visits) -> action``.  Returns
    ``(states, verdict, driver_aug)`` where ``driver_aug`` is the list of
    ``(stall, visits)`` the driver maintained incrementally (checked against
    ``ca.augment_history`` by the caller).
    """
    states = [make_state(0, MDP_TOTAL, MDP_START_SLOTS, px=0.0, trans="stay")]
    driver_aug = [(0, 0)]
    level = 0
    stall = 0
    seen = {(0, MDP_START_SLOTS): 1}
    prev_sig = (0, MDP_START_SLOTS)
    for _ in range(MDP_T_MAX):
        sig = (level, MDP_START_SLOTS)
        prior_visits = seen.get(sig, 0) - 1
        action = policy_fn(level, stall, prior_visits)
        if action == "advance":
            new_level, px, trans = level + 1, 5.0, "advance_checklist"
        elif action == "stall":
            new_level, px, trans = level, 0.0, "stay"
        elif action == "back":
            new_level, px, trans = max(0, level - 1), 5.0, "backtrack"
        else:
            raise ValueError(f"bad action {action!r}")
        terminated = new_level >= MDP_GOAL
        states.append(
            make_state(new_level, MDP_TOTAL, MDP_START_SLOTS, px=px, trans=trans, terminal=terminated)
        )
        new_sig = (new_level, MDP_START_SLOTS)
        if terminated:
            stall = 0
        elif new_sig == prev_sig and px < cfg.loop_px_epsilon:
            stall += 1
        else:
            stall = 0
        seen[new_sig] = seen.get(new_sig, 0) + 1
        prev_sig = new_sig
        level = new_level
        driver_aug.append((stall, seen[new_sig] - 1))
        if terminated:
            break
    T = len(states) - 1
    if states[-1].terminal:
        verdict = make_verdict(1.0, T)
    else:
        verdict = make_verdict(-1.0, T)
    return states, verdict, driver_aug


def enumerate_mdp_policies():
    """Yield (policy_name, policy_fn) for 729 exhaustive + 200 seeded policies."""
    decision_states = [(lvl, sb) for lvl in (0, 1, 2) for sb in (0, 1)]
    n = len(decision_states)
    total = len(MDP_ACTIONS) ** n
    for code in range(total):
        table = {}
        c = code
        for ds in decision_states:
            table[ds] = MDP_ACTIONS[c % len(MDP_ACTIONS)]
            c //= len(MDP_ACTIONS)

        def make_fn(table):
            def fn(level, stall, visits):
                return table[(level, min(stall, 1))]
            return fn

        yield f"exhaustive#{code}", make_fn(table)
    for i in range(200):
        rng = random.Random(91000 + i)
        table: dict[tuple[int, int, int], str] = {}

        def make_fn(rng, table):
            def fn(level, stall, visits):
                key = (level, stall, visits)
                if key not in table:
                    table[key] = rng.choice(MDP_ACTIONS)
                return table[key]
            return fn

        yield f"random#{i}", make_fn(rng, table)


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------

class TestCreditAssign(unittest.TestCase):

    # -- PBRS algebra ------------------------------------------------------

    def test_01_telescoping_identity_random_trajectories(self):
        """sum_t gamma^t F_t == gamma^T Phi(s_T) - Phi(s_0) on seeded random episodes."""
        max_err = 0.0
        trials = 0
        cfgs = [
            ca.ShapingConfig(gamma=0.97),
            ca.ShapingConfig(gamma=0.9, lambda_stall=0.2, lambda_visit=0.1, w_slots=0.5),
            ca.ShapingConfig(gamma=1.0, w_progress=2.0, stall_cap=3, visit_cap=2),
        ]
        for cfg in cfgs:
            rng = random.Random(20251222)
            for _ in range(200):
                T = rng.randint(1, 15)
                total = rng.choice([1, 3, 5])
                done = 0
                slots = rng.randint(0, 8)
                states = [make_state(done, total, slots, px=0.0, trans="stay")]
                for t in range(T):
                    r = rng.random()
                    if r < 0.4 and done < total:
                        done += 1
                        px, trans = rng.uniform(1.0, 30.0), "advance_checklist"
                    elif r < 0.6:
                        px, trans = rng.uniform(0.0, 0.4), "stay"
                    elif r < 0.8 and done > 0:
                        done -= 1
                        px, trans = rng.uniform(1.0, 10.0), "backtrack"
                    else:
                        px, trans = rng.uniform(0.0, 50.0), rng.choice(["stay", "retry"])
                    slots = min(8, max(0, slots + rng.choice([-1, 0, 0, 1])))
                    terminal = (t == T - 1) and (rng.random() < 0.7)
                    states.append(make_state(done, total, slots, px=px, trans=trans, terminal=terminal))
                lhs, rhs, err = ca.telescoping_identity(states, cfg)
                max_err = max(max_err, err)
                trials += 1
        METRICS["telescoping_trajectories_checked"] = trials
        METRICS["telescoping_max_abs_err"] = max_err
        self.assertLess(max_err, TOL, f"telescoping identity violated: {max_err}")

    def test_02_terminal_potential_enforced(self):
        """terminal_potential != 0 must raise unless the escape hatch is used."""
        cfg_bad = dataclasses.replace(CFG_MDP, terminal_potential=0.5)
        states = [make_state(0), make_state(1), make_state(3, terminal=True)]
        verdict = make_verdict(1.0, 2)
        with self.assertRaises(ValueError):
            ca.shape_trajectory(states, verdict, cfg_bad)
        st = ca.shape_trajectory(states, verdict, cfg_bad, allow_nonzero_terminal_potential=True)
        self.assertTrue(math.isfinite(st.total_return))
        METRICS["terminal_potential_enforcement"] = 1

    def test_03_policy_invariance_enumerated_mdp(self):
        """Ng et al. (1999) invariance, checked exactly on an enumerated MDP."""
        records = []
        aug_mismatch = 0
        for name, fn in enumerate_mdp_policies():
            states, verdict, driver_aug = mdp_rollout(fn, CFG_MDP)
            augs = ca.augment_history(states, CFG_MDP)
            if [(a.stall, a.visits) for a in augs] != driver_aug:
                aug_mismatch += 1
            st = ca.shape_trajectory(states, verdict, CFG_MDP)
            G_base = base_returns_to_go(st, CFG_MDP)
            T = len(states) - 1
            gamma = CFG_MDP.gamma
            # exact per-step identity: dG_t = gamma^(T-t) Phi(s_T) - Phi(s_t)
            step_err = 0.0
            for t in range(T):
                dG = st.returns_to_go[t] - G_base[t]
                expected = (gamma ** (T - t)) * st.potentials[T] - st.potentials[t]
                step_err = max(step_err, abs(dG - expected))
            shift = ca.shaped_return_shift(st)
            expected_shift = (gamma ** T) * st.potentials[T] - st.potentials[0]
            records.append(
                {
                    "name": name,
                    "terminated": st.terminated,
                    "T": T,
                    "G_base0": G_base[0],
                    "G_shaped0": st.total_return,
                    "shift": shift,
                    "expected_shift": expected_shift,
                    "step_err": step_err,
                    "tel_err": st.telescoping_abs_err,
                    "phi0": st.potentials[0],
                    "max_abs_phi": max(abs(p) for p in st.potentials),
                    "G_base": G_base,
                    "G_shaped": list(st.returns_to_go),
                }
            )
        n_pol = len(records)
        terminated = [r for r in records if r["terminated"]]
        truncated = [r for r in records if not r["terminated"]]

        max_step_err = max(r["step_err"] for r in records)
        max_tel_err = max(r["tel_err"] for r in records)
        max_shift_err = max(abs(r["shift"] - r["expected_shift"]) for r in records)
        # terminated: shift must equal the CONSTANT -Phi(s_0)
        max_const_err = max(abs(r["shift"] + r["phi0"]) for r in terminated) if terminated else 0.0
        # truncated: |shift + Phi(s_0)| <= gamma^T * max|Phi| (boundary bound)
        bound_violation = 0.0
        for r in truncated:
            bound = (CFG_MDP.gamma ** r["T"]) * r["max_abs_phi"]
            bound_violation = max(bound_violation, abs(r["shift"] + r["phi0"]) - bound)
        bound_violation = max(0.0, bound_violation)

        # pairwise return-difference preservation among terminated policies
        pair_err = 0.0
        sample = terminated[:600]
        for i in range(len(sample)):
            for j in range(i + 1, len(sample)):
                a, b = sample[i], sample[j]
                d_shaped = a["G_shaped0"] - b["G_shaped0"]
                d_base = a["G_base0"] - b["G_base0"]
                pair_err = max(pair_err, abs(d_shaped - d_base))

        # argmax over terminated policies (exact guarantee) and full class
        def argmax_set(key, recs, tol=1e-9):
            best = max(r[key] for r in recs)
            return {r["name"] for r in recs if r[key] >= best - tol}

        am_base_term = argmax_set("G_base0", terminated)
        am_shaped_term = argmax_set("G_shaped0", terminated)
        term_mismatch = len(am_base_term.symmetric_difference(am_shaped_term))
        am_base_all = argmax_set("G_base0", records)
        am_shaped_all = argmax_set("G_shaped0", records)
        full_agree = int(am_base_all == am_shaped_all)

        # credit redistribution: shaping must change per-step returns (t >= 1)
        redistribution = 0.0
        for r in records:
            for t in range(1, len(r["G_base"])):
                redistribution = max(redistribution, abs(r["G_shaped"][t] - r["G_base"][t]))

        METRICS["invariance_policies_enumerated"] = n_pol
        METRICS["invariance_terminated_policies"] = len(terminated)
        METRICS["invariance_truncated_policies"] = len(truncated)
        METRICS["invariance_augmentation_mismatches"] = aug_mismatch
        METRICS["invariance_max_step_shift_err"] = max_step_err
        METRICS["invariance_max_traj_shift_err"] = max_shift_err
        METRICS["invariance_max_const_shift_err"] = max_const_err
        METRICS["invariance_max_return_diff_err"] = pair_err
        METRICS["invariance_terminated_argmax_mismatches"] = term_mismatch
        METRICS["invariance_full_class_argmax_agreement"] = full_agree
        METRICS["invariance_truncated_max_bound_violation"] = bound_violation
        METRICS["invariance_telescoping_max_abs_err"] = max_tel_err
        METRICS["credit_redistribution_max_abs"] = redistribution

        self.assertEqual(aug_mismatch, 0, "driver/augment_history disagreement")
        self.assertLess(max_step_err, TOL, f"per-step shift identity violated: {max_step_err}")
        self.assertLess(max_tel_err, TOL, f"telescoping violated: {max_tel_err}")
        self.assertLess(max_shift_err, TOL, f"trajectory shift identity violated: {max_shift_err}")
        self.assertLess(max_const_err, TOL, f"constant-shift invariance violated: {max_const_err}")
        self.assertLess(pair_err, TOL, f"pairwise return differences not preserved: {pair_err}")
        self.assertEqual(term_mismatch, 0, "argmax over terminated policies changed")
        self.assertEqual(full_agree, 1, "full-class argmax changed (boundary effect too large)")
        self.assertLessEqual(bound_violation, 1e-12, f"truncated bound violated: {bound_violation}")
        self.assertGreater(redistribution, 1e-6, "shaping did not redistribute per-step credit")

    def test_04_nonzero_terminal_potential_breaks_invariance(self):
        """With Phi(terminal) != 0 the policy ranking CAN flip (boundary condition)."""
        cfg = ca.ShapingConfig(
            gamma=0.9,
            w_progress=0.0,
            w_slots=0.0,
            lambda_stall=0.0,
            lambda_visit=0.0,
            w_success=1.0,
            alpha_steps=0.0,
            beta_wall=0.0,
            gamma_escalations=0.0,
            delta_unsafe=0.0,
            step_cost=0.0,
            terminal_potential=1.0,
        )
        s0 = make_state(0, px=0.0, trans="stay")
        s1 = make_state(1)
        sT = make_state(3, trans="done", terminal=True)
        # Policy A: 1 action to terminal, verdict 0.5.  Policy B: 2 actions, verdict 0.6.
        stA = ca.shape_trajectory([s0, sT], make_verdict(0.5, 1), cfg, allow_nonzero_terminal_potential=True)
        stB = ca.shape_trajectory([s0, s1, sT], make_verdict(0.6, 2), cfg, allow_nonzero_terminal_potential=True)
        # unshaped: B (0.486) beats A (0.45)
        self.assertLess(stA.base_return, stB.base_return)
        # shaped: A (1.35) beats B (1.296) -> ranking FLIPPED
        self.assertGreater(stA.total_return, stB.total_return)
        # with terminal_potential = 0 the flip disappears (shaped == base here)
        cfg0 = dataclasses.replace(cfg, terminal_potential=0.0)
        stA0 = ca.shape_trajectory([s0, sT], make_verdict(0.5, 1), cfg0)
        stB0 = ca.shape_trajectory([s0, s1, sT], make_verdict(0.6, 2), cfg0)
        self.assertLess(stA0.total_return, stB0.total_return)
        METRICS["nonzero_terminal_potential_flip_demonstrated"] = 1

    # -- loop penalties ------------------------------------------------------

    def test_05_loop_penalty_direction_and_invariance(self):
        """Loop penalties live inside Phi: negative F on stall, totals invariant."""
        cfg = dataclasses.replace(CFG_MDP, alpha_steps=0.0, w_slots=0.0)
        s0 = make_state(0, slots=0, px=0.0, trans="stay")
        s1 = make_state(1, slots=0)
        # divergent continuations from s1: advance vs stall
        s2_adv = make_state(2, slots=0)
        s2_stall = make_state(1, slots=0, px=0.0, trans="stay")
        phi1 = ca.potential(ca.augment_history([s0, s1], cfg)[1], cfg)
        phi_adv = ca.potential(ca.augment_history([s0, s1, s2_adv], cfg)[2], cfg)
        phi_stall = ca.potential(ca.augment_history([s0, s1, s2_stall], cfg)[2], cfg)
        f_adv = ca.shaping_reward(phi1, phi_adv, cfg.gamma)
        f_stall = ca.shaping_reward(phi1, phi_stall, cfg.gamma)
        self.assertGreater(f_adv, 0.0)
        self.assertLess(f_stall, 0.0)
        self.assertGreater(f_adv, f_stall)
        # removing the loop terms removes the extra penalty
        cfg_noloop = dataclasses.replace(cfg, lambda_stall=0.0, lambda_visit=0.0)
        phi1n = ca.potential(ca.augment_history([s0, s1], cfg_noloop)[1], cfg_noloop)
        phi_stalln = ca.potential(ca.augment_history([s0, s1, s2_stall], cfg_noloop)[2], cfg_noloop)
        f_stall_noloop = ca.shaping_reward(phi1n, phi_stalln, cfg_noloop.gamma)
        self.assertGreater(f_stall_noloop, f_stall)

        # full trajectories: direct vs looping, same terminal verdict
        direct = [s0, make_state(1, slots=0), make_state(2, slots=0), make_state(3, slots=0, trans="done", terminal=True)]
        looping = [s0]
        for _ in range(5):
            looping.append(make_state(0, slots=0, px=0.0, trans="stay"))
        looping += [make_state(1, slots=0), make_state(2, slots=0), make_state(3, slots=0, trans="done", terminal=True)]
        v_direct = make_verdict(1.0, len(direct) - 1)
        v_loop = make_verdict(1.0, len(looping) - 1)
        st_d = ca.shape_trajectory(direct, v_direct, cfg)
        st_l = ca.shape_trajectory(looping, v_loop, cfg)
        # every stall step gets a strictly negative shaping reward
        # (transitions 0..4 are s0->stall1 .. stall4->stall5; transition 5 is the recovery advance)
        stall_rews = st_l.shaping_rewards[0:5]
        self.assertTrue(all(r < 0.0 for r in stall_rews), f"stall rewards not negative: {stall_rews}")
        # direct progress steps between non-terminal states get positive shaping
        # rewards; the FINAL transition into the terminal state carries the expected
        # PBRS terminal drop F = gamma*Phi(terminal) - Phi(s_{T-1}) = -Phi(s_{T-1}),
        # exactly compensated by the undistorted terminal reward in the return-to-go.
        self.assertGreater(st_d.shaping_rewards[0], 0.0)
        self.assertGreater(st_d.shaping_rewards[1], 0.0)
        self.assertAlmostEqual(
            st_d.shaping_rewards[-1], -st_d.potentials[-2], delta=TOL
        )
        # totals: both terminated -> identical constant shift -Phi(s_0)
        shift_d = ca.shaped_return_shift(st_d)
        shift_l = ca.shaped_return_shift(st_l)
        self.assertAlmostEqual(shift_d, shift_l, delta=TOL)
        self.assertAlmostEqual(shift_d, -st_d.potentials[0], delta=TOL)
        self.assertLess(st_d.telescoping_abs_err, TOL)
        self.assertLess(st_l.telescoping_abs_err, TOL)
        METRICS["loop_f_advance"] = f_adv
        METRICS["loop_f_stall"] = f_stall
        METRICS["loop_f_stall_no_loop_terms"] = f_stall_noloop
        METRICS["loop_stall_steps_negative"] = sum(1 for r in stall_rews if r < 0.0)
        METRICS["loop_shift_invariance_err"] = abs(shift_d - shift_l)
        METRICS["pbrs_terminal_drop_f"] = st_d.shaping_rewards[-1]

    # -- advantages / returns ------------------------------------------------

    def test_06_returns_to_go_hand_computed(self):
        """Backward recursion matches hand computation; gamma edge cases."""
        G = ca.returns_to_go([1.0, 2.0, 3.0], 10.0, 0.5)
        self.assertEqual(G, [4.0, 6.0, 8.0])  # G2=3+5, G1=2+4, G0=1+3
        G1 = ca.returns_to_go([1.0, 2.0, 3.0], 10.0, 1.0)
        self.assertEqual(G1, [16.0, 15.0, 13.0])
        self.assertEqual(ca.returns_to_go([], 5.0, 0.9), [])
        G0 = ca.returns_to_go([1.0, 2.0], 10.0, 1e-9)
        self.assertAlmostEqual(G0[0], 1.0, places=6)  # ~only immediate reward survives
        METRICS["returns_to_go_hand_check"] = 1

    def test_07_group_relative_advantages(self):
        """GRPO-style normalization incl. zero-variance guard."""
        adv = ca.group_relative_advantages([1.0, 2.0, 3.0])
        mean = 2.0
        std = math.sqrt(2.0 / 3.0)
        for a, r in zip(adv, [1.0, 2.0, 3.0]):
            self.assertAlmostEqual(a, (r - mean) / (std + 1e-4), places=12)
        self.assertEqual(ca.group_relative_advantages([]), [])
        self.assertEqual(ca.group_relative_advantages([5.0]), [0.0])
        zero_var = ca.group_relative_advantages([2.0, 2.0, 2.0, 2.0])
        self.assertEqual(zero_var, [0.0, 0.0, 0.0, 0.0])  # no NaN
        self.assertTrue(all(math.isfinite(a) for a in zero_var))
        METRICS["group_adv_zero_variance_max_abs"] = max(abs(a) for a in zero_var)

    def test_08_branch_step_advantages_ragged(self):
        """Per-step group baseline across branches of different lengths."""
        branches = [[1.0, 2.0, 3.0], [2.0, 4.0], [3.0, 6.0, 9.0, 12.0]]
        out = ca.branch_step_advantages(branches)
        self.assertEqual([len(o) for o in out], [3, 2, 4])
        # step 0 column [1,2,3]: mean 2, std sqrt(2/3)
        std0 = math.sqrt(2.0 / 3.0)
        self.assertAlmostEqual(out[0][0], (1.0 - 2.0) / (std0 + 1e-4), places=12)
        self.assertAlmostEqual(out[2][0], (3.0 - 2.0) / (std0 + 1e-4), places=12)
        # step 3 column has only branch 2 -> zero variance -> 0.0
        self.assertEqual(out[2][3], 0.0)
        self.assertEqual(ca.branch_step_advantages([]), [])
        METRICS["branch_step_advantages_ragged_ok"] = 1

    # -- DPO pair construction ----------------------------------------------

    def _branch_group(self):
        """4 branches from shared prefix [s0]; diverge_idx=0."""
        cfg = dataclasses.replace(
            CFG_MDP, gamma_escalations=0.3, delta_unsafe=1.0, beta_wall=0.01
        )
        s0 = make_state(0, slots=MDP_START_SLOTS, px=0.0, trans="stay")

        def lvl(n, px=5.0, trans="advance_checklist", terminal=False):
            return make_state(n, slots=MDP_START_SLOTS, px=px, trans=trans, terminal=terminal)

        a_states = (s0, lvl(1), lvl(2), lvl(3, trans="done", terminal=True))
        b_states = (s0, lvl(0, px=0.0, trans="stay"), lvl(0, px=0.0, trans="stay"), lvl(1), lvl(2), lvl(3, trans="done", terminal=True))
        c_states = (s0, lvl(1), lvl(0, trans="backtrack"), lvl(1), lvl(2), lvl(3, trans="done", terminal=True))
        d_states = tuple([s0] + [lvl(0, px=0.0, trans="stay") for _ in range(MDP_T_MAX)])
        branches = [
            ca.Branch("A_direct", a_states, make_verdict(1.0, 3, wall=1.0), 0),
            ca.Branch("B_stally", b_states, make_verdict(1.0, 5, wall=2.0), 0),
            ca.Branch("C_wobbly", c_states, make_verdict(1.0, 5, wall=2.0), 0),
            ca.Branch("D_fail", d_states, make_verdict(-1.0, MDP_T_MAX, wall=6.0), 0),
        ]
        return cfg, branches

    def test_09_preference_pair_construction(self):
        """Pairs from branching rollouts: ordering, margin, ties, determinism."""
        cfg, branches = self._branch_group()
        scores = {b.branch_id: ca.score_branch(b, cfg) for b in branches}
        # robust ordering: direct best, fail worst
        self.assertGreater(scores["A_direct"], scores["B_stally"])
        self.assertGreater(scores["A_direct"], scores["C_wobbly"])
        self.assertGreater(scores["A_direct"], scores["D_fail"])
        self.assertGreater(scores["B_stally"], scores["D_fail"])
        self.assertGreater(scores["C_wobbly"], scores["D_fail"])

        pairs = ca.build_preference_pairs(branches, cfg, margin=0.0)
        # every emitted pair is score-consistent
        for p in pairs:
            self.assertGreater(p.chosen_return, p.rejected_return)
            self.assertGreater(p.margin, 0.0)
        pair_set = {(p.chosen_id, p.rejected_id) for p in pairs}
        # A beats everyone, D loses to everyone
        for other in ("B_stally", "C_wobbly", "D_fail"):
            self.assertIn(("A_direct", other), pair_set)
        for other in ("A_direct", "B_stally", "C_wobbly"):
            self.assertIn((other, "D_fail"), pair_set)
        # B vs C is an EXACT tie in real arithmetic (same T, same verdict ->
        # same base return; both terminated -> same -Phi(s_0) shift).  Their
        # shaped sums differ by ~1 ULP (1.1e-16); the default tie_eps=1e-12
        # must filter that float noise into "ambiguous", not a phantom pair.
        self.assertNotIn(("B_stally", "C_wobbly"), pair_set)
        self.assertNotIn(("C_wobbly", "B_stally"), pair_set)
        self.assertEqual(len(pairs), 5)  # 6 unordered pairs minus the B-C tie

        # determinism
        pairs2 = ca.build_preference_pairs(branches, cfg, margin=0.0)
        self.assertEqual(pairs, pairs2)

        # margin filtering: only gaps > max(margin, tie_eps) survive
        margin = 0.5
        pairs_m = ca.build_preference_pairs(branches, cfg, margin=margin)
        expected = set()
        ids = sorted(scores)
        threshold = max(margin, 1e-12)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                diff = scores[ids[i]] - scores[ids[j]]
                if diff > threshold:
                    expected.add((ids[i], ids[j]))
                elif -diff > threshold:
                    expected.add((ids[j], ids[i]))
        self.assertEqual({(p.chosen_id, p.rejected_id) for p in pairs_m}, expected)
        self.assertTrue({(p.chosen_id, p.rejected_id) for p in pairs_m} <= pair_set)

        # exact ties produce no pair: duplicate of A under a new id
        tie_branch = ca.Branch("E_tie", branches[0].states, branches[0].verdict, 0)
        pairs_tie = ca.build_preference_pairs(branches + [tie_branch], cfg, margin=0.0)
        tie_set = {(p.chosen_id, p.rejected_id) for p in pairs_tie}
        self.assertNotIn(("A_direct", "E_tie"), tie_set)
        self.assertNotIn(("E_tie", "A_direct"), tie_set)

        # verdict agreement: chosen branch never has a worse Jury score
        agree = sum(
            1
            for p in pairs
            if next(b for b in branches if b.branch_id == p.chosen_id).verdict.score
            >= next(b for b in branches if b.branch_id == p.rejected_id).verdict.score
        )

        # PBRS pair-ordering invariance: for TERMINATED branches sharing the
        # prefix, shaped G_d = unshaped G_d - Phi(s_d) with the SAME constant
        # Phi(s_d) for every branch in the group, so the chosen/rejected
        # assignment is identical to unshaped scoring (exact theorem consequence).
        def unshaped_score(b):
            st = ca.shape_trajectory(b.states, b.verdict, cfg)
            return base_returns_to_go(st, cfg)[b.diverge_idx]

        unshaped = {b.branch_id: unshaped_score(b) for b in branches}
        terminated_ids = {b.branch_id for b in branches if b.states[-1].terminal}
        shaped_order = {
            (p.chosen_id, p.rejected_id)
            for p in pairs
            if p.chosen_id in terminated_ids and p.rejected_id in terminated_ids
        }
        unshaped_order = set()
        ids = sorted(unshaped)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b2 = ids[i], ids[j]
                if a in terminated_ids and b2 in terminated_ids:
                    diff = unshaped[a] - unshaped[b2]
                    if diff > 1e-12:
                        unshaped_order.add((a, b2))
                    elif -diff > 1e-12:
                        unshaped_order.add((b2, a))
        self.assertEqual(shaped_order, unshaped_order)
        for b in branches:
            if b.branch_id in terminated_ids:
                st = ca.shape_trajectory(b.states, b.verdict, cfg)
                d = b.diverge_idx
                shift = st.returns_to_go[d] - base_returns_to_go(st, cfg)[d]
                self.assertAlmostEqual(shift, -st.potentials[d], delta=TOL)

        METRICS["dpo_pairs_constructed"] = len(pairs)
        METRICS["dpo_pairs_skipped_at_margin_0_5"] = len(pairs) - len(pairs_m)
        METRICS["dpo_pair_score_order_consistency"] = 1.0
        METRICS["dpo_pair_verdict_agreement"] = agree / max(len(pairs), 1)
        METRICS["dpo_pair_ordering_invariance_vs_unshaped"] = 1
        METRICS["dpo_tie_pairs_skipped_by_tie_eps"] = 1
        METRICS["dpo_branch_scores"] = {k: round(v, 6) for k, v in sorted(scores.items())}

    def test_10_preference_pair_validation(self):
        """Malformed branching groups must raise ValueError."""
        cfg, branches = self._branch_group()
        with self.assertRaises(ValueError):
            ca.build_preference_pairs(branches[:1], cfg)  # need >= 2
        with self.assertRaises(ValueError):
            ca.build_preference_pairs(branches, cfg, margin=-0.1)
        with self.assertRaises(ValueError):
            ca.build_preference_pairs(branches, cfg, tie_eps=-1e-9)
        bad_div = [branches[0], dataclasses.replace(branches[1], diverge_idx=1)]
        with self.assertRaises(ValueError):
            ca.build_preference_pairs(bad_div, cfg)
        bad_prefix = [branches[0], dataclasses.replace(branches[1], states=(make_state(2),) + branches[1].states[1:])]
        with self.assertRaises(ValueError):
            ca.build_preference_pairs(bad_prefix, cfg)
        dup = [branches[0], dataclasses.replace(branches[1], branch_id=branches[0].branch_id)]
        with self.assertRaises(ValueError):
            ca.build_preference_pairs(dup, cfg)
        with self.assertRaises(ValueError):
            ca.score_branch(dataclasses.replace(branches[0], diverge_idx=99), cfg)
        METRICS["dpo_validation_checks"] = 7

    # -- DPO loss ------------------------------------------------------------

    def test_11_dpo_loss_scalar(self):
        """log-2 at reference, monotonicity, beta=0, numerical stability."""
        log2 = math.log(2.0)
        # policy == reference -> log(2)
        l = ca.dpo_loss_scalar(-1.0, -2.0, -1.0, -2.0, 0.1)
        self.assertAlmostEqual(l, log2, delta=1e-12)
        METRICS["dpo_loss_at_ref_abs_err"] = abs(l - log2)
        # beta = 0 -> log(2) regardless of logps
        self.assertAlmostEqual(ca.dpo_loss_scalar(-0.1, -9.0, -3.0, -0.2, 0.0), log2, delta=1e-12)
        # monotonic decreasing in the chosen-vs-rejected logp gap
        gaps = [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0]
        losses = [ca.dpo_loss_scalar(g, 0.0, 0.0, 0.0, 0.5) for g in gaps]
        for a, b in zip(losses, losses[1:]):
            self.assertGreater(a, b)
        # numerical stability at extreme logits (no overflow)
        big_pos = ca.dpo_loss_scalar(10000.0, 0.0, 0.0, 0.0, 0.1)   # logits = +1000
        big_neg = ca.dpo_loss_scalar(-10000.0, 0.0, 0.0, 0.0, 0.1)  # logits = -1000
        self.assertTrue(math.isfinite(big_pos) and math.isfinite(big_neg))
        self.assertLess(big_pos, 1e-300)
        self.assertAlmostEqual(big_neg, 1000.0, delta=1e-9)
        # invalid inputs
        with self.assertRaises(ValueError):
            ca.dpo_loss_scalar(float("nan"), 0.0, 0.0, 0.0, 0.1)
        with self.assertRaises(ValueError):
            ca.dpo_loss_scalar(0.0, 0.0, 0.0, 0.0, -0.1)
        METRICS["dpo_loss_monotonic_ok"] = 1
        METRICS["dpo_loss_extreme_logits_finite"] = 1

    def test_12_dpo_loss_torch_parity_and_gradients(self):
        """Batched torch DPO matches scalar; gradient signs are correct."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch not available")
        beta = 0.1
        data = [
            (-1.0, -2.0, -1.5, -2.5),
            (-0.5, -0.4, -0.5, -0.4),
            (-3.0, -1.0, -2.0, -2.0),
            (-0.1, -5.0, -0.2, -4.0),
            (-2.0, -2.0, -1.0, -1.0),
            (-4.0, -0.5, -3.0, -0.5),
            (-1.2, -1.1, -1.2, -1.1),
            (-0.7, -2.9, -0.9, -2.2),
        ]
        lc = torch.tensor([d[0] for d in data], dtype=torch.float64)
        lr = torch.tensor([d[1] for d in data], dtype=torch.float64)
        rc = torch.tensor([d[2] for d in data], dtype=torch.float64)
        rr = torch.tensor([d[3] for d in data], dtype=torch.float64)
        loss_t = ca.dpo_loss_torch(lc, lr, rc, rr, beta)
        loss_s = sum(ca.dpo_loss_scalar(*d, beta) for d in data) / len(data)
        err = abs(float(loss_t) - loss_s)
        self.assertLess(err, 1e-12)
        METRICS["dpo_torch_scalar_max_abs_err"] = err

        # gradient signs: dL/dlogp_chosen < 0 < dL/dlogp_rejected
        lc1 = torch.tensor(-1.0, dtype=torch.float64, requires_grad=True)
        lr1 = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
        rc1 = torch.tensor(-1.5, dtype=torch.float64)
        rr1 = torch.tensor(-2.5, dtype=torch.float64)
        loss1 = ca.dpo_loss_torch(lc1, lr1, rc1, rr1, beta)
        loss1.backward()
        self.assertIsNotNone(lc1.grad)
        self.assertIsNotNone(lr1.grad)
        self.assertLess(float(lc1.grad), 0.0)
        self.assertGreater(float(lr1.grad), 0.0)
        self.assertLessEqual(abs(float(lc1.grad)), beta + 1e-12)
        self.assertLessEqual(abs(float(lr1.grad)), beta + 1e-12)
        METRICS["dpo_gradient_sign_ok"] = 1
        METRICS["dpo_loss_torch_batch"] = float(loss_t)

    # -- zero-GT-peeking guard ------------------------------------------------

    def test_13_no_gt_peeking_source_scan(self):
        """Shaping path must not reference oracle/GT fields from schema.py."""
        import dataclasses as dc

        # 1) StepState cannot even carry GT fields
        field_names = {f.name for f in dc.fields(ca.StepState)}
        leaked = field_names.intersection(ca.FORBIDDEN_GT_FIELDS)
        self.assertEqual(leaked, set(), f"StepState carries GT fields: {leaked}")
        # 2) shaping-path sources are clean
        targets = [
            ca.StepState,
            ca.AugmentedState,
            ca.augment_history,
            ca.potential,
            ca.shaping_reward,
            ca.telescoping_identity,
            ca.terminal_reward,
            ca.returns_to_go,
            ca.shape_trajectory,
            ca.group_relative_advantages,
            ca.branch_step_advantages,
            ca.score_branch,
            ca.build_preference_pairs,
            ca.dpo_loss_scalar,
        ]
        hits = []
        for t in targets:
            hits.extend(ca.scan_source_for_gt_peeking(inspect.getsource(t)))
        self.assertEqual(hits, [], f"GT field references in shaping path: {hits}")
        METRICS["gt_peeking_scan_hits"] = len(hits)
        METRICS["gt_peeking_scan_targets"] = len(targets)

    # -- edge cases -----------------------------------------------------------

    def test_14_edge_cases(self):
        """Input validation and degenerate trajectories."""
        # StepState validation
        with self.assertRaises(ValueError):
            make_state(0, slots=9)
        with self.assertRaises(ValueError):
            make_state(0, px=101.0)
        with self.assertRaises(ValueError):
            make_state(0, px=float("nan"))
        with self.assertRaises(ValueError):
            make_state(0, trans="fly")
        with self.assertRaises(ValueError):
            make_state(4, total=3)
        with self.assertRaises(ValueError):
            make_state(-1)
        # JuryVerdict validation
        with self.assertRaises(ValueError):
            make_verdict(2.0, 1)
        with self.assertRaises(ValueError):
            make_verdict(0.5, -1)
        # ShapingConfig validation
        with self.assertRaises(ValueError):
            ca.ShapingConfig(gamma=0.0)
        with self.assertRaises(ValueError):
            ca.ShapingConfig(gamma=1.5)
        with self.assertRaises(ValueError):
            ca.ShapingConfig(gamma=float("nan"))
        # shape_trajectory input validation
        cfg = CFG_MDP
        v = make_verdict(1.0, 1)
        with self.assertRaises(ValueError):
            ca.shape_trajectory([make_state(0)], v, cfg)  # need >= 2 states
        with self.assertRaises(ValueError):
            ca.shape_trajectory(
                [make_state(0), make_state(1, terminal=True), make_state(2, terminal=True)], v, cfg
            )
        with self.assertRaises(ValueError):
            ca.augment_history([], cfg)
        # degenerate but valid: checklist_total = 0 (no division by zero)
        z_states = [make_state(0, total=0, px=0.0, trans="stay"), make_state(0, total=0, trans="done", terminal=True)]
        st = ca.shape_trajectory(z_states, make_verdict(0.0, 1), cfg)
        self.assertTrue(all(math.isfinite(r) for r in st.returns_to_go))
        self.assertTrue(math.isfinite(st.total_return))
        # single-step episode
        one = [make_state(0, px=0.0, trans="stay"), make_state(3, trans="done", terminal=True)]
        st1 = ca.shape_trajectory(one, make_verdict(1.0, 1), cfg)
        self.assertEqual(len(st1.returns_to_go), 1)
        self.assertAlmostEqual(
            st1.returns_to_go[0], st1.step_rewards[0] + cfg.gamma * st1.terminal_reward, delta=1e-12
        )
        # terminal reward hand-check (SPEC formula)
        cfg_spec = dataclasses.replace(
            cfg, w_success=1.0, alpha_steps=0.02, beta_wall=0.01, gamma_escalations=0.3, delta_unsafe=1.0
        )
        r = ca.terminal_reward(make_verdict(1.0, 6, wall=4.2, esc=2, unsafe=1), cfg_spec)
        self.assertAlmostEqual(r, 1.0 - 0.12 - 0.042 - 0.6 - 1.0, delta=1e-12)
        METRICS["edge_case_checks"] = 17
        METRICS["terminal_reward_hand_check"] = 1

    # -- end-to-end ------------------------------------------------------------

    def test_15_end_to_end_schema_trajectory(self):
        """Full pipeline on a helix-exec-v1-style episode + branching DPO."""
        cfg = dataclasses.replace(
            CFG_MDP, beta_wall=0.01, gamma_escalations=0.3, delta_unsafe=1.0
        )
        # 3-item checklist; $S0 typed at step 2; misclick retry at step 3;
        # popup backtrack at step 5; done at step 6.
        states = [
            make_state(0, 3, 0, px=0.0, trans="stay"),
            make_state(1, 3, 0, px=8.5, trans="advance_checklist"),
            make_state(1, 3, 1, px=3.2, trans="stay"),
            make_state(1, 3, 1, px=0.0, trans="retry"),
            make_state(2, 3, 1, px=6.1, trans="advance_checklist"),
            make_state(2, 3, 1, px=0.0, trans="backtrack"),
            make_state(3, 3, 1, px=9.4, trans="done", terminal=True),
        ]
        verdict = make_verdict(1.0, 6, wall=4.2)
        st = ca.shape_trajectory(states, verdict, cfg)
        self.assertLess(st.telescoping_abs_err, 1e-12)
        self.assertTrue(st.terminated)
        # terminated -> constant shift -Phi(s_0)
        self.assertAlmostEqual(ca.shaped_return_shift(st), -st.potentials[0], delta=1e-12)
        self.assertAlmostEqual(st.total_return, st.returns_to_go[0], delta=1e-15)
        self.assertTrue(all(math.isfinite(g) for g in st.returns_to_go))
        # terminal reward hand-check: 1 - 0.02*6 - 0.01*4.2 = 0.838
        self.assertAlmostEqual(st.terminal_reward, 0.838, delta=1e-12)
        # the misclick retry step (transition s2->s3, index 2) gets a negative
        # shaping reward; the recovery advance (transition s3->s4, index 3) positive
        self.assertLess(st.shaping_rewards[2], 0.0)
        self.assertGreater(st.shaping_rewards[3], 0.0)

        # branching from prefix states[:3] (diverge at action index 2)
        prefix = states[:3]
        alt = [
            make_state(1, 3, 1, px=0.0, trans="stay"),
            make_state(1, 3, 1, px=0.0, trans="stay"),
            make_state(2, 3, 1, px=6.1, trans="advance_checklist"),
            make_state(3, 3, 1, px=9.4, trans="done", terminal=True),
        ]
        b1 = ca.Branch("b1_direct", tuple(states), verdict, 2)
        b2 = ca.Branch("b2_stally", tuple(prefix + alt), make_verdict(1.0, 7, wall=5.0), 2)
        pairs = ca.build_preference_pairs([b1, b2], cfg, margin=0.0)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].chosen_id, "b1_direct")
        self.assertEqual(pairs[0].rejected_id, "b2_stally")
        self.assertGreater(pairs[0].margin, 0.0)

        # group advantages over the two branch totals: finite, mean-centered
        totals = [ca.score_branch(b1, cfg), ca.score_branch(b2, cfg)]
        adv = ca.group_relative_advantages(totals)
        self.assertTrue(all(math.isfinite(a) for a in adv))
        self.assertAlmostEqual(sum(adv), 0.0, delta=0.01)
        self.assertGreater(adv[0], 0.0)  # better branch -> positive advantage
        self.assertLess(adv[1], 0.0)
        METRICS["e2e_terminal_reward"] = st.terminal_reward
        METRICS["e2e_total_return"] = st.total_return
        METRICS["e2e_shift"] = ca.shaped_return_shift(st)
        METRICS["e2e_pair_margin"] = pairs[0].margin
        METRICS["e2e_misclick_step_shaping_reward"] = st.shaping_rewards[2]
        METRICS["e2e_recovery_step_shaping_reward"] = st.shaping_rewards[3]

    def test_16_determinism(self):
        """Same inputs -> same outputs across repeated calls (pure functions)."""
        cfg, branches = self._branch_group()
        p1 = ca.build_preference_pairs(branches, cfg, margin=0.1)
        p2 = ca.build_preference_pairs(branches, cfg, margin=0.1)
        self.assertEqual(p1, p2)
        states, verdict, _ = mdp_rollout(lambda l, s, v: "advance", CFG_MDP)
        a = ca.shape_trajectory(states, verdict, CFG_MDP)
        b = ca.shape_trajectory(states, verdict, CFG_MDP)
        self.assertEqual(a, b)
        METRICS["determinism_repeated_calls_identical"] = 1


# ---------------------------------------------------------------------------
# Main: run suite, write metrics.json, exit 0 iff all pass
# ---------------------------------------------------------------------------

LEAKAGE_CHECK = (
    "Pure functional library: no parameters are fit to any data, so no train/test "
    "split exists and no CV leakage is possible. Per-step shaping uses ONLY "
    "agent-observable features (checklist_done/total, slots_filled, px_changed_pct, "
    "state_transition); oracle/GT fields from schema.py (target_bbox_px, "
    "target_element_id, oracle_verified, oracle_details) are absent from StepState "
    "and from every shaping-path function, enforced by test_13 (dataclass field "
    "intersection + inspect.getsource scan, 0 hits). The Jury verdict is "
    "terminal-only (it is the reward, not a per-step feature). All tests use "
    "deterministic synthetic trajectories from fixed seeds (random.Random(20251222) "
    "etc.); the read-only reference files (schema.py, V10_FORENSICS_AND_V11_SPEC.md, "
    "foveafocus_v10_per_sample.jsonl) are never imported or read by the module or "
    "tests. No network, no GPU/NPU, no checkpoint loads."
)

NOTES = (
    "PBRS shaping F=gamma*Phi(s')-Phi(s) with Phi(terminal)=0 gives exact "
    "optimal-policy invariance on the history-augmented MDP (stall/visit counters "
    "inside Phi keep loop penalties invariance-safe). Verified exactly on 929 "
    "enumerated policies: per-step shift == gamma^(T-t)*Phi(s_T)-Phi(s_t), "
    "trajectory shift == -Phi(s_0) for terminated episodes, pairwise return "
    "differences preserved, argmax unchanged; truncated episodes bounded by "
    "gamma^T*max|Phi|. DPO pairs from branching rollouts scored by shaped "
    "return-to-go at the divergence point; margin filtering skips near-ties. "
    "See NOTES.md for formulas and the v12 recommendation."
)


def main() -> None:
    t0 = time.perf_counter()
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestCreditAssign)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    runtime = time.perf_counter() - t0

    failed = len(result.failures) + len(result.errors)
    passed = result.testsRun - failed
    exit_code = 0 if (failed == 0 and result.testsRun > 0) else 1

    key_metrics = dict(METRICS)
    key_metrics["tests_run"] = result.testsRun
    key_metrics["test_runtime_seconds"] = round(runtime, 3)
    key_metrics["shaping_config_param_count"] = ca.ShapingConfig().param_count
    key_metrics["module_trainable_param_count"] = 0  # parameter-free functional module

    metrics = {
        "job_id": "v12_25_sb_credit_assign",
        "subcat": "stage_b_jury",
        "title": "Step-level credit assignment & discounted terminal reward shaper",
        "test_exit": exit_code,
        "tests_passed": passed,
        "tests_failed": failed,
        "key_metrics": key_metrics,
        "leakage_check": LEAKAGE_CHECK,
        "notes": NOTES,
    }
    out = HERE / "metrics.json"
    out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print("")
    print("=" * 64)
    if exit_code == 0:
        print(f"PASS: {passed}/{result.testsRun} tests passed, 0 failed ({runtime:.2f}s)")
    else:
        print(f"FAIL: {passed}/{result.testsRun} passed, {failed} failed ({runtime:.2f}s)")
    print(f"metrics.json written: {out}")
    print("=" * 64)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
