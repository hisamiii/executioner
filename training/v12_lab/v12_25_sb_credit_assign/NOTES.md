# v12_25_sb_credit_assign — Notes, Formulas & v12 Recommendation

**Job:** `v12_25_sb_credit_assign` · **Category:** `executioner v12_lab / stage_b_jury` · **CU:** `$0` CPU-only
**Deliverables:** `credit_assign.py` (module), `test_module.py` (16 unittest tests, exit 0), `metrics.json`, this file.
**Test result:** `16/16 PASS` in `~0.8 s` on CPU (`./training/.venv/bin/python test_module.py`), bit-deterministic across runs.

---

## 1. What was built

A pure-functional, parameter-free credit-assignment pipeline for multi-step
Executioner trajectories (schema `helix-exec-v1`), combining:

| Component | Function | Guarantee |
| --- | --- | --- |
| Terminal Jury verdict → reward | `terminal_reward` | SPEC Stage B/C formula |
| Discounted terminal shaper | `returns_to_go`, `shape_trajectory` | exact backward recursion |
| Potential-based shaping (PBRS) | `potential`, `shaping_reward`, `telescoping_identity` | **optimal-policy invariance** (Ng et al. 1999) |
| Loop penalties | inside `Phi` via stall/visit counters (`augment_history`) | invariance-safe on augmented MDP |
| Group-relative advantages | `group_relative_advantages`, `branch_step_advantages` | GRPO-style, zero-variance guard |
| DPO pairs from branching rollouts | `score_branch`, `build_preference_pairs` | margin + tie_eps filtering, deterministic |
| DPO loss | `dpo_loss_scalar`, `dpo_loss_torch` | stable softplus form, torch parity < 1e-15 |

Zero-GT-peeking: `StepState` carries agent-observable features only; oracle
fields (`target_bbox_px`, `target_element_id`, `oracle_verified`, …) are
absent from the dataclass and from every shaping-path function — enforced by
`test_13` (field intersection + `inspect.getsource` scan, **0 hits**). The
Jury verdict is terminal-only (it *is* the reward).

---

## 2. Formulas

**Potential** (history-augmented state `(s, stall, visits)`, counters capped
so `Phi` is bounded):

```
Phi(s, stall, visits) = w_prog·(done/total) + w_slots·(slots_filled/8)
                        − λ_stall·min(stall, stall_cap) − λ_visit·min(visits, visit_cap)
Phi(terminal) ≡ 0                      # enforced; see Finding 4
```

**Shaping reward** (Ng, Harada & Russell 1999):

```
F(s,s') = γ·Phi(s') − Phi(s)           r'_t = step_cost + F_t
```

**Telescoping identity** (machine-checked by `telescoping_identity`, max err
`6.2e-16` over 600 seeded random episodes):

```
Σ_t γ^t·F_t = γ^T·Phi(s_T) − Phi(s_0)
```

**Terminal reward** (SPEC Stage B/C):

```
R = w_success·score − α·n_steps − β·wall_s − γ_esc·escalations − δ·unsafe_clicks
```

**Return-to-go** (discounted terminal shaper; exact backward recursion):

```
G_t = r_t + γ·G_{t+1},  G_{T−1} = r_{T−1} + γ·R
```

**Per-step shift identity** (verified exactly on 929 enumerated policies,
max err `7.2e-16`):

```
G'_t − G_t = γ^(T−t)·Phi(s_T) − Phi(s_t)     →  −Phi(s_t)  when terminated
```

**DPO loss** (Rafailov et al. 2023), computed as `softplus(−logits)`:

```
L = −log σ( β·[(logp_c − ref_c) − (logp_r − ref_r)] )
```

**Pair rule:** branch score = `G_{diverge_idx}` (shaped return-to-go at the
shared divergence state); pair emitted iff `|gap| > max(margin, tie_eps)`
with `tie_eps = 1e-12` default.

---

## 3. Findings (all machine-verified in `test_module.py`)

1. **Exact optimal-policy invariance holds on the history-augmented MDP.**
   Enumerated MDP (`ChecklistChain`: advance/stall/back, T_max=12): 729
   exhaustive deterministic policies + 200 seeded history-dependent policies
   = **929 rollouts**. For all 163 terminated policies: trajectory shift is
   the constant `−Phi(s_0)` (err `3.7e-16`), pairwise return differences
   preserved (err `6.1e-16`), argmax policy set **identical** shaped vs
   unshaped (0 mismatches; full-class argmax also agrees). For the 766
   truncated policies the deviation is bounded by `γ^T·max|Phi|` (max bound
   violation `3.9e-16` = float noise). Loop penalties inside `Phi` do **not**
   break any of this.

2. **Shaping redistributes per-step credit without changing totals.**
   `credit_redistribution_max_abs = 0.965` while terminated totals shift by
   exactly the constant `−Phi(s_0)`. This is the credit-assignment payload:
   post-divergence step-level returns/advantages change (state-dependent
   shift `−Phi(s_t)` varies across branches), trajectory-level orderings do not.

3. **PBRS terminal drop:** the final transition into the terminal state
   always carries `F = −Phi(s_{T−1})` (measured `−0.667` in the loop test) —
   the potential falls to 0 at termination. It is exactly compensated by the
   undistorted terminal reward `R` in the return-to-go; advantages are
   invariant. Do not "fix" this by zeroing the last shaping reward — that
   would break the telescoping identity.

4. **`Phi(terminal) = 0` is load-bearing.** With `terminal_potential = 1.0`
   a 2-policy example flips ranking (unshaped: B `0.486` > A `0.45`; shaped:
   A `1.35` > B `1.296`). `shape_trajectory` therefore raises on
   non-zero terminal potential unless the explicit
   `allow_nonzero_terminal_potential=True` escape hatch is passed.

5. **In-potential loop penalties cannot change trajectory totals or the
   optimal policy** — by the same invariance theorem. They reshape *where*
   credit lands (stall steps get `F < 0`, measured `−0.088` vs advance
   `+0.313`; recovery steps positive), which changes the learning signal but
   not the optimum. Two branches that loop differently but finish with the
   same step count and verdict are an **exact tie** at trajectory level
   (observed: `B_stally` vs `C_wobbly`, both `0.718186`). If v12 wants
   looping to be *actually suboptimal*, the deterrent must live in the base
   reward (e.g. `α·n_steps` already in the SPEC terminal formula, or an
   explicit per-step stall cost via `step_cost`) — accepting that this
   voids the invariance guarantee (Finding 4 shows the flip mechanics).

6. **Branch-level DPO pair ordering is invariant to shaping** for
   terminated branches sharing a prefix: shaped score = unshaped score −
   `Phi(s_d)` with the *same* constant for the whole group (verified: pair
   sets identical). Shaping matters for pair construction only via
   truncated branches (boundary term `γ^(T−d)·Phi(s_T)` is branch-specific)
   or non-shared prefixes. Use shaped scores anyway — they are the
   principled quantity and the invariance makes them safe.

7. **Float-noise phantom pairs are real:** the exact tie in Finding 5
   produced a `1.1e-16` shaped score gap (1 ULP) that a `margin=0.0` rule
   misread as a strict preference. Fixed with the `tie_eps=1e-12` guard in
   `build_preference_pairs`; recommend `margin ≥ 1e-6` in practice.

8. **DPO loss verified:** `L = log 2` exactly at policy = reference (err
   `0.0`), strictly monotone in the logp gap, `β=0 → log 2`, stable at
   logits `±1000` (no overflow), torch batch vs scalar parity `2.2e-16`,
   gradient signs correct (`dL/dlogp_c < 0 < dL/dlogp_r`, `|grad| ≤ β`).

---

## 4. Recommendation for v12 (Stage B wiring)

1. **Keep `Phi(terminal) = 0` hard-enforced** and put all progress/loop
   terms inside `Phi` — this is what makes the shaping safe to ship
   (Finding 1, 4). Suggested defaults (in `ShapingConfig`): `γ=0.97`,
   `w_prog=1.0`, `w_slots=0.15`, `λ_stall=0.05`, `λ_visit=0.03`,
   `stall_cap=8`, `visit_cap=4`, `loop_px_epsilon=0.5`.
2. **Speed/loop deterrence via the base reward, not the potential:** keep
   `α·n_steps` (`alpha_steps=0.02`), `β·wall_s` (`0.01`), escalation and
   unsafe-click costs in `terminal_reward` per SPEC. If experiments show
   persistent stall-looping, add a small explicit per-step stall cost
   (`step_cost > 0` on stall transitions) *knowingly* — it breaks exact
   invariance (Finding 5) but changes the optimum, which is the point.
3. **Credit assignment:** use `shape_trajectory(...).returns_to_go` as
   per-step targets with `branch_step_advantages` (group baseline across
   branching rollouts) for GRPO-style updates; zero-variance groups
   correctly yield zero advantage (no NaN).
4. **DPO from branching rollouts:** roll out `K ≥ 2` branches from a shared
   prefix, score with `score_branch` at the divergence point, build pairs
   with `margin ≥ 1e-6` (above `tie_eps` noise), train with
   `dpo_loss_torch` against the frozen reference log-probs
   (`grpo_offline_ref_v1` infrastructure from `stage_a_grpo.py`).
   Expect pair ordering to match unshaped scoring on terminated groups
   (Finding 6) — that is a feature (safety), not a bug.
5. **Truncated episodes** (time-limit cut-offs): invariance is only
   bounded (`γ^T·max|Phi|`); keep `T_max` large enough that `γ^T_max` is
   small, or treat truncation as a fail verdict (as the test MDP does).
6. **Leakage:** keep the `StepState` agent-observable-only contract;
   re-run `test_13`'s source scan whenever the shaping path is edited.

---

## 5. Reproduction

```bash
cd ./training/v12_lab/v12_25_sb_credit_assign
./training/.venv/bin/python test_module.py
# -> PASS: 16/16 tests passed, 0 failed (~0.8s), exit 0, writes metrics.json
```

No GPU/NPU, no network, no checkpoints, no writes outside this directory.
Reference files (`schema.py`, `V10_FORENSICS_AND_V11_SPEC.md`,
`foveafocus_v10_per_sample.jsonl`) were read-only context; the module and
tests never import or read them.
