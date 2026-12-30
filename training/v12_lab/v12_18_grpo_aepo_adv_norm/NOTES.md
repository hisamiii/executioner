# v12_18 — AEPO Entropy-Weighted Asymmetric-Clip GRPO Advantage Normalizer

**Job:** `v12_18_grpo_aepo_adv_norm` · **Category:** executioner `v12_lab` / `v12_heads_and_grpo` · **Cost:** `$0 CU`, CPU-only
**Artifacts:** `aepo_adv_norm.py` (module), `test_module.py` (46 tests, exit 0), `metrics.json`, this file.

---

## 1. What was built

A drop-in hardening layer for the GRPO loss stack in `training/stage_a_grpo.py` (`compute_grpo_loss`), with three additions the current code lacks:

| Component | Function / class | Status vs `stage_a_grpo.py` |
| --- | --- | --- |
| Degenerate-safe advantage normalizer | `aepo_normalize_advantages` | Hardened: scale-aware zero-variance detection, exact re-centering, NaN/Inf sanitization (legacy: fixed `1e-6` abs tol, no re-centering, no sanitization) |
| Asymmetric PPO/GRPO clip | `asymmetric_clip_surrogate` | **New:** separate `eps_pos` / `eps_neg` (legacy: symmetric `clip_eps=0.2`) |
| Dynamic KL beta controller | `DynamicKLController` | **New:** adapts `beta_kl` toward target KL (legacy: fixed `beta_kl=0.02`) |
| Full wiring | `aepo_grpo_loss` | Combines all of the above + AEPO entropy bonus + k3 KL |

Default hyperparameters mirror `StageAGrpoConfig` (`adv_eps=1e-4`, `zero_var_tol=1e-6`, `target_entropy_frac=0.20`, `entropy_coef=0.02`, `max_entropy_coef=0.08`, `neg_adv_boost=0.25`, `clip_eps_pos=0.2`, `target_kl=init_beta=0.02`) so integration needs no retuning; the only new knobs are `clip_eps_neg=0.3` and the controller bounds `[0, 0.5]`.

## 2. Formulas

**Advantage (per rollout group row, `G` samples):**
```
A_i = (R_i - mean(R)) / (std(R) + adv_eps)          adv_eps = 1e-4
degenerate  <=>  std(R) <= zero_var_tol * max(1, |mean(R)|)   (scale-aware)
degenerate or invalid row  =>  A_i := 0   (exactly, no NaN/div0)
AEPO neg boost:  A_i := A_i * (1 + neg_adv_boost * (1 - H_norm))   for A_i < 0
exact re-centering (last step):  A_i := A_i - mean_group(A)
```
The scale-aware degenerate tolerance matters: for constant rewards at magnitude `1e6`, float32 rounding of the mean leaves a residual std `~0.1` that a fixed `1e-6` absolute tolerance would miss, producing spurious `O(1)` noise advantages. The relative tolerance catches constant groups at **any** magnitude (tested at `3.7`, `-2.5`, `1e6`, `1e-6`).

**Asymmetric clipped surrogate:**
```
ratio = exp(clamp(new_lp - old_lp, -10, 10))
A >= 0:  clip ratio to [1 - eps_pos, 1 + eps_pos]     (upper bound binds)
A <  0:  clip ratio to [1 - eps_neg, 1 + eps_neg]     (lower bound binds)
L_pg = -mean( min(ratio * A, clipped_ratio * A) )     over active rows only
```
With `eps_neg=0.3 > eps_pos=0.2`, a bad action's probability can drop to `0.7x` before the gradient zeroes (vs `0.8x` symmetric) — faster unlearning of overconfident wrong patches. Optionally entropy-widened per row: `eps_neg_eff = eps_neg * (1 + neg_adv_boost * (1 - H_norm))`.

**Adaptive entropy bonus (AEPO, arXiv:2508.05731):**
```
deficit  = relu(target_H - H_norm) / target_H
coef     = clip(entropy_coef * (1 + 2 * deficit), 0, max_entropy_coef)
L_ent    = -mean_valid(coef * H_raw)
```

**KL + dynamic beta:**
```
k3 = exp(d) - d - 1,  d = clamp(ref_lp - new_lp, -10, 10)   (>= 0 always, == 0 iff equal)
err = (KL_obs - target_kl) / target_kl
if |err| > deadband:  beta *= exp(clamp(lr * err, -50, 50))
beta = clamp(beta, min_beta, max_beta)                      (NaN/Inf obs skipped)
L = L_pg + beta * mean_valid(k3) + L_ent
```
KL stays active on valid rows even when reward variance is 0 (the anchor never switches off); PG runs only on active (valid + non-degenerate) rows.

## 3. Verification results (46/46 tests, exit 0, 0.02 s CPU)

Invariants proven across edge cases:

- **All-0 / all-1 / constant-any-scale / G=1 groups** → advantages exactly `0.0`, degenerate mask correct, loss finite, gradients finite.
- **Exact group centering:** max `|mean(A)|` over 256 random active groups = **5.96e-08** (float32 rounding level), held both with and without the entropy boost.
- **NaN-free gradients:** mixed batch (all-0, all-1, mixed, all-NaN, invalid row, `1e6`-scale rewards) → full backward pass, all gradients finite, max `|grad|` = 0.109; all-degenerate batch → `pg_loss == 0` exactly with finite KL/entropy gradients.
- **Asymmetric clip semantics:** `adv>0, ratio=1.25` clipped at `1.2` with zero grad; `adv<0, ratio=0.75` flows grad under `eps_neg=0.3` but zeroes under `eps_neg=0.2`; symmetric mode reproduces standard PPO to 1e-6; `exp` overflow safe at `Δlp=±1000`.
- **KL controller:** beta rises when KL > target, falls when KL < target, deadband holds, clamps at `[0, 0.5]`, survives `KL=1e12` and NaN observations; closed-loop sim: beta `0.012 → 0.5 (peak, drifting policy) → 0.003 (re-anchored)`.
- **Determinism:** identical inputs → bitwise-identical loss and metrics.
- **Latency:** 0.23 ms per full loss call at `B=32, G=8, P=1008` on CPU; `param_count=0`.

## 4. Real-data motivation (frozen v10 forensics JSONL, `n=1,581`, read-only)

- Normalized entropy: mean **0.416**, std 0.214, range `[0.012, 0.905]`; **19.3%** of samples sit below the AEPO target `0.20` — these are the overconfident rows the entropy bonus and neg-adv boost target.
- Observed `s1_hit` rate **14.1%** → at `G=8` with binary hit rewards, **~29.3%** of rollout groups are degenerate (all-same reward, seeded Monte-Carlo). With GUI-G2 continuous rewards exact ties are rarer, but all-miss groups collapse to `r_dist ≈ 0` (std `< 1e-6`) and still trip the guard — so the zero-variance path is a first-class citizen, not an edge case.

## 5. Recommendation for v12

1. **Integrate as a drop-in** in `compute_grpo_loss` (`stage_a_grpo.py`): replace the advantage block with `aepo_normalize_advantages` (keeps legacy masking semantics, adds re-centering + sanitization + scale-aware degenerate detection) and the symmetric clip with `asymmetric_clip_surrogate(eps_pos=0.2, eps_neg=0.3, entropy_weighted_clip=True)`.
2. **Enable the dynamic KL controller** per optimization step: `beta = ctrl.update(observed_kl)` with `target_kl=0.02`, bounds `[0.0, 0.5]`, `lr=0.5`, `deadband=0.25`. This removes the fixed-`beta_kl` guess and directly bounds policy drift from the frozen ref — relevant given the v10 forensics showing GRPO gains plateauing (`best_opt_236` of 352 steps).
3. **Expected effect:** PG gradient currently vanishes on ~29% of binary-reward groups (zero advantage by masking) — the normalizer keeps that safe behavior *and* makes it explicit/auditable via `degenerate_frac`; the asymmetric downside clip + entropy-widened `eps_neg` gives the 19.3% low-entropy overconfident rows a stronger corrective signal, which is precisely the Q1-quintile failure mode (42.09% `s1_ptr` at high confidence vs 2.84% at Q5) documented in the v10 forensics.
4. **Guard rails for the training run:** log `degenerate_frac`, `active_frac`, `clip_frac`, `max_abs_group_adv_mean` (runtime centering probe) and `beta_kl` every step; alert if `degenerate_frac > 0.5` (reward collapse) or `beta_kl` pegged at `max_beta` for >20 consecutive steps (reference mismatch).

## 6. Leakage / isolation statement

Module code reads no dataset, label, bbox, or checkpoint — it is a pure function of caller-supplied rollout tensors. All tests use seeded synthetic tensors. The only external read is the frozen v10 forensics JSONL of **eval predictions** (read-only), used solely for the descriptive statistics in §4; nothing is fit (`param_count=0`), no train/test split exists, and no GT enters any loss or gradient. All paths outside this job directory (including frozen `v11`, `pack_v11_datamaxx.py`, `optim_and_losses.py`, `stage_a_grpo.py`, `eval_stage_a.py`, `runtime/`) were treated as strictly read-only; no GPU/NPU access was used.
