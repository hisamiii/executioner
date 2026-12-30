# v12_02_ff_cv_entropy_gate — NOTES

**Job:** `v12_02_ff_cv_entropy_gate` · **Category:** executioner v12_lab / `foveafocus_cv` · **$0 CU, CPU-only** · frozen `v11` untouched.
**Title:** 5-fold CV joint (entropy, disagree-dist) logistic gate.
**Data (read-only):** `results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl` — 1,581 real ScreenSpot-Pro rows from the v10 FoveaFocus probe.

---

## 1. Question

The v10 `GroundCascade` gate escalates to the 3rd pass (`rigid 0.35x`) whenever the two
zero-GT views disagree beyond a hand-set threshold: `dist_s1_foveac > tau` (`tau = 15/25`).
Can a **regularized logistic-regression gate** on the joint zero-GT feature set beat that
fixed rule, measured out-of-fold (OOF) at matched call budgets?

Cascade (Policy A of the v10 probe, reproduced exactly — see §5):

```
pass 1  s1        (always)          pass 2  foveac  (always)
pass 3  rigid035  (only if gate says ESCALATE)   → final = rigid035 prediction
                    else ACCEPT                  → final = foveac prediction
cost = 2 calls + 1 per escalated sample;  call savings = fraction of 3rd calls skipped
```

## 2. Zero-GT feature contract (runtime, no GT)

All six features are computable **after pass 2, before the pass-3 decision**, from model
outputs only — the GT bbox never enters the feature matrix:

| feature | source |
|---|---|
| `s1_entropy_norm`, `s1_peak_conf`, `s1_peak_margin_r1` | pass-1 attention-map statistics |
| `dist_s1_foveac`, `dist_s1_fovea1` | pass-1 vs pass-2 prediction disagreement (norm-1000 px) |
| `fovea_num_clusters` | pass-2 peak clustering count (1–3) |

The two heavy-tailed distances get a fixed `log1p` transform; all features are then
z-score standardized **with statistics fit on the training folds only**.

**Training label (offline, GT-derived):** the oracle escalation decision
`y* = 1{ rigid035 hits AND foveac misses }` — escalation strictly helps; otherwise accept
(ties save the 3rd call). Prevalence: **124/1581 = 7.84%** (v = rigid−foveac ∈ {+1: 124, 0: 1385, −1: 72}).

## 3. Model & CV protocol (formulas)

L2-regularized logistic regression, pure NumPy, fit by IRLS (Newton) with Armijo
backtracking — deterministic, bias unregularized:

$$J(w)=\frac1n\sum_i\big[\log(1+e^{z_i})-y_i z_i\big]+\frac{\lambda}{2}\lVert w_{\text{feat}}\rVert^2,
\qquad z = Xw + b,\quad p=\sigma(z)$$

$$g=\tfrac1n X^\top(p-y)+\lambda\,r\odot w,\qquad
H=\tfrac1n X^\top\mathrm{diag}(p(1-p))X+\lambda\,\mathrm{diag}(r),\qquad w\leftarrow w-t\,H^{-1}g$$

**Nested CV (leak-free):** outer 5-fold (seed 42); inside each outer-training fold, an
inner 4-fold CV selects `λ ∈ {0.01, 0.1, 1, 10}` by mean inner-OOF log-loss (ties → smaller
λ); the model is refit on the full outer-train and predicts the held-out fold exactly once.
Every sample's OOF probability comes from a model that never saw that sample during
scaling, λ-selection, or fitting. Unit test proves it: flipping one sample's label leaves
its own OOF probability **bit-identical**. Params: **7 per model** (6 features + bias),
~17 FLOPs/sample at inference (negligible vs one forward pass).

**Decision:** escalate iff `P(y*=1|x) ≥ 0.5` (pre-registered). Because `y*` is imbalanced,
we also report the full OOF frontier via **rank-matched operating points** (escalate the
top-`k` OOF probabilities, `k` set to match each tau rule's escalation rate) — an OOF
operating-point analysis, mildly optimistic by construction, labeled as such.

## 4. Results (n = 1,581; all gate numbers OOF)

**Primary gate (label `y*`, nested CV):** OOF **AUC = 0.481**, log-loss 0.278, Brier 0.073,
ECE 0.017 — i.e. **at/below chance**. Selected λ per fold: `[0.1, 1.0, 10.0, 0.01, 0.1]`.
At the pre-registered threshold 0.5 the gate **never escalates** (max OOF prob 0.141):
accuracy 35.23% (= foveac alone), 100% of 3rd calls saved, recall on `y*` = 0/124.

| policy | escalation rate | 3rd-call savings | accuracy | hits |
|---|---:|---:|---:|---:|
| accept all (foveac alone) | 0% | 100% | 35.23% | 557 |
| **learned gate @ 0.5 (pre-registered)** | **0%** | **100%** | **35.23%** | **557** |
| learned gate, rank-matched to tau=40 budget | 53.76% | 46.24% | 37.07% | 586 |
| **fixed tau=40** | 53.76% | 46.24% | **38.33%** | 606 |
| learned gate, rank-matched to tau=25 budget | 63.00% | 37.00% | 37.32% | 590 |
| **fixed tau=25** | 63.00% | 37.00% | **38.77%** | 613 |
| learned gate, rank-matched to tau=15 budget | 75.52% | 24.48% | 37.44% | 592 |
| **fixed tau=15** | 75.52% | 24.48% | **39.15%** | 619 |
| escalate all (rigid035 alone) | 100% | 0% | 38.52% | 609 |
| oracle (escalate iff strictly helps) | 7.84% | 92.16% | 43.07% | 681 |

**The learned gate trails the fixed tau rules by 1.3–1.7pp at identical call budgets.**
Lambda sensitivity (plain 5-fold CV, fixed λ): OOF AUC ∈ **[0.44, 0.50]** across the whole
grid — no regularization strength recovers ranking signal. Random-escalation reference at
the same rates: expected accuracy 37.71% / 37.30% / 37.00% vs gate 37.44% / 37.32% / 37.07%
— **the gate performs at chance level** (random subset selection).

**Secondary diagnostics (same nested-CV protocol):**

- Hit likelihood **is** predictable: OOF AUC `rigid035_hit` = **0.770**, `foveac_hit` = **0.813**.
  The features carry ample signal about *pass success* — just not about the *escalation delta*.
- Alternative single-logistic formulation (escalate iff OOF `P(foveac hit)` is among the
  lowest `k`, rank-matched): **38.14%/38.84%/39.09%** at the tau=40/25/15 budgets vs tau's
  38.33%/38.77%/39.15% — **within ±0.19pp (a tie)**, but it needs CV training while tau
  needs nothing, and it still does not beat tau=15.
- Mechanism (escalation value `E[v]` and `P(y*)` by `dist_s1_foveac` bin):

| dist bin (norm-1000) | n | foveac acc | rigid acc | E[v] | P(y*) |
|---|---:|---:|---:|---:|---:|
| (0, 15] | 387 | 64.1% | 61.5% | **−2.58pp** | 2.3% |
| (15, 25] | 198 | 48.5% | 51.5% | +3.03pp | 8.1% |
| (25, 40] | 146 | 41.8% | 46.6% | +4.79pp | 10.3% |
| (40, 80] | 227 | 31.7% | 35.2% | +3.52pp | 9.3% |
| (80, 160] | 250 | 25.2% | 33.6% | +8.40pp | 12.4% |
| (160, ∞) | 373 | 4.6% | 9.9% | +5.36pp | 8.6% |

## 5. Baseline reproduction check (validates semantics)

The fixed-tau Policy-A simulation reproduces the published v10 forensics numbers exactly
(`baseline_reproduction_vs_published_spec.all_match = true`): n=1581; s1=223; rigid035=609;
foveac=557; oracle union=681; tau=15 → 387 agreed / **619 hits (39.15%, 24.5% saved)**;
tau=25 → 585 / **613 (38.77%, 37.0%)**; tau=40 → 731 / **606 (38.33%, 46.2%)**.

## 6. Findings

1. **The binary oracle-escalation label `y*` is essentially unpredictable from the six
   zero-GT features** (OOF AUC ≈ 0.48, chance-level frontier, all λ). Point-biserial
   correlations of every feature with `y*` are ≤ 0.04 in magnitude.
2. **Why the fixed tau rule wins anyway:** the decision-relevant quantity is the signed
   escalation value `E[v|x] = P(rigid hit|x) − P(foveac hit|x)`, whose sign **flips near
   `dist_s1_foveac ≈ 15–25`** (−2.6pp below, +3 to +8pp above). A raw threshold on
   `dist_s1_foveac` captures that flip exactly by construction. The binary label
   `y* = 1{v=+1}` throws away the `v=−1` mass, and both `P(v=+1|x)` and `P(v=−1|x)` are
   small and flat across bins — so a logistic model of `y*` cannot recover the sign flip.
   A linear model also cannot represent the non-monotone `E[v]` vs `log1p(dist)` shape
   (rises to +8.4pp at 80–160, falls to +5.4pp beyond 160).
3. **Hit likelihood is highly predictable** (AUC 0.77–0.81) — entropy/confidence separate
   easy from hard samples — but predictability of success ≠ predictability of the
   escalation *delta*.
4. Oracle ceiling: 43.07% at 92.2% call savings — large headroom exists, but it is not
   reachable with a linear gate on these features.

## 7. Recommendation for v12

- **Keep the fixed disagreement gate.** `tau=15` for accuracy-first (39.15%, saves 24.5% of
  3rd calls, +0.63pp over always-escalate); `tau=25` for savings-first (38.77%, saves 37.0%,
  matching GroundCascade's reported −31…−39% call reduction). It is zero-GT, parameter-free
  at runtime, and beats every learned linear variant tested here at matched call budgets.
- **Do not ship the `y*`-label logistic gate** — at its pre-registered 0.5 threshold it
  degenerates to accept-all (35.23%), and at matched budgets it is chance-level.
- If a learned gate is revisited in v12: (a) model the **value** `E[v|x]` (or the pair
  `P(rigid|x) − P(foveac|x)`) with a **nonlinear** model or nonlinear dist features
  (bins/splines on `log1p dist_s1_foveac`), since the signal lives in a sign flip, not in a
  linear trend; or (b) use the foveac-failure formulation (ties tau here) only if its
  training cost is justified. None of these beat plain `tau=15` on this data.

## 8. Artifacts & reproduction

| file | content |
|---|---|
| `module.py` | documented pure-NumPy module: IRLS logistic regression, nested 5-fold CV, policy simulation, baselines, experiment runner (`python module.py` → runs tests + experiment → writes `metrics.json`) |
| `test_module.py` | 42 deterministic unittest tests (`python test_module.py` → `PASS: 42/42`, exit 0, ~2s): sigmoid stability, IRLS optimality + cross-check vs 60k-step gradient descent, scaler train-only stats, fold determinism/disjointness, hand-computed metrics, policy simulation, **label-flip leakage guard**, published-baseline reproduction, end-to-end schema |
| `metrics.json` | exact required schema; `test_exit=0`, `tests_passed=42`, `tests_failed=0`; full `key_metrics` (CV protocol, param counts, OOF error metrics, frontiers, rank-matched comparisons, baselines + reproduction flags, lambda sensitivity, random reference, mechanism bins, latency estimates) |
| `NOTES.md` | this file |

Latency model (rough proxy, documented in `metrics.json`): the v10 probe ran 4 forwards per
sample, so per-pass ≈ `mean(dt_s)/4` = 0.386s; expected calls/sample = `2 + escalation rate`
(e.g. tau=15 → 2.755 calls ≈ 1.064s vs 1.159s always-escalate, −8.2%; gate inference itself
is ~17 FLOPs, negligible). Reproduce: `./training/.venv/bin/python module.py`.
