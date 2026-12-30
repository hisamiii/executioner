# v12_07_ff_cv_budget_dp — NOTES

**Job:** v12_07_ff_cv_budget_dp · **Category:** executioner v12_lab / foveafocus_cv · **CU:** $0 (CPU-only)
**Title:** 5-fold CV Lagrangian/budget-constrained call optimizer
**Data:** `results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl` (1,581 real ScreenSpot-Pro rows, read-only)

## Problem

FoveaFocus cascade: call 1 (pass-1 full-screen) and call 2 (foveac density warp) always run;
call 3 (rigid 0.35x crop-zoom) is gated. Per sample, the GT benefit of escalating to call 3 is

```
b_i = y_esc_i - y_skip_i ∈ {-1, 0, +1}      (y_skip = p2_foveac_hit_uni, y_esc = p2_035_hit_uni)
```

Only zero-GT signals may drive the gate: `dist_s1_foveac`, `dist_s1_fovea1`,
`s1_entropy_norm`, `s1_peak_margin_r1`. Goal: hit **exact** 3rd-call savings targets
(20 / 35 / 50 / 65 %) at maximum accuracy, vs random-escalation and fixed-`tau` baselines.

## Method (formulas)

1. **Anchored benefit score** (per outer-fold eval split):

   ```
   score_i = rank01(log1p(dist_s1_foveac)_i) + β · rank01(ridge(b | X_res)_i)
   ```

   `rank01` = within-split percentile rank; `X_res` = 6 features built only from
   `dist_s1_fovea1`, `s1_entropy_norm`, `s1_peak_margin_r1` (+ pairwise interactions);
   ridge is closed-form on standardized features with unpenalized intercept (7 params/fit).
   Anchoring on the label-free agreement prior keeps the optimizer ≥ the fixed agreement
   gate when the learnable residual is weak.

2. **Strict nested CV:** outer 5-fold stratified by `ui_type` (seed 20261222) → every sample
   is scored out-of-fold (OOF) by a ridge that never saw its label; inner 4-fold CV inside
   each outer training portion selects `(α, β)` from grids `α ∈ {1,10,100}`, `β ∈ {0,0.25,0.5}`
   by mean exact-budget accuracy over the four targets (training labels only).

3. **Lagrangian / exact-budget threshold:** escalate iff `score_i > λ`. For savings target `s`,
   skip the `k = round(s·n)` lowest scores; the shadow price is the boundary

   ```
   λ*(s) = (score_(k) + score_(k+1)) / 2
   ```

   computed from the pooled OOF score distribution only (no labels). For this separable
   per-sample problem the sort-based allocation is also the exact DP optimum for budget `k`.

4. **Baselines at identical skip counts:** seeded random escalation (200 replicates + analytic
   `E[acc] = s·mean(y_skip) + (1-s)·mean(y_esc)`), fixed-`tau` gates on each single zero-GT
   signal, GT oracle upper bound (evaluation only).

## Findings (1,581 samples; base acc: s1 0.141, foveac-skip 0.352, 035-escalate 0.385)

Benefit distribution is extremely sparse: **b=+1: 124, b=0: 1,385, b=-1: 72** (~12 % nonzero),
so the zero-GT signals carry limited ranking signal — single-signal AUC for `b>0` vs `b<0`:
`dist_s1_foveac` **0.631**, `dist_s1_fovea1` 0.610, `s1_entropy_norm` 0.587,
`s1_peak_margin_r1` (negated) 0.585.

| target | skip k | realized | Lagrangian acc | random (analytic) | best fixed-τ | oracle | Δ vs random | Δ vs best fixed-τ |
|-------|-------|----------|----------------|-------------------|--------------|--------|-------------|-------------------|
| 20 %  | 316   | 0.1999   | **0.3890**     | 0.3786            | 0.3890 (foveac) | 0.4307 | +0.0104 | +0.0000 |
| 35 %  | 553   | 0.3498   | **0.3896**     | 0.3737            | 0.3871 (foveac) | 0.4307 | +0.0159 | +0.0025 |
| 50 %  | 790   | 0.4997   | **0.3814**     | 0.3688            | 0.3814 (fovea1) | 0.4307 | +0.0126 | +0.0000 |
| 65 %  | 1,028 | 0.6502   | **0.3770**     | 0.3638            | 0.3744 (foveac) | 0.4307 | +0.0132 | +0.0025 |

- Exact savings targets are hit by construction (realized = k/n within rounding).
- The Lagrangian optimizer **beats random escalation at every target** (+1.0 to +1.6 pp).
- It is **competitive with the strongest fixed-τ gate** (label-free `dist_s1_foveac`
  agreement): Δ ∈ [0.000, +0.0025] — the learnable edge is small because only ~12 % of
  samples have nonzero benefit and the best single-signal AUC is ~0.63.
- Oracle ceiling is 0.4307 at all budgets; the gap (−4.1 to −5.4 pp) is the price of
  zero-GT-only decision signals on this dump.
- Latency model (rough, relative only): mean(dt_s)/4 ≈ 386 ms per call → est. savings vs
  always-3-call ≈ 77 / 135 / 193 / 251 ms per sample at the four targets.
- GroundCascade reproduction sanity check (inside `key_metrics`): τ=15/25/40 →
  savings 0.245/0.370/0.462, acc 0.3915/0.3877/0.3833 — matches the v10 forensics spec.

## Leakage guarantees

Decision-time features use only the four zero-GT signals (verified by test: flipping all
GT columns leaves features bit-identical). Outer 5-fold OOF scoring + inner 4-fold
`(α, β)` selection on training folds only; λ* from the pooled OOF score distribution
(no labels); within-fold percentile ranks prevent cross-fold scale leakage; GT hit flags
are used solely as training labels on training folds and for final evaluation/oracle.
A dedicated unit test permutes a held-out fold's labels and asserts its OOF scores are
bit-identical (while other folds' scores change — sensitivity check). All seeds fixed,
ridge closed-form → bit-deterministic. Caveat: model family/grids were fixed after
preliminary exploration on this same v10 dump, so absolute numbers may be mildly
optimistic; re-confirm on a fresh v12 eval set.

## Recommendation for v12

1. **Keep the fixed `dist_s1_foveac` agreement gate as the default operating point** — it is
   label-free, simple, and within 0.25 pp of the nested-CV Lagrangian optimizer on v10 data.
2. **Use this Lagrangian framework to re-tune the operating point** whenever richer zero-GT
   signals or a v11/v12 model with different accuracy trade-offs become available: the
   shadow price λ*(s) gives a principled accuracy-vs-calls exchange rate, and the exact-budget
   construction guarantees the savings target regardless of score quality.
3. **Invest in better zero-GT signals before more model complexity**: with AUC ~0.63 the
   residual ridge adds ≤0.25 pp; the oracle gap (−4 to −5 pp) says the bottleneck is signal
   quality, not the optimizer.

## Artifacts

- `ff_cv_budget_dp.py` — documented module (type hints, docstrings; numpy-only, CPU, deterministic)
- `test_module.py` — 36 deterministic unittest tests (stdlib only), exit 0, ~0.3 s;
  writes `test_results.json` consumed by the module
- `metrics.json` — exact required keys; `test_exit=0`, `tests_passed=36`, `tests_failed=0`
- `NOTES.md` — this file

Run: `./training/.venv/bin/python test_module.py`
then `... python ff_cv_budget_dp.py` (regenerates `metrics.json`).
