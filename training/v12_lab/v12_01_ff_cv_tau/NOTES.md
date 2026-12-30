# v12_01_ff_cv_tau — 5-fold CV GroundCascade tau Pareto frontier

**Job:** `v12_01_ff_cv_tau` (executioner `v12_lab` / `foveafocus_cv`, $0 CU, CPU-only)
**Data:** `foveafocus_v10_per_sample.jsonl` — 1,581 frozen v10 ScreenSpot-Pro rows
(SHA-256 `a867bb3d3fefe7ad…`), read-only. **Date:** 2026-12-22.
**Artifacts:** `groundcascade_cv.py` (module), `test_module.py` (48/48 PASS, exit 0),
`metrics.json`, `cv_details.json` (full per-fold detail), `test_report.json`.

---

## 1. Method

### GroundCascade gate (arXiv:2611.13177, Policy A — matches the v10 probe exactly)

Per sample, with pass-1 `s1` and pass-2 FoveaFocus-cluster (`foveac`) always run:

```
d_i = dist_s1_foveac_i                      # s1 vs foveac pointer distance, norm-1000 px
agree_i(tau) = 1[d_i <= tau]
ŷ_i(tau)     = p2_foveac_hit_uni_i   if agree_i(tau)      (3rd call SAVED)
                p2_035_hit_uni_i     otherwise             (escalate: 3rd call RUN)
acc(tau)           = (1/n) Σ ŷ_i(tau)
savings(tau)       = (1/n) Σ agree_i(tau)          # "3rd-call savings %"
calls/sample(tau)  = 2 + (1 - savings(tau)) = 3 - savings(tau)
```

`tau` is in norm-1000 pixels, so it is resolution-independent and transfers
across checkpoints. Endpoints: `tau=0` ⇒ always escalate ⇒ reproduces the rigid
0.35x baseline accuracy exactly (verified); `tau ≥ max(d)` ⇒ always accept
foveac ⇒ foveac-only accuracy.

### Strict 5-fold stratified CV (zero test peeking)

- **Strata:** joint `(ui_type, area_bucket)` → 8 strata (sizes 6…631; smallest
  `icon|large_gt10000` = 6 ≥ 5 folds). Within each stratum: sort by `idx`,
  seeded shuffle (`seed=20261222`), round-robin deal with rotating start offset.
  Guarantee: every fold gets `⌊s/5⌋` or `⌈s/5⌉` members of each stratum.
  Fold sizes `[317, 316, 317, 316, 315]`; max deviation from proportional < 1 sample.
- **No leakage:** fold assignment reads only stratum + `idx` + seed (never labels
  or distances — proven by a poison test); the tau grid is a fixed a-priori
  constant (22 points, 0…2000, includes all canonical probe taus); per fold,
  `tau` is selected on the **train partition only** and the held-out fold is
  scored exactly once with it. Poison test: flipping all held-out labels and
  distances leaves that fold's selected tau unchanged (5/5 folds) while its
  test evaluation changes (non-vacuous).
- **Selection rules** (both evaluated OOF):
  - `argmax`: `tau* = argmax_tau acc_train(tau)`; ties → most savings → smallest tau.
  - `one_se`: among taus with `acc_train ≥ acc_best − sqrt(p_best(1−p_best)/n_train)`
    pick most savings (then smallest tau).
- **Invariance (asserted in tests):** fixed-tau evaluation has no fitted
  parameters, so the pooled OOF curve at any fixed tau equals the full-data
  curve exactly. CV honesty matters only for the *selection* step; the headline
  number is therefore the OOF accuracy of the selection procedure. Full-data
  selections are reported separately as optimistically biased.

## 2. Results

### Baselines (n = 1,581)

| Method | Hits | Acc | Calls/sample |
| --- | ---: | ---: | ---: |
| Pass-1 `s1` only | 223 | 14.10% | 1 |
| **Rigid 0.35x (baseline)** | **609** | **38.52%** | **2** |
| Fovea-cluster only (tau=∞) | 557 | 35.23% | 2 |
| Oracle union (foveac ∪ 0.35x) | 681 | 43.07% | 3 |
| GroundCascade @ tau=15 (CV-selected) | 619 | **39.15%** | 2.755 |

### Full Pareto curve (fixed tau; pooled-OOF identical by invariance)

| tau | 3rd-call savings | Acc | Δ vs 38.52% baseline | Calls/sample | Pareto-optimal |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 0 | 0.00% | 38.52% | +0.00pp | 3.000 | – |
| 5 | 5.63% | 38.65% | +0.13pp | 2.944 | – |
| 10 | 15.56% | 38.77% | +0.25pp | 2.844 | – |
| **15** | **24.48%** | **39.15%** | **+0.63pp** | **2.755** | **★ acc-max** |
| 20 | 31.44% | 38.96% | +0.44pp | 2.686 | ✓ |
| 25 | 37.00% | 38.77% | +0.25pp | 2.630 | ✓ |
| 30 | 40.35% | 38.71% | +0.19pp | 2.596 | ✓ |
| 35 | 43.26% | 38.46% | −0.06pp | 2.567 | ✓ |
| 40 | 46.24% | 38.33% | −0.19pp | 2.538 | ✓ |
| 50 | 51.42% | 38.01% | −0.51pp | 2.486 | ✓ |
| 60 | 54.84% | 37.76% | −0.76pp | 2.452 | – |
| 80 | 60.59% | 37.82% | −0.70pp | 2.394 | ✓ |
| 120 | 70.08% | 37.07% | −1.46pp | 2.299 | ✓ |
| 200 | 80.90% | 36.31% | −2.21pp | 2.191 | ✓ |
| 300 | 87.54% | 35.61% | −2.91pp | 2.125 | ✓ |
| 2000 | 100.00% | 35.23% | −3.29pp | 2.000 | ✓ |

### Cross-validated tau selection (the honest numbers)

| Rule | Per-fold selected tau | OOF acc (pooled) | OOF savings | Calls/sample | vs baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| **argmax** | **[15, 15, 15, 15, 15]** | **39.15%** (619/1581) | **24.48%** | 2.755 | **+0.63pp** |
| one_se | [45, 80, 70, 100, 80] | 37.57% | 58.19% | 2.418 | −0.95pp |

- `argmax`: tau=15 is the **unique** train-argmax in every fold (n_eligible=1
  each) and on full data → **zero selection optimism**; OOF acc equals the
  full-data acc exactly. Per-fold test accs `[37.85, 38.92, 44.16, 41.77,
  33.02]%`, mean 39.15%, std 4.22pp (fold-composition variance, not selection
  variance).
- `one_se` over-trades: +34pp savings costs −1.6pp and lands **below** the
  rigid baseline. Full-data one_se would pick tau=50 (38.01% @ 51.4%).

### Error decomposition @ tau=15

- Agree (24.48% of samples): acc **64.08%** — agreement is strongly informative.
- Disagree (75.52%): escalated rigid-0.35x acc **31.07%** vs foveac acc on the
  same subset **25.88%** → escalation recovers **+5.19pp** on disagreements.
- Oracle headroom: cascade captures 619/681 = **90.9%** of oracle-union hits;
  remaining gate headroom ≈ **3.9pp** (62 hits).

### Latency model (calls are primary; seconds are a rough upper-bound est.)

- Est. 0.453 s/call (mean `dt_s` 1.545 / 3.41 mean forwards per probe item;
  includes I/O + warp overhead, probe GPU Radeon 8060S).
- Baseline rigid 0.35x: 2.0 calls → ~0.91 s/sample. Cascade @ OOF point: 2.755
  calls → ~1.25 s/sample (**+0.755 calls/sample vs baseline**).
- The "24.5% 3rd-call savings" is relative to the always-escalate 3-call
  variant; vs the 2-call rigid baseline the cascade spends +0.755 calls/sample
  for +0.63pp. Both framings are reported in `metrics.json`.
- **Param count: 0 added trainable params** (tau is 1 inference-time scalar).

### Implementation fidelity

Cross-checked against the frozen v10 probe's published values: **ALL MATCH**
(cascade hits 619/613/606/597/598/586/574 and agreed counts 387/585/731/867/
958/1108/1279 at tau = 15/25/40/60/80/120/200; baselines 223/609/557/681/485).

## 3. Findings

1. **tau=15 (norm-1000 px) is a uniquely stable optimum** — the sole train-argmax
   in all 5 folds and on full data. The selection procedure adds zero optimism;
   OOF acc 39.15% @ 24.5% 3rd-call savings is the honest operating point.
2. **The gate beats the rigid baseline only in a narrow band** (tau ≈ 5–30,
   breakeven ≈ 33). Past tau≈35 the cascade is simultaneously less accurate
   than baseline *and* more expensive per sample than the 2-call baseline.
3. **Accuracy–savings exchange rate ≈ −0.03 to −0.05pp acc per +1pp savings**
   beyond tau=15 (15→25: −0.38pp/+12.5pp; 25→50: −0.76pp/+14.4pp). The knee is
   tau=15–25.
4. **The 1-SE rule is the wrong selector here** — binomial SE (~1.4pp) is wide
   relative to the curve's slope, so it legitimizes taus that OOF fall below
   baseline. Use argmax with the savings tie-break.
5. **Agreement is the signal**: 64.1% acc when s1 and foveac agree vs 31.1%
   when escalated on disagreement; the gate's value comes from *where* it
   spends the 3rd call, not from skipping calls uniformly.

## 4. Recommendation for v12

1. **Deploy `tau = 15` (norm-1000 px)** as the GroundCascade operating point in
   the v12 eval harness: CV-validated on 1,581 rows, stable across all folds,
   **+0.63pp over rigid 0.35x at 24.5% 3rd-call savings** (2.755 calls/sample).
2. **If call budget dominates, use `tau = 25`** (the knee): +0.25pp at 37.0%
   savings — matches GroundCascade's reported −31…−39% call reduction — but
   re-check the breakeven on the new checkpoint first.
3. **Select tau by argmax (savings tie-break), not 1-SE**, and **re-run this
   exact CV script on every new checkpoint** — the `dist_s1_foveac` distribution
   (v10: median 47.1, p90 359.4) will shift as s1/fovea quality improves, and
   the optimal tau will move with it. The script is deterministic
   (seed 20261222) and runs in < 1 s on CPU.
4. **Close the 3.9pp oracle gap** (cascade 39.15% vs union 43.07%): upgrade the
   gate feature from raw distance alone to distance + `s1_entropy_norm` /
   `s1_peak_conf` / `fovea_num_clusters` (multi-cluster rate reaches 92% in the
   highest-entropy quintile), selected with the same strict-CV protocol.
5. **Report per-stratum gate metrics** (ui_type × area_bucket) in v12 evals —
   agreed-acc and optimal tau likely differ for tiny icons vs large text, and a
   single global tau may be leaving per-stratum accuracy on the table.

---

*Reproduce:* `python groundcascade_cv.py run && python test_module.py &&
python groundcascade_cv.py finalize` (venv python, from this directory).
