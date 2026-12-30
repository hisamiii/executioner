# v12_05_ff_cv_area_proxy — Notes

**Job:** 5-fold CV resolution/entropy-quintile routing policy
**Category:** executioner v12_lab (foveafocus_cv, $0 CU CPU-only)
**Date:** 2026-12-22
**Data:** `foveafocus_v10_per_sample.jsonl` (1,581 real ScreenSpot-Pro rows, read-only)

---

## 1. Objective

Build a **strictly zero-GT** routing policy that selects among four pass-2
strategies per sample using only runtime-observable features, learned via
strict 5-fold cross-validation. GT fields (`area_px2`, `area_bucket`,
`min_dim_px`, `is_tiny_lt25px`) are used **only** for post-hoc evaluation
breakdowns after the policy is frozen.

**Allowed input features (5):**
`orig_w`, `orig_h`, `s1_entropy_norm`, `dist_s1_foveac`, `fovea_num_clusters`

**Action space (4 strategies):**

| ID | Name | Description | Cost (passes) | Global hit rate |
|----|------|-------------|---------------|-----------------|
| 0 | `s1` | Trust Pass-1 unified pointer only | 1 | 14.11% |
| 1 | `rigid035` | Pass-2 rigid 0.35x crop around s1 | 2 | 38.52% |
| 2 | `fovea1` | Pass-2 FoveaFocus top-1 density warp | 2 | 35.61% |
| 3 | `foveac` | Pass-2 FoveaFocus cluster density warp | 2 | 35.23% |

---

## 2. Policy Architecture

A **two-level routing policy** with at most **7 scalar parameters**:

```
Level 1 (resolution/entropy gate):
    if log2(orig_w * orig_h) < gate_threshold:  → side LOW
    else:                                        → side HIGH

Level 2 (cross-view agreement gate, per side):
    if dist_s1_foveac < tau_side:   → route to strategy s_low_side
    else:                            → route to strategy s_high_side
```

**Level 1** gate feature is selected from `{entropy, log_pixels}` by
train-fold exhaustive search. Candidate thresholds for the entropy gate are
the train-fold quintile boundaries (Q1/Q2, Q2/Q3, Q3/Q4, Q4/Q5); for the
resolution gate they are log-pixels quartiles (25/50/75th percentile).

**Level 2** learns, per side, a `dist_s1_foveac` threshold `tau` (from ~19
percentile candidates) and two strategy assignments, by exhaustive search
maximizing routed hits on the training fold.

**Tie-breaking** in strategy selection: (a) lower compute cost, then
(b) higher global accuracy rank from v10 forensics
(`rigid035` > `fovea1` > `foveac` > `s1`).

**All parameters are fit on the training fold only** and applied frozen to
the held-out fold. Entropy-quintile boundaries are computed from training
fold entropy values only.

---

## 3. Results (Strict 5-Fold CV, seed=42)

### 3.1 Overall Hit Rates

| Policy | Hit rate | Delta vs rigid035 | Cost (passes/sample) |
|--------|---------:|------------------:|---------------------:|
| always `s1` | 14.11% | -24.41pp | 1.00 |
| always `foveac` | 35.23% | -3.29pp | 2.00 |
| always `fovea1` | 35.61% | -2.91pp | 2.00 |
| always `rigid035` | 38.52% | — | 2.00 |
| GroundCascade tau=25 | 38.77% | +0.25pp | ~2.00 |
| GroundCascade tau=15 | 39.15% | +0.63pp | ~2.00 |
| **CV routing policy (OOF)** | **39.22%** | **+0.70pp** | **~2.00** |
| Oracle (any strategy hits) | 44.72% | +6.20pp | — |

Per-fold hit rates: `[0.4101, 0.4082, 0.3639, 0.3639, 0.4146]`
(mean 39.21% +/- 2.31pp).

### 3.2 Learned Final Policy (trained on 100% of data)

```
Gate: log_pixels < 21.984  (i.e., orig_w * orig_h < ~4.15 MP)
  LOW-res side (n=639, train hit 51.33%):
    dist_s1_foveac < 16.61  → fovea1
    dist_s1_foveac >= 16.61 → rigid035
  HIGH-res side (n=942, train hit 31.53%):
    dist_s1_foveac < 14.28  → fovea1
    dist_s1_foveac >= 14.28 → rigid035
```

Strategy usage under CV: `rigid035` 73.3%, `fovea1` 25.9%, `foveac` 0.8%, `s1` 0.0%.

The policy independently rediscovers the GroundCascade insight (agreement →
fovea, disagreement → rigid) but adds a **resolution-dependent threshold**
(16.6px for lower-res screens vs 14.3px for higher-res screens) and routes
agreement to `fovea1` instead of `foveac` (fovea1 has +0.38pp higher global
accuracy and wins the agreement region 64.60% vs 64.08%).

### 3.3 Post-Hoc Breakdown by GT `area_bucket`

| Area bucket | n | CV policy | rigid035 | Delta |
|-------------|---|----------:|---------:|------:|
| `tiny_lt500` | 247 | 21.46% | 22.27% | -0.81pp |
| `small_500_2000` | 564 | 34.04% | 33.16% | +0.88pp |
| `medium_2000_10000` | 702 | 48.29% | 47.01% | +1.28pp |
| `large_gt10000` | 68 | 52.94% | 54.41% | -1.47pp |

### 3.4 Post-Hoc Breakdown by GT `is_tiny_lt25px`

| Group | n | CV policy hit rate |
|-------|---|-------------------:|
| `tiny_lt25px` | 880 | 38.18% |
| `not_tiny` | 701 | 40.51% |

---

## 4. Key Findings

### 4.1 rigid035 Dominates the Zero-GT Feature Space

Across virtually every univariate feature bin (entropy quintiles, resolution
quartiles, cluster count, dist_norm quintiles), `rigid035` achieves the
highest hit rate. The sole exception is the **lowest `dist_s1_foveac`
region** (s1 and foveac predictions agree within ~15px), where `fovea1`
(64.60%) and `foveac` (64.08%) edge out `rigid035` (61.50%).

**Root cause:** `v10_sft` was explicitly trained on rigid 0.35x-0.50x crops
(`stage1_m1008_zoom_prob=0.25`) and **zero** non-linear foveated warps
(see `V10_FORENSICS_AND_V11_SPEC.md` Part A, takeaway 2). The model is
in-distribution for rigid crops and out-of-distribution for foveated warps,
so rigid035 wins everywhere except where s1 and foveac independently agree
(strong evidence the target is in the fovea focus region).

### 4.2 The Agreement Region Is the Only Exploitable Signal

| Region | n | s1 | rigid035 | fovea1 | foveac | Best |
|--------|---|-----|----------|--------|--------|------|
| `dist_s1_foveac` < 15px (agree) | 387 | 46.25% | 61.50% | **64.60%** | 64.08% | fovea1 |
| `dist_s1_foveac` >= 15px (disagree) | 1,194 | 3.69% | **31.07%** | 26.21% | 25.88% | rigid035 |

The 2-region threshold policy (learn tau + two strategies) achieves 39.09%
CV — essentially at parity with GroundCascade tau=15 (39.15%). Adding the
resolution gate (Level 1) pushes CV to 39.22%.

### 4.3 Zero-GT Features Cannot Close the Oracle Gap

The oracle ceiling (any strategy hits) is 44.72%. The best zero-GT policy
reaches 39.22%, leaving a **5.50pp gap**. This gap is not closeable with
the available runtime features because:

1. When no strategy hits (~55% of samples), the zero-GT features carry no
   signal about which strategy is "closest" to hitting.
2. The fovea strategies' OOD disadvantage (from v10 training) suppresses
   their win region to a narrow agreement band.
3. Deeper trees (depth 5-6) and finer grids (entropy-quintile x dist)
   overfit: CV performance drops to 38.8-39.0% despite higher in-sample
   accuracy (up to 40.2%).

### 4.4 More Complexity Does Not Help

| Approach | Params | CV hit rate |
|----------|-------:|------------:|
| Single threshold on dist (2 regions) | 3 | 39.09% |
| **Resolution gate + per-side dist threshold** | **7** | **39.22%** |
| Entropy gate + per-side dist threshold | 7 | 39.28% (single seed) |
| 3-region dist policy | 5 | 38.96% |
| Entropy-quintile x dist grid | 25 | 38.77% |
| Deep policy tree (depth 5-6) | 20-30 | 38.5-39.0% |

The 7-parameter two-level policy sits at the sweet spot: enough capacity to
capture the resolution-dependent agreement threshold, few enough parameters
to avoid overfitting on n=1,581.

---

## 5. Zero-GT Leakage Guarantees

Verified by 39 unit tests (`test_module.py`, all passing):

1. **Feature allowlist enforcement:** a `TrackingDict` test records every
   key accessed by `extract_features()` and asserts the set equals exactly
   `{orig_w, orig_h, s1_entropy_norm, dist_s1_foveac, fovea_num_clusters}`.
2. **GT mutation invariance:** randomizing all GT fields
   (`area_px2`, `area_bucket`, `min_dim_px`, `is_tiny_lt25px`,
   `gt_center_in_crop_035`) leaves feature matrices, policy parameters, and
   CV out-of-fold predictions **bit-identical**.
3. **GT removal robustness:** `extract_features()` works correctly when GT
   fields are entirely absent from the input rows.
4. **Strict CV disjointness:** train/test index overlap asserted zero per
   fold; test folds partition the dataset exactly.
5. **Train-only preprocessing:** entropy-quintile boundaries computed from
   training fold only; test-fold entropy extremes do not affect frozen
   boundaries.
6. **`area_px2` is GT and is never read** by any policy code path.

---

## 6. Recommendation for v12

### 6.1 Immediate (inference-time, zero retraining)

Deploy the learned 7-parameter policy as a drop-in replacement for
GroundCascade. It matches GroundCascade tau=15 (+0.06pp) while adding a
resolution-dependent agreement threshold that requires no hand-tuning:

```
if log2(W * H) < 21.98:  tau = 16.6px   # lower-res screens
else:                    tau = 14.3px   # higher-res screens

if dist_s1_foveac < tau:  route to fovea1   # agreement → fovea top-1 warp
else:                     route to rigid035  # disagreement → rigid crop
```

### 6.2 Structural (v12 training)

The 5.50pp oracle gap and the dominance of rigid035 are **symptoms of the
v10 training distribution**, not fundamental limits of the routing
approach. The v11 spec already prescribes the fix (Pillar 2B): bake
foveated warps into training with `fovea_warp_prob=0.15` in both SFT and
GRPO. Once the model is in-distribution for foveated warps:

1. **Re-run this CV pipeline** on the v12 forensics dump. The fovea win
   region should expand well beyond the narrow agreement band, and the
   policy tree should discover richer routing structure (entropy-quintile
   and cluster-count gates should become informative).
2. **Scale `alpha` with cluster count** (`alpha_eff = 8.0 * K`) as specified
   in the v11 blueprint — the current data shows multi-cluster samples
   (Q4/Q5 entropy) suffer the most from fovea splitting (`foveac` drops to
   10.41% in Q5 vs rigid035's 17.98%).
3. **Consider adding `s1_peak_conf` and `s1_peak_margin_r1`** to the
   allowed feature set in future routing experiments. They are zero-GT
   runtime features (Pass-1 confidence) excluded from this job's allowlist
   but likely carry additional routing signal (the forensics show Q1
   confidence quintile has 42.09% s1 hit rate vs 2.84% in Q5).

### 6.3 What Not To Do

- **Do not use `area_px2` or `area_bucket` as runtime features.** They are
  GT and unavailable at inference time. The post-hoc breakdown shows the
  policy already maintains consistent performance across area buckets
  without them.
- **Do not deepen the policy tree beyond ~7 parameters** on n=1,581
  samples. CV results confirm overfitting at higher complexity.
- **Do not route to `s1`-only to save compute.** The best s1-only hit rate
  in any feature bin is ~47% (lowest dist_norm quintile), far below the
  ~61-65% achievable with pass-2 in the same region. Latency savings from
  s1-only routing are not worth the accuracy loss.

---

## 7. Reproduction

```bash
cd ./training/v12_lab/v12_05_ff_cv_area_proxy

# Run unit tests (39 tests, <1s on CPU)
./training/.venv/bin/python test_module.py

# Run the full 5-fold CV experiment
./training/.venv/bin/python module.py

# Regenerate metrics.json (runs tests + experiment)
./training/.venv/bin/python make_metrics.py
```

**Files:**
- `module.py` — policy implementation (feature extraction, routing policy, CV, evaluation)
- `test_module.py` — 39 deterministic unit tests including leakage verification
- `make_metrics.py` — metrics.json generator
- `metrics.json` — final metrics with all required keys
- `experiment_result.json` — raw experiment output (full fold policies, breakdowns)
