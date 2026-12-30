# v12_09 — Zero-GT Multi-Peak Clustering & NMS Radius Selector (24x42)

## What this is

A training-free (0 parameters), deterministic, zero-ground-truth module that turns one
predicted 24x42 pointer heatmap into up to K focus points (foci) for multi-peak
FoveaFocus density warps. It uses only the predicted heatmap itself — no bounding
boxes, no hit flags, no GT-derived fields.

- Module: `multi_peak_nms.py`
- Tests: `test_module.py` (25 tests, all passing, ~1s wall on CPU)
- Metrics: `metrics.json`

## Pipeline

```
heatmap → normalize → entropy → K ∈ {1,2,3} → adaptive NMS radius
        → greedy NMS seeds (≤K) → Voronoi-partitioned half-max CC centroids
        → mass-weighted merge → ≤K foci sorted by mass
```

### 1. Normalization

Probabilities are clipped to ≥0 and divided by their sum. Logits go through a
numerically stable softmax. All-zero input falls back to uniform.

### 2. Entropy-based K selection

Normalized Shannon entropy:

```
H_norm = -Σ p·log(p) / log(H·W)     ∈ [0, 1]
```

- `H_norm = 0` for a single-cell spike, `H_norm = 1` for uniform over all 1008 cells.
- Thresholds `(t1, t2) = (0.45, 0.60)`: `K=1` if `H_norm < t1`, `K=2` if `< t2`, else `K=3`.
- Calibrated on prediction-only statistics (`s1_entropy_norm` vs `fovea_num_clusters`,
  both model-output-derived) of the read-only v10 forensics validation JSONL (n=1581):
  78.1% agreement with predicted cluster counts.

### 3. Adaptive NMS radius

Two methods:

- **`halfmax`** (default): equivalent radius of the top peak's half-max connected
  component, `r_eq = sqrt(A/π)`, rounded half-up and snapped to the nearest candidate
  in `{1, 2, 3}`. The `(2r+1)²` Chebyshev block conservatively covers the blob.
- **`ch_search`**: runs greedy NMS at each candidate radius and scores the induced
  Voronoi partition with the weighted Calinski-Harabasz index
  `CH = [B/(k-1)] / [W/(n-k)]`; picks the argmax (ties → smallest radius).

### 4. Greedy NMS seeds

Repeatedly takes the argmax cell (raster-order tie-break), suppresses the
`(2r+1)×(2r+1)` Chebyshev block, stops after K peaks or when the candidate drops
below `seed_rel_thresh · p_top1` (default 0.20).

### 5. Voronoi-partitioned centroid refinement

All cells are assigned to their nearest seed (Euclidean in cell-index units, ties to
earliest seed), guaranteeing disjoint refinement regions and focus masses summing to
≤ 1. Each seed refines to the probability-weighted centroid of the connected component
(8-connectivity) of `{cells assigned to seed} ∩ {p ≥ refine_rel · seed_value}`
containing it (half-max core, `refine_rel=0.5`).

### 6. Merge

Foci within `merge_radius_norm01 = 0.08` (Euclidean in normalized [0,1]²) are merged
mass-weighted; result capped at K, sorted by descending mass.

## Key formulas

| Quantity | Formula |
|---|---|
| Normalized entropy | `H_norm = -Σ p·log p / log(1008)` |
| K selection | `K = 1` if `H_norm < 0.45`, `2` if `< 0.60`, else `3` |
| Half-max equivalent radius | `r_eq = sqrt(A/π)` where `A` = half-max blob area in cells |
| Cell → normalized coords | `x = (gx + 0.5)/42`, `y = (gy + 0.5)/24` |
| Calinski-Harabasz | `CH = [B/(k-1)] / [W/(n-k)]` (probability-weighted) |
| Focus mass invariant | `Σ masses ≤ 1` (disjoint Voronoi regions) |

## Measured results (synthetic fixtures)

| Metric | Unimodal | Bimodal | Trimodal | Bridged | Flat |
|---|---|---|---|---|---|
| recall@K | 1.0 | 1.0 | 1.0 | 1.0 | — |
| centroid error (cells) | 0.0 | ~1e-15 | ~2e-15 | ~3e-15 | — |
| H_norm | 0.410 | 0.511 | 0.615 | 0.542 | 1.0 |
| K selected | 1 | 2 | 3 | 2 | 3 |
| NMS radius | 1 | 1 | 1 | 1 | 3 |

- **Stability** (5% multiplicative jitter, 25 trials): K stable 25/25 on all fixtures;
  mean centroid displacement 0.016–0.026 cells on modal fixtures.
- **Latency** (CPU): bimodal 0.31 ms, trimodal 0.42 ms, flat worst-case 3.74 ms mean.
- **Torch/NumPy parity**: max abs diff 3.3e-16 (entropy), 1.1e-16 (foci).
- **Param count**: 0.

## Key caveat: entropy sensitivity

Normalized entropy is dominated by peak **width** and background floor, not mode
count. The mode-count contribution is only `log K / log 1008 ≈ 0.10–0.16`, so K can
flip near the 0.45/0.60 thresholds under additive background noise. Measured K flip
rates at 1% additive noise (25 trials): unimodal 100%, bimodal 100%, trimodal 0%.
The unimodal/bimodal fixtures sit close to the 0.45 threshold (H_norm 0.410/0.511),
so small background perturbations push them across.

## Recommendation for v12

1. **Add hysteresis/margin gating to K selection.** Instead of hard thresholds at
   0.45/0.60, require the entropy to cross a threshold by a margin (e.g. ±0.03) before
   switching K, or smooth H_norm temporally across frames if the heatmap is part of a
   sequence. This directly addresses the measured flip rates.
2. **Consider a width-normalized entropy** (e.g. entropy of the thresholded
   above-half-max mask rather than the full distribution) if mode count matters more
   than spread — this would make K depend more strongly on the number of distinct
   blobs and less on background floor.
3. **The `halfmax` radius method is sufficient** for well-separated modes; `ch_search`
   adds latency (5x slower in tests) without measurable benefit when modes are far
   apart. Keep `halfmax` as default.
4. **The Voronoi-partitioned refinement is the key correctness invariant** — it
   guarantees disjoint focus regions and mass sum ≤ 1, which downstream density-warp
   code can rely on. Preserve this property in any v12 refactor.
