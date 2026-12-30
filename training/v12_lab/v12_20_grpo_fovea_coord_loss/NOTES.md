# v12_20 — Jacobian-weighted differentiable coordinate loss under FoveaFocus warp

**Job:** `v12_20_grpo_fovea_coord_loss` · **Category:** executioner v12_lab (`v12_heads_and_grpo`, $0 CU CPU-only) · **Tests:** 24/24 PASS, exit 0, ~0.15 s (`test_module.py`, unittest, deterministic, synthetic-only).

**Deliverables:** `fovea_jacobian_loss.py` (module), `test_module.py` (tests + metrics writer), `metrics.json`, this file.

---

## 1. Formulas

**FoveaFocus axis warp** (arXiv:2612.05094, separable per axis, focus centers `c_k`, normalized weights `w_k`):

```
d(x)    = 1 + alpha * sum_k w_k * exp(-0.5 * ((x - c_k)/sigma)^2)          >= 1
raw(x)  = int_0^x d(t) dt
        = x + alpha*sigma*sqrt(pi/2) * sum_k w_k * erf((x - c_k)/(sqrt(2)*sigma))
F(x)    = (raw(x) - raw(0)) / (raw(1) - raw(0))          (strictly monotone, invertible)
F'(x)   = d(x) / (raw(1) - raw(0))
```

**2D Jacobian** (separable warp + letterbox; orig-norm1000 → warped-norm1000 map is diagonal):

```
jx = F_x'(x/1000) * (content_w/target_w),   jy = F_y'(y/1000) * (content_h/target_h)
|det J(x,y)| = jx * jy
mean of |det J| over the orig norm1000 square = (content_w/target_w)*(content_h/target_h)
   (area preservation, since int_0^1 F'(u) du = F(1)-F(0) = 1 per axis)
```

`|det J| > 1` = magnified fovea (tiny icons occupy *more* warped patches), `|det J| < 1` = compressed periphery. Measured for `alpha=8, sigma=0.10`, M=1008 canvas (1344x768): **foveal `|det J|` = 2.88–8.83, peripheral = 0.036–0.109 across 9 desktop resolutions (max foveal:peripheral ratio 80.9x)**; peak linear magnification `F'(focus) ≈ 3.0x`, matching the v10 forensics spec.

**Jacobian-weighted loss** (per sample `i`, GT original location `g_i`, warped-space prediction `p_i`):

```
gt_w_i = W(g_i);  det_i = |det J(g_i)|;  w_i = clamp(det_i^p, w_min, w_max)   (detached)
l_i    = coord_weight * coord_l(p_i, gt_w_i) + ce_weight * CE(logits_i, ptr_i)
total  = sum_i sw_i * w_i * l_i / clamp(sum_i sw_i * w_i, min=eps)     (weighted mean)
```

**Balancing derivation.** If the model's warped-space error scales as `||delta_w|| ~ |det J|^{-q}` (area-precision model: `q=1`, precision ∝ warped patch count ∝ warped area; linear-magnification model: `q=0.5`), then for L2-style losses the per-sample gradient magnitude w.r.t. the warped prediction scales as `w_i * ||delta_w,i|| ~ det_i^{p-q}`, so the **foveal:peripheral gradient ratio is `(det_f/det_p)^{p-q}`**:

- unweighted (`p=0`): ratio `(det_f/det_p)^{-q}` — compressed peripheral targets dominate by up to ~80x, starving the magnified tiny focal icons the warp augmentation exists to teach;
- `p = q`: ratio exactly 1 — balanced gradient magnitudes.

## 2. Measured findings (synthetic warped batches, `alpha=8, sigma=0.10`, 32 foveal + 32 peripheral samples, batch det ratio 70.9x)

| Loss / regime | unweighted (`p=0`) ratio | `p=0.5` | `p=1` | balanced? |
|---|---:|---:|---:|---|
| L2 coordinate, `q=1` error model | **0.0144** | 0.1197 | **1.0000000000** | yes, exact at `p=1` |
| Pointer CE (8 patches), `q=1` model | **0.0149** | — | **1.0000000000** | yes, exact at `p=1` |
| L2 + lognormal noise (sigma=0.5) | 0.0126 | — | 0.9072 | yes (robust) |
| CE + logit noise (sigma=0.5) | 0.0149 | — | 1.0419 | yes (robust) |
| smooth_l1 (beta=0.02, saturated peripheral grads) | 0.1010 | **0.8300** | 6.8549 | `p=0.5`, not `p=1` |

Ratio = mean foveal grad norm / mean peripheral grad norm; 1.0 = balanced. Unweighted, foveal gradients are **~70x smaller** than peripheral ones under the area-precision model — the imbalance the weighting removes.

**Warp/loss correctness (all verified in tests):** forward map vs independent trapezoid quadrature max err `4.4e-12`; analytic derivative vs finite differences `1.5e-10`; `|det J|` vs 2D finite-difference Jacobian rel err `5.1e-8` (off-diagonals exactly 0, separable); inverse round-trip `4.4e-16` (1D) / `6.8e-13` norm1000 (2D); area preservation rel err `5.0e-9`; per-axis `p=-2` variant reproduces first-order original-space L2 (rel err `6.5e-6` vs exact inverse-warp L2); loss gradient vs finite differences rel err `1.1e-8`; bitwise determinism across runs.

**Cost:** 0 learnable parameters (loss) + warp buffers only (1,536 elements at B=64); CPU forward+backward **0.38 ms/iter** at B=64, P=1008 logits.

## 3. Recommendation for v12

1. **Wire `JacobianWeightedCoordLoss` into `HardFocusGroundingLoss` (training/optim_and_losses.py) as an extra per-sample weight whenever `fovea_warp_prob > 0`:** multiply the existing `combined_w` by `w_i = clamp(|det J(gt_orig)|^p, 0.25, 4.0)` (detached, evaluated at the GT original location; warp foci from Pass-1 NMS peaks via `cluster_peaks_norm01` — zero GT peeking). The weighted-mean reduction already present in `HardFocusGroundingLoss` makes the overall scale invariant, so only relative weights matter.
2. **Choose `p` per loss term, not globally:**
   - pointer CE and pure-L2 coordinate terms (subpatch L1 in its quadratic regime, center L1): **`p = 1.0`** (area-precision balance, exact cancellation measured);
   - smooth-L1-style terms whose large-error gradients saturate (e.g. `gui_g2` smooth-L1 with beta=0.02, where peripheral errors sit in the linear regime): **`p ≈ 0.5`** — `p=1` overcorrects (measured ratio 6.85 vs 0.83 at `p=0.5`);
   - sweep `p ∈ {0.5, 1.0}` in the first v12 GRPO runs and pick by tiny-icon (`<25px`) accuracy, since the true error model `q` is an empirical property of the trained head.
3. **Keep the clamp `[0.25, 4.0]`** (default): raw `|det J|` spans ~0.04–8.8, and unclamped weights would let a single foveal sample dominate a batch; clamping caps the max relative upweight at 16x.
4. **Alternative worth one ablation:** `per_axis=True, p=-2` reproduces the first-order *original-space* L2 loss (weights `1/jx^2`, `1/jy^2` per axis) — the opposite weighting direction (down-weights fovea, up-weights periphery). Use it only if v12 eval shows peripheral original-space error, not foveal starvation, is the dominant failure; the two weightings answer different questions and should not be mixed.
5. **Expected effect:** under the measured 70–80x foveal:peripheral det-J range, unweighted warped-space training gives compressed peripheral targets ~70x larger coordinate/CE gradients than magnified tiny focal icons; `p=1` (CE/L2) restores ~1:1 gradient share, directly targeting the `tiny_lt500` bucket (17.4% fovea vs 22.3% rigid-0.35x in v10 forensics) that the FoveaFocus augmentation is meant to fix.

## 4. Caveats

- The balancing exponent `p = q` is exact only under the stated synthetic error model `||delta_w|| ~ |det J|^{-q}`; real heads have their own `q` (and smooth-L1 saturation changes the effective `q` per regime, as measured). Treat `p` as a tuned hyperparameter, not a constant of nature.
- Weights are evaluated at the GT location and detached (geometry constants); computing them at the predicted location would couple the weight to the prediction and destabilize early training.
- Tests are fully synthetic and hermetic (no reference files, no GT, no train/eval splits read) — see `leakage_check` in `metrics.json`. Real-data validation of the gradient-ratio claim is a v12 training-run measurement, not a unit test.
