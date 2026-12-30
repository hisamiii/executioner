# v12_08 — Adaptive `alpha_eff = f(K, entropy)` Invertible FoveaFocus Warp

**Job:** `v12_08_ff_warp_alpha_sim` · **Category:** executioner v12_lab (`foveafocus_cv`) · **Cost:** $0 CU, CPU-only
**Artifacts:** `ff_warp_alpha.py` (module) · `test_module.py` (8/8 PASS, exit 0, ~1.6 s) · `metrics.json` · this file

---

## 1. Problem

The v10 FoveaFocus warp (`probe_v10_foveafocus.py`) uses a fixed `alpha=8.0, sigma=0.10`
density `d(x) = 1 + alpha * sum_j w_j * exp(-0.5*((x-c_j)/sigma)^2)` with weights
normalized to sum 1. The v10 forensics (`V10_FORENSICS_AND_V11_SPEC.md`, Part A.3.2)
measured that on multi-cluster samples (59.5–92.4% of Q4/Q5) splitting `alpha=8` across
K=2–3 clusters drops peak linear magnification from **3.0x to ~1.6x**, hurting tiny-icon
readability. Real data (1,581 ScreenSpot-Pro rows): `K = {1: 1027, 2: 219, 3: 335}`,
per-K mean normalized entropy `{1: 0.299, 2: 0.534, 3: 0.697}`.

The v11 spec proposed `alpha_eff = 8.0 * K`. **This sim proves that proposal is
mathematically insufficient** (Section 2) and implements a corrected two-policy design
(Section 3) that *guarantees* peak >= 2.5x for any K.

## 2. Key finding: scaling alpha alone cannot fix K >= 2

For well-separated interior clusters the exact peak derivative is

```
F'(c_top) = (1 + alpha * w_max) / (1 + alpha * sigma * sqrt(2*pi) * S)
```

with `S = sum_j w_j * bracket_j <= 1` (erf truncation factor, `= 1` for interior
clusters). As `alpha -> infinity` this **asymptotes to `w_max / (sigma * sqrt(2*pi))`**,
independent of alpha. With `sigma = 0.10` and near-equal weights (`w_max ~= 1/K`):

| K | w_max (equal) | asymptotic ceiling @ sigma=0.10 | v10 fixed a=8 measured (min/mean, 1,581-row sweep) |
|---|---------------|----------------------------------|----------------------------------------------------|
| 1 | 1.0           | 3.99x                            | 2.99x / 3.17x                                      |
| 2 | 0.5           | **1.99x**                        | **1.70x / 2.48x**                                  |
| 3 | 0.333         | **1.33x**                        | **1.36x / 2.17x**                                  |

So for K=2/3 with `sigma=0.10`, **no value of alpha — including `alpha_eff = 8*K` — can
reach 2.5x**. Reaching 2.5x requires `sigma <= w_max / (2.5 * sqrt(2*pi))`, i.e.
`sigma <= 0.080` (K=2) / `sigma <= 0.053` (K=3) for equal weights: **sigma must shrink
roughly as 1/K**. (Measured baseline numbers from `metrics.json → realdata_sweep`.)

## 3. Implemented design (two coupled policies, model-side inputs only)

Inputs: cluster count `K` and pass-1 heatmap normalized entropy `H in [0,1]`
(`H = -sum p log p / log 1008`). Zero GT peeking.

1. **Density budget** — `alpha_eff = f(K, H)`:
   `alpha_eff = alpha_base * (1 + beta_K*(K-1)) * (1 + beta_H*H)`
   with `alpha_base=8.0, beta_K=0.5, beta_H=1.0`.
   At a fixed peak target, larger `alpha_eff` buys a **wider** fovea (larger solved
   sigma) — more original area covered per cluster. More clusters / higher uncertainty
   → wider coverage hedge.
2. **Peak target** — `M_target = g(H)`:
   `M_target = M_MIN + (M_MAX - M_MIN)*(1 - H)` with `M_MIN=2.5, M_MAX=3.2`.
   Confident samples get up to 3.2x; uncertain samples never drop below the **2.5x floor**.
3. **Exact sigma solve** — `sigma_eff` = the **widest** sigma in `[0.03, 0.16]` whose
   *exact* peak derivative `max_i d(c_i)/D` (closed-form erf denominator
   `D = 1 + alpha*sigma*sqrt(pi/2)*sum_j w_j*(erf((1-c_j)/(sqrt2 sigma)) + erf(c_j/(sqrt2 sigma)))`)
   still meets `M_target`. Grid scan + bisection that always keeps the **feasible side**,
   so `achieved_peak >= M_target` holds by construction (measured margin: +1.2e-14).
   A feasibility guard raises `alpha_eff` if `1 + alpha_eff*w_max <= 1.02*M_target`.
4. **2D separable warp** — independent x/y axis warps sharing cluster weights; Jacobian
   `diag(F_x', F_y')`; peak linear magnification (max singular value) >= `M_target` at
   the top cluster center on both axes.

Typical solved parameters (real-data sweep): `alpha_eff` ranges K=1 `[8.1, 14.6]`,
K=2 `[14.5, 21.8]`, K=3 `[20.7, 30.5]`; `sigma_eff` ranges K=1 `[0.091, 0.16]`,
K=2 `[0.053, 0.16]`, K=3 `[0.040, 0.16]` (0.16 = SIGMA_MAX clamp when edge-truncated
clusters already exceed the target at max width).

## 4. Verified results (all in `metrics.json`)

| Check | Result | Requirement |
|---|---|---|
| Round-trip, 1,000 random pts x 14 configs (K=1/2/3, edge centers, close/overlapping clusters, H in [0.05, 0.95]), scalar + vectorized | max err **1.08e-12** | < 1e-8 |
| Round-trip, 5 multi-cluster heatmaps (K = 1,2,3,2,2 via NMS+clustering), 1,000 random 2D pts each | max err **5.0e-13** (normalized), **5.4e-10** (norm1000 letterbox path) | < 1e-8 |
| Round-trip, 1,581-row real-data (K, H)-matched sweep | max err **8.0e-13** | < 1e-8 |
| Peak linear magnification, adaptive | min **2.535** (battery) / **2.600** (heatmaps) / **2.569** (1,581-row sweep); mean by K: 3.01 / 2.87 / 2.77 | >= 2.5 |
| Peak linear magnification, fixed v10 `a=8, s=0.10` baseline (same clusters) | min by K: 2.99 / **1.70** / **1.36** | (problem quantified) |
| Jacobian | analytic `F'` matches central finite differences to **1.6e-10**; `F' > 0` everywhere (no fold-over); K=3 profile: peak 2.74x, mean 1.38x, min 0.20x (periphery compression), peak area 7.50x, foveal coverage (>=1.5x) 37.7% | sane |
| Monotonicity / boundaries | `F(0)=0`, `F(1)=1`, strictly increasing on 1,001-pt grids, all configs | exact |
| Determinism | bit-identical rebuilds and metrics across runs | exact |
| Zero GT peeking | static source scan of 12 functions (no `gt_`/`bbox`/`ground_truth` tokens); JSONL read via regex extracting **only** `fovea_num_clusters` + `s1_entropy_norm` | pass |
| Cost | 0 learned params (training-free); adaptive 2D warp build **0.23 ms mean / 0.46 ms p95** on CPU; full test suite 1.6 s | modest |

### Inverse-solver hardening (worth knowing for v12 integration)

Plain bracketed Newton (v10's `inverse_scalar`) **cycles forever** on steep adaptive
foveae (`alpha_eff ~ 23, sigma_eff ~ 0.086`): the Newton step jumps clear across the
root region and oscillates (observed 0.0263 <-> 0.4914 with err stuck at ~0.08).
The module therefore uses Numerical Recipes **rtsafe**: accept Newton only while
in-bracket AND `|2*err| <= |prev_step * F'|`, else bisect — guaranteeing bracket
halving. With `tol=1e-13` on `|F(x)-u|` and `F'_min >= ~0.17`, round-trip x-error is
bounded by ~6e-13, four orders below the 1e-8 requirement. **Any v12 integration that
reuses the v10 inverse verbatim on adaptive warps will hit this bug.**

## 5. Recommendation for v12

1. **Adopt the two-policy adaptive warp** (`ff_warp_alpha.py`) for both inference-time
   Pass-2 FoveaFocus and training-time warp augmentation. Do **not** use the v11 spec's
   `alpha_eff = 8*K` alone — Section 2 shows it cannot reach 2.5x at K>=2 with
   `sigma=0.10`; the sigma solve is what actually guarantees the floor.
2. **Bake it into v12 SFT+GRPO augmentation** (replacing/augmenting the v11 blueprint's
   fixed `alpha in [5,10], sigma in [0.08,0.14]` sampling): per sample, compute K and H
   from the model's own pass-1 heatmap, then `alpha_eff = f(K,H)` + solved `sigma_eff`.
   This directly targets the measured `-2.91pp` OOD warp gap and the Q4/Q5 multi-cluster
   tiny-icon readability loss (fixed baseline min 1.36x at K=3 → adaptive min 2.57x).
3. **Keep `M_MIN = 2.5` as a hard floor** and consider raising `M_MAX` to ~3.5 for
   low-entropy K=1 samples (tiny icons benefit most; periphery compression at
   `F'_min ~ 0.2` is the trade-off to watch — monitor `min_linear_mag`).
4. **Use the rtsafe inverse** (or any safeguarded solver) everywhere; add the cycling
   regression config (`centers=[0.15,0.85], weights=[0.6,0.4], H=0.90`) to the v12 test
   suite.
5. **Latency is negligible**: 0.23 ms mean per 2D warp build on CPU — safe to run
   per-sample inside the data loader / Pass-2 path within the 14.87 ms budget.

### Formula sheet

```
d(x)      = 1 + alpha * sum_j w_j * exp(-0.5*((x-c_j)/sigma)^2)          (weights sum to 1)
G(x)      = x + alpha*sigma*sqrt(pi/2) * sum_j w_j * erf((x-c_j)/(sqrt(2)*sigma))
F(x)      = (G(x)-G(0)) / (G(1)-G(0))          F(0)=0, F(1)=1, strictly increasing
F'(x)     = d(x) / D,  D = G(1)-G(0)            (local linear magnification)
alpha_eff = 8.0 * (1 + 0.5*(K-1)) * (1 + 1.0*H)
M_target  = 2.5 + 0.7*(1-H)                      in [2.5, 3.2]
sigma_eff = max{ sigma in [0.03,0.16] : max_i F'(c_i; alpha_eff, sigma) >= M_target }
ceiling   = lim_{alpha->inf} F'(c_top) = w_max / (sigma*sqrt(2*pi))   (why sigma must adapt)
```
