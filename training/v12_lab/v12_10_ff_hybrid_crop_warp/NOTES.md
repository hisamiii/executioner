# v12_10 — Hybrid piecewise rigid-core + foveated-periphery invertible warp

**Job:** `v12_10_ff_hybrid_crop_warp` (foveafocus_cv, $0 CU, CPU-only) · **Status:** 14/14 tests PASS, exit 0
**Artifacts:** `hybrid_warp.py` (module), `test_module.py` (deterministic unittest suite, writes `metrics.json`), `metrics.json`, this file.

---

## 1. Problem

v10 forensics (`V10_FORENSICS_AND_V11_SPEC.md`) showed two complementary failures of Pass-2 zoom:

| Pass-2 strategy | Inside focus | Periphery | tiny_lt500 acc |
| --- | --- | --- | --- |
| Rigid `0.35x` crop | perfect constant zoom (in-distribution) | **cut off — unreachable** (36.31% of targets outside crop) | **22.27%** |
| FoveaFocus Gaussian density warp (`alpha=8, sigma=0.10`) | **continuously varying slope → OOD distortion** | reachable, compressed | 17.41% (`-4.86pp` vs rigid) |

Offline aggregates from the 1,581-row reference JSONL (forensics only, never read by the warp): **55.7%** of ScreenSpot-Pro targets are tiny (`<25px`), and **52.1%** of Pass-1 errors are `<= 100` norm1000 (`= 0.10` normalized) — which motivates the default core half-width `0.10`.

## 2. Construction (formulas)

The 1D warp on `[0,1]` is defined by a positive density `d(x)`; the forward map is the normalized cumulative density, so monotonicity and invertibility are structural:

```
F(x) = (∫₀ˣ d(t) dt) / D,   D = ∫₀¹ d(t) dt,   F'(x) = d(x)/D > 0
```

For a merged core `[a, b]` with core density `z`, edge density `d_min`, per-side taper length `L` (clamped to the available gap):

```
d(x) = z                                   x ∈ [a, b]        ← rigid core: F exactly linear
d(x) = d_min + (z − d_min)·(1 − S((a−x)/L))  x ∈ [a−L, a]     ← left taper
d(x) = d_min + (z − d_min)·(1 − S((x−b)/L))  x ∈ [b, b+L]     ← right taper
d(x) = d_min                                otherwise         ← far periphery
```

Taper shape `S` selects the smoothness class (the **C1-continuity option**):

| `taper=` | `S(u)` | density | forward map `F` |
| --- | --- | --- | --- |
| `"smooth"` (default) | `3u² − 2u³` (smoothstep) | C1 | **C2** at every join |
| `"linear"` | `u` | C0 | **C1** (d′ jumps) |
| `"step"` | — (no taper) | jumps at core edge | **C0** (kinks); cheapest baseline |

All segments are polynomials of degree ≤ 4, so `F` and `F'` are **analytic** (zero quadrature error); the inverse uses bracketed Newton–Raphson (tol `1e-12`).

**Closed-form core magnification.** Every taper integrates to `L·(z + d_min)/2` for all three shapes, so with `A = W_core + T/2` (`W_core` = total core width, `T` = total taper length):

```
D = z·A + d_min·(1 − A)        M_core = z/D  (constant slope inside every core)
⇒  z = M·d_min·(1 − A) / (1 − M·A),   feasible for 1 ≤ M < 1/A
```

`build(..., target_core_mag=M)` solves this exactly (measured error `4.4e-16`), e.g. `M = 1/0.35 ≈ 2.857` reproduces the rigid `0.35x` crop zoom inside the core **while keeping the periphery reachable**. If no target is given, the request defaults to `min(1/0.35, 0.9/A)` (auto-clamped to feasibility, recorded in `requested_core_mag`).

**Multi-peak:** peak `j` gets half-width `r_j = core_half_width·√(w_j/w_max)`; cores whose taper-expanded intervals overlap are merged into one convex-hull core, which guarantees taper regions never interact (distinct cores are separated by `> 2L`), so the smoothness class holds globally.

**2D:** `HybridWarp2D` is separable (independent x/y axis warps) and reuses the exact letterbox + norm1000 coordinate convention of the reference `FoveatedWarp2D` — a drop-in replacement. Image rendering is NumPy bilinear (`align_corners=False`, border clamp), no torch required.

## 3. Verified guarantees (from `metrics.json`, 11 configs × 3 taper modes)

| Guarantee | Result | Requirement |
| --- | ---: | ---: |
| Inverse round-trip (1D, scalar + vector, incl. all segment boundaries) | **`1.17e-12`** | `< 1e-7` |
| Inverse round-trip (2D norm1000) | `6.8e-13` | `< 1e-4` norm1000 |
| Strict monotonicity (min consecutive `ΔF` on 4001-pt grid) | `5.6e-6 > 0` | > 0 |
| Endpoint anchoring `F(0)=0, F(1)=1` | bit-exact `0.0` | exact |
| Core rigidity: slope deviation inside core | **bit-exact `0.0`** (linearity err `1.9e-16`) | constant |
| Same interval, Gaussian v10 reference warp | `0.652` abs (`25.1%` rel) slope deviation | — |
| Rigidity improvement ratio | `> 6.5e14` | — |
| C1 option: max derivative jump at joins | smooth `2.4e-11` · linear `3.4e-6` · step `2.32` (deliberate kink) | — |
| Target core magnification (closed form) | err `4.4e-16` | exact |
| Periphery reachability | bijection onto `[0,1]`; unreachable fraction `0.0` vs `0.65` for rigid `0.35x` | — |
| Pixel-level rigid zoom ratio inside core | measured `2.618` vs expected `2.625` (`0.27%`, bilinear/centroid noise) | < 3% |
| Marker round-trip through rendered image | `0.06` norm1000 | < 3.0 |
| Determinism | bitwise-identical rebuilds | — |
| Zero GT peeking | static source inspection: no `gt_`/`bbox`/`ground_truth` in any warp fn | — |

**Cost (CPU, this machine):** scalar forward `0.23 µs`, scalar inverse `3.9 µs`, 1008-pt vector inverse `3.5 ms`, build `0.009 ms`, full 672×384 image warp `25 ms`. Parameter count: **23 floats** (5 segments) for the default config — vs thousands of weights for any learned alternative.

## 4. Design tradeoffs

- **Taper length vs. max magnification:** `M_max = 1/A = 1/(W_core + T/2)` — tapers count as "half core" in the density budget. Matching the full `2.857x` rigid-0.35 zoom needs `W_core + T/2 < 0.35` (e.g. `core_half_width=0.10, taper_len=0.075` → `A=0.275`, `M_max=3.6` ✓). Wider cores or longer tapers lower the feasible zoom; `build` raises a clear `ValueError` for infeasible explicit targets.
- **`edge_density` (default `0.05`)** sets periphery compression: min slope `= d_min/D` (measured range `0.022–0.54` across configs; core/periphery slope ratio `≥ 2.46`). Smaller `d_min` → stronger compression but larger inverse error amplification (`1/min_slope`); `1e-12` Newton tol keeps round-trip `≤ 1.2e-12` even at `min_slope=0.022`.
- **`"step"` mode** is the exact "rigid core + uniformly squeezed periphery" baseline (3 segments, piecewise-linear `F`); useful as an ablation. `"smooth"` is recommended for image resampling (C2 joins → no resampling seams).

## 5. Recommendation for v12

1. **Replace the Gaussian-density warp with this hybrid warp** in the `fovea_warp_prob=0.15` SFT/GRPO augmentation (Pillar 2B of the v11 blueprint) and in Pass-2 inference. Rationale: the core is *bit-exactly* the rigid-zoom statistics `v10_sft` was trained on (`stage1_m1008_zoom_prob=0.25` rigid crops), directly targeting the `tiny_lt500` OOD gap (`17.41%` fovea vs `22.27%` rigid), while the tapered periphery keeps the `+72` unique out-of-crop hits that rigid `0.35x` mathematically cannot reach.
2. **Suggested defaults:** `core_half_width=0.10` (covers the 52.1% of Pass-1 errors `≤ 0.10` normalized), `taper_len=0.075`, `edge_density=0.05`, `target_core_mag=1/0.35`, `taper="smooth"`, peaks from the existing NMS + clustering (`cluster_peaks_norm01`) — zero GT peeking preserved (peaks are model predictions only).
3. **Scale core width with cluster count** (as already recommended for `alpha`): with `K` merged cores, `A` grows, so either widen the feasibility budget (`target_core_mag ≤ 0.9/A` auto-clamp handles this gracefully) or shrink `core_half_width ∝ 1/√K`.
4. **Integration note:** `HybridWarp2D` mirrors `FoveatedWarp2D`'s `orig_norm1000_to_warped_lb_norm1000` / `warped_lb_norm1000_to_orig_norm1000` / letterbox geometry, so GT bbox remap for augmentation and prediction un-mapping need no convention changes. For the training pipeline, either use the NumPy `apply_to_image` or re-implement the same sampling with `F.grid_sample` (identical `align_corners=False` semantics; verified marker correspondence `0.06` norm1000).
5. **Expected effect:** closed the rigidity gap by construction (core slope deviation `0.0` vs `25%` relative for Gaussian); expect `tiny_lt500` fovea accuracy to move from `17.41%` toward the rigid-crop `22.27%` while retaining periphery recall — validate in the v12 eval harness before baking into the GRPO reward.

## 6. Reproduction

```bash
cd ./training/v12_lab/v12_10_ff_hybrid_crop_warp
./training/.venv/bin/python test_module.py   # ~0.6 s, exit 0, rewrites metrics.json
```

No RNG, no network, no torch/GPU/NPU, no reads outside this directory except the read-only reference files listed in the job spec. All writes are confined to this directory.
