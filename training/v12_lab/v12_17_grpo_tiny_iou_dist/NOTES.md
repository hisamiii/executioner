# v12_17 — Continuous tiny-icon (<25px) GIoU/DIoU + L2 GRPO reward shaper

- **Job:** `v12_17_grpo_tiny_iou_dist` (`v12_heads_and_grpo`, $0 CU, CPU-only)
- **Artifacts:** `tiny_iou_reward.py` (module, 0 trainable params), `test_module.py` (13/13 PASS, 0.03s), `metrics.json` (all numbers below)
- **Convention:** norm1000 coords, boxes `(x0,y0,x1,y1)` — identical to `stage_a_grpo.py`; drop-in compatible with `compute_grpo_rewards`.

## 1. Motivation (real ScreenSpot-Pro forensics, n=1,581, read-only)

| Fact | Value |
| --- | ---: |
| Tiny icons (min side < 25px) | **880/1,581 (55.7%)**, median min side 20px, min 8px |
| v10_grpo pass-1 hit rate on tiny | **12.27%** → ~88% of tiny GRPO groups are all-miss |
| Median / mean tiny s1 miss distance (4K native) | 83.41px / 227.3px |
| Legacy dense term `0.25·exp(-d/25px)` at median miss | **0.0089** (at mean miss: ~3e-5) |

Two failure modes follow: (a) binary hit/miss gives **exactly zero** group variance on all-miss groups → zero advantage → zero gradient (hard collapse, then masked away by zero-variance group masking); (b) the legacy dense term uses an **absolute 25px scale**, so it has already decayed to ~0.009 at the median real miss distance — numerically irrelevant exactly where signal is needed most.

## 2. Formulas (all scale-invariant; distances in GT-diagonal units `d̂ = d/diag_gt`)

| Term | Formula | Range |
| --- | --- | --- |
| Smooth inside bonus | `r_in = Π_axis σ((p-lo)/τ)·σ((hi-p)/τ)`, `τ = max(0.1·side, 0.5)` | (0,1) |
| Scale-invariant Gaussian | `r_g = exp(-½z²)`, `z² = ((px-cx)/s_x)² + ((py-cy)/s_y)²`, `s = 0.5·side + 1.5` | (0,1] |
| Normalized-L2 | `r_l2 = exp(-d̂_center / 1.0)` | (0,1] |
| Point-DIoU | `r_d = 1 - ρ²/c²` (ρ = center dist, c = enclosing-box diagonal; `ρ ≤ c` always) | [0,1] |
| Lifeline (anti-collapse) | `0.05·exp(-d̂_center / 4.0)` — always on, wide, strictly monotone | (0,0.05] |
| Box GIoU / DIoU (box policies) | `IoU - |C\(A∪B)|/|C|`; `IoU - ρ²/c²` | [-1,1] |
| **Total** | `R = 0.5·r_in + 0.4·r_g + 0.25·r_l2 + 0.3·r_d + lifeline` (max ≈ 1.49 at center) | — |
| Advantage | `A_i = (R_i - mean)/(std + 1e-4)` (same convention as `stage_a_grpo.py`) | — |

**Hard-zero-collapse protection** is structural: every term is strictly positive and continuous, and the always-on lifeline is strictly monotone in distance, so two distinct predictions never yield identical rewards → group std > 0 whenever predictions differ. The `σ`-floor (1.5 norm units) and `τ`-floor (0.5) prevent delta-kernel collapse on degenerate/tiny boxes; `group_relative_advantage` additionally reports `collapsed_group_frac`.

## 3. Measured findings (synthetic tiny vs large boxes, fixed seeds, `metrics.json`)

**Gradient SNR toward GT center** (`SNR = mean(g·u)/std(g·u)`, `u` = unit vector to GT center; N=128, scale-invariant offsets):

| Arm | Tiny (<25px) | Large (20x) | nonzero-grad frac | toward-center frac |
| --- | ---: | ---: | ---: | ---: |
| Binary hit/miss | **SNR = 0** (no autograd path at all) | **SNR = 0** | 0.0 | 0.0 |
| Legacy `r_hit + 0.25·exp(-d_px/25)` | SNR 0.54, grad norm 7.9e-4 | SNR 0.10, grad norm **5.3e-11** (vanished) | 0.50 / 0.15 | 0.50 / 0.45 |
| **Shaper** | **SNR 1.000**, grad norm 3.6e-2 | **SNR 0.997**, grad norm 1.9e-3 | **1.0 / 1.0** | **1.0 / 1.0** |

- Shaper SNR ratio tiny/large = **1.003** → gradient *quality* is scale-invariant (legacy is not: its gradient vanishes 6 orders of magnitude between the two scales).
- Legacy gives zero gradient for all inside-box samples (bool-cast blocks the path) — half of all rollouts get no signal.

**Realistic miss distances** (tiny 20px icon on 4K, per-distance mean grad norm ratio shaper/legacy): 2.6x @ 30px → 2.4x @ 83px (median) → 10.9x @ 150px → **105x @ 227px (real mean miss)** → **32,532x @ 400px**. The legacy 25px-absolute exponential decays with native distance; the shaper decays with box diagonals.

**Hard-zero collapse** (8 groups x G=8, all-miss at 80–400px): binary group std = **0.0 exactly**, adv = 0, collapsed frac = **1.0**; legacy std = 0.0022; **shaper std = 0.0205 (9.3x legacy), collapsed frac = 0.0**, adv |max| = 2.60.

**Correctness:** IoU/GIoU/DIoU match hand-computed references to < 1.4e-8; bounds hold on 512 random pairs (GIoU ∈ [-0.987, 0.387], DIoU ∈ [-0.860, 0.420], both ≤ IoU); reward strictly monotone along rays (0 violations); scale invariance exact to 4e-6 with floors off (default floors: max total-reward deviation 0.038 across a 20x scale change, isolated to the Gaussian term); bit-identical determinism; advantage normalization mean ~1e-7, std ~0.9998.

## 4. Recommendation for v12

1. **Wire as a drop-in option in `compute_grpo_rewards`** (`stage_a_grpo.py`): add `use_tiny_iou_shaper: bool = False` to `StageAGrpoConfig`; when enabled, replace the stage-2/3 reward `r_hit + r_dist` with `TinyIconRewardShaper().reward(coords_norm1000, target_bbox_norm1000, orig_wh=orig_wh)["reward"]`. Keep the existing advantage computation unchanged — the lifeline term makes zero-variance group masking rarely trigger.
2. **Global vs tiny-gated:** global is safe (scale invariance verified, SNR ratio 1.003 across 20x scale); if reward-distribution drift on large boxes is a concern, gate with `is_tiny(gt_box, orig_wh)` (min native side < 25px, same rule as the existing tiny oversampling) and blend `R = R_legacy·(1-tiny) + R_shaper·tiny`.
3. **Box-emitting heads** (patch+subpatch extents): enable `w_giou = w_diou_box = 0.3` — GIoU/DIoU keep non-zero gradient for disjoint boxes where IoU is flat zero.
4. **Expected effect:** converts the ~88% all-miss tiny-icon groups from zero-signal to dense, center-directed signal (100% toward-center gradient consistency vs 50% legacy, 0% binary); gradient at the real mean miss distance is ~105x stronger than legacy. Primary eval targets: `tiny_lt500` s1_ptr (v10 baseline 4.86%) and ScreenSpot-Pro tiny <25px (12.27%).
5. **Caveats:** (a) reward scale changes (max ≈ 1.49 vs 1.25 legacy) — absorbed by group-relative normalization, but advantage magnitudes shift slightly vs old checkpoints (warm-start is fine); (b) the shaper prefers box centers — aligned with the point-in-box eval metric, harmless for hit rate; (c) the 1.5-norm-unit Gaussian floor trades exact scale invariance for collapse protection (max deviation 0.038 across 20x scale; set `gauss_sigma_floor_norm=0` if exact invariance is preferred — tested); (d) the exactly-25px tiny boundary is fp32-rounding sensitive (25px round-trips to 24.99996px), identical to `stage_a_grpo.py` behavior.

## 5. Leakage / isolation

No fitting or training occurs: the shaper is a pure parameter-free function of (predicted coords, GT bbox) used only to score rollouts; GT never enters any policy input. Tests use fixed-seed synthetic boxes plus read-only aggregate counts over the reference JSONL (opened read-only, never written). All writes confined to this job directory; frozen `v11`/`stage_a_grpo.py`/`optim_and_losses.py` untouched; CPU-only (`HIP_VISIBLE_DEVICES=""`, `NPUVK_DISABLE=1`).
