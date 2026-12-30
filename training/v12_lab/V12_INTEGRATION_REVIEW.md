# v12 integration review — bug fixes + experiment rankings + pipeline assessment

**Author:** cat5 · **Date:** 2026-12-23 · **Scope:** v12_lab bug fixes (a), survey of v12_11..v12_20 (b), integration assessment for top picks (c)

---

## (a) bug fixes — both closed, all tests pass

### BUG-08 (ex4_63): `v12_10_ff_hybrid_crop_warp/hybrid_warp.py:335` — default `target_core_mag` auto-clamp infeasible

**Root cause:** when no explicit `target_core_mag` is passed, the auto-clamp computed `min(1/0.35, 0.9/A)`. For `A > 0.9` (wide cores + long tapers), `0.9/A < 1.0`, so the auto-clamped value itself violated the `1.0 <= M` feasibility precondition and raised `ValueError`. For `A >= 1.0` the core+taper budget fills the entire domain and *no* magnification is feasible at all.

**Fix:** two-part.
1. Floor the auto-clamp at `1.0`: `max(1.0, min(1.0/0.35, 0.9/A))` — always produces a feasible `M` when `A < 1.0`.
2. When `A >= 1.0 - eps`, fall back to uniform density (`z = d_min`, `M = 1.0`, identity warp) instead of raising — semantically correct since there is no periphery left to compress.

**Verification:** 14/14 existing tests pass (no regression). Additional edge-case checks confirmed: `A ∈ (0.9, 1.0)` now yields `M = 1.0` (feasible), `A >= 1.0` yields identity warp, explicit infeasible targets still raise `ValueError`.

### F1 (ex4_66): `v12_19_grpo_kd_anchor_loss/kd_anchor_loss.py:365,404` — KD term distills raw `t_norm` instead of live reference

**Root cause:** the port diverged from the frozen reference `optim_and_losses._masked_pointer_log_probs_and_targets` in three ways:
1. **KD target (lines 365, 404):** used raw `t_norm` (teacher at τ=1) as the KD distillation target instead of the temperature-scaled teacher `t_tau = softmax(log(t_norm)/τ)` — the "live reference" at the same temperature as the student. This is the standard KD formulation (both distributions at temperature τ).
2. **Blend computation:** used a single-step blend `where(has_t, (1-λ)*hm_norm + λ*t_norm, hm_norm)` instead of the reference two-step blend that falls back to the *full* teacher distribution (not λ-scaled) when GT has no mass but teacher does.
3. **Valid mask (mask branch return):** returned `gt_kept & has_hm` instead of the reference's `gt_kept`.

**Fix:** all three divergences corrected to match the reference bit-exactly. The pre-fix test run showed 2 failures (forward + gradient equivalence vs reference, max diff 0.026); post-fix 23/23 pass with `contract_forward_max_abs_diff_vs_reference: 0.0` and `contract_grad_max_abs_diff_vs_reference: 0.0`.

---

## (b) survey + ranking — v12_11..v12_20 by promise for ScreenSpot-Pro

### Head architectures (v12_11..v12_16)

| # | Dir | What | Params | Tests | Key evidence |
|---|-----|------|--------|-------|-------------|
| v12_11 | `innerzoom_gated` | Dense InnerZoom L10/L14/L18 taps, r=128, zero-init gates | +2.10M | 10/10 | Bit-exact parity vs v11 reference; already exists in `train_executioner.py` |
| v12_12 | `innerzoom_sparse` | Sparse top-K (K=64) token-routed InnerZoom | +2.13M (+0.7% vs dense) | 12/12 | **11.67x FLOPs reduction** (1.601→0.137 GFLOP), exact warm-start parity, drop-in subclass |
| v12_13 | `simcc_ptr_hybrid` | SimCC 1D marginal + 2D pointer cross-fusion | +2.48M (3.53M total) | 13/13 | Sub-patch precision via 1000-bin SimCC; warm-start parity; ~22ms CPU fwd |
| v12_14 | `subpatch_offset` | Continuous sub-patch (dx,dy) offset replacing `subpatch_mlp` sigmoid | +533K (0.028%) | 32/32 | Targets **16.13pp intra-patch gap** (46.65% conditional hit given patch hit); zero-init parity |
| v12_15 | `multiscale_pyr` | Coarse 12x21→fine 24x42 pyramidal residual pointer | +1.05M (0.056%) | 73/73 | Zero-init gate parity; multi-scale deep supervision; no NOTES.md |
| v12_16 | `uncertainty_cal` | Calibrated p_hit + expected-error confidence head | 1,570 | 28/28 | 5-fold CV on real ScreenSpot-Pro rows; temperature scaling; cascade trigger signal |

### GRPO losses (v12_17..v12_20)

| # | Dir | What | Params | Tests | Key evidence |
|---|-----|------|--------|-------|-------------|
| v12_17 | `tiny_iou_dist` | Continuous tiny-icon GIoU/DIoU+L2 reward shaper | 0 | 13/13 | **55.7% of targets are tiny (<25px) at 12.27% hit rate**; ~88% all-miss groups get zero signal today; **~105x stronger gradient** at mean miss distance; drop-in for `compute_grpo_rewards` |
| v12_18 | `aepo_adv_norm` | Hardened advantage normalizer + asymmetric clip + dynamic KL controller | 0 | 46/46 | **~29% degenerate groups** (zero advantage); 19.3% low-entropy overconfident rows; targets Q1-quintile failure (42.09% s1_ptr at high conf vs 2.84% at Q5); drop-in for `compute_grpo_loss` |
| v12_19 | `kd_anchor_loss` | Sparse top-16 teacher-heatmap KD + Gaussian anchor | 0 | 23/23 | 64 bytes/query codec; bit-exact vs reference (after F1 fix); needs teacher heatmap infrastructure |
| v12_20 | `fovea_coord_loss` | Jacobian-weighted coord loss under FoveaFocus warp | 0 | 24/24 | **70-80x foveal:peripheral det-J ratio** causes gradient imbalance; `p=1.0` restores ~1:1 gradient share; synthetic-only validation |

### Ranking by promise for ScreenSpot-Pro

Ranking criteria: (1) direct impact on the dominant failure modes (tiny icons = 55.7% of targets, intra-patch gap = 16.13pp, degenerate GRPO groups = ~29%), (2) integration effort, (3) evidence strength (real data vs synthetic), (4) risk.

| Rank | Experiment | Category | Rationale |
|------|-----------|----------|-----------|
| **1** | **v12_17_tiny_iou_dist** | GRPO reward | Largest addressable failure: 55.7% tiny icons at 12.27% hit, ~88% all-miss groups get zero training signal. Pure function, 0 params, drop-in config flag. Real-data forensics motivation. Strongest expected ROI. |
| **2** | **v12_14_subpatch_offset** | Head | Targets the 16.13pp intra-patch gap — over half of correct-patch predictions still miss because the point falls to patch center. Tiny param cost (+533K, 0.028%). Clear replacement path for `subpatch_mlp`. Zero-init parity = safe warm-start. |
| **3** | **v12_18_aepo_adv_norm** | GRPO loss | Hardens the RL training itself: ~29% degenerate groups, overconfident wrong predictions (Q1 vs Q5 gap). 0 params, drop-in. Real-data statistics. Complements v12_17 (better rewards + better advantage normalization). |
| 4 | v12_12_innerzoom_sparse | Head | 11.67x FLOPs reduction on InnerZoom. But this optimizes an existing component rather than adding new capability. Only matters if InnerZoom is adopted. |
| 5 | v12_20_fovea_coord_loss | GRPO loss | Targets real gradient imbalance (70-80x) under fovea warp. Only active when `fovea_warp_prob > 0`. Synthetic-only validation so far. |
| 6 | v12_13_simcc_ptr_hybrid | Head | Sub-patch precision via SimCC marginals. Overlaps with v12_14's goal but at higher param cost (+2.48M) and complexity. |
| 7 | v12_16_uncertainty_cal | Head | Useful cascade/trigger signal but indirect accuracy impact. Very cheap (1,570 params). Good as a complement, not a primary driver. |
| 8 | v12_19_kd_anchor_loss | GRPO loss | Requires teacher heatmap packing/storage/lookup infrastructure. Higher integration cost. Now bug-free after F1 fix. |
| 9 | v12_15_multiscale_pyr | Head | No NOTES.md, less documentation. Unclear incremental value over v12_13/v12_14. |
| 10 | v12_11_innerzoom_gated | Head | Already exists in v11 `train_executioner.py`. This is the dense baseline that v12_12 optimizes. |

---

## (c) integration assessment — top 3

### 1. v12_17_tiny_iou_dist → `stage_a_grpo.py::compute_grpo_rewards`

**Self-contained? YES.** Pure parameter-free function of `(coords_norm1000, target_bbox_norm1000, orig_wh)`.

**Integration effort: LOW.**
- Add `use_tiny_iou_shaper: bool = False` to `StageAGrpoConfig` (line ~49).
- In `compute_grpo_rewards` (line ~615), when enabled, replace the stage-2/3 `r_hit + r_dist` terms with `TinyIconRewardShaper().reward(...)["reward"]`.
- Optionally gate with `is_tiny(gt_box, orig_wh)` (min native side < 25px) and blend: `R = R_legacy*(1-tiny) + R_shaper*tiny`.
- No changes to advantage computation, no new parameters, no warm-start concerns.
- **Files to touch:** `stage_a_grpo.py` only. Estimate: ~20 lines.

### 2. v12_14_subpatch_offset → `train_executioner.py::PointerAttentionHead.subpatch_mlp`

**Self-contained? YES.** The `SubPatchOffsetHead` is a drop-in replacement for the `subpatch_mlp` sequential.

**Integration effort: LOW-MEDIUM.**
- Replace `self.subpatch_mlp = nn.Sequential(...)` (line ~249) with `SubPatchOffsetHead` module. Same input `[h_act ; attended]` (`d_model*2`), output `0.5*tanh(raw/0.5)` instead of `sigmoid`.
- Zero-init `fc2` ensures warm-start parity (output = 0.0 at step 0, same as sigmoid(0) = 0.5 centered... actually need to verify the exact parity claim — the NOTES say zero-init `fc2` gives `max_abs_offset: 0.0`).
- Wire the gated loss into `optim_and_losses.py` next to existing `subpatch_weight` (keep 0.5): soft gate `p_gt` (detached) for first 20-30% of SFT steps, then hard hit gate.
- Decode final point as `offset_to_point(top1_idx, offset)` instead of patch center.
- Optional: enable `predict_uncertainty=True` (+258 params) for Gaussian-NLL and pass-2 cascade triggering.
- **Files to touch:** `train_executioner.py` (head replacement), `optim_and_losses.py` (gated loss). Estimate: ~50-80 lines.

### 3. v12_18_aepo_adv_norm → `stage_a_grpo.py::compute_grpo_loss`

**Self-contained? YES.** Pure function of caller-supplied rollout tensors. 0 params.

**Integration effort: LOW.**
- In `compute_grpo_loss` (line ~799), replace the advantage block:
  - Current: `adv = ((rew_safe - r_mean) / (r_std + 1e-4)).detach()`
  - Replace with: `aepo_normalize_advantages(...)` (adds scale-aware degenerate detection, exact re-centering, NaN/Inf sanitization).
- Replace symmetric clip `ratio.clamp(1-eps, 1+eps)` with `asymmetric_clip_surrogate(eps_pos=0.2, eps_neg=0.3, entropy_weighted_clip=True)`.
- Add dynamic KL controller: `beta = ctrl.update(observed_kl)` per optimization step (replaces fixed `beta_kl=0.02`).
- Add guard-rail logging: `degenerate_frac`, `active_frac`, `clip_frac`, `beta_kl` every step.
- **Files to touch:** `stage_a_grpo.py` only. Estimate: ~30-40 lines.

### Summary: all top 3 are self-contained modules with LOW integration effort

None of the top 3 require pipeline surgery. All are drop-in replacements or additions to existing functions in `stage_a_grpo.py` / `train_executioner.py` / `optim_and_losses.py`. Combined estimate: ~100-140 lines of integration code across 3 files.

---

## recommended v12 integration order

1. **v12_17_tiny_iou_dist** (GRPO reward shaper) — biggest bang for buck, lowest risk, targets 55.7% of eval targets.
2. **v12_18_aepo_adv_norm** (GRPO advantage hardening) — stacks with #1, makes the RL itself more robust.
3. **v12_14_subpatch_offset** (head) — targets the intra-patch gap, complements the GRPO improvements with better SFT grounding.
4. **v12_12_innerzoom_sparse** (head, if InnerZoom is kept) — 11.67x FLOPs savings.
5. **v12_20_fovea_coord_loss** (GRPO loss, if fovea warp is used) — fixes gradient imbalance.

---

## files modified in this session

- `training/v12_lab/v12_10_ff_hybrid_crop_warp/hybrid_warp.py` — BUG-08 fix (auto-clamp floor + A>=1 fallback)
- `training/v12_lab/v12_19_grpo_kd_anchor_loss/kd_anchor_loss.py` — F1 fix (t_tau KD target, two-step blend, valid mask)
- `training/v12_lab/V12_INTEGRATION_REVIEW.md` — this report

No changes to `runtime/`, staged v11 tarball, or `final_test/`.
