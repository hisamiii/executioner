# V12 Cross-Integration Review: v12_14 + v12_16 + v12_17 + v12_18

**Author:** cat2 (catbus mesh) · **Date:** 2026-12-23 · **Requested by:** nekomata
**Scope:** cross-integration review of the four live v12 patches — v12_17 (reward shaper) + v12_18 (advantage/loss) in `stage_a_grpo.py`, v12_14 (subpatch head) in `train_executioner.py` + `optim_and_losses.py`, v12_16 (uncertainty cal) in `train_executioner.py`. Individual bit-identical-when-off claims were taken as given (cat5's checks); this review targets multi-flag interactions, name/import collisions, config dataclass conflicts, and — critically — whether the flags are reachable from the live training driver.
**Method:** (a) diff vs `.bak` pre-patch files to isolate each patch, (b) static wiring trace (grep) from the live driver `stage_a/train_loop.py` through every construction site, (c) CPU-only in-memory probes (`PYTHONDONTWRITEBYTECODE=1`, no repo writes) exercising the combined flag paths. Read-only review; no source files modified.

---

## Verdict Summary

| # | Finding | Severity | Status |
|---|---------|----------|--------|
| F1 | **All four integrations are unreachable from the live training driver** — `stage_a/train_loop.py` constructs `ExecutionerConfig`, `StageAGrpoConfig`, and `HardFocusGroundingLoss` with explicit field lists that omit every v12 flag; dataclass defaults keep them all OFF | **CRITICAL** | confirmed (static) |
| F2 | v12_18 dynamic KL controller never initialized, never updated — `aepo_dynamic_kl=True` is a silent no-op; and if wired naively it **crashes** (caller/callee KL gate mismatch, probe-confirmed ValueError) | **HIGH** | confirmed (static + probe) |
| F3 | v12_16 uncertainty head has **no training loss anywhere in live code** — `compute_loss` exists in the lab module but has zero callers; head outputs are constant (p_hit=0.5, err=100px) forever; its params would receive zero grad (TPU Muon no-grad crash class) | **HIGH** | confirmed (static + probe) |
| F4 | **Optimizer routing bypass**: new head params (`subpatch_offset_head.*`, `uncertainty_head.*`) match none of the P0.4 `head_adam` name tokens → 2D weights classified **muon** (probe: 5/12 new-head params) — reintroduces exactly what P0.4 fixed for the legacy head | **HIGH** | confirmed (probe) |
| F5 | `subpatch_gate_mode` / `subpatch_gate_topk` are **dead knobs** — defined on `ExecutionerConfig` and accepted by the loss, but no live construction site ever passes them (always `"none"`) | **HIGH** | confirmed (static) |
| F6 | v12_17 shaper **silently bypassed on all stage-1 presets** (early return before the shaper block) — probe-confirmed; flag docs do not warn | MEDIUM | confirmed (probe) |
| F7 | v12_17 reward-scale interactions with **live driver defaults**: (a) `chained_batch_frac` default 0.25 mixes shaper-scale and legacy-chain-scale rewards 50/50 on chained rows; (b) `use_gui_g2_reward` default True is silently discarded when the shaper is on globally | MEDIUM | confirmed (static) |
| F8 | `subpatch_offset_uncertainty=1` adds a `log_sigma` output that is **computed then discarded**; no Gaussian NLL loss is wired anywhere live | MEDIUM | confirmed (static + probe) |
| F9–F19 | Lower-severity items: unused imports, cross-patch name coupling, import-time hard dependency on `v12_lab/`, config-precedence footguns, silent feature degradation, clamp semantics delta, NaN-row semantics delta, singleton state, warm-start key drop, duplicate `p_hit` concepts, redundant entropy compute | LOW | confirmed (static) |

**Bottom line:** the four patches are correctly wired *inside* their modules (legacy paths preserved, shapes consistent, fail-closed gates where present, heads compose cleanly in forward), but **none of them can be enabled from the actual training entry point**, and three of the four have wiring gaps that would produce silent no-ops, untrained heads, or wrong-optimizer training even if the flags were reachable. Do not launch a multi-flag run until F1–F5 are fixed.

---

## F1 (CRITICAL): flags unreachable from the live driver

The live entry point is `run_v6e_stage_a_v2_pipeline.py` → `stage_a/train_loop.py::_train_run` / `_make_fresh_v2_bundle`. Every config object is constructed with an **explicit field list**, and none of the lists include the v12 flags:

1. `stage_a/train_loop.py:315-333` — `ExecutionerConfig(...)` omits `use_subpatch_offset`, `subpatch_offset_hidden`, `subpatch_offset_uncertainty`, `subpatch_gate_mode`, `subpatch_gate_topk`, `use_uncertainty_cal`, `uncertainty_*` → v12_14/v12_16 heads always built disabled (defaults 0).
2. `stage_a/train_loop.py:659-687` — `StageAGrpoConfig(...)` omits `use_tiny_iou_shaper`, `tiny_iou_gate_to_tiny`, `tiny_iou_config`, `use_aepo_adv_norm`, `aepo_eps_pos/neg`, `aepo_dynamic_kl`, all `aepo_kl_*` → v12_17/v12_18 always OFF (defaults False). This is the **only** live `StageAGrpoConfig(` construction site (grep-verified; all others are tests).
3. `stage_a/train_loop.py:737-752` — `HardFocusGroundingLoss(...)` omits `subpatch_gate_mode`/`subpatch_gate_topk` → gated subpatch loss always `"none"`.

The driver config is a plain dict read via `cfg.get("grpo_...", default)`; there is no `**kwargs` pass-through, so **no driver config key can enable any of the four integrations**. They are currently exercisable only by direct Python construction (tests, lab scripts).

**Fix:** add the v12 keys to the three construction sites, e.g. `use_tiny_iou_shaper=bool(cfg.get("grpo_use_tiny_iou_shaper", False))`, `use_aepo_adv_norm=bool(cfg.get("grpo_use_aepo_adv_norm", False))`, `use_subpatch_offset=int(cfg.get("use_subpatch_offset", 0))` in the `ExecutionerConfig(...)` call, etc. Add a startup log line printing the effective v12 flag state so a run can never silently train with flags off.

---

## F2 (HIGH): v12_18 dynamic KL controller — unwired, and latently crashing

- `stage_a_grpo.py:70-84` defines `_v12_18_init_kl_controller(gcfg)`; **grep across the whole training tree finds zero call sites**. The module-level singleton `_v12_18_kl_controller` (line 67) therefore stays `None` forever.
- No `.update(observed_kl)` call exists anywhere; the comment at line 65 ("the training loop calls .update(observed_kl) after each optimization step") describes intent that was never applied. The patch script itself documents the missing wiring (`v12_lab/v12_18_integration_patch.py:94-95`).
- Consequence today: `aepo_dynamic_kl=True` silently falls back to fixed `beta_kl` (line 1065-1066 gate requires controller not None). Probe-confirmed: combined path runs with no error and no adaptation. All `aepo_target_kl/min_beta/max_beta/lr/deadband` config fields are dead knobs.
- **Latent crash (probe-confirmed):** the caller gates the reference log-probs on the *raw* config beta (`stage_a_grpo.py:1307`: `eff_beta_kl = 0.0 if (skip_kl or gcfg.beta_kl == 0.0) ...` → `ref_lp = None`), while the callee gates the KL block on the *controller's* beta (line 1065-1066, "FIX 2"). If the controller is ever initialized with `beta_kl=0.0` in config, the callee raises `ValueError("ref_log_probs must be provided when beta_kl > 0.0")` (line 1075) mid-training. Probe reproduced this exact ValueError.
- Additional latent issue: the controller is a **module-level singleton** — state persists across sequential runs in one process with no reset.

**Fix:** (a) call `_v12_18_init_kl_controller(gcfg)` once at training start in `train_loop.py`; (b) after each optimizer step, call `_v12_18_kl_controller.update(float(parts["grpo_kl"]))`; (c) make the caller's ref-log-prob gate consistent with the callee's effective beta (compute effective beta in the caller, or always build `ref_lp` when `aepo_dynamic_kl` is on); (d) fail fast at startup if `aepo_dynamic_kl=True` but the controller is None, instead of silently falling back.

---

## F3 (HIGH): v12_16 uncertainty head is never trained

- The head is constructed (`train_executioner.py:714-733`) and forward-computed (`train_executioner.py:768-778`, outputs `p_hit`, `p_hit_logit`, `log_expected_err`, `uncertainty_features`).
- `UncertaintyCalibrationHead.compute_loss` exists in the lab module (`uncertainty_head.py:483`) but **grep across all live (non-lab, non-test) code finds zero callers** of `compute_loss`, and no other loss term references `p_hit_logit`/`log_expected_err` anywhere in `training/`.
- Probe-confirmed consequence: with `use_uncertainty_cal=1`, outputs are **constant** — `p_hit = [0.5, 0.5, 0.5]`, `log_expected_err = [4.615, ...]` (= log1p(100), the zero-init bias) — for every input, forever. The head is dead weight that reports uninformative constants.
- Secondary risk: if enabled via direct construction, its params sit in the optimizer with **zero gradients** — the exact condition the `freeze_stage_b_heads` logic was added to avoid ("100% of registered optimizer params receive gradients on step 1 (fixes tpu_muon crash!)", `train_executioner.py:1480`).
- Note: `uncertainty_zero_grad_isolation=1` (default) detaches inputs, so even after a loss is wired, gradients will not flow into the backbone — intended for an aux head, but it means the head can only learn from its own loss.

**Fix:** wire `uncertainty_head.compute_loss(out, hit_target, err_target)` into the training loop (hit target from pointer argmax vs GT patch; err target from decoded coordinate distance in px), add its weight to the config, and add a startup assertion that every registered param receives grad on step 1.

---

## F4 (HIGH): optimizer routing bypass for both new heads (P0.4 regression)

`_classify_v2_param_kind` (`train_executioner.py:1440-1456`) routes params to `head_adam` (AdamW) only when the lowercased name contains one of `("subpatch_mlp", "present_head", "simcc_head", "off_head")`. The new heads are named `...subpatch_offset_head...` and `...uncertainty_head...` — **none of these tokens match** ("subpatch_offset_head" does not contain "subpatch_mlp" or "off_head"). Their 2D weight matrices therefore fall through to `param.ndim == 2 and min(shape) >= 2` → **"muon"**.

Probe-confirmed on a live `ExecutionerActionHeads` build with both flags on: **5/12 new-head params classified muon** (the fc1/fc2/query_proj weight matrices); the rest are 1D/norm → no_decay. Muon on small output-head MLPs is exactly what the P0.4 fix removed for `subpatch_mlp`; the new heads silently reintroduce it (wrong optimizer family, and Muon's weight-decay/LR handling differs from the head_adam group).

**Fix:** extend the token tuple with `"subpatch_offset_head"` and `"uncertainty_head"` (or better: classify by module identity, not name substring). Add a unit test asserting every output-head param classifies as `head_adam`/`no_decay`, never `muon`.

---

## F5 (HIGH): `subpatch_gate_mode` is a dead knob

`ExecutionerConfig.subpatch_gate_mode` (`train_executioner.py:217`) and the matching `HardFocusGroundingLoss.__init__` / `compute_per_sample_grounding_loss` parameters (`optim_and_losses.py:555, 874`) exist, and the gated path itself is correctly implemented (probe: gate shapes [B], `gated_smooth_l1` per-sample [B] matches the legacy `per_sub` shape, all-miss → exactly 0.0, unknown mode raises ValueError). But **no live construction site passes the parameter** — the only live `HardFocusGroundingLoss(` call (`stage_a/train_loop.py:737`) omits it, so it is always `"none"`. Setting `subpatch_gate_mode="topk"` in any config does nothing, silently.

**Fix:** pass `subpatch_gate_mode=str(cfg.get("subpatch_gate_mode", "none"))` and `subpatch_gate_topk=int(cfg.get("subpatch_gate_topk", 3))` at the `train_loop.py:737` construction site (F1 fix list).

---

## F6 (MEDIUM): v12_17 silently bypassed on stage-1 presets

In `compute_grpo_rewards`, the `if is_s1:` branch (`stage_a_grpo.py:738`) **returns early** (line ~748) before the v12_17 shaper block (line 776). Probe-confirmed: with `use_tiny_iou_shaper=True`, stage-1 preset rewards are bit-identical to legacy (`torch.allclose` True), while stage2 rewards differ. The code comment says "replace the stage-2/3 r_hit + r_dist", but the config field doc (`stage_a_grpo.py:127-129`) does not warn that stage-1 presets are unaffected — a user enabling the flag for a stage-1-heavy run gets no effect and no warning.

**Fix:** document the stage restriction on the config field, and log a warning at startup if `use_tiny_iou_shaper=True` while stage-1 buckets are present.

---

## F7 (MEDIUM): v12_17 reward-scale interactions with live driver defaults

Two interactions matter because the driver defaults make them the common case, not edge cases:

1. **Chained-reward scale mixing.** The caller blends chained rollout rewards into `eff_rewards` at `stage_a_grpo.py:1379`: `eff_rewards * (1 - 0.5*chain_mask) + cr[key] * (0.5*chain_mask)`. `cr[key]` comes from `compute_chained_rollout_rewards_tensor` (legacy scale: binary e2e hit + 0.25·exp dist), while v12_17 produces shaper-scale rewards (weighted sum of inside/gauss/l2/diou/lifeline terms, max ≈ 1.5). The driver default is `grpo_chained_frac=0.25` (`train_loop.py:661`), so with v12_17 on, ~25% of rows mix two different reward scales 50/50 *within the same group*. Group normalization (legacy or v12_18) then computes advantages over mixed-scale rewards, distorting relative advantages. The shaper's scale-invariance evidence (SNR 1.003) was measured for the shaper alone, not for shaper+chained blends.
2. **GUI-G2 reward silently discarded.** Driver default `grpo_use_gui_g2=True` (`train_loop.py:668`). With `use_tiny_iou_shaper=True` and `tiny_iou_gate_to_tiny=False` (default), line 797 sets `reward = r_tiny_shaper` — the GUI-G2 reward computed at line ~770 is thrown away with no warning. With the gate on, the blend is by `is_tiny` only, so GUI-G2 survives only on non-tiny rows.

**Fix:** when `use_tiny_iou_shaper=True`, either (a) force `chained_batch_frac=0` with a logged warning, or (b) re-scale the chained term into shaper units before blending; and require an explicit acknowledgement (separate flag or warning) when the shaper overrides `use_gui_g2_reward`.

---

## F8 (MEDIUM): `subpatch_offset_uncertainty` log_sigma computed then discarded

With `subpatch_offset_uncertainty=1`, `SubPatchOffsetHead` outputs a `log_sigma` pair, but the integration reads only `_out.offset` (`train_executioner.py:354, 538`); `log_sigma` appears nowhere else in live code (grep: only the config comment at line 216). `gated_gaussian_nll` (the matching loss) is imported in `optim_and_losses.py` but never used there or anywhere live. Enabling the flag adds params that receive no gradient and produce no output.

**Fix:** either wire the Gaussian NLL loss (gate + `gated_gaussian_nll`) into `HardFocusGroundingLoss` and expose `log_sigma` in the forward output dict, or remove/guard the flag with a startup warning.

---

## F9–F19 (LOW): smaller items

- **F9 Unused imports.** `train_executioner.py:65-72, 78-82` imports `make_hit_gate`, `gated_smooth_l1`, `gated_gaussian_nll`, `point_to_offset`, `offset_to_point`, `pointer_uncertainty_features`, `build_feature_vector` — each appears exactly once (the import line); only `SubPatchOffsetHead` and `UncertaintyCalibrationHead` are used. `optim_and_losses.py` imports `gated_gaussian_nll` unused. Lint noise (F401) and import-time coupling.
- **F10 Cross-patch name coupling.** The v12_18 import block (`stage_a_grpo.py:53-61`) reuses `_V12Path` and `_v12_sys`, which are defined only by the v12_17 block above it (lines 46-48). Removing or reordering the v12_17 block breaks v12_18 with a NameError at import time. Give each patch its own aliases (as `optim_and_losses.py` correctly does with `_v12_14_sys_ol` etc.).
- **F11 Import-time hard dependency on `v12_lab/`.** All three live modules `sys.path.insert(0, <lab dir>)` and import lab modules **unconditionally** — flags off still requires the lab directories to exist. Any cleanup of `v12_lab/` (cf. today's approved disk cleanup) breaks `import stage_a_grpo` / `import train_executioner` for everyone. Consider gated imports (only when the flag is on) or vendoring the modules into the package.
- **F12 Config-precedence footgun.** `aepo_config` (an `AEPOConfig` object) silently overrides all individual `aepo_*` fields when set (`aepo_config or AEPOConfig(...)`, line ~945); same pattern for `tiny_iou_config`. Undocumented precedence; a user setting both gets the object, not the fields.
- **F13 Silent feature degradation.** `use_aepo_adv_norm=True` **without** the legacy `use_aepo=True` silently disables the entropy-weighted pieces: `entropy_norm=None` → no neg-adv boost, and the entropy-widened `eps_neg` branch requires `use_aepo and policy_logits is not None` (line ~1022) → flat `eps_neg=0.30`. The "AEPO" method degrades to plain asymmetric clipping with no warning. Document the dependency or derive it from `use_aepo_adv_norm` alone.
- **F14 Clamp semantics delta.** Legacy surrogate uses a straight-through log-ratio clamp (gradient preserved beyond ±10 nats); `asymmetric_clip_surrogate` uses a hard `.clamp(-10, 10)` (gradient zeroed outside). For |log ratio| > 10 the new path loses the corrective gradient the legacy path kept. Rare in practice, but a real behavioral difference worth a comment.
- **F15 NaN-row semantics delta.** Legacy marks a row inactive if *any* reward is non-finite (`rew_finite_row`); the AEPO path sanitizes NaN/Inf to 0 and keeps the row active with distorted group stats. Only matters if rewards can go non-finite (the shaper outputs are finite by construction).
- **F16 Singleton state.** `_v12_18_kl_controller` is module-level; once wired (F2), sequential runs in one process inherit the previous run's beta unless reset.
- **F17 Warm-start key drop (latent).** `load_warm_start_bundle(..., strict_heads=False)` (`train_loop.py:346`) silently drops unmatched head keys; only `iz_` keys are guarded (raises). If v12_14 is enabled with a legacy warm start, `subpatch_mlp.*` checkpoint weights would be silently dropped and the new head left at zero-init — no guard equivalent to the InnerZoom one.
- **F18 Duplicate `p_hit` concepts.** `stage_a_grpo.py:180-260` `OfflineRefLogitTable.p_hit` (offline precomputed difficulty for pre-filtering) is unrelated to the v12_16 head's `out["p_hit"]`. Same name, different semantics; if anyone later wires the head's p_hit into the table builder before F3 is fixed, the pre-filter would be fed constant 0.5 values.
- **F19 Redundant entropy compute.** In the `use_aepo_adv_norm` path, policy entropy (log_softmax over [B, P] logits) is computed up to three times per call: once for `_ent_norm_for_adv` (line ~950), once for the entropy-widened `_eps_neg` (line ~1015), once for the legacy AEPO entropy bonus. Same values; pure waste.

---

## Positive Findings (verified correct)

1. **Legacy paths preserved.** Diffs vs `.bak` show the off-paths are untouched; cat5's bit-identical checks plus this review's diff reading agree.
2. **FIX 1 (double neg-adv boost) correctly handled** — legacy boost skipped when `use_aepo_adv_norm` is on (`stage_a_grpo.py:1010-1016`).
3. **Shapes consistent across all four integrations** — probe-verified: shaper reward [B, G], AEPO adv [B, G], gates [B], `gated_smooth_l1` per-sample [B] matching legacy `per_sub`, head outputs [B, 2]/[B].
4. **Heads compose cleanly in forward** — probe: `ExecutionerActionHeads` with both v12_14 and v12_16 on runs end-to-end; zero-init parity holds (`subpatch_xy` constant 0.5, i.e. exact patch center).
5. **Fail-closed gates where present** — `make_hit_gate` raises on unknown mode; `gated_smooth_l1` all-miss batch yields exactly 0.0 (no NaN); KL block raises on missing/non-finite ref log-probs; `DynamicKLController` rejects invalid bounds and skips NaN/Inf observations.
6. **No import cycle** between `stage_a_grpo.py` and `train_executioner.py` (one-directional import); all three live modules import cleanly together (probe).
7. **v12_17 ↔ v12_18 synergy is sound in principle**: the shaper's always-on lifeline term guarantees non-zero group variance whenever predictions differ, so v12_18's scale-aware degenerate masking will discard far fewer groups — the two patches address complementary failure modes (zero-signal groups vs degenerate-group handling).
8. **AEPO degenerate detection is a strict improvement** over legacy exact-zero detection (scale-aware tolerance catches constant rewards at any magnitude).

---

## Recommended Fix Order

1. **F1** — add the v12 keys to the three construction sites in `stage_a/train_loop.py` (+ startup log of effective flag state). Without this, nothing else matters: the flags cannot be turned on.
2. **F4** — extend `_classify_v2_param_kind` tokens (or switch to module-identity classification) + regression test.
3. **F2** — wire KL controller init/update in the training loop; align caller/callee beta gates; fail fast on `aepo_dynamic_kl=True` with no controller.
4. **F3** — wire `uncertainty_head.compute_loss` into the loop + step-1 grad assertion.
5. **F5** — pass `subpatch_gate_mode/topk` at the loss construction site.
6. **F6/F7/F8** — documentation, warnings, and scale-mixing guards for the reward-path interactions.
7. **F9–F19** — lint cleanup, import decoupling, config docs.

---

## Appendix: Probe Transcript (CPU, in-memory, `PYTHONDONTWRITEBYTECODE=1`)

- `import train_executioner, optim_and_losses, stage_a_grpo` — OK together.
- `compute_grpo_rewards(use_tiny_iou_shaper=True)`: stage2 reward differs from legacy; **stage1_m1008 reward bit-identical to legacy** (bypass confirmed).
- `compute_grpo_loss(use_aepo=True, use_aepo_adv_norm=True, aepo_dynamic_kl=True)` with controller None — runs, finite grads, **no KL adaptation** (silent fallback confirmed).
- Same call with a live controller (beta=0.1) + `beta_kl=0.0` + `ref_log_probs=None` — **ValueError: "ref_log_probs must be provided when beta_kl > 0.0"** (latent crash confirmed).
- `ExecutionerActionHeads(ExecutionerConfig(use_subpatch_offset=1, use_uncertainty_cal=1))` forward — OK; `subpatch_xy` constant 0.5; `p_hit` constant 0.5; `log_expected_err` constant 4.6151 (= log1p(100)).
- `_classify_v2_param_kind` on new-head params — **5/12 classified "muon"** (routing bypass confirmed).
- `make_hit_gate` modes soft/hard/topk — [B] gates OK; `gated_smooth_l1` — per-sample [B], scalar () OK.
- `ast.parse` clean on all 8 reviewed files (3 live + driver + 4 lab modules).

---

## Addendum (2026-12-23, later): F1-F5 implemented on branch `fix/v12-cross-integration-f1-f5`

cat2 implemented fixes F1-F5 per nekomata's tasking. Summary of the implementation:

- **F1**: `stage_a/train_loop.py` now wires all v12 flags from the driver config dict into
  `_make_fresh_v2_bundle` (new kwargs -> `ExecutionerConfig`), `StageAGrpoConfig`
  (`grpo_use_tiny_iou_shaper`, `grpo_use_aepo_adv_norm`, `grpo_aepo_dynamic_kl`, all `grpo_aepo_*`),
  and `HardFocusGroundingLoss` (`subpatch_gate_mode`/`subpatch_gate_topk`, also F5). A `[v12] effective flags:`
  startup log prints the effective flag state.
- **F2**: new `stage_a_grpo._v12_18_effective_beta_kl(gcfg)` helper (controller-aware); the caller
  ref-gates in `run_stage_a_grpo_step` and `train_loop` (offline-ref resolution + live-ref condition +
  `need_live_grpo_ref`) now use it; `_v12_18_init_kl_controller(grpo_cfg)` is called once at training
  start and `.update(mean observed grpo_kl)` once per optimizer step; `compute_grpo_loss` now raises
  ValueError (fail-closed) when `aepo_dynamic_kl=True` without a controller instead of silently
  falling back.
- **F3**: new `train_executioner.compute_uncertainty_aux_loss(pred, batch, grid_hw, image_hw, unc_head, weight)`
  builds hit/err targets (decoded coords recomputed via `decode_pointer_coords_norm1000` because
  `forward_k_packed_bundle` does not pass `grid_hw` to the head) and calls the head's `compute_loss`;
  wired into `_micro_step` before backward, gated on `use_uncertainty_cal` (new `ExecutionerConfig.uncertainty_loss_weight`,
  default 0.1). Fail-closed on missing pred/batch keys.
- **F4**: `_classify_v2_param_kind` tokens extended with `subpatch_offset_head` and `uncertainty_head`.
- **F5**: covered by the F1 `HardFocusGroundingLoss` wiring above.

Verification: before/after probe with all flags off is bit-identical (rewards, legacy loss paths,
param classification, head state_dict + forward checksums); new regression suite
`tests/test_v12_cross_integration_f1f5.py` (7 tests) passes; existing suites pass
(`test_v11_audit_regressions.py` 7, `test_stage_a_v2.py`+`test_stage_a_v2_wire.py` 21,
`test_stage_a_v5_rlvr.py` 18 passed + 1 pre-existing failure confirmed on baseline,
`test_stage_a_v6.py`+`test_v9_diet_and_stack.py` 19 passed + 1 skipped). Note: tests must be run
from the executioner root (e.g. `python -m pytest training/tests/...`) — some read
`training/...` relative paths. Remaining known issues F6-F19 are intentionally out of scope
for this branch.
