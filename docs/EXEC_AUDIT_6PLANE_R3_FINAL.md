# Executioner Round-3 Final 6-Plane Adversarial Gate Report (`EXEC_AUDIT_6PLANE_R3_FINAL`)

- **Audit Date:** 2026-12-25 (`[Stage 6/6]`, 3rd & final fresh-eyes adversarial gate after `#891`'s 16-file fix pass)
- **Role / Constraints:** Read-only verification gate on production code (`training/stage_a/`, `training/v12/`, `training/*.py`, `runtime/`, checkpoints untouched); 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10`), peak RSS `922.7 MiB` (`<= 12 GiB` cap), `stray_procs = 0`.
- **Executable Proof Suite:** [audit_6plane_r3_final.py](training/tests/audit_6plane_r3_final.py) (`7/7` comprehensive plane + E2E smoke + 5-mutant probes, `0` warnings)

---

## Executive Verdict: `NO-GO` (Blocked by `2 NEW P0` Launch Blockers + `4 NEW P1` Bugs)

`#891` genuinely closed **`12/12`** of Round-1's `P0` blockers, **`5/5`** of Round-2's `P0` blockers (`R2-P0-1`, `R2-P0-2`, `R2-P0-3`), **`5/5`** of Round-2's `P1` bugs (`R2-P1-1` through `R2-P1-5`), wired **`7/7` (`100%`)** of `training/v12/` modules live with `0` remaining `v12_lab` references, and kept the entire repo CPU pytest suite green (`255 passed, 3 skipped, 0 failed` pre-R3; `262 passed, 3 skipped, 0 failed` including `audit_6plane_r3_final.py`).

However, ruthless fresh-eyes execution across all 6 planes caught **`2 NEW P0` launch blockers**, **`4 NEW P1` high-impact bugs**, and **`4 P2` hygiene/latent issues** (including a critical export-crash regression introduced directly by `#891`'s `ModelEMA` fix):

1. **`R3-P0-1` (NEW `P0` Regression Introduced by `#891` - Guaranteed Eval Crash + Silent 50-Step GRPO Backbone Freeze):**
   - `#891`'s `R2-P2-1` edit in [run_v6e_stage_a_v2.py:173-175](training/run_v6e_stage_a_v2.py#L173-L175) made `ModelEMA` skip all `requires_grad=False` parameters.
   - `build_stage_a_v2_param_groups(..., freeze_stage_b_heads=True)` ([train_executioner.py:1654-1660](training/train_executioner.py#L1654-L1660), called at [train_loop.py:486](training/stage_a/train_loop.py#L486)) freezes all 10 Stage-B head tensors (`mouse_delta.{0,2}.{weight,bias}`, `hid_bitmask.{weight,bias}`, `type_slot.{weight,bias}`, `state_transition.{weight,bias}`).
   - Unlike `base` (`L1670-1671`, `L1904-1905`), which starts from full `build_stripped_cpu_state_dict(base)` before `.update(ema_tracker.get_state_dict("base"))`, [train_loop.py:1672-1676](training/stage_a/train_loop.py#L1672-L1676), [L1906-1910](training/stage_a/train_loop.py#L1906-L1910), and [L2076-2078](training/stage_a/train_loop.py#L2076-L2078) export `ema_tracker.get_state_dict("head", dtype=torch.float16)` directly WITHOUT merging onto `head.state_dict()`!
   - **Double failure proved live on CPU:**
     - (a) Every SFT run with `--ema-decay 0.995` (**both `[G4-1]` and `[H100-1]`**) exports an incomplete `action_heads.fp16.safetensors` missing all **10/28** Stage-B keys -> **`load_unified_action_heads()` ([train_executioner.py:2276](training/train_executioner.py#L2276), `strict=True`) IMMEDIATELY CRASHES** in `[EVAL-1A/B/C]` ([eval_stage_a.py:2006,2513](training/eval_stage_a.py#L2006)), `run_final_untouched_eval` ([eval_batched.py:1519](training/stage_a/eval_batched.py#L1519)), and C runtime ([runtime/action_heads.c:525-547](runtime/action_heads.c#L525-L547))!
     - (b) When `[G4-2]` GRPO warm-starts from SFT's checkpoint (`strict_heads=False`), those 10 missing keys populate `ws_rep["head_missing_keys"]` (`len == 10`) -> `resolve_warm_start_freeze_backbone_steps` ([train_loop.py:884](training/stage_a/train_loop.py#L884)) **falsely auto-enables `freeze_backbone_steps=50`**, silently freezing the entire 2B backbone during the first 50 GRPO steps!

2. **`R3-P0-2` (NEW `P0` Static-Shape Violation, H100 Large-Batch OOM & `batch_images % 4 != 0` Crash):**
   - `ThreadedMultiqueryPrefetcher._collate_packs` ([prefetch.py:1492-1499,1525-1535](training/stage_a/prefetch.py#L1492-L1535)) passes `max_text_tokens=self.max_text_tokens` (`32`) to normal `_decode_one`, **but omits `max_text_tokens` from BOTH `build_grouped_tile_routing_batch` (`L1492`) and `pack_tile_routing_siblings` (`L1141-1170`, `L1525`, which hardcodes `t_max = geom["max_text_tokens"] = 141`)!**
   - Because all 3 R2 training commands (`[G4-1]`, `[G4-2]`, `[H100-1]`) pass `--max-text-tokens 32` while `tile_routing_prob` defaults to `0.25` (`batch_images = 8 >= 4`), **25% of Stage-1 batches secretly emit `seq_len = 1152` (`T_q = 141`, `S_tree = 1575`) instead of `seq_len = 1043` (`T_q = 32`, `S_tree = 1139`)!**
   - **Proved live on CPU:**
     - On `H100 b=(16,32) ac=lm_every3` (explicitly recommended in [EXEC_70PLUS_SEARCH_R2.md:136,201](docs/EXEC_70PLUS_SEARCH_R2.md#L136)), HBM passes preflight at `60.10 GiB <= 72.0 GiB` (`T_q=32`), then spikes **`+15.62 GiB -> 75.72 GiB > 72.0 GiB` (OOM!)** on the first tile-routing batch!
     - On `G4 (8,16)` and `H100 (8,16)`, HBM spikes `+11.51 GiB` (`50.09 -> 61.60 GiB`); on `G4 (12,24)`, HBM spikes `+17.26 GiB` (`63.18 -> 80.44 GiB`); triggers a second `torch.compile(whole_lm, dynamic=False)` graph compilation at `S_tree=1575` and corrupts live FLOPs/MFU accounting!
     - For any `batch_images % 4 != 0` (e.g. `batch_images = 6`), the prefetcher worker **immediately crashes** with `RuntimeError: Sizes of tensors must match except in dimension 0. Expected size 1152 but got size 1043`!

**Gate Decision:** **BLOCK GPU launch (`NO-GO`) until the tiny Stage-6b patch (Section 6: `R3-P0-1`, `R3-P0-2`, `R3-P1-1..4`) is applied and re-verified.** Every core training/math/HBM/v12-wiring subsystem underneath is now clean, finite, and verified end-to-end on CPU.

---

## 1. Round-1 (`12/12 P0`) & Round-2 (`5/5 P0 + 5/5 P1 + 5/5 P2`) Independent Closure Ledger

| ID | Summary | R3 Independent Status | Primary-Source Verification & Evidence |
| :---: | :--- | :---: | :--- |
| **`R1 P0-1..12`** | All 12 Round-1 P0 blockers | **CLOSED (`12/12`)** | Re-verified live: `0` `v12_lab` refs, `7/7` `training/v12/` wired (`100%`), v2 leakage index (`2,528` sha256, `7,837` quad tuples), `prefetch.py` fovea anchor + `group_full_view_batches`, GRPO `skip_kl + aepo_dynamic_kl`, FP32 `ModelEMA`, `SubPatchOffsetHead` outside `rho1_mask`, `InnerZoom` `gamma_init=0.0`, 7 v12 flags in `head_config.json`, `top2_zoom` unproj + mask, 2-step `2x` geometry, `_erf_vec` Chebyshev, HBM gate all accelerators. |
| **`R2-P0-1`** | Broken `[G4-1]`, `[G4-2]`, `[H100-1]` launch commands | **CLOSED** | All 3 commands parse cleanly via `pipeline_cli.parse_pipeline_args` with `--init-from-subfolder ""`, `--grpo-aepo-eps-pos 0.20 --grpo-aepo-eps-neg 0.28`, explicit `--grpo-ref-logits-path`, and no dead `--stage train --save-preds`; inverted AEPO eps raises `ValueError` fail-closed. |
| **`R2-P0-2`** | Broken `[EVAL-1]` command & conflicting modes | **CLOSED** | `[EVAL-1A/B/C]` pass `--model-dir .../merged_lfm3_vl_2b` + `--heads-path .../action_heads.fp16.safetensors` with 1 exclusive mode each; combining modes raises `ValueError` in [eval_stage_a.py:2620-2633](training/eval_stage_a.py#L2620-L2633). (Follow-on Pass-3 distortion & missing `p_hit` -> `R3-P1-1`.) |
| **`R2-P0-3`** | `UncertaintyCalibrationHead` hard-neg poisoning & UW scale | **CLOSED** | [train_executioner.py:708-735](training/train_executioner.py#L708-L735): exact `0.0` loss & grad on 100% hard-negative (`present_target=0`) batches; exact `lb_scale` effective canvas dimensions (`eff_h=2194.29px` on `3840x1080` UW). |
| **`R2-P1-1`** | `synth_max_frac` clobbered & missing `pack_k` | **CLOSED** | [prefetch.py:101-127](training/stage_a/prefetch.py#L101-L127) applies `max_weight_ratio` before `synth_max_frac` (within-real & within-synth `<= 3.0`, combined synth share `<= synth_max_frac`); `train_loop.py` passes `pack_k=pack_k` at all 3/3 call sites (`L785, L996, L1005`). |
| **`R2-P1-2`** | Dead `--subpatch-offset-uncertainty 1` (`log_sigma`) | **CLOSED** | [train_executioner.py:889](training/train_executioner.py#L889) exposes `subpatch_log_sigma`; [optim_and_losses.py:859-878](training/optim_and_losses.py#L859-L878) wires `gated_gaussian_nll` (`sub_nll`) with non-zero finite grads on `fc2.weight[2:]` on hits and exact `0.0` on all-miss batches. |
| **`R2-P1-3`** | `H100 b=(16,32) ac=off` OOM trap & physics table drift | **CLOSED** | [hbm_preflight.py:143-192,299](training/stage_a/hbm_preflight.py#L143-L192) uses `lm_mult=26.25` (`use_sandwich_norm=True`), 11 full+sliding 4D layers, `aepo_dynamic_kl` live ref -> rejects `H100 b=(16,32) ac=off` (`76.27 > 72.0 GiB`, `ok=False`); Section 5.1 table matches live `hbm_preflight.py` & FLOPs (`124.28 / 62.43 TF`) to `0.00 GiB`. |
| **`R2-P1-4`** | GRPO sparse KD zero-leak & standalone KL frozen | **CLOSED** | [stage_a_grpo.py:1553-1565](training/stage_a_grpo.py#L1553-L1565) `-inf`-masks zero-support entries (`0.0` background mass); [stage_a_grpo.py:1654-1656](training/stage_a_grpo.py#L1654-L1656) calls `_kl_ctrl.update()` (`history` grows from `1 -> 5`). |
| **`R2-P1-5`** | 4/7 `training/v12/` unwired & warm-start auto-detect | **CLOSED (wiring) / PARTIAL (auto-detect)** | All `7/7` `training/v12/` modules imported & called live (`v12_config` in pipeline CLI + `train_loop`, `data_filter` in `data_ingest`, `complexity_synth` in `pro_ui_synth`, `top2_zoom` in `eval_stage_a`). Follow-on gaps: `R3-P1-1` (`eval_stage_a` Pass-3 + `p_hit`), `R3-P1-2` (warm-start dim sync when CLI sets `=1`), `R3-P1-4` (`--v12-data-filter` reload bypass). |
| **`R2-P2-1`** | `ModelEMA` tied `embed_tokens`/`lm_head` double-clone | **CAUSED `R3-P0-1`** | Deduplicates tied weights by `data_ptr()` and skips frozen params, saving `+1.95 GiB`, **but broke `train_loop.py` head export (`R3-P0-1`)!** |
| **`R2-P2-2`** | `data_filter` PascalCase+year drops & point-only OOB | **CLOSED** | Keeps `PowerPoint2024`, `VisualStudio2022`, `SublimeText4`; clamps point-only OOB boxes to `[0, 1000]`. |
| **`R2-P2-3`** | `--save-preds` Pro 3-stage & GroundCascade schema | **CLOSED** | Verified all 6 forensic keys (`split`, `center_err_norm1000`, `area_px2`, `is_ultrawide`, `coord_mode`, `used_three_stage`) + NaN sanitization across all eval modes. |
| **`R2-P2-4`** | R2 Section 4 arithmetic & Blueprint A4 stale latency | **CLOSED** | R2 Step 4A updated to `69.0 - 76.0%`; Blueprint A4 updated to realistic cold 4K analytical estimate + `<= 16 ms` `M=32` streaming ticks. |
| **`R2-P2-5`** | Stale `merge_report.json` on final checkpoint | **PARTIAL -> `R3-P1-3`** | Writes `chosen_ckpt="final"` at top-level of `merge_report.json` instead of `mr_doc["meta"]`, leaving `mr_doc["meta"]["chosen_ckpt"] == "pre_eval_final"` stale! |

---

## 2. NEW Round-3 Bugs & Regressions Ledger (`2 P0` / `4 P1` / `4 P2`)

### P0 Launch Blockers (Must Fix Before Any GPU Run)

1. **`R3-P0-1` ([run_v6e_stage_a_v2.py:173-175](training/run_v6e_stage_a_v2.py#L173-L175) + [train_loop.py:1672-1676,1906-1910,2076-2078](training/stage_a/train_loop.py#L1672-L1676) + [train_executioner.py:2276](training/train_executioner.py#L2276)): EMA SFT Export Drops All 10 Frozen Stage-B Head Keys -> Guaranteed Eval Crash + False 50-Step GRPO Backbone Freeze**
   - **Root Cause:** `build_stage_a_v2_param_groups(..., freeze_stage_b_heads=True)` sets `requires_grad=False` on `mouse_delta`, `hid_bitmask`, `type_slot`, `state_transition` (`10` tensors). `#891`'s `ModelEMA` skips `not p.requires_grad` parameters, so `ema_tracker.get_state_dict("head", dtype=torch.float16)` contains only `18/28` tensors. Unlike `base` (which starts from `build_stripped_cpu_state_dict(base)` and `.update()`s EMA keys), `train_loop.py` exports `ema_tracker.get_state_dict("head")` directly at all 3 head snapshot/export sites (`best_head_cpu`, `pre_head_sd`, `save_head_ckpt_path`).
   - **Verified Impact:**
     - `load_unified_action_heads()` (`strict=True`) crashes immediately on `[EVAL-1A/B/C]`, `run_final_untouched_eval`, and `runtime/action_heads.c` with `RuntimeError: Missing key(s) in state_dict: "mouse_delta.0.weight", ...`.
     - `load_warm_start_bundle(..., strict_heads=False)` reports `len(head_missing_keys) == 10`, causing `resolve_warm_start_freeze_backbone_steps` to falsely auto-enable `freeze_backbone_steps=50` on `[G4-2]` GRPO warm-start!
   - **Repro:** `audit_6plane_r3_final.py::test_r3_plane3_selection_export_lora_cli_and_r3_p0_1_p1_2_p1_3`.

2. **`R3-P0-2` ([prefetch.py:1141-1170,1492-1499,1525-1535](training/stage_a/prefetch.py#L1492-L1535)): Tile-Routing Prefetcher Ignores `max_text_tokens=32` -> `S_tree=1575` Leak, H100 Large-Batch OOM & `batch_images % 4 != 0` Crash**
   - **Root Cause:** `_collate_packs` omits `max_text_tokens=self.max_text_tokens` when calling `build_grouped_tile_routing_batch`, and `pack_tile_routing_siblings` does not accept `max_text_tokens` (hardcoding `t_max = int(geom["max_text_tokens"]) = 141`).
   - **Verified Impact:** On ~25% of Stage-1 micro-steps (`tile_routing_prob=0.25` default on `[G4-1]`, `[G4-2]`, `[H100-1]`), `input_ids` jumps from `seq_len=1043` (`T_q=32`, `S_tree=1139`) to **`seq_len=1152` (`T_q=141`, `S_tree=1575`)**:
     - `H100 b=(16,32) ac=lm_every3` spikes from `60.10 GiB (ok=True)` to **`75.72 GiB > 72.0 GiB (ok=False -> OOM!)`** (`+15.62 GiB`).
     - `G4 (8,16)` / `H100 (8,16)` spike `+11.51 GiB` (`50.09 -> 61.60 GiB`); `G4 (12,24)` spikes `+17.26 GiB` (`63.18 -> 80.44 GiB`); `torch.compile(whole_lm, dynamic=False)` compiles a second full graph at `S_tree=1575` and corrupts MFU accounting.
     - `batch_images=6` (any `batch_images % 4 != 0`) immediately crashes with `RuntimeError: Sizes of tensors must match except in dimension 0. Expected size 1152 but got size 1043`.
   - **Repro:** `audit_6plane_r3_final.py::test_r3_plane1_v12_wiring_leakage_synth_prefetch_and_r3_p0_2_p1_4` & `test_r3_plane5_hbm_preflight_launch_commands_and_tile_routing_spike`.

### P1 High-Impact Bugs

3. **`R3-P1-1` ([eval_stage_a.py:610-635,678-696,2125-2142,3028-3043](training/eval_stage_a.py#L678-L696)): `[EVAL-1A]` `--v12-top2-zoom` Pass-3 Anisotropic `42.2%` Aspect Distortion, Unwired `p_hit`, & UW NaN Crash**
   - `eval_stage_a.py:3032` passes `s2_fn` (`512x416`, anisotropic `image_to_static_tensor`) as `stage2_fine_predict_fn` to `predict_v12_top2_zoom_zero_gt`. Default Pass-3 `448x256` (`1.75:1`) is stretched `1.143x` x by `1.625x` y (**`42.19%` aspect distortion**, `0.857` horizontal tokens instead of `2x M=448` `1.50` tokens), and `--v12-pass3-crop-w 672 --v12-pass3-crop-h 384` is **horizontally downsampled `0.762x` (`672 -> 512`)**!
   - `build_real_two_stage_predict_fns` (`L2125-2142`) never exports `"p_hit"` or `"log_expected_err"` in `out_dict`, leaving `predict_v12_top2_zoom_zero_gt:637` (`raw_s1.get("p_hit")`) permanently `None` (disconnecting `UncertaintyCalibrationHead` from live Top-2/Pass-3 gating).
   - If both UW 2-pane calls return `NaN` `present_logit`/`ptr_peak_conf`, `if sc > best_pane_score:` stays `False` and `assert best_pane_tuple is not None` (`L622`) crashes with `AssertionError`.
   - **Repro:** `audit_6plane_r3_final.py::test_r3_plane4_eval_parity_top2_zoom_clamp_and_r3_p1_1`.

4. **`R3-P1-2` ([train_loop.py:338-349](training/stage_a/train_loop.py#L338-L349)): Warm-Start Auto-Detect Skips `v12` Head Dimension Sync When CLI Flag Is Already `1`**
   - Unlike `innerzoom_enabled` (`L332-337`), `use_subpatch_offset` and `use_uncertainty_cal` guard dimension syncing behind `and eff_use_subpatch <= 0` / `and eff_use_unc_cal <= 0`. Passing `--use-subpatch-offset 1` (with default `--subpatch-offset-uncertainty 0`) or `--use-uncertainty-cal 1` (hidden/query dims not exposed on CLI) against a warm-start checkpoint with `subpatch_offset_uncertainty=1` or non-default dims causes `load_warm_start_bundle` to silently shape-skip trained weights (`head_shape_skipped_keys` includes `pointer.subpatch_offset_head.fc2.weight`).
   - **Repro:** `audit_6plane_r3_final.py::test_r3_plane3_selection_export_lora_cli_and_r3_p0_1_p1_2_p1_3`.

5. **`R3-P1-3` ([train_loop.py:2010-2035](training/stage_a/train_loop.py#L2010-L2035) vs [export.py:341](training/stage_a/export.py#L341)): `merge_report.json["meta"]["chosen_ckpt"]` Remains Stale `"pre_eval_final"`**
   - `_export_from_cpu_dicts` puts `chosen_ckpt`, `best_opt`, `best_micro_val_sel_score`, `best_micro_val_bal_s2` under `report["meta"]`. When `final_sel_score >= best_score`, `train_loop.py:2014-2020` mutates top-level keys of `mr_doc` only, leaving `mr_doc["meta"]["chosen_ckpt"] == "pre_eval_final"` and omitting `mr_doc["meta"]["final_micro_val_sel_score"]`.
   - **Repro:** `audit_6plane_r3_final.py::test_r3_plane3_selection_export_lora_cli_and_r3_p0_1_p1_2_p1_3`.

6. **`R3-P1-4` ([data_ingest.py:1825-1845](training/stage_a/data_ingest.py#L1825-L1845) + [v12/data_filter.py:447-455](training/v12/data_filter.py#L447-L455)): `--v12-data-filter` Silently Skipped on Cache Reload & `_screenshot_key` Ignores `image_sha256`**
   - `build_time_budgeted_v2_cache` returns early when `cache_path.is_file()` without checking `apply_v12_data_filter` or `stats.get("v12_filter_report")`, making `--v12-data-filter` in `[G4-1]`/`[H100-1]` a silent no-op on any pre-existing unfiltered cache file.
   - `_screenshot_key()` checks `("filename", "image_path", "url")` and `extra["screenshot_id"]`, omitting `image_sha256`: duplicate conflicting boxes sharing `image_sha256` with `filename=""` fall back to `__unique_idx_{idx}` (`0` dropped instead of `2`).
   - **Repro:** `audit_6plane_r3_final.py::test_r3_plane1_v12_wiring_leakage_synth_prefetch_and_r3_p0_2_p1_4`.

### P2 Medium / Latent / Hygiene Findings

7. **`R3-P2-1` ([train_executioner.py:412-435](training/train_executioner.py#L412-L435) + [train_loop.py:210-250](training/stage_a/train_loop.py#L210-L250)):** Latent `copy.deepcopy` hook-closure footgun in `_MidLayerCaptureContext`: deep-copying a model AFTER any forward pass copies `_iz_persistent_capture` into a new dict while Python keeps `_hook`'s closure bound to the original model's `state_slot`, raising `KeyError: 10` on the cloned model's forward (caught live by our E2E smoke test; avoided at fresh `train_loop.py:471` startup only because `build_stationary_grpo_ref` runs pre-forward).
8. **`R3-P2-2` ([train_executioner.py:820](training/train_executioner.py#L820)):** `ExecutionerActionHeads.__init__` fallback `getattr(cfg, "innerzoom_gamma_init", 0.05)` still defaults to `0.05` instead of `0.0` (harmless for `ExecutionerConfig` which defines `0.0`).
9. **`R3-P2-3` ([data_ingest.py:2345](training/stage_a/data_ingest.py#L2345) + [eval_stage_a.py:629-635](training/eval_stage_a.py#L629-L635)):** `stats["unique_images"]` / `stats["ram_jpeg_mb"]` reflect pre-filter `img_bytes_by_sha` counts; `predict_v12_top2_zoom_zero_gt` `hm is None` fallback uses full-screen `x1_orig, y1_orig` instead of pane-local `xy_active` when `pane_box is not None`.
10. **`R3-P2-4` (Unverified Offline Claims):** External 2026 arXiv/HF/ModelScope benchmark claims and `flowz13` `8060S` analytical latencies (`M=448`, `M=1008`, `4B`, `8B`) in `EXEC_70PLUS_SEARCH_R2.md` remain **unverified** in this offline CPU gate.

---

## 3. Verified Launch-Command Table (`docs/EXEC_70PLUS_SEARCH_R2.md`)

| Command | CLI Parse & Validation | `hbm_preflight.py` (`T_q=32`) | Actual Runtime Risk Under Current Tree | Launch Verdict |
| :--- | :---: | :---: | :--- | :---: |
| **`[G4-1]` SFT (`96G G4`, `b=(8,16) ac=off`, FP32 GPU EMA)** | **PASS** | **`50.09 / 86.4 GiB` (`ok=True`)** | **`R3-P0-1`** exports broken `action_heads.fp16.safetensors` missing 10 Stage-B keys (crashes eval + freezes GRPO); **`R3-P0-2`** spikes `61.60 GiB` + recompiles on 25% tile batches; **`R3-P1-4`** skips `--v12-data-filter` on reload | **NO-GO** (fix `R3-P0-1`, `R3-P0-2`) |
| **`[G4-2]` GRPO (`96G G4`, `b=(8,16) ac=off`, EMA=off, offline ref)** | **PASS** | **`43.92 / 86.4 GiB` (`ok=True`)** | **`R3-P0-1`** from `[G4-1]` export falsely triggers `freeze_backbone_steps=50`; **`R3-P0-2`** spikes `55.42 GiB` + recompiles on 25% tile batches | **NO-GO** (fix `R3-P0-1`, `R3-P0-2`) |
| **`[H100-1]` SFT (`80G H100`, `b=(8,16) ac=off`, FP32 GPU EMA)** | **PASS** | **`50.09 / 72.0 GiB` (`ok=True`)** | Same **`R3-P0-1`** broken EMA head export + **`R3-P0-2`** `61.60 GiB` spike + **`R3-P1-4`** reload bypass | **NO-GO** (fix `R3-P0-1`, `R3-P0-2`) |
| **`H100` Large-Batch Note (`b=(16,32) ac=lm_every3`)** | **PASS** | **`60.10 / 72.0 GiB` (`ok=True`)** | **`R3-P0-2`** tile-routing `T_q=141` leak spikes **`75.72 GiB > 72.0 GiB` -> OOM!** | **NO-GO (OOM!)** (fix `R3-P0-2`) |
| **`H100` Unsafe (`b=(16,32) ac=off`)** | **PASS** | **`76.27 / 72.0 GiB` (`ok=False`)** | Correctly **REJECTED FAIL-CLOSED** by `hbm_preflight.py` | **CORRECTLY BLOCKED** |
| **`[EVAL-1A]` `--v12-top2-zoom` (`UW 2-pane + Top-2 + Pass-3`)** | **PASS** | N/A (eval) | Crashes loading `[G4-1]`/`[H100-1]` (`R3-P0-1`); **`R3-P1-1`** stretches Pass-3 `448x256 -> 512x416` (`42.2%` AR distortion) & leaves `p_hit=None` | **NO-GO** (fix `R3-P0-1`, `R3-P1-1`) |
| **`[EVAL-1B]` `--three-stage`** | **PASS** | N/A (eval) | Crashes loading `[G4-1]`/`[H100-1]` (`R3-P0-1`); clean on valid non-EMA/GRPO bundles | **BLOCKED BY `R3-P0-1`** |
| **`[EVAL-1C]` `--ground-cascade`** | **PASS** | N/A (eval) | Crashes loading `[G4-1]`/`[H100-1]` (`R3-P0-1`); clean on valid non-EMA/GRPO bundles | **BLOCKED BY `R3-P0-1`** |

---

## 4. Fresh End-to-End CPU Smoke & Adversarial Mutant Proof (`Plane 6`)

Executed live in [audit_6plane_r3_final.py](training/tests/audit_6plane_r3_final.py):
- **Mini E2E SFT + GRPO + Export + Eval Dry-Run:** Tiny 20-layer mock LFM3-VL (`ShortConv(k=7)` + `full_attention` + `sliding_attention` + tied `embed_tokens`/`lm_head`) + `ExecutionerActionHeads` (`InnerZoom`, `SubPatchOffsetHead(uncertainty=1)`, `UncertaintyCalibrationHead`, `present_head`) + `SimCCAuxHead` + `MuonAdamWHybrid` + `ModelEMA(fp32)`:
  - **3 SFT opt steps (`shared_visual_prefix=True`, `SubPatchGateSchedule soft->topk`, Teacher KD, Uncertainty aux):** `0` NaNs, all losses & grads finite, verified non-zero grads on **7/7** v12 head groups (`subpatch_fc1`, `subpatch_fc2_xy`, `subpatch_fc2_sigma`, `uncertainty`, `iz_gamma`, `iz_alpha`, `iz_fuse`), `ema.updates == 3`.
  - **3 GRPO opt steps (`AEPO + TinyIoU + GUI-G2 + ppo_epochs=2 + 1 skip_kl=True step + DynamicKLController`):** `0` NaNs, all losses & grads finite, `DynamicKLController` stepped strictly on the `2` non-skipped steps (`len(history) == 3`).
  - **Export + Reload + Eval:** Merging `ema.get_state_dict("head")` onto full `head.state_dict()` passes strict `load_unified_action_heads` with `reload_parity.max_abs_diff == 0.0` (proving the exact 3-line fix for `R3-P0-1`), and `predict_v12_top2_zoom_zero_gt` runs cleanly across FHD (`1920x1080`), 4K (`3840x2160`), and 32:9 UW (`3840x1080`).
- **5 Fresh Adversarial Mutants & Null-Sanity Checks (`5/5` caught):**
  1. Null-sanity: random logits `CE = 5.336` vs `log(208) = 5.338`; shuffled GT boxes drop hit rate `1.00 -> 0.00`.
  2. Detached `subpatch_log_sigma`: drives `fc2.weight.grad[2:] == 0.0`, caught by `sub_nll` grad check.
  3. Zero-support sparse KD without `-inf` mask: leaks `3.93%` probability mass at `tau=2.0`, caught by `== 0.0` check.
  4. Missing Stage-B keys in head export: caught by strict `load_state_dict` (`RuntimeError`).
  5. Tile-routing `T_q=141` (`seq_len=1152`) leak vs `T_q=32` (`1043`): caught by static-shape check.

---

## 5. Executed Verification Checks & Live Physics Telemetry

| Command | Result | Elapsed / Throughput | Peak RSS |
| :--- | :--- | :--- | ---: |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/python training/tests/audit_6plane_r3_final.py` | **PASS `7/7` (`0` warnings)** | `3.62s` (`1.93 probes/s`) | `442.2 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r3_final.py -v --tb=short` | **PASS `7 passed` (`0` warnings)** | `25.85s` (`0.27 probes/s`) | `<= 450 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r1.py training/tests/audit_6plane_r2.py -q --tb=short` | **PASS `43 passed` (`1` legacy warning)** | `44.88s` (`0.96 probes/s`) | `<= 450 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/ -q -rs --tb=short` *(pre-R3 auto-discovered)* | **PASS `255 passed, 3 skipped, 0 failed` (`2` legacy warnings)** | `89.18s` (`91.85s` wrapper; `2.86 tests/s`) | `922.7 MiB` |
| Stray process & read-only production check (`ps` + `find`) | **`stray_procs = 0`, `0` production files edited** | instant | - |

- **3 skipped auto-discovered tests:** `test_prune_and_distill.py:257` (no local `stage_a_v5` ckpt), `test_v11_adversarial_gfx1151.py:196` (requires GPU), `test_v9_diet_and_stack.py:339` (no local `stage_a_v8` ckpt).

---

## 6. Minimal Stage-6b Patch Checklist to Unlock `GO` (`~40 LoC` Total)

1. **Fix `R3-P0-1` ([train_loop.py:1672-1676,1906-1910,2076-2078](training/stage_a/train_loop.py#L1672-L1676)):** Build `head` (and `simcc_head`) export dicts by starting from `{k: v.detach().cpu().to(torch.float16).clone() for k, v in head.state_dict().items()}` and overlaying `.update(ema_tracker.get_state_dict("head", dtype=torch.float16))` (exact same pattern already used for `base`).
2. **Fix `R3-P0-2` ([prefetch.py:1141-1170,1492-1499,1525-1535](training/stage_a/prefetch.py#L1492-L1535)):** Add `max_text_tokens: int | None = None` to `pack_tile_routing_siblings`, and pass `max_text_tokens=self.max_text_tokens` to BOTH `build_grouped_tile_routing_batch` and `pack_tile_routing_siblings`.
3. **Fix `R3-P1-1` ([eval_stage_a.py:610-635,678-696,2125-2142,3028-3043](training/eval_stage_a.py#L678-L696)):** Route Pass-3 `448x256`/`672x384` crops through an aspect-preserving `2x` predictor (`896x512 M=448` or letterboxed `s1_fn` `1344x768 M=1008`, NOT anisotropic `512x416` `s2_fn`), export `"p_hit"` & `"log_expected_err"` in `build_real_two_stage_predict_fns`, and guard `math.isfinite(sc)` in the UW 2-pane loop.
4. **Fix `R3-P1-2` ([train_loop.py:338-349](training/stage_a/train_loop.py#L338-L349)):** Remove `and eff_use_subpatch <= 0` / `and eff_use_unc_cal <= 0` so warm-start `head_config.json` always syncs `subpatch_offset_hidden`, `subpatch_offset_uncertainty`, and `uncertainty_*` dims (matching `innerzoom_enabled`).
5. **Fix `R3-P1-3` ([train_loop.py:2010-2035](training/stage_a/train_loop.py#L2010-L2035)):** Update `mr_doc.setdefault("meta", {})` (not just top-level `mr_doc`) with `chosen_ckpt="final"` and final scores.
6. **Fix `R3-P1-4` ([data_ingest.py:1825-1845](training/stage_a/data_ingest.py#L1825-L1845) + [v12/data_filter.py:447-455](training/v12/data_filter.py#L447-L455)):** Add `"image_sha256"` to `_screenshot_key()` fallback order, and fail-closed or filter packs when `apply_v12_data_filter=True` reloads a cache with `stats.get("v12_filter_report") is None`.
7. *(Optional P2)* Strip `_iz_persistent_capture` + hooks in `build_stationary_grpo_ref` (`R3-P2-1`) and change `train_executioner.py:820` fallback `0.05 -> 0.0` (`R3-P2-2`).
