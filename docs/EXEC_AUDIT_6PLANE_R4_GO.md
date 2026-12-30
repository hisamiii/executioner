# Executioner Round-4 Final 6-Plane Adversarial Gate Report (`EXEC_AUDIT_6PLANE_R4_GO`)

- **Audit Date:** 2026-12-25 (`[Stage 8/8]`, fresh-eyes final adversarial gate after `#900` closed `2/2` R3 P0 + `4/4` R3 P1 + `3/3` code P2)
- **Role / Constraints:** Read-only verification gate on production code (`training/stage_a/`, `training/v12/`, `training/*.py`, `runtime/`, checkpoints untouched); 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10`), peak RSS `940.5 MiB` (`<= 12 GiB` cap), `stray_procs = 0`.
- **Executable Proof Suite:** [audit_6plane_r4_go.py](training/tests/audit_6plane_r4_go.py) (`6/6` plane + E2E + negative-control + 6-file mutant probes, `0` warnings)

---

## Executive Verdict: `NO-GO` (Blocked by `1 NEW P0` + `1 NEW P1`; `#900` Closed `9/9` R3 Findings Cleanly)

`#900` genuinely and completely closed **`2/2` R3 P0** (`R3-P0-1`, `R3-P0-2`), **`4/4` R3 P1** (`R3-P1-1..4`), and **`3/3` code R3 P2** (`R3-P2-1..3`), with all prior repo and audit suites green (`311 passed, 3 skipped, 0 failed` pre-R4; **`317 passed, 3 skipped, 0 failed`** including `audit_6plane_r4_go.py`).

However, fresh-eyes adversarial testing in actual production `torch.bfloat16` precision and full launch-command hyperparameter inspection caught **`1 NEW P0` guaranteed Step-0 GPU crash** and **`1 NEW P1` launch-command policy-explosion bug** that all 311 existing FP32 CPU tests missed:

1. **`R4-P0-1` (NEW `P0` Launch Blocker - Guaranteed Step-0 BF16/FP16 Crash on ALL 3 Training Runs & ALL GPU/Batched Evals):**
   - [train_loop.py:512](training/stage_a/train_loop.py#L512), [eval_batched.py:1516](training/stage_a/eval_batched.py#L1516), [eval_stage_a.py:2006](training/eval_stage_a.py#L2006), and [eval_stage_a.py:2513](training/eval_stage_a.py#L2513) cast `ExecutionerActionHeads` directly to **`torch.bfloat16`** with **ZERO `torch.autocast`** wrapping `head(...)` (verified across the entire `training/` tree).
   - Inside [v12/uncertainty_head.py:295,307-320](training/v12/uncertainty_head.py#L295-L320), `_encode_query()` and `forward_features()` forcibly cast `q = query_state.float()` and `fv = feature_vec.float()` (`torch.float32`) and feed them directly into `self.query_proj(q)` and `self.mlp(h)` whose weights are `torch.bfloat16`.
   - **Proved live on CPU (`audit_6plane_r4_go.py::test_r4_plane2_...`):**
     - **Without `use_uncertainty_cal=1`:** the entire BF16 stack (`InnerZoom`, `SubPatchOffsetHead(uncertainty=1)`, `SimCC`/`CoupledSimCC`, `shared_visual_prefix=True`, `MuonAdamWHybrid(use_bfloat16_moments=True)`, `ModelEMA(fp32)`, `stage_a_grpo`) passes cleanly!
     - **With `use_uncertainty_cal=1`** (passed by **`[G4-1]`**, **`[G4-2]`**, **`[H100-1]`**, and persisted in `head_config.json` for **`[EVAL-1A/B/C]`** and **`run_final_untouched_eval`**): Step-0 forward immediately crashes with **`RuntimeError: mat1 and mat2 must have the same dtype, but got Float and BFloat16`** (and `Float and Half` in FP16) for BOTH `query_dim=0` and `query_dim=32`!
     - **Why all 311 existing tests missed it:** every prior CPU test instantiated `ExecutionerActionHeads` in `float32`, never `.to(dtype=torch.bfloat16)`.

2. **`R4-P1-1` (NEW `P1` Launch Blocker on `[G4-2]` GRPO - 50x LR Explosion, Uncapped `9.8x` UIA Dominance, Zero Zoom-Crop RL, & Unfiltered Cache Reload):**
   - In [docs/EXEC_70PLUS_SEARCH_R2.md:177-199](docs/EXEC_70PLUS_SEARCH_R2.md#L177-L199), `[G4-2]` GRPO omits:
     - `--lr-llm`: silently defaults in [run_v6e_stage_a_v2_pipeline.py:345](training/run_v6e_stage_a_v2_pipeline.py#L345) to **`1.0e-3`** (**`50x`** above `v12_grpo_preset().lr_llm = 2e-5` in [v12_config.py:96](training/v12/v12_config.py#L96) and **`20x`** above `[G4-1]` SFT's `5e-5`!).
     - `--vision-lr-mult`: silently defaults to `0.35`, yielding **`vision_lr = 3.5e-4`** (**`70x`** above `v12_grpo_preset()` `5e-6` and **`5x`** above `v11_sft`'s `7e-5` that already caused warm-start shock `loss=7.10`!).
     - `--max-pack-weight-ratio 3.0 --synth-max-frac 0.25`: both default to `None`, restoring `v11` Bug #2's uncapped **`9.8x`** UIA/Windows sampling dominance (violating `V12GRPOConfig` `<= 3.0`).
     - `--stage1-m1008-zoom-prob 0.25`: defaults to **`0.0`** (disabling `0.35x-0.50x` zoomed-crop RL in GRPO, violating `V12_60PLUS_BLUEPRINT.md:173` & `v12_config.py:121`).
     - `--v12-data-filter`: defaults to `False`; because `[G4-1]`'s `R3-P1-4` reload filter operates in memory without rewriting `/content/v12_clean_cache_650k` on disk, `[G4-2]` silently reloads any pre-existing unfiltered cache without filtering.

**Gate Decision:** **BLOCK GPU launch (`NO-GO`) until the tiny ~10 LoC Stage-8b patch (Section 6: `R4-P0-1` + `R4-P1-1`) lands and is re-verified in BF16.** Every single R1, R2, and R3 closure (`#868`, `#891`, `#900`) is independently confirmed solid.

---

## 1. Round-3 (`#900`) Independent Closure Ledger (`9/9` Code Closures Verified)

| R3 ID | Touched File(s) | R4 Independent Status | Primary-Source Verification & Evidence |
| :---: | :--- | :---: | :--- |
| **`R3-P0-1`** | [train_loop.py:332-348,686-700,1787,1983,2104](training/stage_a/train_loop.py#L332-L348) | **CLOSED** | `build_ema_merged_cpu_state_dict` used at all 3/3 head snapshot/export sites; preserves all 28/28 keys (18 EMA trainable + 10 exact frozen Stage-B); strict `load_unified_action_heads()` passes with `0.0` reload diff; GRPO warm-start has `0` missing keys, `freeze_backbone_steps == 0`, and verified finite non-zero grads across `llm`, `vision`, and `projector`. Defense-in-depth Stage-B prefix filter also verified in `resolve_warm_start_freeze_backbone_steps`. |
| **`R3-P0-2`** | [prefetch.py:1141-1160,1492-1535](training/stage_a/prefetch.py#L1141-L1160) | **CLOSED** | `pack_tile_routing_siblings` accepts/infers `max_text_tokens` + raises `ValueError` on mismatch; `_collate_packs` passes `max_text_tokens=self.max_text_tokens` to BOTH `build_grouped_tile_routing_batch` and `pack_tile_routing_siblings`. Verified `seq_len == 1043` (`T_q=32`) across `batch_images in (4, 6, 8, 10)` and `tile_routing_prob in (0.0, 0.5, 1.0)`. |
| **`R3-P1-1`** | [eval_stage_a.py:590-615,705-745,2102-2142,3072-3085](training/eval_stage_a.py#L590-L615) | **CLOSED** | `--v12-top2-zoom` passes `stage2_fine_predict_fn=None` so Pass-3 `448x256`/`672x384` routes through aspect-preserving letterboxed `s1_fn` (`0.0%` AR distortion, `3.0x`/`2.0x` isotropic upscale); `_stage_target_hw` guard handles explicit predictors; `build_real_two_stage_predict_fns` exports `p_hit` & `log_expected_err` live; UW NaN pane tie-break guarded cleanly. |
| **`R3-P1-2`** | [train_loop.py:268-330,466-492](training/stage_a/train_loop.py#L268-L330) | **CLOSED** | `resolve_warm_start_v12_head_config` unconditionally syncs `innerzoom_*`, `subpatch_offset_*`, and `uncertainty_*` dims when warm-start enabled that head, even when CLI passes `=1` -> `0` shape-skipped keys. |
| **`R3-P1-3`** | [train_loop.py:351-385,2047-2065](training/stage_a/train_loop.py#L351-L385) | **CLOSED** | `update_merge_report_for_final_ckpt` atomically updates BOTH `meta` and top-level keys of `merge_report.json` with `0` leaked `.tmp` files. |
| **`R3-P1-4`** | [v12/data_filter.py:424-432](training/v12/data_filter.py#L424-L432), [data_ingest.py:1837-1878](training/stage_a/data_ingest.py#L1837-L1878) | **CLOSED** | `_screenshot_key()` checks `"image_sha256"` first (catches same-sha256 empty-filename conflicts, preserves distinct-sha256 same-filename rows); `build_time_budgeted_v2_cache` filters unfiltered reloaded caches when `apply_v12_data_filter=True` and raises `RuntimeError` fail-closed if 0 records remain. |
| **`R3-P2-1`** | [train_executioner.py:386-460](training/train_executioner.py#L386-L460), [train_loop.py:224-242](training/stage_a/train_loop.py#L224-L242) | **CLOSED** | `_MidLayerCaptureHook` + `owner_id` rebind + `build_stationary_grpo_ref` hook cleanup make post-forward `copy.deepcopy` safe with `0` cross-talk and `1` hook per layer. |
| **`R3-P2-2`** | [train_executioner.py:831](training/train_executioner.py#L831) | **CLOSED** | `ExecutionerActionHeads.__init__` fallback `getattr(cfg, "innerzoom_gamma_init", 0.0)` now defaults to `0.0`. |
| **`R3-P2-3`** | [data_ingest.py:2398-2405](training/stage_a/data_ingest.py#L2398-L2405), [eval_stage_a.py:604](training/eval_stage_a.py#L604) | **CLOSED** | Post-filter `unique_images` & `ram_jpeg_mb` verified on reload & build; `hm is None` fallback uses pane-local letterbox coords cleanly. |

---

## 2. NEW Round-4 Findings Ledger (`1 P0` / `1 P1` / `2 P2`)

### P0 Launch Blocker

1. **`R4-P0-1` ([v12/uncertainty_head.py:295,307-320](training/v12/uncertainty_head.py#L295-L320) + [train_loop.py:512](training/stage_a/train_loop.py#L512) + [eval_batched.py:1516](training/stage_a/eval_batched.py#L1516) + [eval_stage_a.py:2006,2513](training/eval_stage_a.py#L2006)): `UncertaintyCalibrationHead` Guaranteed Step-0 `Float` vs `BFloat16`/`Half` Crash**
   - **Root Cause:** `UncertaintyCalibrationHead._encode_query()` casts `q = query_state.float()` before `self.query_proj(q)`, and `forward_features()` casts `fv = feature_vec.float()` before `self.mlp(h)`. Production training (`train_loop.py:512`), batched eval (`eval_batched.py:1516`), and CUDA/TPU standalone eval (`eval_stage_a.py:2006,2513`) cast `ExecutionerActionHeads` directly to `torch.bfloat16` with NO `torch.autocast`.
   - **Verified Impact:** Immediate Step-0 `RuntimeError: mat1 and mat2 must have the same dtype, but got Float and BFloat16` (and `Float and Half` in FP16) on ALL 3 R2 training runs (`[G4-1]`, `[G4-2]`, `[H100-1]`), ALL 3 GPU eval commands (`[EVAL-1A/B/C]`), and `eval_batched.py::run_final_untouched_eval` (even on CPU!).
   - **Repro:** `audit_6plane_r4_go.py::test_r4_plane2_ema_export_strict_reload_grpo_flow_and_r4_p0_1_bf16_crash` & `test_r4_plane6_negative_controls_and_six_file_adversarial_mutants`.

### P1 High-Impact Launch Command Bug

2. **`R4-P1-1` ([docs/EXEC_70PLUS_SEARCH_R2.md:177-199](docs/EXEC_70PLUS_SEARCH_R2.md#L177-L199)): `[G4-2]` GRPO Launch Command Omits `--lr-llm` (`1e-3` = 50x Explosion), Sampling Weight Caps, Zoom Prob & Data Filter**
   - **Verified Parsed Values for `[G4-2]`:**
     - `lr_llm = 1.0e-3` (`50.0x` `v12_grpo_preset().lr_llm = 2e-5`, `20.0x` `[G4-1]` SFT `5e-5`)
     - `vision_lr = 3.5e-4` (`70.0x` `v12_grpo_preset()` `5e-6`, `5.0x` `v11_sft`'s `7e-5` shock)
     - `max_pack_weight_ratio = None` (restores `9.8x` uncapped UIA dominance, violating `V12GRPOConfig <= 3.0`)
     - `synth_max_frac = None` (uncapped synthetic share)
     - `stage1_m1008_zoom_prob = 0.0` (zero zoomed-crop RL in GRPO)
     - `v12_data_filter = False` (reloads unfiltered disk cache if `[G4-1]` only filtered in memory)
   - **Repro:** `audit_6plane_r4_go.py::test_r4_plane3_cli_export_selection_and_r4_p1_1_grpo_cmd`.

### P2 Minor Edge Cases & Offline Bounds

3. **`R4-P2-1` (Minor Edge Cases):**
   - [data_ingest.py:1848-1849](training/stage_a/data_ingest.py#L1848-L1849): `list(q["bbox_norm1000"])` on cache reload assumes well-formed `q` dicts (raises `KeyError`/`TypeError` on corrupt cached query dicts instead of letting `apply_v12_hygiene_filter_to_records` drop them).
   - [data_ingest.py:2424](training/stage_a/data_ingest.py#L2424): `LeakageGuardReport.note` still prints pre-filter `unique_imgs={len(img_bytes_by_sha)}` (cosmetic only; `stats["unique_images"]` is post-filter).
   - [prefetch.py:1577-1595](training/stage_a/prefetch.py#L1577-L1595): `want_tile_batch` returns before the `pin_memory` loop (minor CUDA H2D perf nit on 25% tile-routing batches).
4. **`R4-P2-2` (Unverified Offline):** External 2026 arXiv/HF/ModelScope citations and `flowz13` `8060S` analytical latencies (`M=448`, `M=1008`, `4B`, `8B`) in `EXEC_70PLUS_SEARCH_R2.md` remain **unverified** offline.

---

## 3. Verified Launch-Command Summary (`docs/EXEC_70PLUS_SEARCH_R2.md`)

| Command | CLI Parse | `hbm_preflight.py` (`T_q=32`) | R3 Blockers Status | R4 Runtime Status | Launch Verdict |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`[G4-1]` SFT (`96G G4`, `b=(8,16) ac=off`, FP32 GPU EMA)** | **PASS** (`lr=5e-5`, caps `3.0/0.25`, `zoom=0.25`, `filter=True`) | **`50.09 / 86.4 GiB` (`ok=True`, `+36.3 GiB` margin)** | All R3 CLOSED | **`R4-P0-1`** Step-0 BF16 crash in `UncertaintyCalibrationHead` | **NO-GO** (fix `R4-P0-1`) |
| **`[G4-2]` GRPO (`96G G4`, `b=(8,16) ac=off`, EMA=off, offline ref)** | **PASS** (syntax only) | **`43.92 / 86.4 GiB` (`ok=True`, `+42.5 GiB` margin)** | All R3 CLOSED | **`R4-P0-1`** BF16 crash + **`R4-P1-1`** `lr_llm=1e-3` (50x), `vision_lr=3.5e-4` (70x), uncapped weights, `zoom=0.0`, `filter=False` | **NO-GO** (fix `R4-P0-1`, `R4-P1-1`) |
| **`[H100-1]` SFT (`80G H100`, `b=(8,16) ac=off`, FP32 GPU EMA)** | **PASS** (`lr=5e-5`, caps `3.0/0.25`, `zoom=0.25`, `filter=True`) | **`50.09 / 72.0 GiB` (`ok=True`, `+21.9 GiB` margin)** | All R3 CLOSED | **`R4-P0-1`** Step-0 BF16 crash in `UncertaintyCalibrationHead` | **NO-GO** (fix `R4-P0-1`) |
| **`H100` Large-Batch (`b=(16,32) ac=lm_every3`)** | **PASS** | **`60.10 / 72.0 GiB` (`ok=True`, `+11.9 GiB` margin; `R3-P0-2` OOM closed!)** | All R3 CLOSED | **`R4-P0-1`** Step-0 BF16 crash when `use_uncertainty_cal=1` | **NO-GO** (fix `R4-P0-1`) |
| **`H100` Unsafe (`b=(16,32) ac=off`)** | **PASS** | **`76.27 / 72.0 GiB` (`ok=False`)** | Correctly blocked | Rejected fail-closed by `hbm_preflight.py` | **CORRECTLY BLOCKED** |
| **`[EVAL-1A/B/C]` (`v12-top2-zoom` / `three-stage` / `ground-cascade`)** | **PASS** (`3/3`) | N/A (eval) | All R3 CLOSED | CPU FP32 passes; GPU BF16 (`eval_stage_a.py:2006`) & `eval_batched.py:1516` crash on **`R4-P0-1`** | **NO-GO ON GPU** (fix `R4-P0-1`) |

---

## 4. Plane 6 Negative Controls & 6-File Adversarial Mutants Proof

All negative controls and 6 adversarial mutants targeting `#900`'s edited production files + `R4-P0-1` were proved live in [audit_6plane_r4_go.py](training/tests/audit_6plane_r4_go.py):
- **Negative Control 1 (Corrupt/Empty Ingest):** 7/7 corrupt rows (empty dict, empty instruction, `None`/`NaN`/inverted/offscreen bboxes, `screenspot_pro` tag, `SplitContainer1`) dropped cleanly; 0-kept reload fails closed (`RuntimeError`).
- **Negative Control 2 (Zero-Std & Hard-Neg GRPO):** Collapsed-policy identical-coord rollout batch, constant-reward `compute_grpo_loss`, and 100% hard-negative (`present_target=0`) batch all yield `grpo_active_frac == 0.0`, `grpo_pg == 0.0`, and finite loss & gradients with `DynamicKLController` active.
- **Negative Control 3 (Extreme 5K/8K/Portrait ARs):** `5120x2880`, `6016x3384`, `5120x1440`, `5120x1080` (`4.74:1`), `7680x2160` (`8K-UW`), `1080x2560` (portrait) all run cleanly through `predict_v12_top2_zoom_zero_gt` with `0.0%` Pass-3 AR distortion and valid `[0, 1000]` coords; UW 2-pane 8% overlap covers center seam on all ultrawides.
- **6 Production-File Adversarial Mutants + Null-Sanity (`6/6` caught):**
  1. `train_loop.py` (`R3-P0-1`): raw unmerged `ema.get_state_dict("head")` trips strict `load_state_dict` (`RuntimeError: Missing key`).
  2. `prefetch.py` (`R3-P0-2`): omitting `max_text_tokens=32` leaks `seq_len=1152 != 1043`, tripping static-shape check.
  3. `eval_stage_a.py` (`R3-P1-1`): anisotropic `512x416` distorts `448x256` by `42.19%`, tripping AR-parity check.
  4. `v12/data_filter.py` (`R3-P1-4`): stripping `image_sha256` on empty-filename conflicting rows leaks `2/2` duplicates, tripping dedup check.
  5. `train_executioner.py` (`R3-P2-1`): stale closure hook bound to source `state_slot` fails `KeyError` on cloned forward.
  6. `v12/uncertainty_head.py` (`R4-P0-1`) + null-sanity: BF16 `uh.mlp(fv_f32)` crashes (`Float and BFloat16`) while casting to `mlp[0].weight.dtype` succeeds cleanly with finite outputs; random logits give `CE = 5.338` vs `log(208) = 5.338` and shuffled boxes drop hit rate `40/40 -> 0/40`.

---

## 5. Executed Verification Checks & Live Physics Telemetry

| Command | Result | Elapsed / Throughput | Peak RSS |
| :--- | :--- | :--- | ---: |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/python training/tests/audit_6plane_r4_go.py` | **PASS `6/6` (`0` warnings)** | `8.47s` (`0.71 probes/s`) | `574.7 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r4_go.py -v --tb=short` | **PASS `6 passed` (`0` warnings)** | `9.56s` (`11.23s` wrapper; `0.63 probes/s`) | `574.7 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r1.py training/tests/audit_6plane_r2.py training/tests/audit_6plane_r3_final.py training/tests/test_r3_stage7_regressions.py -q -rs --tb=short` | **PASS `56 passed, 0 failed` (`1` legacy warning)** | `74.29s` (`78.18s` wrapper; `0.75 probes/s`) | `526.4 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/ -q -rs --tb=short` *(all auto-discovered `test_*.py`, incl. `test_r3_stage7_regressions.py`)* | **PASS `261 passed, 3 skipped, 0 failed` (`2` legacy warnings)** | `188.67s` (`193.81s` wrapper; `1.38 tests/s`) | `940.5 MiB` |
| **Combined Non-Overlapping Repo Total (`261 + 27 + 16 + 7 + 6`)** | **`317 passed, 3 skipped, 0 failed`** | - | **`940.5 MiB` (`<= 12 GiB`)** |
| Stray process & read-only production check | **`stray_procs = 0`, `0` production files modified** | instant | - |

- **3 skipped auto-discovered tests:** `test_prune_and_distill.py:257` (no local `stage_a_v5` ckpt), `test_v11_adversarial_gfx1151.py:196` (requires ROCm/CUDA GPU), `test_v9_diet_and_stack.py:339` (no local `stage_a_v8` ckpt).

---

## 6. Minimal Stage-8b Patch Checklist to Unlock Strict `GO` (`~10 LoC` Total)

1. **Fix `R4-P0-1` ([training/v12/uncertainty_head.py:295,315-320](training/v12/uncertainty_head.py#L295-L320)):**
   - In `_encode_query`: cast `q = query_state.to(device=self.query_proj.weight.device, dtype=self.query_proj.weight.dtype)` before `self.query_proj(q)`.
   - In `forward_features`: cast `h = torch.cat(parts, dim=-1).to(dtype=self.mlp[0].weight.dtype)` before `out = self.mlp(h).float()` (keeping `p_hit_logit`, `p_hit`, `log_expected_err`, and `features` in FP32 for calibration stability while eliminating the BF16/FP16 matmul crash).
   - Add a BF16 + FP16 forward/backward unit test covering `ExecutionerActionHeads(use_uncertainty_cal=1)` for both `query_dim=0` and `query_dim>0`.
2. **Fix `R4-P1-1` ([docs/EXEC_70PLUS_SEARCH_R2.md:177-199](docs/EXEC_70PLUS_SEARCH_R2.md#L177-L199)):**
   - Add to `[G4-2]` GRPO launch command:
     ```
     --lr-llm 2e-5 --vision-lr-mult 0.25 --lr-head-mult 2.5 --lr-schedule wsd --wsd-cooldown-frac 0.15 \
     --stage1-m1008-zoom-prob 0.25 --max-pack-weight-ratio 3.0 --synth-max-frac 0.25 --v12-data-filter
     ```
   - *(Recommended defense-in-depth)* Pass `lr_llm` / `max_pack_weight_ratio` checks into `validate_v12_config` when `--rlvr-grpo` is active with v12 AEPO flags.
