# Executioner Round-2 6-Plane Adversarial Audit Report (`EXEC_AUDIT_6PLANE_R2`)

- **Audit Date:** 2026-12-25 (`[Stage 4/4]`, fresh-eyes verification gate after `#868`'s 28-file fix pass and `docs/EXEC_70PLUS_SEARCH_R2.md`)
- **Role / Constraints:** Read-only verification gate on production code (`training/stage_a/`, `training/v12/`, `training/*.py`, `runtime/`, checkpoints untouched); 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10`), peak RSS `893.2 MiB` (`<= 12 GiB` cap), `stray_procs = 0`.
- **Executable Proof Suite:** [audit_6plane_r2.py](training/tests/audit_6plane_r2.py) (`16/16` probes + `6` new adversarial mutants, `0` warnings)

---

## Executive Verdict: `NO-GO` AS-WRITTEN (`CONDITIONAL-GO` After Minimal Stage-4b Fix Pass)

`#868` genuinely closed **`10/12`** of Round-1's `P0` blockers completely and **`2/12`** (`P0-1`, `P0-12`) partially, and fixed both pre-existing failing repo tests (`255 passed, 3 skipped, 0 failed` on auto-discovered `training/tests/`). Core training-crash and silent-corruption fixes in `stage_a_grpo.py`, `optim_and_losses.py`, `export.py`, `ModelEMA`, `foveafocus.py`, and `data/eval_leakage_index.json` (v2) are verified working on live runtime paths.

However, fresh-eyes execution caught **`3 NEW P0` blockers**, **`5 NEW P1` regressions/bugs**, and **`5 NEW P2` issues**:

1. **Every single launch command in [EXEC_70PLUS_SEARCH_R2.md](docs/EXEC_70PLUS_SEARCH_R2.md) (`[G4-1]`, `[G4-2]`, `[H100-1]`, `[EVAL-1]`) fails on Step 0 or silently corrupts training/eval (`R2-P0-1`, `R2-P0-2`):**
   - `[G4-1]`, `[G4-2]`, `[H100-1]` pass `--init-from-merged /content/.../merged_strict` (or `.../merged_early_rl`) without `--init-from-subfolder ""`, crashing `load_warm_start_bundle` (`run_v6e_stage_a_v2.py:315-318`) with `FileNotFoundError: .../merged_strict/merged_strict`.
   - `[G4-2]` (`EXEC_70PLUS_SEARCH_R2.md:193`) passes **inverted AEPO clipping** `--grpo-aepo-eps-pos 0.28 --grpo-aepo-eps-neg 0.20` (violating `v12_config.py:242`'s `ValueError: clip_eps_neg >= clip_eps_pos`), and omits `--grpo-ref-logits-path` (turning `--grpo-min-p-hit / --grpo-max-p-hit / --grpo-max-impossible-d-err-px` into 100% no-ops AND allocating an unbudgeted `3.57 GiB` live GPU ref -> `44.52 GiB` vs claimed `40.95 GiB` + ~25% extra forward FLOPs).
   - `[G4-1]`, `[G4-2]`, `[H100-1]` pass `--stage train --save-preds ...`, which is a silent no-op (`run_v6e_stage_a_v2_pipeline.py:825` exits before Step 5 eval).
   - `[EVAL-1]` (`EXEC_70PLUS_SEARCH_R2.md:228-235`) omits `--heads-path` -> immediate Step-0 `ValueError` at `eval_stage_a.py:2397`, AND combines mutually exclusive `--three-stage`, `--foveal-top2-gate 0.45`, and `--ground-cascade` (`eval_stage_a.py:2443` `elif` silently drops `--three-stage` and `--foveal-top2-gate`).
2. **Live `UncertaintyCalibrationHead` training is actively poisoned by hard-negative crops (`R2-P0-3`):** `compute_uncertainty_aux_loss` (`train_executioner.py:634-689`) passes `batch.get("sample_weight")` without masking out `present_target == 0.0`. On 100% hard-negative batches (`sample_weight=1.0, present_target=0.0, pointer_idx=0, target_bbox=[0,0,0,0]`), `unc_loss = 0.4334` and `bias_grad = 0.1500` actively train `p_hit` and `log_expected_err` against dummy `(0, 0)` labels; it also omits Stage-1 letterbox aspect correction (`2.03x` y-error undercount on `3840x1080` ultrawide).
3. **`#868` introduced a high-impact weighting regression (`R2-P1-1`), left `--subpatch-offset-uncertainty 1` dead (`R2-P1-2`), left `H100 b=(16,32) ac=off` admitted by `hbm_preflight.py` despite `~78.7 GiB` real OOM (`R2-P1-3`), and left 4/7 `training/v12/` modules (`2,315/4,152 LoC = 55.8%`) unwired (`R2-P1-5`).**

**Gate Decision:** **BLOCK GPU launch of as-written R2 commands (`NO-GO`).** Apply the tiny Stage-4b patch list (Section 7) and re-verify `audit_6plane_r2.py` to upgrade to **`GO`** for `G4` / `H100` `b=(8,16)` SFT + GRPO.

---

## 1. Round-1 `12/12 P0` Closure Ledger (Independent Primary-Source Verification)

| R1 ID | Summary | R2 Status | Primary-Source Verification & Evidence |
| :---: | :--- | :---: | :--- |
| **`P0-1`** | `training/v12/` vs dead `v12_lab` disconnect | **PARTIALLY CLOSED** | `0` live `v12_lab` references across `training/*.py`, `training/stage_a/*.py`, `training/data_factory/*.py`. 3/7 modules (`aepo_reward`, `subpatch_head`, `uncertainty_head`) are imported live. **Gap (`R2-P1-5`):** 4/7 modules (`top2_zoom.py` 674, `data_filter.py` 779, `complexity_synth.py` 606, `v12_config.py` 256 = `2,315/4,152 LoC = 55.8%` excl. `__init__.py`) still have `0` live production imports. |
| **`P0-2`** | Stale v1 `eval_leakage_index.json` | **CLOSED** | On-disk [eval_leakage_index.json](training/data/eval_leakage_index.json) is `version=2` (`sha256_set=2,528`, `full_tuples=2,288`, `quad_tuples=7,837`, `vdhashes=2,075`, `phashes=2,080`, `ahashes=1,707`, `parent_filenames=1,581`). Live probe catches 4/4 quadrants and passes clean unrelated images. |
| **`P0-3`** | Fovea anchor drop & `group_full_view_batches` | **CLOSED** | [prefetch.py:712-750,845](training/stage_a/prefetch.py#L712-L750) forces `[anchor] + ...` and sets warped `orig_wh=[1344,768]` across 40 seeds. Real 240-batch Monte Carlo on `ThreadedMultiqueryPrefetcher._collate_packs` (`prefetch.py:1416-1444`): `mixed_batches=0/240`, `emp_P(full)=0.383` (target `0.420`), `emp_P(hn)=0.142` (target `0.140`). |
| **`P0-4`** | `aepo_dynamic_kl + skip_kl` crash & KL collapse | **CLOSED (live path)** | [stage_a_grpo.py:1096-1149](training/stage_a_grpo.py#L1096-L1149) honors `skip_kl=True` before reading controller beta, returns `grpo_kl=0.0` + `grpo_kl_skipped=1.0`. [train_loop.py:1754](training/stage_a/train_loop.py#L1754) skips `_kl_ctrl` accumulation on `"grpo_kl_skipped"`. Follow-on bug in standalone `run_stage_a_grpo_training` -> `R2-P1-4`. |
| **`P0-5`** | Frozen GPU BF16 `ModelEMA` | **CLOSED** | [run_v6e_stage_a_v2.py:112-135](training/run_v6e_stage_a_v2.py#L112-L135) defaults `ModelEMA` `store_dtype` to `torch.float32`. Follow-on tied `lm_head` double-clone -> `R2-P2-1`. |
| **`P0-6`** | `SubPatchOffsetHead` `rho1 * hit_gate` annihilation + LR + schedule | **CLOSED (`dx, dy`)** | [optim_and_losses.py:764,836-865](training/optim_and_losses.py#L764-L865) moves subpatch loss outside `rho1_mask` and hit-normalizes; [train_executioner.py:1551,1674-1685](training/train_executioner.py#L1551-L1565) routes to `v12_head_adam`; [train_loop.py:1698-1715](training/stage_a/train_loop.py#L1698-L1715) wires `SubPatchGateSchedule`. Follow-on dead `log_sigma` -> `R2-P1-2`. |
| **`P0-7`** | `InnerZoom` warm-start & GRPO aux | **CLOSED** | `innerzoom_gamma_init=0.0`, `StageAGrpoConfig.innerzoom_aux_weight=0.0` ([stage_a_grpo.py:128](training/stage_a_grpo.py#L128)), and `train_loop.py:885` defaults `grpo_innerzoom_aux_weight=0.0`. |
| **`P0-8`** | `build_c_compatible_head_config` missing v12 flags | **CLOSED** | [train_executioner.py:1402-1416](training/train_executioner.py#L1402-L1416) persists all 7 integer v12 flags; end-to-end atomic export + `load_executioner_config_from_head_config` + strict `load_state_dict` verified with `reload_parity.max_abs_diff == 0.0`. Follow-on warm-start auto-detect gap -> `R2-P1-5`. |
| **`P0-9`** | `top2_zoom.py` letterbox unproj, `patch_mask`, NaN guard | **CLOSED (module)** | [top2_zoom.py:73,210-245,444-457,598](training/v12/top2_zoom.py#L210-L245) verified on 32:9 UW and NaN inputs (still unwired in live eval -> `R2-P1-5`). |
| **`P0-10`** | Single-step `448x256` Pass-2 killed; 2-step + UW 2-pane locked | **CLOSED** | Independently reproduced on real `n=1,581` [foveafocus_v10_per_sample.jsonl](training/results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl): `242` UW (`15.31%`), 4K S1 `448x256` inscribed-circle lower bound `27.32%` vs exact `0.35x` `51.94%`, 2-step `448x256` `53.32%` (`238` strict misses = `15.05pp`), `672x384` `56.99%` (`294` strict misses = `18.60pp`). |
| **`P0-11`** | `foveafocus._erf_vec` OpenMP thrash | **CLOSED** | [foveafocus.py:48](training/stage_a/foveafocus.py#L48) Chebyshev-Horner fit: max finite err `7.77e-16`, exact `0.0` odd symmetry `erf(x)+erf(-x)`, exact `+-1.0` at `+-inf`, propagates `NaN`, `12.4x` speedup over Python `math.erf`. |
| **`P0-12`** | HBM gate bypass & activation undercount | **PARTIALLY CLOSED** | [train_loop.py:720](training/stage_a/train_loop.py#L720) aborts on all non-CPU `hw_label`s; [hbm_preflight.py:143,154,184,310](training/stage_a/hbm_preflight.py#L143-L192) upgrades `lm_mult=24.55`, `max_text_tokens`, `ema_on_gpu/ema_dtype`, `act_attn_4d_gib`. **Residual OOM trap (`R2-P1-3`):** still admits `H100 b=(16,32) ac=off` at `71.31 <= 72.0 GiB` when real memory is `~78.72 GiB`! |

---

## 2. NEW Round-2 Bugs & Regressions Ledger (`3 P0` / `5 P1` / `5 P2`)

### P0 Blockers (Must Fix Before Any GPU Run)

1. **`R2-P0-1` (`EXEC_70PLUS_SEARCH_R2.md:154-226` + `run_v6e_stage_a_v2.py:315-318` + `run_v6e_stage_a_v2_pipeline.py:825`): Broken `[G4-1]`, `[G4-2]`, `[H100-1]` Training Commands**
   - **Inverted AEPO clipping (`[G4-2]` L193):** Passes `--grpo-aepo-eps-pos 0.28 --grpo-aepo-eps-neg 0.20`, violating `v12_config.py:242` (`ValueError: clip_eps_neg >= clip_eps_pos`) and inverting asymmetric negative-advantage exploration (must be `eps_pos=0.20, eps_neg=0.28..0.30`).
   - **Missing `--grpo-ref-logits-path` (`[G4-2]` L177-198):** Omitting `--grpo-ref-logits-path` leaves `offline_ref_table = None` (`train_loop.py:670-679`), turning `--grpo-min-p-hit 0.05 --grpo-max-p-hit 0.85 --grpo-max-impossible-d-err-px 350` into 100% no-ops (`train_loop.py:747`) AND forcing a `3.57 GiB` live GPU reference model (`44.52 GiB` vs claimed `40.95 GiB`, +25% forward FLOPs).
   - **Step-0 warm-start crash (`[G4-1]` L156, `[G4-2]` L179, `[H100-1]` L208):** Passing `--init-from-merged /content/v10_grpo_merged_strict` (or `.../merged_early_rl`) without `--init-from-subfolder ""` causes `load_warm_start_bundle` (`run_v6e_stage_a_v2.py:315-318`) to append default `subfolder="merged_strict"` and raise `FileNotFoundError`.
   - **Silent `--save-preds` no-op (`[G4-1]` L172, `[G4-2]` L196, `[H100-1]` L224):** `--stage train` exits at `run_v6e_stage_a_v2_pipeline.py:825` before Step 5 eval (`L855`), silently discarding `--save-preds`.
   - **Repro:** `audit_6plane_r2.py::test_r2_plane3_atomic_export_interrupt_and_warmstart_subfolder_crash` & `test_r2_plane6_p0_1_and_p0_2_r2_launch_commands_broken`.

2. **`R2-P0-2` (`EXEC_70PLUS_SEARCH_R2.md:228-235` + `eval_stage_a.py:2397,2443`): Broken `[EVAL-1]` Command**
   - **Step-0 crash:** Omits `--heads-path` and points `--model-dir` at bundle root `/content/stage_a_v12_grpo_g4/merged_strict` instead of `.../merged_lfm3_vl_2b`. Calling `eval_stage_a.main()` immediately raises `ValueError: pass --self-test or both --model-dir and --heads-path` at [eval_stage_a.py:2397](training/eval_stage_a.py#L2397).
   - **Mutually exclusive mode flags:** Combines `--three-stage`, `--foveal-top2-gate 0.45`, and `--ground-cascade`. Because `eval_stage_a.py:2403-2500` dispatches via `if args.foveal_zoom: ... elif args.ground_cascade: ... elif args.three_stage: ...`, `--ground-cascade` silently preempts `--three-stage` and ignores `--foveal-top2-gate`.
   - **Repro:** `audit_6plane_r2.py::test_r2_plane6_p0_1_and_p0_2_r2_launch_commands_broken`.

3. **`R2-P0-3` (`train_executioner.py:634-689` + `stage_a/train_loop.py:1259`): `UncertaintyCalibrationHead` Hard-Negative Label Poisoning & Ultrawide Scale Bug**
   - `compute_uncertainty_aux_loss` calls `unc_head.compute_loss(pred, hit_target, err_px, sample_weight=batch.get("sample_weight"))` without multiplying by `batch["present_target"]` (`prefetch.py:524,874,1120` emits hard-negative absent crops with `present_target=0.0, sample_weight=1.0, pointer_idx=0, target_bbox=[0,0,0,0]`).
   - On a 100% hard-negative batch, `unc_loss = 0.4334` and `mlp[-1].bias.grad = 0.1500` actively train `p_hit` and `log_expected_err` toward bogus `(0, 0)` dummy labels across ~14-35% of training batches.
   - Additionally, `dy_px = (py - ny) * (oh / 1000.0)` applies raw `orig_wh` to letterboxed norm1000 coordinates, undercounting vertical pixel error by **`2.03x`** on `3840x1080` ultrawide (`eff_h = 768 / (1344/3840) = 2194.3px` vs `1080px`).
   - **Repro:** `audit_6plane_r2.py::test_r2_plane2_new_p0_3_uncertainty_head_hard_negative_poisoning_and_uw_scale`.

### P1 High-Impact Regressions & Bugs

4. **`R2-P1-1` (`stage_a/prefetch.py:124-125` + `stage_a/train_loop.py:769,945,955`): `#868` Regression Clobbers `synth_max_frac` by `2.17x-5.71x`**
   - `#868` placed the `max_weight_ratio` floor-raising loop (`w_floor = w_max / ratio; weights = [max(w, w_floor) ...]`) *after* `synth_max_frac` scaling. Because dense real packs pull `w_max` up, raising synthetic pack weights to `w_floor` destroys the synthetic fraction cap:
     - Realistic pool (`100` normal real + `10` small-icon dense real + `100` synth, `synth_max_frac=0.20`, `max_weight_ratio=3.0`, `pack_k=4`): synthetic query share explodes to **`43.48%` (`2.17x` cap)**.
     - `audit_6plane_r1.py`'s own test geometry (`5` real `k=1` + `5` synth `k=50`, `synth_max_frac=0.10`, `max_weight_ratio=3.0`, `pack_k=4`): synthetic query share explodes to **`57.14%` (`5.71x` cap)**.
   - Furthermore, `train_loop.py` omits `pack_k=pack_k` in **`3/3`** `compute_pack_sampling_weights` calls (`L769, L945, L955`).
   - **Repro:** `audit_6plane_r2.py::test_r2_plane1_new_p1_1_synth_max_frac_clobbered_and_missing_pack_k`.

5. **`R2-P1-2` (`train_executioner.py:423-426,570-573` + `optim_and_losses.py:764-865`): `--subpatch-offset-uncertainty 1` (`log_sigma`) Completely Dead (`0.0` Grad)**
   - Passed by all 3 R2 training launch commands (`EXEC_70PLUS_SEARCH_R2.md:167,187,219`), allocating 4 output rows in `subpatch_offset_head.fc2`. However, `forward_rich` / `forward_rich_with_mid` discard `_out.log_sigma` (`"log_sigma"` never appears in `pred`) and `HardFocusGroundingLoss` never calls `gated_gaussian_nll`. Verified live: `fc2.weight.grad[2:] == 0.0` and `fc2.bias.grad[2:] == 0.0` even on 100% patch-hit batches.
   - **Repro:** `audit_6plane_r2.py::test_r2_plane2_new_p1_2_subpatch_uncertainty_log_sigma_dead_zero_grad`.

6. **`R2-P1-3` (`stage_a/hbm_preflight.py:143,154,289` + `EXEC_70PLUS_SEARCH_R2.md:136-142`): Residual H100 `b=(16,32) ac=off` OOM Trap & Physics Table Drift**
   - `hbm_preflight.py` still returns **`ok=True` (`71.31 <= 72.0 GiB`)** for `H100 b=(16,32), ac=off, FP32 GPU EMA` because it omits:
     - real `config.json` `use_sandwich_norm=True` (4 RMSNorms/layer instead of 2 -> `105.0 KB/tok/L` / `lm_mult=26.25` vs `98.2 KB/tok/L` / `lm_mult=24.55`: **`+2.72 GiB`**),
     - `ModelEMA` tied `lm_head` double-clone (**`+0.98 GiB`**),
     - 5 `sliding_attention` layers' 4D scores under dense 4D mask (**`+3.71 GiB`**) -> **`~78.72 GiB` OOM on 80 GiB H100**.
   - `hbm_preflight.py:289` sets `need_live_ref = bool(use_rlvr_grpo and float(beta_kl) > 0.0 and not has_offline_ref)`, ignoring `aepo_dynamic_kl=True` when `beta_kl=0.0` (`-3.57 GiB` discrepancy vs `train_loop.py:780`).
   - `EXEC_70PLUS_SEARCH_R2.md` Section 5.1 table states `H100 (16,32) lm_every3 = ~45-52 GiB` (live `hbm_preflight.py` returns **`57.12 GiB`**) and `B=(8,16)` FLOPs `= 130.20 / 60.67 TF` (live `estimate_lfm3_stage_a_v2_flops` returns **`124.28 / 62.43 TF`**).
   - **Repro:** `audit_6plane_r2.py::test_r2_plane5_independent_hbm_flops_and_sandwich_norm_oom_trap`.

7. **`R2-P1-4` (`stage_a_grpo.py:1540,1591-1645`): GRPO Sparse Teacher KD Zero-Support Mass Leak & Standalone Dynamic KL Frozen**
   - `stage_a_grpo.py:1540` computes `F.softmax(torch.log(t_norm.clamp_min(1e-8)) / tau, dim=-1)` without `-inf`-masking zero-support entries (unlike `optim_and_losses.py:421`). On a `P=1008` sparse top-16 teacher (`0.85` peak, `992` zeros), background probability mass leaks onto zero-support patches: **`0.29%` (`tau=1.5`), `3.93%` (`tau=2.0`), `33.84%` (`tau=3.0`)** (and **`0.47%` / `9.15%` / `68.45%`** for 1-hot teacher), versus exact `0.0%` in `optim_and_losses.py:421`.
   - Standalone `run_stage_a_grpo_training` initializes `_v12_18_kl_controller` yet never calls `.update()`, leaving `beta` frozen at `0.02` (`len(history) == 1` across 5 opt steps).
   - **Repro:** `audit_6plane_r2.py::test_r2_plane2_new_p1_4_grpo_sparse_kd_zero_leak_and_standalone_kl_frozen`.

8. **`R2-P1-5` (`training/v12/` + `stage_a/train_loop.py:323-355`): 55.8% of `training/v12/` Still Unwired & Warm-Start Auto-Detect Gap**
   - 4/7 `training/v12/` modules (`top2_zoom.py` 674, `data_filter.py` 779, `complexity_synth.py` 606, `v12_config.py` 256 = `2,315/4,152 LoC = 55.8%`, excl. 240-line `__init__.py`) have `0` live imports in production training/eval scripts. R2's "Locked Production Inference Geometry" (`plan_ultrawide_two_pane_crops`, `compute_2x_pass2_crop_box`, `SelectiveTop2ZoomRouter`) is NOT yet called by `eval_stage_a.py` or `stage_a/eval_batched.py`.
   - `train_loop.py:323-355` warm-start auto-detects `innerzoom_enabled` from `head_config.json`, but ignores `use_subpatch_offset` and `use_uncertainty_cal`.
   - **Repro:** `audit_6plane_r2.py::test_r2_plane1_v12_live_wiring_coverage_and_zero_v12_lab` & `test_r2_plane3_atomic_export_interrupt_and_warmstart_subfolder_crash`.

### P2 Medium / Hygiene Findings

9. **`R2-P2-1` (`run_v6e_stage_a_v2.py:192`): `ModelEMA` Duplicates Tied Frozen `embed_tokens` + `lm_head`**
   - Iterates `named_parameters()` (including `requires_grad=False`) without deduplicating shared `data_ptr()`, cloning tied `embed_tokens.weight` + `lm_head.weight` twice (`+1.95 GiB` total wasted GPU FP32 VRAM, `+0.98 GiB` beyond `n_total_params`).
10. **`R2-P2-2` (`v12/data_filter.py:116,281,314`): Versioned PascalCase App Names Falsely Dropped & Point-Only OOB Unclamped**
    - `_RE_PROG_CAMEL_DIGIT` drops `5/5` real app names (`PowerPoint2024`, `VisualStudio2022`, `PyCharm2025`, `SolidWorks2024`, `SublimeText4`); minor-OOB clamping skips `is_point_only=True` rows (`[-5, -5, 15, 15]` kept unclamped).
11. **`R2-P2-3` (`eval_stage_a.py:2169,2443,2626`): `--save-preds` Omissions on Pro 3-Stage & GroundCascade**
    - `evaluate_hf_three_stage_benchmarks` passes `split="full", coord_mode=..., used_three_stage=True` in the ScreenSpot-v2 loop, but omits them in the `include_pro` loop (and `args.ground_cascade` / `two_pass_m1008_zoom` paths).
12. **`R2-P2-4` (`docs/EXEC_70PLUS_SEARCH_R2.md:119` & `docs/V12_60PLUS_BLUEPRINT.md:323`): Arithmetic & Doc Drift**
    - R2 Section 4 Step 4A cumulative lower bound (`64.5% + 4.5pp = 69.0%`) is listed as `70.0 - 74.0%` (`+1.0pp` lower-bound slip). `V12_60PLUS_BLUEPRINT.md:323` `A4` row still has stale `(<= 45 ms 4K, 15 ms FHD)`.
    - **Unverified external citations:** 2026 arXiv / HF / ModelScope claims in `EXEC_70PLUS_SEARCH_R2.md` (`Indeed-UI-8B`, `GUI-Owl-1.5`, `DeskForge-1M`, `WinDOM`, `ConClick`, `VISTA`, `CA-OPD`, `Arbiter`, `PéPITE`, `ScreenHaystack`, `Seg2Click`, `Confidently Wrong`, `Retention Over Correction`) were NOT externally verified in this offline CPU gate and remain **unverified**.
13. **`R2-P2-5` (`stage_a/train_loop.py:1855,1958-1964`): Stale Pre-Eval `merge_report.json` When Final Beats Mid-Evals**
    - When `final_sel_score >= best_score`, the `else:` branch sets `chosen = "final"` in memory only, leaving on-disk `merged_strict/merge_report.json` with `"chosen_ckpt": "pre_eval_final"`, stale pre-final `best_micro_val_bal_s2`, and missing `final_micro_val_sel_score`.

---

## 3. Plane-by-Plane Summary & Independent Physics Verification

### Plane 1 (Data, Splits, Leakage & Purity)
- Zero live `v12_lab` references; v2 leakage index (`2,528` sha256, `7,837` quad tuples, `1,581` parent filenames) catches 4/4 quadrants; real 240-batch `ThreadedMultiqueryPrefetcher._collate_packs` Monte Carlo confirms `0/240` mixed full/crop batches and exact target probabilities (`P(full)=0.383` vs `0.420`, `P(hn)=0.142` vs `0.140`).
- **Regressions/gaps:** `R2-P1-1` (`synth_max_frac` clobber `2.17x-5.71x` + missing `pack_k` in 3/3 `train_loop.py` calls), `R2-P1-5` (`data_filter`/`complexity_synth` unwired), `R2-P2-2` (PascalCase+year false drops).

### Plane 2 (Forward / Loss / Gradient / Math Exactness)
- Verified live: `R1 P0-4` (`skip_kl=True` + `aepo_dynamic_kl=True` clean with `grpo_kl=0.0, grpo_kl_skipped=1.0`), `R1 P0-6` (`SubPatchGateSchedule` `soft -> topk` transition, all-miss `hard` gate finite `0.0` loss & grad, `v12_head_adam` routing), `encoding.normalize_u8_to_lfm3_bf16` (`0.0` bit-exact diff vs `image_to_static_tensor(...).to(bf16)` across all 256 uint8 values), `compute_wsd_lr_scale` exact endpoints (`0.10 -> 1.0 -> 1.0 -> 0.05` for both `linear` and `1-sqrt`).
- **Bugs:** `R2-P0-3` (`UncertaintyCalibrationHead` hard-negative label poisoning + `2.03x` UW y-error undercount), `R2-P1-2` (`subpatch_offset_uncertainty=1` `log_sigma` exact `0.0` grad), `R2-P1-4` (GRPO sparse KD zero-support leak + standalone KL controller frozen), `R2-P2-1` (tied `embed_tokens` + `lm_head` double-clone in `ModelEMA`).

### Plane 3 (Training, Selection, Export & Resume Integrity)
- Verified live: atomic `_export_from_cpu_dicts` preserves prior `merged_strict` and leaks `0` `.tmp.*` dirs on `KeyboardInterrupt`; happy-path overwrite replaces stale bundle atomically with `reload_parity.max_abs_diff == 0.0` and persists all 7 integer v12 `head_config.json` keys (`load_executioner_config_from_head_config` + strict `load_state_dict` passes).
- **Bugs:** `R2-P0-1` (`load_warm_start_bundle` `subfolder="merged_strict"` crash + `--stage train --save-preds` silent no-op), `R2-P1-5` (warm-start auto-detect omits v12 head flags), `R2-P2-5` (`pre_eval_final` stale `merge_report.json`).

### Plane 4 (Eval & Inference Parity)
- Verified live: 4K (`3840x2160`), 5K Retina (`5120x2880`), MBP (`3456x2234`), and 32:9 UW (`3840x1080`, `5120x1440`) Pass-2 `448x256` & `672x384` corner clamps and roundtrip transforms exact (`< 1e-6`); UW 2-pane 8% overlap covers center seam `x = ow/2` in both panes; real `n=1,581` `v10_grpo` forensics confirm `242` UW, `27.32%` vs `51.94%` 4K capture collapse for single-step `448x256`, and `53.32%` (`238` misses) / `56.99%` (`294` misses) 2-step bounds.
- **Bugs:** `R2-P0-2` (`[EVAL-1]` missing `--heads-path` crash + mutually exclusive flag conflict), `R2-P1-5` (`top2_zoom.py` unwired in live eval), `R2-P2-3` (`--save-preds` Pro 3-stage schema omissions).

### Plane 5 (MFU, HBM & Kernel Physics on G4 / H100 / 8060S)
Anchored directly on real [config.json](training/results/stage_a_v10/grpo_merged_strict/merged_lfm3_vl_2b/config.json) (`d=2048, inter=7680, L=24: 13 conv + 6 full_attn + 5 sliding_attn, use_sandwich_norm=True`):

| Config (`stage1_m1008, k=4, T_q=32`) | R2 Table Claim | Live `hbm_preflight.py` | First-Principles Real Estimate | Live FLOPs (`S1`, `S2`) | Finding |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `G4` / `H100` SFT `b=(8,16) ac=off` FP32 EMA | `48.10 GiB` (`130.20 / 60.67 TF`) | `48.10 GiB` (`ok=True`) | `~52.2 GiB` (`+1.36` sandwich + `0.98` tied EMA + `1.85` sliding 4D) | `124.28 / 62.43 TF` | **SAFE** on both `G4` (`96G`) & `H100` (`80G`); fix FLOPs table |
| `G4` / `H100` GRPO `b=(8,16) ac=off` EMA=off | `40.95 GiB` | `40.95 GiB` (offline ref) / `44.52 GiB` (live ref) | `~44.2 GiB` (offline) / `~47.8 GiB` (live ref) | `124.28 / 62.43 TF` (+25% w/ live ref) | **SAFE** on both; `[G4-2]` missing ref path forces live ref |
| `H100` SFT `b=(16,32) ac=lm_every3` FP32 EMA | `~45 - 52 GiB` | **`57.12 GiB`** (`ok=True`) | `~60.8 GiB` | `297.2 / 149.3 TF` | **SAFE**, but R2 table understates by `5-12 GiB` |
| `H100` SFT `b=(16,32) ac=off` FP32 EMA | `71.31 GiB` (DO NOT USE) | **`71.31 GiB` (`ok=True`!)** | **`~78.72 GiB` (OOM!)** | `248.56 / 124.86 TF` | **`R2-P1-3` OOM TRAP:** preflight fails to abort! |

- `foveafocus._erf_vec` verified: `7.77e-16` max finite err, `0.0` exact odd symmetry, `12.4x` speedup (`16.01ms -> 1.30ms` on 64k elements).
- `flowz13` `8060S` latencies (`M=448`, `M=1008`, `4B`, `8B`) remain analytical estimates (**unverified on hardware**).

### Plane 6 (6 Brand-New Adversarial Mutants & `+pp` Claim Verification)
All 6 brand-new mutants in `audit_6plane_r2.py` were caught deterministically:
1. **Mutant 1 (`uncertainty_head` `zero_grad_isolation=False`):** leaks gradients into `pointer_logits` and `query_state` -> caught.
2. **Mutant 2 (`rho1_mask * hit_gate` subpatch coupling revert):** annihilates `sub_l1` to exact `0.0` on 1/16 hits -> caught.
3. **Mutant 3 (`DynamicKLController` fed `0.0` on skipped KL steps):** collapses `beta` from `0.02` down to `min_beta = 0.0050` in 5 steps -> caught.
4. **Mutant 4 (`top2_zoom` `unproject_letterbox=False` on `3840x1080` UW):** explodes y-peak error to `262.5px` (vs `<50px` fixed) -> caught.
5. **Mutant 5 (`hbm_preflight` `lm_mult=16.0` revert):** undercounts `H100 b=(16,32) ac=off` down to `57.0 GiB` (vs `71.31 GiB`) -> caught.
6. **Mutant 6 (`_erf_vec` sign-break + `validate_v12_config` inverted AEPO eps):** breaks exact odd symmetry and raises `ValueError: clip_eps_neg >= clip_eps_pos` -> caught.

- **`+pp` Stack Sanity (`EXEC_70PLUS_SEARCH_R2.md` Section 4):** No double-counting of `Q4/Q5` Top-2 width search (folded into Step 0) and `+43 ms` UW cost is carried across Steps 1-4C; one lower-bound arithmetic slip on Step 4A (`64.5 + 4.5 = 69.0%`, listed `70.0%`, `R2-P2-4`); all external 2026 paper `+pp` numbers are **unverified** offline.

---

## 4. Executed Verification Checks & Live Physics Telemetry

| Command | Result | Elapsed / Throughput | Peak RSS |
| :--- | :--- | :--- | ---: |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/python training/tests/audit_6plane_r2.py` | **PASS `16/16` (`0` warnings)** | `42.54s` (`0.38 probes/s`) | `343.9 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r2.py -v --tb=short` | **PASS `16 passed` (`0` warnings)** | `37.94s` (`40.14s` wrapper) | `344.8 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r1.py -q --tb=short` | **PASS `27 passed` (`1` warning)** | `10.47s` | `<= 350 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/ -q -rs --tb=short` | **PASS `255 passed, 3 skipped, 0 failed` (`2` legacy return warnings)** | `120.73s` (`124.15s` wrapper) | `893.2 MiB` |
| Stray process check (`ps -ef`) | **`stray_procs = 0`** | instant | - |

- **3 skipped auto-discovered tests (exact reasons):**
  1. `training/tests/test_prune_and_distill.py:257`: `real stage_a_v5/merged_strict checkpoint not present`
  2. `training/tests/test_v11_adversarial_gfx1151.py:196`: `requires ROCm/CUDA GPU on Flow Z13 gfx1151`
  3. `training/tests/test_v9_diet_and_stack.py:339`: `stage_a_v8/merged_strict not present locally`

---

## 5. Minimal Stage-4b Fix Checklist to Unlock `GO`

1. **Fix `R2-P0-1` & `R2-P0-2` (`docs/EXEC_70PLUS_SEARCH_R2.md`):** Add `--init-from-subfolder ""` (or point `--init-from-merged` at parent run dir), fix `[G4-2]` to `--grpo-aepo-eps-pos 0.20 --grpo-aepo-eps-neg 0.28` + explicit `--grpo-ref-logits-path <file>`, remove dead `--save-preds` from `--stage train` commands (or wire Step-4 eval), fix `[EVAL-1]` with `--model-dir .../merged_lfm3_vl_2b --heads-path .../action_heads.fp16.safetensors` and split `--three-stage` vs `--ground-cascade` into separate commands.
2. **Fix `R2-P0-3` (`train_executioner.py:665-688`):** Mask `sample_weight` by `(batch["present_target"].float() > 0.5).float()` (skip when sum == 0) and convert letterbox `dx_norm/dy_norm` via effective letterbox canvas dimensions (`image_w / lb_scale`, `image_h / lb_scale`).
3. **Fix `R2-P1-1` (`stage_a/prefetch.py:113-127` + `train_loop.py:769,945,955`):** Apply `max_weight_ratio` capping *within* real and synthetic groups separately (or *before* `synth_max_frac` scaling), and pass `pack_k=pack_k` at all 3 `train_loop.py` call sites.
4. **Fix `R2-P1-2` (`train_executioner.py` / `optim_and_losses.py` or R2 CLI):** Either wire `subpatch_log_sigma` into `gated_gaussian_nll` or set `--subpatch-offset-uncertainty 0` in launch commands until wired.
5. **Fix `R2-P1-3` (`stage_a/hbm_preflight.py` + R2 Section 5.1):** Raise `lm_mult` to `26.25` for `use_sandwich_norm=True`, account for `aepo_dynamic_kl` in `need_live_ref`, include sliding-attn 4D scores / tied EMA (or deduplicate `ModelEMA` per `R2-P2-1`), and update Section 5.1 numbers (`57.12 GiB` for H100 `lm_every3`; `124.28 / 62.43 TF`).
6. **Fix `R2-P1-4` & `R2-P1-5`:** Mask zero-support entries with `-inf` in `stage_a_grpo.py:1540`, wire `.update()` in `run_stage_a_grpo_training`, wire `v12/top2_zoom.py` into `eval_stage_a.py`, and auto-detect `use_subpatch_offset` / `use_uncertainty_cal` on warm-start in `train_loop.py:323`.
