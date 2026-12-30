# Executioner Round-5 Final 6-Plane Adversarial Gate Report (`EXEC_AUDIT_6PLANE_R5_FINAL`)

- **Audit Date:** 2026-12-25 (`[Stage 10/10]`, fresh-eyes final adversarial gate after `#905` closed `R4-P0-1`, `R4-P1-1`, `3/3` code P2s, and a bonus grad-isolation leak)
- **Role / Constraints:** Read-only verification gate on production code (`training/stage_a/`, `training/v12/`, `training/*.py`, `runtime/`, checkpoints untouched); 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10`), peak RSS `975.6 MiB` (`<= 12 GiB` cap), `stray_procs = 0`.
- **Executable Proof Suite:** [audit_6plane_r5_final.py](training/tests/audit_6plane_r5_final.py) (`6/6` planes + fresh BF16 E2E + `R5-P0-1` proof + 5 adversarial mutants + null-sanity, `0` warnings)

---

## Executive Verdict: `NO-GO` (Blocked by `1 NEW P0`, `0 P1`; `#905` Closed `8/8` Targeted Fixes Cleanly)

Every single `#905` fix (`R4-P0-1` BF16/FP16 uncertainty head + eval SimCC casts, `#905` bonus `compute_uncertainty_aux_loss` grad-isolation leak, `R4-P1-1` `[G4-2]` GRPO CLI + `v12_config` guards, and `3/3` code P2s in `data_ingest.py` & `prefetch.py`) is independently verified **CLOSED** across `344 passed, 3 skipped, 0 failed` tests (`108/108` BF16/FP16/FP32 head matrix without `torch.autocast`).

However, running a fresh end-to-end **BF16 SFT (FP32 `ModelEMA`) -> `build_ema_merged_cpu_state_dict` -> `_export_from_cpu_dicts` -> strict `load_simcc_aux_head` + `verify_exact_reload_parity`** pipeline on CPU exposed **`1 NEW P0` catastrophic end-of-training export & eval blocker (`R5-P0-1`)** that all 338 prior tests missed:

1. **`R5-P0-1` (NEW `P0` Launch Blocker - `ModelEMA` Leaks Non-Persistent Buffers Into Exported Checkpoints -> Guaranteed Export Abort on `[G4-1]` & `[H100-1]` SFT + Guaranteed Eval Crash on ALL EMA-Exported `simcc_aux_head.fp16.pt`):**
   - **Root Cause:** In [run_v6e_stage_a_v2.py:181-189,224-240](training/run_v6e_stage_a_v2.py#L181-L189), `ModelEMA.__init__` and `ModelEMA.update` iterate `target.named_buffers(remove_duplicate=False)`, which includes **`persistent=False` buffers** that PyTorch intentionally excludes from `module.state_dict()`. Then [train_loop.py:345-348](training/stage_a/train_loop.py#L345-L348) (`build_ema_merged_cpu_state_dict`) runs `sd.update(ema_tracker.get_state_dict(module_name, dtype=dtype))`, blindly injecting those non-persistent keys into exported CPU state dicts whenever `--ema-decay > 0` (`[G4-1]` and `[H100-1]` both pass `--ema-decay 0.995`).
   - **Primary-Source Failure Mode A (Catastrophic SFT Export Abort After 2-3h GPU Run - Deletes Staged Checkpoint!):**
     - Real `LFM3-VL-2B` registers **6** `nn.Buffer(..., persistent=False)` floating-point RoPE buffers: `full_attention_inv_freq`, `full_attention_original_inv_freq`, `sliding_attention_inv_freq`, `sliding_attention_original_inv_freq` ([modeling_lfm3.py:89-90](training/results/stage_a_v10/grpo_merged_strict/merged_lfm3_vl_2b/modeling_lfm3.py#L89-L90)), and `inv_freq`, `original_inv_freq` ([modeling_lfm3_vl.py:103-104](training/results/stage_a_v10/grpo_merged_strict/merged_lfm3_vl_2b/modeling_lfm3_vl.py#L103-L104)).
     - When `_export_from_cpu_dicts` ([export.py:306-309](training/stage_a/export.py#L306-L309)) reloads `merged_lfm3_vl_2b` via `AutoModelForImageTextToText.from_pretrained`, `reloaded.state_dict()` excludes all 6 `persistent=False` keys, so `verify_exact_reload_parity(base_cpu_sd, reloaded.state_dict(), max_tol=0.0)` ([export.py:72-79](training/stage_a/export.py#L72-L79)) raises **`AssertionError: reload key-set mismatch`** and `except BaseException:` deletes the staging directory (`shutil.rmtree(stage_dir)`), discarding the trained checkpoint before `merged_strict` is written!
   - **Primary-Source Failure Mode B (Guaranteed Eval Reload Crash on `simcc_aux_head.fp16.pt`):**
     - `SimCCAuxHead` and `CoupledMarginalSimCCHead` register `_bins_x` and `_bins_y` with `persistent=False` ([optim_and_losses.py:1097-1098](training/optim_and_losses.py#L1097-L1098)).
     - `build_ema_merged_cpu_state_dict(simcc_head, ema_tracker, "simcc_head", dtype=torch.float16)` injects `"_bins_x"` and `"_bins_y"` into `simcc_aux_head.fp16.pt`.
     - Every eval entrypoint ([eval_stage_a.py:2040,2553](training/eval_stage_a.py#L2040), [eval_batched.py:1532](training/stage_a/eval_batched.py#L1532)) calls `optim_and_losses.load_simcc_aux_head(..., strict=True)` ([optim_and_losses.py:1336](training/optim_and_losses.py#L1336)), which immediately crashes with **`RuntimeError: Error(s) in loading state_dict for CoupledMarginalSimCCHead: Unexpected key(s) in state_dict: "_bins_x", "_bins_y"`** (identical crash for `SimCCAuxHead`).
   - **Secondary Precision Hazard:** If `--ema-dtype bf16` is ever set, `ModelEMA.apply_to_modules` would quantize FP32 RoPE `inv_freq` buffers down to BF16.
   - **Why All 338 Prior Tests Missed It:** Prior EMA export tests used mock backbones without `persistent=False` RoPE buffers and never called `load_simcc_aux_head` on an EMA-exported `simcc_aux_head.fp16.pt`.
   - **Live Repro:** [audit_6plane_r5_final.py::test_r5_plane6_fresh_bf16_e2e_sft_ema_export_strict_reload_grpo_eval_and_mutants](training/tests/audit_6plane_r5_final.py) proves both Failure Mode A (6 leaked RoPE keys tripping `verify_exact_reload_parity`) and Failure Mode B (`load_simcc_aux_head` crashing on `_bins_x`/`_bins_y`), AND confirms that once persistent-only keys are kept, the ENTIRE downstream BF16 strict-reload -> GRPO warm-start -> 2-PPO-epoch BF16 GRPO -> BF16 eval pipeline passes cleanly with zero other issues!

**Gate Decision:** **BLOCK GPU launch (`NO-GO`) until the tiny ~8 LoC Stage-10b `ModelEMA` + `build_ema_merged_cpu_state_dict` persistent-buffer fix (Section 6) lands and is re-verified.** Every `#905` fix and all downstream BF16 SFT/GRPO/eval paths are verified solid.

---

## 1. `#905` Independent Closure Ledger (`8/8` Touched Fixes Verified Closed)

| Item | Touched File(s) | R5 Status | Primary-Source Verification & Evidence |
| :---: | :--- | :---: | :--- |
| **`R4-P0-1` (Head)** | [v12/uncertainty_head.py:310-338](training/v12/uncertainty_head.py#L310-L338) | **CLOSED** | `_encode_query` casts `q` to `self.query_proj.weight.dtype`; `forward_features` casts `fv` and `q` to `self.mlp[0].weight.dtype`; outputs remain FP32. Verified `108/108` BF16/FP16/FP32 matrix (`36` head configs x `3` dtypes) with ZERO `torch.autocast`, `0` NaNs, finite native-dtype grads. |
| **`#905` Bonus (Grad Isolation)** | [train_executioner.py:708-711](training/train_executioner.py#L708-L711) | **CLOSED** | `pred["pointer_logits"].detach().float()` + `pred["subpatch_xy"].detach()` + `.detach().float()`. Proved post-`opt.step()` (with non-zero `fc2.weight`, `iz_gamma_h`, `iz_alpha_l`, `mlp[-1].weight`) across BF16/FP16/FP32 x `uqd in (0, -1)` (`6/6`): `uncertainty_head` gets finite non-zero grads while `subpatch_offset_head`, `pointer`, `InnerZoom`, `act_hidden`, `patch_tokens`, and `mid_layer_states` all stay `grad is None`. |
| **`R4-P0-1` (Eval)** | [eval_stage_a.py:2040,2139,2144,2553,2624,2629](training/eval_stage_a.py#L2040) | **CLOSED** | Live BF16 execution of `build_real_two_stage_predict_fns` and `build_real_predict_fn` verified for BOTH `SimCCAuxHead` and `CoupledMarginalSimCCHead` across `predict_v12_top2_zoom_zero_gt` (FHD/4K/32:9 UW), `predict_three_stage_zero_gt`, `predict_ground_cascade_zero_gt`, and 1-stage eval. |
| **`R4-P1-1` (Doc)** | [docs/EXEC_70PLUS_SEARCH_R2.md:180-204](docs/EXEC_70PLUS_SEARCH_R2.md#L180-L204) | **CLOSED** | `[G4-2]` GRPO explicitly sets `--lr-llm 2e-5 --vision-lr-mult 0.25 --lr-head-mult 2.5 --lr-schedule wsd --wsd-cooldown-frac 0.15 --stage1-m1008-zoom-prob 0.25 --max-pack-weight-ratio 3.0 --synth-max-frac 0.25 --v12-data-filter`. All `6/6` launch commands parse cleanly. |
| **`R4-P1-1` (Config)** | [v12/v12_config.py:121-125,227-236](training/v12/v12_config.py#L121-L125) | **CLOSED** | `V12GRPOConfig` keeps multi-scale/zoom/hard-neg probs active and `validate_v12_config` rejects `lr_llm > 2e-4` and `vision_lr > 1e-4` fail-closed. |
| **`R4-P1-1` (CLI)** | [run_v6e_stage_a_v2_pipeline.py:488-550](training/run_v6e_stage_a_v2_pipeline.py#L488-L550) | **CLOSED** | `--v12-preset grpo` propagates all zoom/multiscale/hard-neg fields; `parse_pipeline_args` rejects `5/5` unsafe GRPO CLIs (omitted `--lr-llm`, omitted `--max-pack-weight-ratio`, `ema_decay > 0`, `ppo_epochs < 2`, `eps_neg < eps_pos`) fail-closed. |
| **`R4-P2-1a/b` (Ingest)** | [data_ingest.py:1839-1870,2424](training/stage_a/data_ingest.py#L1839-L1870) | **CLOSED** | Proved live: corrupt/non-dict/missing-bbox/NaN cached queries drop cleanly on reload (0-kept fails closed with `RuntimeError`); fresh synthetic WDS `.tar` build writes post-filter `unique_imgs=1` in `LeakageGuardReport.note`. |
| **`R4-P2-1c` (Prefetch)** | [prefetch.py:1577-1580](training/stage_a/prefetch.py#L1577-L1580) | **CLOSED** | Proved live: `want_tile_batch` pins all CPU tensors (`>= 14` tensors) for both divisible (`b=4`) and remainder (`b=6`) batch sizes while preserving static `seq_len == 1043` (`T_q=32`). |

---

## 2. NEW Round-5 Findings Ledger (`1 P0` / `0 P1` / `2 P2`)

### P0 Launch Blocker

1. **`R5-P0-1` ([run_v6e_stage_a_v2.py:181-189,224-240](training/run_v6e_stage_a_v2.py#L181-L189) + [train_loop.py:345-348](training/stage_a/train_loop.py#L345-L348)): `ModelEMA` + `build_ema_merged_cpu_state_dict` Leak `persistent=False` Buffers Into Exported Checkpoints**
   - **Impact 1 (Export Abort):** Leaks 6 real `LFM3-VL-2B` non-persistent RoPE `inv_freq` buffers into `base_cpu_sd` whenever `ema_decay > 0` (`[G4-1]`, `[H100-1]`) -> `verify_exact_reload_parity` fails with `AssertionError: reload key-set mismatch` after 2-3h training and deletes `stage_dir` (`merged_strict` never written).
   - **Impact 2 (Eval Crash):** Leaks `_bins_x` and `_bins_y` (`persistent=False`) into `simcc_aux_head.fp16.pt` -> `load_simcc_aux_head(..., strict=True)` crashes with `RuntimeError: Unexpected key(s) in state_dict: "_bins_x", "_bins_y"` across `[EVAL-1A/B/C]` and `run_final_untouched_eval`.
   - **Repro:** `audit_6plane_r5_final.py::test_r5_plane6_fresh_bf16_e2e_sft_ema_export_strict_reload_grpo_eval_and_mutants`.

### P2 Non-Blocking Observations

2. **`R5-P2-1` ([train_loop.py:854-863](training/stage_a/train_loop.py#L854-L863)):** Direct `_train_run()` callers bypassing `parse_pipeline_args` (e.g., via `--winner-cfg-json`) only validate `aepo` & `difficulty_*` inside `_train_run`, not `lr_llm`/`vision_lr_mult`/`max_pack_weight_ratio`/`ema_decay` (CLI `parse_pipeline_args` validates all of them).
3. **`R5-P2-2` (Unverified Offline):** External 2026 arXiv/HF/ModelScope citations and `flowz13` `8060S` analytical latencies (`M=448`, `M=1008`, `4B`, `8B`) in `EXEC_70PLUS_SEARCH_R2.md` remain unverified offline; live CUDA/Blackwell `torch.compile` and real `LFM3-VL-2B` weight downloads were not exercised on CPU-only `flowz13`.

---

## 3. Verified Launch-Command Table (`docs/EXEC_70PLUS_SEARCH_R2.md`)

| Command | CLI Parse & Config Check | `hbm_preflight.py` (`T_q=32`) | `#905` Fixes Status | R5 Runtime Status | Launch Verdict |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`[G4-1]` SFT (`96G G4`, `b=(8,16) ac=off`, FP32 GPU EMA `0.995`)** | **PASS** (`lr=5e-5`, caps `3.0/0.25`, `zoom=0.25`, `filter=True`) | **`50.09 / 86.4 GiB`** (`ok=True`, `+36.3 GiB`) | All `#905` CLOSED | **`R5-P0-1`**: EMA leaks 6 RoPE `inv_freq` + 2 SimCC `_bins_*` `persistent=False` buffers -> export reload-parity abort & `load_simcc_aux_head` crash | **NO-GO** (fix `R5-P0-1`) |
| **`[G4-2]` GRPO (`96G G4`, `b=(8,16) ac=off`, `ema_decay=0.0`, offline ref)** | **PASS** (`lr=2e-5`, `vis=5e-6`, caps `3.0/0.25`, `zoom=0.25`, `filter=True`) | **`43.92 / 86.4 GiB`** (`ok=True`, `+42.5 GiB`) | All `#905` CLOSED | Own export unaffected (`ema=0.0`), but depends on `[G4-1]` SFT checkpoint | **NO-GO** (blocked upstream by `[G4-1]` `R5-P0-1`) |
| **`[H100-1]` SFT (`80G H100`, `b=(8,16) ac=off`, FP32 GPU EMA `0.995`)** | **PASS** (`lr=5e-5`, caps `3.0/0.25`, `zoom=0.25`, `filter=True`) | **`50.09 / 72.0 GiB`** (`ok=True`, `+21.9 GiB`) | All `#905` CLOSED | **`R5-P0-1`**: identical EMA non-persistent buffer export abort & SimCC eval crash | **NO-GO** (fix `R5-P0-1`) |
| **`G4` High-Throughput (`b=(12,24) ac=off`) / `H100` Large-Batch (`b=(16,32) ac=lm_every3`)** | **PASS** | **`63.18 / 86.4 GiB`** / **`60.10 / 72.0 GiB`** (`ok=True`) | All `#905` CLOSED | Same **`R5-P0-1`** when `ema_decay > 0` | **NO-GO** (fix `R5-P0-1`) |
| **Unsafe OOM (`H100 16:32 ac=off`, `G4 24:48 ac=off`, `A100-40G`, `V6E`)** | **PASS** | **`76.27 > 72.0 GiB`** (`ok=False`, 4/4 rejected) | Fail-closed | Rejected cleanly by `hbm_preflight.py` | **CORRECTLY BLOCKED** |
| **`[EVAL-1A/B/C]` (`v12-top2-zoom` / `three-stage` / `ground-cascade`)** | **PASS** (`3/3`, mutually exclusive enforced) | N/A (eval) | BF16 SimCC/CoupledSimCC CLOSED | Passes BF16 on clean persistent-only checkpoints; crashes on EMA-exported `simcc_aux_head.fp16.pt` until **`R5-P0-1`** is fixed | **NO-GO ON EMA CKPTS** (fix `R5-P0-1`) |

---

## 4. Plane 6 Fresh BF16 E2E Mini-Step & Adversarial Mutants Summary

Executed live in [audit_6plane_r5_final.py](training/tests/audit_6plane_r5_final.py) (`not torch.is_autocast_enabled()`):
- **Fresh BF16 2-Step SFT (`InnerZoom(gamma_init=0.0)` + `SubPatchOffsetHead(unc=1)` + `UncertaintyCalibrationHead(qdim=-1)` + `CoupledMarginalSimCCHead` + `MuonAdamWHybrid(bf16 moments, cautious_wd=True)` + FP32 `ModelEMA(0.995)`):** finite loss (`sub_nll` finite), Step-0 wakes `iz_gamma_h`/`iz_alpha_l`, Step-1 wakes `iz_q_projs`/`iz_k_projs`/`iz_fuse_mlp` & `subpatch_offset_head.fc2`, Stage-B frozen keys bit-exact (`10/10`).
- **`R5-P0-1` Live Proof:** proved BOTH `load_simcc_aux_head` crash on `_bins_x`/`_bins_y` AND `verify_exact_reload_parity` crash on 6 `persistent=False` RoPE `inv_freq` buffers.
- **Downstream BF16 Strict Reload -> 2-PPO-Epoch GRPO -> Eval Dry-Run:** strict `load_unified_action_heads()` passes, persistent-filtered `load_simcc_aux_head(..., dtype=torch.bfloat16)` restores `CoupledMarginalSimCCHead`, GRPO warm-start has `0` missing/unexpected/shape-skipped keys and `freeze_backbone_steps == 0`, 2-PPO-epoch BF16 GRPO (`GUI-G2` + `TinyIoU` + `AEPO` + `DynamicKLController` + `compute_uncertainty_aux_loss`) produces finite non-zero grads on `vision`, `projector`, `llm`, `pointer`, and `uncertainty_head`, and BF16 eval dry-run passes across `eval_batched._decode_batch_rich_preds` and `predict_v12_top2_zoom_zero_gt` (FHD / 4K / 32:9 UW).
- **5 Adversarial Mutants + Null-Sanity Controls (`5/5` caught):**
  1. `R4-P0-1` mutant: raw FP32 tensor into BF16 `uh.query_proj` & `uh.mlp` raises `RuntimeError` (`Float and BFloat16`).
  2. `#905` grad-isolation mutant: undetached `subpatch_xy` leaks non-zero grad into `subpatch_offset_head.fc2.weight` (while patched `compute_uncertainty_aux_loss` keeps `grad is None`).
  3. `R4-P1-1` CLI mutant: stripping `--lr-llm` from `[G4-2]` trips fail-closed `ValueError`.
  4. `R4-P2-1` corrupt reload mutant: unguarded dict indexing on `"corrupt_non_dict_entry"` raises `TypeError` (while patched reload drops it cleanly).
  5. HBM OOM mutant: bumping `[H100-1]` to `16:32:noac` (`ac_mode="off"`) fails `check_stage_a_hbm_budget` (`76.27 > 72.0 GiB`).
  6. Null-sanity: near-zero logits yield `CE ~= log(P)` for `P=208` (`5.338`) and `P=1008` (`6.916`); shuffled boxes drop hit rate `40/40 -> 0/40`.

---

## 5. Executed Verification Checks & Live Physics Telemetry

| Command | Result | Elapsed / Throughput | Peak RSS |
| :--- | :--- | :--- | ---: |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r1.py training/tests/audit_6plane_r2.py training/tests/audit_6plane_r3_final.py training/tests/audit_6plane_r4_go.py training/tests/test_r4_stage9_dtype_and_fixes.py -q -rs --tb=short` | **PASS `77 passed, 0 failed`** (`1` legacy R1 warning) | `77.93s` (`80.25s` wrapper; `0.99 tests/s`) | `613.0 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/ -q -rs --tb=short` *(all auto-discovered `test_*.py`, incl. `test_r4_stage9_dtype_and_fixes.py`)* | **PASS `282 passed, 3 skipped, 0 failed`** (`2` legacy v11 warnings) | `237.01s` (`240.45s` wrapper; `1.19 tests/s`) | `975.6 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/python training/tests/audit_6plane_r5_final.py` | **PASS `6/6` (`0` warnings)** | `14.64s` (`0.41 probes/s`) | `616.1 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r5_final.py -v --tb=short` | **PASS `6 passed` (`0` warnings)** | `39.02s` (`40.85s` wrapper; `0.15 probes/s`) | `616.1 MiB` |
| **Combined Non-Overlapping Repo Total (`282 + 27 + 16 + 7 + 6 + 6`)** | **`344 passed, 3 skipped, 0 failed`** | - | **`975.6 MiB` (`<= 12 GiB`)** |
| Stray process & read-only production check | **`stray_procs = 0`, `0` production files modified** | instant | - |

- **3 skipped auto-discovered tests:** `test_prune_and_distill.py:257` (no local `stage_a_v5` ckpt), `test_v11_adversarial_gfx1151.py:196` (requires ROCm/CUDA GPU), `test_v9_diet_and_stack.py:339` (no local `stage_a_v8` ckpt).

---

## 6. Minimal Stage-10b Patch Checklist to Unlock Strict `GO` (`~8 LoC` Total)

1. **Fix `ModelEMA` ([training/run_v6e_stage_a_v2.py:170-245,270-315](training/run_v6e_stage_a_v2.py#L170-L245)):**
   - Compute persistent state-dict keys once per module in `__init__`: `persistent_keys = {self._clean_key(k) for k in target.state_dict().keys()}` and store `self._persistent_keys[mname] = persistent_keys`.
   - In `__init__`, `update`, and `apply_to_modules`, skip any buffer whose cleaned key `k not in persistent_keys` (excluding all `persistent=False` buffers such as `LFM3-VL-2B` RoPE `inv_freq` and `SimCCAuxHead._bins_x`/`_bins_y`).
2. **Defense-in-depth in `build_ema_merged_cpu_state_dict` ([training/stage_a/train_loop.py:345-348](training/stage_a/train_loop.py#L345-L348)):**
   - Replace `sd.update(ema_tracker.get_state_dict(module_name, dtype=dtype))` with:
     ```python
     for k, v in ema_tracker.get_state_dict(module_name, dtype=dtype).items():
         if k in sd:
             sd[k] = v
     ```
   - Keep `load_simcc_aux_head(..., strict=True)` and `verify_exact_reload_parity` strict!
3. **Flip `R5-P0-1` regression assertions in `audit_6plane_r5_final.py`** (assert 0 leaked keys on both `vl_rope_probe` + `simcc`, and `load_simcc_aux_head` + `verify_exact_reload_parity` pass directly on EMA-exported dicts) and re-run to unlock strict `0 P0 / 0 P1` **`GO`**.
