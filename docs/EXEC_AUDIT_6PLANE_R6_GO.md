# Executioner Round-6 Final 6-Plane Adversarial Gate Report (`EXEC_AUDIT_6PLANE_R6_GO`)

- **Audit Date:** 2026-12-25 (`[Stage 12/12]`, final fresh-eyes 6-plane adversarial verification gate after `#907` closed `R5-P0-1` and `R5-P2-1`)
- **Role / Constraints:** Strict read-only verification gate on production code (`training/stage_a/`, `training/v12/`, `training/*.py`, `runtime/`, checkpoints untouched; only `docs/EXEC_AUDIT_6PLANE_R6_GO.md` and `training/tests/audit_6plane_r6_go.py` written); 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10`), peak RSS `984.2 MiB` (`<= 12 GiB` cap), `stray_procs = 0`.
- **Executable Proof Suite:** [audit_6plane_r6_go.py](training/tests/audit_6plane_r6_go.py) (`6/6` planes + BF16 no-autocast E2E + mid-run EMA eval/restore + best-vs-final atomic overwrite + 3 adversarial mutants + null-sanity + P2 probes, `0` warnings under `pytest -W error`)

---

## Executive Verdict: `GO` (`0 P0`, `0 P1`, `4` Non-Blocking `P2` Observations)

`#907` cleanly and completely closed **`R5-P0-1`** (`ModelEMA` persistent-only buffer tracking + `build_ema_merged_cpu_state_dict` key-intersection defense-in-depth) and **`R5-P2-1`** (`validate_train_run_v12_cfg` fail-closed direct `_train_run()` guard). Across all 6 planes, live CPU execution (both `training/.venv` pytest and real 20-layer `Lfm3VlForConditionalGeneration` under `.venv-rocm-lfm3` `transformers 5.24.1`) found **`0` remaining `P0` blockers and `0` `P1` launch bugs**:

- **Combined Non-Overlapping Repo Total:** **`355 passed, 3 skipped, 0 failed`** (`287` auto-discovered `test_*.py` incl. `5` Stage-11 tests + `62` `audit_6plane_r1..r5` + `6` `audit_6plane_r6_go`, `0` warnings on `audit_6plane_r6_go.py`, peak RSS `984.2 MiB`, `stray_procs = 0`).
- **Live Launch Readiness:** All 3 training launch commands (`[G4-1]`, `[G4-2]`, `[H100-1]`) and all 3 eval commands (`[EVAL-1A]`, `[EVAL-1B]`, `[EVAL-1C]`) in [EXEC_70PLUS_SEARCH_R2.md](docs/EXEC_70PLUS_SEARCH_R2.md) are cleared **`GO`** for GPU launch.
- **Non-Blocking `P2` Observations (Surfaced Honestly, Not Buried):** `4` latent/hygiene items outside the active `transformers 5.24.1` Stage A launch path are logged in Section 2 (`R6-P2-1` `export.py` mutable `state_dict` passed to `save_pretrained`, `R6-P2-2` `MuonAdamWHybrid.load_state_dict` BF16 downcast + `ModelEMA` lacking `state_dict`/`load_state_dict`, `R6-P2-3` `validate_train_run_v12_cfg` NaN bypass on `vision_lr_mult`/`max_pack_weight_ratio`, and `R6-P2-4` offline/GPU-only unverified bounds).

---

## 1. `#907` Independent Closure Ledger (`R5-P0-1` & `R5-P2-1` Verified Closed)

| Item | Primary Source Inspected | R6 Status | Independent Primary-Source Verification & Evidence |
| :---: | :--- | :---: | :--- |
| **`R5-P0-1` (`ModelEMA`)** | [run_v6e_stage_a_v2.py:165-344](training/run_v6e_stage_a_v2.py#L165-L344) | **CLOSED** | Computes `persistent_keys = {self._clean_key(k) for k in target.state_dict().keys()}` per module in `__init__` (and lazily in `update`/`apply_to_modules`), skipping all `persistent=False` buffers (all 6 real `LFM3-VL-2B` RoPE buffers + `SimCCAuxHead`/`CoupledMarginalSimCCHead` `_bins_x`/`_bins_y`) while still tracking, updating, swapping, restoring, and exporting `persistent=True` floating buffers (`running_scale`). Verified across `ema_dtype in ("fp32", "bf16")`, BOTH root `_orig_mod` and nested `language_model._orig_mod` wrappers, and bit-exact FP32 RoPE preservation under `ema_dtype="bf16"`. |
| **`R5-P0-1` (Export + Strict Reload)** | [train_loop.py:333-352](training/stage_a/train_loop.py#L333-L352), [export.py:259-363](training/stage_a/export.py#L259-L363) | **CLOSED** | `build_ema_merged_cpu_state_dict` restricts EMA overlay strictly to `if k in sd:`. Verified live through `_export_from_cpu_dicts` + `verify_exact_reload_parity(..., max_tol=0.0)` + `load_unified_action_heads()` + `load_simcc_aux_head(..., strict=True)` (both `SimCCAuxHead` and `CoupledMarginalSimCCHead`) on both mock `_MiniLfm3VL` (with 6 RoPE buffers) and real 20-layer `Lfm3VlForConditionalGeneration` (`transformers 5.24.1`, single-shard AND 6-shard, `num_keys=266, max_abs_diff=0.0, passed=True`). |
| **`R5-P2-1` (Direct `_train_run` Guard)** | [train_loop.py:803-937](training/stage_a/train_loop.py#L803-L937) | **CLOSED** | `validate_train_run_v12_cfg(cfg)` executes on entry to `_train_run()`. Verified live via direct dicts AND `--winner-cfg-json` round-trip: rejects `9/9` unsafe v12 GRPO mutations (`lr_llm`, `vision_lr_mult`, `max_pack_weight_ratio`, `ema_decay`, `ppo_epochs`, `clip_eps_neg < clip_eps_pos`, `grpo_innerzoom_aux_weight`, bogus `v12_preset`) and `5/5` unsafe v12 SFT mutations fail-closed, accepts all 3 documented launch commands (`[G4-1]`, `[G4-2]`, `[H100-1]`) + `--v12-preset sft|grpo`, and leaves legacy non-v12 SFT/GRPO configs untouched. |

---

## 2. Non-Blocking Round-6 Findings Ledger (`0 P0` / `0 P1` / `4 P2`)

1. **`R6-P2-1` ([export.py:148,293](training/stage_a/export.py#L148) - `transformers 5.x` `save_pretrained(..., state_dict=...)` In-Place Dict Mutation Hazard):**
   - **Primary-Source Fact:** In `transformers 5.24.1`, `PreTrainedModel.save_pretrained` calls `remove_tied_weights_from_state_dict(state_dict, model_to_save)` (in-place `del state_dict["lm_head.weight"]` whenever tied weights share `data_ptr()`) and line 277 `tensor = state_dict.pop(tensor_name)` (empties `state_dict` to `{}` whenever `revert_weight_conversion` returns `state_dict` directly).
   - **Why Non-Blocking on Active Launch Path (`transformers 5.24.1`):** Proved live on real 20-layer `Lfm3VlForConditionalGeneration` (`from_pretrained` + frozen `embed_tokens`/`lm_head` + `build_ema_merged_cpu_state_dict` + `_export_from_cpu_dicts`): **PASSES** single-shard AND 6-shard (`max_abs_diff=0.0, passed=True`), because `from_pretrained` sets `_weight_conversions=[]` (non-None, so `revert_weight_conversion` builds a new dict copy) and `build_ema_merged_cpu_state_dict` calls `v.clone()` (breaking shared `data_ptr()`, side effect: +524 MiB duplicate `lm_head.weight` on disk, identical to `v10_grpo_merged_strict/model.safetensors`).
   - **Where It Fails Live Today (Latent):** (a) Unused helper `export_stage_a_v2_bundle` (`export.py:148`) on CPU BF16 `Lfm3VlForConditionalGeneration` crashes with `AssertionError: reload key-set mismatch: expected=265 reloaded=266 extra=['lm_head.weight']`; (b) `_export_from_cpu_dicts` (`export.py:293`) crashes on `from_config` models (`expected=0 reloaded=266`), on trainable tied-weight `ModelEMA` (`expected=265 reloaded=266`), or on any future `transformers 5.x` release that short-circuits `revert_weight_conversion` on empty `[]`.
   - **Future 2-Word Cleanup (Post-Launch):** Pass `state_dict=dict(stripped_cpu_sd)` at `export.py:148` and `state_dict=dict(base_cpu_sd)` at `export.py:293` (shallow copy shares tensor storage, zero extra RAM).

2. **`R6-P2-2` ([optim_and_losses.py:93-348](training/optim_and_losses.py#L93-L348) & [run_v6e_stage_a_v2.py:100-344](training/run_v6e_stage_a_v2.py#L100-L344) - Optimizer / EMA Mid-Run Crash-Resume Limitations):**
   - `MuonAdamWHybrid` inherits PyTorch's default `Optimizer.load_state_dict`, which casts `state["master_fp32"]` and `state["exp_avg_sq"]` from `float32` down to `bfloat16` (confirmed live on PyTorch 2.11, which emits a `FutureWarning`; wrapping in `torch.optim.preserve_state_dtype_on_load(True)` preserves `float32`).
   - `ModelEMA` does not implement `state_dict()` / `load_state_dict()`.
   - **Why Non-Blocking:** Neither `run_v6e_stage_a_v2_pipeline.py` nor `train_loop.py` saves/loads optimizer or EMA state (`0` call sites; recovery uses `--init-from-merged` from `merged_strict/`). Documented so any future mid-run resume feature overrides `load_state_dict` / enables `preserve_state_dtype_on_load(True)`.

3. **`R6-P2-3` ([train_loop.py:827-900](training/stage_a/train_loop.py#L827-L900) - NaN Comparison Edge Case in `validate_train_run_v12_cfg`):**
   - `lr_llm=nan` and `ema_decay=nan` are rejected fail-closed, but `vision_lr_mult=nan` and `max_pack_weight_ratio=nan` bypass `<`/`>` checks in Python (`nan <= 0.0` and `nan > 3.0` are both `False`). Non-blocking on all finite CLI/JSON configs; add `math.isfinite(...)` in future hygiene cleanup.

4. **`R6-P2-4` (Offline / Hardware Bounds & Informational Warm-Start Note):**
   - **Informational Note:** Real `training/results/stage_a_v10/grpo_merged_strict/simcc_aux_head.fp16.pt` contains `CoupledMarginalSimCCHead` keys (`proj.*`, `refine_x.*`, `refine_y.*`). `[G4-1]` and `[H100-1]` omit `--use-coupled-simcc`, so `load_warm_start_bundle(..., strict_heads=False)` cleanly loads `proj.{weight,bias}` into plain `SimCCAuxHead` (verified live: `head_loaded=16, auto_freeze_backbone_steps=50`, `simcc_loaded=['proj.bias', 'proj.weight']`, zero errors; optional `--use-coupled-simcc` can be added if coupled SimCC visual-patch grad is desired).
   - **Unverified Offline:** Live CUDA/Blackwell/H100 `torch.compile`, real 2B `LFM3-VL-2B` weight downloads, `flowz13` `8060S` Vulkan latency measurements, and external 2026 arXiv/HF/ModelScope citations remain unverified on this offline CPU-only run.

---

## 3. Verified Real-Model (`Lfm3VlForConditionalGeneration`, `transformers 5.24.1`) & Launch-Command Matrix

### 3.1 Real 20-Layer `Lfm3VlForConditionalGeneration` Verification (`.venv-rocm-lfm3`, CPU-Only)

| Real-Model Probe (`modeling_lfm3.py` + `modeling_lfm3_vl.py`, `transformers 5.24.1`) | Result | Measured Primary Telemetry |
| :--- | :---: | :--- |
| Real 6 `persistent=False` RoPE buffers (`full_attention_*`, `sliding_attention_*`, `vision_tower.*`) | **PASS** | `0/6` in `state_dict()`, `0/6` tracked by `ModelEMA`, `0/6` in `build_ema_merged_cpu_state_dict` |
| Shared visual prefix (`pack_k=4`) vs independent `K=1` exact FP32 parity (w/ padding & InnerZoom L10/14/18) | **PASS** | `max_diff_ptr=2.91e-7`, `max_diff_act=1.28e-6`, `max_diff_pt=1.91e-6`, `max_diff_sub=0.00e+00` |
| Selective AC (`lm_every3`: `7/20` LM layers, `vis_ckpt=False`) + `shared_visual_prefix=True` + InnerZoom + BF16 2-step SFT + EMA | **PASS** | Finite loss/grads, zero ShortConv/hook errors |
| `build_stationary_grpo_ref` post-AC/InnerZoom on real `Lfm3VlForConditionalGeneration` | **PASS** | `any_grad_enabled=False`, clean shared-prefix forward |
| `_export_from_cpu_dicts` (`from_pretrained` + frozen `embed_tokens`/`lm_head`, single-shard & 6-shard) -> `load_warm_start_bundle(strict_heads=True)` + `load_simcc_aux_head(strict=True)` | **PASS** | `num_keys=266, max_abs_diff=0.0, passed=True`, `bb_miss=[]`, `h_miss=[]`, `h_unexp=[]` |
| Real 20L (128k vocab, `M=1008`) `[EVAL-1A/B/C]` via `eval_stage_a.build_real_two_stage_predict_fns` (FHD / 4K / 32:9 UW) | **PASS** | `FHD(uw=F,p3=F,3s=F)`, `4K(uw=F,p3=T,3s=T)`, `32:9_UW(uw=T,p3=T,3s=T,esc=T)`, all coords finite in `[0, 1000]` |

### 3.2 Launch-Command Verification Table (`docs/EXEC_70PLUS_SEARCH_R2.md`)

| Command | CLI Parse + Direct `_train_run` Guard | `hbm_preflight.py` (`T_q=32`) | `#907` & BF16 E2E Status | Launch Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **`[G4-1]` SFT (`96G G4`, `b=(8,16) ac=off`, FP32 GPU EMA `0.995`)** | **PASS** (`lr=5e-5`, `mpr=3.0`, `synth=0.25`, `zoom=0.25`, `filter=True`) | **`50.09 / 86.4 GiB`** (`ok=True`, `+36.3 GiB`) | `R5-P0-1` & `R5-P2-1` CLOSED; BF16 E2E + EMA mid-eval/restore + atomic export PASS | **`GO`** |
| **`[G4-2]` GRPO (`96G G4`, `b=(8,16) ac=off`, `ema_decay=0.0`, offline ref)** | **PASS** (`lr=2e-5`, `vis=5e-6`, `mpr=3.0`, `synth=0.25`, `zoom=0.25`, `filter=True`) | **`43.92 / 86.4 GiB`** (`ok=True`, `+42.5 GiB`) | BF16 GRPO warm-start (`0` missing, `freeze=0`), OfflineRef hit+miss w/ `aepo_dynamic_kl=True` & 2 PPO epochs PASS | **`GO`** |
| **`[H100-1]` SFT (`80G H100`, `b=(8,16) ac=off`, FP32 GPU EMA `0.995`)** | **PASS** (`lr=5e-5`, `mpr=3.0`, `synth=0.25`, `zoom=0.25`, `filter=True`) | **`50.09 / 72.0 GiB`** (`ok=True`, `+21.9 GiB`) | Identical `#907` & BF16 E2E PASS | **`GO`** |
| **Unsafe OOM (`H100 16:32:noac`, `G4 24:48:noac`, `A100-40G`, `V6E`)** | **PASS** | **`ok=False` (`4/4` rejected)** | Fail-closed enforced | **CORRECTLY BLOCKED** |
| **`[EVAL-1A/B/C]` (`v12-top2-zoom` / `three-stage` / `ground-cascade`)** | **PASS** (`3/3`, exclusive enforced) | N/A (eval) | Strict `load_unified_action_heads` + `load_simcc_aux_head` + BF16 FHD/4K/32:9 UW PASS | **`GO`** |

---

## 4. Test Contract, Adversarial Mutants & Null-Sanity Proof

Implemented and executed live in [audit_6plane_r6_go.py](training/tests/audit_6plane_r6_go.py):
- **Preconditions:** CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`), `not torch.is_autocast_enabled()`, deterministic seeds, zero production edits.
- **Invariants:** Persistent-only `ModelEMA` (`fp32`/`bf16`, root+nested `_orig_mod`) + strict export/reload parity (`max_tol=0.0`); direct `_train_run` & `--winner-cfg-json` fail-closed v12 guards; mid-eval EMA apply/restore + best-vs-final atomic overwrite + `merge_report.json` update; full BF16 SFT -> EMA -> GRPO (OfflineRef hit & miss + dynamic KL + 2 PPO epochs) -> `[EVAL-1A/B/C]`; HBM preflight acceptance/rejection.
- **3 Adversarial Mutants + 2 Null-Sanity Controls (`5/5` verified):**
  1. **`R5-P0-1` regression mutant:** `_RegressedLeakyEMA` injecting `persistent=False` RoPE & `_bins_x`/`_bins_y` buffers causes naive export to FAIL `verify_exact_reload_parity` (`AssertionError: reload key-set mismatch`) and `load_simcc_aux_head` (`RuntimeError: Unexpected key`), whereas patched `build_ema_merged_cpu_state_dict` blocks them cleanly.
  2. **`R5-P2-1` regression mutant:** Disabling `validate_train_run_v12_cfg` lets `lr_llm=1e-3 / ema_decay=0.995 / max_pack_weight_ratio=None` GRPO slip past to HBM check, whereas real `_train_run` rejects it with `ValueError`.
  3. **Dynamic KL skip mutant:** Calling `run_stage_a_grpo_step(..., ref_pointer_logits=None, skip_kl=False)` with `aepo_dynamic_kl=True` raises `ValueError` fail-closed (proving `skip_kl=True` on uncached misses is actively exercised).
  4. **Null-sanity controls:** Uniform zero logits yield exact `CE == log(P)` (`5.3375` for `P=208`, `6.9157` for `P=1008`); shifted targets drop hit rate `32/32 -> 0/32`.

---

## 5. Executed Verification Checks & Live Physics Telemetry

| Command | Result | Elapsed / Throughput | Peak RSS |
| :--- | :--- | :--- | ---: |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/python training/tests/audit_6plane_r6_go.py` | **PASS `6/6` (`0` warnings)** | `3.31s` (`5.00s` proc; `1.81 probes/s`) | `604.2 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r6_go.py -v --tb=short -W error` | **PASS `6 passed` (`0` warnings)** | `3.84s` (`5.19s` proc; `1.56 probes/s`) | `606.6 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/audit_6plane_r1.py training/tests/audit_6plane_r2.py training/tests/audit_6plane_r3_final.py training/tests/audit_6plane_r4_go.py training/tests/audit_6plane_r5_final.py training/tests/test_r5_stage11_ema_persistent.py -q -rs --tb=short` | **PASS `67 passed, 0 failed`** (`1` legacy R1 warning) | `49.16s` (`50.60s` proc; `1.36 tests/s`) | `698.9 MiB` |
| `HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 training/.venv/bin/pytest training/tests/ -q -rs --tb=short` *(all auto-discovered `test_*.py`, incl. 5 Stage-11 tests)* | **PASS `287 passed, 3 skipped, 0 failed`** (`2` legacy v11 warnings) | `73.30s` (`75.32s` proc; `3.92 tests/s`) | `984.2 MiB` |
| Real 20-layer `Lfm3VlForConditionalGeneration` probes (`.venv-rocm-lfm3`, `transformers 5.24.1`, CPU-only: FP32 shared-prefix parity, AC `lm_every3`, GRPO ref, single/6-shard export, 128k-vocab `M=1008` `[EVAL-1A/B/C]`) | **PASS** (`_export_from_cpu_dicts` exact launch path PASS; latent `export_stage_a_v2_bundle` CPU failure logged as `R6-P2-1`) | `46s` + `158s` | `<= 1.2 GiB` |
| **Combined Non-Overlapping Repo Total (`287 + 62 + 6`)** | **`355 passed, 3 skipped, 0 failed`** | - | **`984.2 MiB` (`<= 12 GiB`)** |
| Stray process & read-only production check | **`stray_procs = 0`, `0` production files modified** | instant | - |

- **3 skipped auto-discovered tests:** `test_prune_and_distill.py:257` (no local `stage_a_v5` ckpt), `test_v11_adversarial_gfx1151.py:196` (requires ROCm/CUDA GPU), `test_v9_diet_and_stack.py:339` (no local `stage_a_v8` ckpt).
- **Not exercised:** live CUDA/Blackwell/H100 `torch.compile` and HBM telemetry, real 2B `LFM3-VL-2B` full weight downloads/fine-tuning, real `flowz13` `8060S` Vulkan latency measurements, and external 2026 arXiv/HF/ModelScope network verification.
