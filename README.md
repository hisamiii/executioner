# executioner

**Work in Progress (active development).** Research code, not production software. APIs, training scripts, and runtime interfaces change without notice. Model weights, checkpoints, and datasets are not included.

Thesis: split fast local visuomotor execution from asynchronous frontier planning and verification. The local motor is a 1-step pointer GUI-grounding model (`LFM3-VL-2B` on Loom/HRX) plus zero-copy Wayland DMA-BUF capture and a delta-patch runtime, designed for 60+ Hz desktop control on consumer hardware (`flowz13`, Radeon 8060S `gfx1151`, 30 GiB unified RAM, `niri` Wayland). Measured overlapped runtime p50 is **14.874-15.725 ms (63.6-67.2 Hz)** for runtime v1 without action heads and **15.916-16.022 ms (62.8-62.4 Hz)** for runtime v2 with live FP16 action heads (mock weights); serial end-to-end v2 `M=32` is **16.879 ms (59.2 Hz)**. Hard memory cap is 18 GiB; measured total is 3.09-3.10 GiB.

Current focus is Stage A grounding. `v10_grpo` is the active best checkpoint (zero-leakage): **40.80% ScreenSpot-Pro (645/1581) / 87.42% ScreenSpot-v2 (1112/1272)** on the full 2,853 pipeline. It passes both kill gates (`>=75%` v2, `>=40%` Pro) but still trails stock `LFM3-VL-2B` on Pro (`49.3%` no-think / `55.5%` think, native-resolution multi-token AR at 2k-8k tokens). `v11` regressed and is kept off default. A `v12` pipeline is designed and audited; it has not been trained yet.

## Core architecture

- **3-tier control loop (`SPEC.md`)**: Judge (frontier planner, escalation oracle), Jury (async lookahead/watchdog on compressed keyframes), Executioner (local 60 Hz visuomotor motor).
- **Local model**: `LFM3-VL-2B` (`1.73B` backbone, `164M` 14-layer hybrid 8x `3x3` conv2d + 6x GQA vision encoder, 13x `k=7` shortconv + 5x SWA-256 + 6x global attention, 24 layers, `d_model=2048`). Runtime v2 uses `LFM3-VL-2B-QAD-Q4_0` (`993 MiB`) on `loom-serve`/HRX plus `VisionVK` `Q8_0` dirty-crop vision encode.
- **Zero-copy capture**: `ext-image-copy-capture-v1` + `linux-dmabuf-v1` from live `niri` into Vulkan `crop_diff_patch.spv`, which computes a dirty bounding box padded to 32 px multiples and feeds an `M=32` (`128x256`, 44.0 GFLOPs) or `M=64` (`256x256`, 88.9 GFLOPs) crop into `mmproj`. Dirty crops are always 32-token aligned for Loom's fast prefill kernel.
- **Tool-less action heads**: FP16 safetensors sidecar (`22` tensors, `6,936,099` params, `13.23 MiB`) with direct spatial pointer (`<ACT>` over vision patches plus sub-patch `(dx, dy)` MLP), continuous `mouse_delta`, 16-bit `hid_bitmask`, `$S0..$S7` string-slot typing, and 6-class `state_transition`. No JSON or MCP decode in the motor loop.
- **Host path**: dry-run HID ring buffer; real `/dev/uinput` writes are not exercised in this repo. Ratio checks and reversible-action gating live in the Jury/Judge layers per `SPEC.md`.

## Verified runtime latency (`flowz13` 8060S)

### Runtime v2 `M=32` serial end-to-end (`BENCH_RUNTIME_V2.md`, 4 threads, `n=100`)

| Stage | p50 | p95 | Notes |
|---|---:|---:|---|
| `niri` persistent poll (`fresh=0`) | 0.0016 ms | 0.0034 ms | idle screen |
| `diff+slice` GPU | 0.0989 ms | 0.1017 ms | `overview_slice.spv` |
| `VisionVK Q8_0` GPU | 4.410 ms | 4.516 ms | dirty-crop vision encoder |
| Fused `diff+slice+vis` wall | 4.681 ms | 4.824 ms | |
| `motor_hist_enc` (CPU) | 0.1448 ms | 0.2245 ms | 23-dim motor history |
| `LoomBridge` `h2d` inject | 0.027 ms | 0.031 ms | |
| `LoomBridge pp32+tg1` | 11.619 ms | 11.740 ms | `LFM3-VL-2B` prefill + `<ACT>` |
| hidden read + RMSNorm | 0.1601 ms | 0.3562 ms | AVX-512F, `eps=1e-5` |
| `action_heads step1` | 0.1682 ms | 0.3076 ms | FP16 sidecar |
| dry-run HID pipe | 0.0039 ms | 0.0070 ms | never opens `/dev/uinput` |
| **Total serial E2E** | **16.879 ms (59.2 Hz)** | **17.310 ms** | `M=32` |
| Total serial E2E `M=64` | 23.437 ms (42.7 Hz) | 23.971 ms | `n=60` |

### Concurrent 1-tick overlap and memory

| Run | Mode | p50 | p95 | p99 | Hz p50 | Memory (`RSS+VRAM+GTT`) |
|---|---|---:|---:|---:|---:|---:|
| v1 overlap, no heads (`n=60`) | `VisionVK || LoomBridge` | 14.874-15.725 ms | - | - | 63.6-67.2 | 3.08 GiB |
| v2 `task-106` (`n=60`, 4t) | + heads + dry-run HID | 16.022 ms | 16.540 ms | 17.131 ms | 62.4 | 3.10 GiB |
| v2 `task-123` (`n=100`, 4t) | + AVX-512 RMSNorm | 15.916 ms | 19.041 ms | 21.436 ms | 62.8 | 3.09 GiB |
| v2 `task-110` (`n=60`, 8t) | pre-AVX512 norm | 16.010 ms | 16.904 ms | 22.608 ms | 62.5 | 3.10 GiB |

Memory cap: 18 GiB. Measured total 3.09-3.10 GiB (`RSS 547.3-553.6 MiB`, `VRAM 503.5 MiB`, `GTT 2118.1 MiB`). Action head parity vs PyTorch: `max_abs_diff` `1.058e-6` to `1.431e-6` across `M=32/64/208`; `subpatch_xy=0.00e+00`; `pointer_attn<=3.73e-9`; crop-to-screen roundtrip max error `0.000061 px` unit and `0.000458-0.000473` live norm1000.

### Capture, preprocess, and backbone anchors

- Live `niri` DMA-BUF + `crop_diff_patch.spv`: **0.327 ms p50 / 0.376 ms p95 / 0.518 ms p99** end-to-end, GPU timestamp `16.8 us`, `2,727.8 Hz` capture; idle screen emits 0 frames.
- Synthetic Vulkan crop+diff `2560x1600`: `0.0389 ms` p50 wall; isolated `uinput` no-op write `0.0002 ms` p50.
- Loom/HRX `LFM3-VL-2B-Q4_K_M`: `pp32+tg1 = 10.92 ms` (91.6 Hz), `pp64+tg1 = 13.67 ms` (73.2 Hz), `pp208+tg1 = 38.96 ms`, decode `174.8 tok/s` (`5.72 ms/tok`). 32-token alignment is mandatory; unaligned `pp16` is 41% slower.
- Runtime v2 `M=32` action heads live latency `0.148-0.188 ms` p50 vs standalone hot-cache `0.0431 ms` (8t) / `0.0664 ms` (4t); the gap is `pthread_cond_wait` wakeup after the 11.6 ms LLM forward.

## Grounding eval (zero-leakage)

| Model / run | Eval mode | ScreenSpot-Pro | ScreenSpot-v2 | Notes |
|---|---|---:|---:|---|
| `v5` | untouched `final_test`, `fused_local` | 26.41% | 79.34% | early baseline |
| `v8` | untouched `final_test`, `fused_local` | 29.60% | 83.41% | `v8` 3-stage `30.11%` in research note |
| `v9` mid (`opt=505`) | `s3` | 39.44% | 84.35% | reclaimed mid-run, pivoted to `v10` |
| **`v10_grpo`** | full `2,853` pipeline, `fused_local` | **40.80% (645/1581)** | **87.42% (1112/1272)** | active best; both kill gates pass |
| `v10_grpo` | untouched `final_test`, `fused_local` | 40.65% (585/1439) | 87.47% | |
| `v10_grpo` | standalone `--use-local-3x3`, `2,853` | 40.16% (635/1581) | 88.05% (1120/1272) | best standalone v2 |
| `v10_grpo` | standalone `fused_local`, `2,853` | 39.28% (621/1581) | 87.74% (1116/1272) | |
| `v10_grpo` | standalone 2-pass `s1_ptr -> 0.35x M=1008` | 38.71% | 85.85% | |
| `v11 SFT` | full `2,853` pipeline, `fused_local` | 36.05% (570/1581) | 84.04% (1069/1272) | -4.75pp / -3.38pp vs `v10_grpo` |
| `v11 GRPO` | full `2,853` pipeline, `fused_local` | 35.04% (554/1581) | 83.88% (1067/1272) | -5.76pp / -3.54pp vs `v10_grpo` |
| `v11 GRPO` | standalone `--use-local-3x3`, `2,853` | 35.29% (558/1581) | 83.96% (1068/1272) | |
| stock `LFM3-VL-2B` no-think | native res, AR coords, 2k-8k tokens | 49.3% | D/M/W 95.5 / 91.6 / 89.7 | official HF card |
| stock `LFM3-VL-2B` think | native res + CoT | 55.5% | D/M/W 94.6 / 92.2 / 89.9 | official HF card |

`v10_grpo` slices: Pro tiny `<25px` 39.20% (345/880), icon 27.32%, text 49.13%, macOS 47.85% / Windows 36.46% / Linux 36.00%. `v11 GRPO` regressions vs `v10_grpo`: text -8.80pp (49.13 -> 40.33), macOS -9.94pp (47.85 -> 37.91), icons -0.83pp (27.32 -> 26.49).

Comparison caveat: this is not apples-to-apples. Stock `LFM3-VL-2B` runs native-resolution multi-token AR coordinates at 2k-8k tokens. Executioner runs a 1-step pointer at `M=1008` (`768x1344`) single forward or 3-stage pipeline to stay near the 14.87 ms runtime budget. On Pro, `v10_grpo` trails stock no-think by -8.5pp and stock think by -14.7pp.

![executioner grounding and runtime summary](docs/latency_vs_accuracy.png)

## Honest failure analysis and active v12 fix

### Why `v10_grpo` still trails stock `LFM3-VL-2B` on Pro

- **Resolution vs latency**: `M=1008` (`768x1344`) compresses a 4K screen by about 8x; tiny 12 px CAD/IDE icons vanish. `v10_grpo` forensics (`n=1,581`): global semantic miss outside the `0.35x` crop is **36.31% (574/1581)**; conditional in-crop accuracy is `60.18%` (39.82% miss inside crop); `s1_ptr` is `14.11%` vs patch `r@1 30.23%`; top-K patch headroom is `r@3 41.81%`, `r@5 46.74%`; tiny `<500 px^2` is `22.27%` on `0.35x`; confidence slice `Q1` reaches `71.84%` while `Q4/Q5` stay `18.0-18.7%`.
- **Packer bug**: `v10_manifest.json` dropped all Windows (`71.73 GB`), Aria-UI (`14.48 GB`), and GUI-360 (`112.25 GB`) desktop bboxes (`0` images kept; 180 GB disk cap plus parser mismatch). `v10` trained on only **2,058 unique desktop bbox images** (`11.9%` bbox vs `88.1%` point-only `aguvis` + `uground`), with `0` synthetic Pro-UI CAD/DAW/IDE images. `v10_sft` also saw only about `19` optimizer steps at `M=1008` (progressive switch at `opt=668`, exported `best_opt=687`), and `v10_grpo` ran with `stage1_m1008_zoom_prob=0.0`.

### Why `v11` regressed (`40.80% -> 35.04%` Pro)

1. **Checkpoint-export bug (-3.69pp immediate)**: `training/stage_a/train_loop.py` stored `sel_score = 0.7 * bal_s2 + 0.3 * pro_s1_acc` (about 0.506) but returned raw `bal_s3` (about 0.610), so the comparison `0.5061 > 0.6100` was always false. Peak `opt=0420` (`41.55%` Pro / `87.83%` v2) was discarded and drifted `opt=0830` (`35.92%` Pro) was exported, poisoning `v11_grpo`'s warm-start. Fixing this also requires top-level `import uuid` in `training/stage_a/export.py`, because `_export_from_cpu_dicts()` calls `uuid.uuid4()` without importing it.
2. **Unfiltered UIA flood and uncapped sampling weight**: `v11` filled `79.7%` of its 602,426-ann cache with raw `gui360` (180k), `os_atlas_windows` (160k), and `aria_ui_desktop` (140k), leaving `2.08%` macOS. `max_pack_weight_ratio` was removed while dense/tiny multipliers stacked to a `9.8x` effective weight. Result: text -8.80pp, macOS -9.94pp, icons flat.
3. **Warm-start shock and dead gates**: `lr_llm` 1.5e-4 -> 2e-4, `vision_lr_mult` 0.30 -> 0.35 (+56% vision LR), `freeze_backbone_steps=0`, 12 randomly initialized `InnerZoom` tensors. Saved `iz_gamma_h=0.000171` and `iz_alpha_l=[0.00077, 0.00268, 0.00237]` because gate scalars were routed to `no_decay` at `0.1 * lr_llm`.
4. **Truncated WSD cooldown**: wall-clock estimate ignored live CPU `ModelEMA.update()` overhead; both runs stopped mid-cooldown at `lr_scale=0.528` (SFT) and `0.453` (GRPO) instead of `0.10`.
5. **Disabled multi-scale and hard negatives**: `fovea_warp_prob > 0` forced `stage1_multiscale_prob=0.0` and `hard_neg_prob=0.0`, starving `pro_s2` (29.60% -> 26.76%).
6. **Dropped compute stack**: `shared_visual_prefix` off, `pack_k` 4 -> 2, `max_text_tokens=32 -> None` (`T_q=141`), `spatial_pack=False`, about `4.05x` more LLM tokens per query.
7. **GRPO anchors and dynamo fallback**: `ema_decay=0.995` over 342 steps pulled weights toward the broken `opt=0830` start; `torch._dynamo` hit `recompile_limit (8)` at `opt=38`.

### Active `v12` fix (designed and audited, not trained)

- **Mandatory pre-flight fixes**: like-for-like checkpoint selection plus `import uuid`; explicit `max_opt_steps` WSD schedule; route `InnerZoom`, `subpatch_offset_head`, and `uncertainty_head` params to `head_adam`; decouple multi-scale/hard negatives from `fovea_warp_prob`; close integration items F6/F7/F13/F17; wire `--use-local-3x3` into `eval_batched.py`.
- **Data**: teacher and box-quality cleaning, activate in-repo Pro-UI `data_factory` (72,857 existing clean annotations; 20,000 images / about 320,000 clean 4K/ultrawide bboxes in about 1.05 h CPU / 7 GiB disk), multi-window desktop compositing, balanced stratified cache with `max_pack_weight_ratio=3.0` and v2 4-hash zero-leakage. `v11` already proved the cache can hold `85.06%` desktop bboxes across 8 sources.
- **Model and RL**: `M=1008` from step 0, rigid `0.35x-0.50x` zoom plus FoveaFocus augmentation in SFT and GRPO, `InnerZoomPointerHead`/subpatch/uncertainty modules (`7/7 training/v12` modules wired live), optional offline native-res teacher soft-heatmap KD (not yet run).
- **Audit status**: 12-stage iterative 6-plane adversarial audit reached `0 P0 / 0 P1` `GO` (`docs/EXEC_AUDIT_6PLANE_R6_GO.md`): `355 passed, 3 skipped, 0 failed`, peak RSS `984.2 MiB`, `108/108` BF16/FP16/FP32 no-autocast head matrix green, `ModelEMA` persistent-only export verified (`max_tol=0.0`, `strict=True`). Launch recipe is in `docs/EXEC_70PLUS_SEARCH_R2.md`; it is not launched and `v12` has no accuracy result yet.

## Current limitations and unverified paths

- **Runtime v2 uses mock FP16 action heads** generated from the training schema, not trained multimodal LoRA plus action-head weights. `LFM3-VL-2B` backbone latencies are real; full trained-model end-to-end latency is not exercised.
- **p99 gap**: `task-106` p99 `17.131 ms` misses 16.67 ms by `+0.46 ms`; `task-123` after back-to-back `M=208`/`M=64` hit `19.041 ms` p95. `BENCH_RUNTIME_V1.md` reports a 60s sustained serial run at `17.615 ms` p50 (`56.8 Hz`), not an overlapped 60s run.
- **Not exercised**: live mutating desktop repaint (bench uses idle `fresh=0`), real `/dev/uinput` HID writes (prohibited), `head_step2.*` (`chunk_k=2`), `motor_tok` injection as `pp33` (kept at `pp32`/`pp64`/`pp208` for alignment), live trained checkpoint in `executionerd_v2`.
- **Stage B/C are not started**: per `SPEC.md`/`STATUS.md`, Stage B (delta-patch visuomotor SFT) and Stage C (online GRPO + Mindustry) are held until Stage A reaches 60-70% `ScreenSpot-Pro`. No OSWorld v2.1, live unseen Mindustry, or long-horizon completion numbers exist yet.
- **Grounding only**: Stage A evaluates `ScreenSpot-Pro` (1,581) and `ScreenSpot-v2` (1,272); no `OSWorld-G` numbers are reported yet.
- **Public snapshot omissions**: no checkpoints, datasets, generated metrics JSON, UI HTML fixtures, eval suite JSON, or model binaries are included. `STATUS.md` links to `STATUS-HISTORY.md` and `STATUS_ARCHIVE_2026_12.md`, which are omitted because they contain Colab VM IDs and handoff details. Training scripts reference local data and checkpoint paths that must be supplied.
- **No license file has been added yet.** Treat the code as all rights reserved until a license is chosen.

## Next milestones

1. Launch `v12` after approval, using the audited recipe: cleaned cross-OS data, Pro-UI synthesis, `M=1008` from step 0, fixed checkpoint export, proper head optimizer routing, and v2 zero-leakage eval. Report `ScreenSpot-Pro`, `ScreenSpot-v2`, text/icon, platform, and tiny-target slices against `v10_grpo` and stock `LFM3-VL-2B`.
2. Keep `v10_grpo` as a hard regression gate; every new run gets a side-by-side zero-leakage table and untouched `final_test`.
3. Close the runtime p99 gap to below `16.67 ms`: GPU-side action heads to remove hidden readback, CCD0 affinity/pre-wake or persistent overlap threads to remove per-tick `pthread_create`/`join`, then rerun a 60s sustained overlapped test with trained heads.
4. Start Stage B (delta-patch visuomotor and long-horizon SFT) and Stage C (online GRPO and Mindustry) only after Stage A clears `60-70%` Pro: headless Firefox/Chromium and Linux apps via CDP/AT-SPI, DAgger traces, `$S0` slot typing, misclick/modal/destructive-trap perturbations.
5. Add OSWorld v2.1 subset, unseen Mindustry sector, and 60s sustained `flowz13` Hz plus peak memory (`RSS+VRAM+GTT <= 18 GiB`) to the eval ladder, and publish checkpoints only with explicit license and data terms.

## Repository layout

```text
SPEC.md                     3-tier architecture, data policy, training stages, kill gates
STATUS.md                   current best/regression numbers and audit readiness
BENCH_LATENCY.md            Step 0 I/O, backbone floor, fused VLM latency, memory
BENCH_STEP0B.md             live DMA-BUF and Loom/HRX small-prefill latency
BENCH_RUNTIME_V0.md         runtime v0 serial baseline
BENCH_RUNTIME_V1.md         runtime v1 overlap baseline
BENCH_RUNTIME_V2.md         runtime v2 action heads, overlap, memory, parity
BENCH_TEACHER_SHOOTOUT.md   teacher comparison for Stage A/DAgger data
bench_*.c / bench_*.cpp     capture, io_uring, and VLM tick harnesses
crop_diff*.comp             Vulkan dirty-crop and diff shaders
runtime/                    C/Vulkan/C++ runtime, action heads, VisionVK, executionerd v0-v2, shaders
training/                   Python training, packing, eval, v12 modules, data_factory and tests (source only)
scripts/                    failure-analysis scripts
docs/                       v12 blueprint, 6-plane audits, 70%+ search recipe, Pro forensics
docs/latency_vs_accuracy.png  grounding and runtime summary chart
```

## Sources and verification

- Runtime and capture numbers: `BENCH_RUNTIME_V2.md`, `BENCH_LATENCY.md`, `BENCH_STEP0B.md`, `BENCH_RUNTIME_V0.md`, `BENCH_RUNTIME_V1.md`, `SPEC.md`.
- Grounding numbers and failure analysis: `STATUS.md`, `docs/EXEC_AUDIT_6PLANE_R6_GO.md`, `docs/V12_60PLUS_BLUEPRINT.md`, `docs/EXEC_70PLUS_SEARCH_R2.md`, `docs/EXEC_PRO_FORENSICS.md`, and the Stage A research notes.
- Audit: source-only copy with personal paths, Colab VM IDs, synthetic test emails, and dummy bearer literals scrubbed; zero files above 1 MB; secret scan passed.
- This publish step did not rerun GPU benchmarks or evals; all numbers are reproduced from the primary logs and reports listed above.
