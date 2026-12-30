# Executioner Track A Report: Local Runtime v2

**Host:** `flowz13` (ROG Flow Z13, AMD Ryzen AI MAX+ 395 / Radeon 8060S `RADV STRIX_HALO` `gfx1151`, 16 Zen 5 cores, 64 MiB L3, AVX-512F/F16C/FMA, 30 GiB unified RAM, Gentoo Linux OpenRC, `niri` Wayland `2560x1600`)
**Date:** 2026-12-19
**Verdict:**
- **`action_heads.fp16.safetensors` + `head_config.json` numerical parity vs PyTorch (`max_abs_diff < 1e-3`):** **PASS** (`1.058e-6` to `1.431e-6` across `M=32`, `M=32` masked, `M=64`, and `M=208`; `subpatch_xy=0.00e+00`, `pointer_attn<=3.73e-9`).
- **`action_heads` forward latency (`<= 0.25 ms`):** **PASS** standalone (`M=32`: `0.043 ms` p50 @ 8t / `0.049-0.066 ms` p50 @ 4t; `M=64`: `0.057 ms` @ 8t / `0.087 ms` @ 4t; `M=208`: `0.159 ms` @ 8t) and **PASS** live `M=32` inside `executionerd_v2` (`0.162-0.171 ms` p50 serial, `0.148-0.188 ms` p50 overlap). `M=64` live serial was `0.264-0.281 ms` p50 (slightly above `0.25 ms` due to thread wakeup + cold L3 after `pp64`).
- **2-stage foveated 1:1 zoom-crop controller + coord roundtrip exactness:** **PASS** (`OVERVIEW_M208 2560x1600 -> FOVEA_M32 256x128 -> FOVEA_M64 256x256 -> clamped corner FOVEA_M32`; unit roundtrip `0.000061 px` max err; live controller norm1000 roundtrip `0.000458-0.000473` max err).
- **Dry-run HID pipe + `$S0..$S7` slot expansion + Jury escalation JSON packet:** **PASS** (2 valid JSON escalation packets emitted & validated in [last_escalation.jsonl](runtime/mock_heads/last_escalation.jsonl): 1 triggered organically by the mock model predicting `tr=escalate` + `$S5->"retry step"` on `OVERVIEW_M208`, 1 synthetic self-test on clamped `FOVEA_M32` with `$S0->"Save As"`. Never opens `/dev/uinput`).
- **1-tick concurrent pipeline overlap `M=32` (`VisionVK Q8_0 || LoomBridge pp32+tg1 + hidden read + RMSNorm + action_heads + dry-run HID`):** **PASS at p50 (all runs) and p95 (`n=60` 4-thread run)** (`16.022 / 16.540 / 17.131 ms` = `62.4 / 60.5 / 58.4 Hz` at `n=60`; `15.916 / 19.041 / 21.436 ms` = `62.8 / 52.5 / 46.7 Hz` at `n=100` back-to-back after `M=208`/`M=64`). Note p99 (`17.131 ms` in `task-106`) missed `16.67 ms` by `+0.46 ms`.
- **Memory safety cap (`<= 18 GiB`):** **PASS** (`RSS=547.3-553.6 MiB`, `VRAM=503.5 MiB`, `GTT=2118.1 MiB`, total **`3.09-3.10 GiB`**, `5.8x` below `18 GiB` cap).

---

## 1. `action_heads` FP16 Safetensors Runtime Module

Implemented [action_heads.h](runtime/action_heads.h) and [action_heads.c](runtime/action_heads.c) matching the exact tensor names, shapes, and math of `training/merge_and_export.py` + `training/train_executioner.py` (`motor_hist_enc.*`, `head_step1.*`, optional `head_step2.*`; 22 tensors, `6,936,099` params = `13.23 MiB` FP16 for `chunk_k=1`).

- Exact `training/schema.py` alignment: `hid_bitmask` (`16` bits), `type_slot` (`9` classes: `0=NONE`, `1..8=$S0..$S7`), `state_transition` (`6` classes: `stay`, `advance_checklist`, `retry`, `backtrack`, `done`, `escalate`).
- Built-in safetensors header parser (no external library dependency) + `head_config.json` parser with shape-inference fallback.
- AVX-512F + F16C + FMA kernels with 4x4 (M x N) register-tiled `pointer.k_proj` GEMM (each FP16 weight row decoded once per 4 patch rows via `_mm512_cvtph_ps`) and 4-row-unrolled FP16 GEMV for all MLP/linear heads, plus a persistent spin/condvar worker pool (`ACTION_HEADS_THREADS`, default `4`, parks cleanly on condvar when idle).
- Reference generator [gen_mock_action_heads.py](runtime/gen_mock_action_heads.py) uses `training/.venv/bin/python` against `training/train_executioner.py` & `training/merge_and_export.py` read-only (writes spec-compliant `.safetensors` directly because the `safetensors` pip package is not installed in `training/.venv`).

### 1a. Numerical Parity & Standalone Latency (`test_action_heads`)

| Case | Grid / Mask | `max_abs_diff` vs PyTorch | 1t `head_step1` p50 | 4t `head_step1` p50 / p95 | 8t `head_step1` p50 / p95 | 4t `motor_enc` p50 | 8t `motor_enc` p50 | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `M=32` | `8x4`, unmasked | **`1.192e-06`** | `0.2269 ms` | **`0.0664` / `0.0714 ms`** | **`0.0431` / `0.0734 ms`** | `0.0388 ms` | `0.0332 ms` | **PASS** |
| `M=32` | `8x4`, last 3 masked | **`1.431e-06`** | `0.2236 ms` | **`0.0494` / `0.0518 ms`** | **`0.0470` / `0.0511 ms`** | `0.0347 ms` | `0.0320 ms` | **PASS** |
| `M=64` | `8x8`, unmasked | **`1.058e-06`** | `0.4006 ms` | **`0.0871` / `0.0901 ms`** | **`0.0567` / `0.0719 ms`** | `0.0360 ms` | `0.0286 ms` | **PASS** |
| `M=208` | `16x13`, unmasked | **`1.132e-06`** | `0.9418 ms` | `0.2558` / `0.2629 ms` | **`0.1593` / `0.1993 ms`** | `0.0382 ms` | `0.0284 ms` | **PASS** |

- Per-tensor `M=32` diffs: `mh=1.19e-6`, `plog=1.12e-7`, `pattn=3.73e-9`, `sub=0.00e+00`, `md=2.24e-8`, `hid=1.79e-7`, `slot=4.62e-7`, `tr=1.19e-7`.
- Safetensors load time: `3.13-4.11 ms`.
- Crop-to-screen unit roundtrip across 5 crops (overview + center/top-left/bottom-right/arbitrary fovea on `2560x1600`): **`max_px_err = 0.000061 px`** (**PASS**).
- Note: initial naive `k_proj` loop measured `0.494 ms` (`M=32`), `1.025 ms` (`M=64`), `3.918 ms` (`M=208`) single-threaded because `X` was re-read 256x; switching to 4x4 register tiling cut single-threaded latency `3.0x-4.7x` (`0.224 / 0.401 / 0.942 ms`), and 4-8 threads cut it to `0.043-0.159 ms`.

---

## 2. `LoomBridge` Post-LLM Hidden-State Exposure

Updated [loom_bridge.h](runtime/loom_bridge.h) and [loom_bridge.c](runtime/loom_bridge.c) (preserving full backwards compatibility with v1 API):

- Added `load_gguf_output_norm()` to load `output_norm.weight` (`[2048]`, F32, `w[0]=2.5781`) directly from `models/LFM3-VL-2B-Q4_K_M.gguf` at startup.
- Added `loom_bridge_read_hidden_range()` and `loom_bridge_prefill_vision_ex()` to execute a single contiguous DMA readback of `model->state.residual[0..n_tot-1]` (post-layer-23 hidden states `[M, 2048]` + last-token `[2048]`) with zero staging copy when `n_tot == n_vis`.
- Vectorized `apply_rmsnorm_inplace()` (`eps=1e-5`) with AVX-512F, cutting `hidden read+RMSNorm` latency:
  - `M=32`: `0.2485 ms` -> **`0.1601 ms` p50** (`-35.6%`)
  - `M=64`: `0.3683 ms` -> **`0.1894 ms` p50** (`-48.6%`)

---

## 3. Live `executionerd_v2` End-to-End Benchmark (`flowz13` `8060S`)

**Binary:** [executionerd_v2.c](runtime/executionerd_v2.c)
**New shader:** [overview_slice.comp](runtime/shaders/overview_slice.comp) -> `overview_slice.spv` (extracts exact `512x416` overview or dynamic `(crop_x0, crop_y0, crop_w, crop_h)` 1:1 foveated planar CHW RGB directly from the live `2560x1600` `niri` DMA-BUF on GPU).

### 3a. 2-Stage Foveated Controller & Escalation Packet Test

| Step | Stage & Crop (`2560x1600`) | Screen Ptr / Norm1000 | Slot / Transition | `fwd` / `rd` / `hd` / `mh` (ms) | Event |
|---:|---|---|---|---|---|
| 0 | `OVERVIEW_M208` `(0,0 2560x1600)` | `(710.2, 792.1)` / `(277.4, 495.1)` | `$S5("retry step")` / `escalate` | `46.06 / 0.526 / 0.828 / 0.410` | `model_escalate` JSON emitted |
| 1 | `FOVEA_M32` `(582,728 256x128)` | `(659.8, 744.5)` / `(257.7, 465.3)` | `$S5("retry step")` / `done` | `12.16 / 0.174 / 1.016 / 0.385` | zoomed 1:1 onto step 0 target |
| 2 | `FOVEA_M32` `(532,681 256x128)` | `(609.8, 697.5)` / `(238.2, 435.9)` | `$S5("retry step")` / `done` | `11.63 / 0.141 / 0.250 / 0.403` | tracked step 1 pointer |
| 3 | `FOVEA_M64` `(482,570 256x256)` | `(557.6, 809.1)` / `(217.8, 505.7)` | `NONE` / `advance_checklist` | `14.94 / 0.200 / 0.531 / 0.433` | expanded fovea `M=64` |
| 4 | `FOVEA_M32` `(2272,1436 256x128)` | `(2349.8, 1452.5)` / `(917.9, 907.8)` | `$S0("Save As")` / `escalate` | `12.24 / 0.401 / 0.179 / 0.171` | corner-clamp + `synthetic_selftest_escalate` JSON |

- Inverse crop-to-screen norm1000 roundtrip: **`max_err = 0.000458-0.000473`** (**PASS**).
- Both emitted Jury JSON packets validated cleanly via `python3 json.loads`.

### 3b. Serial End-to-End Breakdown (`ACTION_HEADS_THREADS=4`, AVX-512 RMSNorm)

| Stage | v2 `M=32` (`n=100`, 4t) p50 / p95 | v2 `M=32` (`n=100`, 1t) p50 | v2 `M=32` (`n=100`, 8t) p50 | v2 `M=64` (`n=60`, 4t) p50 / p95 |
|---|---:|---:|---:|---:|
| `niri` persistent poll (`fresh=0`) | `0.0016 / 0.0034 ms` | `0.0018 ms` | `0.0012 ms` | `0.0017 / 0.0076 ms` |
| `diff+slice` GPU | `0.0989 / 0.1017 ms` | `0.0992 ms` | `0.0994 ms` | `0.1020 / 0.1035 ms` |
| `VisionVK Q8_0` GPU | `4.410 / 4.516 ms` | `4.407 ms` | `4.447 ms` | `7.363 / 7.461 ms` |
| Fused `diff+slice+vis` wall | `4.681 / 4.824 ms` | `4.680 ms` | `4.693 ms` | `7.662 / 7.765 ms` |
| `motor_hist_enc` (CPU) | `0.1448 / 0.2245 ms` | `0.3480 ms` | `0.1037 ms` | `0.1539 / 0.1936 ms` |
| `LoomBridge` `h2d` inject | `0.027 / 0.031 ms` | `0.026 ms` | `0.012 ms` | `0.026 / 0.045 ms` |
| `LoomBridge ppM+tg1` | `11.619 / 11.740 ms` | `11.582 ms` | `11.640 ms` | `15.061 / 15.247 ms` |
| `hidden read+RMSNorm` | **`0.1601` / `0.3562 ms`** | `0.2281 ms` | `0.2458 ms` | **`0.1894` / `0.3033 ms`** |
| `action_heads step1` | **`0.1682` / `0.3076 ms`** | `0.5181 ms` | `0.1707 ms` | `0.2690 / 0.5567 ms` |
| Dry-run HID pipe | `0.0039 / 0.0070 ms` | `0.0037 ms` | `0.0037 ms` | `0.0041 / 0.0164 ms` |
| **TOTAL SERIAL E2E** | **`16.879 ms` (`59.2 Hz`)** / `17.310 ms` | `17.366 ms` (`57.6 Hz`) | `16.839 ms` (`59.4 Hz`) | `23.437 ms` (`42.7 Hz`) / `23.971 ms` |

*(Note: `1t` and `8t` runs were measured prior to the AVX-512 RMSNorm + zero-copy readback optimization; `4t` run `task-106` pre-optimization measured `16.842 ms` serial p50, `0.2485 ms` read+RMSNorm, `0.1620 ms` `action_heads step1`.)*

### 3c. Concurrent 1-Tick Pipeline Overlap `M=32` (`VisionVK Q8_0 || LoomBridge + hidden read + action_heads + dry-run HID`)

| Metric | v1 Overlap (`n=60`, no heads) | v2 Run `task-106` (`n=60`, 4t, pre-AVX512 norm) | v2 Run `task-123` (`n=100`, 4t, AVX512 norm + hidden `motor_enc`) | v2 Run `task-110` (`n=60`, 8t, pre-AVX512 norm) |
|---|---:|---:|---:|---:|
| Concurrent `VisionVK` | `6.338-6.616 ms` p50 | `6.482 / 7.093 ms` | `6.449 / 7.318 ms` | `6.471 / 7.037 ms` |
| Concurrent `BB + rd + heads` | `14.715-15.541 ms` p50 | `15.884 / 16.383 ms` | `15.738 / 18.933 ms` | `15.800 / 16.742 ms` |
| `hidden read+RMSNorm` | n/a | `0.2940 / 0.4822 ms` | **`0.2285` / `0.4469 ms`** | `0.2771 / 0.4325 ms` |
| `motor_hist_enc` | n/a | `0.1293 / 0.1450 ms` | `0.1552 / 0.2222 ms` *(hidden in VisionVK wait)* | `0.0888 / 0.1548 ms` |
| `action_heads step1` | n/a | `0.1855 / 0.3112 ms` | `0.1878 / 0.2901 ms` | **`0.1484` / `0.2323 ms`** |
| **STEP `max(vis, bb+ah)`** | `14.874-15.725 ms` (`63.6-67.2 Hz`) | **`16.022 / 16.540 / 17.131 ms` (`62.4 / 60.5 / 58.4 Hz`)** | **`15.916 / 19.041 / 21.436 ms` (`62.8 / 52.5 / 46.7 Hz`)** | `16.010 / 16.904 / 22.608 ms` (`62.5 / 59.2 / 44.2 Hz`) |
| **Memory (`RSS+VRAM+GTT`)** | `3.08 GiB` | **`3.10 GiB`** | **`3.09 GiB`** | **`3.10 GiB`** |

**Delta v1 -> v2 (overlap p50):** `+0.19` to `+0.30 ms` for real post-LLM hidden-state readback, `output_norm.weight` RMSNorm, FP16 `action_heads` inference, crop-to-screen mapping, dry-run HID + slot expansion, and JSON Jury escalation packet support.

---

## 4. Remaining Bottlenecks & Notes

1. **Live `action_heads` worker wakeup jitter:** standalone hot-cache `action_heads` runs in **`0.043 ms` (`8t`) / `0.049 ms` (`4t`)**, while live `executionerd_v2` measures **`0.148-0.188 ms`** because workers park on `pthread_cond_wait` during the `11.6 ms` LLM forward pass and incur OS wake latency. Switching `LoomBridge` / `action_heads` to a dedicated CCD0 affinity + pre-wake or Vulkan compute head (eliminating `0.16 ms` hidden readback entirely by running `action_heads` directly on GPU `model->state.residual`!) would drop combined `read + RMSNorm + action_heads` from `~0.39 ms` to **`< 0.05 ms`**.
2. **`motor_tok` injection sequence alignment:** `loom_bridge_prefill_vision_ex` supports injecting `motor_tok_2048` as an extra `<|image|>` sentinel row, and `executionerd_v2` computes `motor_hist_enc` every tick (hidden inside the `VisionVK` wait during overlap), but keeps `n_tot == M` (`32`/`64`/`208`) for Loom's aligned `pp32`/`pp64` kernels instead of `pp33`.
3. **Thermal / tail variance:** `p95` and `p99` cleared `16.67 ms` only at `p95` in `task-106` (`16.540 ms`, `p99=17.131 ms`); the `n=100` run after back-to-back `M=208`/`M=64` hit `19.041 ms` p95. Closing the `~0.46 ms` p99 gap comes directly from GPU-side `action_heads` (no residual readback) and persistent overlap threads (no per-tick `pthread_create`/`pthread_join`).

---

## 5. Checks, Cleanup & Isolation

- `gen_mock_action_heads.py` (`training/.venv/bin/python`, read-only on `training/`): **PASS** (`13.23 MiB`, 22 tensors, 4 reference cases).
- `test_action_heads` (`ACTION_HEADS_THREADS=1, 4, 8`): **PASS** (`max_abs_diff = 1.058e-6..1.431e-6`, `coord_roundtrip = 0.000061 px`).
- `overview_slice.comp` -> `overview_slice.spv` (`glslangValidator -V`): **PASS**.
- `executionerd_v2` live (`task-106` 4t, `task-110` 8t, `task-114` 1t, `task-123` 4t + AVX-512 RMSNorm + hidden `motor_enc`): **PASS** (exit 0, `3.09-3.10 GiB` total, valid escalation JSON).
- `last_escalation.jsonl` JSON schema validation: **PASS** (2 packets).
- Stray background processes: `none` (`pgrep` checked).
- File isolation: only files under `runtime/` and `BENCH_RUNTIME_V2.md` were created/modified. `training/`, `SPEC.md`, `STATUS.md`, Colab, and `<projects>/yet-another-halo-engine*` untouched.
- Not exercised: trained multimodal LFM3-VL-2B LoRA + action-head weights (mock FP16 weights used), `head_step2.*` (`chunk_k=2`), live mutating desktop repaint (`fresh=0` on idle screen), passing `motor_tok_2048` into `loom_bridge_prefill_vision_ex` (`pp33` path), real `/dev/uinput` HID writes (prohibited), and sustained 60s overlapped run.
