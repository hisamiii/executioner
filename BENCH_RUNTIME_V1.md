# Executioner Track A Report: Local Runtime v1

**Host:** `flowz13` (ROG Flow Z13, AMD Radeon 8060S / `RADV STRIX_HALO` `gfx1151`, 30 GiB unified RAM, Gentoo Linux OpenRC, `niri` Wayland `2560x1600`)
**Date:** 2026-12-19
**Verdict:**
- **Real raw float vision-embedding injection (in-process `LFM3-VL-2B-loom`):** **PASS** (deterministic `cos=1.000000`, `l2=0.000000`; distinct crops flip hidden states and top-1 tokens: `A vs B cos=0.594609 l2=7.9354`, `A vs C cos=0.252692 l2=10.6834 tok=124900 vs 34`, `A vs text cos=0.083992 l2=10.8673 tok=124900 vs 0`).
- **VisionVK Q8_0 numerical parity vs `llama.cpp` `mtmd` F16 (`>= 0.995`):** **PASS** (`M=32: 0.999313`, `M=64: 0.998092`, `M=208: 0.997048`).
- **VisionVK Q8_0 `M=32` latency target (`<= 3.5 ms` GPU):** **FAIL** (`4.466 ms` GPU standalone, `4.367-4.579 ms` live; improved `-1.67 ms` / `1.37x` vs F16 `6.136 ms`, weights shrunk `361.43 -> 193.62 MiB`).
- **Strict serial e2e gate (`<= 16.67 ms` / `>= 60 Hz`):** **BORDERLINE / FAIL sustained** (`16.664 ms` p50 / `60.0 Hz` Run 1 `n=100` PASS by `0.006 ms`; `16.911 ms` p50 / `59.1 Hz` Run 2 `n=100` FAIL by `+0.24 ms`; `60.0s` sustained `n=3355`: `17.615 ms` p50 / `56.8 Hz` / `55.91 Hz` avg FAIL by `+0.95 ms`).
- **1-tick concurrent pipeline overlap (`VisionVK Q8_0 || LoomBridge pp32+tg1`):** **PASS at p50, p95, and p99** (`14.874 / 15.267 / 15.561 ms` = `67.2 / 65.5 / 64.3 Hz` Run 1; `15.725 / 16.031 / 16.182 ms` = `63.6 / 62.4 / 61.8 Hz` Run 2).
- **Memory safety cap (`<= 18 GiB`):** **PASS** (`RSS=533.4 MiB`, `VRAM=503.5 MiB`, `GTT=2116.1 MiB`, total `RSS+VRAM+GTT = 3.08 GiB`).

---

## 1. VisionVK Q8_0 Implementation & Parity

Added split-layout `Q8_0` loading (`int8 qs[N, K]` 256-byte aligned + `fp16 ds[N, K/32]` 256-byte aligned) and Vulkan shaders under [runtime/shaders/](runtime/shaders/) (`gemm_q8_fast.comp`, `gemm_q8_small.comp`, `gemm_q8_direct.comp`, `gemm_q8_fast3.comp`, `gemm_q8_dot4.comp`, `quant_act_q8.comp`) in [vision_vk.c](runtime/vision_vk.c). Standalone dequant throughput (`bitfieldExtract` -> `float16_t * d`) measured `0.911 ms` = `244.6 GB/s` on 200 MiB.

Benchmarked via [bench_vision_q8.c](runtime/bench_vision_q8.c) (`n_warmup=20`, `n_runs=60`) against `llama.cpp` Vulkan `mtmd` F16 reference binaries (`ref_*.bin`):

| Budget / Crop | F16 v3 GPU p50 | Q8_0 GPU p50 / p95 | Q8_0 Wall p50 / p95 | Speedup vs F16 | `cos_sim` | `max_abs` | `mean_abs` | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`M=32`** (`128x256`, 128 patches) | `6.136 ms` | **`4.466` / `4.583 ms`** | **`4.508` / `4.626 ms`** | **1.37x** | **`0.999313`** | `0.022924` | `0.000857` | **PASS** |
| **`M=64`** (`256x256`, 256 patches) | `8.228 ms` | **`7.280` / `7.340 ms`** | **`7.355` / `7.423 ms`** | **1.13x** | **`0.998092`** | `0.060005` | `0.001027` | **PASS** |
| **`M=208`** (`512x416`, 832 patches) | `27.191 ms` | **`27.670` / `30.326 ms`** | **`28.344` / `31.319 ms`** | 0.98x | **`0.997048`** | `0.069635` | `0.001142` | **PASS** |

- Weight footprint: `193.62 MiB` (down from `361.43 MiB` F16, `-46.4%`). Scratch: `46.00 MiB`. Total VisionVK: `239.62 MiB`.
- Rejected/slower kernel experiments measured on real hardware:
  - `gemm_q8_dot4.comp` (`dotPacked4x8EXT`): `3.644 ms` cold-DRAM 14-layer sum vs `2.354 ms` for `gemm_q8_fast` WMMA (`1.55x` slower; RDNA3.5 FP16 WMMA dominates `dot4`).
  - `gemm_q8_fast3.comp` (`BK=32`): `5.420 ms` `M=32` (doubled K-loop barriers).
  - `gemm_q8_fast.comp` v2 register prefetch (`pa[4]`): `4.801 ms` `M=32` (higher VGPR pressure); retained `gemm_q8_direct.spv` (`64x16_2x1_2x1`, zero workgroup barriers in K-loop) for `M=32` (`4.466 ms`) and `gemm_q8_fast` (`128x64`) for `M > 128`.
  - `gemm_q8_direct` `64x32` on `M=208` regressed `27.67 -> 36.18 ms`; reverted to `128x64`.
- Note: `M=208` reached `23.647 ms` GPU in one configuration (`gemm_q8_direct` `128x64` without `M=32` tuning). A dedicated shape-split table can recover that `-4.0 ms` on full-frame refreshes.

---

## 2. In-Process `LoomBridge` & Real Raw Vision-Embedding Injection

Built [loom_bridge.h](runtime/loom_bridge.h), [loom_bridge.c](runtime/loom_bridge.c), and [build_bridge.sh](runtime/build_bridge.sh), linking directly against the pre-built static archives in `build-loom-serve/` (zero changes to `hrx-system-4804/`, `loom-port/`, `models/LFM3-VL-2B-loom/`, or `<projects>/yet-another-halo-engine*`).

- Local overlay under `runtime/lfm3_vision_overlay/`: symlinks all files from `models/LFM3-VL-2B-loom/` (with a fixed symlink to `models/LFM3-VL-2B-Q4_K_M.gguf` because the original repo-rename symlink still pointed to `helix-desktop`) and adds a 3-line guard to `@llm.embedding.ordinary_f32_kernel` in `program/model.loom`: skip overwriting `%residual[row]` when `id_word == 125030` (native `<|image|>` token ID in `tokenizer.json`).
- Injection path: `loom_runtime_execution_transfer` writes raw `float[M, 2048]` directly into `model->state.residual` on the model timeline (zero CPU wait before dispatch), then invokes `loom_serve_text_row_prefill` with `M` sentinel `125030` IDs.
- Verified with [test_vision_inject.c](runtime/test_vision_inject.c):

| Comparison | `cos_sim` | `L2 diff` | Top-1 Token |
|---|---:|---:|---|
| Input VisionVK `emb_a` vs `emb_b` (distinct UI crops) | `0.632341` | `7.2791` | n/a |
| Input VisionVK `emb_a` vs `emb_c` (UI vs solid dark) | `0.349095` | `8.4590` | n/a |
| **Determinism (`h_a` vs `h_a'`)** | **`1.000000`** | **`0.000000`** | **`124900` == `124900`** |
| **Distinct UI crops (`h_a` vs `h_b`)** | **`0.594609`** | **`7.9354`** | `124900` vs `124900` |
| **UI crop vs dark frame (`h_a` vs `h_c`)** | **`0.252692`** | **`10.6834`** | **`124900` vs `34`** |
| **UI crop vs text tokens (`h_a` vs `h_txt`)** | **`0.083992`** | **`10.8673`** | **`124900` vs `0`** |

- Standalone in-process `LoomBridge` latency (`n=50`, cold load `6.02 s`):
  - `h2d` inject `M=32`: **`0.043 ms` p50 / `0.054 ms` p95**
  - `pp32+tg1` fwd: **`11.556 ms` p50 / `12.023 ms` p95** (vs `13.043 ms` HTTP in v0, **`-1.49 ms`**)
  - `inject + pp32+tg1`: **`11.606 ms` p50 / `12.064 ms` p95 / `12.185 ms` p99**
  - `1-step decode`: **`6.217 ms` p50 / `6.709 ms` p95**

---

## 3. Live `executionerd_v1` End-to-End Benchmark

**Binary:** [executionerd_v1.c](runtime/executionerd_v1.c)
**Pipeline:** Persistent `niri` Wayland `2560x1600 XR24` DMA-BUF session (`ext-image-copy-capture-v1`, created once at startup, zero per-frame session teardown) -> pre-recorded `cb_diff[cur_slot]` (`crop_diff_patch.spv` + GPU RGB slice) + pre-recorded `cb_vis` (`VisionVK Q8_0`) submitted together in a single `vkQueueSubmit` -> in-process `LoomBridge` raw `float[M, 2048]` injection into `model->state.residual` + `ppM+tg1` -> isolated dry-run `uinput` local pipe (never opens `/dev/uinput`).

*Important capture note:* Because the `flowz13` desktop was idle during measurement, the persistent session primed `slots[0]` with one live blocking frame at startup, then reused that DMA-BUF slot (`fresh=0, reused=100` / `reused=3355`) with zero stall. On an actively repainting desktop, fresh persistent-session frame wait adds `~0.33 ms` (measured in `bench_dmabuf`).

### 3a. Serial End-to-End Comparison (v0 vs v1)

| Stage | v0 F16 + HTTP (`M=32`) p50 | v1 Run 1 (`n=100`) p50 / p95 / p99 | v1 Run 2 (`n=100`) p50 / p95 / p99 | v1 Sustained 60.0s (`n=3355`) p50 / p95 / p99 | v1 `M=64` (`n=60`) p50 / p95 |
|---|---:|---:|---:|---:|---:|
| `niri` capture / poll | `0.806 ms` | `0.0083 / 0.0175 ms` | `0.0092 / 0.0114 ms` | `0.0091 / 0.0150 ms` | `0.0095 / 0.0308 ms` |
| `crop_diff_patch` GPU | `0.0256 ms` | `0.0987 / 0.2285 ms` | `0.0987 / 0.1051 ms` | `0.1022 / 0.1144 ms` | `0.1028 / 0.1088 ms` |
| `VisionVK` GPU | `6.400 ms` | `4.367 / 5.043 / 6.464 ms` | `4.432 / 5.100 / 7.234 ms` | `4.579 / 5.836 / 6.907 ms` | `7.454 / 7.661 ms` |
| Fused diff+copy+vis | `6.672 ms` | `4.754 / 5.741 / 7.023 ms` | `4.837 / 5.818 / 7.930 ms` | `5.003 / 6.795 / 7.819 ms` | `7.849 / 8.603 ms` |
| `LoomBridge` `h2d` inject | n/a | `0.036 / 0.046 ms` | `0.032 / 0.043 ms` | `0.037 / 0.051 ms` | `0.033 / 0.051 ms` |
| Backbone `ppM+tg1` | `13.043 ms` (HTTP) | `11.744 / 13.568 / 13.894 ms` | `11.959 / 12.436 / 13.156 ms` | `12.394 / 13.886 / 14.440 ms` | `15.520 / 17.342 ms` |
| Dry-run `uinput` pipe | `0.0056 ms` | `0.0073 / 0.0132 ms` | `0.0079 / 0.0111 ms` | `0.0081 / 0.0129 ms` | `0.0080 / 0.0119 ms` |
| **TOTAL SERIAL E2E** | **`20.810 ms` (`48.1 Hz`)** | **`16.664 / 18.729 / 20.076 ms` (`60.0 Hz`)** | **`16.911 / 18.069 / 20.574 ms` (`59.1 Hz`)** | **`17.615 / 19.984 / 21.743 ms` (`56.8 Hz`, `55.91 Hz` avg)** | **`23.553 / 25.461 ms` (`42.5 Hz`)** |
| **Gate (`<= 16.67 ms`)** | **FAIL** (`+4.14 ms`) | **PASS** (`-0.006 ms`) | **FAIL** (`+0.24 ms`) | **FAIL** (`+0.95 ms`) | **FAIL** (`+6.88 ms`) |

*(Note: in Run 1 `crop_diff_patch GPU` was `0.0972 ms` p50 / `0.2285 ms` p95.)*

### 3b. Concurrent 1-Tick Pipeline Overlap (`VisionVK Q8_0 || LoomBridge pp32+tg1`, `n=60`)

| Metric | v0 F16 + HTTP | v1 Run 1 (`n=60`) | v1 Run 2 (`n=60`) |
|---|---:|---:|---:|
| Concurrent `VisionVK` | `8.390 ms` p50 | `6.338 / 6.737 ms` | `6.616 / 6.851 ms` |
| Concurrent Backbone | `16.907 ms` p50 | `14.715 / 15.068 ms` | `15.541 / 15.879 ms` |
| **Combined `max(vis, bb)`** | **`17.004 ms` (`58.8 Hz`)** | **`14.874 / 15.267 / 15.561 ms` (`67.2 / 65.5 / 64.3 Hz`)** | **`15.725 / 16.031 / 16.182 ms` (`63.6 / 62.4 / 61.8 Hz`)** |
| **60 Hz gate (`<= 16.67 ms`)** | **FAIL** | **PASS (p50, p95, p99)** | **PASS (p50, p95, p99)** |

### 3c. Memory Footprint (`card1` telemetry, cap `<= 18 GiB`)

- Peak RSS (`VmHWM`): **`533.4 MiB`** (single process; v0 was `62.3 + 560.3 = 622.6 MiB`)
- Peak VRAM (`/sys/class/drm/card1/device/mem_info_vram_used`): **`503.5 MiB`**
- Peak GTT (`/sys/class/drm/card1/device/mem_info_gtt_used`): **`2116.1 MiB`**
- Total `RSS + VRAM + GTT`: **`3.08 GiB`** (**PASS**, down from `3.33 GiB` in v0, `5.8x` below `18 GiB` cap).

---

## 4. Remaining Gap to Solid Sustained Serial 60+ Hz (`<= 15 ms`)

Runtime v1 closed **`-4.15 ms`** (`20.810 -> 16.664 ms` burst serial) and **`-2.13 ms`** (`17.004 -> 14.874 ms` overlap, comfortably **63.6-67.2 Hz at p50** and **61.8-64.3 Hz at p99**). For **solid sustained serial `<= 15 ms` with active-capture headroom (`+0.33 ms`)**, the remaining **`~2.9 ms`** gap comes from:
1. **Vision encoder Q8_0 -> `~2.5-3.0 ms` (`-1.6` to `-2.1 ms`):** current `VisionVK Q8_0` (`4.58 ms` sustained) reads `193.6 MiB` at `~42 GB/s` effective vs `244.6 GB/s` standalone dequant; a `Q4_0` vision encoder (~100 MB) or Loom/AMDGPU-compiled kernel with `WMMA` + barrier elimination is the highest-leverage win.
2. **Eliminate `loom_bridge_reset` + VM call overhead on `pp32+tg1` (`-0.8` to `-1.4 ms`):** `LoomBridge pp32+tg1` measured `12.39 ms` sustained vs `10.92 ms` Step 0b GPU-only; caching the command invocation or moving `VisionVK` output directly into a shared imported UMA buffer cuts `h2d` + submit latency.

---

## 5. Checks, Cleanup & Isolation

- `bench_vision_q8` (parity + latency vs `llama.cpp` F16 refs, `n=60` x 3 sizes): **PASS** (`cos_sim >= 0.997048` on all 3).
- `test_vision_inject` (in-process `LoomBridge` raw float vision-embedding injection determinism, crop sensitivity, text vs vision, latency `n=50`): **PASS**.
- `executionerd_v1 --sustained --sec 60` (`task-254`, serial `M=32` `n=100`, `M=64` `n=60`, overlap `n=60`, 60s sustained `n=3355`): **PASS** (ran cleanly; honest borderline/FAIL on sustained serial vs `<= 16.67 ms`, **PASS** on overlap p50/p95/p99).
- `executionerd_v1` (`task-261`, `card1` VRAM/GTT telemetry verification): **PASS** (`3.08 GiB` total).
- Background processes: no `loom-serve` or `executionerd` left running (`pgrep` checked).
- File isolation: only `SPEC.md`, `STATUS.md`, `BENCH_RUNTIME_V1.md`, and files under `runtime/` were touched. `training/` and `<projects>/yet-another-halo-engine*` untouched.
- Not exercised: active-window repaint / live mutating desktop during `executionerd_v1` persistent capture (`fresh=0` on idle screen), real `/dev/uinput` HID device writes (prohibited by safety invariant), multi-turn stateful KV accumulation across ticks without `reset()`, trained `LFM3-VL-2B` multimodal LoRA/action-head weights, and 60s sustained overlapped run.
