# Helix-Desktop Track A Report: Local Runtime v0

**Host:** `flowz13` (ROG Flow Z13, AMD Radeon 8060S / `RADV STRIX_HALO` `gfx1151`, 30 GiB unified RAM, Gentoo Linux OpenRC, `niri` Wayland `2560x1600`)  
**Date:** 2026-12-19  
**Verdict:** **FAIL** on strict serial `<= 16.67 ms` (60 Hz) gate with unquantized F16 `mmproj-LFM3-VL-2B-F16.gguf` + HTTP `loom-serve` (`20.810 ms` p50 / `48.1 Hz` serial; `17.004 ms` p50 / `58.8 Hz` concurrent overlap, `0.33 ms` over gate). **PASS** on numerical parity (`cos_sim = 0.999783` at `M=32`, `0.999175` at `M=64`, `0.999145` at `M=208` vs `llama.cpp` `mtmd` F16 reference).

---

## 1. Path Choice & Primary-Source Environment Check

- **Compiler/backend audit on `flowz13`:**
  - `build-loom-serve` contains only the runtime binary (`build-loom-serve/loom/src/loom/tools/loom-serve/loom-serve`); it was built with `LOOM_ARCH_AMDGPU=OFF` and `LOOM_EMIT_SPIRV=OFF`.
  - No ROCm installation (`rocminfo` absent) and no AMDGPU backend in `/usr/lib/llvm/23/bin/llc` (verified via `llc --version`).
  - Host exposes Vulkan `1.4.363` + RADV (`AMD Radeon 8060S Graphics`, `api=1.4.354`) with `VK_KHR_cooperative_matrix` (`16x16x16` FP16->F32 & FP16->FP16 WMMA, `scope=Subgroup`), `VK_KHR_shader_float16_int8`, `VK_KHR_16bit_storage`, `VK_EXT_subgroup_size_control` (`subgroupSize=32`), and `glslc`/`glslangValidator`/`spirv-opt`.
- **Selected zero-ROCm native `8060S` vision path:** Custom C + Vulkan 1.3 / SPIR-V 1.6 compute engine ([vision_vk.c](file://<scratch>/helix-desktop/runtime/vision_vk.c), [vision_vk.h](file://<scratch>/helix-desktop/runtime/vision_vk.h), shaders under [runtime/shaders/](file://<scratch>/helix-desktop/runtime/shaders/)) loading `models/mmproj-LFM3-VL-2B-F16.gguf` directly into a single 256-byte-aligned `DEVICE_LOCAL` buffer (`361.43 MiB` weights, `46.00 MiB` scratch, `407.44 MiB` total).
- **Exact graph verified against** `llama-upstream/src/tools/mtmd/models/lfm3vl.cpp` and `mtmd-model.cpp`:
  - Temporal-merged patch embed (`v.patch_embd.weight + v.patch_embd.weight.1` pre-summed at load) + RMSNorm (`eps=1e-5`).
  - 8 conv blocks (`blk 0,1,3,5,7,9,11,13`): `conv2d_in_proj` (`1024->3072`) split `(first, middle, third)` -> fused `first*third` + `3x3` depthwise conv (`pad=1`, `F32` weights) + `* middle` -> `conv2d_out_proj` (`1024->1024`) + residual + SwiGLU FFN (`1024->2560->1024`).
  - 6 GQA-attn blocks (`blk 2,4,6,8,10,12`): 16Q/8KV heads (`d_head=64`), per-head QK RMSNorm (`eps=1e-5`), 2D Vision RoPE (`GGML_ROPE_TYPE_VISION`, `rope_theta=1e6`, pairs `(j, j+32)`, `j=0..15` rotates by `y`, `j=16..31` by `x`), bidirectional WMMA FlashAttention (`flash_attn_coop.comp`), `attn_out` + residual + SwiGLU FFN.
  - Projector: LayerNorm (`eps=1e-6`, `mm.input_norm`) + 2x2 spatial merge (`-> 4096`) + `mm.0` (`4096->4096` + bias + exact erf GELU) + `mm.2` (`4096->2048` + bias, `F32` output).
  - Pre-allocated single `VkCommandBuffer` submission with GPU timestamp queries (`tsPeriod=10.019 ns`).
- **Peak memory bandwidth baseline on `8060S` (`bench_bw.c`, 400 MiB pure `uvec4` read):**
  - `DEVICE_LOCAL_ONLY` (`memType=0`): `1.747 ms` = **`240.0 GB/s`**
  - `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (`memType=3`): `1.874 ms` = **`223.8 GB/s`**
  - Theoretical F16 weight-read floor (`361.43 MiB` = `378.99 MB`): **`1.58 ms`** at `240 GB/s`.

---

## 2. Numerical Parity & Synchronized Vision Encode Latency

Ground truth generated via `llama.cpp` Vulkan `libmtmd.so` ([mtmd_ref.cpp](file://<scratch>/helix-desktop/runtime/mtmd_ref.cpp)) on a synthetic UI-like RGB crop (`128x256`, `256x256`, `512x416`). `VisionVK` v3 uses shape-tuned `gemm_direct` (`64x64`), `gemm_fast` (`128x32x64` and `128x64x64` with `uvec4` loads), vectorized `patch_embd_vec`, and WMMA `flash_attn_coop` (`n_warmup=20`, `n_runs=60`, run in descending size order so GPU clocks stay at steady-state boost).

| Budget / Crop | `llama.cpp` Vulkan p50 / p95 | `VisionVK` F16 v3 GPU p50 / p95 | `VisionVK` F16 v3 Wall p50 / p95 | Speedup vs `llama.cpp` | `cos_sim` | `max_abs` | `mean_abs` | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`M=32`** (`128x256`, 128 patches) | `10.627` / `11.056` ms | **`6.136` / `6.230` ms** | **`6.338` / `6.538` ms** | **1.68x** | **`0.999783`** | `0.008382` | `0.000472` | **PASS** |
| **`M=64`** (`256x256`, 256 patches) | `15.357` / `15.826` ms | **`8.228` / `8.283` ms** | **`8.478` / `8.800` ms** | **1.81x** | **`0.999175`** | `0.039835` | `0.000647` | **PASS** |
| **`M=208`** (`512x416`, 832 patches) | `32.044` / `32.911` ms | **`27.191` / `30.035` ms** | **`27.705` / `30.488` ms** | **1.16x** | **`0.999145`** | `0.034670` | `0.000710` | **PASS** |

*Note on `BENCH_STEP0B.md` `~2.8 ms` estimate:* Real unquantized F16 `M=32` runs in `6.14 ms` GPU (`2.19x` slower than the `2.8 ms` FLOPs estimate), though `1.68x` faster than `llama.cpp` Vulkan (`10.63 ms`). A `2.8 ms` budget would require either quantized weights (e.g. `Q8_0`/`Q4_0`) or async-copied Loom/AMDGPU kernels hitting near-peak `240 GB/s`.

### Optimization Progression (F16 `VisionVK`)
- **v1 (`gemm_coop` 64x64x32 + scalar `patch_embd` + scalar `flash_attn`):** `M=32` `7.411 ms`, `M=64` `10.959 ms`, `M=208` `38.072 ms` GPU.
- **v2 (`gemm_fast`/`gemm_direct` + `patch_embd_vec` + `flash_attn_tiled` + `DEVICE_LOCAL` weights):** `M=32` `6.274 ms`, `M=64` `8.716 ms`, `M=208` `37.816 ms` GPU.
- **v3 (`+ flash_attn_coop` WMMA 16x16x16):** `M=32` **`6.136 ms`**, `M=64` **`8.228 ms`**, `M=208` **`27.191 ms`** GPU.
- **Rejected experiments (measured slower):**
  - `gemm_small_m32.comp` (single-pass M=32 `float acc[32]`): spilled VGPRs (`M=32` regressed to `12.079 ms`).
  - `swiglu_dir64.comp` (fused gate+up+SwiGLU direct global load): doubled accumulator register pressure (`M=64` regressed `8.72 -> 11.83 ms`, `M=208` `37.82 -> 42.52 ms`, `M=32` `6.27 -> 6.38 ms`).

---

## 3. Live End-to-End `executionerd_v0` Benchmark

**Binary:** [executionerd_v0.c](file://<scratch>/helix-desktop/runtime/executionerd_v0.c)  
**Pipeline:** Live `niri` Wayland `2560x1600 XR24` zero-copy DMA-BUF (`ext-image-copy-capture-v1` + `linux-dmabuf-v1`) -> Vulkan `crop_diff_patch.spv` -> GPU-side RGB plane slice (`256x128` for `M=32` or direct zero-copy `256x256` for `M=64`) -> attached `VisionVK` F16 on the **same `VkDevice`/`VkQueue` and single command buffer** (host reads `emb[0]` and `emb[M*2048-1]`) -> live `loom-serve` (`amdgpu://?completion_spin_ns=4294967295 --pool_backing=fixed`, `models/LFM3-VL-2B-loom`, persistent TCP `HTTP/1.1` `TCP_NODELAY`) -> isolated dry-run `uinput` (`struct input_event[3]` written to a local `pipe()`, never opening `/dev/uinput`).

*Important interface note:* `models/LFM3-VL-2B-loom` preset `chat` exposes text-service v2 (`/v1/chat/completions`, `messages` only, no raw float-embedding injection endpoint), so `executionerd_v0` executes the exact 32-token (`k=21 -> prompt_n=32`) or 64-token (`k=53 -> prompt_n=64`) aligned `loom-serve` `ppM+tg1` forward pass immediately after `VisionVK` finishes and writes output embeddings.

### 3a. Serial End-to-End (10 warmups + 50 live ticks per regime)

| Stage | `M=32` + `pp32+tg1` p50 / p95 | `M=64` + `pp64+tg1` p50 / p95 |
|---|---:|---:|
| Live `niri` capture wait (fresh session) | `0.806` / `1.020` ms | `0.539` / `0.933` ms |
| `crop_diff_patch.spv` GPU | `0.0256` / `0.0463` ms | `0.0257` / `0.0459` ms |
| `VisionVK` F16 GPU | `6.400` / `7.107` ms | `8.391` / `9.073` ms |
| Fused `diff + copy + vision` wall | `6.672` / `7.485` ms | `8.616` / `9.432` ms |
| Live `loom-serve` HTTP wall | `13.043` / `13.950` ms | `16.571` / `17.559` ms |
| *(`loom-serve` server `prompt_ms` / `queue_ms`)* | *`11.452` / `1.013` ms* | *`14.997` / `1.052` ms* |
| Dry-run `uinput` write (local pipe) | `0.0056` / `0.0062` ms | `0.0046` / `0.0061` ms |
| **Total E2E (Serial)** | **`20.810` / `22.333` ms (`48.1` / `44.8 Hz`)** | **`25.861` / `27.313` ms (`38.7` / `36.6 Hz`)** |
| Total (server-only backbone, no HTTP/queue) | `18.935` ms (`52.8 Hz`) | `24.156` ms (`41.4 Hz`) |
| **60 Hz gate (`<= 16.67 ms` serial p50)** | **FAIL** (`+4.14 ms`) | **FAIL** (`+9.19 ms`) |

### 3b. Measured Concurrent APU Overlap (`bench_overlap.c`, 40 runs)

Running `VisionVK` F16 (`M=32`) on RADV and `loom-serve` (`pp32+tg1`) on `libamdf` concurrently in two threads (1-tick pipeline across frame `t+1` vision and frame `t` backbone):
- Concurrent `VisionVK` wall: **`8.390 ms` p50 / `8.711 ms` p95** (`+31%` vs `6.40 ms` solo)
- Concurrent `loom-serve` HTTP wall: **`16.907 ms` p50 / `17.317 ms` p95** (`srv prompt_ms = 15.679 ms`, `+30%` vs `13.04 ms` solo)
- Combined step wall `max(vis, bb)`: **`17.004 ms` p50 / `17.399 ms` p95 (`58.8 Hz` p50 / `57.5 Hz` p95)** -> **`0.33 ms` over `16.67 ms`** with HTTP overhead included; **`15.68 ms` (`63.8 Hz`)** without the `1.23 ms` HTTP/queue overhead.

### 3c. Memory Footprint (Safety Cap: `<= 18 GiB`)
- `executionerd_v0` peak RSS (`VmHWM`): **`62.3 MiB`**
- `loom-serve` peak RSS (`VmHWM`): **`560.3 MiB`**
- Peak GPU VRAM (`mem_info_vram_used`): **`341.8 MiB`** (baseline idle `253.0 MiB`)
- Peak GPU GTT (`mem_info_gtt_used`): **`2445.4 MiB`** (baseline idle `45.0 MiB`)
- Total `RSS + VRAM`: **`0.94 GiB`**; total `RSS + VRAM + GTT`: **`3.33 GiB`** (**PASS**, well under `18 GiB` cap).

---

## 4. Exact Gap to Solid 60-70 Hz (`<= 14.3 - 16.67 ms`) & Next Steps

For **strict serial 60 Hz (`<= 16.67 ms`)**, the measured `4.14 ms` gap (`20.81 - 16.67 ms`) breaks down to:
1. **Quantized vision encoder (`Q8_0` 203 MB or Loom/HRX-compiled `Q4_0`/`Q8_0`):** cuts `VisionVK` `M=32` from `6.40 ms` toward **`~3.0 - 3.8 ms`** (`-2.6` to `-3.4 ms`).
2. **In-process `libhrx` call + raw embedding injection (replace HTTP `loom-serve`):** eliminates `1.59 ms` (`13.04 - 11.45 ms`) HTTP + queue overhead AND unblocks true multimodal vision-embedding prefill.
3. **Persistent-session `niri` DMA-BUF capture** (reusing session instead of fresh session per tick): `0.81 ms -> 0.33 ms` (`-0.48 ms`).

Estimated sum after those 3 changes: `0.33 + 3.4 + 11.45 + 0.005 = ~15.2 ms` (~66 Hz serial).

---

## 5. Checks & Teardown

- `vision_vk` parity + benchmark (`bench_vision`, `n=60`, 3 sizes): PASS (`cos_sim >= 0.999145` on all 3).
- `mtmd_ref` (`llama.cpp` Vulkan reference embeddings & timings): PASS.
- `bench_bw` / `bench_gemms_cold` (Radeon 8060S DRAM bandwidth & tile tuning): PASS (`240.0 GB/s` peak).
- `executionerd_v0` (live `niri` DMA-BUF + `crop_diff_patch.spv` + `VisionVK` F16 + live `loom-serve` + pipe dry-run `uinput`, `n=50` x 2 regimes): PASS (ran cleanly; honest FAIL vs `<= 16.67 ms` serial gate).
- `bench_overlap` (concurrent `VisionVK M=32 || loom-serve pp32+tg1`, `n=40`): PASS (`17.004 ms` p50).
- `loom-serve` PID `11642` stopped with `SIGTERM`; verified `pgrep -a loom-serve` returned empty (`CLEAN`).
- File isolation: all created/modified files are inside `<scratch>/helix-desktop/runtime/` plus this report `<scratch>/helix-desktop/BENCH_RUNTIME_V0.md`.
- Not exercised: raw float vision-embedding injection into `LFM3-VL-2B-loom` backbone (text-service v2 lacks embedding input API), `mmproj-LFM3-VL-2B-Q8_0.gguf` Vulkan kernel, real `/dev/uinput` HID device write (prohibited by safety invariant), active-window UI mutation during `executionerd_v0` capture, and persistent-session damage-driven throttling inside `executionerd_v0`.
