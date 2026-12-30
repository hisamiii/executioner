# Helix-Desktop Step 0 Latency Gate — `flowz13` (`Radeon 8060S` / `gfx1151`)

**Date:** 2026-12-19  
**Host:** `flowz13` — AMD Ryzen AI MAX+ 395 w/ Radeon 8060S (`RADV STRIX_HALO`, `gfx1151`, UMA, ReBAR, `KHR_coopmat`), 30 GiB unified RAM (28 GiB GTT + 512 MiB VRAM carveout), Gentoo Linux + `niri` Wayland (`wayland-1`).  
**Safety compliance:** Zero `torch.compile`/Triton Inductor, zero `expandable_segments:True`, zero `rocprofv3`, zero `/dev/mem`/`radj`/SMU access, isolated no-op `uinput` device (`REL_X=0, REL_Y=0`), peak memory **~3.6 GiB** (cap: 18 GiB).

---

## 1. Runtime & Model Inventory

| Component | Status on `flowz13` | Notes |
|---|---|---|
| **Vulkan (`RADV`)** | **Available & working** | `libvulkan_radeon.so` (`1.4.363` loader / `1.4.354` RADV driver), `uma: 1`, `rebar: 1`, `fp16: dot2`, `int dot: 1`, `KHR_coopmat` |
| **`llama.cpp` Vulkan + MTMD** | **Built cleanly** | Built from local `<scratch>/llama-upstream/src` (`212c547fe`) into [build-vk](file://<scratch>/helix-desktop/build-vk) with `-DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_MTMD=ON` |
| **ROCm / HIP** | **Not currently installed** | `<scratch>/llama-upstream/build-hip` exists but its linked ROCm path (`<scratch>/rocm/7.14.1`) is absent (`libamdhip64.so.7`, `librocblas.so.5`, `libhipblas.so.3` missing) |
| **PyTorch ROCm / ONNX HIP** | **Not currently installed** | Only CPU PyTorch found (`<projects>/music-discovery/.venv`: `torch 2.15.0+cpu`, `onnxruntime 1.32.0`) |
| **Existing HF cache** | Checked | Contains `Qwen3.5-4B` etc., no `LFM3-VL-2B` or `Qwen3.5-2B` |

### Verified HuggingFace Repos & Downloaded Artifacts (`models/`, ~4.5 GB total)
- `LiquidAI/LFM3-VL-2B-GGUF` (base repo: `LiquidAI/LFM3-VL-2B`, 1.73B backbone + 164M hybrid conv/attn vision encoder, `patch_size=16`, `spatial_merge=2` → 32 px stride):
  - `LFM3-VL-2B-QAD-Q4_0.gguf` (1001 MiB / 993 MiB weights)
  - `LFM3-VL-2B-Q4_K_M.gguf` (1.02 GiB)
  - `mmproj-LFM3-VL-2B-Q8_0.gguf` (194 MiB)
  - `mmproj-LFM3-VL-2B-F16.gguf` (362 MiB)
- `unsloth/Qwen3.5-2B-GGUF` (base repo: `Qwen/Qwen3.5-2B`, 1.88B Gated DeltaNet hybrid + 24-layer ViT, `patch_size=16`, `spatial_merge=2` → 32 px stride):
  - `Qwen3.5-2B-Q4_K_M.gguf` (1.18 GiB)
  - `mmproj-Qwen3.5-2B-F16.gguf` (638 MiB; repo ships F32/BF16/F16 only — no Q8_0 mmproj)

---

## 2. Capture, GPU Preprocess & `uinput` Overhead

Measured via [bench_io.c](file://<scratch>/helix-desktop/bench_io.c) + [crop_diff.comp](file://<scratch>/helix-desktop/crop_diff.comp) on `2560x1600` RGBA8 synthetic frames (`384x384` global + `224x224` fovea + frame-diff + `px_changed%` atomic count) and read-only `grim` against live `niri` (`wayland-1`):

| Stage | n | Mean | p50 | p95 | p99 | Notes |
|---|---:|---:|---:|---:|---:|---|
| `uinput` write (`REL=0,0+SYN` batch) | 2000 | 0.0002 ms | **0.0002 ms** | 0.0002 ms | 0.0003 ms | Isolated `helix-bench-noop`, 0 px delta |
| `uinput` write (3× single syscall) | 2000 | 0.0004 ms | **0.0004 ms** | 0.0005 ms | 0.0005 ms | 3× `write()` syscalls |
| Vulkan crop+diff `2560x1600` (GPU ts) | 500 | 0.0153 ms | **0.0153 ms** | 0.0155 ms | 0.0157 ms | Zero-copy steady state (DMA-BUF target) |
| Vulkan crop+diff `2560x1600` (wall+fence) | 500 | 0.0400 ms | **0.0389 ms** | 0.0412 ms | 0.0641 ms | Well under `0.3 ms` spec target |
| Vulkan 16 MiB upload + crop+diff (wall) | 200 | 0.1634 ms | **0.1617 ms** | 0.1677 ms | 0.2265 ms | Non-zero-copy SHM fallback |
| Uncached WC readback (`384+224` fp32 `memcpy`) | 200 | 11.0218 ms | **11.0165 ms** | 11.0510 ms | 11.1543 ms | Trap: reading `DEVICE_LOCAL\|HOST_VISIBLE` WC memory from CPU stalls! Keep frames on GPU or use cached staging |
| `grim -t ppm` full-screen (read-only) | 5 | 148.63 ms | **143.45 ms** | — | — | 12.29 MB; spawns subprocess (unusable for 40–60 Hz) |
| `grim -t png` full-screen (read-only) | 5 | 178.37 ms | **175.55 ms** | — | — | 0.02 MB |
| `grim -g 1000,600 224x224 -t ppm` | 10 | 93.92 ms | **101.58 ms** | — | — | 150.5 KB; confirms persistent PipeWire/screencopy DMA-BUF is mandatory |

---

## 3. Pure Backbone Floor (`llama-bench`, Vulkan `-ngl 999 -fa 1`)

| Model | Size | `pp1` | `pp8` | `pp16` | `pp32` | `pp65` | `pp129` | `pp209` | `pp256` | `pp512` | `tg8` | `tg32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LFM3-VL-2B-QAD-Q4_0`** | 993 MiB | 171 tok/s (5.85 ms) | 1263 (6.34 ms) | 1605 (9.97 ms) | 2768 (11.56 ms) | 2834 (22.93 ms) | 3560 (36.24 ms) | 4640 (45.05 ms) | 5475 (46.76 ms) | 5574 (91.86 ms) | **175.9 tok/s (5.69 ms/t)** | **181.1 tok/s (5.52 ms/t)** |
| `LFM3-VL-2B-Q4_K_M` | 1.02 GiB | — | — | — | — | — | — | — | 4784 (53.52 ms) | 4950 (103.4 ms) | 167.0 tok/s (5.99 ms/t) | 172.2 tok/s (5.81 ms/t) |
| `Qwen3.5-2B-Q4_K_M` | 1.18 GiB | — | — | — | — | 2213 (29.37 ms) | — | 3227\* (60.11 ms) | 4485 (57.08 ms) | 4665 (109.8 ms) | 136.4 tok/s (7.33 ms/t) | 139.6 tok/s (7.16 ms/t) |

*\*Measured at `pp194` (`3227.40 tok/s`) for Qwen3.5 `384g+224f` exact match (`193 vis + 1 <ACT>`). `LFM3` `pp257` measured `4263.7 tok/s` (`60.28 ms`).*

**Bandwidth roofline:** `LFM3-VL-2B-QAD-Q4_0` reads ~1.04 GB in `5.52 ms` = **~188 GB/s effective** (~73% of Strix Halo's 256 GB/s LPDDR5X peak).

---

## 4. End-to-End Single-Tick VLM Latency (600-tok Cached Prefix, Synchronized V2)

Measured with [bench_vlm_tick_v2.cpp](file://<scratch>/helix-desktop/bench_vlm_tick_v2.cpp) (`iters=25`, `llama_synchronize` + logit readback after **every** stage so zero async pipelining skew leaks between stages).

**Key optimization verified:** Stock `mtmd_helper_eval_chunk_single` ([bench_vlm_tick.cpp](file://<scratch>/helix-desktop/bench_vlm_tick.cpp)) submits **5 separate `llama_decode` calls** for 2 crops (`[txt, img1, txt, img2, txt]`), paying ~5.5 ms weight-read overhead per tiny marker chunk. Fusing all vision embeddings + 1 `<ACT>` slot into **ONE `llama_batch`** + `mtmd_batch_encode` saved **20.8 ms** at `384g+224f` (`95.88 ms → 75.07 ms`)!

### 4a. Head-to-Head Fused Single-Batch Comparison (p50 / p95 ms, `fa=1`, `batch_vis=1`, 600-tok cached prefix)

| Model + mmproj | Crop Config | Vis Tok | `venc` p50/p95 | `fpref(+ACT)` p50/p95 | **E2E Fused (`<ACT>`)** | Hz | `+1tok` | `+4tok` | `+8tok` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`** | `192g_only` | 64 | 9.82 / 10.14 | 24.96 / 25.18 | **34.80 / 35.19 ms** | **28.7 Hz** | 41.66 | 58.49 | 80.71 |
| **`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`** | `224g_only` | 64 | 9.91 / 10.28 | 25.22 / 25.42 | **35.08 / 35.47 ms** | **28.5 Hz** | 42.02 | 58.87 | 81.15 |
| **`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`** | `256g_only` | 64 | 10.03 / 10.39 | 25.37 / 25.59 | **35.38 / 35.70 ms** | **28.3 Hz** | 42.34 | 59.20 | 81.58 |
| **`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`** | `256g+192f` | 128 | 19.25 / 19.55 | 38.86 / 39.15 | **58.14 / 58.59 ms** | **17.2 Hz** | 65.16 | 82.25 | 104.72 |
| **`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`** | `320g+192f` | 164 | 23.37 / 23.75 | 42.51 / 43.12 | **65.92 / 66.58 ms** | **15.2 Hz** | 73.41 | 90.57 | 113.00 |
| **`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`** | `384g_only` | 144 | 17.11 / 17.39 | 41.50 / 42.13 | **58.59 / 59.20 ms** | **17.1 Hz** | 65.66 | 82.87 | 105.44 |
| **`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`** | **`384g+224f`** | **208** | **27.16 / 28.86** | **47.74 / 48.51** | **75.07 / 76.27 ms** | **13.3 Hz** | **82.49** | **99.75** | **122.40** |
| **`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`** | `512g_only` | 256 | 30.93 / 31.62 | 64.66 / 65.67 | **96.06 / 97.08 ms** | **10.4 Hz** | 103.24 | 120.48 | 143.21 |
| `LFM3-VL-2B-Q4_K_M` + `Q8_0` | `192g_only` | 64 | 10.56 / 10.95 | 29.08 / 29.44 | 39.57 / 40.31 ms | 25.3 Hz | 46.64 | 64.34 | 87.97 |
| `LFM3-VL-2B-Q4_K_M` + `Q8_0` | `256g+192f` | 128 | 20.43 / 21.03 | 45.52 / 46.07 | 65.97 / 66.57 ms | 15.2 Hz | 73.48 | 91.61 | 115.23 |
| `LFM3-VL-2B-Q4_K_M` + `Q8_0` | **`384g+224f`** | **208** | 27.97 / 28.39 | 55.46 / 56.08 | 83.47 / 84.37 ms | 12.0 Hz | 91.24 | 109.46 | 133.25 |
| `Qwen3.5-2B-Q4_K_M` + `F16` | `192g_only` | 36 | 24.84 / 26.92 | 24.29 / 24.54 | 49.28 / 50.93 ms | 20.3 Hz | 58.24 | 80.09 | 109.07 |
| `Qwen3.5-2B-Q4_K_M` + `F16` | `224g_only` | 49 | 29.23 / 34.13 | 25.49 / 25.99 | 54.96 / 59.13 ms | 18.2 Hz | 64.09 | 85.92 | 114.95 |
| `Qwen3.5-2B-Q4_K_M` + `F16` | `256g+192f` | 100 | 53.96 / 54.26 | 41.09 / 41.54 | 95.05 / 95.80 ms | 10.5 Hz | 104.04 | 126.08 | 155.14 |
| `Qwen3.5-2B-Q4_K_M` + `F16` | **`384g+224f`** | **193** | 88.03 / 95.48 | 55.87 / 56.26 | 143.56 / 151.21 ms | 7.0 Hz | 152.80 | 175.09 | 204.26 |
| `Qwen3.5-2B-Q4_K_M` + `F16` | `512g_only` | 256 | 98.84 / 99.78 | 73.52 / 74.77 | 172.53 / 173.85 ms | 5.8 Hz | 181.97 | 204.21 | 233.28 |

*Note: Adding Vulkan zero-copy crop (`+0.04 ms`) + `uinput` (`+0.0002 ms`) changes E2E by `<0.05 ms`.*

### 4b. Naive Stock `mtmd` Baseline (5-chunk eval, `bench_vlm_tick.cpp`, `384g+224f`)

| Model + mmproj | Vis Tok | `vision_enc` p50 | `vis_prefill` (5 chunks) p50 | `E2E 0-extra` | `E2E 1-tok` | `E2E 4-tok` | `E2E 8-tok` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LFM3-VL-2B-QAD-Q4_0` + `Q8_0` | 208 | 27.03 ms | 63.89 ms | 90.95 ms (11.0 Hz) | 95.88 ms (10.4 Hz) | 112.95 ms (8.9 Hz) | 135.42 ms (7.4 Hz) |
| `LFM3-VL-2B-QAD-Q4_0` + `F16` | 208 | 40.52 ms | 64.31 ms | 105.14 ms (9.5 Hz) | 110.11 ms (9.1 Hz) | 127.41 ms (7.8 Hz) | 150.13 ms (6.7 Hz) |
| `LFM3-VL-2B-Q4_K_M` + `Q8_0` | 208 | 28.18 ms | 76.81 ms | 105.02 ms (9.5 Hz) | 110.16 ms (9.1 Hz) | 128.05 ms (7.8 Hz) | 151.63 ms (6.6 Hz) |
| `Qwen3.5-2B-Q4_K_M` + `F16` | 193 | 86.20 ms | 78.26 ms | 164.59 ms (6.1 Hz) | 170.23 ms (5.9 Hz) | 192.21 ms (5.2 Hz) | 221.08 ms (4.5 Hz) |

### 4c. Ablations (`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`)
- **KV Prefix Caching Overhead:** `prefix=1` (`fpref=47.63 ms`) vs `prefix=600` (`fpref=47.74 ms`) at `384g+224f` → **+0.11 ms**! Hybrid conv/SWA + 6 global layers make the 600-tok cached prefix effectively free.
- **State Reset Mode (bench harness only):** Both `LFM3` and `Qwen3.5` returned `false` on partial `llama_memory_seq_rm`, requiring snapshot restore (`LFM3`: `10.15 MB` / `~6.0 ms`, `Qwen3.5`: `26.31 MB` / `~7.9 ms`). Excluded from forward-tick E2E above; live streaming loops should advance or slot-ring instead of restoring snapshots every tick.
- **Flash Attention (`fa=1` vs `fa=0`):** `fa=1` wins on every config (**2–5 ms** faster backbone; **1.72× faster** `venc` on `512g_only`: `30.93 ms` vs `53.28 ms`).
- **Batched Vision (`batch_vis=1` vs `0`):** Saves **1.0–2.6 ms** across all configs (`384g+224f`: `75.07 ms` vs `77.69 ms`).
- **GPU vs CPU Vision Encode:** GPU `mmproj-Q8_0` is **11–14× faster** than 8-thread CPU (`384g+224f`: `27.0 ms` vs `340.9 ms`; `384g_only`: `17.1 ms` vs `235.5 ms`).
- **Text-only Decode (cached 600 tok, synced):** `LFM3-QAD-Q4_0` `1tok=5.55 ms | 4tok=20.59 ms | 8tok=38.93 ms` vs `Qwen3.5-Q4_K_M` `1tok=7.70 ms | 4tok=25.13 ms | 8tok=46.64 ms`.

### 4d. Memory Footprint (Peak During Benchmark)

| Model + mmproj | `VmRSS` | `VmHWM` | `GTT_delta` | `VRAM_delta` | Total Added | Cap (18 GiB) |
|---|---:|---:|---:|---:|---:|---|
| `LFM3-VL-2B-QAD-Q4_0` + `Q8_0` | 182.5 MB | 200.7 MB | +2056.9 MB | +64.3 MB | **~2.27 GiB** | Pass (12.6%) |
| `LFM3-VL-2B-Q4_K_M` + `Q8_0` | 183.0 MB | 202.3 MB | +2091.8 MB | +77.1 MB | **~2.32 GiB** | Pass (12.9%) |
| `Qwen3.5-2B-Q4_K_M` + `F16` | 219.1 MB | 232.4 MB | +3372.6 MB | +61.3 MB | **~3.58 GiB** | Pass (19.9%) |

---

## 5. Step 0 Latency Gate Verdict

| Gate Target | Result (`LFM3-VL-2B-QAD-Q4_0` + `Q8_0`, Vulkan) | Verdict |
|---|---|---|
| **I/O & Preprocess (`<0.3 ms` zero-copy crop + `uinput`)** | `0.039 ms` crop+diff wall + `0.0002 ms` `uinput` (**0.04 ms**) | **PASS** |
| **Memory (`<=18 GiB`)** | **2.27 GiB** (`LFM3`) / **3.58 GiB** (`Qwen3.5`) | **PASS** |
| **v0 Eager Gate (`<=30 ms` / >=33 Hz)** | `34.80 ms` (64 vis tok) / `58.14 ms` (128 vis tok) / `75.07 ms` (208 vis tok) | **MISS** (by +4.8 ms at 64 tok, +45.1 ms at 208 tok) |
| **40–60 Hz Gate (`<=15 ms` / >=66 Hz)** | `34.80 ms` best fused (`5.55 ms` 1-tok weight-read floor) | **MISS** (2.3×–5.0× over target on full VLM forward) |

### Key Conclusions & Path to `<=30 ms` / `<=15 ms`
1. **Model selection is decisive:** `LFM3-VL-2B-QAD-Q4_0` + `mmproj-Q8_0` beats `Qwen3.5-2B-Q4_K_M` + `F16` by **1.91×** E2E (`75.1` vs `143.6 ms` at `384g+224f`), **3.24×** vision encode (`27.2` vs `88.0 ms`), **2.6×** smaller state snapshot, and **1.3 GiB** less memory. (Note: ROCm/HIP PyTorch was unavailable on disk; re-testing on ROCm/HIP once installed could improve prefill MFU vs RADV Vulkan's ~27–32% MFU.)
2. **Where the time goes (`384g+224f`, `75.1 ms`):** `vision_enc` is `36%` (`27.2 ms`) and `backbone_prefill(+ACT)` is `64%` (`47.7 ms`). Even `64` tokens spends `9.8 ms` in vision + `25.0 ms` in backbone (`34.8 ms`).
3. **Why `<=15 ms` cannot run full 208-token frames sequentially on 8060S:**
   - 208 tokens through a 1.73B backbone = `720 GFLOPs` (~12.2 ms at 100% of Strix Halo's ~59 TFLOPs FP16 peak, ~16–20 TFLOPs actually achieved in Vulkan `KHR_coopmat`).
   - Plus `LFM3-VL` vision encode (`~10–27 ms`) puts full-frame sequential VLM execution physically above `15 ms`.
4. **Actionable engineering paths to hit the gates (without downgrading UX):**
   - **Path A (v0 `<=30 ms`, 33–40 Hz on current hardware):** Reduce fresh vision tokens per tick to **16–32 tokens** via **delta-patch gating** (only encode & inject changed tiles / foveal patch window + `px_changed%` short-circuit on static frames). At `pp16`–`pp32`, `LFM3-VL-2B` backbone takes **`9.97–11.56 ms`** even in stock Vulkan! Combined with partial-crop vision encode (~4–6 ms) or async pipelined vision-on-frame-`t` / backbone-on-frame-`t-1`, **~15–20 ms (50–65 Hz)** throughput is feasible.
   - **Path B (true `<=15 ms` single-tick):** Install ROCm/HIP + test eager/static-HIP-graph `LFM3-VL-2B` (eliminating Vulkan embedding handoff & raising MFU), **AND** adopt a **2-rate motor split** inside System 1: a tiny ~50–150M CNN/delta-state fast reflex head running at 60–120 Hz on GPU DMA-BUF textures, corrected asynchronously by `LFM3-VL-2B` at **13–28 Hz** (every 2–4 frames) using fused single-batch `<ACT>`.
   - **Also note:** Always fuse image chunks + `<ACT>` into a single `llama_batch` (never call `mtmd_helper_eval_chunk_single` per chunk), avoid `grim` (102–143 ms), and avoid CPU `memcpy` from WC Vulkan buffers (11.0 ms for 2.4 MB).
