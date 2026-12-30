# executioner

Real-time desktop control motor built around a 1-step pointer GUI-grounding model (`LFM3-VL-2B` on Loom/HRX), zero-copy Wayland DMA-BUF capture, and a Vulkan dirty-crop runtime targeting 60+ Hz on consumer AMD hardware (Radeon 8060S `gfx1151`, 30 GiB unified RAM). WIP; weights and datasets are not included.

![executioner grounding and runtime summary](docs/latency_vs_accuracy.png)

## Runtime latency

Measured on Radeon 8060S (`gfx1151`, `niri` Wayland, `LFM3-VL-2B-QAD-Q4_0` + `VisionVK Q8_0`, 4 threads):

| Mode | p50 | p95 | Throughput | Total memory (`RSS+VRAM+GTT`) |
|---|---:|---:|---:|---:|
| Live DMA-BUF capture + Vulkan dirty-crop (`2560x1600`) | 0.327 ms | 0.376 ms | 2,728 Hz | - |
| Serial E2E `M=32` (capture + vision + Loom `pp32+tg1` + FP16 heads) | 16.879 ms | 17.310 ms | **59.2 Hz** | 3.10 GiB |
| Overlapped 1-tick v1 (`VisionVK \|\| LoomBridge`, no heads) | 14.874-15.725 ms | - | **63.6-67.2 Hz** | 3.08 GiB |
| Overlapped 1-tick v2 (+ FP16 action heads + AVX-512 RMSNorm) | 15.916-16.022 ms | 16.540-19.041 ms | **62.4-62.8 Hz** | 3.09-3.10 GiB |
| Serial E2E `M=64` (`256x256` crop) | 23.437 ms | 23.971 ms | 42.7 Hz | 3.10 GiB |

Serial `M=32` breakdown: `VisionVK Q8_0` 4.410 ms, Loom `pp32+tg1` 11.619 ms, hidden read + AVX-512 RMSNorm 0.160 ms, FP16 action heads 0.168 ms, Vulkan `diff+slice` 0.099 ms, `motor_hist_enc` 0.145 ms. Action-head parity vs PyTorch: `max_abs_diff <= 1.43e-6`, `subpatch_xy = 0.0`.

## Grounding eval (Stage A, zero-leakage)

| Model | Mode | ScreenSpot-Pro (1,581) | ScreenSpot-v2 (1,272) |
|---|---|---:|---:|
| `v5` | 1-step pointer (`M=1008`, `fused_local`) | 26.41% | 79.34% |
| `v8` | 1-step pointer (`M=1008`, `fused_local`) | 29.60% | 83.41% |
| **`v10_grpo` (active best)** | full pipeline (`fused_local`) | **40.80%** | **87.42%** |
| `v10_grpo` | standalone `--use-local-3x3` | 40.16% | **88.05%** |
| `v11_grpo` (regressed, off default) | full pipeline (`fused_local`) | 35.04% | 83.88% |
| stock `LFM3-VL-2B` (no-think, ref) | native-res multi-token AR (2k-8k tok) | 49.3% | 95.5 / 91.6 / 89.7 (D/M/W) |
| stock `LFM3-VL-2B` (think, ref) | native-res AR + CoT | 55.5% | 94.6 / 92.2 / 89.9 (D/M/W) |

## Architecture

- **3-tier loop (`SPEC.md`)**: async frontier planner (Judge), keyframe lookahead/watchdog (Jury), and local 60 Hz visuomotor loop (Executioner).
- **Zero-copy capture**: `ext-image-copy-capture-v1` + `linux-dmabuf-v1` into Vulkan `crop_diff_patch.spv`, outputting 32-token-aligned dirty crops (`M=32` `128x256` or `M=64` `256x256`) so Loom's fast prefill path stays aligned (unaligned `pp16` is 41% slower).
- **Backbone + tool-less action heads**: `LFM3-VL-2B` (`Q4_0`, 993 MiB) on `loom-serve`/HRX with a 6.9M-param FP16 sidecar (`13.23 MiB`) predicting spatial pointer + sub-patch `(dx, dy)`, continuous `mouse_delta`, 16-bit HID bitmask, `$S0..$S7` string-slot typing, and state transitions directly without JSON/MCP token decoding.
- **Stage A training**: SFT + GRPO pointer training with multi-scale zoom, `InnerZoomPointerHead`, sub-patch offset, and uncertainty heads (`training/`).

## Caveats & current status

- **Behind stock `LFM3-VL-2B` on ScreenSpot-Pro**: stock runs slow multi-token AR at native 2k-8k resolution, while Executioner runs a single-step `M=1008` pointer to fit the 15 ms motor budget. On top of that tradeoff, a packer bug in `v10` dropped all Windows, Aria-UI, and GUI-360 desktop bboxes (leaving only 2,058 unique desktop bbox images), and `v11` regressed due to a checkpoint-selection bug that exported a drifted step instead of peak `41.55%` Pro. The `v12` pipeline fixes both and adds synthetic Pro-UI CAD/IDE data (audited, not yet trained).
- **Runtime v2 uses mock FP16 action heads**: backbone and vision latencies are real; full trained multimodal weights are not wired into `executionerd_v2` yet, and real `/dev/uinput` HID injection is dry-run only.
- **Stage B/C held**: delta-patch visuomotor trajectories and online RL start once Stage A clears 60%+ on `ScreenSpot-Pro`.

## Layout

- `runtime/`: C/C++/Vulkan capture, dirty-crop shaders, `VisionVK`, `LoomBridge`, FP16 action heads, `executionerd`
- `training/`: Stage A SFT/GRPO trainer, zero-leakage evals, `v12` modules, Pro-UI `data_factory`
- `bench_*.c`, `bench_*.cpp`, `crop_diff*.comp`: standalone capture, `io_uring`, and VLM tick benchmarks
- `SPEC.md`, `STATUS.md`, `BENCH_*.md`, `docs/`: design spec, runtime logs, forensics, and `v12` audit docs
