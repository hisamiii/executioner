# Executioner: 60+ Hz Local Visuomotor CUA (Desktop & Mindustry)

Goal: superhuman-speed, tool-less full-duplex computer use + real-time game control on `flowz13` (`8060S`, 30 GiB unified RAM, `niri` Wayland) by splitting fast local visuomotor execution from asynchronous frontier planning and verification.

## Core Architecture (3-Tier: Judge / Jury / Executioner)
- **Judge (Deep Frontier Planner / Escalation Oracle):** `Gemini Neon` (high-reasoning frontier model) handles initial complex task decomposition, irreversible-action signoff, hard visual ambiguity, and post-failure replanning.
- **Jury (Fast Async Lookahead & Watchdog, ~1-2 Hz):** `Gemini Helium` (~320 tok/s) runs asynchronously on compressed keyframes, pre-queuing 5-10 item structured subgoal checklists (including app-specific hotkeys and `$S0..$S7` string slots) into a lock-free goal buffer and firing instant `INTERRUPT` signals on divergence.
- **Executioner (Local 60 Hz Visuomotor Motor, target `<= 15 ms` / 60 Hz):**
  - Primary motor: `LFM3-VL-2B` (~1.05 GB INT4, 164M hybrid 8x `3x3` conv2d + 6x GQA-attn vision encoder, 13x k=7 conv + 5x SWA-256 + 6x global attn LLM) running on **Loom/HRX** (`hrx-system-4804`, `amdgpu://?completion_spin_ns=4294967295 --pool_backing=fixed`).
  - **Zero-copy Wayland DMA-BUF + Delta-Patch Gating (`0.33 ms` p50 measured):** `ext-image-copy-capture-v1` + `linux-dmabuf-v1` imported directly into Vulkan `crop_diff_patch.spv` (`16.8 us` GPU) -> computes dirty bounding box padded to `32px` multiples -> feeds `M=32` (`128x256`, `44.0 GFLOPs`) or `M=64` (`256x256`, `88.9 GFLOPs`) dirty crop natively into `mmproj` (always 32-token aligned for Loom's fast prefill kernel: `pp32+tg1 = 10.92 ms`, `pp64+tg1 = 13.67 ms`). Full-frame `208`-token refresh only on large screen transitions (`~39 ms` LLM).
  - **Tool-less single-pass action heads (zero JSON/MCP overhead):**
    1. Direct spatial pointer head (`<ACT>` attends over vision patches + sub-patch `(dx, dy)` MLP) for absolute `(x, y)` desktop clicks.
    2. Continuous game/drag head: relative `mouse_delta (dx, dy)` + held-key bitmask (`W/A/S/D/Shift/Space/R/LMB/RMB/...`).
    3. **`$S0..$S7` String-Slot Typing:** Jury/Judge pre-populates a lock-free string register table (`$S0` = search query, `$S1` = filename, `$S2` = email/CLI snippet); Executioner emits a single `TYPE($S0)` action token in 1 pass instead of decoding text character-by-character, and the host HID daemon blasts the string via `uinput`/Wayland text-input at OS speed.
    4. First-class `state_transition` head (`stay / advance_checklist / retry / backtrack / done / escalate`) updating a pinned `[x]/[>]` checklist cursor without extra decode tokens.
  - Output writes directly to a shared-memory HID ring buffer -> `uinput` / Wayland virtual-pointer (`0.0002 ms`).
  - Reversibility gating: freewheel on reversible UI/game actions; auto-brake/escalate to Jury/Judge on irreversible clicks (`delete`/`send`/`pay`), unknown modals, or high entropy.
  - Symbolic/CLI operations (bash, git, file edits) stay on Judge/Jury tools; pixels/HID only where GUI or real-time control wins.

## Long-Horizon Coherency Recipe (20-80+ Steps per Frontier Call)
- Context stays `<1,000` tokens (fits cleanly inside `LFM3-VL-2B`'s 6 global layers; 600-tok KV read adds `<0.04 ms`): pinned goal + live checklist + `$S0..$S7` slot headers (~150 tok) + compact `(action, px_changed%)` log (~400 tok) + dirty-crop delta tokens (`32-64` tok) or full keyframe (`208` tok).
- **100% ToS-clean training pipeline (no closed-lab distillation):**
  1. **Procedural OS/DOM/AT-SPI synthesis:** real full-window Chromium + Firefox in headless Wayland driven by real OS HID; Playwright/CDP + `AT-SPI` used strictly as passive ground-truth bounding-box + end-state oracles.
  2. **Open frontier teacher + DAgger recovery:** evaluated in [BENCH_TEACHER_SHOOTOUT.md](BENCH_TEACHER_SHOOTOUT.md) on hard high-res desktop UI grounding (`ScreenSpot-Pro`) + OSWorld desktop apps (Blender, KiCad, GIMP, VS Code, LibreOffice) + **Mindustry** (`Anuken/Mindustry`, Linux-native Java, open state hooks), deliberately injecting misclicks/popups/focus loss to train instant 15 ms self-recovery.
  3. **Speed- & escalation-penalized online GRPO:** `reward = task_success - alpha*steps - beta*wall_time - gamma*frontier_escalations` on headless browser + Mindustry (waves survived, core items/sec, power/defense uptime).

## Approved 3-Stage Training Pipeline (Zero Loom Mismatch)
- **Zero Loom mismatch contract:** train LoRA (`r=32-64`) on `LFM3-VL-2B` + `~5M` FP16 action heads -> merge LoRA -> quantize (`QAD-Q4_0` / `Q4_K_M`) -> zero `.loom` graph changes, `~10 MB` sidecar action heads (`<0.1 ms` overhead).
- **Stage A (Zero-Shot Grounding Warmup):** open HF datasets (`OS-Atlas`, `WaveUI`, `UGround`, `Mind2Web`). **Kill-gate:** `>= 75%` `ScreenSpot-v2` and `>= 40%` `ScreenSpot-Pro`.
- **Stage B (Delta-Patch Visuomotor + Long-Horizon SFT):** real headless Firefox/Chromium + Linux apps (CDP / `AT-SPI`) + `mistral-5-flash` / `deepseek-v4-1-flash-1017` DAgger traces (`M=32` dirty-bbox crops, `$S0` slot typing, misclick/modal/destructive-trap perturbations). **Kill-gate:** `>= 70%` task completion, `>= 15` steps/Jury call, `>= 95%` trap catch rate.
- **Stage C (Online GRPO Speed & Mindustry RL):** vectorized Chromium + `Anuken/Mindustry` with `reward = success - alpha*ticks - beta*escalations - 1.0*unsafe_click`.

## 4-Suite Zero-Leakage Eval Ladder
1. Held-out `ScreenSpot-Pro` grounding suite.
2. Live `OSWorld v2.1` subset + held-out Linux desktop apps.
3. Live unseen `Mindustry` sector.
4. Real `flowz13` `8060S` 60s sustained Hz and peak memory (`RSS + VRAM + GTT <= 18 GiB`).

## Step-0 & Runtime Kill-Gates
1. **Latency Gate (`flowz13` `8060S`) - Step 0b / Runtime v0:**
   - Live `niri` zero-copy DMA-BUF + Vulkan `crop_diff_patch.spv` = **`0.327 ms` p50 (`0.376 ms` p95)**.
   - Loom/HRX `LFM3-VL-2B` = **`10.92 ms` (`pp32+tg1`)**, **`13.67 ms` (`pp64+tg1`)**, **`174.8 tok/s` (`5.72 ms/tok`)** decode.
   - Audited `mmproj` dirty-crop (`M=32`) = `44.0 GFLOPs` -> Runtime v0 F16 serial baseline measured `20.810 ms` p50 (`48.1 Hz`, FAIL); Runtime v1 (`VisionVK Q8_0` `4.47 ms` + in-process `LoomBridge` real raw float vision-embedding injection + persistent DMA-BUF) measured **`16.664 ms` p50 (`60.0 Hz`, Run 1) / `16.911 ms` p50 (`59.1 Hz`, Run 2) / `17.615 ms` p50 (`56.8 Hz`, 60s sustained) serial** and **`14.874-15.725 ms` p50 (`63.6-67.2 Hz`, p99 `<= 16.18 ms`) 1-tick overlap** (`3.08 GiB` `RSS+VRAM+GTT`). See [BENCH_STEP0B.md](BENCH_STEP0B.md), [BENCH_RUNTIME_V0.md](BENCH_RUNTIME_V0.md), and [BENCH_RUNTIME_V1.md](BENCH_RUNTIME_V1.md).
2. **Coherency Gate (Colab `V6E1`/`A100`, ~1 day):** head-to-head FT of `LFM3-VL-2B` vs `Qwen3.5-2B` (pointer + `$S0` slot typing + `state_transition` + `px_changed` delta) on 50 multi-step (15-40 action) Chromium/Wayland + Mindustry micro-tasks; measure completion rate & mean autonomous steps before escalation.
3. **Hero Demo:** 30s split clip of the same ~1.2 GB local motor ripping a 40-step Linux/browser workflow in <10s and playing real-time Mindustry at 40-60 Hz with live async `Helium` (Jury) / `Neon` (Judge) macro steering.
