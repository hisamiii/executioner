# Helix-Desktop Hard Teacher Grounding Shootout

**Date:** 2026-12-19  
**Dataset:** HuggingFace `likaixin/ScreenSpot-Pro` (ungated, real high-resolution professional desktop screenshots: `1920x1080` to `2560x1664`).  
**Sample Set:** **28 unique high-res screenshots** (4 each across Blender, VS Code, AutoCAD, SolidWorks, Photoshop, Linux Desktop, Unreal Engine), with **19/28 (`67.9%`) tiny targets (`min(w, h) < 25px`, down to `12px`)**.  
**Models Evaluated (via `https://api.mistral.ai/v1/chat/completions`):**
- `mistral-5-flash` (`reasoning_effort="low"`, `max_tokens=2048`)
- `mistral-5-nano` (`reasoning_effort="low"`, `max_tokens=2048`)
- `deepseek-v4-1-flash-1017` (`temperature=0.0`, `max_tokens=64` grounding / `400` checklist)

**Artifacts:**
- Eval script: [run_eval.py](file://<scratch>/helix-desktop/shootout/run_eval.py)
- Manifest: [manifest.json](file://<scratch>/helix-desktop/shootout/screenspot_pro/manifest.json)
- Raw results (v2, untruncated Mistral 5): [results_screenspot_pro_v2.json](file://<scratch>/helix-desktop/shootout/results_screenspot_pro_v2.json)
- Initial v1 run (`max_tokens=512`, caught thinking-token truncation): [results_screenspot_pro.json](file://<scratch>/helix-desktop/shootout/results_screenspot_pro.json)

---

## 1. Main Grounding & Planning Comparison (28 Hard Targets + 5 Checklists)

> **Coordinate Protocol:** Every grounding prompt explicitly specified native pixel range `[0..W-1, 0..H-1]` and instructed models *not* to normalize to `0-1000`. **Raw pixel hit rate is reported strictly first**, followed by **normalized `0-1000` rescaled hit rate** as a diagnostic because Mistral 5 models natively emit `0-1000` coordinates regardless of prompt instructions.

| Metric | `mistral-5-flash` | `mistral-5-nano` | `deepseek-v4-1-flash-1017` |
|---|---:|---:|---:|
| **Raw Pixel Hit Rate (Strict)** | `3.6%` (`1/28`) | `0.0%` (`0/28`) | **`7.1%`** (`2/28`) |
| **Tiny `<25px` Raw Hit Rate** | `0.0%` (`0/19`) | `0.0%` (`0/19`) | `0.0%` (`0/19`) |
| **Raw Center Error (p50 / p90)** | `540.6` / `1382.9 px` | `699.8` / `1507.6 px` | **`526.1` / `1358.2 px`** |
| **Norm `0-1000` Hit Rate (All 28)** | **`35.7%`** (`10/28`) | `28.6%` (`8/28`) | `7.1%` (`2/28`) |
| **Norm `0-1000` Hit Rate (Tiny `<25px`)** | **`42.1%`** (`8/19`) | `21.1%` (`4/19`) | `10.5%` (`2/19`) |
| **Norm `0-1000` Hit Rate (Parsed JSON only)** | `40.0%` (`10/25`) | `44.4%` (`8/18`) | `7.1%` (`2/28`) |
| **Norm `0-1000` Center Error (p50 / p90)** | **`12.2` / `681.2 px`** | `17.0` / `1795.7 px` | `201.9` / `1356.2 px` |
| **JSON Parse Validity (strict)** | `89.3%` (`25/28`) | `64.3%` (`18/28`) | **`100.0%`** (`28/28`) |
| **Grounding Latency (p50 / p90)** | `2,910` / `13,222 ms` | `2,130` / `6,781 ms` | **`901` / `1,349 ms`** |
| **5-Step Checklist Validity (`$S0` + rev flags)** | **`5/5`** (`5/5` irrev flagged) | **`5/5`** (`5/5` irrev flagged) | **`5/5`** (`5/5` irrev flagged) |
| **Checklist Latency (p50)** | `4,828 ms` | `2,644 ms` | **`1,317 ms`** |
| **Total Tokens (Prompt / Completion)** | `56,875` / `17,862` | `56,875` / `23,823` | `36,069` / `1,446` |

---

## 2. Per-Application Breakdown (Raw / Norm `0-1000` out of 4)

| Professional App (`>=1920x1080`) | `mistral-5-flash` (raw \| `0-1000`) | `mistral-5-nano` (raw \| `0-1000`) | `deepseek-v4-1-flash-1017` (raw \| `0-1000`) |
|---|---:|---:|---:|
| `blender_windows` (`2560x1440`) | `0/4` \| **`4/4`** | `0/4` \| `1/4` | `0/4` \| `0/4` |
| `vscode_macos` (`2560x1664`) | `0/4` \| **`3/4`** | `0/4` \| `1/4` | `0/4` \| `1/4` |
| `photoshop_windows` | `0/4` \| `1/4` | `0/4` \| **`4/4`** | `1/4` \| `1/4` |
| `linux_common_linux` | `1/4` \| `1/4` | `0/4` \| `1/4` | `1/4` \| `0/4` |
| `solidworks_windows` | `0/4` \| **`1/4`** | `0/4` \| `0/4` | `0/4` \| `0/4` |
| `unreal_engine_windows` | `0/4` \| `0/4` | `0/4` \| **`1/4`** | `0/4` \| `0/4` |
| `autocad_windows` | `0/4` \| `0/4` | `0/4` \| `0/4` | `0/4` \| `0/4` |

---

## 3. Root-Cause Failure Analysis

1. **Mistral 5 Native `0-1000` Convention:** Both `mistral-5-flash` and `mistral-5-nano` systematically ignored the explicit raw-pixel prompt and emitted `0-1000` normalized coordinates. Once rescaled to `[W, H]`, `mistral-5-flash` achieved **`12.2 px` median error** and **`42.1%` exact hit rate on tiny `<25px` icons** (`4/4` Blender, `3/4` VS Code).
2. **Mistral 5 Thinking-Token Budget Truncation:** Both Mistral 5 models are reasoning models (`temperature` rejected by API with HTTP 400; requires `reasoning_effort`). At `max_tokens=512` (v1 run), `mistral-5-flash` truncated `75%` of outputs (`7/28` JSON, `5/7 = 71.4%` hit rate, `5.3 px` median error!). Even at `reasoning_effort="low"` and `max_tokens=2048` (v2 run), `flash` truncated `3/28` (`89.3%` JSON) and `nano` truncated `10/28` (`64.3%` JSON) while consuming `17.8k-23.8k` reasoning tokens.
3. **DeepSeek Mixed-Axis Coordinate Collapse:** `deepseek-v4-1-flash-1017` suffered from severe coordinate confusion on `2560x1440` screens, frequently emitting **raw pixel X** paired with **`0-1000` normalized Y** (e.g. predicting `(1904, 655)` for bbox `[1905..1920, 946..963]` where `655/1000 * 1440 = 943.2`, and `(1313, 631)` for `[1305..1319, 905..921]` where `631/1000 * 1440 = 908.6`!). This collapsed both its raw and uniform `0-1000` hit rates to `7.1%`.
4. **Checklist Quality (5 Hard Multi-Step Screens):** All three models produced `5/5` structurally valid JSON checklists with `$S0` string slots and correct `reversible: false` flags on destructive/overwrite steps (`save overwrite`, `delete file`, `export overwrite`). `mistral-5-flash` even included explicit coordinate hints in steps (e.g. `Object Mode dropdown at (43,42)`), while `deepseek-v4-1-flash-1017` delivered clean checklists **3.7x faster (`1,317 ms` vs `4,828 ms`)** using **12x fewer output tokens**.

---

## 4. Winner Verdict for Helix-Desktop

- **Offline Visual Grounding Teacher (Bbox Distillation): WINNER = `mistral-5-flash`**
  - Crushes `mistral-5-nano` (`42.1%` vs `21.1%` tiny `<25px` hit rate; `89.3%` vs `64.3%` JSON validity) and `deepseek-v4-1-flash-1017` (`12.2 px` vs `201.9 px` median error; `4x` higher tiny-icon hit rate).
  - **Production integration rules:** (1) Prompt `mistral-5-flash` natively in `0-1000` coordinates and rescale locally; (2) set `reasoning_effort="low"` and `max_tokens >= 4096` to eliminate truncation; (3) because even `mistral-5-flash` scores `0/4` on ultra-dense `AutoCAD`/`Unreal` single-pass full-frame screens, pair it with **2-stage coarse-to-fine zoom** and **DOM/AT-SPI passive ground-truth oracles** as designed in [SPEC.md](file://<scratch>/helix-desktop/SPEC.md).
- **Fast Async Checklist / Jury Planner Distillation: WINNER = `deepseek-v4-1-flash-1017`**
  - `100%` JSON reliability, `5/5` structured `$S0` + reversibility checklists, `901-1317 ms` p50 latency, and 12x lower output token volume.
- **Total API Spend:** `~150k` input tokens + `~43k` output tokens across both v1 and v2 runs (est. `< $0.05`, well under the `$0.15` cap).
