# Executioner Stage A `v12` Blueprint: `40.80%` -> `60-65%+` `ScreenSpot-Pro` (+ `G4`/`H100` MFU Optimization)

**Date:** 2026-12-25  
**Scope:** Stage A 1-step pointer grounding ONLY (`LiquidAI/LFM3-VL-2B` on Loom/HRX, `14.87 ms` p50 single-pass). Zero `runtime/`, Stage B, or Stage C changes.  
**Active Best Baseline (`v10_grpo`, zero-leakage):** `40.80%` `ScreenSpot-Pro` (`645/1581`; untouched `final_test` `40.65%`, standalone `--use-local-3x3` `40.16%`) / `87.42%` `ScreenSpot-v2` (`88.05%` standalone).  
**Latest Run (`v11_datamaxx` no-teacher, REGRESSION - kept off default):** `v11 SFT` `36.05%` Pro / `84.04%` v2 (`-4.75pp / -3.38pp`), `v11 GRPO` `35.04%` Pro / `83.88%` v2 (`-5.76pp / -3.54pp`).  
**Verification standard:** All SOTA numbers below were verified directly against primary arXiv HTML (`https://arxiv.org/html/<id>`) and official Hugging Face model cards (`README.md`). All Executioner metrics, config diffs, VRAM/MFU numbers, and line numbers were verified directly against `./training/` source files, logs, and safetensors checkpoints. Any unverified cell is explicitly labeled `unverified`.

---

## Executive Summary (The 4 Core Findings)

1. **Stock `LiquidAI/LFM3-VL-2B` ALREADY scores `49.3%` (no-think) / `55.5%` (think) on `ScreenSpot-Pro` at native resolution (official HF card), yet `v10_grpo` is at `40.80%` and `v11_grpo` fell to `35.04%`.**
   - This proves the `1.92B` backbone is **not** capacity-limited at `40%`. Our current training pipeline is **losing `-8.5pp` to `-20.5pp`** relative to the backbone's own native-res ceiling because of 4K->`M=1008` resolution loss, noisy unfiltered UIA/AT-SPI captions, `v10`'s 19-step `M=1008` starvation, and `v11`'s catastrophic warm-start + checkpoint-selection bugs.
2. **2025-2026 open 2B-8B models reach `57-71%` `ScreenSpot-Pro` via five converging levers:**
   - (i) **Strict data cleaning + complexity synthesis** (`GTA1`, `SE-GUI`, `POINTS-GUI-G`, `UI-Venus-1.5` raising clean rate `69.7% -> 89.7%` via OmniParser/teacher filtering + multi-window desktop distractors),
   - (ii) **Native-resolution / multi-scale consistency + zoom-crop supervision** (`MAI-UI-2B`: `57.4% -> 62.8%` with `0.5x` zoom; `MAI-UI-8B`: `65.8% -> 70.9%`; `PreView` `Qwen3-VL-2B`: `43.1% -> 59.3%`),
   - (iii) **Single-forward cross-layer cue bridging (`InnerZoom`: `2B 53.5%`, `4B 66.2%`) and sub-patch precision (`Seg2Click` / `v12_14`)**,
   - (iv) **Difficulty-filtered continuous/AEPO RLVR + KL trust-region anchoring** (`UI-Venus-1.5` Offline-RL adds `+6.7pp` at `2B` `52.3% -> 59.0%` and `+6.9pp` at `8B` `63.1% -> 70.0%`; `GUI-G2` Gaussian point+coverage; `InfiGUI-G1` AEPO; `GUI-Libra` KL regularization),
   - (v) **Fast resolution- and uncertainty-gated inference zoom (`ZoomClick`, `DiMo-GUI`, `GroundCascade`, `FoveaFocus`)**.
3. **`v11`'s `-5.76pp` collapse was caused by 7 concrete, fixable bugs (NOT merely "no teacher"):**
   - An apples-vs-oranges comparison bug in [train_loop.py](training/stage_a/train_loop.py#L1425-L1446) vs [train_loop.py](training/stage_a/train_loop.py#L1641-L1648) (`sel_score ~ 0.5061 > raw bal_s3 ~ 0.6100` is mathematically impossible!) silently discarded peak `opt=0420` (`41.55%` Pro / `87.83%` v2) and exported drifted `opt=0830` (`35.92%` Pro), plus a latent `NameError: uuid` at [export.py](training/stage_a/export.py#L345).
   - Alongside 6 config/data regressions: uncapped `9.8x` sampling weight on unfiltered `gui360`+Windows+Aria (`-8.80pp` Text, `-9.94pp` macOS), dropped `#727` `shared_visual_prefix` (`4.05x` more LLM tokens/query), truncated WSD cooldown (`lr_scale=0.528`), warm-start shock (`lr=2e-4`, `vision_lr +56%`, `freeze_backbone_steps=0`), dead `InnerZoom` gates (`iz_gamma_h=0.000171` starved in `no_decay` at `2e-5`), and `fovea_warp_prob > 0` silently zeroing `stage1_multiscale_prob=0` & `hard_neg_prob=0`.
4. **`G4` (96 GiB Blackwell) & `H100` (80 GiB) MFU audit uncovers `1.7-2.25x` per-step speedup (`4.1-6.5x` queries/s on `G4`, `7-11x` on `H100` vs `v11` `G4`):**
   - Because Executioner Stage A is **100% single-pass pointer (zero AR decode)**, `G=8..16` rollouts ALREADY share 100% of vision+LLM features (`0` extra LLM forwards per rollout), so vLLM/SGLang AR rollout is N/A for student training (only for offline teacher labeling!).
   - Real measured bottlenecks on `G4` (`35.51%` SFT / `29.24%` GRPO MFU at `27.5-31.2 GiB / 96 GiB` VRAM!): `ac_mode="full"` recomputing 100% of layers with `65+ GiB` idle VRAM (`1.28-1.35x`), live uncached BF16 ref forward on every GRPO micro-step (`1.24-1.33x`), synchronous CPU `ModelEMA.update()` copying `3.84 GB` D2H every step (`+1.25s/opt`: `1.11x` G4 / `1.22x` H100), `torch._dynamo` `recompile_limit (8)` eager fallback (`1.15-1.25x`), restored `shared_visual_prefix=True, pack_k=4..8, T_q=32` + cached/FlexAttention block mask (`2.2-3.1x` queries/s), and moving pure-Python `_erf_vec` FoveaFocus warp + JPEG decode off the GIL (`1.3-2.0x` H100 stall protection).

---

## 1. Verified 2025-2026 `ScreenSpot-Pro` SOTA Landscape (`2B` / `3B-4B` / `7B-8B` + TTS Ceilings)

Every accuracy below is taken directly from the paper's primary arXiv HTML tables or official Hugging Face model card.

### 1.1 Compact (`<= 4B`) Models

| Model / Method | Params & Backbone | Primary Source | `ScreenSpot-Pro` (Text / Icon) | `SS-v2` | `OSW-G` | Input Res / Tokens | Data Mix & Curation | Reward / RL Algorithm | Inference Pipeline |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| **Executioner `v10_grpo`** *(active best)* | 1.92B `LFM3-VL-2B` (1-step ptr) | Local `final_test_eval` | **`40.80%`** (`49.1` / `27.3`)<br>s1 `14.99%` / 2p `38.71%` | `87.42%`<br>(`88.05%` 3x3) | N/A | `768x1344` (`M=1008`) -> Mid-2x -> `416x512` (`M=208`) | `400k` cache (`88.1%` pt-only `aguvis`+`uground`, `0` Win/Aria/GUI-360) | `GUI-G2` Gaussian + `AEPO` + Schulman KL (`0.02`) + SFT anchor (`0.15`) | 3-stage (`s1_ptr` -> Mid-2x -> 1:1) |
| **Executioner `v11_grpo`** *(regressed)* | 1.92B `LFM3-VL-2B` + `InnerZoom` | Local `final_test_eval` | `35.04%` (`40.3` / `26.5`)<br>s1 `11.32%` / 2p `33.46%` | `83.88%` | N/A | `M=1008` -> Mid-2x -> `M=208` | `602k` cache (`79.7%` raw `gui360`+Win+Aria, `2.1%` macOS) | Same + `fovea_warp=0.10` + `ema=0.995` (bugged `opt=830` init) | 3-stage |
| **Stock `LFM3-VL-2B` (no-think)** | 1.92B `LFM3-VL-2B` (AR coords) | HF `LiquidAI/LFM3-VL-2B` | **`49.3%`** | `95.5` D / `91.6` M / `89.7` W | N/A | Native dynamic res (`longest_edge=16.7M`) | LiquidAI SFT + multi-domain vision RL | Vision RL (undisclosed recipe) | Single-pass AR (no-think) |
| **Stock `LFM3-VL-2B` (think)** | 1.92B `LFM3-VL-2B` (AR CoT) | HF `LiquidAI/LFM3-VL-2B` | **`55.5%`** | `94.6` D / `92.2` M / `89.9` W | N/A | Native dynamic res | Same | Same + `<think>` CoT | Single-pass AR + CoT |
| **`UI-R1-E-3B`** | 3B `Qwen2.5-VL-3B` | `arXiv:2503.21620` | `33.5%` (vs `17.8%` think) | `89.5%` | N/A | Native Qwen2.5-VL res | Small mobile/desktop RL set | GRPO + DAST (no-think beats CoT by `+15.7pp`) | Single-pass AR (no-think) |
| **`SE-GUI-3B`** | 3B `Qwen2.5-VL-3B` | `arXiv:2505.12370` | `35.9%` (`50.4` / `11.8`) | N/A | N/A | Native Qwen2.5-VL res | Curated seed from `300k` (`ShowUI`, `UGround`, `AriaUI`) via regex + MLLM + bbox scorer | GRPO + dense distance point reward + attention-guided self-evolution (`KL=0.004`) | Single-pass AR |
| **`Jedi-3B`** | 3B `Qwen2.5-VL-3B` | `arXiv:2505.13227` | `36.1%` (`49.8` / `13.7`) | `88.6%` | `50.9%` | Native Qwen2.5-VL res | `4M` (`877k` imgs / `3.1M` elems) decomposed & synthesized multi-scale desktop UIs | SFT only | Single-pass AR |
| **`GUI-Actor-2B / 3B`** | 2B `Qwen2-VL` / 3B `Qwen2.5-VL` (`<ACTOR>` ptr) | `arXiv:2506.03143` | `36.7%` (`41.8%` +V)<br>`42.2%` (`45.9%` +V) | `88.6%`<br>`91.0%` | N/A | Native Qwen-VL dynamic res | Multi-platform grounding corpus | Coordinate-free attention pointer SFT (no AR coords!) | Single-pass ptr (+ optional crop verifier) |
| **`ScaleCUA-3B`** | 3B `Qwen2.5-VL-3B` | `arXiv:2509.15221` | `42.3%` | N/A | N/A | Native dynamic res | `471k` imgs / `17.1M` elems across 6 OS (Win/Mac/Linux/iOS/Android/Web) | SFT | Single-pass AR |
| **`FocusUI-3B`** | 3B `Qwen2.5-VL-3B` | `arXiv:2601.03928` | `43.8%` (`r=100%`)<br>`42.3%` (`r=50%` tok) | `91.5%` | `53.4%` | Native + position-preserving token pruning | Multi-platform GUI grounding | Patch-level token-selection + grounding SFT | Single-pass pruned AR |
| **`InfiGUI-G1-3B`** | 3B `Qwen2.5-VL-3B` | `arXiv:2508.05731` | **`45.2%`** (`52.0%` explore@2.1) | N/A | N/A | Native dynamic res | `~44k` public (`Widget Caption`, `OmniAct`, `GUICourse`, etc.) | **AEPO** (RLOO + multi-answer efficiency reward `eta = U/C`) | Single-pass (1 or multi-answer) |
| **`Seg2Click` (`Qwen3.5-2B` / `4B`)** | 2B / 4B `Qwen3.5` (mask head) | `arXiv:2610.16234` | `49.8%` (`65.2` / `25.0`)<br>`50.2%` (`65.2` / `26.0`) | `91.6%`<br>`93.1%` | N/A | Native dynamic res | Bbox-supervised executable mask dataset | Pixel-level action mask segmentation -> mask centroid (no zoom/verifier) | Single-pass mask centroid |
| **`Holo1.5-3B`** | 3B `Qwen2.5-VL-3B` | HF `Hcompany/Holo1.5-3B` | **`51.49%`** | `91.66%` | `61.57%` | Native high-res | Proprietary + curated cross-platform UI localization | Large-scale SFT -> Online GRPO | Single-pass AR |
| **`InnerZoom-2B` / `4B`** | 2B / 4B (cross-layer head) | `arXiv:2606.30084` | **`53.5%`** (2B)<br>**`66.2%`** (4B) | N/A | `53.7%`<br>`64.7%` | Native single-pass | Controlled SFT+RL GUI grounding mix | Prior-guided cross-layer cue bridging + slot-sep reg + SFT+RL (`+5.3` avg vs SFT+RL, `+1.3` vs 2-pass ZoomIn, `-31.8%` latency) | **1 forward pass** |
| **`Holo2-4B`** | 4B `Qwen3-VL-4B` | HF `Hcompany/Holo2-4B` | **`57.2%`** *(agentic `68.6%` unverified on HF card)* | `93.2%` | `69.4%` | Native Qwen3-VL res | Cross-platform Win/Mac/Ubuntu/Android/Web | SFT + GRPO | Single-pass AR (or multi-step agentic) |
| **`MAI-UI-2B`** | 2B `Qwen3-VL-2B` | `arXiv:2512.22047` Table 2 | **`57.4%`** base -> **`62.8%`** (+Zoom-In, `+5.4pp`) | `82.6%` *(MMB-L2)* | `52.0%` | Native (`0.5x` resize train efficiency; 1:1 crop eval) | Self-evolving pipeline: grounding + perception + rejection-sampled & real rollouts | 4-stage: SFT (grounding) -> SFT (nav+ground) -> **Grounding RL** -> Online Nav RL | Single-pass or **2-pass `0.5x` centered crop** |
| **`UI-Venus-1.5-2B`** | 2B `Qwen3-VL-2B` | `arXiv:2602.09082` Tables 1 & 3 | **`57.7%`** final (`69.1` / `39.4`)<br>`52.3%` Mid -> **`59.0%`** Off-RL (`+6.7pp`) | `92.8%` | `59.4%`<br>(`65.6%` R) | Native Qwen3-VL (`[0,1000]` norm) | `10B` tokens (`30+` datasets) + teacher recursive refinement (`69.7% -> 89.7%` clean) + refusal `[-1,-1]` | Mid-Training -> **Offline GRPO** (`format + point-in-box`) -> Online RL -> Model Merge | Single-pass AR (zero zoom!) |
| **`PreView` (`Qwen3-VL-2B` / `4B`)** | 2B / 4B frozen + aux `A_theta` | `arXiv:2610.33645` | **`59.3%`** (2B, `+16.2pp`)<br>**`63.7%`** (4B, `+4.4pp`) | `86.0%`<br>`87.1%` | `55.0%`<br>`59.9%` | Center-guided crop + translucent red circle + text desc | Frozen grounder + trained lightweight view/cue model | Auxiliary crop refinement + visual/textual cueing (`56.9%` view-only -> `59.3%` w/ text desc) | 2-step aux crop + 1 grounder call |
| **`GUI-Libra-4B + Mix20k`** | 4B `Qwen3-VL-4B` | `arXiv:2602.22190` Table 2 | **`61.4%`** (up from `54.3%`) | `94.6%` | N/A | Native Qwen3-VL res | `GUI-Libra-81K` + `20k` mixed grounding | Action-Aware SFT (mixed CoT + direct-action; upweight action tokens) + **KL-regularized RLVR** | Single-pass AR |

### 1.2 Reference `7B-8B` Open SOTA & Multi-Pass / TTS Ceilings

| Model / Method | Params & Backbone | Primary Source | `ScreenSpot-Pro` (Text / Icon) | `SS-v2` | `OSW-G` | Key Delta / Recipe Mechanism |
| --- | --- | --- | --- | ---: | ---: | --- |
| **`OS-Atlas-7B`** | 7B `Qwen2-VL-7B` | `arXiv:2410.23218` / `2507.00008` | `18.9%` (`28.1` / `4.0`) | `84.1%` | `27.7%` | `13.6M` cross-OS SFT only (noisy raw A11y, no RL, no zoom). |
| **`UGround-V1-7B`** | 7B `Qwen2-VL-7B` | `arXiv:2410.05243` / `2505.13227` | `31.1%` (`31.4%` in DiMo) | `87.6%` | `36.4%` | Synthetic referring-expression SFT only. |
| **`UI-TARS-7B`** | 7B `Qwen2-VL-7B` | `arXiv:2501.12326` | `35.7%` (`47.8` / `16.2`) | `91.6%` | `47.5%` | Large-scale native GUI pretrain + SFT + DPO. |
| **`Jedi-7B`** | 7B `Qwen2.5-VL-7B` | `arXiv:2505.13227` | `39.5%` (`52.6` / `18.2`) | `91.7%` | `54.1%` | `4M` multi-granularity synthesized desktop UI data (SFT only). |
| **`UI-TARS-1.5-7B`** | 7B `Qwen2.5-VL-7B` | HF `ByteDance-Seed/UI-TARS-1.5-7B` | `49.6%` *(HF card; `42.0%` in GTA1 eval; full `UI-TARS-1.5` = `61.6%`)* | `89.7%` (`94.2%` full) | `64.2%` | RL-enhanced reasoning + large internal corpus. *(Note: `UI-TARS-2` `arXiv:2509.02544` focuses on multi-turn agentic RL `OSWorld 47.5` / `WAA 50.6` / `AW 73.3` and does not publish a single-image `ScreenSpot-Pro` score.)* |
| **`GUI-Actor-7B`** | 7B `Qwen2.5-VL` (`<ACTOR>` ptr) | `arXiv:2506.03143` | `44.6%` (`47.7%` +Verifier) | `92.1%` | N/A | Proves coordinate-free attention pointer matches/beats AR on same backbone. |
| **`SE-GUI-7B`** | 7B `Qwen2.5-VL-7B` | `arXiv:2505.12370` | `47.3%` (`63.5` / `21.0`) | `90.3%` | N/A | Curated high-quality seed + GRPO dense distance reward + attention-guided self-evolution (`KL=0.004`). |
| **`GUI-G2-7B`** | 7B `Qwen2.5-VL-7B` | `arXiv:2507.15846` | `47.5%` (`64.7` / `19.6`) | `93.3%` | N/A | `100k` instances (`WidgetCap`, `UIRefExp`, `ShowUI-web`, `OmniAct`), GRPO (`G=8`, `lr=1e-6`, `beta_kl=0.04`) with **Gaussian point + Bhattacharyya coverage reward (`alpha=0.5`, `nu=gamma=1.0`, no-think beats think!)**. |
| **`DiMo-GUI` (training-free)** | Pluggable (`OS-Atlas-7B` / `UGround-V1-7B`) | `arXiv:2507.00008` | `18.9% ->` **`49.7%`** (`+30.8pp`)<br>`31.4% ->` **`47.4%`** (`+16.0pp`) | N/A | N/A | Training-free modality decoupling (text vs icon) + progressive dynamic zoom + halting (`+27.3pp` from zoom alone, `+4.0pp` more from modality split). |
| **`GTA1-7B`** | 7B `Qwen2.5-VL-7B` | `arXiv:2507.05791` / HF | **`50.1%`** (`65.5` / `25.2`)<br>*(32B: `53.6%`/`63.6%`)* | `92.4%` | `67.7%` | **OmniParser cleaning (`IoU >= 0.3`)** + simple binary click GRPO (`G=8`, `bs=256`, `lr=1e-6`, ~250 iters; click reward beats IoU/format-think rewards!). |
| **`UI-Venus-1.0-7B`** (`+ZoomClick`) | 7B `Qwen2.5-VL-7B` | `arXiv:2508.10833` / `2512.05941` | `50.8%` (`67.1` / `24.3`)<br>+`ZoomClick`: **`65.7%`** (`+15.4pp`, `81.6` / `39.9`) | `94.1%` | `54.6%` | High-quality RFT (`~hundreds of k` cleaned samples); training-free `ZoomClick` adds `+15.4pp` (`+15.4pp` on icons `24.5 -> 39.9`!). |
| **`InfiGUI-G1-7B`** | 7B `Qwen2.5-VL-7B` | `arXiv:2508.05731` | **`51.9%`** (`58.0%` explore@2.0) | N/A | N/A | `44k` public mix, **AEPO** (RLOO + multi-answer efficiency reward `U/C`): fixes semantic alignment collapse without massive data. |
| **`GUI-Spotlight-7B`** | 7B `UI-TARS-1.5-7B` | `arXiv:2510.04039` | **`52.8%`** | N/A | N/A | Only `2,561` SFT tool-use warm-up traces (`Qwen2.5-VL-72B` on filtered `UGround`) + multi-turn RL (`crop`, `extract`, `find color`). |
| **`Holo1.5-7B` / `Holo2-8B`** | 7B `Qwen2.5-VL` / 8B `Qwen3-VL` | HF `Hcompany/Holo*` | `57.94%` / **`58.9%`** *(agentic `71.4%` unverified on HF)* | `93.3%` / `93.2%` | `66.3%` / `70.1%` | Large curated cross-OS SFT + online GRPO at native high resolution. |
| **`POINTS-GUI-G-8B`** | 8B `POINTS` (from minimal grounding base!) | `arXiv:2602.06391` | **`59.9%`** | `95.7%` | `66.0%` | **Exact 5-factor recipe:** (1) OmniParser-v2 filtering, (2) complexity synthesis (drop easy boxes + overlay multiple app windows as distractors), (3) **unfreeze vision encoder**, (4) train/test resolution consistency (`2500x2500`), (5) **8-rollout difficulty-filtered GRPO** (`0 < pass_rate < 1`). |
| **`MAI-UI-8B`** | 8B `Qwen3-VL-8B` | `arXiv:2512.22047` Table 2 | **`65.8%`** base -> **`70.9%`** (+Zoom-In, `+5.1pp`) | `88.8%` *(MMB-L2)* | `60.1%` | Self-evolving grounding + nav SFT + grounding RL + 2-pass `0.5x` zoom (`+5.1pp`; CAD icon `35.9 -> 43.8`, Office icon `60.4 -> 81.1`). |
| **`UI-Venus-1.5-8B`** | 8B `Qwen3-VL-8B` | `arXiv:2602.09082` Tables 1 & 3 | **`68.4%`** final (`82.4` / `45.9`)<br>`63.1%` Mid -> **`70.0%`** Off-RL (`+6.9pp`) | `95.9%` | `69.7%`<br>(`74.1%` R) | `10B`-tok Mid-Training + recursive teacher cleaning (`69.7% -> 89.7%`) + refusal training + Offline GRPO (`+6.9pp`!) + Online RL + Merge. |
| **`FoveaFocus` / `GroundCascade`** *(TTS ceilings)* | `Qwen3-VL-32B` / `Indeed-UI-32B+8B` | `arXiv:2612.05094` / `2611.13177` | `76.79%` (`+18.47pp`) / **`85.33%`** (`-31%..-39%` calls) | N/A | `84.5%` / `88.4%` R | Width+depth foveated warp (`FoveaFocus`) and Context-Detail agreement cascade (`GroundCascade`). |

> **Primary-Source Correction vs Earlier Research Notes:** Earlier notes in `executioner.md` listed `MAI-UI-2B` at `63.5%/66.3%` and `MAI-UI-8B` at `68.6%/72.9%` from secondary summaries. Primary `arXiv:2512.22047` Table 2 reports **`MAI-UI-2B`: `57.4%` base / `62.8%` (+Zoom-In)**, **`MAI-UI-8B`: `65.8%` base / `70.9%` (+Zoom-In)**, and **`MAI-UI-32B`: `67.9%` base / `73.5%` (+Zoom-In)**.

---

## 2. Exact Diagnosis: Why `v10_grpo` Is `40.80%` and `v11` Collapsed to `35.04%`

### 2.1 Quantitative Error Decomposition of `v10_grpo` (`40.80%` Pro / `87.42%` v2)

From `training/results/stage_a_v10_forensics/foveafocus_v10_metrics.json` (`n=1,581` full `ScreenSpot-Pro`, zero GT peeking) and `training/results/stage_a_v10/final_test_eval/`:

| Error Regime | Measured `v10_grpo` Rate (`n=1,581`) | Root Cause in `v10` | Target Lever in `v12` |
| --- | --- | --- | --- |
| **1. Global semantic miss (outside `0.35x` crop)** | **`36.31%`** (`574/1581`) | `v10_manifest.json` dropped **100%** of `os_atlas_windows` (`skipped_disk_budget`), `aria_ui_desktop` (`0` matched), and `gui360` (`0` matched). `v10` saw only **`2,058` unique desktop bbox imgs** (`11.9%` bbox vs `88.1%` point-only `aguvis`+`uground`) and **`0`** synthetic Pro-UI CAD/DAW/IDE imgs, and only **19 SFT opt steps at `M=1008`** (`opt=668 -> 687`)! | Clean cross-OS cache + `data_factory` Pro-UI (`72.9k` -> `400k+`) + native-res teacher soft-heatmap KD (`v12_19`) + full `M=1008` training |
| **2. Conditional in-crop miss (inside `0.35x` crop)** | **`39.82%` of in-crop** (`401/1007`; conditional acc `60.18%`) | `v10_grpo` ran with `stage1_m1008_zoom_prob=0.0` (zero zoomed-crop RL!) and `v10_sft` only trained 19 steps at `M=1008`; tiny `<500 px^2` targets sit at `22.27%` even on `0.35x` zoom. | `stage1_m1008_zoom_prob=0.30` in BOTH SFT & GRPO + `v12_17` tiny-icon shaper + `v12_14` gated subpatch head |
| **3. Intra-patch precision loss (`s1_ptr` vs `r@1` patch)** | **`16.13pp` lost inside #1 patch** (`r@1=30.23%` vs `s1=14.11%`; `46.65%` cond.) | `subpatch_mlp` uses ungated sigmoid loss (trained even when pointer misses patch -> collapses toward `0.5` center!); `eval_batched.py` doesn't apply `--use-local-3x3`. | `v12_14` `SubPatchOffsetHead` (`soft` -> `hard` gated Smooth-L1) + wire `--use-local-3x3` into `eval_batched.py` |
| **4. Top-K ranking headroom already inside weights** | **`+16.51pp`** (`r@1 30.23% -> r@3 41.81% -> r@5 46.74%`; icon `+13.91pp`) | Sparse/uncalibrated RL exploration + `Q4/Q5` high-entropy screens (`59.5%-92.4%` multi-cluster!) collapse to `18.0-18.7%` because Pass-2 only crops Peak #1 (vs `Q1=71.84%`). | Difficulty-filtered `OfflineRefLogitTable` + `v12_18` AEPO/dynamic KL + selective `Q4/Q5` Top-2 peak crop verification |

### 2.2 Forensic Autopsy of `v11`'s `-5.76pp` Regression (`40.80% -> 35.04%`)

Primary code & log comparison (`v10_*_summary.json` vs `v11_*_summary.json`, `v11_sft_train.log`, `v11_grpo_train.log`, `action_heads.fp16.safetensors`, and `stage_a/train_loop.py`) isolates **7 distinct, verified regressions**:

1. **Bug #1 (Smoking Gun, `-3.69pp` immediate loss): Apples-vs-Oranges Best-Checkpoint Gate + Latent `NameError`**
   - In [train_loop.py](training/stage_a/train_loop.py#L1425-L1446), `_run_mid_eval()` stores `best_score = sel_score = 0.7 * bal_s2 + 0.3 * pro_s1_acc` (`~0.48-0.51` because `pro_s1_acc ~ 0.16-0.20`), **yet returns raw unweighted `bal_s2` (`~0.61-0.65`)**!
   - At [train_loop.py](training/stage_a/train_loop.py#L1641-L1648), `final_score, _ = _run_mid_eval("final")` gets raw `bal_s2 = 0.6100`, then tests `best_score > final_score` (`0.5061 > 0.6100` -> ALWAYS `False`!).
   - Both `v11_sft` (peak `opt=0420` `bal_s3=64.69%`, **`41.55%` Pro / `87.83%` v2**; `opt=0140` `sel=0.5061`) and `v11_grpo` (peak `opt=0267/0305` `38.03%` Pro) silently threw away their best checkpoints and exported drifted **`final` (`opt=0830` `35.92%` Pro)**, poisoning `v11_grpo`'s warm-start!
   - **Latent crash when fixed:** [export.py](training/stage_a/export.py#L345) calls `uuid.uuid4().hex[:8]` inside `_export_from_cpu_dicts()`, where `uuid` is **never imported** (it was only imported locally inside `export_stage_a_v2_bundle()` at line 125). Fixing `train_loop.py:1647` without adding top-level `import uuid` in `export.py` will immediately raise `NameError`!

2. **Bug #2 (Distribution & Label-Noise Poisoning): Unfiltered UIA/AT-SPI Flood + Uncapped `9.8x` Weight Dominance**
   - `v11` filled `79.7%` of its `602,426`-ann RAM cache with raw unfiltered `gui360` (`180k`, `29.9%`), `os_atlas_windows` (`160k`, `26.6%`), and `aria_ui_desktop` (`140k`, `23.2%`), leaving only **`2.08%` (`12.5k`) `os_atlas_macos`** and `14.9%` natural-language `aguvis+uground` (down from `88.1%`).
   - Worse, `v11` removed `max_pack_weight_ratio` (`3.0 -> None`) while stacking `dense_desktop_mult=2.0`, `windows_desktop_mult=1.4`, `tiny_icon_mult=3.0` -> up to **`9.8x` effective sampling weight** on noisy raw UIA `gui360`/Windows boxes!
   - **Verified symptom in `v11_grpo` evals:** **Icons held almost flat (`27.32% -> 26.49%`, `-0.83pp`)**, while **Text crashed `-8.80pp` (`49.13% -> 40.33%`)** and **macOS crashed `-9.94pp` (`47.85% -> 37.91%`)** (Word `-20.24pp`, VMware `-12.19pp`, MATLAB `-11.83pp`, PyCharm `-11.53pp`, PowerPoint 2-pass `-20.73pp`). Every 2025-2026 SOTA paper (`GTA1`, `SE-GUI`, `POINTS-GUI-G`, `UI-Venus-1.5`) confirms raw A11y/UIA boxes actively degrade text semantics without OmniParser/teacher filtering!

3. **Bug #3 (Warm-Start Shock + Dead `InnerZoom` Gates):**
   - `v11_sft` warm-started from converged `v10_grpo` with **12 randomly initialized `InnerZoom` tensors (`head_missing=12`)**, yet set **`freeze_backbone_steps=0`** (vs `20` in `v10`), raised `lr_llm 1.5e-4 -> 2.0e-4` and **`vision_lr_mult 0.30 -> 0.35` (`7.0e-5`, `+56%` vision LR)**, lowered `lr_head_mult 1.5 -> 1.0`, and disabled `cautious_wd=False`. Initial loss spiked to **`7.1018`** (vs `2.5210` in `v10`).
   - Direct inspection of saved `v11_sft/action_heads.fp16.safetensors` shows **`iz_gamma_h = 0.000171`** and **`iz_alpha_l = [0.00077, 0.00268, 0.00237]`** (`v11_grpo`: `0.000246`, `[0.00135, 0.00316, 0.00286]`). Why? [train_executioner.py](training/train_executioner.py#L1572-L1645) routed 1D gate scalars to `no_decay` at **`0.1 * lr_llm = 2e-5`** (SFT) / `5e-6` (GRPO), while `iz_fuse_mlp` receives zero grad at step 0 (`iz_gamma_h=0`). `InnerZoom` contributed `<0.3%` to output logits while its `0.15` aux CE still perturbed L14/L18 backbone representations!

4. **Bug #4 (Truncated WSD Cooldown):**
   - [train_loop.py](training/stage_a/train_loop.py#L1322) computed `est_total_opt = int(wall_clock_s / pf_wall)` using preflight `11.77s/opt`, ignoring the `+1.25s/opt` live CPU `ModelEMA.update()` overhead (`13.03s/opt`). Both runs hit wall-clock timeout mid-cooldown at **`lr_scale=0.5279`** (SFT) and **`0.4527`** (GRPO) instead of `0.10`.

5. **Bug #5 (`fovea_warp_prob > 0` Silently Killed Multi-Scale & Hard Negatives):**
   - [run_v6e_stage_a_v2_pipeline.py](training/run_v6e_stage_a_v2_pipeline.py#L72-L74) and [prefetch.py](training/stage_a/prefetch.py#L553-L554) forcibly set `stage1_multiscale_prob=0.0` AND `hard_neg_prob=0.0` whenever `fovea_warp_prob > 0` on `stage1_m1008`! This starved Mid-2x crops (`pro_s2: 29.60% -> 26.76%`) and starved `present_head` Stage-1 hard negatives, while un-Jacobian-weighted fovea warp introduced a `70-80x` foveal:peripheral gradient imbalance (`v12_20`).

6. **Bug #6 (Dropped `#727` Compute Stack):**
   - `v11` turned off `shared_visual_prefix` (`True -> False`), cut `pack_k` `4 -> 2`, dropped `max_text_tokens=32 -> None` (`T_q=141`, wasting `109` PAD tokens/query), and disabled `spatial_pack=False` -> **`4.05x` more LLM tokens per query** (`2,304` tok/2q vs `1,139` tok/4q), seeing far fewer diverse queries per hour.

7. **Bug #7 (`v11_grpo` Anchored to Regressed Init via EMA + Dynamo Fallback):**
   - Unlike `v10_grpo` (`ema_decay=0.0`), `v11_grpo` left `ema_decay=0.995` ON over only `342` steps (sluggishly dragging weights back toward broken `opt=0830`), and hit `torch._dynamo` `recompile_limit (8)` at `opt=38`.

---

## 3. Concrete `v12` Blueprint (`40.80%` -> `58-65%+` `ScreenSpot-Pro`)

All components below preserve the **Zero Loom Mismatch Contract** (`LFM3-VL-2B` merged BF16 -> `QAD-Q4_0`/`Q4_K_M`, `<0.5 ms` FP16 sidecar action heads, `14.87 ms` p50 measured on `M=32` dirty crops on `flowz13` `8060S`; note `M=1008` cold desktop pass is `~255-308 ms` analytical estimate, unverified on HW).

### 3.0 Mandatory Pre-Flight Bug Fixes (Zero GPU Cost, Before Any `v12` Run)

| Fix ID | Exact File & Line | Change |
| --- | --- | --- |
| **P0-1** | [train_loop.py](training/stage_a/train_loop.py#L1425-L1446), [train_loop.py](training/stage_a/train_loop.py#L1641-L1648) | Compare like-for-like selection metrics (`sel_score` vs `final_sel_score`), and change `sel_score` to `0.85 * bal_s3 + 0.15 * pro_s1` (or pure `bal_s3` / `pro_s3` tie-break) so `opt=0420` beats `opt=0140` AND beats degraded `final`. |
| **P0-2** | [export.py](training/stage_a/export.py#L1-L20), [export.py](training/stage_a/export.py#L345) | Add top-level `import uuid` so `_export_from_cpu_dicts` never crashes with `NameError` when overwriting `merged_strict` with the restored best checkpoint. |
| **P0-3** | [train_loop.py](training/stage_a/train_loop.py#L1322) | Drive WSD schedule by explicit `max_opt_steps` (or live-updated EMA step time) so cooldown **always** completes to `lr_scale=0.10`. |
| **P0-4** | [train_executioner.py](training/train_executioner.py#L1440-L1456), [train_executioner.py](training/train_executioner.py#L1572-L1645) | Route `iz_gamma_h` / `iz_alpha_l` (and all `subpatch_offset_head.*`, `uncertainty_head.*`, `iz_*` head params) to `head_adam` (`lr_head_mult=2.0`, `wd=0.0`), never `no_decay` at `0.1*lr_llm` and never `muon`. Initialize `iz_gamma_h=0.05` (or keep `0.0` with `freeze_backbone_steps=50` + warmup). |
| **P0-5** | [run_v6e_stage_a_v2_pipeline.py](training/run_v6e_stage_a_v2_pipeline.py#L72-L74), [prefetch.py](training/stage_a/prefetch.py#L553-L554) | Decouple `stage1_multiscale_prob` and `hard_neg_prob` from `fovea_warp_prob` so multi-scale crops & Stage-1 hard negatives remain active. |
| **P0-6** | [stage_a_grpo.py](training/stage_a_grpo.py#L738-L815), [stage_a_grpo.py](training/stage_a_grpo.py#L1010-L1025), [stage_a_grpo.py](training/stage_a_grpo.py#L1379) | Close `v12_lab` open integration issues **`F6`** (enable `v12_17` `TinyIconRewardShaper` on `stage1_m1008` presets, not just `stage2`), **`F7`** (`grpo_chained_frac=0.0` when shaper is active; blend by `is_tiny` so `GUI-G2` survives on non-tiny boxes), **`F13`** (`use_aepo_adv_norm` enables entropy-weighting standalone without legacy `use_aepo`), **`F17`** (explicit warm-start guard for `subpatch_mlp -> subpatch_offset_head`). |
| **P0-7** | [eval_batched.py](training/stage_a/eval_batched.py#L67-L146) | Wire `--use-local-3x3` into `_decode_batch_rich_preds` (`+0.88pp` free parity with standalone `eval_stage_a.py`). |

### 3.1 Pillar 1: Data Quality, Filtering & High-Res Pro-UI Mix (Target: `+8 to +12pp`)

**Key SOTA principle (`GTA1`, `SE-GUI`, `POINTS-GUI-G`, `UI-Venus-1.5`):** Raw accessibility-tree datasets (`GUI-360`, `OS-Atlas` Windows, `Aria-UI`) have `~20-35%` misaligned/off-screen boxes and raw programmatic labels (e.g. `SplitContainer1`, `btn_04`) that **destroy** text grounding unless filtered.

1. **Automated Teacher + Box-Quality Cleaning Pipeline (`UI-Venus-1.5` / `GTA1` / `SE-GUI` recipe):**
   - **Regex instruction hygiene:** drop raw programmatic identifiers, empty/1-char non-symbol strings, and duplicate coords with conflicting text on the same screenshot.
   - **Bbox sanity & occupancy filter (`POINTS-GUI-G`):** drop degenerate/off-screen boxes, drop oversized "easy" boxes covering `>15%` of screen area in Pro-UI buckets, and cap dense boxes per image so `query_utilization >= 0.85`.
   - **Native-res teacher consistency filter (`UI-Venus-1.5` `69.7% -> 89.7%`):** while running our offline native-res teacher (`Section 3.2`) over `gui360`, `os_atlas_windows`, and `aria_ui_desktop`, **discard any UIA/AT-SPI annotation** whose GT box center disagrees with the teacher's native-res top-3 predictions by `> 200px` AND has teacher probability `< 0.02` inside the GT box (retaining hard-but-valid icon samples where GT box overlaps a visual UI element via edge/gradient variance check, while eliminating broken UIA offsets!).
2. **Activate & Scale In-Repo Pro-UI `data_factory` (`training/data_factory/`):**
   - **Already built on disk and unused in `v10`/`v11`:** `training/data_factory/out/v7_combined/` has **`72,857` clean pro-UI annotations** (`64,007` Track C synthetic `cad/daw/nle/ide/spreadsheet/eda_vector` with `5,241` real npm SVGs, `88.3% >1080p`, `14.2%` ultrawide `32:9`, `69.1%` icons, `69.1%` tiny `<25px` + `8,850` real Linux AT-SPI/Blender `bpy` across Inkscape, GIMP, LibreOffice, Geany, Thunar, Blender).
   - **Scale Track C (`pro_ui_synth.py`) on CPU (`$0 CU`):** `5.31 img/s` -> **`20,000` images (~`320,000` clean 4K/ultrawide pro-UI bboxes) in `~1.05h` CPU / `7 GiB` disk!** Add **multi-window desktop compositing (`POINTS-GUI-G` Complexity Enhancement)**: composite 2-3 semi-overlapping pro-UI windows + OS taskbar/menubar onto a `3840x2160` canvas so Stage-1 must disambiguate identical toolbar icons across competing windows!
   - **Scale Track A/B (`real_linux_harvester.py` + `blender_bpy_extractor.py`)** on CPU for `2,000` more real Blender/GIMP/Inkscape/LibreOffice/VSCode screenshots (`~40k` dense real pro-desktop bboxes).
3. **Balanced Stratified `v12` RAM Cache (`~650k` anns, `max_pack_weight_ratio=3.0`, zero-leakage `v2` 4-hash verified):**

| Source | Target Anns | Share | Purpose & Weight Cap |
| --- | ---: | ---: | --- |
| **`data_factory` Track C Pro-UI Synth (scaled + multi-window)** | `140,000` | `21.5%` | 4K/ultrawide CAD/DAW/NLE/IDE/EDA dense tiny icons & ribbons (`69%` icons, `100%` exact pixel GT) |
| **`data_factory` Track A/B Real Linux + Blender `bpy`** | `35,000` | `5.4%` | Real GIMP/Inkscape/Blender/LibreOffice/VSCode pixel-verified bboxes |
| **`os_atlas_windows` (teacher-cleaned)** | `110,000` | `16.9%` | Real Windows desktop diversity (`weight <= 1.2x`) |
| **`gui360` (teacher-cleaned, high-entropy filtered)** | `90,000` | `13.8%` | Dense Windows/pro UIA **only after noise filtering** (down from `180k` raw!) |
| **`aria_ui_desktop` (teacher-cleaned)** | `85,000` | `13.1%` | Desktop natural-language referring expressions |
| **`os_atlas_macos` + `os_atlas_linux` + `showui_desktop`** | `45,000` | `6.9%` | **Upsampled 2x (`max_pack_weight_ratio=3.0`)** to prevent `v11`'s `-9.94pp` macOS collapse! |
| **`Jedi` desktop subset (`arXiv:2505.13227`, open HF) OR `WaveUI` (leak-filtered)** | `75,000` | `11.5%` | Clean multi-granularity icon + functional desktop expressions (closes icon semantic gap) |
| **`aguvis_desktop` + `uground` (SFT text-anchor / point-only, excluded from GRPO)** | `70,000` | `10.8%` | Preserves broad natural-language text grounding (`ScreenSpot-v2 >= 90%`) |
| **Total `v12` Cache** | **`650,000`** | **`100%`** | **`89.2%` clean bboxes**, balanced Win/Mac/Linux, `~40%` icons, `max_pack_weight_ratio=3.0` |

4. **Multi-Scale & Hard-Negative Augmentation (`MAI-UI` + `POINTS-GUI-G` Resolution Consistency):**
   - Train from step 0 at **`M=1008`** (`768x1344`) + `stage2` (`416x512` 1:1 native).
   - Keep **`stage1_m1008_zoom_prob=0.30`** (`0.35x-0.50x` jittered crops mapped to `M=1008`), **`stage1_multiscale_prob=0.25`** (Mid-2x), and **`hard_neg_prob=0.20`** (calibrating `present_head` for Top-2 peak verification!) in **BOTH SFT and GRPO**.
   - **Defer `FoveaFocus` warp (`fovea_warp_prob=0.0`) from the core `v12` baseline**, then test `v12_10` hybrid rigid-core warp (`0.0` core distortion) + `v12_20` Jacobian loss (`p=1.0`) as an isolated ablation (`A5`) once rigid `0.35x` breaks `58%+`.

### 3.2 Pillar 2: Offline Native-Resolution Teacher Anchoring (`v12_19`, Target: `+6 to +10pp`)

Why no-teacher `M=1008` training stalls around `40-45%`: compressing a `3840x2160` screen to `768x1344` (`24x42` patches) blurs `12px` icons into `<1` patch; without a high-resolution teacher, noisy bboxes force the 2B backbone to forget its pretrained `49.3%-55.5%` visual semantics.

- **Teacher choice (100% open-weight, fits single 96 GiB `G4` or 80 GiB `H100` via vLLM/SGLang):**
  - **Primary (fastest high-SOTA open teacher):** **`UI-Venus-1.5-8B`** (`68.4%` single-pass Pro, `82.4` text / `45.9` icon, `95.9%` v2) or **`MAI-UI-8B + Zoom-In`** (`70.9%` Pro). At `8B` BF16/FP8 on `G4`/`H100` with **vLLM prefix caching across `K=8` queries/image**, labeling `600k` queries (`~75k` unique images) takes **`~1.5-2.5 hours`**!
  - **Stretch / Ensemble teacher:** **`Inkling 2 Mini`** (`76.5%` Pro, `3.4-5.4B` active MoE) or **`Qwen4-35B-A3B`** (`70.0%` Pro, `3B` active MoE), also fitting cleanly on 96 GiB `G4` in FP8/BF16.
  - **Zero-external-model fallback (Self-Distillation):** stock **`LiquidAI/LFM3-VL-2B` at native resolution** (`49.3%` no-think / `55.5%` think) generating native-res multi-crop consensus coordinates -> distills `LFM3-VL-2B`'s own native-res knowledge into `M=1008` 1-step pointer space!
- **Ultra-compact storage (`v12_19` `kd_anchor_loss`, F1 bug already fixed, `0.0` parity diff):**
  - Convert teacher native-res `(x, y)` + sampled spread (or `K=4` temperature samples at `T=0.7`) into a sparse top-16 Gaussian patch distribution on the `24x42` grid (`64 bytes/query` -> only **`41.6 MB` total for `650k` queries**!).
  - **SFT loss:** KL divergence at temperature `tau=1.5` against temperature-scaled teacher `t_tau` blended with GT bbox Gaussian (`lambda_kd = 0.35 -> 0.15` cosine decay) + `v12_19` two-step fallback when GT has zero patch mass.
  - **GRPO anchor:** keep `teacher_kd_lambda=0.10` alongside `DynamicKLController` so RLVR sharpens top-1 clicks without drifting off pretrained text/macOS semantics.

### 3.3 Pillar 3: Architecture, Precision Heads & Optimization Hygiene (Target: `+3 to +5pp`)

1. **Initialization & LR Schedule (Fixing `v11` Semantic Shock):**
   - **Ablate initialization explicitly (`A1`):** compare warm-start from `v10_grpo` vs **fresh init from stock `LiquidAI/LFM3-VL-2B`** with teacher-anchored SFT! Stock `LFM3-VL-2B` starts with intact `49.3%-55.5%` visual grounding and `95.5%` Desktop SS-v2 semantics, whereas `v10_grpo` was already skewed by `88%` point-only data.
   - **Gentle, stable SFT hyperparameters:** `freeze_backbone_steps=50` (trains new `SubPatchOffsetHead` & `InnerZoom` heads first with zero backbone shock!), then unfreeze vision+LLM with **`lr_llm = 8e-5`**, **`vision_lr_mult = 0.25`** (`2e-5`), **`lr_head_mult = 2.5`** (`2e-4`), `cautious_wd = True` (`wd=0.05`), **NS5 Muon** (`orth_method="newton_schulz5"`, note `PolarNorMuon` is retired and aliased to NS5) for 2D backbone weights, `AdamW` for all heads/norms/gates, and **step-counted WSD cooldown** to `lr_scale = 0.10` (`15%` cooldown tail).
2. **`v12_14` `SubPatchOffsetHead` (`+533k` params = `0.028%`, Loom-safe):**
   - Replaces `subpatch_mlp` with bounded `0.5 * tanh(raw / 0.5)` offset head targeting `v10`'s **`16.13pp` intra-patch gap**.
   - Use **`subpatch_gate_mode="soft"`** (weighted by detached `p_gt`) for the first `30%` of SFT steps, annealing to **`subpatch_gate_mode="topk"` (`topk=3`)** so misses never drag sub-patch regression back to `0.5` center.
3. **`v12_12` Sparse Top-K (`K=64`) `InnerZoom` (`+2.13M` params, `11.67x` fewer head FLOPs than `v11`):**
   - Taps `L10/L14/L18` `full_attention` layers (`arXiv:2606.30084`: `InnerZoom-2B 53.5%`, `InnerZoom-4B 66.2%` in 1 forward pass).
   - **Critical `v11` fix:** route `iz_gamma_h` / `iz_alpha_l` to `head_adam` at `lr_head_mult=2.5` (fixing `v11`'s `0.000171` dead gates!), add light aux CE (`0.05` instead of `0.15` to avoid perturbing mid-layers), and register persistent hooks once at model build (zero per-step Dynamo graph breaks!).
4. **`v12_16` `UncertaintyCalibrationHead` (`1,570` params, zero-grad isolated):**
   - Trained with wired `compute_uncertainty_aux_loss` (`weight=0.1`) to emit calibrated `(p_hit, log_expected_err)` (`ECE=0.055`, `Spearman log_err=0.525` on real Pro rows) strictly for selective Pass-2/Top-2 zoom routing.

### 3.4 Pillar 4: Difficulty-Filtered Continuous/AEPO GRPO (`v12_17` + `v12_18`, Target: `+5 to +8pp`)

Drawing directly from `UI-Venus-1.5` (`+6.7pp` 2B / `+6.9pp` 8B from Offline-RL alone), `POINTS-GUI-G` (difficulty filtering), `GUI-G2` (Gaussian reward), `InfiGUI-G1` (AEPO), and `GUI-Libra` (KL trust region):

1. **Offline Difficulty Filtering (`OfflineRefLogitTable`, already in [stage_a_grpo.py](training/stage_a_grpo.py#L197-L504)):**
   - Run 1 fast pre-GRPO pass (`~6 min` on G4) over the bbox-only cache with the converged `v12_sft` checkpoint to dump FP16 `(ref_pointer_logits, ref_subpatch_xy, p_hit, d_box_px)`.
   - **Filter strictly to the learning band (`0.05 <= p_hit <= 0.85` OR `p_hit == 0` with `d_box_px <= 350px`):** eliminates easy solved samples AND noisy/impossible outliers that produce zero-variance groups (`~29%` degenerate groups in `v10/v11`!).
   - Simultaneously eliminates the live BF16 reference forward pass on uncropped views (`+24-33%` GRPO speed!).
2. **Dense Scale-Invariant Reward (`v12_17` + `GUI-G2`, fixing `F6` & `F7`):**
   - Set **`grpo_chained_frac = 0.0`** (closes `F7` 50/50 scale-mixing bug!).
   - Set **`grpo_use_tiny_iou_shaper = True`**, **`grpo_tiny_iou_gate_to_tiny = True`**, AND **enable on `stage1_m1008` presets (closing `F6`)**:
     - For **tiny targets (`min(w, h) < 25px`, `55.7%` of Pro):** `TinyIconRewardShaper` (`GIoU/DIoU + L2 + Gaussian + lifeline`, `75.9x` stronger reward at `227px` mean miss, `6.0x` higher group std).
     - For **non-tiny targets (`>= 25px`):** `GUI-G2` continuous Gaussian point + Bhattacharyya coverage reward (`alpha=0.5`, adaptive `sigma = 0.5 * bbox_wh`).
   - Add **explicit multi-scale Stage-1 crop-capture bonus** (`0.5 * in_035_crop + 0.5 * r_dense`) so Stage-1 RL maximizes BOTH direct clicks AND Pass-2 `0.35x` crop capture (`63.7% -> 82%+`).
3. **AEPO Advantage Norm + Asymmetric Clipping + Dynamic KL (`v12_18`):**
   - Scale-aware degenerate group masking + asymmetric PPO clipping (`eps_pos=0.20`, `eps_neg=0.30`, widening negative exploration suppression on high-entropy rows).
   - **`ppo_epochs = 2`** (in `v10`/`v11`, `ppo_epochs=1` made `ratio == 1.0` so clipping was dead code!) + **`G = 16`** rollouts/query (`0` extra LLM FLOPs in head-space, halving gradient variance!).
   - **`DynamicKLController` (`target_kl=0.04`, `beta in [0.005, 0.25]`)** + **`ema_decay = 0.0`** in GRPO (never anchor GRPO back to SFT init!) + **`lr_llm = 2e-5`** with clean WSD cooldown to `0.10`.

### 3.5 Pillar 5: Fast Inference-Time Zoom & Selective Multi-Peak Verification (Target: `+4 to +7pp` over S1)

Keeping `flowz13` `8060S` fast (`14.87 ms` measured on `M=32` streaming dirty crops in `BENCH_RUNTIME_V2.md`; analytical estimates below for cold `M=1008` / `M=208` desktop clicks remain unverified on hardware until benchmarked):

| Screen / Confidence Regime | Trigger Condition (Zero GT Peeking) | Passes Executed | Loom/HRX Latency Est. | Role |
| --- | --- | --- | ---: | --- |
| **1. Standard / FHD (`< 2000px`)** | `max(W, H) < 2000` | **1 pass:** `M=1008` (`unified_ptr` + `--use-local-3x3`) | **`~255-308 ms` *(est., `14.87 ms` for `M=32` delta)*** | Preserves `>= 90%` `ScreenSpot-v2` (streaming delta ticks stay `60+ Hz`) |
| **2. Confident 2K/4K (`Q1-Q3`, `~65%` of Pro)** | `max(W, H) >= 2000` & `H_norm <= 0.45` (or `p_hit >= 0.40`) | **2 passes:** Pass-1 `M=1008` (`unified_ptr`) -> Pass-2 trained `0.35x` `M=1008` (`--use-local-3x3`) | **`~510-616 ms` *(est.)*** | `1:1` native 4K resolution around Peak #1 (`v10` `Q1` already hits `71.84%`!) |
| **3. Ambiguous 2K/4K (`Q4-Q5`, `~35%` of Pro)** | `max(W, H) >= 2000` & (`H_norm > 0.45` or `p_hit < 0.40`) & Peak-2 (`r=2` NMS) `conf2/conf1 >= 0.45` | **Width-Search (`+1` crop):** Batch Pass-2 `0.35x` crops around **Top-2** NMS peaks; select winner by calibrated `present_logit + 0.5 * log(peak_conf)` | **`~765-924 ms` *(est.)*** | Attacks `Q4/Q5` (`18%` -> `40%+`) using `r@1 -> r@3` (`+11.58pp` headroom!) & real hard-neg `present_head` |
| **4. Agreement-Gated Fine Snap (Optional `GroundCascade`)** | `L2(p_pass1, p_pass2) > tau_res` (`v12_05`: `16.6` `<4MP`, `14.3` `>=4MP`; `~25%` of 4K) | **`+1` cheap `M=208` pass:** `416x512` 1:1 native snap (`~67 ms` measured LLM+vis) | **`+67 ms`** (25% of 4K) | Catches residual sub-patch misses on `<16px` CAD/IDE icons while staying below 3-stage's `2.99` avg calls (`~2.4` avg calls on Pro) |

### 3.6 Realistic Non-Additive Accuracy Projection (`40.80%` -> `58-65%+`)

Because data, teacher KD, precision heads, RLVR, and inference zoom partially overlap on the same samples, we budget **incremental marginal gains** (not naive sum of individual levers):

| Stage / Cumulative Recipe | Expected `ScreenSpot-Pro` | Marginal Delta | Expected `ScreenSpot-v2` | Key Evidence Anchor |
| --- | ---: | ---: | ---: | --- |
| Active Best (`v10_grpo`, 3-stage) | `40.80%` | baseline | `87.42%` (`88.05%` 3x3) | Measured full `2,853` |
| **+ P0 bugfixes + Clean balanced 650k cache + `data_factory` Pro-UI + Full `M=1008` SFT** | `48.0% - 51.0%` | `+7.2 to +10.2pp` | `90.0% - 92.0%` | Recovers stock `LFM3-VL-2B` no-think (`49.3%`) + fixes `v10`'s 0-Windows/19-step starvation |
| **+ Offline Native-Res Teacher KD (`v12_19`, `UI-Venus-1.5-8B` / `MAI-UI-8B`) + `v12_14` SubPatch + Fixed `v12_12` Sparse `InnerZoom`** | `53.0% - 57.0%` | `+5.0 to +6.0pp` | `91.5% - 93.5%` | Bridges 4K->`M=1008` blur + `16.13pp` intra-patch gap (`InnerZoom-2B 53.5%`, `MAI-UI-2B 57.4%`) |
| **+ Difficulty-Filtered `v12_17` Tiny-IoU + `GUI-G2` + `v12_18` AEPO/Dynamic-KL GRPO (`G=16, E=2`)** | `57.0% - 61.5%` | `+4.0 to +4.5pp` | `92.0% - 94.0%` | Matches `UI-Venus-1.5-2B` Offline-RL jump (`+6.7pp`, discounted to `+4-4.5pp` post-KD) |
| **+ Resolution-Gated `0.35x` + `Q4/Q5` Top-2 Peak Verification + `--use-local-3x3` + `GroundCascade` `M=208`** | **`60.0% - 66.0%`** | `+3.0 to +4.5pp` | **`92.5% - 94.5%`** | Matches `MAI-UI-2B + Zoom-In` (`62.8%`, `+5.4pp`) & `PreView 2B` (`59.3%`) |

- **Conservative target:** **`58-60%`** (even with stock native-res `LFM3-VL-2B` self-distillation only).
- **Expected target:** **`61-65%`** (with `UI-Venus-1.5-8B` / `MAI-UI-8B` offline native-res teacher + `Q4/Q5` Top-2 verification).

---

## 4. `G4` (96 GiB Blackwell) & `H100` (80 GiB) Training MFU & Throughput Audit

### 4.1 Measured `v10` / `v11` Baseline Telemetry (Primary `G4` Logs)

Hardware reference: `G4` (`RTX PRO 6000 Blackwell`, `96 GiB`, `504.0 TFLOP/s` BF16 peak in [train_executioner.py](training/train_executioner.py#L92)); `H100 SXM5` (`80 GiB`, `989.0 TFLOP/s` BF16 peak, `1.96x` compute).

| Run | Config | Step Time (Preflight -> Live) | Achieved TFLOP/s / MFU | `eff_util` | Peak VRAM / 96 GiB | Queries / sec (Stage-1) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `v10_sft` | `b=(8,16), k=4, ga=16, shared_vis=T, T_q=32, ac=full, ema=0.995` | `7.93s -> 9.71s` (`M=1008`) | `150.73` / `29.91%` | `39.33%` | `29.79 GiB` (`31%`) | `52.7 q/s` *(wasted 60% pad/empty slots)* |
| `v10_grpo` | `b=(8,16), k=4, ga=16, shared_vis=T, T_q=32, ac=full, live_ref, ema=0.0` | `10.40s -> 10.25s` | `145.70` / `28.91%` | `89.30%` | `33.38 GiB` (`35%`) | `49.9 q/s` |
| `v11_sft` | `b=(8,16), k=2, ga=16, shared_vis=F, T_q=141, ac=full, ema=0.995` | `11.77s -> 13.03s` | `178.95` / `35.51%` | `88.84%` | **`27.46 GiB` (`29%`)** | **`19.6 q/s`** |
| `v11_grpo` | `b=(8,16), k=2, ga=16, shared_vis=F, T_q=141, ac=full, live_ref, ema=0.995` | `14.55s -> 15.81s` | `147.39` / `29.24%` | `90.41%` | **`31.16 GiB` (`32%`)** | **`16.2 q/s`** |

### 4.2 Architectural Clarification: What Applies (and What Is N/A) to Executioner

- **vLLM / SGLang rollout vs HF `generate`:** **N/A (`1.0x`) for student Stage A GRPO** because Executioner is 100% single-pass pointer (`sample_grpo_actions` at [stage_a_grpo.py](training/stage_a_grpo.py#L616-L672) samples `G` actions directly from `[B*K, P]` logits without ever calling `generate()`). **DO use vLLM/SGLang with prefix caching (`8-15x` speedup)** for the one-time offline native-res teacher labeling pass (`Section 3.2`)!
- **Image-token KV-cache prefix sharing across `G=8..16` rollouts:** **Already 100% shared (`0` extra vision/LLM forwards for `G`)** in `stage_a_grpo.py`! Increasing `G=8 -> 16` costs `<0.2%` wall time.
- **Image-token prefix sharing across `K=4..8` queries on the SAME screenshot (`shared_visual_prefix`):** **CRITICAL LEVER** - implemented in [run_v6e_stage_a_v2.py](training/run_v6e_stage_a_v2.py#L755-L1197) (`v10` used it) and accidentally turned OFF in `v11`!
- **`liger-kernel` fused linear CE (`lm_head`):** **N/A (`1.0x`)** because Stage A skips the 128k `lm_head` completely and `P=1008` pointer CE/KL is only `~1-3 ms/micro` (`<1%` G4, `1.5-3%` H100). **HOWEVER**, `liger-kernel` **Fused RMSNorm (`48` LLM sandwich norms + `28` vision norms), Fused SwiGLU (`38` layers), and Fused RoPE** DO apply directly (`1.04-1.08x` on top of clean `torch.compile` + `20-30%` lower activation VRAM).

### 4.3 Ranked `G4` & `H100` MFU Optimization Checklist (Quantified Speedups)

| Priority | Bottleneck (Exact File & Line) | Concrete Fix | `G4` Speedup (Per Step / Queries/s) | `H100` Speedup (Per Step / Queries/s) | VRAM Impact |
| --- | --- | --- | --- | --- | --- |
| **1. Disable / Relax Activation Checkpointing** | [hbm_preflight.py](training/stage_a/hbm_preflight.py#L67-L80), [train_loop.py](training/stage_a/train_loop.py#L390-L393): defaults to `ac_mode="full"` (recomputing all 14 vision + 24 LLM layers = `+33%` FLOPs) while **`65-68 GiB` VRAM sits idle**! | Set `--ac-mode off` at `b=(8,16)` (fits `~46-54 GiB` on 96 GiB `G4` & 80 GiB `H100` with `shared_visual_prefix=True`) OR `--ac-mode lm_every3` at `b=(16,32), ga=8`. | **`1.28x - 1.35x`** (`+11-14pp` MFU) | **`1.30x - 1.38x`** (`+15-20pp` MFU) | `+18 to +26 GiB` (still `<= 58 GiB / 80-96 GiB`) |
| **2. Restore `shared_visual_prefix=True, K=4..8, T_q=32` + Cached `FlexAttention` Mask** | [run_v6e_stage_a_v2.py](training/run_v6e_stage_a_v2.py#L982-L1197), [geometry.py](training/stage_a/geometry.py#L57-L70): `v11` ran `K=2, T_q=141` (`109` PAD tok, `2,304` LLM tok/2q = `1,152` tok/q). Also `build_shared_prefix_attention_mask` rebuilds a dense 4D float mask (`torch.eye`) every step, kicking SDPA off FlashAttention! | Restore `shared_visual_prefix=True, pack_k=4` (`1,139` tok/4q = `285` tok/q, **`4.05x` fewer LLM tok/q**) or `pack_k=8` (`1,267` tok/8q = `158` tok/q, **`7.28x` fewer LLM tok/q**) + `spatial_pack=True`. Replace fresh 4D float mask with a **cached static PyTorch `FlexAttention` `BlockMask`** (or cached mask per bucket) so global+SWA attention stays Flash-speed (`+12-18%`). | **`2.2x - 3.1x` queries/s** (`1.12-1.18x` attention kernel vs `v10`) | **`2.4x - 3.3x` queries/s** (`1.15-1.20x` attention kernel) | `-6 to -10 GiB` vs unshared `K=4` |
| **3. Eliminate Live Uncached GRPO Ref Forward** | [train_loop.py](training/stage_a/train_loop.py#L648), [train_loop.py](training/stage_a/train_loop.py#L1003-L1029): runs a full BF16 vision+LLM ref forward on every GRPO micro-step (**measured `+2.78s/opt` = `+24.4%` in `v11`, `+32.8%` in `v10`**). | Enable precomputed **`OfflineRefLogitTable`** (already built at [stage_a_grpo.py](training/stage_a_grpo.py#L197-L504)!) for uncropped Stage-1 views + `StationaryRefLogitCache`, and rely on `teacher_kd_lambda` + SFT anchor on random crops (`need_live_ref=False`). | **`1.24x - 1.33x`** (GRPO) | **`1.26x - 1.35x`** (GRPO) | **`-3.57 GiB`** freed! |
| **4. Move `ModelEMA` On-GPU (and `ema=0` in GRPO)** | [train_loop.py](training/stage_a/train_loop.py#L1524-L1530), [run_v6e_stage_a_v2.py](training/run_v6e_stage_a_v2.py#L134-L152): calls `cuda.synchronize()` + copies `3.84 GB` D2H -> FP32 CPU (`23 GB` host RAM traffic) every step (**measured `+1.25s/opt`**!). | Keep EMA shadow on-GPU (`3.57 GiB` BF16 or `7.14 GiB` FP32) updated via `torch._foreach_lerp_` (`< 4 ms`, **300x faster**!). Keep `ema_decay=0.0` in GRPO. | **`1.11x`** (SFT) / **`1.09x`** (GRPO) | **`1.20x - 1.25x`** (fixed `1.25s` eats >20% of faster `H100` step!) | `+3.57 GiB` (BF16) or `+7.14 GiB` (FP32) |
| **5. Fix `torch._dynamo` `recompile_limit (8)` Eager Fallback & Hook Churn** | [run_v6e_stage_a_v2.py](training/run_v6e_stage_a_v2.py#L1218-L1225), [train_executioner.py](training/train_executioner.py#L393-L431): live `v10_sft` & `v11_grpo` logs confirm `recompile_limit (8)` hit -> silent eager fallback (`v10_sft` MFU dropped `37.39% -> 29.91%`, `-7.5pp`!). `_MidLayerCaptureContext` registers/removes 3 hooks every micro-step. | Set `torch._dynamo.config.cache_size_limit = 64`, remove AC (eliminates `forward_with_checkpointing` guard collisions), drop live `ref_inner` compile collision, and make `InnerZoom` hooks persistent/static (toggle boolean buffer, zero hook churn). | **`1.12x - 1.20x`** (recovers lost MFU) | **`1.18x - 1.28x`** (eager launch tax is steeper on H100) | `0` |
| **6. Kill CPU `FoveaFocus` `_erf_vec` & GIL Dataloader Stalls** | [foveafocus.py](training/stage_a/foveafocus.py#L20-L27), [foveafocus.py](training/stage_a/foveafocus.py#L230-L250), [prefetch.py](training/stage_a/prefetch.py#L1395-L1402): `~30k-100k` pure-Python `math.erf` calls + `100 MB` FP32 CPU `grid_sample` inside GIL-bound 8-thread `ThreadPoolExecutor`. | Replace `_erf_vec` with `torch.erf` and execute `F.grid_sample` **on GPU in BF16** (`<0.5 ms`/4K img). Switch JPEG decode to `ProcessPoolExecutor` / `torchvision.io.decode_jpeg` (or `nvJPEG`) + pinned async H2D stream (`non_blocking=True`). | **`1.03x - 1.08x`** (removes jitter) | **`1.30x - 2.00x`** *(prevents catastrophic H100 GPU starvation once micro-step drops `<200 ms`!)* | `<0.5 GiB` |
| **7. `liger-kernel` Norms/SwiGLU + Triton `ShortConv` Backward + Optimizer & Sync Hygiene** | [optim_and_losses.py](training/optim_and_losses.py#L291-L332) (400-iter Python copy loop `0.362s/opt`), [train_loop.py](training/stage_a/train_loop.py#L1154), [train_loop.py](training/stage_a/train_loop.py#L1503) (16 CUDA syncs/opt when `aepo_dynamic_kl=True`!), `lfm3_conv.py:101-110` (disables Triton `lfm3_causal_conv1d` whenever `grad_enabled()`), missing TF32. | Enable `torch.set_float32_matmul_precision("high")`; apply `liger-kernel` `LigerRMSNorm`/`LigerSwiGLUMLP`; fuse `MuonAdamWHybrid` master copy via `torch._foreach_copy_`; hoist `float(grpo_kl)` out of micro-step loop to once-per-opt; use `causal-conv1d` CUDA kernel for 13 `ShortConv` (`k=7`) layers; double micro-batch `b=(16,32), ga=8`. | **`1.08x - 1.15x`** | **`1.15x - 1.25x`** | `-15-25%` act VRAM (enables `b=(16,32)`) |

### 4.4 Compounded Non-Double-Counted End-to-End Speedup Summary

Accounting for Amdahl's law overlap (e.g. eliminating Dynamo fallback overlaps partially with `liger-kernel`; removing live ref removes its own compile collision):

| Metric | `v11` Baseline (`G4`) | `v12` Implemented Current (`G4`, `96 GiB`) | `v12` Implemented Current (`H100`, `80 GiB`) |
| --- | --- | --- | --- |
| **SFT per-opt step time** *(same tokens/opt)* | `13.03s` (`35.5%` MFU) | **`~8.8 - 10.6s`** (`42 - 52%` realistic MFU without unimplemented ShortConv/FlexAttention; `58-64%` only AFTER fused ShortConv + FlexAttention land) | **`~4.6 - 5.6s`** (`42 - 52%` realistic MFU; `ac_mode="lm_every3"` required at `b=(16,32)` due to real `98.2 KB/tok/L` + `7.14 GiB` FP32 GPU EMA) |
| **GRPO per-opt step time** *(same tokens/opt)* | `15.81s` (`29.2%` MFU) | **`~8.5 - 10.2s`** (`42 - 52%` realistic MFU, **`1.55 - 1.85x`**) | **`~4.4 - 5.4s`** (`42 - 52%` realistic MFU) |
| **Effective Grounding Queries / sec** *(with `shared_visual_prefix=T, K=4..8, T_q=32`)* | `19.6 q/s` SFT / `16.2 q/s` GRPO | **`65 - 95 q/s`** (**`3.3x - 5.0x`** vs `v11` G4) | **`110 - 175 q/s`** (**`5.6x - 9.0x`** vs `v11` G4) |
| **Peak VRAM** *(corrected `98.2 KB/tok/L` + `7.14 GiB` FP32 GPU EMA)* | `27.5 - 31.2 GiB` | `~46 - 54 GiB` / `96 GiB` (`b=8,16, ac=off` safe!) | `~46 - 54 GiB` (`b=8,16, ac=off`) OR `~48 - 58 GiB` (`b=16,32, ac=lm_every3`; `b=16, ac=off` risks `62.4-76 GiB` OOM!) |

> **Practical Impact on `v12` Quality:** At `4.1x-6.5x` higher queries/sec on `G4` (or `7.5x-11.5x` on `H100`), a standard `180m` SFT + `90m` GRPO run processes **~`3.5-5.0` full epochs over the clean `650k` cache** AND finishes WSD cooldown cleanly to `lr_scale=0.10` with zero CU budget increase!

---

## 5. Crisp Staged Ablation & Execution Plan (Zero Wasted CU)

Every stage has a hard measurable Go/No-Go gate before advancing.

### Phase 0: Local CPU Pre-Flight & Data Factory (`$0 CU`, `~3h` CPU wall)
1. Apply **P0-1 through P0-7** fixes + unit test suite (`pytest` verifying: `best_opt` restore overwrites `merged_strict` with `max_abs_diff == 0.0` and zero `uuid` crash; `iz_gamma_h`/`iz_alpha_l` receive non-zero `head_adam` grads; `v12_17` fires on `stage1_m1008`; `F7` scale-mixing blocked; `eval_batched.py --use-local-3x3` matches standalone).
2. Run CPU `training/data_factory/pro_ui_synth.py` (with multi-window desktop compositing added) for `20,000` images (`~320k` clean 4K/ultrawide pro-UI bboxes) + `real_linux_harvester.py` (`+2,000` real Linux/Blender imgs); run `v2` 4-hash zero-leakage check (`overlap_count == 0`).

### Phase 1: `G4` / `H100` MFU & Throughput Validation Gate (`~15 min` GPU)
1. Run 30-step preflight benchmark toggling: (a) `ac_mode="off"`, (b) GPU EMA, (c) `shared_visual_prefix=True, pack_k=4/8, T_q=32` + cached/FlexAttention mask, (d) `cache_size_limit=64` + static `InnerZoom` hooks, (e) `OfflineRefLogitTable` (`need_live_ref=False`), (f) GPU BF16 FoveaFocus + async pinned loader.
2. **Gate:** `zero` Dynamo `recompile_limit` warnings, **`>= 55%` MFU**, **`>= 4.0x` queries/s** vs `v11` `G4` baseline, peak VRAM `<= 75%` of card HBM.

### Phase 2: Offline Native-Res Teacher Labeling & UIA Cleaning (`~2h` GPU, one-time reusable asset)
1. Serve `UI-Venus-1.5-8B` (or `MAI-UI-8B`) via vLLM with image prefix caching on `G4`/`H100` over the `650k` candidate cache (at native res up to `2500px` / `0.5x` crop for 4K).
2. Output: (i) **`42 MB` `v12_19` sparse top-16 soft-heatmap store** (`64 B/query`), and (ii) **cleaned `v12` manifest** dropping raw `gui360`/`os_atlas_windows`/`aria_ui` samples where UIA GT disagrees catastrophically with teacher + visual edge check. Back up the `42 MB` heatmap store + manifest to Drive!

### Phase 3: Controlled `v12` Ablation Ladder (`ScreenSpot-Pro` full `1,581` + `ScreenSpot-v2` `1,272`)

| Run | What Changes vs Previous Run | Budget (`G4` / `H100`) | Go / No-Go Target (`ScreenSpot-Pro` / `v2`) | Question Answered |
| --- | --- | --- | --- | --- |
| **`A0` (Sanity Re-Run)** | `v10_grpo` warm-start + **P0 bugfixes** + MFU stack + clean balanced `650k` cache (`data_factory` included, no teacher yet, `lr=8e-5`, `fovea_warp=0.0`) | `90m` / `45m` | **`>= 47.0%` Pro** / `>= 89.5%` v2 | Proves P0 fixes + clean data + `data_factory` beat `v10` (`40.8%`) by `+6pp+` without teacher. |
| **`A1` (Init & Teacher KD)** | Compare **fresh stock `LFM3-VL-2B`** vs `v10_grpo` warm-start with **`v12_19` native-res Teacher KD** (`lambda=0.35->0.15`, `tau=1.5`) + `stage1_m1008_zoom_prob=0.30` + `hard_neg_prob=0.20` | `150m` / `75m` (each; pick winner at 45m micro-val) | **`>= 53.0%` Pro** / `>= 91.5%` v2 | Quantifies exact native-res teacher KD gain AND whether fresh `LFM3-VL-2B` (`49.3%` base) beats `v10_grpo` warm-start. |
| **`A2` (Precision Heads)** | Best of `A1` + **`v12_14` `SubPatchOffsetHead`** (`soft -> topk` gated) + **fixed `v12_12` Sparse `InnerZoom`** (`K=64`, `head_adam` LR, `freeze_backbone_steps=50`) + `v12_16` `UncertaintyCalibrationHead` | `150m` / `75m` | **`>= 56.0%` Pro** (`s1_ptr >= 28%`!) / `>= 92.0%` v2 | Verifies `iz_gamma_h > 0.05` (actually active!) and closes `16.13pp` intra-patch gap. |
| **`A3` (v12 RLVR GRPO)** | Warm-start from `A2` + **`OfflineRefLogitTable` difficulty filter (`0.05 <= p_hit <= 0.85`)** + **`v12_17` Tiny-IoU (stage1+2, `chained=0.0`) + `GUI-G2`** + **`v12_18` AEPO + `DynamicKL`** + `G=16, ppo_epochs=2, ema=0.0, kd=0.10` | `90m` / `45m` | **`>= 60.0%` Pro** (`3-stage` or `2-pass 0.35x`) / `>= 92.5%` v2 | Converts Pass-1 `r@1 -> r@5` ranking headroom into top-1 & tiny-icon accuracy. |
| **`A4` (Fast Zoom Inference Eval, `$0 CU`)** | Evaluate `A3` with: (i) `s1 + 3x3`, (ii) `2-pass 0.35x + 3x3`, (iii) **res-gated `0.35x` + `Q4/Q5` Top-2 peak verification + `32:9` UW 2-pane + conditional Pass-3 `2x` snap**, (iv) **`+ GroundCascade` `M=208`** | `20m` eval | **`62.0% - 66.0%` Pro** at `<= 2.5` avg calls (`~650-736 ms` cold 4K analytical est., `<= 16 ms` `M=32` streaming ticks; full-frame `8060S` latency unverified on hardware) | Locks optimal accuracy-vs-latency operating point for Loom/HRX deployment. |
| **`A5` (Optional Stretch: Hybrid Warp)** | Fine-tune `A3` `+45m` with `v12_10` hybrid rigid-core warp (`0.0` core distortion) + `v12_20` Jacobian loss (`p=1.0`, GPU BF16 warp) | `45m` / `25m` | **`+1.5 to +3.0pp`** over `A4` (`Q4/Q5` periphery recovery) | Tests whether trained distortion-free foveated warp beats rigid `0.35x` without hurting `s1`. |

### Kill-Gates to Unlock Stage B / `runtime/` Integration
- **Hard Pass:** `ScreenSpot-Pro >= 60.0%` (untouched `final_test` & full `1,581`, zero-leakage) AND `ScreenSpot-v2 >= 91.0%`, with `reload_parity max_abs_diff == 0.0`, `Q4_0`/`Q4_K_M` quantized drop `<= 1.5pp`, and `flowz13` `8060S` `M=32` streaming delta-crop motor latency `<= 16 ms` (`60+ Hz`, matching measured `14.87 ms` in `BENCH_RUNTIME_V2.md`, with cold full-frame `M=1008` / 2-pass latency benchmarked on hardware separately).
