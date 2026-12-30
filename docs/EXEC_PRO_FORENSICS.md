# Executioner Stage A Grounding Forensics: `v10_grpo` (`40.80%` Pro) Miss Taxonomy & `v11` (`35.04%`) Regression Analysis

- **Date:** `2026-12-25`
- **Scope:** Stage A 1-step pointer grounding ONLY (`LFM3-VL-2B`, `M=1008`, `14.87 ms` p50 Loom/HRX budget). Target: `60-70%` `ScreenSpot-Pro`.
- **Execution Constraints Observed:** 100% CPU read-only analysis (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`). Zero GPU/NPU usage, zero `colab` commands, zero edits to existing checkpoints, training scripts, or eval outputs.
- **Reproducible Analysis Script:** [scripts/analyze_pro_failures.py](scripts/analyze_pro_failures.py) (pure Python stdlib, `~1.2s` runtime on CPU, zero torch/GPU imports).

---

## 0. Executive Summary & Honest Data Inventory

### Key Findings at a Glance
1. **Where the `59.20%` (`936/1,581`) `v10_grpo` `ScreenSpot-Pro` misses come from (quantified on `foveafocus_v10_per_sample.jsonl`, `972/1,581 = 61.48%` misses on 2-pass `0.35x`):**
   - **Coarse Stage-1 localization misses (`gt_center_in_crop_035 == False`): `571/972` (`58.74%` of misses, `36.12%` of all Pro).** Driven by `Dev/IDE` (`43.2%` in-crop), `OS` (`49.0%`), `4K` (`48.1%`), and `icon` targets (`55.0%`), rooted in `v10`'s extreme desktop bbox starvation (`2,058` unique desktop bbox images; `0` Windows / `0` Aria-UI / `0` GUI-360) and only `~19` SFT optimizer steps at `M=1008` (`opt=668 -> 687`).
   - **In-crop Stage-2 fine-grounding misses (`gt_center_in_crop_035 == True`): `401/972` (`41.26%` of misses, `25.36%` of all Pro).** Even when Stage-1 captures the target inside the zoomed crop (`1,007/1,581`), Stage-2 misses `39.82%` of them (`206` far in-crop distractors `>5%` screen, `102` adjacent buttons `2-5%`, `62` tight near-misses `<=2%`, and `31` direct regressions of Stage-1 hits).
   - **Ultrawide `32:9` (`3840x1080` & `5120x1440`) aspect-ratio catastrophe: `242/1,581` (`15.31%` of Pro), `209/972` (`21.50%` of all `0.35x` misses).** Fixed `768x1344` (`AR=1.75`) letterboxing wastes `50.8%` of all `1,008` vision tokens on dead gray padding (`1344x378`, `11.8` patches tall). Single-pass `s1_ptr` drops `7.9x` (`2.07%` vs `16.28%` standard AR), conditional in-crop accuracy collapses `-41.27pp` (`24.44%` vs `65.71%`), and 3-stage accuracy on the 4 pure-ultrawide apps (`autocad`, `inventor`, `solidworks`, `illustrator`, `n=212`) is **`15.57%`** vs **`44.70%`** on the other 22 apps (`n=1,369`).
   - **Tiny target dominance:** Targets covering `<0.05%` of screen pixels (`n=929`, `58.76%` of Pro, `61.0%` icons) account for **`657/972` (`67.59%`) of all `0.35x` misses** (`29.28%` hit rate vs `78.00%` for `0.2-1.0%` targets).
   - **Format/parse/refusal errors: `0` (`0.00%`).** Architecturally impossible: `PointerAttentionHead` / `InnerZoomPointerHead` decode dense finite logits + `sigmoid` sub-patch offsets directly into `[0, 1000]^2` without text generation (`lm_head` skipped).
   - **Clarification on `--use-local-3x3`:** Verified in [train_executioner.py:558-606](training/train_executioner.py#L558-L606), `--use-local-3x3` is **NOT** a 3x3 image crop grid; it is a **3x3 patch neighborhood soft-argmax** around the argmax patch that adds `+0.88pp` on `v10_grpo` (`39.28% -> 40.16%`) and `+0.63pp` on `v11_grpo` (`34.66% -> 35.29%`) over standalone `fused_local`.

2. **Why `v11` no-teacher regressed (`40.80% -> 36.05%` SFT -> `35.04%` GRPO Pro; `87.42% -> 83.88%` v2):**
   - **Asymmetric text collapse:** **`-86 / -91` lost Pro hits (`94.5%` of the entire `v11` regression)** were **text** targets (`49.13% -> 40.33%`, `-8.80pp`; `ScreenSpot-v2` text `-4.46pp`), while **icons** stayed nearly flat (`27.32% -> 26.49%`, `-0.83pp`, with `v11_grpo` gaining `+11` icon hits over `v11_sft` while losing `-27` text hits!). macOS collapsed `-9.94pp` (`word -20.24pp`, `vmware -12.19pp`, `matlab -11.83pp`, `pycharm -11.53pp`).
   - **Seven compounding bugs & hyperparameter regressions verified directly in code, logs, and binary checkpoints:**
     1. **Apples-to-oranges best-checkpoint export bug** ([stage_a/train_loop.py:1404-1412,1432,1642,1648](training/stage_a/train_loop.py#L1404-L1412)): compared composite `best_score = 0.7 * bal_s3 + 0.3 * pro_s1` (`0.5061` SFT / `0.4813` GRPO) against unweighted `final_score = bal_s3` (`0.6100` / `0.6092`), making `best_score > final_score` **mathematically impossible** and throwing away `v11_sft` peak `opt=0420` (`41.55%` Pro / `87.83%` v2 micro-val) for drifted `opt=0830` (`35.92%` Pro). Plus latent `NameError` (`uuid` unimported in `_export_from_cpu_dicts` at [stage_a/export.py:346](training/stage_a/export.py#L346)).
     2. **`fovea_warp_prob > 0` silently killed `stage1_multiscale_prob` (`0.50 -> 0.0`) and Stage-1 `hard_neg_prob` (`0.35 -> 0.0`)** ([stage_a/prefetch.py:538-541,617-624](training/stage_a/prefetch.py#L538-L541)), dropped the anchor query on `~72%` of warped packs ([stage_a/prefetch.py:729-740](training/stage_a/prefetch.py#L729-L740)), sheared non-anchor text up to `~6:1`, and passed unwarped `orig_wh` with warped bboxes ([stage_a/prefetch.py:834-835](training/stage_a/prefetch.py#L834-L835)), inverting small-target loss weights and GRPO pixel thresholds.
     3. **`InnerZoom` gates never turned on while its aux loss poisoned the backbone & GRPO:** Binary inspection of `v11` `action_heads.fp16.safetensors` proves `iz_gamma_h = 0.000171` (SFT) / `0.000246` (GRPO) and `iz_alpha_l = [0.000769, 0.002680, 0.002373]` -> `[0.001348, 0.003157, 0.002861]` (`<0.3%` contribution; 1D gates routed to `0.1 * lr_llm`). Meanwhile `innerzoom_aux_weight=0.15` fired random-init `L14/L18` 1-hot CE into the unfrozen backbone (`freeze_backbone_steps=0`, step-3 SFT `loss=7.10` vs `v10` `2.52`) and remained active inside `v11_grpo` ([stage_a_grpo.py:1491-1505](training/stage_a_grpo.py#L1491-L1505), doubling GRPO loss to `1.83` vs `0.96`).
     4. **Over-aggressive warm-start optimization & missing regularizers:** `lr_llm` raised `+33%` (`1.5e-4 -> 2.0e-4`), `vision_lr` raised `+55.6%` (`4.5e-5 -> 7.0e-5`, `freeze_backbone_steps=0`), `cautious_wd=False`, `spatial_pack=False`, `pack_k=2` (vs `4`), `ema_decay=0.995` enabled during short `342`-step `v11_grpo` (vs `0.0` in `v10_grpo`), and `grpo_chained_frac` doubled `0.125 -> 0.250` onto Stage-2 batches. CPU 425-tensor weight diff confirms `v11_sft` shifted every LLM layer `2.4%-3.8%` L2 and shrank every weight norm, while `v11_grpo` moved `vision_tower` `2.0x` further than `v10_grpo`.
     5. **Data-mix skew against macOS/text grounding:** `v11` RAM cache (`602,426` anns) shifted to `79.7%` Windows/UIA (`gui360` `180k`, `os_atlas_windows` `160k`, `aria_ui` `140k`), squeezing `os_atlas_macos` to `2.08%` (`12,506`) and `aguvis+uground` text/point grounding from `88.1%` down to `14.9%`.

### Honest Data Inventory (What Exists on Disk vs Gaps)
| Artifact Type | Available on Disk | Granularity | Missing / Gap |
| --- | --- | --- | --- |
| Per-sample `ScreenSpot-Pro` JSONL (`n=1,581`) | `v10_grpo` ([foveafocus_v10_per_sample.jsonl](training/results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl)), `v8` ([per_sample.jsonl](training/results/stage_a_v8_zoom_probe/per_sample.jsonl)) | Exact per-sample hits, L2 center errors, `r@1/3/5`, `in_crop_035`, entropies, `area_px2`, `orig_w/h`, app, OS, `ui_type` | No raw `(pred_x, pred_y)` or GT bbox rectangles saved; no `v11`, `ScreenSpot-v2`, or 3-stage `local3x3` per-sample JSONL |
| Aggregate eval JSONs (`2,853` & untouched `2,596`) | All runs `v5`, `v6`, `v7`, `v8`, `v10_sft`, `v10_grpo`, `v11_sft`, `v11_grpo` (`3stage`, `fused_local`, `local3x3`, `2pass035`, `GroundCascade`) | Exact hits/totals & `mean_center_err_norm1000` by stage (`s1/s2/s3`), all 26 Pro apps, 8 v2 platforms, `text/icon`, `tiny <25px`, `recovered/regressed` | Verified in [eval_stage_a.py:107-169](training/eval_stage_a.py#L107-L169) and [stage_a/eval_batched.py:725-734](training/stage_a/eval_batched.py#L725-L734): neither harness persists per-sample predictions |
| Training logs, manifests, summaries, merged checkpoints | Complete for `v10_sft`, `v10_grpo`, `v11_sft`, `v11_grpo` (`*.log`, `*_summary.json`, `*_manifest.json`, `merge_report.json`, `action_heads.fp16.safetensors`, `merged_lfm3_vl_2b`) | Every `EVAL-3S` micro-val step, full `cfg` diff, exact source counts, exact CPU tensor weights | Raw `ScreenSpot-Pro` screenshots not stored locally (only 28 shootout images), so visual icon-vs-background click inspection is unverified on pixels |

---

## 1. Historical & Cross-Harness Scoreboard (`v5` through `v11`)

All values verified directly by [scripts/analyze_pro_failures.py](scripts/analyze_pro_failures.py):

| Run / Eval Artifact | Pro `s1` | Pro `s2` | Pro Final | Pro Text (`977`) | Pro Icon (`604`) | Pro Tiny (`880`) | Pro Err (`norm1000`) | Pro `r12` (`+/-`) | Pro `r23` (`+/-`) | `v2` `s1` | `v2` Final | `v2` `r23` (`+/-`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5` untouched `final_test` (`3st`) | `3.61%` | `12.16%` | `25.78%` | `34.53%` | `11.64%` | `24.34%` | `273.9` | `+151/-28` | `+217/-21` | `68.11%` | `78.65%` | `+34/-21` |
| `v6` standalone `3st` | `2.72%` | `7.84%` | `20.94%` | `28.25%` | `9.11%` | `18.75%` | `253.1` | `+114/-33` | `+236/-29` | `41.19%` | `69.03%` | - |
| `v7` standalone `3st` | `2.02%` | `6.20%` | `16.57%` | `23.44%` | `5.46%` | `14.20%` | `260.3` | `+91/-25` | `+195/-31` | `34.36%` | `62.66%` | - |
| `v8` pipeline `2,853` (`3st`) | `6.45%` | `16.64%` | `29.79%` | `36.23%` | `19.37%` | `24.77%` | `217.5` | `+208/-47` | `+257/-49` | `75.08%` | `83.49%` | - |
| `v8` standalone `fused_local` | `4.93%` | `17.08%` | `30.11%` | `36.54%` | `19.70%` | `26.70%` | `218.9` | `+223/-31` | `+261/-55` | `51.42%` | `81.53%` | - |
| `v10_sft` pipeline `2,853` | `14.99%` | `29.60%` | `39.60%` | `48.31%` | `25.50%` | `36.82%` | `192.2` | `+293/-62` | `+204/-46` | `84.36%` | `87.26%` | `+27/-34` |
| **`v10_grpo` pipeline `2,853` (ACTIVE BEST)** | **`14.99%`** | `29.16%` | **`40.80%`** | **`49.13%`** | **`27.32%`** | **`39.20%`** | `196.4` | `+291/-67` | `+242/-58` | `87.97%` | `87.42%` | `+21/-40` |
| `v10_grpo` untouched `final_test` (`1,439`) | `14.59%` | `28.98%` | `40.65%` | `48.82%` | `27.45%` | `39.47%` | `196.1` | `+267/-60` | `+220/-52` | `88.07%` | `87.47%` | - |
| `v10_grpo` standalone `fused_local` | `14.42%` | `28.27%` | `39.28%` | `47.80%` | `25.50%` | `37.16%` | `201.7` | `+288/-69` | `+234/-60` | `87.42%` | `87.74%` | - |
| `v10_grpo` standalone `--use-local-3x3` | `14.67%` | `27.70%` | **`40.16%`** | `48.21%` | `27.15%` | `36.93%` | `199.9` | `+287/-81` | `+247/-50` | `88.05%` | **`88.05%`** | `+23/-38` |
| `v10_grpo` standalone 2-pass `0.35x` (CUDA) | `14.67%` | - | `38.71%` | `46.26%` | `26.49%` | `38.07%` | `211.3` | - | - | `88.13%` | `85.85%` | - |
| `v10_grpo` local 8060S 2-pass `0.35x` (JSONL) | `14.10%` | - | `38.52%` | `45.85%` | `26.66%` | `37.61%` | `211.1` | `+417/-31` | - | - | - | - |
| `v11_sft` pipeline `2,853` (`opt=0830`) | `12.90%` | `26.76%` | `36.05%` | `43.09%` | `24.67%` | `33.41%` | `206.6` | `+279/-60` | `+198/-51` | `84.28%` | `84.04%` | `+26/-63` |
| `v11_grpo` pipeline `2,853` (`opt=0342`) | `11.32%` | `26.57%` | `35.04%` | `40.33%` | `26.49%` | `34.09%` | `215.7` | `+291/-50` | `+178/-44` | `84.51%` | `83.88%` | `+25/-60` |
| `v11_grpo` untouched `final_test` (`1,439`) | `10.98%` | `26.62%` | `34.82%` | `40.38%` | `25.82%` | `34.55%` | `215.2` | `+268/-43` | `+159/-41` | `84.44%` | `83.75%` | - |
| `v11_grpo` standalone `fused_local` | `11.32%` | `26.63%` | `34.66%` | `40.23%` | `25.66%` | `32.73%` | `219.5` | `+292/-50` | `+175/-48` | `85.22%` | `84.28%` | - |
| `v11_grpo` standalone `--use-local-3x3` | `12.14%` | `25.24%` | `35.29%` | `41.15%` | `25.83%` | `33.86%` | `219.7` | `+261/-54` | `+194/-35` | `86.08%` | `83.96%` | `+23/-63` |
| `v11_grpo` standalone 2-pass `0.35x` | `11.32%` | - | `33.46%` | `37.87%` | `26.32%` | `34.09%` | `231.9` | - | - | `85.14%` | `81.60%` | - |
| `v11_grpo` standalone `GroundCascade` `tau=25` | `11.13%` | - | `33.33%` | `38.49%` | `25.00%` | `34.20%` | `228.0` | - | - | `86.01%` | `83.65%` | - |

### Why Pipeline `2,853` (`40.80%`) Differs from Standalone `eval_stage_a.py` (`39.28%` `fused_local` / `40.16%` `--use-local-3x3`)
Code audit of [stage_a/eval_batched.py](training/stage_a/eval_batched.py) vs [eval_stage_a.py](training/eval_stage_a.py) proves crop geometry (`768x1344 M=1008 -> 1792x1024 M=1008 -> 416x512 M=208`), `>=2000px` threshold (`1,562/1,581` Pro), Stage-1 high-res `unified` override, `fused_local` (`alpha=0.5`, SimCC `half_window=5`), and `CoupledMarginalSimCCHead` loading are identical. Three exact code differences cause the `1.52pp` gap:
1. **BF16 vs FP32 pixel normalization mismatch ([stage_a/eval_batched.py:501](training/stage_a/eval_batched.py#L501) vs [stage_a/encoding.py:34-36](training/stage_a/encoding.py#L34-L36)):** Both training ([stage_a/train_loop.py:907](training/stage_a/train_loop.py#L907)) and `eval_batched.py:501` normalize in BF16 via `u8.to(bf16) * (1.0 / 127.5) - 1.0`. In BF16, `1.0 / 127.5` rounds up to `129/16384 = 0.0078735352`, shifting `207/256` uint8 pixel values upward by up to `+0.0078125` (`u8=255 -> +1.0078125`). `eval_stage_a.py:1642` normalizes in FP32 (`(u8/255.0 - 0.5)/0.5 -> +1.0`), introducing a systematic `-0.39%` gain shift relative to training.
2. **Batching & forward path:** `eval_batched.py:513` runs static `bs=8` batches through `forward_k_packed_bundle` (`vision_tower -> multi_modal_projector -> inputs_embeds`); `eval_stage_a.py:1652` runs `bs=1` through `model.model(input_ids=..., pixel_values=...)` (`masked_scatter`), producing BF16 reduction flips that cascade from Stage 1 (`237` vs `228` hits) to Stage 3 (`645` vs `621`).
3. **`--use-local-3x3` decoding (`39.28% -> 40.16%`, `+0.88pp`):** Implemented in [train_executioner.py:558-606](training/train_executioner.py#L558-L606), it replaces single-patch `argmax + subpatch_xy` with a softmax-weighted expectation over the 3x3 patch neighborhood around `argmax`, recovering `+14` Pro hits (`621 -> 635`) and `+4` v2 hits (`1,116 -> 1,120`) on `v10_grpo` (`+10` Pro hits on `v11_grpo`). `eval_batched.py` does not expose `use_local_3x3`.

---

## 2. Exact Quantitative Error Taxonomy of `v10_grpo` `ScreenSpot-Pro` Misses

### 2.1 Breakdown by Official Domain/App Category (`N=1,581`)

Mapping all 26 ScreenSpot-Pro apps into the 6 official categories (`CAD`: `autocad, solidworks, inventor, vivado, quartus`; `Dev/IDE`: `vscode, android_studio, pycharm`; `Creative`: `photoshop, illustrator, premiere, blender, davinci, fruitloops, unreal_engine`; `Scientific`: `matlab, origin, stata, eviews`; `Office`: `word, excel, powerpoint`; `OS`: `windows_common, macos_common, linux_common, vmware`):

| Category | `N` | Text / Icon | Tiny `<25px` | `v10_grpo` 3st `s1` | `v10_grpo` 3st `s3` | 3st Misses (`% of 936`) | `local3x3` `s3` | `0.35x` Hit | `in035` Capture | `cond035` Given In-Crop | `r@1` / `r@5` Patch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CAD** | `306` | `210 / 96` | `150` (`49.0%`) | `8.82%` | **`25.16%`** | `229` (**`24.5%`**) | `27.45%` | `23.20%` | `67.3%` | **`34.5%`** | `21.6% / 41.5%` |
| **Creative** | `341` | `198 / 143` | `226` (`66.3%`) | `14.37%` | **`34.60%`** | `223` (**`23.8%`**) | `34.02%` | `34.90%` | `63.6%` | `54.8%` | `29.6% / 40.8%` |
| **OS** | `237` | `139 / 98` | `109` (`46.0%`) | `10.55%` | `39.24%` | `144` (`15.4%`) | `40.08%` | `31.22%` | **`49.0%`** | `63.8%` | `20.7% / 40.1%` |
| **Dev/IDE** | `213` | `109 / 104` | `76` (`35.7%`) | `10.80%` | `35.21%` | `138` (`14.7%`) | `35.21%` | `32.86%` | **`43.2%`** | **`75.0%`** | `21.1% / 33.8%` |
| **Scientific** | `254` | `144 / 110` | `207` (`81.5%`) | `23.23%` | `53.15%` | `119` (`12.7%`) | `48.43%` | `54.33%` | `75.2%` | `72.2%` | `48.4% / 63.8%` |
| **Office** | `230` | `177 / 53` | `112` (`48.7%`) | `23.48%` | `63.91%` | `83` (`8.9%`) | `61.74%` | `59.57%` | `80.4%` | `73.0%` | `40.9% / 62.6%` |
| **TOTAL** | **`1,581`** | **`977 / 604`** | **`880` (`55.7%`)** | **`14.99%`** | **`40.80%`** | **`936` (`100%`)** | **`40.16%`** | **`38.52%`** | **`63.7%`** | **`60.2%`** | **`30.2% / 46.7%`** |

Two diametrically opposite failure profiles jump off this table:
- **`Dev/IDE` & `OS` are coarse-localization bound:** `Dev/IDE` has the **worst** `in035` capture (`43.2%`; `android_studio` is `25.0%`, `vscode` `52.7%`, `pycharm` `55.1%`) yet the **highest** conditional fine-grounding accuracy (`75.0%`; `83.9%` on IDE text!). Fixing Stage-1 coarse localization alone transforms `Dev/IDE` and `OS`.
- **`CAD` is fine-grounding / ultrawide-aspect bound:** `CAD` captures `67.3%` in the `0.35x` crop (above the `63.7%` dataset mean!), yet achieves only **`34.5%` conditional accuracy inside the crop** (`solidworks` `17.0%`, `inventor` `21.4%`, `autocad` `25.0%`).

### 2.2 Breakdown by Target Type (`Text` vs `Icon`) x Category (`v10_grpo` Per-Sample)

| Modality | `N` (`%`) | Median Area | 3st `s3` Hit | 3st Misses (`% of 936`) | `s1_ptr` | `r@1` / `r@5` Patch | `in035` | `0.35x` Hit | `cond035` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Text** | `977` (`61.8%`) | `3,186 px^2` | `49.13%` (`480`) | `497` (`53.1%`) | `18.12%` | `35.82% / 53.94%` | `69.09%` | `45.85%` | `66.07%` |
| **Icon** | `604` (`38.2%`) | **`624 px^2`** (`5.1x` smaller) | **`27.32%`** (`165`) | **`439` (`46.9%`)** | **`7.62%`** | `21.19% / 35.10%` | `54.97%` | `26.66%` | **`48.19%`** |

Per-category `cond035` (`text` vs `icon`): `CAD` `36.4% / 30.2%`, `Dev/IDE` `83.9% / 61.1%` (note `Dev/IDE` icon `in035` is only `34.6%`!), `Creative` `66.2% / 35.8%`, `Scientific` `79.5% / 57.8%`, `Office` `75.7% / 63.4%`, `OS` `68.1% / 57.4%`.

### 2.3 Breakdown by Relative BBox Area (`area_px2 / (orig_w * orig_h)`) & Screen Resolution

| Relative BBox Area | `N` (`% All`) | Icon Share | `s1_ptr` | `r@1` / `r@5` Patch | `in035` | `0.35x` Hit | `cond035` | `0.35x` Misses (`% of 972`) | Mean Err (`0.35x`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`<0.05%` of screen** | `929` (**`58.76%`**) | `61.0%` | `7.86%` | `21.6% / 36.6%` | `58.6%` | **`29.28%`** | **`50.0%`** | **`657` (`67.59%`)** | `239.7` |
| `0.05-0.2%` of screen | `597` (`37.76%`) | `5.0%` | `21.44%` | `40.4% / 58.8%` | `70.2%` | `49.75%` | `70.4%` | `300` (`30.86%`) | `177.0` |
| `0.2-1.0%` of screen | `50` (`3.16%`) | `10.0%` | `42.00%` | `70.0% / 90.0%` | `88.0%` | `78.00%` | `88.6%` | `11` (`1.13%`) | `68.5` |
| `>1.0%` of screen | `5` (`0.32%`) | `40.0%` | `20.00%` | `20.0% / 60.0%` | `0.0%` | `20.00%` | `0.0%` | `4` (`0.41%`) | `410.3` |

| Screen Resolution Bucket | `N` (`% All`) | Exact Dimensions (Top) | `s1_ptr` | `r@1` / `r@5` | `in035` | `0.35x` Hit | `cond035` | `0.35x` Misses |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<=2K` (`<2500w`) | `118` (`7.46%`) | `2160x1440` (`99`), `1920x1080` (`19`) | `30.51%` | `52.5% / 71.2%` | `82.2%` | `55.08%` | `67.0%` | `53` |
| `2.5K-3.4K` | `870` (`55.03%`) | `2560x1440` (`514`), `3456x2234` (`161`), `2880x1800` (`82`) | `17.70%` | `34.9% / 51.3%` | `69.2%` | `46.21%` | `66.5%` | `468` |
| `4K 16:9` (`3840x2160`) | `270` (`17.08%`) | `3840x2160` (`270`) | `7.04%` | `18.5% / 31.1%` | `48.1%` | `28.89%` | `60.0%` | `192` |
| `5K-6K` (`>=5000w`) | `81` (`5.12%`) | `5120x2880` (`70`), `6016x3384` (`11`) | `11.11%` | `32.1% / 44.4%` | `53.1%` | `38.27%` | `69.8%` | `50` |
| **`Ultrawide 32:9` (`AR=3.556`)** | **`242` (`15.31%`)** | `3840x1080` (`181`), `5120x1440` (`61`) | **`2.07%`** | **`12.4% / 33.1%`** | `55.8%` | **`13.64%`** | **`24.4%`** | **`209`** |

**Ultrawide `32:9` root-cause geometry (`autocad 34`, `inventor 70`, `solidworks 77`, `illustrator 31`, `windows_common 30`):**
- Letterboxing `3840x1080` (`AR=3.556`) into `768x1344` (`AR=1.75`) produces an active content band of `1344x378` (`11.8` patches tall out of `24`), wasting **`50.8%` of all `1,008` visual tokens** on dead `(128,128,128)` padding.
- Stage-2 mid-zoom (`MID_ZOOM_MAX_W=1792, MID_ZOOM_MAX_H=1024`) crops `1792x1024` out of `3840x1080` (`94.8%` of full screen height = virtually zero vertical magnification), and proportional `0.35x` zoom (`1344x512`, `AR=2.625`) still loses `33%` of tokens to padding.
- On the 4 pure-ultrawide apps (`n=212`), `v10_grpo` 3-stage accuracy is **`15.57%` (`33/212`)**, vs **`44.70%` (`612/1,369`)** across all other 22 apps (`+29.13pp` gap!).

### 2.4 Mutually-Exclusive Spatial & Coarse-vs-Fine Miss Taxonomy (`v10_grpo` `0.35x`, `972/1,581` Misses)

Exact partition of all `972` misses (`609` hits = `606` in-crop + `3` boundary-straddling bboxes where GT center fell just outside crop):

| Mutually-Exclusive Miss Class | Count | `% of 972 Misses` | `% of 1,581 All` | Text | Icon | Ultrawide (`32:9`) | Diagnosis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **I. Stage-1 Coarse Localization Miss (`gt_center_in_crop_035 == False`)** | **`571`** | **`58.74%`** | **`36.12%`** | **`300`** | **`271`** | **`107`** | **Stage-1 zoomed into the wrong region** |
| - `A1`: Coarse miss, **BUT `r@5` patch hit** | `66` | `6.79%` | `4.17%` | `42` | `24` | `14` | Right patch was in Stage-1 top-5 peaks (ranking error) |
| - `A2`: Coarse miss, moderate (`<=25%` screen, not `r@5`) | `107` | `11.01%` | `6.77%` | `59` | `48` | `19` | Wrong adjacent toolbar/pane |
| - `A3`: Coarse miss, far semantic (`>25%` screen) | `398` | `40.95%` | `25.17%` | `199` | `199` | `74` | Wrong quadrant/panel entirely |
| **II. Stage-1 Coarse Hit (`gt_center_in_crop_035 == True`), Stage-2 Still Missed** | **`401`** | **`41.26%`** | **`25.36%`** | **`229`** | **`172`** | **`102`** | **Target was visible in zoomed crop, Stage-2 missed** |
| - `B0`: **Stage-2 regression** (`s1_hit=True`, `p2_035=False`) | `31` | `3.19%` | `1.96%` | `22` | `9` | `5` | Zoom pass overwrote a correct Stage-1 click |
| - `B1a`: In-crop tight near-miss (`<=10` `norm1000` / `<=1%` screen) | `24` | `2.47%` | `1.52%` | `10` | `14` | `3` | Sub-pixel / bbox-edge precision miss |
| - `B1b`: In-crop near-miss (`10-20` `norm1000` / `1-2%` screen) | `38` | `3.91%` | `2.40%` | `23` | `15` | `8` | Patch quantization / slight click offset |
| - `B2`: In-crop adjacent element (`20-50` `norm1000` / `2-5%` screen) | `102` | `10.49%` | `6.45%` | `54` | `48` | `31` | Neighboring icon/button in same toolbar |
| - `B3`: In-crop far wrong element (`>50` `norm1000` inside crop) | `206` | `21.19%` | `13.03%` | `120` | `86` | `55` | Distractor element / ultrawide distortion inside crop |
| **III. Format / Parse / Refusal / Degenerate Output** | **`0`** | **`0.00%`** | **`0.00%`** | `0` | `0` | `0` | Architecturally impossible (continuous pointer head) |
| **TOTAL MISSES** | **`972`** | **`100.00%`** | **`61.48%`** | **`529`** | **`443`** | **`209`** | `609` hits (`38.52%`) + `972` misses = `1,581` |

### 2.5 Spatial Error Distance Histogram, Patch Quantization & Confidence Regimes

Error metric verified in [eval_stage_a.py:128](training/eval_stage_a.py#L128) & [probe_v10_foveafocus.py:415-418](training/probes/probe_v10_foveafocus.py#L415-L418): Euclidean L2 distance to GT bbox **center** in independently normalized `[0, 1000]^2` (`10` = `1%` of screen). Pixel approximation uses `err/1000 * hypot(W, H)/sqrt(2)`:

| Pass (`v10_grpo` Misses) | `[0,10)` (`<1%`) | `[10,20)` (`1-2%`) | `[20,35)` | `[35,50)` | `[50,100)` | `[100,200)` | `[200,500)` | `>=500` | `<30px` | `30-50px` | `50-100px` | `>=250px` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s1_ptr` (`n=1,358`) | `39` (`2.5%`) | `122` (`7.7%`) | `138` (`8.7%`) | `96` (`6.1%`) | `207` (`13.1%`) | `170` (`10.8%`) | `306` (`19.4%`) | `280` (`17.7%`) | `80` (`5.1%`) | `94` (`5.9%`) | `157` (`9.9%`) | `771` (`48.8%`) |
| `p2_035_ptr` (`n=972`) | `25` (`1.6%`) | `45` (`2.8%`) | `69` (`4.4%`) | `47` (`3.0%`) | `100` (`6.3%`) | `117` (`7.4%`) | `292` (`18.5%`) | `277` (`17.5%`) | `37` (`2.3%`) | `30` (`1.9%`) | `95` (`6.0%`) | `682` (`43.1%`) |

- **Stage-1 patch-grid quantization:** `478` samples (`30.23%`) land inside the exact `#1` GT patch (`r1_patch_nms1`), yet **`255` (`16.13%` of Pro)** miss exact bbox on Stage-1 due to `32px` letterbox patch width (`~91px` per patch on 4K). Zooming (`0.35x`) recovers `367/478` (`76.8%`) of `r@1` patch hits, leaving `111` still missed.
- **Top-K heatmap ranking headroom:** `r@1` patch `30.23%` (`478`) -> `r@3` `41.81%` (`661`, `+11.58pp`) -> `r@5` **`46.74%` (`739`, `+16.51pp`)**; `276` `r@5` hits remain missed after `0.35x` zoom (`66` because Stage-1 cropped peak #1 instead of peak #2-#5!). Oracle union `rigid 0.35x U fovea_cluster` already reaches **`43.07%` (`681/1,581`, `+4.55pp`)** on frozen `v10_grpo` weights.
- **Entropy proxy for semantic icon confusion vs diffuse search failure** *(raw pixel click-target classification is unverified without local screenshots)*:
  - **High-confidence misses (`H < 0.25`): `145` (`14.9%` of misses)** - `53.1%` are in-crop (`14.5%` near-miss `<=2%`), and `46.9%` are `>=200` `norm1000` away (strongest signature of confident semantic/icon confusion on a wrong UI control).
  - **Mid-entropy misses (`0.25 <= H < 0.50`): `338` (`34.8%` of misses)** - `51.8%` in-crop, `49.1%` `>=200`.
  - **Diffuse high-entropy misses (`H >= 0.50`): `489` (`50.3%` of misses)** - `69.5%` outside `0.35x` crop and `68.5%` `>=200` away (global uncertainty / wrong quadrant).
- **Paired `v8` vs `v10_grpo` sample-by-sample diff (`n=1,581`, `0.35x`):** `both_hit=310`, **`v10_gained=+299`**, `v8_lost=-74` (net `+225` hits, `+14.23pp`), `both_miss=898`. Stage-1 `in035` rose from `55.91% -> 63.69%` (`+7.78pp`) and conditional in-crop accuracy jumped `43.21% -> 60.18%` (`+16.97pp`).

---

## 3. `v10_grpo` vs `v11` Regression Forensic Diff

> **Granularity note:** Because `eval_stage_a.py` and `stage_a/eval_batched.py` discard per-sample predictions in memory (and GPU/Colab execution is prohibited), no `v11` per-sample JSONL exists on disk. This diff is anchored on all 26 Pro apps x 3 stages x 3 OSes x `text/icon` x `tiny <25px` x `recovered/regressed`, all 8 `ScreenSpot-v2` platforms, full `EVAL-3S` training curves, data manifests, config diffs, CPU binary checkpoint tensor diffs, and primary-source code line audits.

### 3.1 The Defining Signature: `94.5%` of the `v11` Pro Regression is Text Grounding Collapse

| Transition (`ScreenSpot-Pro` `2,853` Pipeline `s3`) | Total Delta | **Text (`n=977`)** | **Icon (`n=604`)** | Tiny `<25px` (`n=880`) | macOS (`n=604`) | Windows (`n=927`) | Linux (`n=50`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v10_grpo -> v11_sft` (`opt=0830`) | **`-75` (`-4.75pp`)** | **`-59` (`-6.04pp`)** | `-16` (`-2.65pp`) | `-51` (`-5.80pp`) | **`-45` (`-7.45pp`)** | `-32` (`-3.45pp`) | `+2` (`+4.00pp`) |
| `v11_sft -> v11_grpo` (`opt=0342`) | **`-16` (`-1.01pp`)** | **`-27` (`-2.76pp`)** | **`+11` (`+1.82pp`)** | **`+6` (`+0.68pp`)** | **`-15` (`-2.48pp`)** | `-2` (`-0.22pp`) | `+1` (`+2.00pp`) |
| **Cumulative `v10_grpo -> v11_grpo`** | **`-91` (`-5.76pp`)** | **`-86` (`-8.80pp`)** | **`-5` (`-0.83pp`)** | **`-45` (`-5.11pp`)** | **`-60` (`-9.94pp`)** | **`-34` (`-3.67pp`)** | **`+3` (`+6.00pp`)** |

- **`v11_grpo` DID NOT lose icon semantics:** it actually **beat `v10_grpo` at Stage-2 (`s2`) on Pro icons** (`18.71%` vs `17.38%`, `+1.33pp`), and gained `+11` icon hits (`+1.82pp`) and `+6` tiny hits over `v11_sft`! Instead, **`v11` systematically destroyed text grounding (`-86 / -91` Pro hits = `94.5%`; `ScreenSpot-v2` text `-4.46pp` vs icon `-2.35pp`)** and **Stage-3 fine zoom stability** (`ScreenSpot-v2` `s2->s3` regressions jumped from `40` in `v10_grpo` to `63` in `v11_sft` and `60` in `v11_grpo`; Pro `s2->s3` net gain fell from `+184` to `+134`, a `-50` hit loss at Stage 3 alone!).

### 3.2 Complete 26-App Regression Table (`v10_grpo` vs `v11_sft` & `v11_grpo`, Pipeline `s3`)

| App (`Category`, OS, `N`) | `v10_grpo` `s3` | `v11_sft` `s3` | `v11_grpo` `s3` | Delta (`11g - 10g`) | `s1` Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| `word` (`Office`, mac, `84`) | `73.8%` | `57.1%` | `53.6%` | **`-20.24pp` (`-17`)** | `-16.7pp` |
| `vmware` (`OS`, mac, `41`) | `46.3%` | `41.5%` | `34.1%` | **`-12.19pp` (`-5`)** | `-2.4pp` |
| `matlab` (`Scientific`, mac, `93`) | `62.4%` | `54.8%` | `50.5%` | **`-11.83pp` (`-11`)** | `+4.3pp` |
| `pycharm` (`Dev/IDE`, mac, `78`) | `39.7%` | `37.2%` | `28.2%` | **`-11.53pp` (`-9`)** | `-1.3pp` |
| `origin` (`Scientific`, win, `62`) | `25.8%` | `19.4%` | `14.5%` | **`-11.29pp` (`-7`)** | `-3.2pp` |
| `android_studio` (`Dev/IDE`, mac, `80`) | `27.5%` | `17.5%` | `16.2%` | **`-11.25pp` (`-9`)** | `0.0pp` |
| `stata` (`Scientific`, win, `49`) | `40.8%` | `24.5%` | `30.6%` | **`-10.20pp` (`-5`)** | `0.0pp` |
| `blender` (`Creative`, win, `71`) | `38.0%` | `31.0%` | `29.6%` | `-8.45pp` (`-6`) | `-12.7pp` |
| `premiere` (`Creative`, win, `52`) | `25.0%` | `21.2%` | `17.3%` | `-7.69pp` (`-4`) | `-7.7pp` |
| `macos_common` (`OS`, mac, `65`) | `38.5%` | `33.8%` | `30.8%` | `-7.69pp` (`-5`) | `-7.7pp` |
| `illustrator` (`Creative`, win, `31`) | `16.1%` | `9.7%` | `9.7%` | `-6.45pp` (`-2`) | `+3.2pp` |
| `excel` (`Office`, mac, `64`) | `50.0%` | `45.3%` | `43.8%` | `-6.25pp` (`-4`) | `+1.6pp` |
| `powerpoint` (`Office`, win, `82`) | `64.6%` | `61.0%` | `58.5%` | `-6.10pp` (`-5`) | `+1.2pp` |
| `vivado` (`CAD`, win, `80`) | `36.2%` | `37.5%` | `31.2%` | `-5.00pp` (`-4`) | `0.0pp` |
| `quartus` (`CAD`, win, `45`) | `44.4%` | `40.0%` | `40.0%` | `-4.44pp` (`-2`) | `-11.1pp` |
| `windows_common` (`OS`, win, `81`) | `38.3%` | `30.9%` | `34.6%` | `-3.70pp` (`-3`) | `-2.5pp` |
| `fruitloops` (`Creative`, win, `57`) | `28.1%` | `29.8%` | `24.6%` | `-3.51pp` (`-2`) | `-1.8pp` |
| `autocad` (`CAD`, win, `34`) | `23.5%` | `26.5%` | `20.6%` | `-2.94pp` (`-1`) | `-8.8pp` |
| `davinci` (`Creative`, mac, `44`) | `40.9%` | `34.1%` | `38.6%` | `-2.27pp` (`-1`) | `-9.1pp` |
| `eviews` (`Scientific`, win, `50`) | `82.0%` | `78.0%` | `80.0%` | `-2.00pp` (`-1`) | `-10.0pp` |
| `inventor` (`CAD`, win, `70`) | `18.6%` | `18.6%` | `17.1%` | `-1.43pp` (`-1`) | `0.0pp` |
| `vscode` (`Dev/IDE`, mac, `55`) | `40.0%` | `34.5%` | `41.8%` | `+1.82pp` (`+1`) | `-10.9pp` |
| `solidworks` (`CAD`, win, `77`) | `9.1%` | `10.4%` | `14.3%` | **`+5.20pp` (`+4`)** | `+2.6pp` |
| `unreal_engine` (`Creative`, win, `35`) | `40.0%` | `42.9%` | `45.7%` | **`+5.71pp` (`+2`)** | `-2.9pp` |
| `photoshop` (`Creative`, win, `51`) | `49.0%` | `43.1%` | `54.9%` | **`+5.88pp` (`+3`)** | `-5.9pp` |
| `linux_common` (`OS`, lin, `50`) | `36.0%` | `40.0%` | `42.0%` | **`+6.00pp` (`+3`)** | `-2.0pp` |

### 3.3 Six Verified Primary-Source Root Causes of the `v11` Regression

1. **Bug #1 (Self-Inflicted `-4.75pp` to `-5.63pp` Loss): Apples-to-Oranges Best-Checkpoint Export Bug ([stage_a/train_loop.py:1404-1412,1432,1642,1648](training/stage_a/train_loop.py#L1404-L1412))**
   - Mid-training `_run_mid_eval` stored `best_score = sel_score = 0.7 * bal_s3 + 0.3 * pro_s1_acc` for `stage1_m1008`, but **line 1432** returned raw `bal_s3`. Line 1642 thus set `final_score = raw bal_s3`, and line 1648 checked `if best_score > final_score:` across incompatible scales!
   - **Verified to 4 decimal places in `sft_summary.json` / `grpo_summary.json`:**
     - `v11_sft`: `opt=140` stored `best_score = 0.7 * 0.6355 + 0.3 * 0.2042 = 0.5061` (and beat true `bal_s3` peak `opt=420` where `bal_s3=64.69%`, Pro **`41.55%`**, `v2 87.83%`, `sel_score=0.5014`). At export, `0.5061 > 0.6100` (`final_score`) was **False** -> kept drifted `opt=0830` (`35.92%` Pro micro-val, `36.05%` full 2,853).
     - `v11_grpo`: `opt=38` stored `best_score = 0.7 * 0.6152 + 0.3 * 0.1690 = 0.4813`. At export, `0.4813 > 0.6092` was **False** -> kept drifted `opt=0342` (`35.04%` full 2,853).
     - `v10_sft` & `v10_grpo` did NOT have `sel_score` (`best_score = raw bal_s3`), so `best_opt_687` (`61.97% > 60.57%`) and `best_opt_236` (`64.61% > 62.76%`) exported cleanly.
   - **Latent crash bug:** [stage_a/export.py:346](training/stage_a/export.py#L346) calls `uuid.uuid4()` inside `_export_from_cpu_dicts` where `uuid` is not imported (`import uuid` exists only locally inside `export_stage_a_v2_bundle` at line 130). Had line 1648 triggered, export would have crashed with `NameError`.
   - Crucially, `v11_grpo` warm-started from `v11_sft`'s drifted `opt=0830` (`-5.63pp` micro-val Pro below `opt=0420`).

2. **Bug #2 (Stage-2 & Text Collapse): `fovea_warp_prob > 0` Silently Zeroed `stage1_multiscale_prob` & `hard_neg_prob` + 3 Warp Bugs ([stage_a/prefetch.py:538-541,617-624,729-740,834-835](training/stage_a/prefetch.py#L538-L541))**
   - Enabling `fovea_warp_prob` (`0.15` SFT / `0.10` GRPO) forced `eff_ms_prob = 0.0` (was `0.40/0.50` in `v10`, removing ALL Mid-2x `0.45x-0.70x` crop training!) and `eff_hn_prob_s1 = 0.0` (was `0.10/0.35` in `v10`). Directly explains `v11_sft` micro-val Pro `s2` dropping from `33.10%` (`opt=140`) to `24.65%` (`opt=830`).
   - `prefetch.py:740` sampled `s1_qs = rng.sample(pack.queries, k)` without including the fovea anchor query (`pack_k=2`, `avg_queries_per_pack=7.244`), omitting the magnified anchor on **`~72%` of warped packs** and training predominantly on peripheral text subjected to up to `~6:1` separable 1D aspect shear ([stage_a/foveafocus.py:165-190](training/stage_a/foveafocus.py#L165-L190)).
   - `prefetch.py:834-835` passed unwarped `orig_wh` alongside warped `target_bbox_norm1000`, inverting `HardFocusGroundingLoss` (`<25px` small-target upweight lost on magnified foveal icons and falsely applied up to `4x` on squashed peripheral widgets) and distorting GRPO `d_box_px`/`cap_mid`/`cap_fine` thresholds.

3. **Bug #3 (Dead Architecture + Destructive Aux Loss): `InnerZoom` Stayed Off (`<0.3%`) While Poisoning Backbone & GRPO**
   - Direct CPU read of `action_heads.fp16.safetensors` (`38` tensors, `0` non-finite):
     - `v11_sft`: `iz_gamma_h = [0.000171]`, `iz_alpha_l = [0.000769, 0.002680, 0.002373]`.
     - `v11_grpo`: `iz_gamma_h = [0.000246]`, `iz_alpha_l = [0.001348, 0.003157, 0.002861]`.
     - `iz_fuse_mlp.{0,2}` and `L10` projections remained at Kaiming init RMS (`0.007363` vs init `0.007366`).
   - **Cause:** 1D scalar gates `iz_gamma_h` / `iz_alpha_l` were routed to `no_decay` at `0.1 * lr_llm` (`2e-5` SFT / `5e-6` GRPO) from zero init ([train_executioner.py:1500-1516,1615-1635](training/train_executioner.py#L1500-L1516)), and `L10` is excluded from `INNERZOOM_AUX_LAYERS=(14, 18)`.
   - **Damage:** With `freeze_backbone_steps=0`, `innerzoom_aux_weight=0.15` injected random-init `L14/L18` 1-hot CE gradients straight into `v10_grpo`'s backbone from step 1 (`v11_sft` `opt=3` `loss = 7.10` vs `v10_sft` `2.52`), AND remained active inside `v11_grpo` ([stage_a_grpo.py:1491-1505](training/stage_a_grpo.py#L1491-L1505), pushing GRPO loss to `1.83` vs `v10_grpo` `0.96`), fighting GRPO's Gaussian/AEPO policy shaping with 1-hot patch CE.

4. **Bug #4 (Aggressive Warm-Start LR + Unconditional WD + GRPO EMA Lag):**
   - Config diffs (`v10_sft / v10_grpo` vs `v11_sft / v11_grpo` from `merge_report.json`):
     - `lr_llm`: `1.5e-4 / 5e-5` -> `2.0e-4 / 5e-5` (`+33%` SFT); `vision_lr_mult`: `0.30 / 0.25` -> `0.35 / 0.35` (`vision_lr` `+55.6%` in SFT: `4.5e-5 -> 7.0e-5`, `+40%` in GRPO); `lr_head_mult`: `1.5 -> 1.0`; `freeze_backbone_steps`: `20 -> 0`.
     - `cautious_wd`: `True -> False`; `spatial_pack` & `shared_visual_prefix`: `True -> False`; `pack_k`: `4 -> 2`; `ema_decay` in GRPO: `0.0 -> 0.995` (heavy 200-step lag over only `342` GRPO steps!); `gui_g2_weight` in GRPO: `0.0 -> 0.15`; `stage_a_grpo.py:1377` removed `is_stage1_preset` guard, doubling `grpo_chained_frac` (`0.125 -> 0.250`) onto Stage-2 batches.
   - **CPU 425-tensor binary checkpoint drift verification:** `v11_sft` (`10g -> 11s`) shifted `vision_tower` by `0.44%-1.03%`, `multi_modal_projector` by `2.61%-2.87%`, and every LLM layer `L0..L23` by **`2.39%-3.78%` relative L2** while shrinking every tensor norm (`cautious_wd=False`). During GRPO (`11s -> 11g` vs `10s -> 10g`), `v11_grpo` drifted **`vision_tower` `2.0x` further** (`0.10%-0.15%` vs `0.05%-0.09%`) and `L14/L18/L22/L23` `1.22x-1.36x` further despite fewer steps and `ema_decay=0.995`.

5. **Bug #5 (Data-Mix Over-Correction Against macOS & Dense Text Grounding):**
   - `v10` had `0` Windows / `0` Aria-UI / `0` GUI-360 (`88.1%` point-only `aguvis+uground`). `v11` fixed packing cleanly (`17.93M` anns, `0` eval leaks), but its `602,426`-ann RAM cache swung to **`79.7%` Windows/UIA desktop** (`gui360` `180k`, `os_atlas_windows` `160k`, `aria_ui` `140k`), squeezing `os_atlas_macos` down to **`2.08%` (`12,506`)** and `aguvis+uground` down to `14.9%` (`90k`).
   - Combined with Bug #2 (`fovea` text shear) and Bug #4 (`vision_lr=7e-5` overwriting pretrained OCR), macOS collapsed `-9.94pp` and Pro text collapsed `-8.80pp`, even while Windows/Linux icon-heavy apps (`solidworks +5.20pp`, `unreal_engine +5.71pp`, `photoshop +5.88pp`, `linux_common +6.00pp`) improved!

6. **Did `v11` collapse exploration entropy or reward-hack without a teacher?**
   - **No reward-hack collapse in GRPO logs:** `grpo_active_frac` stayed healthy (`0.74-0.85` vs `v10` `0.56-0.66`) and `grpo_mean_hit` climbed `0.161 -> 0.357` (matching `v10_grpo` `0.175 -> 0.355`). The regression was caused primarily by **Bugs #1-#5** above (self-inflicted export bug + broken `fovea_warp` wiping out multiscale/hard-neg + dead `InnerZoom` aux CE + `vision_lr` overwrite of text/macOS), NOT GRPO entropy collapse. However, even at `v11_sft`'s un-exported peak `opt=0420` (`41.55%` micro-val Pro vs `v10_grpo` `42.25%` micro-val Pro), pure no-teacher SFT still hit a `~42%` ceiling without native-res teacher distillation or ultrawide tiling.

---

## 4. Actionable Ranked Engineering Diagnosis (`40.80% -> 65%` `ScreenSpot-Pro`)

Top 5 concrete, falsifiable causes ranked by leverage (with non-double-counted cumulative roadmap):

| Rank | Bottleneck / Root Cause | Exact Share of Misses Explained | Predicted `Pro` Ceiling (`+pp`) | Concrete Fix | Falsification Test |
| ---: | --- | ---: | ---: | --- | --- |
| **1** | **Global Stage-1 semantic & icon localization starvation at `M=1008`** (`in035=63.7%`; `Dev/IDE` `43.2%`, `OS` `49.0%`, `4K` `48.1%`, `icon` `55.0%`; `v10` had `2,058` bbox imgs & `~19` `M=1008` SFT steps) | **`571/972` (`58.74%` of `0.35x` misses; `36.12%` of all Pro)** | **`+13 to +18pp`** (`in035` `63.7% -> 85-90%`) | (a) Clean `v11` desktop bbox mix **with `os_atlas_macos` upsampled `>=12%` + `aguvis/uground` `>=30%`**, `cautious_wd=True`, `lr_llm=8e-5`, `vision_lr_mult=0.20`, `freeze_backbone_steps=50`, fixed `best_score == final_score` & `import uuid`; (b) **Offline native-res open-teacher soft-heatmap KD** (`Inkling 2 Mini` `76.5%` / `Qwen4-35B-A3B` `70.0%` / `MAI-UI-8B` `68.6%` -> top-16 `64 B/query` into `_masked_pointer_log_probs_and_targets`); (c) `>=2,500` `M=1008` SFT steps. | Measure `in035` & `s1_ptr` on held-out `final_test`: must lift `in035 >= 82%` and `s1_ptr >= 28%` (and `Dev/IDE` `in035` `43% -> 70%+`) without regressing macOS/text `>1pp`. |
| **2** | **In-crop fine grounding & tiny-icon (`<0.05%` area) failure inside valid zoom crops** (`401/1,007` in-crop misses; `cond035=48.2%` icon, `50.0%` `<0.05%` area; `v10_grpo` disabled zoom aug `=0.0`) | **`401/972` (`41.26%` of `0.35x` misses; `25.36%` of all Pro)**; `<0.05%` area = **`67.59%`** of misses | **`+11 to +14pp`** (`cond035` `60.2% -> 78-82%` on current crops) | Keep rigid `0.35x-0.50x` zoom (`0.25`) **AND** Mid-2x `stage1_multiscale_prob=0.30` **AND** `hard_neg_prob=0.20` active in BOTH SFT & GRPO (turn `fovea_warp_prob=0.0` until anchor-inclusion + `orig_wh` bugs are fixed!); disable `innerzoom_aux_weight` during GRPO & set GRPO `ema_decay=0.0`; add dense `Seg2Click`/continuous `GUI-G2` fine-crop loss on `<0.05%` targets. | Conditional `0.35x` in-crop hit rate must rise from `60.2% -> >=75%` (`icon cond035` `48.2% -> >=65%`), with zero `v2` `s2->s3` regression blowup (`<=35` regressions). |
| **3** | **Ultrawide `32:9` (`3840x1080` / `5120x1440`) aspect-ratio token waste (`50.8%` dead padding)** (`242` samples = `15.31%` of Pro; `s1=2.07%`, `0.35x=13.64%`, `cond035=24.44%`, 3-stage `15.57%` on 4 pure-ultrawide apps) | **`209/972` (`21.50%` of `0.35x` misses; `13.22%` of all Pro)** | **`+4.5 to +7.1pp`** (`13.6% -> 43-60%` on `n=242`) | (a) For `W/H > 2.1`, run **2-pane horizontal split (`2 x 16:9` at `M=1008` scored via `present_head` / peak logit)** on Stage 1, eliminating `50.8%` dead padding (`2.0x` vertical resolution); (b) replace proportional `0.35*W x 0.35*H` & `1792x1024` crops with **aspect-matched `16:9` zoom windows** (`1344x768` / `896x512` at 1:1 native px). | Zero-training test on frozen `v10_grpo` (GPU): 2-pane split + `16:9` zoom on the `242` ultrawide samples alone must jump from `13.64% -> >=35%` (`+3.3pp` overall Pro immediately!). |
| **4** | **Top-K heatmap ranking & multi-peak exploration gap** (`r@1=30.2% -> r@3=41.8% -> r@5=46.7%`; `276` `r@5` hits still missed; `66` out-of-crop `r@5` hits; `489` diffuse `H>=0.50` misses) | **`276/972` (`28.40%` of `0.35x` misses; `66` pure peak-rank misses)** | **`+4.2 to +8.5pp`** (`+4.55pp` oracle union already in `v10_grpo`) | (a) On high-entropy `Q4/Q5` screens (`H >= 0.48`), run **top-2/3 NMS peak candidate crops** scored by `present_head` + `GroundCascade` agreement (keeps `14.87 ms` single-pass latency on low-entropy clicks); (b) clean `AEPO` + `GUI-G2` GRPO (`ema_decay=0.0`, `innerzoom_aux=0.0`, `hard_neg_prob=0.25`) to distill `r@5 -> r@1`. | Multi-peak top-3 `present_head` reranking on `Q4/Q5` must lift frozen `v10_grpo` `>= +3.0pp`; clean GRPO must shrink the `r@5 - r@1` gap by `>= 4pp`. |
| **5** | **Stage-1 sub-patch quantization (`+16.13pp` lost inside `#1` patch), Stage-2/3 zoom regressions (`31` `0.35x` / `58-67` 3-stage), dead `InnerZoom`, & harness precision mismatch (`-1.52pp` FP32/BF16, `+0.88pp` `local3x3`)** | **`31` `B0` + `62` `B1` (`9.57%` of `0.35x` misses; `255` Stage-1 `#1`-patch misses)** | **`+3.0 to +5.5pp`** on 2/3-stage (`+10-16pp` on `s1_ptr`) | (a) Fix `InnerZoom` gate LR (`10x-20x` `lr_llm`, non-zero init `0.05` after `50`-step backbone freeze, include `L10` in SFT aux, zero aux in GRPO); (b) add confidence/`present_head` regression guard so Stage-2/3 never overwrites a sharp Stage-1 hit with a diffuse zoom click; (c) unify FP32 pixel normalization in `train_loop.py` + `eval_batched.py` + `eval_stage_a.py`, enable `--use-local-3x3` in `eval_batched.py`, and add `--save-per-sample-jsonl` to both eval harnesses! | `iz_alpha_l` must train into `[0.15, 1.0]` with measurable `s1_ptr` gain (`>= +3pp` ablation); regression guard must cut `B0` regressions `31 -> <=10`; FP32 parity eliminates `eval_batched` vs `eval_stage_a` drift (`<=0.2pp`). |

### Non-Double-Counted Roadmap (`40.80% -> 62-69%` `ScreenSpot-Pro`)
Because Ranks 1-5 overlap on shared misses (e.g., an ultrawide tiny CAD icon that missed both Stage-1 and Stage-2), summing raw ceilings overstates gains. Sequenced conservatively without double-counting:
1. **Baseline (`v10_grpo`):** `40.80%` Pro (`87.42%` v2).
2. **+ Fix Rank 3 (ultrawide 2-pane + `16:9` crop) + Rank 5 harness parity (`local3x3` + regression guard):** **`+5.5 to +7.5pp` -> `46-48%`** (mostly zero/low-training geometric fixes!).
3. **+ Fix `v11` bugs (#1-#5) + Rank 1 (balanced `v11` desktop bboxes + native-res open-teacher soft-heatmap KD + `2,500+` `M=1008` SFT steps):** **`+10 to +14pp` -> `56-62%`**.
4. **+ Fix Rank 2 & Rank 4 (zoom-aware clean `GUI-G2`/AEPO GRPO + tiny-icon fine loss + `Q4/Q5` top-2/3 peak `present_head` verification + working `InnerZoom`):** **`+5 to +7pp` -> `62-69%` `ScreenSpot-Pro`** (inside the `60-70%` Stage A target while preserving the `14.87 ms` p50 Loom/HRX single-pass motor).

---

## 5. Immediate Pre-`v12` Checklist (Before Launching Any GPU Run)
1. **Patch [stage_a/train_loop.py:1404-1432,1642-1648](training/stage_a/train_loop.py#L1404-L1432)** so `best_score` and `final_score` use the exact same selection metric (raw `bal_s3` or both `sel_score`), and add `import uuid` at module top in [stage_a/export.py](training/stage_a/export.py).
2. **Add `--save-per-sample-jsonl` to `eval_stage_a.py` and `stage_a/eval_batched.py`** (recording `idx`, `application`, `platform`, `ui_type`, `orig_w`, `orig_h`, `gt_bbox`, `s1/s2/s3` predicted `(x, y)`, hit booleans, entropy, and `present_prob`) so every future `v12` run supports true paired sample-by-sample McNemar/regression diffs on both `ScreenSpot-Pro` and `ScreenSpot-v2`.
3. **Disable `fovea_warp_prob=0.0` (or fix all 3 `prefetch.py` bugs first)** so `stage1_multiscale_prob` (`0.30`) and `hard_neg_prob` (`0.20`) stay active; restore `cautious_wd=True`, `spatial_pack=True`, `pack_k=4`, `freeze_backbone_steps=50`, `vision_lr_mult=0.20`, and GRPO `ema_decay=0.0`, `innerzoom_aux_weight=0.0`.
4. **Fix `InnerZoom` gate parameter groups** (`10x-20x` LR on `iz_alpha_l` / `iz_gamma_h`, not `0.1x` `no_decay`) and unify FP32 pixel normalization across train/eval.
5. **Rebalance `v11` RAM cache** (`os_atlas_macos` upsampled, `aguvis+uground` `~30%`, `gui360` capped `<=20%`) and generate `150k-250k` offline native-res open-teacher soft heatmaps (`Inkling 2 Mini` / `Qwen4-35B-A3B` / `MAI-UI-8B`).

---

## 6. Verification & Reproduction

```bash
HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
  python3 ./scripts/analyze_pro_failures.py
```

- **Not exercised:** Live GPU inference on local `gfx1151` or remote Colab VMs (explicitly prohibited by safety rules); visual pixel inspection of raw `ScreenSpot-Pro` screenshots for clicked-element vs empty-background sub-classification; paired sample-by-sample `v10_grpo` vs `v11` diff (no `v11` per-sample JSONL exists on disk).
