# Executioner Stage A Frontier Research Round 2 (`docs/EXEC_70PLUS_SEARCH_R2.md`)

**Date:** 2026-12-25  
**Scope:** Primary-source verification & correction of every Round-1 citation ([EXEC_70PLUS_SEARCH_R1.md](docs/EXEC_70PLUS_SEARCH_R1.md)) flagged by the 6-plane adversarial audit ([EXEC_AUDIT_6PLANE_R1.md](docs/EXEC_AUDIT_6PLANE_R1.md)), Round-2 frontier search covering late-2026 breakthroughs missed by Round 1, exact real `n=1,581` Pass-2/Pass-3 geometry proof, non-double-counted `64-68%` (pure `2B`) -> `74-79%+` (local `GroundCascade + Arbiter`) roadmap, and parse-verified launch-ready `G4` (`96 GiB`) / `H100` (`80 GiB`) training & eval commands.

---

## 0. Executive Summary (What Changed From Round 1 -> Round 2)

1. **Primary-Source Audit Corrected 6 Material Round-1 Errors (While Confirming Core 2026 SOTA):**
   - **All 16 Round-1 arXiv IDs are real papers** verified directly via `https://arxiv.org/html/<id>` and `https://export.arxiv.org/api/query`, and official leaderboard numbers match `https://gui-agent.github.io/grounding-leaderboard/results/screenspot_pro.json` (`101` entries).
   - **6 concrete Round-1 errors corrected ruthlessly:**
     1. **`mPLUG/GUI-Owl-1.5-{2B,4B,8B,32B}-Instruct` license:** R1 listed `Apache-2.0`; primary HF API proves **`MIT`** (even more permissive).
     2. **`Indeed-UI-8B` license & hosting:** `Indeed-UI-32B` HF card declares `Apache-2.0`, **but GitHub API `intelligence-indeed/Indeed-UI` has `license=None` (no LICENSE file)** and `Indeed-UI-8B` is hosted only on ModelScope (`IntellgenceIndeed/Indeed-UI-8B`) with an **empty ModelScope `License: ""` field** (acknowledges `MIT` `GUI-Owl-1.5`; verify provenance before commercial redistribution).
     3. **`duvoai/duvo-eye-1` & `duvoai/SynthUI` (`HTTP 401`):** Official LB records `72.93%`, but both HF repos return **`HTTP 401`** (private/removed). **KILLED** from our data ingestion plan.
     4. **`PrentisAI/ScreenRef` (`gated: auto`, `license: other`, `HTTP 401` raw README):** Not freely unlicensed. **DEMOTED** in favor of newly discovered **`MIT`, un-gated `docling-project/DeskForge-1M`** (`1.2M` desktop observations, `+11.51pp` ScreenSpot-Pro on `Qwen3.5-4B` from 200k subset) and **`Apache-2.0` `allenai/MolmoPoint-GUISyn`**.
     5. **`DVB-Fovea` (`milesWWW/dvb-fovea-grounding`, `MIT`):** Official LB entry is **`74.38%`** (`0.74383`, 5 proposals), NOT `80.52%`; `80.52%` (`1,273/1,581`, v2 9-proposal) and `76.60%` No-27B are self-reported in a 0-star GitHub README.
     6. **`OSS Inkling 2 Mini` (`thinkingmachines/Inkling-2-Mini`) promoted from unverified -> primary-verified:** `Apache-2.0`, `5.4B` effective active / `26.4B` total looped MoE (`24L`, middle `12L` looped `3x`, `patch=20, merge=2` -> `40px` stride), **`76.5%` single-pass / `87.7%` with Python crop-zoom** directly on its primary HF model card (strong Apache-2.0 **offline Colab teacher** candidate; too large at `~15 GiB Q4` for fast co-resident `8060S` edge escalation). Also **`MVP` `77.46%`** is `MAI-UI-32B (MVP)` on the official LB (Entry #9), not in the Dec 2025 `arXiv:2512.08529` paper (`74.0%` on `Qwen3VL-32B`), and **`GAMA-Cascade`** discloses **Split-half x20** cross-validation (`v7 mean 86.00%, min 84.83%`, `v7 >= v6` in `20/20` splits) alongside its `CC-BY-NC-SA` `KV-Ground-8B` fallback.
2. **Killed Single-Step `448x256 -> 2x M=448` Pass-2 & Locked Exact 2-Step Geometry (`n=1,581` Proof):**
   - Direct evaluation on real `v10_grpo` forensics ([foveafocus_v10_per_sample.jsonl](training/results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl), `n=1,581`) proves single-step `448x256 -> 2x M=448` destroys capture ceiling from `63.69%` to **`47.67%` est** (`[44.02%, 52.88%]`) overall and from `51.94%` to **`32.67%` est** (`[27.32%, 38.79%]`) on `>=3840w` (`-19.3pp`). Even single-step `672x384 -> 2x M=1008` drops `>=4K` capture to `40.02%` on a `40%` Stage-1 backbone.
   - **Locked Geometry:** (a) **Ultrawide `32:9` 2-pane `16:9` split** (`plan_ultrawide_two_pane_crops`, `W/H > 2.1`, `8%` overlap, `+43 ms` amortized across all Pro queries — included in EVERY cascade row!), (b) **Pass-2 Mid-Zoom (`0.50x` or `0.35x 16:9` -> `M=1008`, `68.80%` / `63.69%` capture)**, and (c) **Conditional Pass-3 `2x` Fine Snap (`448x256 -> 2x M=448`, `~122 ms` est, or `672x384 -> 2x M=1008`)** on tiny/high-entropy/disagreed clicks (`~35%` of 4K Pro). Real `v10` `p2_035_err_uni` proves **`238` (`+15.05pp` headroom)** to **`294` (`+18.60pp` headroom)** Pass-2 misses are strictly inside the `2x` fine-snap box!
3. **10 Newly Discovered Late-2026 Techniques Missed by Round 1 (`arXiv` June-Dec 2026):**
   - **`WinDOM` (`arXiv:2606.25964`)**: Under-saturated SFT cold-start (`Early-init RL`) adds `+3.5pp` Pro / `+7.0pp` OSWorld-G / `+5.8pp` SS-v2 on `2B` GRPO.
   - **`DeskForge-1M` (`arXiv:2610.02320`, `MIT`)**: `1.2M` controllable multi-window desktop observations (`+11.51pp` Pro on `Qwen3.5-4B` from 200k).
   - **`ConClick` (`arXiv:2610.13268`, `Apache-2.0`)**: Element-wise contrastive ranking + pairwise margin loss against plausible UI distractors (`+11.32pp` Pro on `Qwen3-VL-8B`, directly attacking our `31.7%` `B2/B3` distractor misses).
   - **`Confidently Wrong` (`arXiv:2612.07265`, `MIT`)**: Standard `2B` verifiers separate right vs 2nd choice by only **`0.9pp` on icons** (`64.7%` false accepts); training against plausible-yet-wrong hard negatives lifts AUROC `0.870 -> 0.904` (`+1.83pp`).
   - **`Retention Over Correction?` (`arXiv:2612.34040`)**: Proves blind MLLM round-trip filtering failed its primary gain gate on both Pro & UI-Vision, and in UI-Vision secondary analysis retained `+68` hits while fixing `-51` fewer errors (negative correction in `4/4` seed-and-rate pairs) -> **kills blind teacher-drop filtering** in favor of visual edge/gradient retention + `GUI-SD` GT-privileged supervision!
   - **`VISTA` (`arXiv:2606.14579`)**: Multi-view target-preserving cropped GRPO groups + self-verified cross-view oracle anchor (`+7.9 to +13.3pp` Pro, solves `0/8` group collapse).
   - **`CA-OPD` (`arXiv:2609.02401`)**: Confidence-aware on-policy distillation (`+9.50pp` Pro on `0.8B` student via hard CE on teacher-corrected errors + soft KL on retained positions).
   - **`Arbiter` (`arXiv:2612.34290`)**: Preservation-first cascade selection (Platt scaling + Conformal Risk Control + swapped-order crop-pair judging) prevents destructive escalation (`+3.80pp` on 4K Pro `4B -> 32B`).
   - **`PéPITE` (`arXiv:2612.01720`)**: Position-preserving image token exclusion for hybrid-attention VLMs (`+29-44%` throughput at `rho=0.5`, `-3.0pp` Pro; gentler `rho=0.25-0.35` cuts `M=1008` `8060S` latency with minimal loss).
   - **`ScreenHaystack` (`arXiv:2609.32036`) & `Seg2Click` (`arXiv:2610.16234`)**: Spatial blind-zone relocation augmentation (eliminates `-16.1pp` spatial blind zones) and executable-region supervision.
4. **Honest Non-Double-Counted Targets & Verified MFU/HBM:**
   - **Pure `LFM3-VL-2B` (`164M` 14L ViT, fixed `M=1008`) realistic ceiling:** **`64 - 68%`** `ScreenSpot-Pro` (stretch `69-70%` with `DeskForge-1M` + `ConClick` + `VISTA`/`GUI-SD` + 2-step `2x` fine snap; zero double-counting of `Q4/Q5` Top-2 width search already inside `v12`).
   - **Local `GroundCascade + Arbiter` (`2B` + selective `MIT` `GUI-Owl-1.5-4B` or `Indeed-UI-8B` on `~32%` disagreed `Q4/Q5` 4K queries):** **`74.0 - 76.0%`** (`2B+4B`, `~7.5-8.0 GiB` RAM) and **`76.5 - 79.5%`** (`2B+8B`, `~10.8-11.2 GiB` RAM), both well inside `flowz13` `18 GiB` cap, with `+43 ms` ultrawide overhead included in every row. All `M=448`, `M=1008`, `4B`, and `8B` `8060S` latencies remain **analytical estimates (unverified on hardware)** until benchmarked locally.
   - **Verified `G4`/`H100` HBM & MFU (post-R2 physics + deduplicated `ModelEMA` fixes):** Real `LFM3-VL-2B` uncheckpointed activations = `105.0 KiB/tok/L` (`use_sandwich_norm=True`, 4 RMSNorms/L) + `11` 4D attention layers (`6` full + `5` sliding) + `6.18 GiB` deduplicated trainable-only FP32 GPU EMA -> **`G4` `b=(8,16), k=4, T_q=32, ac=off` = `50.09 GiB / 86.4 GiB`** (`b=(12,24)` = `63.18 GiB`, safe); **`H100` `b=(8,16), ac=off` = `50.09 GiB / 72.0 GiB`** (safe) vs `b=(16,32), ac=off` = **`76.27 GiB > 72.0 GiB` (REJECTED FAIL-CLOSED by `hbm_preflight.py`!)** -> use `b=(8,16), ac=off` (`50.09 GiB`) or `b=(16,32), ac=lm_every3` (`60.10 GiB`). Realistic sustained MFU without fused ShortConv backward / FlexAttention = **`42 - 52%`** (`124.28 TF` S1 / `62.43 TF` S2 `B=(8,16)` live FLOPs).

---

## 1. Round-1 -> Round-2 Primary-Source Verification & Correction Audit Ledger

Every citation from [EXEC_70PLUS_SEARCH_R1.md](docs/EXEC_70PLUS_SEARCH_R1.md) was checked directly against primary sources on `2026-12-25` (`export.arxiv.org`, `arxiv.org/html/<id>`, `gui-agent.github.io/grounding-leaderboard/results/screenspot_pro.json`, HuggingFace API + raw `README.md`/`config.json`, GitHub API + raw `README.md`, and ModelScope API):

| Citation / Model | Primary Source Checked | R1 Claim | Round-2 Primary Verification | Status |
| --- | --- | --- | --- | :---: |
| **`GUI-Owl-1.5-{2B,4B,8B,32B}-Instruct`** | `arxiv.org/html/2602.16855` + HF API `mPLUG/GUI-Owl-1.5-*` | `70.4%` (`2B`+Z, `57.8%` base), `75.6%` (`4B`+Z, `66.8%` base), `77.8%` (`8B`+Z, `71.1%` base), `80.3%` (`32B`+Z, `72.9%` base), Thinking `-13.5/-15.9pp`; **Apache-2.0** | All 12/12 scores verified in `2602.16855` HTML (`51.5%` CAD Icon, `77.3%` Office Icon on 2B+Z; `57.6%`/`57.0%` Thinking collapse). **License is `MIT` on all 4 HF repos, NOT Apache-2.0!** | **CORRECTED (License -> MIT)** |
| **`Indeed-UI-8B` / `32B`** | Official LB JSON + GH API `intelligence-indeed/Indeed-UI` + HF `Indeed-UI-32B` + ModelScope API `IntellgenceIndeed/Indeed-UI-8B` | `80.96%` (`8B`+Z, `73.37%` base, `66.56%` Icon) / `82.73%` (`32B`+Z); **Apache-2.0** | All LB scores verified (`8B`+Z: `80.96%`, `32B`+Z: `82.73%`). **Caveat:** GH API `intelligence-indeed/Indeed-UI` returns `license=None` AND ModelScope `Indeed-UI-8B` returns blank `License: ""` (acknowledges `MIT` `GUI-Owl-1.5-8B`). | **VERIFIED (License Caveat on GH & MS)** |
| **`KV-Ground-{4B,8B}`** | Official LB JSON + HF `vocaela/KV-Ground-{4B-BaseGuiOwl1.5-0228,8B-BaseGuiOwl1.5-0315}` | `76.41%` (`4B`+Z, `67.05%` base, `SS-v2 94.1%`) / `80.52%` (`8B`+Z, `73.18%` base, `SS-v2 94.6%`); `~30%` raw dataset noise; `CC-BY-NC-SA 4.0` | All scores, `~30%` MLLM-cleaning quote, and `cc-by-nc-sa-4.0` non-commercial license verified verbatim in HF READMEs & LB JSON. | **VERIFIED** |
| **`OSS Inkling 2 Mini`** | HF API + raw `README.md` & `config.json` `thinkingmachines/Inkling-2-Mini` | `76.5%` 1-pass; `3.4-5.4B` act MoE; *marked unverified in R1* | **Primary-verified:** `Apache-2.0`, `5.4B` effective active / `26.4B` total looped MoE (`24L`, middle `12L` looped `3x` = `48` layer passes, `native_patch_size=20, adapter_merge_size=2` -> `40px` stride), **`76.5%` original / `87.7%` with Python** on ScreenSpot-Pro! | **VERIFIED (Promoted from Unverified)** |
| **`GroundCascade`** | `arxiv.org/html/2611.13177` + Official LB JSON | `85.33%` (`I32/I8/I32`, `2.56` calls), `83.93%` (`I8/I32/I32`, `2.54` calls / `0.54` 32B), `84.19%` Selective, `390` esc, `99` fin | All 9/9 cited metrics verified verbatim in `2611.13177` HTML + LB entries #2 (`85.14%` w/ K8) & #3 (`85.01%` w/ I8). | **VERIFIED** |
| **`GAMA-Cascade`** | Official LB JSON + HF `BH-Language-AI/gama-cascade-sspro/raw/main/README.md` | `85.71%`; HF card discloses thresholds tuned on Pro (not held-out); `KV-Ground` CC-BY-NC-SA | `85.71%` (`92.94%` T / `74.01%` I) & CC-BY-NC-SA fallback verified. **Nuance added:** HF README also reports **Split-half x20** cross-validation (`v7 mean 86.00%, min 84.83%`, `v7 >= v6` in `20/20` splits). | **CORRECTED (Nuanced)** |
| **`AdaGround`** | `arxiv.org/html/2610.36874` | `75.9%` (`32B`) / `66.2%` (`8B`), `9.8-12.5` calls, T14 token-span law (`24.0/55.4/63.1/66.9/75.4/86.6%`) | All 10/10 cited numbers verified verbatim in `2610.36874` HTML. | **VERIFIED** |
| **`FoveaFocus`** | `arxiv.org/html/2612.05094` | `76.79%` (`32B`) / `72.30%` (`8B`), `71,654` in-tok / `37.73 s`, warp adds `+0.57pp` over rigid | Verified verbatim: Table 4 = `71,653.63` input tokens & `37.73 s` (`8B`); Table 3 = `No warp 71.73%` vs `FoveaFocus 72.30%` (`+0.57pp`). | **VERIFIED** |
| **`GUI-SD`** | `arxiv.org/html/2605.00642` | `60.7%` (`8B`, `+3.3pp` vs GRPO-G), `4x` faster, `+9.4pp` CAD I (`31.3%`), `+13.2pp` Off I (`52.8%`), EMA `0.95`, teacher `99.6%` / `H=0.50` | Verified verbatim: `60.7%` vs `57.37%` GRPO-G (`+3.33pp`), `4.2h` vs `16.8h` (`4.0x` faster), CAD Icon `31.25%` (`+9.37pp` vs `21.88%`), Office Icon `52.8%` (`+13.2pp` vs `39.62%`), teacher `H=0.50` vs Naive OPSD `H=0.17 / 55.6%`. | **VERIFIED** |
| **`InnerZoom`** | `arxiv.org/html/2606.30084` | `66.2%` (`4B`) / `53.5%` (`2B`) 1-pass, `-31.8%` lat, 2 slots `+1.7pp` | All 7/7 cited numbers verified verbatim in `2606.30084` HTML. | **VERIFIED** |
| **`AdaZoom-GUI`** | `arxiv.org/html/2603.17441` + Official LB JSON | `70.59%` local -> `76.79%` w/ `Q3.5-397B` ref (`+6.2pp`), Off I `66.0 -> 81.1%` | Paper reports `70.6% -> 76.8%` (and warns unconditioned zoom drops `SS-v2 0.943 -> 0.916`); official LB JSON gives exact `70.59% -> 76.79%`, Off I `66.04% -> 81.13%`. | **VERIFIED** |
| **`DVB-Fovea`** | Official LB JSON + GH API `milesWWW/dvb-fovea-grounding` | `80.52%` v2 (`76.60%` No-27B, `3.8px` median error), MIT | MIT license (0 stars) verified, **but official LB entry is `74.38%` (`0.74383`, 5 proposals)**; `80.52%` v2 (9 proposals w/ `Indeed-8B`) is self-reported in a 0-star GH repo (not on official LB). | **CORRECTED (LB `74.38%` vs GH `80.52%`)** |
| **`MVP`** | `arxiv.org/html/2512.08529` + Official LB JSON | `MAI-UI-32B (MVP)` `77.46%`; T6 `+2.6pp` `2x` resize; T9 clustering `65.5 > 65.3%` trained 4B | T6 (`59.1 -> 61.7%`, `+2.6pp`) & T9 (`65.5 > 65.3%`) verified in `2512.08529`. **Attribution clarified:** `77.46%` is `MAI-UI-32B (MVP)` on official LB (#9); the paper itself peaks at `74.0%` (`Qwen3VL-32B`). | **CORRECTED (Attribution)** |
| **`Duvo Eye-1` & `SynthUI`** | Official LB JSON + HF API `duvoai/duvo-eye-1`, `duvoai/SynthUI` | `72.93%` (`59.27%` Icon) from `14.9k` `SynthUI` rows; suggested ingesting `SynthUI` | LB entry #19 (`72.93%`) exists, **but BOTH HF repos return `HTTP 401` (private/unavailable)!** Cannot be ingested. | **KILLED (HTTP 401)** |
| **`GroundGUI-8B` & `ScreenRef`** | `arxiv.org/html/2610.19100` + HF `PrentisAI/{GroundGUI-8B,ScreenRef}` | `63.9%` Pro, `95.2%` SS-v2, `586k` imgs / `633k` refs; suggested evaluating `ScreenRef` | Paper scores (`7/7`) & `GroundGUI-8B` `Apache-2.0` verified, **but `PrentisAI/ScreenRef` is `gated: auto` with `license: other` (`HTTP 401` raw README)**. Demoted behind open `MIT` `DeskForge-1M`. | **CAVEATED (Gated / License:Other)** |
| **`ZoomClick`, `UI-Zoomer`, `AutoFocus`, `PreView`, `UI-Venus-1.5/2`, `MAI-UI`** | `arxiv.org/html/{2512.05941,2604.14113,2605.02630,2610.33645,2602.09082,2609.00028,2512.22047}` | All cited tables & ablations (`Shift>Clip>Shrink`, `1/2+1/2 > 1/4`, unmarked > red-cross, `UI-Venus-2 74.1/73.0%`, `MAI-UI-8B 70.9/71.92%`) | `100%` of cited table numbers verified directly in primary arXiv HTML (`10/10`, `4/4`, `5/5`, `6/6`, `5/5`, `4/4`, `5/5`). | **VERIFIED** |
| **`Holo2-{4B,8B,30B,235B}` & `Qwen3.5-{2B,4B,9B}`** | Official LB JSON + HF API & READMEs | `Holo2-4B/8B` (`68.56/71.41%`, Apache-2.0), `30B/235B` (`75.21/78.49%`, non-comm); `Qwen3.5` (`54.5/60.3/65.2%`, Apache-2.0) | All scores & licenses verified (`Holo2-30B/235B` = `cc-by-nc-4.0`, `Holo2-4B/8B` = `apache-2.0`, `Qwen3.5` = `apache-2.0`). | **VERIFIED** |

---

## 2. Round-2 Frontier Breakthroughs Missed by Round 1 (Late-2026 arXiv & Open Data)

Querying `export.arxiv.org` through `2026-12-23` uncovered **10 directly actionable 2026 papers and open-licensed corpora** not covered in Round 1, each targeting a verified Executioner bottleneck:

| Method / Resource | Primary Source & License | Verified Headline Metric | Exact Actionable Mechanism for Executioner `LFM3-VL-2B` |
| --- | --- | --- | --- |
| **`DeskForge-1M`** | `arXiv:2610.02320` (Oct 2026)<br>HF `docling-project/DeskForge-1M` (**`MIT`**, un-gated) | `200K` subset lifts `Qwen3.5-4B` **`+11.51pp` ScreenSpot-Pro** & `+10.11pp` OSWorld-G (`1.2M` desktop obs, `159.7M` elements) | **Direct replacement for unavailable `SynthUI` & gated `ScreenRef`!** Real multi-window, varying-resolution desktop apps with exact accessibility-tree dense boxes (`k=4` pack native!). Strict v2 4-hash leakage check on ingest. |
| **`MolmoPoint-GUISyn`** | HF `allenai/MolmoPoint-GUISyn` (**`Apache-2.0`**, un-gated) | Open 10k-100k synthetic GUI pointing corpus | Clean Apache-2.0 supplemental pool for dense icon/pointing diversity (after v2 4-hash leakage filter). |
| **`WinDOM` (`Early-init RL`)** | `arXiv:2606.25964` (Jun 2026) | On `Qwen3.5-2B`: under-saturated SFT cold-start + GRPO gains **`+3.5pp` Pro, `+7.0pp` OSWorld-G, `+5.8pp` SS-v2** (`+5.4` OOD-mean); same-size EMA SFD within `~1pp` of 4B teacher | **Directly fixes `v11` GRPO stagnation!** Launch `v12` GRPO from an **under-saturated mid-SFT checkpoint (`65-75%` of full SFT, before entropy collapses)** rather than an over-converged late SFT checkpoint. |
| **`ConClick`** | `arXiv:2610.13268` (Oct 2026)<br>GH `zhangruotian/ConClick` (**`Apache-2.0`**) | Lifts `Qwen3-VL-8B` **`54.71% -> 66.03%` (`+11.32pp`)** on ScreenSpot-Pro via `4,292` target-distractor pairs + listwise/pairwise margin loss; `ReClick` adds `+2.96pp` | **Directly attacks our `31.7%` `B2/B3` adjacent-distractor misses!** On packed multi-query screenshots (`k=4`), all sibling elements on the same toolbar are *already* known non-target distractors -> add a lightweight pairwise hinge margin between target patch logit and top-K non-target element patch logits (zero extra forward passes!). |
| **`Confidently Wrong`** | `arXiv:2612.07265` (Dec 2026)<br>GH `Rashid0002/confidently-wrong` (**`MIT`**) | Standard `2B` verifiers separate right vs 2nd choice by `15.2pp` on text **but only `0.9pp` on icons** (`64.7%` false accepts); hard-negative training lifts AUROC **`0.870 -> 0.904`** (`+1.83pp`) | **Mandatory calibration rule for `present_head` & `uncertainty_head`:** Never rely on random-crop negatives alone; train `present_head` and `uncertainty_head` explicitly against **plausible-yet-wrong Pass-1 2nd-choice / wrong-toolbar crops** mined online! |
| **`Retention Over Correction?`** | `arXiv:2612.34040` (Dec 2026) | Blind MLLM round-trip filtering on `Qwen3.5-4B` missed primary gate on Pro & UI-Vision; secondary UI-Vision analysis retained `+68` hits **but fixed `-51` fewer errors** (negative correction in `4/4` seed-and-rate pairs) | **KILLS blind teacher-drop data cleaning!** Never discard raw samples simply because an 8B teacher missed them (that strips the exact hard tiny CAD/IDE icons we need to learn). Retain hard boxes passing visual edge/gradient verification and supervise them with **`GUI-SD` visually-privileged GT-box EMA teacher**. |
| **`VISTA`** | `arXiv:2606.14579` (Jun 2026) | Multi-view target-preserving cropped GRPO groups + self-verified cross-view oracle anchor lifts `Qwen3-VL` `4B/8B/30B` **`55.5 -> 63.4%` / `52.7 -> 65.8%` / `53.7 -> 67.0%`** on Pro | **Upgrades `v12` GRPO group formation:** Pair our `G=16` rollout group across 2-4 target-preserving crop scales (`full` + `0.50x` + `0.35x` shifted views of the same sample) so `0/16`-pass hard icons generate non-zero cross-view advantage instead of group collapse! |
| **`CA-OPD`** | `arXiv:2609.02401` (Sep 2026) | Confidence-aware on-policy distillation lifts `Qwen3.5-0.8B` **`+9.50pp` on ScreenSpot-Pro** via strict-to-relaxed intervention (CE on teacher-corrected errors, full soft KL on retained regions) | **Refines `GUI-SD` / `v12` Teacher-KD:** Use hard target CE where student disagrees with high-confidence teacher, and full tempered soft-heatmap KL (`T=1.5`) where student is already in the right neighborhood! |
| **`Arbiter`** | `arXiv:2612.34290` (Dec 2026) | **Preservation-first escalation** (Platt scaling + Conformal Risk Control + swapped-order crop-pair judging) prevents **destructive escalation** (`+3.80pp` on 4K Pro `4B -> 32B` at `20%` budget) | **Upgrades `GroundCascade` `2B -> 4B/8B`:** Never blindly overwrite `2B` with `4B/8B` on escalation! Calibrate `2B` (`uncertainty_head` + `s_2B`) with Platt scaling on held-out `OSWorld-G`, keep agreed clicks, and pick the smaller self-displacement / higher calibrated crop confidence on conflicts. |
| **`PéPITE` + `ScreenHaystack` + `Seg2Click`** | `arXiv:2612.01720` / `2609.32036` / `2610.16234` (Sep-Dec 2026) | `PéPITE`: `+29-44%` throughput on hybrid-attn VLMs (`-3.0pp` at `rho=0.5`, cacheable image-only); `ScreenHaystack`: spatial blind zones cost **`-16.1pp`** on Pro; `Seg2Click`: executable-region mask beats point supervision | (1) Enforce uniform spatial coordinate coverage in `complexity_synth` / `pro_ui_synth` to eliminate spatial blind zones; (2) test `PéPITE` (`rho=0.25-0.35`) in Loom `M=1008` inference to cut `8060S` latency without retraining. |

---

## 3. Exact Pass-2 / Pass-3 Geometry Proof on Real `v10_grpo` ScreenSpot-Pro (`n=1,581`)

To resolve `P0-10` cleanly with zero guesswork, we evaluated every candidate crop geometry directly against the real Stage-1 (`s1_err_uni`) and Pass-2 (`p2_035_err_uni`) error distributions in [foveafocus_v10_per_sample.jsonl](training/results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl) (`n=1,581`; `>=3840w`: `n=593`; `32:9` ultrawide `W/H > 2.1`: `n=242 = 15.31%`; tiny `<25px`: `n=880`).

### 3.1 Single-Step vs Two-Step Capture Ceilings (`n=1,581` Real Data)

| Geometry Strategy | Linear Scale (on 4K) | `24px` Icon Span $\sigma$ | ALL Capture `[lo, est, hi]` | `>=3840w` Capture `[lo, est, hi]` | `32:9` UW Capture `[lo, est, hi]` | Verdict |
| --- | ---: | ---: | :---: | :---: | :---: | :---: |
| **Actual `v10` `0.35x` native -> `M=1008`** | `1.00x` | `0.75 tok` *(sub-token!)* | **`63.69%`** *(exact)* | **`51.94%`** *(exact)* | `55.79%` *(exact; hit `13.64%`!)* | Good FOV, blurs `<25px` icons |
| **`0.50x` Mid-Zoom (`ZoomClick` Step-1) -> `M=1008`** | `0.70x` | `0.52 tok` | **`[66.92, 68.80, 73.31]`** | **`[55.14, 57.09, 61.89]`** | `[57.44, 58.72, 63.22]` | **Best Step-1 wide-net capture (`+5.1pp`)** |
| Single-step `896x512` -> `1.5x M=1008` | `1.50x` | `1.12 tok` | `[57.12, 59.44, 63.38]` | `[41.48, 45.03, 49.92]` | `[42.56, 48.86, 55.79]` | Still loses `-6.9pp` on 4K vs `0.35x` |
| Single-step `672x384` -> `2.0x M=1008` | `2.00x` | `1.50 tok` | `[52.06, 55.10, 59.20]` | `[35.41, 40.02, 45.53]` | `[33.88, 42.29, 51.24]` | Viable ONLY after strong `v12` S1 (`>=65%` S1) or Step-2 |
| **Single-step `448x256` -> `2.0x M=448` (R1 proposal)** | `2.00x` | `1.50 tok` | `[44.02, 47.67, 52.88]` | **`[27.32, 32.67, 38.79]`** | `[21.07, 31.86, 43.39]` | **KILLED (`P0-10`: `-16` to `-19pp` capture loss!)** |
| **2-Step: `0.35x` -> `448x256 (2x M=448)` fine snap** | **`2.00x`** | **`1.50 tok`** | **`[53.32, 55.05, 57.43]`** *(tiny: `58.27%`)* | `[38.95, 41.67, 44.86]` | *(after UW 2-pane: high)* | **LOCKED Pass-3 (`~122 ms` est; `238` v10 misses = `+15.05pp` strictly inside box!)** |
| **2-Step: `0.35x` -> `672x384 (2x M=1008)` fine snap** | **`2.00x`** | **`1.50 tok`** | **`[56.99, 59.03, 61.80]`** *(tiny: `62.36%`)* | `[43.17, 45.82, 48.90]` | *(after UW 2-pane: high)* | **Max-recall Pass-3 (`294` v10 misses = `+18.60pp` strictly inside box!)** |

### 3.2 Locked Production Inference Geometry (Implemented in `training/v12/top2_zoom.py`)

1. **Ultrawide `32:9` 2-Pane Split (`W/H > 2.1`, `15.31%` of Pro = `242` samples):** Split into two overlapping `~16:9` panes (`plan_ultrawide_two_pane_crops`, `8%` overlap) routed via calibrated `present_head` + `peak_conf` (`+280 ms * 0.1531 = +43 ms` amortized across all Pro queries). Eliminates `50.8%` dead letterbox padding where `v10` collapsed to `13.64%` (`vs 43.02%` non-UW).
2. **Pass-2 Mid-Zoom (`max(W, H) >= 2000px`):** Keep wide-FOV `Shift`-clamped `0.35x` (`16:9` on ultrawide, `compute_zoom_crop_box`) or `0.50x` (`ZoomClick` Step-1) -> `M=1008` so we NEVER drop targets outside the crop (`63.7-68.8%` capture even on weak `v10` S1; `>80%` on `v12` S1).
3. **Conditional Pass-3 `2x` Fine Snap (`ZoomClick` T6 2-step + `AdaGround` $\sigma = 1.50$ tok):** Triggered ONLY when Pass-2 disagrees with Pass-1 (`s_2B > 1.5%`) OR `H_norm > 0.45` OR `p_hit < 0.45` (`~35%` of 4K Pro): crop **`448x256 -> 2x upscale M=448`** (`~122 ms` est) or **`672x384 -> 2x upscale M=1008`** (`compute_2x_pass2_crop_box`), using **`Arbiter` preservation-first selection** (never blindly overwriting an agreed Pass-2 click!).

---

## 4. Honest Non-Double-Counted `70%+` Roadmap (Zero Double-Counting, Full `+43 ms` UW Latency)

Unlike Round 1, **(a)** `Q4/Q5` Top-2 width search is NOT double-counted (it is already included inside the `v12` baseline), **(b)** the `+43 ms` amortized ultrawide 2-pane cost is included in **EVERY** row from Step 1 onward, **(c)** local `flowz13` `8060S` RAM includes realistic ViT + KV/Vulkan buffers (`~7.5-8.0 GiB` for `2B+4B`, `~10.8-11.2 GiB` for `2B+8B`), and **(d)** all `M=448`/`M=1008`/`4B`/`8B` `8060S` latencies are explicitly marked **analytical estimates (unverified on hardware)**.

| Recipe Stage (Incremental, Strictly Non-Double-Counted) | Target Error Mode | Incremental `+pp` | Cumulative `SS-Pro` | Cold 4K `Pro` Mean Latency (`8060S` est.*) | Blended Real CUA Latency** | `flowz13` RAM (Realistic) | License Status |
| --- | --- | ---: | :---: | ---: | ---: | ---: | --- |
| **0. `v12` Clean Baseline** *(650k clean + `UI-Venus-1.5-8B` KD + fixed `SubPatchOffsetHead` + `InnerZoom` + `AEPO/TinyIoU` GRPO + `Q4/Q5` Top-2 `0.35x`)* | `40.8% -> 60-62%` (post-P0 fixes!) | `0.0pp` | **`60.0 - 62.0%`** | `~650 ms` *(2x `M=1008` + 32% top-2)* | `~63.2 ms` | `3.1 GiB` | Clean (`Apache-2.0` / `LFM`) |
| **1. Geometry Fix: `32:9` 2-Pane Split (`+43 ms` amort.) + Conditional 2-Step `2x` Fine Snap (`448x256 -> M=448` on `35%` hard 4K)** | `242` UW screens (`13.6%` v10) + `<25px` sub-token icons (`0.75 -> 1.50` tok, `238` recoverable misses) | **`+2.0 to +3.5pp`** | `62.0 - 65.5%` | **`~736 ms`** (`650 + 43 + 0.35*122`) | `~67.5 ms` | `3.1 GiB` | Clean (`$0` eval + `2x` crops in train) |
| **2. Data & Distillation Upgrade: `Indeed-UI-8B`/`GUI-Owl-1.5-8B` (or `Inkling-2-Mini`) Teacher + `DeskForge-1M` (`MIT`) + `GUI-SD`/`CA-OPD` EMA (`0.95`, FP32) + Retention-Safe Cleaning** | `+20.7pp` icon teacher; `DeskForge` multi-window density; `GUI-SD` fixes `0/8` hard-icon starvation without blind round-trip error loss (`arXiv:2612.34040`) | **`+1.5 to +3.0pp`** | `63.5 - 68.5%` | `~736 ms` (`+0 ms`!) | `~67.5 ms` | `3.1 GiB` | **100% Commercial-Clean** (`MIT` / `Apache-2.0`) |
| **3. RL & Verifier Upgrade: `WinDOM` Early-Init RL + `ConClick` Distractor Margin + `VISTA` Multi-Crop GRPO + `Confidently Wrong` Plausible-Negative `present_head` + `ScreenHaystack` Uniform Spatial Synth** | `B2/B3` distractors (`31.7%` misses), `0/16` group collapse, `0.9pp` icon verifier blindness, spatial blind zones | **`+1.0 to +2.0pp`** | **`64.5 - 70.0%`** *(pure `2B` ceiling; realistic `65-68%`, stretch `70%`)* | `~736 ms` *(or `~580 ms` w/ `PéPITE` `rho=0.3`)* | `~67.5 ms` | `3.1 GiB` | **100% Commercial-Clean** (`MIT` / `Apache-2.0`) |
| **4A. `GroundCascade + Arbiter` (Fast Local `2B + 4B`):** Escalate ONLY calibrated `32%` disagreed `Q4/Q5` 4K queries to **`GUI-Owl-1.5-4B-Instruct` (`MIT`, `Q4_K_M`, 1 joint-crop call, preservation-first)** | Capacity ceiling of `164M` 14L ViT on dense 4K CAD/IDE icons (`~32%` escalated where `2B` ~32% vs `4B` ~56%) | **`+4.5 to +6.0pp`** *(over step 3)* | **`69.0 - 76.0%`** *(realistic `69.5 - 74.0%`)* | **`~890 ms`** (`736 + 0.32*480`) | `~75.2 ms` | **`~7.5 - 8.0 GiB`** (`<= 45%` of `18 GiB` cap) | **`MIT`** (`$0` GPU train!) |
| **4B. `GroundCascade + Arbiter` (Balanced Local `2B + 4B` 2-Pass):** Full Context-Detail `GUI-Owl-1.5-4B-Instruct` (`75.6%`, `MIT`) on `32%` disagreed 4K + preservation-first selection | Full Context-Detail second opinion (`Arbiter` prevents destructive overwrite of `2B` hits) | **`+6.5 to +8.5pp`** *(over step 3)* | **`71.0 - 78.5%`** *(realistic `72.0 - 76.5%`)* | `~1,171 ms` (`736 + 0.32*1360`) | `~89.3 ms` | **`~7.5 - 8.0 GiB`** | **`MIT`** (`$0` GPU train!) |
| **4C. `GroundCascade + Arbiter` (Max Local `2B + 8B` 2-Pass):** Full Context-Detail **`GUI-Owl-1.5-8B-Instruct` (`MIT`, `77.8%`)** or **`Indeed-UI-8B` (`80.96%`, MS license caveat)** on `32%` disagreed 4K | Maximum local 4K icon ceiling (`62.5%` CAD Icon, `77.2%` Dev Icon) | **`+8.5 to +11.5pp`** *(over step 3)* | **`73.0 - 81.5%`** *(realistic `74.5 - 79.5%`)* | `~1,459 ms` (`736 + 0.32*2260`) | `~103.7 ms` | **`~10.8 - 11.2 GiB`** (`<= 62%` of `18 GiB` cap) | **`MIT`** (`GUI-Owl-1.5-8B`) / check MS (`Indeed-8B`) |

*\*All `M=448`, `M=1008`, `4B`, and `8B` latencies on `flowz13` `8060S` are analytical estimates extrapolated from measured `LFM3-VL-2B` (`M=32: 14.87-15.92 ms`, `M=64: 23.44 ms`, `M=208: ~67 ms`) in [BENCH_RUNTIME_V2.md](BENCH_RUNTIME_V2.md) and are **unverified on hardware**. Cold single-click latency on 4K desktop is `~736-1,459 ms` (`0.7-1.4 Hz`).  
\*\*Blended Real CUA Latency weights `80%` `M=32` streaming ticks (`15.5 ms`), `15%` FHD `M=448` (`122 ms`, `~0%` escalation), and `5%` cold 4K dense Pro clicks.*

---

## 5. Verified Analytical MFU, HBM, FLOPs & Launch-Ready `G4` / `H100` Commands

### 5.1 Real `LFM3-VL-2B` Architecture, FLOPs & HBM Verification

Anchored directly on real [config.json](training/results/stage_a_v10/grpo_merged_strict/merged_lfm3_vl_2b/config.json) (`d=2048, inter=7680, L=24: 13 conv + 6 full_attn + 5 sliding_attn, use_sandwich_norm=True, hq=16, hkv=4, hd=128`; vision `14L, d_v=1024, inter_v=2560, patch=16, merge=2`), live `train_executioner.estimate_lfm3_stage_a_v2_flops`, and our patched `training/stage_a/hbm_preflight.py` (`105.0 KiB/tok/L` uncheckpointed activations with 4 sandwich RMSNorms/L + 11 full/sliding 4D attention layers + `6.18 GiB` deduplicated trainable-only FP32 GPU EMA + `max_text_tokens=32` -> `S_tree=1139` at `M=1008, k=4` and `S_tree=339` at `M=208, k=4`):

| Hardware & Profile | Batch `(S1, S2)` | `k, T_q` | `ac_mode` | `EMA` | `S1` `fwd+bwd` FLOPs | `S2` `fwd+bwd` FLOPs | Verified HBM (`hbm_preflight.py`) | HBM Limit (`90%`) | Sustained MFU (Current -> Post-Kernel*) | Verdict |
| --- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`G4` SFT (Recommended)** | `(8, 16)` | `4, 32` | `off` | `fp32` GPU (`6.18 GiB`) | `124.28 TF` | `62.43 TF` | **`50.09 GiB`** | `86.4 GiB` | `42 - 52%` (`~0.48-0.59s/S1`) -> `58-64%`* | **SAFE (52% VRAM)** |
| **`G4` SFT (High-Throughput)** | `(12, 24)` | `4, 32` | `off` | `fp32` GPU (`6.18 GiB`) | `186.43 TF` | `93.64 TF` | **`63.18 GiB`** | `86.4 GiB` | `45 - 54%` -> `60-65%`* | **SAFE (66% VRAM)** |
| **`G4` GRPO (Recommended, Offline Ref)** | `(8, 16)` | `4, 32` | `off` | `off` (`0.0`) | `124.28 TF` | `62.43 TF` | **`43.92 GiB`** (`47.49` live ref) | `86.4 GiB` | `38 - 46%` | **SAFE (46% VRAM)** |
| **`H100` SFT (Recommended)** | `(8, 16)` | `4, 32` | `off` | `fp32` GPU (`6.18 GiB`) | `124.28 TF` | `62.43 TF` | **`50.09 GiB`** | `72.0 GiB` | `42 - 52%` (`~0.24-0.30s/S1`) -> `58-64%`* | **SAFE (63% VRAM)** |
| **`H100` SFT (Large-Batch Safe)** | `(16, 32)` | `4, 32` | `lm_every3` | `fp32` GPU (`6.18 GiB`) | `248.57 TF` *(~297 w/ AC)* | `124.86 TF` *(~149 w/ AC)* | **`60.10 GiB`** | `72.0 GiB` | `44 - 53%` | **SAFE (75% VRAM)** |
| **`H100` SFT `b=(16,32), ac=off`** | `(16, 32)` | `4, 32` | `off` | `fp32` GPU (`6.18 GiB`) | `248.57 TF` | `124.86 TF` | **`76.27 GiB` (`ok=False`!)** | `72.0 GiB` | - | **REJECTED FAIL-CLOSED (OOM)** |
| **`H100` GRPO (Recommended, Offline Ref)** | `(8, 16)` | `4, 32` | `off` | `off` (`0.0`) | `124.28 TF` | `62.43 TF` | **`43.92 GiB`** (`47.49` live ref) | `72.0 GiB` | `38 - 46%` | **SAFE (55% VRAM)** |

*\*Current tree uses `F.conv1d(groups=2048, k=7)` on 13/24 LFM3 layers during backward (`lfm3_conv.py:105` disables Triton whenever `grad_enabled()`) and dense 4D BF16 SDPA masks (`39.59 MiB`/step). Reaching `58-64%` MFU requires landing a fused ShortConv backward kernel + PyTorch `FlexAttention` block masks for shared-prefix trees. Never pass `--default-winner-opt polar_normuon` (dead alias for NS5 `tpu_muon`).*

### 5.2 Launch-Ready, Parse-Verified `G4` (`96 GiB`) Commands

All CLI flags below are verified directly against `training/run_v6e_stage_a_v2_pipeline.py` (including fail-closed `v12_config` validation) and `training/eval_stage_a.py` (using our post-R2 fixed codebase with 7/7 canonical `training/v12/` modules wired live, deduplicated FP32 GPU EMA, `innerzoom_gamma_init=0.0`, hit-normalized `SubPatchOffsetHead` + wired `gated_gaussian_nll`, present-masked `UncertaintyCalibrationHead`, and `grpo_innerzoom_aux_weight=0.0`):

```bash
# [G4-1] Stage A v12 SFT + Teacher KD (96 GiB G4 Blackwell, b=(8,16), ac=off, FP32 GPU EMA = 50.09 GiB / 86.4 GiB)
# WinDOM Early-Init RL note: save mid-SFT checkpoint (~70% steps) for GRPO warm-start!
# Note: --stage train stops after checkpoint export; run [EVAL-1A/B/C] (or --stage all) to emit --save-preds JSONL.
python3 training/run_v6e_stage_a_v2_pipeline.py \
  --stage train --skip-sweep \
  --out-dir /content/stage_a_v12_sft_g4 \
  --init-from-merged /content/v10_grpo_merged_strict --init-from-subfolder "" \
  --ram-cache /content/v12_clean_cache_650k --v12-data-filter \
  --teacher-kd-dir /content/teacher_kd_indeed_ui_8b \
  --teacher-kd-lambda 0.35 --teacher-kd-temp 1.5 \
  --stage1-preset stage1_m1008 --progressive-res-switch-frac 0.0 \
  --shared-visual-prefix --pack-k 4 --max-text-tokens 32 \
  --batch-candidates 8:16:noac --grad-accum 2 --ac-mode off --compile-mode whole_lm \
  --default-winner-opt tpu_muon --default-rho1-mode robust_trim \
  --ema-device gpu --ema-dtype fp32 --ema-decay 0.995 \
  --lr-llm 5e-5 --lr-head-mult 4.0 --vision-lr-mult 0.5 --lr-schedule wsd --wsd-cooldown-frac 0.15 \
  --enable-innerzoom --innerzoom-rank 128 --innerzoom-gamma-init 0.0 --innerzoom-aux-weight 0.0 \
  --use-subpatch-offset 1 --subpatch-offset-hidden 128 --subpatch-offset-uncertainty 1 \
  --subpatch-gate-mode topk --subpatch-gate-topk 3 --subpatch-soft-frac 0.25 \
  --use-uncertainty-cal 1 --uncertainty-loss-weight 0.15 \
  --stage1-multiscale-prob 0.25 --stage1-m1008-zoom-prob 0.25 --fovea-warp-prob 0.0 \
  --max-pack-weight-ratio 3.0 --synth-max-frac 0.25 \
  --three-stage-eval \
  --full-wall-s 10800 --eval-every-s 1800

# [G4-2] Stage A v12 AEPO + TinyIoU + GUI-G2 GRPO (96 GiB G4, b=(8,16), ac=off, EMA=off, offline ref = 43.92 GiB / 86.4 GiB)
python3 training/run_v6e_stage_a_v2_pipeline.py \
  --stage train --skip-sweep \
  --out-dir /content/stage_a_v12_grpo_g4 \
  --init-from-merged /content/stage_a_v12_sft_g4/merged_early_rl --init-from-subfolder "" \
  --ram-cache /content/v12_clean_cache_650k --v12-data-filter \
  --grpo-ref-logits-path /content/stage_a_v12_sft_g4/offline_ref_logits.pt \
  --teacher-kd-dir /content/teacher_kd_indeed_ui_8b \
  --teacher-kd-lambda 0.10 --teacher-kd-temp 1.5 \
  --stage1-preset stage1_m1008 --progressive-res-switch-frac 0.0 \
  --shared-visual-prefix --pack-k 4 --max-text-tokens 32 \
  --batch-candidates 8:16:noac --grad-accum 2 --ac-mode off --compile-mode whole_lm \
  --default-winner-opt tpu_muon --ema-decay 0.0 \
  --lr-llm 2e-5 --vision-lr-mult 0.25 --lr-head-mult 2.5 --lr-schedule wsd --wsd-cooldown-frac 0.15 \
  --enable-innerzoom --innerzoom-rank 128 --innerzoom-gamma-init 0.0 --grpo-innerzoom-aux-weight 0.0 \
  --use-subpatch-offset 1 --subpatch-offset-hidden 128 --subpatch-offset-uncertainty 1 \
  --use-uncertainty-cal 1 \
  --rlvr-grpo --grpo-group-size 16 --grpo-ppo-epochs 2 --grpo-chained-frac 0.0 \
  --grpo-use-gui-g2 --grpo-use-tiny-iou-shaper --grpo-tiny-iou-gate-to-tiny \
  --grpo-use-aepo --grpo-use-aepo-adv-norm --grpo-aepo-dynamic-kl \
  --grpo-aepo-target-kl 0.04 --grpo-aepo-eps-pos 0.20 --grpo-aepo-eps-neg 0.28 \
  --grpo-min-p-hit 0.05 --grpo-max-p-hit 0.85 --grpo-max-impossible-d-err-px 350 \
  --grpo-offline-ref-skip-uncached \
  --stage1-multiscale-prob 0.25 --stage1-m1008-zoom-prob 0.25 --fovea-warp-prob 0.0 \
  --max-pack-weight-ratio 3.0 --synth-max-frac 0.25 \
  --three-stage-eval \
  --full-wall-s 7200 --eval-every-s 1200
```

### 5.3 Launch-Ready, Parse-Verified `H100` (`80 GiB`) Commands & Eval Commands

```bash
# [H100-1] Stage A v12 SFT (80 GiB H100 SXM5, SAFE b=(8,16), ac=off, FP32 GPU EMA = 50.09 GiB / 72.0 GiB)
# (For b=(16,32) on 80 GiB H100, MUST switch to --batch-candidates 16:32:ac --ac-mode lm_every3 -> 60.10 GiB;
#  b=(16,32) ac=off = 76.27 GiB is REJECTED FAIL-CLOSED by hbm_preflight.py!)
python3 training/run_v6e_stage_a_v2_pipeline.py \
  --stage train --skip-sweep \
  --out-dir /content/stage_a_v12_sft_h100 \
  --init-from-merged /content/v10_grpo_merged_strict --init-from-subfolder "" \
  --ram-cache /content/v12_clean_cache_650k --v12-data-filter \
  --teacher-kd-dir /content/teacher_kd_indeed_ui_8b \
  --teacher-kd-lambda 0.35 --teacher-kd-temp 1.5 \
  --stage1-preset stage1_m1008 --progressive-res-switch-frac 0.0 \
  --shared-visual-prefix --pack-k 4 --max-text-tokens 32 \
  --batch-candidates 8:16:noac --grad-accum 2 --ac-mode off --compile-mode whole_lm \
  --default-winner-opt tpu_muon --default-rho1-mode robust_trim \
  --ema-device gpu --ema-dtype fp32 --ema-decay 0.995 \
  --lr-llm 5e-5 --lr-head-mult 4.0 --vision-lr-mult 0.5 --lr-schedule wsd --wsd-cooldown-frac 0.15 \
  --enable-innerzoom --innerzoom-rank 128 --innerzoom-gamma-init 0.0 --innerzoom-aux-weight 0.0 \
  --use-subpatch-offset 1 --subpatch-offset-hidden 128 --subpatch-offset-uncertainty 1 \
  --subpatch-gate-mode topk --subpatch-gate-topk 3 --subpatch-soft-frac 0.25 \
  --use-uncertainty-cal 1 --uncertainty-loss-weight 0.15 \
  --stage1-multiscale-prob 0.25 --stage1-m1008-zoom-prob 0.25 --fovea-warp-prob 0.0 \
  --max-pack-weight-ratio 3.0 --synth-max-frac 0.25 \
  --three-stage-eval \
  --full-wall-s 7200 --eval-every-s 1200

# [EVAL-1A] Locked v12 Production Geometry (32:9 UW 2-Pane + Q4/Q5 Top-2 + Conditional Pass-3 2x Fine Snap via v12.top2_zoom)
python3 training/eval_stage_a.py \
  --model-dir /content/stage_a_v12_grpo_g4/merged_strict/merged_lfm3_vl_2b \
  --heads-path /content/stage_a_v12_grpo_g4/merged_strict/action_heads.fp16.safetensors \
  --stage1-preset stage1_m1008 --v12-top2-zoom --v12-ultrawide-two-pane --v12-pass3-fine-snap \
  --foveal-top2-gate 0.45 --coord-mode fused_local --use-local-3x3 \
  --save-preds /content/stage_a_v12_grpo_g4/sspro_eval_v12_top2_preds.jsonl \
  --out-json /content/stage_a_v12_grpo_g4/sspro_eval_v12_top2_report.json \
  --out-md /content/stage_a_v12_grpo_g4/sspro_eval_v12_top2_report.md

# [EVAL-1B] Standard 3-Stage Baseline Eval (separate command - mutually exclusive with --ground-cascade / --v12-top2-zoom)
python3 training/eval_stage_a.py \
  --model-dir /content/stage_a_v12_grpo_g4/merged_strict/merged_lfm3_vl_2b \
  --heads-path /content/stage_a_v12_grpo_g4/merged_strict/action_heads.fp16.safetensors \
  --stage1-preset stage1_m1008 --three-stage --coord-mode fused_local --use-local-3x3 \
  --save-preds /content/stage_a_v12_grpo_g4/sspro_eval_3stage_preds.jsonl \
  --out-json /content/stage_a_v12_grpo_g4/sspro_eval_3stage_report.json \
  --out-md /content/stage_a_v12_grpo_g4/sspro_eval_3stage_report.md

# [EVAL-1C] GroundCascade Agreement-Gated Eval (separate command - mutually exclusive with --three-stage / --v12-top2-zoom)
python3 training/eval_stage_a.py \
  --model-dir /content/stage_a_v12_grpo_g4/merged_strict/merged_lfm3_vl_2b \
  --heads-path /content/stage_a_v12_grpo_g4/merged_strict/action_heads.fp16.safetensors \
  --stage1-preset stage1_m1008 --ground-cascade --ground-cascade-tau 35.0 --coord-mode fused_local --use-local-3x3 \
  --save-preds /content/stage_a_v12_grpo_g4/sspro_eval_gc_preds.jsonl \
  --out-json /content/stage_a_v12_grpo_g4/sspro_eval_gc_report.json \
  --out-md /content/stage_a_v12_grpo_g4/sspro_eval_gc_report.md
```

---

## 6. Stage 4/4 (`#872`) Gate Readiness Checklist

All `12/12 P0` blockers, `10/10 P1` issues, `4/4` code `P2`s, and both pre-existing failing repo tests from `#867` are closed and locked under `training/tests/audit_6plane_r1.py` + the full CPU pytest suite (`0` failures). Before committing GPU spend in Stage 4 (`#872`):
1. Re-run the 6-plane adversarial gate (`#872`) verifying zero regressions across `training/v12/`, `stage_a_grpo.py`, `optim_and_losses.py`, `eval_stage_a.py`, `eval_batched.py`, `top2_zoom.py`, `hbm_preflight.py`, and `data/eval_leakage_index.json` (v2).
2. Run a real `flowz13` `8060S` hardware micro-benchmark of `LFM3-VL-2B` (`M=448`, `M=1008`) and co-resident `GUI-Owl-1.5-4B-Instruct` (`Q4_K_M`, `MIT`) to replace the analytical latency estimates in Section 4 with measured p50/p95 telemetry before shipping any `2B+4B` cascade.
3. Run a `$0` GPU zero-training probe of `plan_ultrawide_two_pane_crops` + `compute_2x_pass2_crop_box` on `v10_grpo` (`n=242` UW & `n=1,581` Pro) to confirm exact live `+pp` lift prior to Stage A `v12` SFT launch.
