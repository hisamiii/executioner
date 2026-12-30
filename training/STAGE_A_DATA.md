# Stage A Grounding Data & Target Model Spec

Verified directly against live Hugging Face Hub API, `datasets-server.huggingface.co`, and raw model/dataset files (2026-12-19, `timeout 15` queries). Zero guessed repo IDs or schemas.

## 1. Target Backbone: `LiquidAI/LFM3-VL-2B`

- **HF Repo**: `LiquidAI/LFM3-VL-2B` (public, `gated=false`, commit `f0d0e1df7bbbfad5bee7ea013f07ab1e9045645e`)
- **Model file**: `model.safetensors` (`3,836,417,920` bytes, ~3.84 GB BF16)
- **Transformers requirement**: `transformers_version` in `config.json` is `"5.19.0.dev0"` with `custom_code` (`trust_remote_code=True` required for `AutoConfig`, `AutoModelForImageTextToText`, `AutoProcessor`, `AutoImageProcessor`).
- **Architecture classes**:
  - Model: `Lfm3VlForConditionalGeneration` (`AutoModelForImageTextToText`)
  - Inner VL model: `Lfm3VlModel` (`get_image_features(pixel_values, image_grid_thw)`)
  - Vision encoder: `Lfm3VlVisionModel` (`14` layers: `8` `Lfm3VlVisionConv2d` + `6` `Lfm3VlVisionAttention`, `hidden_size=1024`, `intermediate_size=2560`, `num_attention_heads=16`, `num_key_value_heads=8`, `patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`)
  - Multimodal projector: `Lfm3VlMultiModalProjector` (`linear_1`, `linear_2`, `projector_hidden_size=4096`, `gelu`)
  - LLM backbone: `Lfm3Model` (`24` layers: `13` `conv` `Lfm3ShortConv` `conv_L_cache=7`, `5` `sliding_attention` `sliding_window=256`, `6` `full_attention`, `hidden_size=2048`, `intermediate_size=7680`, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=128`, `vocab_size=128000`, `tie_word_embeddings=true`)
- **Processor**: `Lfm3VlProcessor` / `Lfm3VlImageProcessor`
  - `image_mean=[0.5, 0.5, 0.5]`, `image_std=[0.5, 0.5, 0.5]`, `rescale_factor=1/255`
  - `patch_size=16`, `merge_size=2` -> **`32x32` px per merged visual token** (matches `schema.py` `MERGED_PATCH_PX=32`)
  - `size={"shortest_edge": 65536, "longest_edge": 16777216}`
  - Special token IDs: `bos=124894`, `eos=124900`, `pad=124893`, `vision_start=125009`, `vision_end=125010`, `image_token=125030`, `video_token=125029`
- **Exact LoRA target linear modules** (verified from `modeling_lfm3.py` and `modeling_lfm3_vl.py`):
  - LLM attention (`Lfm3Attention`): `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`
  - LLM shortconv (`Lfm3ShortConv`, 13/24 layers): `in_proj`, `out_proj`
  - LLM MLP (`Lfm3MLP`): `w1`, `w2`, `w3` (note: NOT Llama-style `up_proj`/`down_proj`)
  - Vision (optional, if unfreezing vision LoRA): `Lfm3VlVisionAttention` (`q_proj`, `k_proj`, `v_proj`, `out_proj`), `Lfm3VlVisionConv2d` (`in_proj`, `out_proj`), `Lfm3VlMLP` (`w1`, `w2`, `w3`)
  - Projector (optional): `Lfm3VlMultiModalProjector` (`linear_1`, `linear_2`)
  - Default LLM-only LoRA target list: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "in_proj", "out_proj", "w1", "w2", "w3"]` (scoped via `target_modules` regex or exact suffix so only LLM/selected modules are adapted when desired).

## 2. Verified Open Stage A Training Datasets ($0, non-gated)

| Name | HF Repo ID | Gated | Config / Split | Rows | Parquet / File Size | Coordinate Format | Key Columns |
|---|---|---|---|---:|---:|---|---|
| **WaveUI** | `agentsea/wave-ui` | No | `default` / `train` | `63,530` | `2.70 GB` | Pixel `[x0, y0, x1, y1]` with `resolution=[W, H]` | `image`, `instruction`, `bbox`, `resolution`, `source`, `platform`, `name`, `description`, `OCR` |
| **WaveUI (val/test)** | `agentsea/wave-ui` | No | `default` / `validation`, `test` | `7,944` / `7,938` | `0.38 GB` / `0.32 GB` | Same as above | Same as above |
| **OS-Atlas (desktop/web/mobile)** | `OS-Copilot/OS-Atlas-data` | No | Raw JSON + zip (`viewer: false`) | Multi-million (see files below) | See below | Normalized `[x0, y0, x1, y1]` in `[0, 1]` | `img_filename`, `elements: [{instruction, bbox, data_type}]` |
| **UGround-V1 (streaming)** | `sheryc/UGround-V1-Data-Coordinate` | No | `default` / `train` (`streaming=True` required!) | `1,228,336` | `426.1 GB` (stream only) | **Pixel `(x, y)`** point in `conversations[1]["value"]` (`width`, `height`) | `width`, `height`, `image` (PNG bytes), `conversations` |
| **Multimodal-Mind2Web** | `osunlp/Multimodal-Mind2Web` | No | `default` / `train` | `7,775` | `7.58 GB` | Pixel `"x,y,w,h"` in `pos_candidates[0]` -> `attributes` JSON -> `bounding_box_rect` | `screenshot`, `confirmed_task`, `target_action_reprs`, `operation`, `pos_candidates` |

### Notes & Verified Gotchas

1. **`agentsea/wave-ui` contamination warning**: Inspecting the first 100 rows of `agentsea/wave-ui` `train` revealed `source='screenspot'` (`3/100` rows) as well as `mind2web_test_domain` (`13/100`), `mind2web_test_website` (`5/100`), `mind2web_test_task` (`3/100`). **`stage_a_data.py` strictly drops any row whose `source` contains `screenspot` (case-insensitive) AND runs SHA256 + 64-bit dHash perceptual dedup + filename/URL matching against the held-out eval index.**
2. **`osunlp/UGround-V1-Data` is gated (`gated=auto`)**: We use the public non-gated mirror `sheryc/UGround-V1-Data-Coordinate` via `streaming=True` so no manual HF gate acceptance is required and we never download 426 GB.
3. **`sheryc/UGround-V1-Data-Coordinate` coordinate scale**: Verified on live rows: `wh=(1199, 674) -> ans=(1048, 39)`, proving coordinates are **pixel `(x, y)`** relative to `(width, height)`, NOT `0-1000`.
4. **`OS-Copilot/OS-Atlas-data` key files**:
   - `desktop_domain/linux_splited.json` (`14.3 MB`) + `linux_images.zip` (`3.14 GB`)
   - `desktop_domain/macos_splited.json` (`6.5 MB`) + `macos_images.zip` (`5.51 GB`)
   - `desktop_domain/windows_splited.json` (`267.6 MB`) + `windows_image_a{a,b,c,d}` (`71.5 GB`)
   - `web_domain/seeclick_web.json` (`454 MB`), `fineweb_3m.json` (`2.45 GB` + `fineweb_3m_s*.zip`)
   - `mobile_domain/ricosca.json` (`28.5 MB`), `aw_mobile.json` (`31.9 MB`), `widget_captioning.json` (`13.3 MB`), `uibert_raw.json` (`5.3 MB`), `amex_raw.json` (`327.6 MB`)
   - Practical Stage A Colab mix starts with `linux_images.zip` + `macos_images.zip` (8.65 GB) rather than the full 500+ GB `fineweb_3m` archive.
5. **`agentsea/wave-ui-25k`**: Also public (`24,978` rows, `10.58 GB` parquet), same schema as `agentsea/wave-ui`, larger download for fewer rows; `agentsea/wave-ui` is preferred.
6. **`zonghanHZH/UGround-V1-8k`**: Public (`8,047` rows, `3.3 MB`), metadata-only (`img_url`, `img_size`, `element` points) with no embedded image bytes.

## 3. Verified Held-Out Evaluation Benchmarks (EVAL ONLY - NEVER TRAIN)

| Benchmark | HF Repo ID | Gated | Config / Split | Rows | Size | Coordinate Format | Key Columns |
|---|---|---|---|---:|---:|---|---|
| **ScreenSpot-v2** (primary) | `HongxinLi/ScreenSpot_v2` | No | `default` / `test` | `1,272` | `478.5 MB` | Normalized `[x0, y0, x1, y1]` in `[0, 1]` | `file_name`, `image`, `bbox`, `instruction`, `data_type`, `data_source` |
| **ScreenSpot-v2** (alt mirror) | `lmms-lab/ScreenSpot-v2` | No | `default` / `train` | `1,272` | `768.2 MB` | Pixel `[x, y, w, h]` | `image`, `img_filename`, `bbox`, `instruction`, `data_type`, `data_source` |
| **ScreenSpot-Pro** (held-out) | `likaixin/ScreenSpot-Pro` | No | `annotations/*.json` (26 files) + `images/` | `1,581` | Raw JSON + PNGs | Pixel `[x0, y0, x1, y1]` with `img_size=[W, H]` | `img_filename`, `bbox`, `instruction`, `id`, `application`, `platform`, `img_size`, `ui_type`, `group` |

## 4. Stage A Kill-Gates

- **ScreenSpot-v2**: point-in-bbox accuracy `>= 75.0%`
- **ScreenSpot-Pro (held-out)**: point-in-bbox accuracy `>= 40.0%` (also report `<25px` tiny-icon slice and per-application breakdown)
