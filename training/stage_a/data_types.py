#!/usr/bin/env python3
"""Stage A grounding dataset normalizers, zero-leakage guard, and static-shape PyTorch loader.

Supports verified live Hugging Face schemas documented in training/STAGE_A_DATA.md:
  - agentsea/wave-ui                  (pixel [x0, y0, x1, y1], resolution=[W, H])
  - OS-Copilot/OS-Atlas-data          (normalized [x0, y0, x1, y1] in [0, 1])
  - sheryc/UGround-V1-Data-Coordinate (streaming! pixel (x, y) inside conversations str)
  - osunlp/Multimodal-Mind2Web        (pos_candidates[0].attributes.bounding_box_rect "x,y,w,h")
  - HongxinLi/ScreenSpot_v2           (EVAL ONLY, normalized [x0, y0, x1, y1] in [0, 1])
  - lmms-lab/ScreenSpot-v2            (EVAL ONLY, pixel [x, y, w, h])
  - likaixin/ScreenSpot-Pro           (EVAL ONLY, pixel [x0, y0, x1, y1], img_size=[W, H])

Hard invariants:
  - Zero-leakage guard drops/asserts against ScreenSpot-v2 and ScreenSpot-Pro using
    exact SHA256, 64-bit perceptual dHash, normalized filename/URL, and source tag.
  - Strictly static padded tensor shapes (H, W, prompt_len, grid patches) for TPU XLA.
  - All HF/datasets imports are lazy so CPU-only tests run without optional packages.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, IterableDataset

import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from schema import FULL_KEYFRAME_TOKENS, MERGED_PATCH_PX  # noqa: E402

# Verified live HF repo IDs (2026-12-19)
HF_REPOS: dict[str, str] = {
    "model": "LiquidAI/LFM3-VL-2B",
    "waveui": "agentsea/wave-ui",
    "osatlas": "OS-Copilot/OS-Atlas-data",
    "uground": "sheryc/UGround-V1-Data-Coordinate",
    "mind2web": "osunlp/Multimodal-Mind2Web",
    "showui_desktop": "showlab/ShowUI-desktop",
    "aguvis_stage1": "xlangai/aguvis-stage1",
    "aria_ui_desktop": "Aria-UI/Aria-UI_Data",
    "gui360": "vyokky/GUI-360",
    "omniact": "Writer/omniact",
    "jedi": "xlangai/Jedi",
    "gui_actor_data": "cckevinn/GUI-Actor-Data",
    "screenspot_v2": "HongxinLi/ScreenSpot_v2",
    "screenspot_v2_alt": "lmms-lab/ScreenSpot-v2",
    "screenspot_pro": "likaixin/ScreenSpot-Pro",
}

# Verified blocked source substrings (agentsea/wave-ui contains 'screenspot' rows!)
BLOCKED_TRAIN_SOURCE_SUBSTRINGS: tuple[str, ...] = (
    "screenspot",
    "screen_spot",
    "ss-pro",
    "ss_pro",
    "mind2web_test",
    "osworld",
    "osworld-g",
    "osworld_g",
    "ui-vision",
    "uivision",
    "groundui",
    "groundui-18k",
    "groundui_18k",
)

# Aria-UI desktop: strictly use fixed screenshot/mapping pairs and strip ALL LLM fields.
# Deprecated `desktop/aria_ui_desktop.json`, `desktop/aria_ui_desktop_with_instructions.json`,
# and `screenshots.zip` suffer catastrophic screenshot-to-element mapping corruption.
ARIA_UI_CLEAN_FIX_JSONS: tuple[str, ...] = (
    "desktop/aria_ui_desktop_fix_batch_2_with_instructions.json",
    "desktop/aria_ui_desktop_fix_with_instructions.json",
)
ARIA_UI_CLEAN_FIX_ZIPS: tuple[str, ...] = (
    "screenshots_fix_batch2.zip",
    "screenshots_fix.zip",
)
ARIA_UI_DEPRECATED_FILES: tuple[str, ...] = (
    "desktop/aria_ui_desktop.json",
    "aria_ui_desktop.json",
    "desktop/aria_ui_desktop_with_instructions.json",
    "aria_ui_desktop_with_instructions.json",
    "screenshots.zip",
)
ARIA_UI_RAW_ATSPI_FIELDS: frozenset[str] = frozenset({
    "tag",
    "name",
    "text",
    "class",
    "description",
    "position",
    "position (top-left x&y)",
    "size",
    "size (w&h)",
})
ARIA_UI_LLM_FIELDS: frozenset[str] = frozenset({
    "element_caption",
    "instructions",
    "instruction",
    "llm_caption",
    "caption",
    "thought",
    "reflection",
})

# Strictly excluded benchmark / closed-API repo IDs (never allowed in training).
EXCLUDED_TRAIN_REPO_SUBSTRINGS: tuple[str, ...] = (
    "servicenow/ui-vision",
    "agent-studio/groundui-18k",
    "mminstruction/osworld-g",
    "opengvlab/scalecua-data",
    "scalecua",
)

# Deterministic data presets (legacy stays default for full backward compatibility).
DATA_PRESETS: dict[str, dict[str, Any]] = {
    "legacy": {
        "include_osatlas_windows": True,
        "osatlas_windows_max_images": 25_000,
        "osatlas_windows_target_rows": 100_000,
        "osatlas_windows_max_elems": 16,
        "include_aria_ui_desktop": True,
        "include_gui360_uia": False,
        "include_aguvis_omniact": True,
        "include_writer_omniact": False,
        "include_showui_desktop": True,
        "include_jedi_rule_based": False,
        "max_pack_weight_ratio": None,
        "tiny_icon_mult": 3.0,
        "dense_desktop_mult": 2.0,
        "windows_desktop_mult": 1.4,
        "min_crop_rgb_std": 0.0,
        "min_desktop_res_max_dim": 0,
        "pack_size_k": 2,
        "spatial_pack": False,
    },
    "stage_a_v7_pro_desktop": {
        "include_osatlas_windows": True,
        "osatlas_windows_max_images": 45_000,
        "osatlas_windows_target_rows": 250_000,
        "osatlas_windows_max_elems": 32,
        "include_aria_ui_desktop": True,
        "include_gui360_uia": True,
        "include_aguvis_omniact": False,
        "include_writer_omniact": True,
        "include_showui_desktop": False,
        "include_jedi_rule_based": True,
        "max_pack_weight_ratio": 3.0,
        "tiny_icon_mult": 2.0,
        "dense_desktop_mult": 1.0,
        "windows_desktop_mult": 1.0,
        "min_crop_rgb_std": 3.0,
        "min_desktop_res_max_dim": 1280,
        "pack_size_k": 8,
        "spatial_pack": True,
    },
}

# Verified clean, rule-based (HTML / python-pptx / structured metadata) splits inside xlangai/Jedi.
# STRICT POLICY: excludes all Claude / GPT-4o / Gemini synthesized splits in Jedi and ALL of
# OpenGVLab/ScaleCUA-Data (whose README explicitly states Claude 3.7 annotated both grounding &
# trajectory splits).
JEDI_CLEAN_RULE_BASED_SPLITS: tuple[tuple[str, str, str], ...] = (
    (
        "jedi_doc_data_new",
        "datasets/component/rule-based/doc_data_new/doc_data_new.jsonl",
        "images/doc_images/doc_images.tar.gz000",
    ),
    (
        "jedi_doc_scroll",
        "datasets/component/rule-based/doc_scroll_data_new/doc_scroll_data_new.jsonl",
        "images/doc_scroll/doc_scroll.tar.gz000",
    ),
    (
        "jedi_ethercalc_v1",
        "datasets/component/rule-based/ethercalc_v1/ethercalc_v1.jsonl",
        "images/ethercalc_data/ethercalc_data.tar.gz000",
    ),
    (
        "jedi_slide_v1_17k",
        "datasets/component/rule-based/slide_v1_17k/slide_v1_17k.jsonl",
        "images/slide_v1_17k/slide_v1_17k.tar.gz000",
    ),
)

EXCLUDED_CLOSED_MODEL_SPLIT_SUBSTRINGS: tuple[str, ...] = (
    "claude",
    "gpt4",
    "gpt-4",
    "gpt_4",
    "openai",
    "gemini",
    "anthropic",
    "os_layout",
    "layout400k",
    "layout200k",
    "icon_grounding",
    "icon_caption",
    "component/generated",
    "component_v1_130k",
    "component_final_1.5m",
    "component_library_snap",
    "scalecua",
    "wave_ui_bbox",
    "uground_bbox",
)

# Default static XLA geometry matching LFM3-VL-2B 16px patch / 2x2 merge (32px merged token)
# 416x512 -> raw 26x32=832 patches (dim 1536), merged 13x16=208 tokens (== FULL_KEYFRAME_TOKENS!)
LFM3_PATCH_SIZE = 16
LFM3_MERGE_SIZE = 2
LFM3_TEMPORAL_PATCH_SIZE = 2
LFM3_IN_CHANNELS = 3
LFM3_PATCH_DIM = LFM3_IN_CHANNELS * LFM3_TEMPORAL_PATCH_SIZE * LFM3_PATCH_SIZE * LFM3_PATCH_SIZE  # 1536
LFM3_BOS_TOKEN_ID = 124894
LFM3_EOS_TOKEN_ID = 124900
LFM3_PAD_TOKEN_ID = 124893
LFM3_VISION_START_TOKEN_ID = 125009
LFM3_VISION_END_TOKEN_ID = 125010
LFM3_IMAGE_TOKEN_ID = 125030

STATIC_IMAGE_H = 416
STATIC_IMAGE_W = 512
STATIC_RAW_GRID_H = STATIC_IMAGE_H // LFM3_PATCH_SIZE  # 26
STATIC_RAW_GRID_W = STATIC_IMAGE_W // LFM3_PATCH_SIZE  # 32
STATIC_RAW_PATCHES = STATIC_RAW_GRID_H * STATIC_RAW_GRID_W  # 832
STATIC_GRID_H = STATIC_IMAGE_H // MERGED_PATCH_PX  # 13
STATIC_GRID_W = STATIC_IMAGE_W // MERGED_PATCH_PX  # 16
STATIC_NUM_PATCHES = STATIC_GRID_H * STATIC_GRID_W  # 208
STATIC_PROMPT_LEN = 64

# Stage A v2 static buckets (exact 32px spatial multiples, 128-aligned sequence lengths,
# and STRICTLY <= ACTION_MAX_PATCHES_CAP=512 for executionerd_v2 / runtime/action_heads.c).
# Stage 1 overview: 512x896 (16:9.14 desktop aspect, ~1.5% waste on 16:9) -> 16x28 = 448 merged tokens
STAGE1_IMAGE_H = 512
STAGE1_IMAGE_W = 896
STAGE1_RAW_GRID_H = STAGE1_IMAGE_H // LFM3_PATCH_SIZE  # 32
STAGE1_RAW_GRID_W = STAGE1_IMAGE_W // LFM3_PATCH_SIZE  # 56
STAGE1_RAW_PATCHES = STAGE1_RAW_GRID_H * STAGE1_RAW_GRID_W  # 1792
STAGE1_GRID_H = STAGE1_IMAGE_H // MERGED_PATCH_PX  # 16
STAGE1_GRID_W = STAGE1_IMAGE_W // MERGED_PATCH_PX  # 28
STAGE1_NUM_PATCHES = STAGE1_GRID_H * STAGE1_GRID_W  # 448 (<= ACTION_MAX_PATCHES_CAP=512)
# 2 (bos, v_start) + 448 (image) + 1 (v_end) + 61 (text) = 512 (4 * 128)
STAGE1_MAX_TEXT_TOKENS = 61
STAGE1_SEQ_LEN = 2 + STAGE1_NUM_PATCHES + 1 + STAGE1_MAX_TEXT_TOKENS  # 512
ACTION_MAX_PATCHES_CAP = 1024  # covers Stage-1 M=448 (512x896), M=720 (640x1152), and M=1008 (768x1344)

# Stage A v6 optional higher-res Stage-1 coarse preset: 640x1152 -> 20x36 = 720 merged tokens
# (raw 40x72 = 2880 patches; 2 + 720 + 1 + 45 = 768 = 6 * 128 aligned).
STAGE1_M720_IMAGE_H = 640
STAGE1_M720_IMAGE_W = 1152
STAGE1_M720_RAW_GRID_H = STAGE1_M720_IMAGE_H // LFM3_PATCH_SIZE  # 40
STAGE1_M720_RAW_GRID_W = STAGE1_M720_IMAGE_W // LFM3_PATCH_SIZE  # 72
STAGE1_M720_RAW_PATCHES = STAGE1_M720_RAW_GRID_H * STAGE1_M720_RAW_GRID_W  # 2880
STAGE1_M720_GRID_H = STAGE1_M720_IMAGE_H // MERGED_PATCH_PX  # 20
STAGE1_M720_GRID_W = STAGE1_M720_IMAGE_W // MERGED_PATCH_PX  # 36
STAGE1_M720_NUM_PATCHES = STAGE1_M720_GRID_H * STAGE1_M720_GRID_W  # 720
STAGE1_M720_MAX_TEXT_TOKENS = 45
STAGE1_M720_SEQ_LEN = 2 + STAGE1_M720_NUM_PATCHES + 1 + STAGE1_M720_MAX_TEXT_TOKENS  # 768

# Stage A v8 high-res Stage-1 coarse preset: 768x1344 -> 24x42 = 1008 merged tokens
# (raw 48x84 = 4032 patches; 1008 <= ACTION_MAX_PATCHES_CAP=1024; 2 + 1008 + 1 + 141 = 1152 = 9 * 128 aligned).
STAGE1_M1008_IMAGE_H = 768
STAGE1_M1008_IMAGE_W = 1344
STAGE1_M1008_RAW_GRID_H = STAGE1_M1008_IMAGE_H // LFM3_PATCH_SIZE  # 48
STAGE1_M1008_RAW_GRID_W = STAGE1_M1008_IMAGE_W // LFM3_PATCH_SIZE  # 84
STAGE1_M1008_RAW_PATCHES = STAGE1_M1008_RAW_GRID_H * STAGE1_M1008_RAW_GRID_W  # 4032
STAGE1_M1008_GRID_H = STAGE1_M1008_IMAGE_H // MERGED_PATCH_PX  # 24
STAGE1_M1008_GRID_W = STAGE1_M1008_IMAGE_W // MERGED_PATCH_PX  # 42
STAGE1_M1008_NUM_PATCHES = STAGE1_M1008_GRID_H * STAGE1_M1008_GRID_W  # 1008
STAGE1_M1008_MAX_TEXT_TOKENS = 141
STAGE1_M1008_SEQ_LEN = 2 + STAGE1_M1008_NUM_PATCHES + 1 + STAGE1_M1008_MAX_TEXT_TOKENS  # 1152

STAGE1_PRESET_NAMES: tuple[str, ...] = ("stage1", "stage1_m720", "stage1_m1008")

# Stage 2 foveated 1:1 zoom crop: 416x512 native pixels -> 13x16 = 208 merged tokens
STAGE2_IMAGE_H = STATIC_IMAGE_H  # 416
STAGE2_IMAGE_W = STATIC_IMAGE_W  # 512
STAGE2_RAW_GRID_H = STATIC_RAW_GRID_H  # 26
STAGE2_RAW_GRID_W = STATIC_RAW_GRID_W  # 32
STAGE2_RAW_PATCHES = STATIC_RAW_PATCHES  # 832
STAGE2_GRID_H = STATIC_GRID_H  # 13
STAGE2_GRID_W = STATIC_GRID_W  # 16
STAGE2_NUM_PATCHES = STATIC_NUM_PATCHES  # 208
# 2 (bos, v_start) + 208 (image) + 1 (v_end) + 45 (text) = 256 (2 * 128)
STAGE2_MAX_TEXT_TOKENS = 45
STAGE2_SEQ_LEN = 2 + STAGE2_NUM_PATCHES + 1 + STAGE2_MAX_TEXT_TOKENS  # 256

# Stage A v3 high-res 3-stage zoom defaults:
# For screens with max(orig_w, orig_h) >= 2000px:
#   Stage 1 (coarse): full screen -> 512x896
#   Stage 2 (mid-2x): aspect-matched window min(orig_w, 1792) x min(orig_h, 1024) -> 512x896
#   Stage 3 (fine 1:1): native 416x512 crop around Stage-2 prediction
HIGH_RES_THREE_STAGE_MIN_DIM = 2000
MID_ZOOM_MAX_W = 2 * STAGE1_IMAGE_W  # 1792
MID_ZOOM_MAX_H = 2 * STAGE1_IMAGE_H  # 1024
DENSE_DESKTOP_SOURCE_NAMES: frozenset[str] = frozenset({
    "osatlas",
    "osatlas_desktop",
    "osatlas_linux",
    "osatlas_macos",
    "osatlas_windows",
    "showui_desktop",
    "aria_ui_desktop",
    "gui360",
    "omniact",
    "omniact_train",
    "aguvis_omniact",
    "pro_ui_wds",
    "pro_ui_synth_track_c",
    "pro_ui_real_linux",
    "pro_ui_real_linux_track_a",
    "pro_ui_real_linux_track_b",
    "jedi_doc_data_new",
    "jedi_doc_scroll",
    "jedi_ethercalc_v1",
    "jedi_slide_v1_17k",
    "gui_actor_uground_bbox",
    "gui_actor_wave_ui_bbox",
})

STAGE_A_V2_GEOMETRY: dict[str, dict[str, int]] = {
    "stage1": {
        "image_h": STAGE1_IMAGE_H,
        "image_w": STAGE1_IMAGE_W,
        "raw_grid_h": STAGE1_RAW_GRID_H,
        "raw_grid_w": STAGE1_RAW_GRID_W,
        "raw_patches": STAGE1_RAW_PATCHES,
        "grid_h": STAGE1_GRID_H,
        "grid_w": STAGE1_GRID_W,
        "num_patches": STAGE1_NUM_PATCHES,
        "max_text_tokens": STAGE1_MAX_TEXT_TOKENS,
        "seq_len": STAGE1_SEQ_LEN,
    },
    "stage1_m720": {
        "image_h": STAGE1_M720_IMAGE_H,
        "image_w": STAGE1_M720_IMAGE_W,
        "raw_grid_h": STAGE1_M720_RAW_GRID_H,
        "raw_grid_w": STAGE1_M720_RAW_GRID_W,
        "raw_patches": STAGE1_M720_RAW_PATCHES,
        "grid_h": STAGE1_M720_GRID_H,
        "grid_w": STAGE1_M720_GRID_W,
        "num_patches": STAGE1_M720_NUM_PATCHES,
        "max_text_tokens": STAGE1_M720_MAX_TEXT_TOKENS,
        "seq_len": STAGE1_M720_SEQ_LEN,
    },
    "stage1_m1008": {
        "image_h": STAGE1_M1008_IMAGE_H,
        "image_w": STAGE1_M1008_IMAGE_W,
        "raw_grid_h": STAGE1_M1008_RAW_GRID_H,
        "raw_grid_w": STAGE1_M1008_RAW_GRID_W,
        "raw_patches": STAGE1_M1008_RAW_PATCHES,
        "grid_h": STAGE1_M1008_GRID_H,
        "grid_w": STAGE1_M1008_GRID_W,
        "num_patches": STAGE1_M1008_NUM_PATCHES,
        "max_text_tokens": STAGE1_M1008_MAX_TEXT_TOKENS,
        "seq_len": STAGE1_M1008_SEQ_LEN,
    },
    "stage2": {
        "image_h": STAGE2_IMAGE_H,
        "image_w": STAGE2_IMAGE_W,
        "raw_grid_h": STAGE2_RAW_GRID_H,
        "raw_grid_w": STAGE2_RAW_GRID_W,
        "raw_patches": STAGE2_RAW_PATCHES,
        "grid_h": STAGE2_GRID_H,
        "grid_w": STAGE2_GRID_W,
        "num_patches": STAGE2_NUM_PATCHES,
        "max_text_tokens": STAGE2_MAX_TEXT_TOKENS,
        "seq_len": STAGE2_SEQ_LEN,
    },
}


SYNTHETIC_SOURCE_NAMES: frozenset[str] = frozenset({
    "pro_ui_synth_track_c",
    "pro_ui_synth",
    "synth_track_c",
    "pro_ui_wds_synth",
})


def is_synthetic_source_name(source_name: str | None) -> bool:
    """Return True for synthetic UI sources (e.g. pro_ui_synth_track_c / extra_wds synth tags)."""
    s = str(source_name or "").strip().lower()
    if not s:
        return False
    return (s in SYNTHETIC_SOURCE_NAMES) or ("synth" in s)



@dataclass
class NormalizedGroundingSample:
    """Unified Stage A grounding sample using 0-1000 normalized coordinates."""

    instruction: str
    bbox_norm1000: list[float]  # [x0, y0, x1, y1] in [0, 1000]
    point_norm1000: list[float]  # [cx, cy] in [0, 1000]
    orig_size: list[int]  # [width, height]
    source_name: str
    image: Image.Image | None = None
    image_path: str | None = None
    filename: str = ""
    url: str = ""
    raw_source_tag: str = ""
    ui_type: str = ""
    application: str = ""
    platform: str = ""
    is_point_only: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


def _clamp(val: float, lo: float, hi: float) -> float:
    fv = float(val)
    if math.isnan(fv):
        return fv
    return max(lo, min(hi, fv))


def _clamp_bbox_norm1000(x0: float, y0: float, x1: float, y1: float) -> list[float]:
    cx0 = _clamp(min(x0, x1), 0.0, 1000.0)
    cy0 = _clamp(min(y0, y1), 0.0, 1000.0)
    cx1 = _clamp(max(x0, x1), cx0, 1000.0)
    cy1 = _clamp(max(y0, y1), cy0, 1000.0)
    return [cx0, cy0, cx1, cy1]


def _make_sample(
    instruction: str,
    bbox_norm1000: list[float],
    orig_w: int,
    orig_h: int,
    source_name: str,
    image: Image.Image | None = None,
    image_path: str | None = None,
    filename: str = "",
    url: str = "",
    raw_source_tag: str = "",
    ui_type: str = "",
    application: str = "",
    platform: str = "",
    is_point_only: bool = False,
    extra: dict[str, Any] | None = None,
) -> NormalizedGroundingSample | None:
    instr = (instruction or "").strip()
    if not instr or orig_w <= 0 or orig_h <= 0:
        return None
    if not isinstance(bbox_norm1000, (list, tuple)) or len(bbox_norm1000) != 4:
        return None
    try:
        raw_bx = [float(v) for v in bbox_norm1000]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in raw_bx):
        return None
    bx = _clamp_bbox_norm1000(*raw_bx)
    if not all(math.isfinite(v) for v in bx):
        return None
    cx = 0.5 * (bx[0] + bx[2])
    cy = 0.5 * (bx[1] + bx[3])
    return NormalizedGroundingSample(
        instruction=instr,
        bbox_norm1000=bx,
        point_norm1000=[cx, cy],
        orig_size=[int(orig_w), int(orig_h)],
        source_name=source_name,
        image=image,
        image_path=image_path,
        filename=filename or "",
        url=url or "",
        raw_source_tag=raw_source_tag or "",
        ui_type=ui_type or "",
        application=application or "",
        platform=platform or "",
        is_point_only=is_point_only,
        extra=extra or {},
    )


def _infer_image_wh(img: Any, fallback_wh: list[int] | tuple[int, int] | None = None) -> tuple[int, int]:
    if isinstance(img, Image.Image):
        return int(img.width), int(img.height)
    if isinstance(fallback_wh, (list, tuple)) and len(fallback_wh) == 2:
        raw_w, raw_h = fallback_wh[0], fallback_wh[1]
        if isinstance(raw_w, bool) or isinstance(raw_h, bool):
            return 0, 0
        try:
            fw, fh = float(raw_w), float(raw_h)
        except (TypeError, ValueError):
            return 0, 0
        if not (math.isfinite(fw) and math.isfinite(fh)) or fw <= 0.0 or fh <= 0.0:
            return 0, 0
        return int(fw), int(fh)
    return 0, 0


def _decode_bytes_image(raw: Any) -> Image.Image | None:
    if isinstance(raw, Image.Image):
        try:
            return raw.convert("RGB")
        except Exception:
            return None
    if isinstance(raw, (bytes, bytearray)):
        try:
            with Image.open(io.BytesIO(raw)) as im:
                return im.convert("RGB")
        except Exception:
            return None
    return None


def _is_blocked_source_tag(tag: str) -> bool:
    low = (tag or "").strip().lower()
    if not low:
        return False
    return any(sub in low for sub in BLOCKED_TRAIN_SOURCE_SUBSTRINGS)


