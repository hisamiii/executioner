"""Stage A coordinate, letterbox, mid-zoom, and fine-zoom geometry transforms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
import torch

from stage_a.data_types import *  # noqa: F401,F403
from stage_a.data_types import _clamp, _clamp_bbox_norm1000, _decode_bytes_image, _infer_image_wh, _is_blocked_source_tag, _make_sample  # noqa: F401

def is_stage1_preset(stage: str) -> bool:
    """Return True if `stage` is any coarse Stage-1 preset (stage1, stage1_m720, stage1_m1008)."""
    return str(stage) in STAGE1_PRESET_NAMES


def infer_stage1_preset_from_head_config(head_cfg: dict[str, Any] | None) -> str:
    """Infer Stage-1 preset cleanly from persisted head_config.json fields (backward-compatible)."""
    if not isinstance(head_cfg, dict) or not head_cfg:
        return "stage1"
    raw_preset = head_cfg.get("stage1_preset")
    if isinstance(raw_preset, str) and raw_preset in STAGE1_PRESET_NAMES:
        return raw_preset
    sh = head_cfg.get("stage1_h")
    sw = head_cfg.get("stage1_w")
    if sh is not None and sw is not None:
        try:
            sh_i, sw_i = int(sh), int(sw)
        except (TypeError, ValueError):
            sh_i, sw_i = 0, 0
        for preset in STAGE1_PRESET_NAMES:
            g = STAGE_A_V2_GEOMETRY[preset]
            if g["image_h"] == sh_i and g["image_w"] == sw_i:
                return preset
    npt = head_cfg.get("num_patches_total")
    if npt is not None:
        try:
            npt_i = int(npt)
        except (TypeError, ValueError):
            npt_i = 0
        for preset in STAGE1_PRESET_NAMES:
            if STAGE_A_V2_GEOMETRY[preset]["num_patches"] == npt_i:
                return preset
    return "stage1"


# =====================================================================


def align_text_len_to_128(num_image_tokens: int, min_text_tokens: int = 32, prefix_suffix_tokens: int = 3) -> tuple[int, int]:
    """Return (max_text_tokens, total_seq_len) with total_seq_len aligned to 128."""
    raw_total = int(prefix_suffix_tokens) + int(num_image_tokens) + int(min_text_tokens)
    aligned_total = ((raw_total + 127) // 128) * 128
    max_text_tokens = aligned_total - int(prefix_suffix_tokens) - int(num_image_tokens)
    return max_text_tokens, aligned_total


def get_stage_a_v2_geometry(stage: str, max_text_tokens: int | None = None) -> dict[str, int]:
    """Return exact static geometry dict for Stage A ('stage1', 'stage1_m720', 'stage1_m1008', 'stage2').

    When `max_text_tokens` is provided (e.g. #727 Spec E-1: T_q=32 or 45), decouples per-query
    text length from legacy single-query 128-alignment (141 -> 32/45) so shared_visual_prefix
    tree sequences shrink from S_tree=1575 to 1139 (k=4, T_q=32) or 1075/1267 (k=2/8, T_q=32).
    """
    if stage not in STAGE_A_V2_GEOMETRY:
        raise ValueError(f"unknown stage {stage!r}; expected one of {tuple(STAGE_A_V2_GEOMETRY)}")
    g = dict(STAGE_A_V2_GEOMETRY[stage])
    if max_text_tokens is not None:
        tq = max(8, int(max_text_tokens))
        prefix_len = 2 + int(g["num_patches"]) + 1
        g["max_text_tokens"] = tq
        g["seq_len"] = prefix_len + tq
    return g


@dataclass(frozen=True)
class LetterboxTransform:
    """Invertible aspect-preserving letterbox resize geometry."""

    orig_w: int
    orig_h: int
    target_w: int
    target_h: int
    scale_x: float
    scale_y: float
    resized_w: int
    resized_h: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int


def compute_letterbox_transform(
    orig_w: int,
    orig_h: int,
    target_h: int = STAGE1_IMAGE_H,
    target_w: int = STAGE1_IMAGE_W,
) -> LetterboxTransform:
    """Compute centered aspect-preserving letterbox mapping from (orig_w, orig_h) to (target_w, target_h)."""
    ow, oh = int(orig_w), int(orig_h)
    tw, th = int(target_w), int(target_h)
    if ow <= 0 or oh <= 0 or tw <= 0 or th <= 0:
        raise ValueError(f"invalid letterbox dimensions: orig=({ow},{oh}), target=({tw},{th})")
    scale = min(float(tw) / float(ow), float(th) / float(oh))
    resized_w = max(1, min(tw, int(round(float(ow) * scale))))
    resized_h = max(1, min(th, int(round(float(oh) * scale))))
    pad_left = (tw - resized_w) // 2
    pad_top = (th - resized_h) // 2
    pad_right = tw - resized_w - pad_left
    pad_bottom = th - resized_h - pad_top
    return LetterboxTransform(
        orig_w=ow,
        orig_h=oh,
        target_w=tw,
        target_h=th,
        scale_x=float(resized_w) / float(ow),
        scale_y=float(resized_h) / float(oh),
        resized_w=resized_w,
        resized_h=resized_h,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
    )


def letterbox_image(
    image: Image.Image,
    target_h: int = STAGE1_IMAGE_H,
    target_w: int = STAGE1_IMAGE_W,
    pad_color: tuple[int, int, int] = (128, 128, 128),
) -> tuple[Image.Image, LetterboxTransform]:
    """Aspect-preserving resize + symmetric letterbox pad to (target_w, target_h)."""
    rgb = image.convert("RGB")
    ow, oh = rgb.size
    tf = compute_letterbox_transform(ow, oh, target_h=target_h, target_w=target_w)
    if ow == tf.resized_w and oh == tf.resized_h:
        resized = rgb
    else:
        resized = rgb.resize((tf.resized_w, tf.resized_h), Image.Resampling.BICUBIC)
    if tf.resized_w == tf.target_w and tf.resized_h == tf.target_h:
        return resized, tf
    canvas = Image.new("RGB", (tf.target_w, tf.target_h), pad_color)
    canvas.paste(resized, (tf.pad_left, tf.pad_top))
    return canvas, tf


def letterbox_image_to_u8(
    image: Image.Image,
    target_h: int = STAGE1_IMAGE_H,
    target_w: int = STAGE1_IMAGE_W,
    pad_color: tuple[int, int, int] = (128, 128, 128),
) -> tuple[torch.Tensor, LetterboxTransform]:
    """Return [3, target_h, target_w] uint8 letterboxed tensor for fast H2D."""
    canvas, tf = letterbox_image(image, target_h=target_h, target_w=target_w, pad_color=pad_color)
    arr = np.asarray(canvas, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous(), tf


def letterbox_image_to_tensor(
    image: Image.Image | None,
    target_h: int = STAGE1_IMAGE_H,
    target_w: int = STAGE1_IMAGE_W,
    pad_color: tuple[int, int, int] = (128, 128, 128),
) -> tuple[torch.Tensor, LetterboxTransform]:
    """Return [-1, 1] float32 [3, target_h, target_w] letterboxed tensor."""
    if image is None:
        tf = compute_letterbox_transform(target_w, target_h, target_h=target_h, target_w=target_w)
        return torch.zeros((3, target_h, target_w), dtype=torch.float32), tf
    u8, tf = letterbox_image_to_u8(image, target_h=target_h, target_w=target_w, pad_color=pad_color)
    return u8.to(torch.float32) * (1.0 / 127.5) - 1.0, tf


def orig_px_to_letterbox_px(ox: float, oy: float, tf: LetterboxTransform) -> tuple[float, float]:
    return (float(ox) * tf.scale_x + float(tf.pad_left), float(oy) * tf.scale_y + float(tf.pad_top))


def letterbox_px_to_orig_px(
    lx: float,
    ly: float,
    tf: LetterboxTransform,
    clamp: bool = True,
) -> tuple[float, float]:
    ox = (float(lx) - float(tf.pad_left)) / tf.scale_x
    oy = (float(ly) - float(tf.pad_top)) / tf.scale_y
    if clamp:
        ox = _clamp(ox, 0.0, float(tf.orig_w))
        oy = _clamp(oy, 0.0, float(tf.orig_h))
    return (ox, oy)


def orig_norm1000_to_letterbox_norm1000(
    x_norm: float,
    y_norm: float,
    tf: LetterboxTransform,
) -> tuple[float, float]:
    ox = (float(x_norm) / 1000.0) * float(tf.orig_w)
    oy = (float(y_norm) / 1000.0) * float(tf.orig_h)
    lx, ly = orig_px_to_letterbox_px(ox, oy, tf)
    return ((lx / float(tf.target_w)) * 1000.0, (ly / float(tf.target_h)) * 1000.0)


def letterbox_norm1000_to_orig_norm1000(
    lx_norm: float,
    ly_norm: float,
    tf: LetterboxTransform,
    clamp: bool = True,
) -> tuple[float, float]:
    lx = (float(lx_norm) / 1000.0) * float(tf.target_w)
    ly = (float(ly_norm) / 1000.0) * float(tf.target_h)
    ox, oy = letterbox_px_to_orig_px(lx, ly, tf, clamp=clamp)
    ox_n = (ox / float(tf.orig_w)) * 1000.0
    oy_n = (oy / float(tf.orig_h)) * 1000.0
    if clamp:
        ox_n = _clamp(ox_n, 0.0, 1000.0)
        oy_n = _clamp(oy_n, 0.0, 1000.0)
    return (ox_n, oy_n)


def orig_bbox_norm1000_to_letterbox_norm1000(
    bbox_norm1000: Sequence[float],
    tf: LetterboxTransform,
) -> list[float]:
    x0, y0 = orig_norm1000_to_letterbox_norm1000(bbox_norm1000[0], bbox_norm1000[1], tf)
    x1, y1 = orig_norm1000_to_letterbox_norm1000(bbox_norm1000[2], bbox_norm1000[3], tf)
    return [x0, y0, x1, y1]


def letterbox_bbox_norm1000_to_orig_norm1000(
    lb_bbox_norm1000: Sequence[float],
    tf: LetterboxTransform,
    clamp: bool = True,
) -> list[float]:
    x0, y0 = letterbox_norm1000_to_orig_norm1000(lb_bbox_norm1000[0], lb_bbox_norm1000[1], tf, clamp=clamp)
    x1, y1 = letterbox_norm1000_to_orig_norm1000(lb_bbox_norm1000[2], lb_bbox_norm1000[3], tf, clamp=clamp)
    return [x0, y0, x1, y1]


@dataclass(frozen=True)
class ZoomCropTransform:
    """Exact invertible 1:1 native-pixel foveated zoom-crop geometry (zero resizing)."""

    orig_w: int
    orig_h: int
    crop_w: int
    crop_h: int
    left: int
    top: int
    right: int
    bottom: int
    src_x0: int
    src_y0: int
    src_x1: int
    src_y1: int
    dst_x0: int
    dst_y0: int


def compute_zoom_crop_transform(
    orig_w: int,
    orig_h: int,
    center_x_norm1000: float,
    center_y_norm1000: float,
    crop_h: int = STAGE2_IMAGE_H,
    crop_w: int = STAGE2_IMAGE_W,
    jitter_x_px: float = 0.0,
    jitter_y_px: float = 0.0,
    clamp_to_bounds: bool = True,
) -> ZoomCropTransform:
    """Compute native 1:1 crop box centered at (center_x, center_y) + optional pixel jitter.

    When orig >= crop, edge-clamps cleanly into [0, orig - crop] so zero border padding
    is wasted. When orig < crop, centers the image inside the crop canvas with padding.
    """
    ow, oh = int(orig_w), int(orig_h)
    cw, ch = int(crop_w), int(crop_h)
    if ow <= 0 or oh <= 0 or cw <= 0 or ch <= 0:
        raise ValueError(f"invalid zoom crop dimensions: orig=({ow},{oh}), crop=({cw},{ch})")

    cx_px = (float(center_x_norm1000) / 1000.0) * float(ow)
    cy_px = (float(center_y_norm1000) / 1000.0) * float(oh)
    left = int(round(cx_px - 0.5 * float(cw) + float(jitter_x_px)))
    top = int(round(cy_px - 0.5 * float(ch) + float(jitter_y_px)))

    if clamp_to_bounds:
        if ow >= cw:
            left = max(0, min(ow - cw, left))
        else:
            left = -((cw - ow) // 2)
        if oh >= ch:
            top = max(0, min(oh - ch, top))
        else:
            top = -((ch - oh) // 2)

    right = left + cw
    bottom = top + ch
    src_x0 = max(0, left)
    src_y0 = max(0, top)
    src_x1 = min(ow, right)
    src_y1 = min(oh, bottom)
    dst_x0 = src_x0 - left
    dst_y0 = src_y0 - top
    return ZoomCropTransform(
        orig_w=ow,
        orig_h=oh,
        crop_w=cw,
        crop_h=ch,
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        src_x0=src_x0,
        src_y0=src_y0,
        src_x1=src_x1,
        src_y1=src_y1,
        dst_x0=dst_x0,
        dst_y0=dst_y0,
    )


def extract_zoom_crop_pil(
    image: Image.Image,
    tf: ZoomCropTransform,
    pad_color: tuple[int, int, int] = (128, 128, 128),
) -> Image.Image:
    """Extract 1:1 native pixel crop from PIL image using ZoomCropTransform (zero resizing)."""
    rgb = image.convert("RGB")
    if tf.src_x0 == tf.left and tf.src_y0 == tf.top and (tf.src_x1 - tf.src_x0) == tf.crop_w and (tf.src_y1 - tf.src_y0) == tf.crop_h:
        return rgb.crop((tf.src_x0, tf.src_y0, tf.src_x1, tf.src_y1))
    canvas = Image.new("RGB", (tf.crop_w, tf.crop_h), pad_color)
    if tf.src_x1 > tf.src_x0 and tf.src_y1 > tf.src_y0:
        patch = rgb.crop((tf.src_x0, tf.src_y0, tf.src_x1, tf.src_y1))
        canvas.paste(patch, (tf.dst_x0, tf.dst_y0))
    return canvas


def extract_zoom_crop_u8(
    img_chw_u8: torch.Tensor,
    tf: ZoomCropTransform,
    pad_value: int = 128,
) -> torch.Tensor:
    """Extract 1:1 native pixel crop from [C, H, W] uint8 tensor."""
    c = int(img_chw_u8.size(0))
    out = torch.full((c, tf.crop_h, tf.crop_w), int(pad_value), dtype=img_chw_u8.dtype, device=img_chw_u8.device)
    if tf.src_x1 > tf.src_x0 and tf.src_y1 > tf.src_y0:
        h_copy = tf.src_y1 - tf.src_y0
        w_copy = tf.src_x1 - tf.src_x0
        out[:, tf.dst_y0 : tf.dst_y0 + h_copy, tf.dst_x0 : tf.dst_x0 + w_copy] = img_chw_u8[
            :, tf.src_y0 : tf.src_y1, tf.src_x0 : tf.src_x1
        ]
    return out


def extract_zoom_crop_tensor(
    img_chw: torch.Tensor,
    tf: ZoomCropTransform,
    pad_value: float = 0.0,
) -> torch.Tensor:
    """Extract 1:1 native pixel crop from [C, H, W] float tensor."""
    c = int(img_chw.size(0))
    out = img_chw.new_full((c, tf.crop_h, tf.crop_w), float(pad_value))
    if tf.src_x1 > tf.src_x0 and tf.src_y1 > tf.src_y0:
        h_copy = tf.src_y1 - tf.src_y0
        w_copy = tf.src_x1 - tf.src_x0
        out[:, tf.dst_y0 : tf.dst_y0 + h_copy, tf.dst_x0 : tf.dst_x0 + w_copy] = img_chw[
            :, tf.src_y0 : tf.src_y1, tf.src_x0 : tf.src_x1
        ]
    return out


def orig_px_to_zoom_px(ox: float, oy: float, tf: ZoomCropTransform) -> tuple[float, float]:
    return (float(ox) - float(tf.left), float(oy) - float(tf.top))


def zoom_px_to_orig_px(zx: float, zy: float, tf: ZoomCropTransform) -> tuple[float, float]:
    return (float(zx) + float(tf.left), float(zy) + float(tf.top))


def orig_norm1000_to_zoom_norm1000(
    x_norm: float,
    y_norm: float,
    tf: ZoomCropTransform,
    clamp: bool = True,
) -> tuple[float, float]:
    ox = (float(x_norm) / 1000.0) * float(tf.orig_w)
    oy = (float(y_norm) / 1000.0) * float(tf.orig_h)
    zx, zy = orig_px_to_zoom_px(ox, oy, tf)
    zx_n = (zx / float(tf.crop_w)) * 1000.0
    zy_n = (zy / float(tf.crop_h)) * 1000.0
    if clamp:
        zx_n = _clamp(zx_n, 0.0, 1000.0)
        zy_n = _clamp(zy_n, 0.0, 1000.0)
    return (zx_n, zy_n)


def zoom_norm1000_to_orig_norm1000(
    zx_norm: float,
    zy_norm: float,
    tf: ZoomCropTransform,
    clamp: bool = True,
) -> tuple[float, float]:
    zx = (float(zx_norm) / 1000.0) * float(tf.crop_w)
    zy = (float(zy_norm) / 1000.0) * float(tf.crop_h)
    ox, oy = zoom_px_to_orig_px(zx, zy, tf)
    ox_n = (ox / float(tf.orig_w)) * 1000.0
    oy_n = (oy / float(tf.orig_h)) * 1000.0
    if clamp:
        ox_n = _clamp(ox_n, 0.0, 1000.0)
        oy_n = _clamp(oy_n, 0.0, 1000.0)
    return (ox_n, oy_n)


def orig_bbox_norm1000_to_zoom_norm1000(
    bbox_norm1000: Sequence[float],
    tf: ZoomCropTransform,
    clamp: bool = True,
) -> tuple[list[float], bool]:
    x0_px = (float(bbox_norm1000[0]) / 1000.0) * float(tf.orig_w) - float(tf.left)
    y0_px = (float(bbox_norm1000[1]) / 1000.0) * float(tf.orig_h) - float(tf.top)
    x1_px = (float(bbox_norm1000[2]) / 1000.0) * float(tf.orig_w) - float(tf.left)
    y1_px = (float(bbox_norm1000[3]) / 1000.0) * float(tf.orig_h) - float(tf.top)
    was_clipped = (x0_px < 0.0) or (y0_px < 0.0) or (x1_px > float(tf.crop_w)) or (y1_px > float(tf.crop_h))
    if clamp:
        x0_px = _clamp(x0_px, 0.0, float(tf.crop_w))
        y0_px = _clamp(y0_px, 0.0, float(tf.crop_h))
        x1_px = _clamp(x1_px, 0.0, float(tf.crop_w))
        y1_px = _clamp(y1_px, 0.0, float(tf.crop_h))
    return [
        (x0_px / float(tf.crop_w)) * 1000.0,
        (y0_px / float(tf.crop_h)) * 1000.0,
        (x1_px / float(tf.crop_w)) * 1000.0,
        (y1_px / float(tf.crop_h)) * 1000.0,
    ], bool(was_clipped)


def zoom_bbox_norm1000_to_orig_norm1000(
    zoom_bbox_norm1000: Sequence[float],
    tf: ZoomCropTransform,
    clamp: bool = True,
) -> list[float]:
    x0, y0 = zoom_norm1000_to_orig_norm1000(zoom_bbox_norm1000[0], zoom_bbox_norm1000[1], tf, clamp=clamp)
    x1, y1 = zoom_norm1000_to_orig_norm1000(zoom_bbox_norm1000[2], zoom_bbox_norm1000[3], tf, clamp=clamp)
    return [x0, y0, x1, y1]


@dataclass(frozen=True)
class MidZoomTransform:
    """Invertible Mid-2x aspect-matched crop + letterbox transform for Stage A v3.

    Maps original image coordinates -> cropped window [crop_x0:crop_x1, crop_y0:crop_y1]
    (strictly clamped within [0, orig_w] x [0, orig_h]) -> letterboxed (target_w, target_h).
    """

    orig_w: int
    orig_h: int
    crop_x0: int
    crop_y0: int
    crop_x1: int
    crop_y1: int
    crop_w: int
    crop_h: int
    letterbox: LetterboxTransform


def should_use_three_stage(orig_w: int, orig_h: int, threshold_px: int = HIGH_RES_THREE_STAGE_MIN_DIM) -> bool:
    """Return True for high-resolution screens (>= 2000px max dim) that benefit from Mid-2x zoom."""
    return max(int(orig_w), int(orig_h)) >= int(threshold_px)


def compute_mid_zoom_transform(
    orig_w: int,
    orig_h: int,
    center_x_norm1000: float,
    center_y_norm1000: float,
    target_h: int = STAGE1_IMAGE_H,
    target_w: int = STAGE1_IMAGE_W,
    max_crop_w: int = MID_ZOOM_MAX_W,
    max_crop_h: int = MID_ZOOM_MAX_H,
    crop_w_override: int | None = None,
    crop_h_override: int | None = None,
    jitter_x_px: float = 0.0,
    jitter_y_px: float = 0.0,
) -> MidZoomTransform:
    """Compute clamped Mid-2x crop + letterbox transform centered at (center_x, center_y).

    On a 3840x2160 4K screen with default max_crop=(1792, 1024), this crops a 1792x1024
    aspect-matched window (zero letterbox waste on 512x896, ~2.1x zoom, ~8.6x larger
    capture area than a 416x512 1:1 patch).
    """
    ow, oh = int(orig_w), int(orig_h)
    tw, th = int(target_w), int(target_h)
    if ow <= 0 or oh <= 0 or tw <= 0 or th <= 0:
        raise ValueError(f"invalid mid zoom dimensions: orig=({ow},{oh}), target=({tw},{th})")

    cw = int(crop_w_override) if crop_w_override is not None else min(ow, int(max_crop_w))
    ch = int(crop_h_override) if crop_h_override is not None else min(oh, int(max_crop_h))
    cw = max(1, min(ow, cw))
    ch = max(1, min(oh, ch))

    cx_px = (float(center_x_norm1000) / 1000.0) * float(ow)
    cy_px = (float(center_y_norm1000) / 1000.0) * float(oh)
    x0 = int(round(cx_px - 0.5 * float(cw) + float(jitter_x_px)))
    y0 = int(round(cy_px - 0.5 * float(ch) + float(jitter_y_px)))
    x0 = max(0, min(ow - cw, x0))
    y0 = max(0, min(oh - ch, y0))
    x1 = x0 + cw
    y1 = y0 + ch
    lb = compute_letterbox_transform(cw, ch, target_h=th, target_w=tw)
    return MidZoomTransform(
        orig_w=ow,
        orig_h=oh,
        crop_x0=x0,
        crop_y0=y0,
        crop_x1=x1,
        crop_y1=y1,
        crop_w=cw,
        crop_h=ch,
        letterbox=lb,
    )


def extract_mid_zoom_pil(
    image: Image.Image,
    tf: MidZoomTransform,
    pad_color: tuple[int, int, int] = (128, 128, 128),
) -> Image.Image:
    """Crop Mid-2x window from PIL image and aspect-preserving letterbox to target size."""
    rgb = image.convert("RGB")
    cropped = rgb.crop((tf.crop_x0, tf.crop_y0, tf.crop_x1, tf.crop_y1))
    lb_img, _ = letterbox_image(
        cropped,
        target_h=tf.letterbox.target_h,
        target_w=tf.letterbox.target_w,
        pad_color=pad_color,
    )
    return lb_img


def extract_mid_zoom_u8(
    image: Image.Image,
    tf: MidZoomTransform,
    pad_color: tuple[int, int, int] = (128, 128, 128),
) -> torch.Tensor:
    """Return [3, target_h, target_w] uint8 tensor for a MidZoomTransform."""
    canvas = extract_mid_zoom_pil(image, tf, pad_color=pad_color)
    arr = np.asarray(canvas, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


def orig_norm1000_to_mid_zoom_norm1000(
    x_norm: float,
    y_norm: float,
    tf: MidZoomTransform,
    clamp: bool = False,
) -> tuple[float, float]:
    """Project original image [0, 1000] coords into Mid-2x letterboxed [0, 1000] coords."""
    ox = (float(x_norm) / 1000.0) * float(tf.orig_w)
    oy = (float(y_norm) / 1000.0) * float(tf.orig_h)
    cx = ox - float(tf.crop_x0)
    cy = oy - float(tf.crop_y0)
    lx, ly = orig_px_to_letterbox_px(cx, cy, tf.letterbox)
    mx = (lx / float(tf.letterbox.target_w)) * 1000.0
    my = (ly / float(tf.letterbox.target_h)) * 1000.0
    if clamp:
        mx = _clamp(mx, 0.0, 1000.0)
        my = _clamp(my, 0.0, 1000.0)
    return (mx, my)


def mid_zoom_norm1000_to_orig_norm1000(
    mx_norm: float,
    my_norm: float,
    tf: MidZoomTransform,
    clamp: bool = True,
) -> tuple[float, float]:
    """Unproject Mid-2x letterboxed [0, 1000] coords back to original image [0, 1000] coords."""
    lx = (float(mx_norm) / 1000.0) * float(tf.letterbox.target_w)
    ly = (float(my_norm) / 1000.0) * float(tf.letterbox.target_h)
    cx, cy = letterbox_px_to_orig_px(lx, ly, tf.letterbox, clamp=clamp)
    ox = cx + float(tf.crop_x0)
    oy = cy + float(tf.crop_y0)
    ox_n = (ox / float(tf.orig_w)) * 1000.0
    oy_n = (oy / float(tf.orig_h)) * 1000.0
    if clamp:
        ox_n = _clamp(ox_n, 0.0, 1000.0)
        oy_n = _clamp(oy_n, 0.0, 1000.0)
    return (ox_n, oy_n)


def orig_bbox_norm1000_to_mid_zoom_norm1000(
    bbox_norm1000: Sequence[float],
    tf: MidZoomTransform,
    clamp: bool = True,
) -> tuple[list[float], bool]:
    """Project original image bbox into Mid-2x letterboxed [0, 1000] coords."""
    cx0 = (float(bbox_norm1000[0]) / 1000.0) * float(tf.orig_w) - float(tf.crop_x0)
    cy0 = (float(bbox_norm1000[1]) / 1000.0) * float(tf.orig_h) - float(tf.crop_y0)
    cx1 = (float(bbox_norm1000[2]) / 1000.0) * float(tf.orig_w) - float(tf.crop_x0)
    cy1 = (float(bbox_norm1000[3]) / 1000.0) * float(tf.orig_h) - float(tf.crop_y0)
    was_clipped = (cx0 < 0.0) or (cy0 < 0.0) or (cx1 > float(tf.crop_w)) or (cy1 > float(tf.crop_h))
    if clamp:
        cx0 = _clamp(cx0, 0.0, float(tf.crop_w))
        cy0 = _clamp(cy0, 0.0, float(tf.crop_h))
        cx1 = _clamp(cx1, 0.0, float(tf.crop_w))
        cy1 = _clamp(cy1, 0.0, float(tf.crop_h))
    lx0, ly0 = orig_px_to_letterbox_px(cx0, cy0, tf.letterbox)
    lx1, ly1 = orig_px_to_letterbox_px(cx1, cy1, tf.letterbox)
    return [
        (lx0 / float(tf.letterbox.target_w)) * 1000.0,
        (ly0 / float(tf.letterbox.target_h)) * 1000.0,
        (lx1 / float(tf.letterbox.target_w)) * 1000.0,
        (ly1 / float(tf.letterbox.target_h)) * 1000.0,
    ], bool(was_clipped)


def mid_zoom_bbox_norm1000_to_orig_norm1000(
    mid_bbox_norm1000: Sequence[float],
    tf: MidZoomTransform,
    clamp: bool = True,
) -> list[float]:
    """Unproject Mid-2x letterboxed bbox back to original image [0, 1000] coords."""
    x0, y0 = mid_zoom_norm1000_to_orig_norm1000(mid_bbox_norm1000[0], mid_bbox_norm1000[1], tf, clamp=clamp)
    x1, y1 = mid_zoom_norm1000_to_orig_norm1000(mid_bbox_norm1000[2], mid_bbox_norm1000[3], tf, clamp=clamp)
    return [x0, y0, x1, y1]


