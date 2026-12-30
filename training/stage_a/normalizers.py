"""Per-dataset normalizers for Stage A grounding sources and eval benchmarks."""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any, Sequence

from PIL import Image

from stage_a.data_types import *  # noqa: F401,F403
from stage_a.data_types import _clamp, _clamp_bbox_norm1000, _decode_bytes_image, _infer_image_wh, _is_blocked_source_tag, _make_sample  # noqa: F401
from stage_a.leakage import (
    ZeroLeakageIndex,
    _canonical_rgb_sha256_bytes,
    assert_clean_dataset_split,
    compute_image_sha256,
)

_UGROUND_DESC_RE = re.compile(r"Description:\s*(.*?)(?:\n\s*Answer:|$)", re.DOTALL)
_UGROUND_PT_RE = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")

def normalize_waveui_row(row: dict[str, Any], allow_blocked_source: bool = False) -> NormalizedGroundingSample | None:
    """Normalize a row from agentsea/wave-ui (pixel [x0, y0, x1, y1], resolution=[W, H]).

    NOTE: agentsea/wave-ui contains 'screenspot' and 'mind2web_test_*' rows!
    Those are dropped by default unless allow_blocked_source=True.
    """
    src_tag = str(row.get("source") or "")
    if not allow_blocked_source and _is_blocked_source_tag(src_tag):
        return None
    bbox = row.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    raw_img = row.get("image")
    img = _decode_bytes_image(raw_img)
    if isinstance(raw_img, (bytes, bytearray)) and img is None:
        return None
    w, h = _infer_image_wh(img, row.get("resolution"))
    if w <= 0 or h <= 0:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    # Audit #2 P2-1: reject non-finite, inverted, or completely off-screen bboxes before clamping.
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    if x1 <= 0.0 or y1 <= 0.0 or x0 >= float(w) or y0 >= float(h):
        return None
    bn = [(x0 / w) * 1000.0, (y0 / h) * 1000.0, (x1 / w) * 1000.0, (y1 / h) * 1000.0]
    instr = str(row.get("instruction") or row.get("description") or row.get("name") or "").strip()
    if not instr or instr.lower() in ("none", "null"):
        instr = str(row.get("name") or row.get("OCR") or "").strip()
    return _make_sample(
        instruction=instr,
        bbox_norm1000=bn,
        orig_w=w,
        orig_h=h,
        source_name="waveui",
        image=img,
        raw_source_tag=src_tag,
        ui_type=str(row.get("type") or ""),
        platform=str(row.get("platform") or ""),
    )


def infer_osatlas_desktop_domain(ann_path_or_name: str) -> str:
    """Infer OS-Atlas desktop platform ('linux', 'macos', 'windows', or 'desktop') from filename."""
    low = Path(str(ann_path_or_name or "")).name.lower()
    if "linux" in low or "ubuntu" in low:
        return "linux"
    if "macos" in low or "mac_" in low or "osx" in low or "darwin" in low:
        return "macos"
    if "windows" in low or "win_" in low or "win10" in low or "win11" in low:
        return "windows"
    return "desktop"


def normalize_osatlas_element(
    img_filename: str,
    element: dict[str, Any],
    orig_size: list[int] | tuple[int, int] = (1280, 720),
    image: Image.Image | None = None,
    domain: str = "desktop",
) -> NormalizedGroundingSample | None:
    """Normalize one element from OS-Copilot/OS-Atlas-data (bbox normalized [0, 1] x0,y0,x1,y1)."""
    if _is_blocked_source_tag(str(img_filename or "")):
        return None
    bbox = element.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    w, h = _infer_image_wh(image, orig_size)
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    # P2.11 fix: guard against out-of-range / pixel coordinates mislabeled as [0, 1] ratios!
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    if max(x0, y0, x1, y1) > 1.05 or min(x0, y0, x1, y1) < -0.05:
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    # OS-Atlas stores [0, 1] ratios; scale directly to 0-1000
    bn = [x0 * 1000.0, y0 * 1000.0, x1 * 1000.0, y1 * 1000.0]
    return _make_sample(
        instruction=str(element.get("instruction") or ""),
        bbox_norm1000=bn,
        orig_w=w,
        orig_h=h,
        source_name=f"osatlas_{domain}",
        image=image,
        filename=str(img_filename or ""),
        ui_type=str(element.get("data_type") or ""),
        platform=domain,
    )


def normalize_showui_desktop_row(row: dict[str, Any]) -> NormalizedGroundingSample | None:
    """Normalize one row from showlab/ShowUI-desktop (normalized [0, 1] bbox, PIL/bytes image)."""
    img_url = str(row.get("image_url") or row.get("img_url") or "").strip()
    if _is_blocked_source_tag(img_url):
        return None
    bbox = row.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    raw_img = row.get("image")
    img = _decode_bytes_image(raw_img)
    if isinstance(raw_img, (bytes, bytearray)) and img is None:
        return None
    fallback_wh = row.get("img_size")
    w, h = _infer_image_wh(img, fallback_wh if isinstance(fallback_wh, (list, tuple)) else None)
    if w <= 0 or h <= 0:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    if max(x0, y0, x1, y1) > 1.05 or min(x0, y0, x1, y1) < -0.05:
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    bn = [x0 * 1000.0, y0 * 1000.0, x1 * 1000.0, y1 * 1000.0]
    instr = str(row.get("instruction") or "").strip()
    pt_raw = row.get("point")
    # Infer coarse OS platform from ShowUI folder prefix when available
    low_url = img_url.lower()
    if "linux" in low_url:
        plat = "linux"
    elif "windows" in low_url:
        plat = "windows"
    elif any(k in low_url for k in ("finder", "ibooks", "system_preferences", "macos", "preview")):
        plat = "macos"
    else:
        plat = "desktop"
    sample = _make_sample(
        instruction=instr,
        bbox_norm1000=bn,
        orig_w=w,
        orig_h=h,
        source_name="showui_desktop",
        image=img,
        filename=img_url,
        url=img_url,
        raw_source_tag=str(row.get("type") or ""),
        ui_type=str(row.get("type") or ""),
        platform=plat,
    )
    if sample is not None and isinstance(pt_raw, (list, tuple)) and len(pt_raw) == 2:
        try:
            rx, ry = float(pt_raw[0]), float(pt_raw[1])
        except (TypeError, ValueError):
            rx, ry = float("nan"), float("nan")
        if math.isfinite(rx) and math.isfinite(ry):
            px = _clamp(rx * 1000.0, sample.bbox_norm1000[0], sample.bbox_norm1000[2])
            py = _clamp(ry * 1000.0, sample.bbox_norm1000[1], sample.bbox_norm1000[3])
            sample.point_norm1000 = [px, py]
    return sample


def parse_uground_conversations(conversations: str | list[dict[str, Any]]) -> tuple[str, tuple[float, float]] | None:
    """Extract (description, (x_px, y_px)) from sheryc/UGround-V1-Data-Coordinate."""
    if isinstance(conversations, str):
        try:
            convs = json.loads(conversations)
        except json.JSONDecodeError:
            try:
                convs = ast.literal_eval(conversations)
            except (ValueError, SyntaxError):
                return None
    else:
        convs = conversations
    if not isinstance(convs, list) or len(convs) < 2:
        return None
    if not isinstance(convs[0], dict) or not isinstance(convs[1], dict):
        return None
    human_val = str(convs[0].get("value") or "")
    gpt_val = str(convs[1].get("value") or "")
    m_desc = _UGROUND_DESC_RE.search(human_val)
    desc = m_desc.group(1).strip() if m_desc else human_val.replace("<image>", "").strip()
    m_pt = _UGROUND_PT_RE.search(gpt_val)
    if not m_pt or not desc:
        return None
    return desc, (float(m_pt.group(1)), float(m_pt.group(2)))


def normalize_uground_row(row: dict[str, Any]) -> NormalizedGroundingSample | None:
    """Normalize a row from sheryc/UGround-V1-Data-Coordinate (pixel (x, y) point!)."""
    parsed = parse_uground_conversations(row.get("conversations", ""))
    if parsed is None:
        return None
    desc, (px, py) = parsed
    raw_w = row.get("width")
    raw_h = row.get("height")
    if isinstance(raw_w, bool) or isinstance(raw_h, bool):
        return None
    try:
        w = int(raw_w or 0)
        h = int(raw_h or 0)
    except (TypeError, ValueError):
        return None
    raw_img = row.get("image")
    img = _decode_bytes_image(raw_img)
    if isinstance(raw_img, (bytes, bytearray)) and img is None:
        return None
    if (w <= 0 or h <= 0) and img is not None:
        w, h = img.width, img.height
    if w <= 0 or h <= 0:
        return None
    # Audit #2 P2-1: reject non-finite or out-of-bounds UGround points instead of clamping to corners.
    if not (math.isfinite(px) and math.isfinite(py)):
        return None
    if px < 0.0 or py < 0.0 or px > float(w) or py > float(h):
        return None
    nx = _clamp((px / w) * 1000.0, 0.0, 1000.0)
    ny = _clamp((py / h) * 1000.0, 0.0, 1000.0)
    return _make_sample(
        instruction=desc,
        bbox_norm1000=[nx, ny, nx, ny],
        orig_w=w,
        orig_h=h,
        source_name="uground",
        image=img,
        is_point_only=True,
    )


def viewport_crop_tall_image(
    image: Image.Image,
    bbox_norm1000: list[float],
    max_aspect: float = 2.0,
    target_aspect: float = STATIC_IMAGE_W / STATIC_IMAGE_H,
    seed: int | None = None,
) -> tuple[Image.Image, list[float], list[int]]:
    """Crop extreme-aspect screenshots (e.g. Mind2Web 1280x5429) around the target bbox.

    Preserves natural UI aspect ratio instead of crushing 4:1+ pages into 512x416.
    Returns (cropped_image, remapped_bbox_norm1000, [crop_w, crop_h]).
    """
    w, h = int(image.width), int(image.height)
    if w <= 0 or h <= 0:
        return image, list(bbox_norm1000), [w, h]
    aspect_hw = h / float(w)
    aspect_wh = w / float(h)
    if aspect_hw <= max_aspect and aspect_wh <= max_aspect:
        return image, list(bbox_norm1000), [w, h]

    rng = np.random.default_rng(seed)
    tx0 = (bbox_norm1000[0] / 1000.0) * w
    ty0 = (bbox_norm1000[1] / 1000.0) * h
    tx1 = (bbox_norm1000[2] / 1000.0) * w
    ty1 = (bbox_norm1000[3] / 1000.0) * h

    if aspect_hw > max_aspect:
        # Tall page: keep full width, crop vertical viewport window of height ~ w / target_aspect
        win_w = w
        min_win_h = max(int(math.ceil(ty1 - ty0)) + 32, int(round(w / target_aspect)))
        win_h = min(h, max(min_win_h, 1))
        lo_y = max(0, int(math.ceil(ty1)) - win_h)
        hi_y = min(h - win_h, int(math.floor(ty0)))
        if hi_y < lo_y:
            # Target taller than ideal window: center on target within bounds
            y0 = max(0, min(h - win_h, int(round(0.5 * (ty0 + ty1) - 0.5 * win_h))))
        elif hi_y == lo_y:
            y0 = lo_y
        else:
            y0 = int(rng.integers(lo_y, hi_y + 1)) if seed is not None else int(round(0.5 * (lo_y + hi_y)))
        x0 = 0
    else:
        # Ultra-wide page: keep full height, crop horizontal viewport window
        win_h = h
        min_win_w = max(int(math.ceil(tx1 - tx0)) + 32, int(round(h * target_aspect)))
        win_w = min(w, max(min_win_w, 1))
        lo_x = max(0, int(math.ceil(tx1)) - win_w)
        hi_x = min(w - win_w, int(math.floor(tx0)))
        if hi_x < lo_x:
            x0 = max(0, min(w - win_w, int(round(0.5 * (tx0 + tx1) - 0.5 * win_w))))
        elif hi_x == lo_x:
            x0 = lo_x
        else:
            x0 = int(rng.integers(lo_x, hi_x + 1)) if seed is not None else int(round(0.5 * (lo_x + hi_x)))
        y0 = 0

    cropped = image.crop((x0, y0, x0 + win_w, y0 + win_h))
    nx0 = ((tx0 - x0) / win_w) * 1000.0
    ny0 = ((ty0 - y0) / win_h) * 1000.0
    nx1 = ((tx1 - x0) / win_w) * 1000.0
    ny1 = ((ty1 - y0) / win_h) * 1000.0
    return cropped, _clamp_bbox_norm1000(nx0, ny0, nx1, ny1), [win_w, win_h]


def normalize_mind2web_row(
    row: dict[str, Any],
    crop_tall_viewport: bool = True,
    pre_crop_leakage_idx: "ZeroLeakageIndex | None" = None,
) -> NormalizedGroundingSample | None:
    """Normalize a row from osunlp/Multimodal-Mind2Web.

    bounding_box_rect inside pos_candidates[0].attributes is pixel "x,y,w,h".
    When crop_tall_viewport=True, tall full-page screenshots (h/w > 2.0) are cropped
    to a viewport window containing the target bbox with remapped 0-1000 coordinates.
    """
    pos = row.get("pos_candidates")
    if not isinstance(pos, list) or not pos:
        return None
    try:
        cand = json.loads(pos[0]) if isinstance(pos[0], str) else pos[0]
        attrs = json.loads(cand.get("attributes", "{}")) if isinstance(cand.get("attributes"), str) else (cand.get("attributes") or {})
        rect_raw = attrs.get("bounding_box_rect", "")
        parts = [float(p.strip()) for p in str(rect_raw).split(",") if p.strip()]
        if len(parts) != 4:
            return None
        x, y, bw, bh = parts
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if bw <= 0 or bh <= 0:
        return None
    raw_img = row.get("screenshot")
    img = _decode_bytes_image(raw_img)
    if isinstance(raw_img, (bytes, bytearray)) and img is None:
        return None
    w, h = _infer_image_wh(img)
    if w <= 0 or h <= 0:
        return None
    bn = [
        (x / w) * 1000.0,
        (y / h) * 1000.0,
        ((x + bw) / w) * 1000.0,
        ((y + bh) / h) * 1000.0,
    ]
    if img is not None and pre_crop_leakage_idx is not None:
        # Always check leakage on the RAW uncropped screenshot BEFORE viewport cropping.
        pre_leaked, _ = pre_crop_leakage_idx.check_sample(
            image=img,
            filename=str(row.get("action_uid") or ""),
            url=str(row.get("website") or ""),
        )
        if pre_leaked:
            return None
    if crop_tall_viewport and img is not None:
        uid = str(row.get("action_uid") or "")
        seed = int(hashlib.blake2b(uid.encode("utf-8"), digest_size=4).hexdigest(), 16) if uid else None
        img, bn, (w, h) = viewport_crop_tall_image(img, bn, seed=seed)
    task = str(row.get("confirmed_task") or "").strip()
    act = str(row.get("target_action_reprs") or "").strip()
    instr = f"{task} | target: {act}" if (task and act) else (task or act)
    return _make_sample(
        instruction=instr,
        bbox_norm1000=bn,
        orig_w=w,
        orig_h=h,
        source_name="mind2web",
        image=img,
        filename=str(row.get("action_uid") or ""),
        url=str(row.get("website") or ""),
        ui_type=str(cand.get("tag") or ""),
        platform="web",
    )


def normalize_screenspot_v2_row(row: dict[str, Any], variant: str = "hongxinli") -> NormalizedGroundingSample | None:
    """Normalize a row from ScreenSpot-v2 (EVAL ONLY).

    - variant="hongxinli" (HongxinLi/ScreenSpot_v2): bbox is normalized [x0, y0, x1, y1] in [0, 1].
    - variant="lmms_lab"  (lmms-lab/ScreenSpot-v2):  bbox is pixel [x, y, w, h].
    """
    bbox = row.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    raw_img = row.get("image")
    img = _decode_bytes_image(raw_img)
    if isinstance(raw_img, (bytes, bytearray)) and img is None:
        return None
    raw_img_size = row.get("img_size")
    w, h = _infer_image_wh(img, raw_img_size)
    if img is None and raw_img_size is not None and (w <= 0 or h <= 0):
        return None
    try:
        a, b, c, d = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (a, b, c, d)):
        return None
    if variant == "hongxinli":
        if c <= a or d <= b:
            return None
        if c <= 0.0 or d <= 0.0 or a >= 1.0 or b >= 1.0:
            return None
        bn = [a * 1000.0, b * 1000.0, c * 1000.0, d * 1000.0]
        if w <= 0 or h <= 0:
            w, h = 1000, 1000
    else:
        if w <= 0 or h <= 0:
            return None
        x0, y0, x1, y1 = a, b, a + c, b + d
        if x1 <= x0 or y1 <= y0:
            return None
        if x1 <= 0.0 or y1 <= 0.0 or x0 >= float(w) or y0 >= float(h):
            return None
        bn = [(x0 / w) * 1000.0, (y0 / h) * 1000.0, (x1 / w) * 1000.0, (y1 / h) * 1000.0]
    fname = str(row.get("file_name") or row.get("img_filename") or "")
    return _make_sample(
        instruction=str(row.get("instruction") or ""),
        bbox_norm1000=bn,
        orig_w=w,
        orig_h=h,
        source_name="screenspot_v2",
        image=img,
        filename=fname,
        raw_source_tag="screenspot_v2",
        ui_type=str(row.get("data_type") or ""),
        platform=str(row.get("data_source") or ""),
    )


def normalize_screenspot_pro_row(
    row: dict[str, Any],
    image: Image.Image | None = None,
    image_path: str | None = None,
) -> NormalizedGroundingSample | None:
    """Normalize a row from likaixin/ScreenSpot-Pro (EVAL ONLY, pixel [x0, y0, x1, y1])."""
    bbox = row.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    w, h = _infer_image_wh(image, row.get("img_size"))
    if w <= 0 or h <= 0:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    # Audit #2 P2-1: reject non-finite, inverted, or completely off-screen bboxes before clamping.
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    if x1 <= 0.0 or y1 <= 0.0 or x0 >= float(w) or y0 >= float(h):
        return None
    bn = [(x0 / w) * 1000.0, (y0 / h) * 1000.0, (x1 / w) * 1000.0, (y1 / h) * 1000.0]
    return _make_sample(
        instruction=str(row.get("instruction") or ""),
        bbox_norm1000=bn,
        orig_w=w,
        orig_h=h,
        source_name="screenspot_pro",
        image=image,
        image_path=image_path,
        filename=str(row.get("img_filename") or ""),
        raw_source_tag="screenspot_pro",
        ui_type=str(row.get("ui_type") or ""),
        application=str(row.get("application") or ""),
        platform=str(row.get("platform") or ""),
        extra={"id": row.get("id"), "group": row.get("group")},
    )


def strip_aria_ui_llm_fields(elem: dict[str, Any]) -> dict[str, Any]:
    """Keep strictly raw AT-SPI fields (normalized to lowercase keys) and strip all LLM fields."""
    if not isinstance(elem, dict):
        return {}
    clean: dict[str, Any] = {}
    for k, v in elem.items():
        kl = str(k).strip().lower()
        if kl in ARIA_UI_LLM_FIELDS:
            continue
        if kl in ARIA_UI_RAW_ATSPI_FIELDS:
            clean[kl] = v
    return clean


def normalize_aria_ui_desktop_element(
    img_filename: str,
    elem: dict[str, Any],
    orig_w: int,
    orig_h: int,
    image: Any | None = None,
    source_name: str = "aria_ui_desktop",
) -> NormalizedGroundingSample | None:
    """Normalize one raw AT-SPI element from Aria-UI fix / fix_batch_2 JSONs (LLM fields stripped)."""
    if _is_blocked_source_tag(source_name) or _is_blocked_source_tag(img_filename):
        return None
    if orig_w <= 0 or orig_h <= 0:
        return None
    clean = strip_aria_ui_llm_fields(elem)
    raw_name = str(clean.get("name") or "").strip()
    raw_text = str(clean.get("text") or "").strip().strip('"').strip()
    raw_desc = str(clean.get("description") or "").strip()
    inst = raw_name or raw_text or raw_desc
    if not inst:
        return None
    pos = clean.get("position (top-left x&y)")
    if pos is None:
        pos = clean.get("position")
    size = clean.get("size (w&h)")
    if size is None:
        size = clean.get("size")
    if not isinstance(pos, (list, tuple)) or len(pos) != 2:
        return None
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        return None
    try:
        x0, y0 = float(pos[0]), float(pos[1])
        bw, bh = float(size[0]), float(size[1])
    except (TypeError, ValueError):
        return None
    if bw <= 1.0 or bh <= 1.0:
        return None
    # P2.11 fix: filter completely off-screen AXTree elements before clamping to [0, 1000].
    x1, y1 = x0 + bw, y0 + bh
    if x1 <= 0.0 or y1 <= 0.0 or x0 >= float(orig_w) or y0 >= float(orig_h):
        return None
    cx0, cy0 = max(0.0, x0), max(0.0, y0)
    cx1, cy1 = min(float(orig_w), x1), min(float(orig_h), y1)
    if (cx1 - cx0) <= 1.0 or (cy1 - cy0) <= 1.0:
        return None
    bbox = [
        cx0 / float(orig_w) * 1000.0,
        cy0 / float(orig_h) * 1000.0,
        cx1 / float(orig_w) * 1000.0,
        cy1 / float(orig_h) * 1000.0,
    ]
    return _make_sample(
        instruction=inst,
        bbox_norm1000=bbox,
        orig_w=orig_w,
        orig_h=orig_h,
        source_name=source_name,
        image=image,
        filename=img_filename,
        raw_source_tag=source_name,
        ui_type=str(clean.get("tag") or ""),
        platform="linux",
        is_point_only=False,
    )


def _bbox_crop_rgb_std(image: Image.Image | None, bbox_norm1000: Sequence[float]) -> float:
    if image is None:
        return 999.0
    rgb = image.convert("RGB")
    w, h = rgb.size
    x0 = max(0, min(w - 1, int(math.floor(float(bbox_norm1000[0]) / 1000.0 * w))))
    y0 = max(0, min(h - 1, int(math.floor(float(bbox_norm1000[1]) / 1000.0 * h))))
    x1 = max(x0 + 1, min(w, int(math.ceil(float(bbox_norm1000[2]) / 1000.0 * w))))
    y1 = max(y0 + 1, min(h, int(math.ceil(float(bbox_norm1000[3]) / 1000.0 * h))))
    crop = np.asarray(rgb.crop((x0, y0, x1, y1)), dtype=np.float32)
    return float(crop.std())


def normalize_gui360_uia_element(
    img_filename: str,
    control: dict[str, Any],
    orig_w: int,
    orig_h: int,
    image: Any | None = None,
    source_name: str = "gui360",
    min_side_px: float = 4.0,
    max_area_frac: float = 0.35,
    min_crop_rgb_std: float = 0.0,
) -> NormalizedGroundingSample | None:
    """Normalize ONE deterministic Windows UIA control from vyokky/GUI-360 screen_parsing.

    Strictly uses deterministic UIA fields (`control_text` + `control_rect` + `control_type`)
    and ignores any LLM-generated `thought`, `reasoning`, `reflection`, or `instruction`.
    """
    if _is_blocked_source_tag(source_name) or _is_blocked_source_tag(img_filename):
        return None
    if orig_w <= 0 or orig_h <= 0 or not isinstance(control, dict):
        return None
    raw_label = str(
        control.get("control_text")
        or control.get("name")
        or control.get("title")
        or ""
    ).strip()
    if not raw_label:
        return None
    rect = control.get("control_rect")
    if rect is None:
        rect = control.get("bbox")
    try:
        if isinstance(rect, dict):
            x0 = float(rect.get("left", rect.get("x0", 0.0)))
            y0 = float(rect.get("top", rect.get("y0", 0.0)))
            if "right" in rect or "x1" in rect:
                x1 = float(rect.get("right", rect.get("x1", 0.0)))
                y1 = float(rect.get("bottom", rect.get("y1", 0.0)))
            else:
                x1 = x0 + float(rect.get("width", rect.get("w", 0.0)))
                y1 = y0 + float(rect.get("height", rect.get("h", 0.0)))
        elif isinstance(rect, (list, tuple)) and len(rect) == 4:
            x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        else:
            return None
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    # Detect normalized [0, 1] bboxes and scale to native pixels before min_side_px check.
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.01:
        x0, y0, x1, y1 = x0 * float(orig_w), y0 * float(orig_h), x1 * float(orig_w), y1 * float(orig_h)
    if x1 <= 0.0 or y1 <= 0.0 or x0 >= float(orig_w) or y0 >= float(orig_h):
        return None
    cx0, cy0 = max(0.0, x0), max(0.0, y0)
    cx1, cy1 = min(float(orig_w), x1), min(float(orig_h), y1)
    bw, bh = cx1 - cx0, cy1 - cy0
    if bw < float(min_side_px) or bh < float(min_side_px):
        return None
    area_frac = (bw * bh) / float(max(orig_w * orig_h, 1))
    if area_frac > float(max_area_frac):
        return None
    bbox = [
        cx0 / float(orig_w) * 1000.0,
        cy0 / float(orig_h) * 1000.0,
        cx1 / float(orig_w) * 1000.0,
        cy1 / float(orig_h) * 1000.0,
    ]
    if min_crop_rgb_std > 0.0 and image is not None:
        if _bbox_crop_rgb_std(image, bbox) < float(min_crop_rgb_std):
            return None
    return _make_sample(
        instruction=raw_label,
        bbox_norm1000=bbox,
        orig_w=orig_w,
        orig_h=orig_h,
        source_name=source_name,
        image=image,
        filename=img_filename,
        raw_source_tag=source_name,
        ui_type=str(control.get("control_type") or control.get("type") or ""),
        platform="windows",
        is_point_only=False,
    )


def normalize_omniact_train_entry(
    img_filename: str,
    entry: dict[str, Any],
    orig_w: int,
    orig_h: int,
    image: Any | None = None,
    source_name: str = "omniact_train",
    split_name: str = "train",
    min_side_px: float = 4.0,
    max_area_frac: float = 0.35,
) -> list[NormalizedGroundingSample]:
    """Normalize ONE Writer/omniact train.json entry (strictly train split ONLY; replaces ShowUI-desktop)."""
    split_l = str(split_name or "").strip().lower()
    if split_l not in ("train", "train.json"):
        raise ValueError(f"POLICY VIOLATION: Writer/omniact only allows train split, got {split_name!r}")
    if _is_blocked_source_tag(source_name) or _is_blocked_source_tag(img_filename):
        return []
    if orig_w <= 0 or orig_h <= 0 or not isinstance(entry, dict):
        return []
    out: list[NormalizedGroundingSample] = []
    # Support list OR dict-valued `elements`/`boxes` schemas and direct single-bbox schema.
    raw_elems = entry.get("elements")
    if raw_elems is None:
        raw_elems = entry.get("boxes")
    if isinstance(raw_elems, dict):
        elems: list[Any] = list(raw_elems.values())
    elif isinstance(raw_elems, (list, tuple)):
        elems = list(raw_elems)
    else:
        elems = []
    if not elems and entry.get("bbox") is not None and entry.get("instruction"):
        elems = [entry]
    for el in elems:
        if not isinstance(el, dict):
            continue
        if el.get("valid") in (0, False):
            continue
        inst = str(el.get("instruction") or el.get("label") or el.get("name") or el.get("text") or "").strip()
        if not inst:
            continue
        tl = el.get("top_left")
        br = el.get("bottom_right")
        from_tl_br = False
        if (
            isinstance(tl, (list, tuple))
            and len(tl) == 2
            and isinstance(br, (list, tuple))
            and len(br) == 2
        ):
            bx: Any = [tl[0], tl[1], br[0], br[1]]
            from_tl_br = True
        else:
            bx = el.get("bbox")
            if bx is None:
                bx = el.get("box")
        if not isinstance(bx, (list, tuple)) or len(bx) != 4:
            continue
        try:
            a, b, c, d = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (a, b, c, d)):
            continue
        # Detect format: normalized [0,1], pixel [x,y,w,h] (explicit bbox_format='xywh'), or pixel [x0,y0,x1,y1].
        if max(abs(a), abs(b), abs(c), abs(d)) <= 1.01 and not from_tl_br:
            x0, y0, x1, y1 = a * orig_w, b * orig_h, c * orig_w, d * orig_h
        elif el.get("bbox_format") == "xywh":
            x0, y0, x1, y1 = a, b, a + c, b + d
        else:
            x0, y0, x1, y1 = a, b, c, d
        if x1 <= x0 or y1 <= y0:
            continue
        if x1 <= 0.0 or y1 <= 0.0 or x0 >= float(orig_w) or y0 >= float(orig_h):
            continue
        cx0, cy0 = max(0.0, x0), max(0.0, y0)
        cx1, cy1 = min(float(orig_w), x1), min(float(orig_h), y1)
        bw, bh = cx1 - cx0, cy1 - cy0
        if bw < float(min_side_px) or bh < float(min_side_px):
            continue
        if (bw * bh) / float(max(orig_w * orig_h, 1)) > float(max_area_frac):
            continue
        bn = [
            cx0 / float(orig_w) * 1000.0,
            cy0 / float(orig_h) * 1000.0,
            cx1 / float(orig_w) * 1000.0,
            cy1 / float(orig_h) * 1000.0,
        ]
        s = _make_sample(
            instruction=inst,
            bbox_norm1000=bn,
            orig_w=orig_w,
            orig_h=orig_h,
            source_name=source_name,
            image=image,
            filename=img_filename,
            raw_source_tag=source_name,
            ui_type=str(el.get("type") or el.get("ui_type") or ""),
            platform=str(entry.get("platform") or "desktop"),
            is_point_only=False,
        )
        if s is not None:
            out.append(s)
    return out


def _parse_omniact_xy_norm1000(gpt_txt: str, orig_w: int, orig_h: int) -> tuple[float, float] | None:
    mx = re.search(r"x\s*=\s*(-?[0-9]*\.?[0-9]+)", gpt_txt)
    my = re.search(r"y\s*=\s*(-?[0-9]*\.?[0-9]+)", gpt_txt)
    if not mx or not my:
        return None
    try:
        px = float(mx.group(1))
        py = float(my.group(1))
    except ValueError:
        return None
    if not (math.isfinite(px) and math.isfinite(py)) or px < 0.0 or py < 0.0:
        return None
    # P2.11 scale guard: distinguish [0, 1] ratios, [0, orig_wh] pixels, and [0, 1000] norm coords.
    if px <= 1.0 and py <= 1.0:
        px *= 1000.0
        py *= 1000.0
    elif px <= float(orig_w) and py <= float(orig_h):
        px = px / float(orig_w) * 1000.0
        py = py / float(orig_h) * 1000.0
    elif px <= 1000.0 and py <= 1000.0:
        pass
    else:
        return None
    if not (0.0 <= px <= 1000.0 and 0.0 <= py <= 1000.0):
        return None
    return px, py


def normalize_aguvis_omniact_rows(
    row: dict[str, Any],
    orig_w: int,
    orig_h: int,
    image: Any | None = None,
    source_name: str = "aguvis_omniact",
) -> list[NormalizedGroundingSample]:
    """Normalize ALL valid (human, gpt) turn pairs from an OmniAct row."""
    img_ref = str(row.get("image") or row.get("img_filename") or "")
    if _is_blocked_source_tag(source_name) or _is_blocked_source_tag(img_ref):
        return []
    if orig_w <= 0 or orig_h <= 0:
        return []
    convs = row.get("conversations") or []
    half_w = min(20.0, 12.0 / float(max(orig_w, 1)) * 1000.0)
    half_h = min(20.0, 12.0 / float(max(orig_h, 1)) * 1000.0)
    out: list[NormalizedGroundingSample] = []
    pending_human = ""
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from") or "").lower()
        val = str(turn.get("value") or "")
        if role == "human":
            pending_human = val.replace("<image>", "").strip()
        elif role == "gpt" and pending_human:
            parsed = _parse_omniact_xy_norm1000(val.strip(), orig_w, orig_h)
            inst = pending_human
            pending_human = ""
            if parsed is None:
                continue
            px, py = parsed
            bbox = [px - half_w, py - half_h, px + half_w, py + half_h]
            s = _make_sample(
                instruction=inst,
                bbox_norm1000=bbox,
                orig_w=orig_w,
                orig_h=orig_h,
                source_name=source_name,
                image=image,
                filename=img_ref,
                raw_source_tag=source_name,
                is_point_only=True,
            )
            if s is not None:
                out.append(s)
    return out


def normalize_aguvis_omniact_row(
    row: dict[str, Any],
    orig_w: int,
    orig_h: int,
    image: Any | None = None,
    source_name: str = "aguvis_omniact",
) -> NormalizedGroundingSample | None:
    """Normalize first valid OmniAct turn from xlangai/aguvis-stage1 omniact_fix.json."""
    rows = normalize_aguvis_omniact_rows(row, orig_w, orig_h, image=image, source_name=source_name)
    return rows[0] if rows else None


_RE_SCREEN_RES = re.compile(r"screen'?s resolution is\s+(\d{2,5})x(\d{2,5})", re.IGNORECASE)
_RE_TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_jedi_rule_based_row(
    row: dict[str, Any],
    source_name: str,
    image_bytes: bytes | None = None,
    image_size: tuple[int, int] | None = None,
    leakage_idx: ZeroLeakageIndex | None = None,
) -> NormalizedGroundingSample | None:
    """Parse a clean rule-based xlangai/Jedi conversation row (doc/scroll/ethercalc/slide).

    Extracts pixel left_click coordinate + resolution from the system prompt, converts to
    [0, 1000] normalized space, marks `is_point_only=True` (since rule-based Jedi rows emit
    click coordinates without GT boxes), and enforces canonical RGB sha256 ZeroLeakageIndex.
    """
    src_l = str(source_name or "").strip().lower()
    if any(bad in src_l for bad in EXCLUDED_CLOSED_MODEL_SPLIT_SUBSTRINGS):
        raise ValueError(f"POLICY VIOLATION: closed-model Jedi source tag rejected: {source_name!r}")
    # Fail closed when image bytes are missing so canonical RGB sha256 + dHash leakage checks
    # can NEVER be bypassed.
    if image_bytes is None:
        return None
    convs = row.get("conversations") or []
    if not isinstance(convs, list) or len(convs) < 2:
        return None
    sys_txt = ""
    human_txt = ""
    gpt_txt = ""
    for msg in convs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("from", "")).lower()
        val = str(msg.get("value", ""))
        if role == "system" and not sys_txt:
            sys_txt = val
        elif role == "human" and not human_txt:
            human_txt = val
        elif role == "gpt" and not gpt_txt:
            gpt_txt = val
    if not human_txt or not gpt_txt:
        return None

    m_tc = _RE_TOOL_CALL.search(gpt_txt)
    if m_tc is None:
        return None
    try:
        payload = json.loads(m_tc.group(1))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    args = payload.get("arguments")
    if not isinstance(args, dict):
        return None
    if str(args.get("action", "")).lower() not in ("left_click", "click", "double_click", "right_click", "mouse_move"):
        return None
    coord = args.get("coordinate")
    if not isinstance(coord, (list, tuple)) or len(coord) != 2:
        return None
    try:
        px, py = float(coord[0]), float(coord[1])
    except Exception:
        return None

    # Determine resolution from actual canonical RGB image (required above for fail-closed leakage check).
    img_sha, ow, oh = _canonical_rgb_sha256_bytes(image_bytes)
    with Image.open(io.BytesIO(image_bytes)) as raw_im:
        pil_img = raw_im.convert("RGB")
    if image_size is not None and (ow <= 0 or oh <= 0):
        ow, oh = int(image_size[0]), int(image_size[1])
    m_res = _RE_SCREEN_RES.search(sys_txt)
    if m_res is not None:
        rw, rh = int(m_res.group(1)), int(m_res.group(2))
    else:
        rw, rh = ow, oh
    if rw <= 0 or rh <= 0:
        return None
    if ow <= 0 or oh <= 0:
        ow, oh = rw, rh
    # Verify prompt-resolution (e.g. Qwen2.5-VL 1288x728) vs actual image (1280x720) alignment.
    if px < 0.0 or py < 0.0 or px > float(rw) * 1.05 or py > float(rh) * 1.05:
        return None
    if ow > 0 and oh > 0 and m_res is not None:
        aspect_prompt = float(rw) / float(rh)
        aspect_actual = float(ow) / float(oh)
        if abs(aspect_prompt - aspect_actual) / max(aspect_actual, 1e-6) > 0.15:
            return None

    xn = max(0.0, min(1000.0, (px / float(rw)) * 1000.0))
    yn = max(0.0, min(1000.0, (py / float(rh)) * 1000.0))
    inst = human_txt.replace("<image>", "").strip()
    if inst.lower().startswith("instruction:"):
        inst = inst.split(":", 1)[1].strip()
    if not inst:
        return None

    img_name = str(row.get("image") or row.get("image_id") or "")
    if leakage_idx is not None:
        if pil_img is None or not img_sha:
            return None
        blocked, _ = leakage_idx.check_sample(image=pil_img, filename=img_name, raw_source_tag=src_l, sha256=img_sha)
        if blocked:
            return None

    return NormalizedGroundingSample(
        instruction=inst,
        bbox_norm1000=[xn, yn, xn, yn],
        point_norm1000=[xn, yn],
        orig_size=[ow, oh],
        source_name=src_l,
        platform="desktop",
        ui_type="component",
        image=pil_img,
        filename=img_name,
        is_point_only=True,
    )


def normalize_gui_actor_bbox_entry(
    entry: dict[str, Any],
    source_name: str = "gui_actor_uground_bbox",
    image_bytes: bytes | None = None,
    image_size: tuple[int, int] | None = None,
    leakage_idx: ZeroLeakageIndex | None = None,
) -> list[NormalizedGroundingSample]:
    """Normalize one cckevinn/GUI-Actor-Data JSON entry (fail-closed pending provenance proof).

    STRICT POLICY: `wave_ui_bbox.json` is strictly disallowed and `uground_bbox.json` is
    fail-closed until zero GPT-4o `Web-Direct` provenance is verified.
    """
    src_l = str(source_name or "").strip().lower()
    if "wave_ui_bbox" in src_l or "uground_bbox" in src_l or "gui_actor" in src_l:
        raise ValueError(
            f"POLICY VIOLATION: GUI-Actor bbox source {source_name!r} is disabled/fail-closed "
            f"(wave_ui_bbox.json disallowed; uground_bbox.json pending zero GPT-4o Web-Direct provenance proof)"
        )
    if image_bytes is None:
        return []
    convs = entry.get("conversations") or []
    img_name = str(entry.get("image") or "")
    if not isinstance(convs, list) or len(convs) < 2:
        return []

    ow, oh = (int(image_size[0]), int(image_size[1])) if image_size is not None else (0, 0)
    pil_img = None
    img_sha = None
    if image_bytes is not None:
        img_sha, ow, oh = _canonical_rgb_sha256_bytes(image_bytes)
        with Image.open(io.BytesIO(image_bytes)) as raw_im:
            pil_img = raw_im.convert("RGB")
    if leakage_idx is not None:
        blocked, _ = leakage_idx.check_sample(image=pil_img, filename=img_name, raw_source_tag=source_name, sha256=img_sha)
        if blocked:
            return []

    out: list[NormalizedGroundingSample] = []
    for i in range(0, len(convs) - 1, 2):
        hm = convs[i]
        gp = convs[i + 1]
        if str(hm.get("from", "")).lower() != "human" or str(gp.get("from", "")).lower() != "gpt":
            continue
        bx_gt = gp.get("bbox_gt")
        if not isinstance(bx_gt, (list, tuple)) or len(bx_gt) != 4:
            continue
        try:
            x0, y0, x1, y1 = [float(v) for v in bx_gt]
        except Exception:
            continue
        if not (x1 > x0 and y1 > y0):
            continue
        # Normalized [0, 1] -> [0, 1000]
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.01:
            x0, y0, x1, y1 = x0 * 1000.0, y0 * 1000.0, x1 * 1000.0, y1 * 1000.0
        elif ow > 0 and oh > 0:
            x0, x1 = x0 / float(ow) * 1000.0, x1 / float(ow) * 1000.0
            y0, y1 = y0 / float(oh) * 1000.0, y1 / float(oh) * 1000.0
        else:
            continue
        bx = _clamp_bbox_norm1000(x0, y0, x1, y1)
        if bx[2] <= bx[0] or bx[3] <= bx[1]:
            continue
        cx = 0.5 * (bx[0] + bx[2])
        cy = 0.5 * (bx[1] + bx[3])
        inst = str(hm.get("value", "")).replace("<image>", "").strip()
        if not inst:
            continue
        out.append(
            NormalizedGroundingSample(
                instruction=inst,
                bbox_norm1000=bx,
                point_norm1000=[cx, cy],
                orig_size=[max(ow, 1), max(oh, 1)],
                source_name=str(source_name),
                platform="web" if "uground" in str(source_name).lower() else "desktop",
                ui_type="unknown",
                image=pil_img,
                filename=img_name,
                is_point_only=False,
            )
        )
    return out


def download_gui_actor_uground_bbox_json(
    filename: str = "uground_bbox.json",
    cache_dir: Path | None = None,
    token: str | None = None,
) -> Path:
    """Authenticated HF hub download for GUI-Actor bbox JSON metadata (`uground_bbox.json` / `wave_ui_bbox.json`).

    Note: `Uground_images_split.*` in `cckevinn/GUI-Actor-Data` totals ~240 GiB; callers should
    pair this bbox JSON with extracted local images or a split ZIP reader.
    """
    from huggingface_hub import hf_hub_download  # type: ignore

    assert_clean_dataset_split(HF_REPOS["gui_actor_data"], filename)
    local_p = hf_hub_download(
        repo_id=HF_REPOS["gui_actor_data"],
        filename=filename,
        repo_type="dataset",
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        token=token,
    )
    return Path(local_p)


def iter_clean_jedi_rule_based_samples(
    jsonl_path: Path,
    split_repo_path: str,
    source_name: str,
    images_dir: Path | None = None,
    leakage_idx: ZeroLeakageIndex | None = None,
    max_rows: int | None = None,
) -> Iterator[NormalizedGroundingSample]:
    """Stream clean rule-based Jedi JSONL rows with fail-closed policy + ZeroLeakageIndex guards."""
    assert_clean_dataset_split(HF_REPOS["jedi"], split_repo_path)
    emitted = 0
    with Path(jsonl_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            img_bytes = None
            if images_dir is not None and row.get("image"):
                cand = images_dir / str(row["image"])
                if cand.is_file():
                    img_bytes = cand.read_bytes()
            samp = parse_jedi_rule_based_row(
                row,
                source_name=source_name,
                image_bytes=img_bytes,
                leakage_idx=leakage_idx,
            )
            if samp is None:
                continue
            yield samp
            emitted += 1
            if max_rows is not None and emitted >= int(max_rows):
                return


