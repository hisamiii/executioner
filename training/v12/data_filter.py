"""v12 Stage A UIA/AT-SPI data-curation, quality audit, and balanced mix pipeline.

Implements Pillar 1 of ``docs/V12_60PLUS_BLUEPRINT.md``:
  1. Bbox sanity filtering (finite, non-degenerate, not clipped/off-screen, min side,
     and Pro-UI oversized-box filtering).
  2. Caption hygiene (drops empty/null, raw programmatic UIA/AT-SPI widget identifiers
     such as ``SplitContainer1`` / ``btn_04`` / ``QWidget_12`` / UUIDs, and 1-char
     non-symbol noise while preserving valid UI labels, shortcuts, and icon symbols).
  3. Per-screenshot duplicate-coordinate conflicting-caption deduplication.
  4. Optional native-res teacher consistency filter (UI-Venus-1.5 / GTA1 recipe):
     drops noisy UIA/AT-SPI boxes where the teacher's native-res top-k predictions
     disagree by >200 px AND teacher in-box probability <0.02 AND visual edge/gradient
     variance fails to confirm a visible UI element.
  5. Clean-rate audit reporting and capped balanced sampling weights
     (``max_pack_weight_ratio <= 3.0``, upsampled macOS/Linux/Pro-UI, preventing
     v11's uncapped 9.8x raw UIA dominance).

All operations are pure Python/NumPy/PIL (CPU-only, deterministic) and accept either
``stage_a.data_types.NormalizedGroundingSample`` instances or plain dicts.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

__all__ = [
    "BLOCKED_SOURCE_SUBSTRINGS",
    "NOISY_UIA_SOURCES",
    "V12_TARGET_SOURCE_SHARES",
    "DataFilterConfig",
    "TeacherFilterSignal",
    "FilterAuditReport",
    "V12SamplingMixConfig",
    "is_blocked_source",
    "is_programmatic_or_ambiguous_caption",
    "compute_crop_edge_variance",
    "validate_bbox_norm1000",
    "filter_grounding_samples",
    "map_source_to_v12_bucket",
    "compute_v12_sampling_weights",
    "sample_balanced_v12_indices",
]

# Mirrors stage_a.data_types.BLOCKED_TRAIN_SOURCE_SUBSTRINGS + closed-model splits
# so this module works standalone without forcing heavy imports.
BLOCKED_SOURCE_SUBSTRINGS: tuple[str, ...] = (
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
    "scalecua",
)

# Raw accessibility-tree sources that require strict UIA/teacher filtering.
NOISY_UIA_SOURCES: frozenset[str] = frozenset({
    "gui360",
    "osatlas_windows",
    "os_atlas_windows",
    "aria_ui_desktop",
})

# Exact Blueprint Section 3.1 target shares for the balanced 650k v12 RAM cache.
V12_TARGET_SOURCE_SHARES: dict[str, float] = {
    "pro_ui_synth": 140_000 / 650_000,         # 21.54% Track C multi-window synth
    "pro_ui_real_linux": 35_000 / 650_000,     #  5.38% Track A/B real Linux + Blender bpy
    "osatlas_windows": 110_000 / 650_000,      # 16.92% teacher-cleaned Windows
    "gui360": 90_000 / 650_000,                # 13.85% teacher-cleaned high-entropy GUI-360
    "aria_ui_desktop": 85_000 / 650_000,       # 13.08% teacher-cleaned Aria-UI desktop
    "macos_linux_showui": 45_000 / 650_000,    #  6.92% macOS + Linux + ShowUI (macOS upsampled 2x)
    "jedi_waveui": 75_000 / 650_000,           # 11.54% clean rule-based Jedi / leak-filtered WaveUI
    "aguvis_uground": 70_000 / 650_000,        # 10.77% SFT text anchor (excluded from GRPO)
}

# Meaningful single-character UI symbols (valid click targets on toolbars/calculators).
_VALID_SINGLE_CHAR_SYMBOLS: frozenset[str] = frozenset({
    "+", "-", "*", "/", "=", "?", "!", "@", "#", "%", "&", "<", ">",
    "x", "X", "×", "÷", "−", "✓", "✗", "✕", "☰", "⚙", "🔍", "⌂",
})

_NULL_LIKE_CAPTIONS: frozenset[str] = frozenset({
    "", "none", "null", "nil", "nan", "n/a", "na", "undefined", "unknown",
    "unlabeled", "unnamed", "empty", "placeholder", "element", "widget",
    "control", "item", "button", "panel", "container", "group", "pane",
    "window", "view", "frame", "div", "span", "object",
})

# Programmatic widget / automation identifier patterns from WinForms, WPF, Qt, GTK, DOM.
_RE_UUID = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
# Hex IDs must start with 0x OR contain at least one digit (avoids dropping real English words like facade/decade/efface).
_RE_HEX_ID = re.compile(r"^(?:0x[0-9a-f]{4,}|(?=.*\d)(?=.*[a-f])[0-9a-f]{6,})$", re.IGNORECASE)
_RE_PROG_PREFIX_SNAKE = re.compile(
    r"^(?:btn|lbl|txt|chk|cmb|ddl|pnl|grp|tab|mnu|ctl|dlg|frm|wnd|ico|img|nav|div|el|elem|item|ctrl|ui|gtk|qt|qwidget|afx|mfc|hwnd|automationid|splitcontainer|toolstrip|menubar|toolbar|statusbar|scrollbar|treeview|listview)\d*[_\-.:][a-z0-9_\-.:]+$",
    re.IGNORECASE,
)
# Only match programmatic UI/Hungarian camelCase prefixes or PascalCase widget-suffix IDs
# (never real brand/app names like macOS, vsCode, pyCharm, PowerPoint2024, VisualStudio2022, SublimeText4).
_RE_PROG_CAMEL_DIGIT = re.compile(
    r"^(?:[A-Z][a-z]+)*(?:Button|Btn|Box|Panel|Pane|Strip|View|Grid|Bar|Tab|Menu|Item|Widget|Control|Container|Label|Field|Input|Frame|Dialog|Window|Node|Cell|Row|Col|Slot|Icon|Area|List|Tree|Scroll|Split)\d+$"
    r"|^(?:btn|lbl|txt|chk|cmb|ddl|pnl|panel|grp|tab|mnu|ctl|ctrl|dlg|frm|wnd|ico|img|nav|div|elem|item|widget|tool|menu|status|list|tree|grid|scroll|split)[A-Z][A-Za-z0-9]*\d*$"
)
_RE_GENERIC_INDEXED = re.compile(
    r"^(?:button|btn|panel|pane|group|container|control|widget|item|element|node|cell|row|col|column|label|text|image|icon|tab|menu|window|frame|box|bar|slot|field|input|area|region|section|splitcontainer|toolstrip|listview|treeview|qwidget)[_\-\s#]*\d+$",
    re.IGNORECASE,
)
_RE_PURE_DIGITS_LONG = re.compile(r"^\d{5,}$")
_RE_XPATH_OR_CSS = re.compile(r"^(?://|/\w+/|#[\w\-]+|\.[\w\-]+(?:\.[\w\-]+)+|[\w\-]+>[\w\-]+)")
_RE_FILE_PATH = re.compile(r"^(?:[A-Za-z]:\\|/usr/|/home/|/var/|/tmp/|/etc/|\\)")
_RE_PUNCT_ONLY = re.compile(r"^[\s_\-.,;:~`|\\]+$")
_RE_CAMEL_UI_CLASS = re.compile(
    r"^(?:SplitContainer|ToolStrip|MenuStrip|StatusStrip|PanelControl|GroupBox|ListView|TreeView|DataGridView|TabControl|ScrollBar|PushButton|ToolButton|QWidget|QPushButton|QToolButton|QFrame|GtkButton|GtkBox|GtkPaned|WinForms|HwndHost|Chrome_WidgetWin)[A-Za-z0-9_]*$"
)


@dataclass(frozen=True)
class TeacherFilterSignal:
    """Offline native-res teacher verification signal for one annotation.

    Attributes:
        top_k_points_px: Native-pixel ``(x, y)`` top-k teacher predictions.
        in_box_prob: Teacher probability mass inside the GT bbox in ``[0, 1]``.
        edge_variance: Optional precomputed visual gradient/edge variance inside
            the GT crop (if omitted and an image is attached, computed directly).
    """

    top_k_points_px: tuple[tuple[float, float], ...] = ()
    in_box_prob: float = 0.0
    edge_variance: float | None = None


@dataclass
class DataFilterConfig:
    """Configuration for the v12 UIA/AT-SPI data filtering pipeline."""

    # Bbox geometry sanity
    min_box_side_px: float = 4.0
    max_oob_frac: float = 0.25
    max_proui_area_frac: float = 0.15
    max_general_area_frac: float = 0.60
    min_desktop_res_max_dim: int = 0
    allow_point_only: bool = True

    # Caption hygiene
    drop_programmatic_captions: bool = True
    max_caption_chars: int = 240

    # Per-screenshot duplicate-coordinate conflicting-caption filter
    dedup_conflicting_coords: bool = True
    dup_center_tol_norm: float = 5.0
    dup_iou_thresh: float = 0.85

    # Visual crop sanity (only applied when a PIL.Image is present)
    min_crop_rgb_std: float = 0.0

    # Teacher consistency filter (UI-Venus-1.5 recipe, Blueprint Section 3.1)
    enable_teacher_filter: bool = True
    teacher_max_dist_px: float = 200.0
    teacher_min_box_prob: float = 0.02
    teacher_edge_var_rescue_thresh: float = 12.0
    teacher_filter_sources: frozenset[str] = NOISY_UIA_SOURCES


@dataclass
class FilterAuditReport:
    """Summary audit of one v12 data-filtering pass."""

    total_in: int = 0
    total_kept: int = 0
    drop_reasons: dict[str, int] = field(default_factory=dict)
    per_source: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def total_dropped(self) -> int:
        return self.total_in - self.total_kept

    @property
    def clean_rate(self) -> float:
        return (float(self.total_kept) / float(self.total_in)) if self.total_in > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_in": self.total_in,
            "total_kept": self.total_kept,
            "total_dropped": self.total_dropped,
            "clean_rate": round(self.clean_rate, 6),
            "drop_reasons": dict(sorted(self.drop_reasons.items())),
            "per_source": {k: dict(v) for k, v in sorted(self.per_source.items())},
        }


@dataclass
class V12SamplingMixConfig:
    """Balanced v12 source sampling mix and weight-cap configuration."""

    target_shares: dict[str, float] = field(
        default_factory=lambda: dict(V12_TARGET_SOURCE_SHARES)
    )
    max_pack_weight_ratio: float = 3.0
    macos_upsample_mult: float = 2.0
    windows_weight_cap: float = 1.2
    grpo_exclude_point_only: bool = False

    def __post_init__(self) -> None:
        if self.max_pack_weight_ratio <= 0.0 or self.max_pack_weight_ratio > 3.0:
            raise ValueError(
                f"v12 requires 0 < max_pack_weight_ratio <= 3.0, got {self.max_pack_weight_ratio}"
            )


def _get_field(sample: Any, name: str, default: Any = None) -> Any:
    if isinstance(sample, Mapping):
        return sample.get(name, default)
    return getattr(sample, name, default)


def is_blocked_source(*tags: str) -> bool:
    """Return True if any source tag/filename/URL hits a blocked eval or closed-API string."""
    for tag in tags:
        low = str(tag or "").strip().lower()
        if low and any(sub in low for sub in BLOCKED_SOURCE_SUBSTRINGS):
            return True
    return False


def _normalize_caption_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def is_programmatic_or_ambiguous_caption(
    instruction: str,
    max_chars: int = 240,
) -> tuple[bool, str]:
    """Return ``(is_bad, reason)`` for UIA/AT-SPI caption hygiene.

    Rejects empty/null captions, 1-char non-symbol alphanumeric noise, programmatic
    widget identifiers (e.g. ``SplitContainer1``, ``btn_04``, ``QWidget_12``,
    ``panelMain``, UUIDs, XPath/CSS selectors, file paths), and overlong dumps.
    """
    raw = str(instruction or "").strip()
    if not raw:
        return True, "caption_empty"
    if len(raw) > int(max_chars):
        return True, "caption_too_long"
    low = raw.lower()
    if low in _NULL_LIKE_CAPTIONS:
        return True, "caption_null_or_generic"
    if len(raw) == 1:
        if raw in _VALID_SINGLE_CHAR_SYMBOLS:
            return False, ""
        return True, "caption_single_char_noise"
    if _RE_PUNCT_ONLY.match(raw):
        return True, "caption_punct_only"
    if _RE_UUID.match(raw) or _RE_HEX_ID.match(raw) or _RE_PURE_DIGITS_LONG.match(raw):
        return True, "caption_hex_or_uuid"
    if _RE_XPATH_OR_CSS.match(raw) or _RE_FILE_PATH.match(raw):
        return True, "caption_selector_or_path"
    if _RE_GENERIC_INDEXED.match(raw):
        return True, "caption_programmatic_indexed"
    if " " not in raw:
        if _RE_PROG_PREFIX_SNAKE.match(raw):
            return True, "caption_programmatic_prefix"
        if _RE_CAMEL_UI_CLASS.match(raw):
            return True, "caption_programmatic_class"
        if _RE_PROG_CAMEL_DIGIT.match(raw):
            return True, "caption_programmatic_camel"
    return False, ""


def validate_bbox_norm1000(
    bbox_norm1000: Sequence[float] | None,
    orig_w: int,
    orig_h: int,
    *,
    is_point_only: bool = False,
    is_proui_bucket: bool = False,
    cfg: DataFilterConfig | None = None,
) -> tuple[bool, str]:
    """Validate bbox geometry in ``[0, 1000]`` coordinates against native resolution.

    Checks finiteness, non-inverted extent, clipped/out-of-bounds area fraction,
    minimum native pixel side length, and oversized trivial-box cap.
    """
    c = cfg or DataFilterConfig()
    if orig_w <= 0 or orig_h <= 0:
        return False, "invalid_image_size"
    if c.min_desktop_res_max_dim > 0 and max(orig_w, orig_h) < c.min_desktop_res_max_dim:
        return False, "low_resolution"
    if not isinstance(bbox_norm1000, (list, tuple)) or len(bbox_norm1000) != 4:
        return False, "bbox_malformed"
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox_norm1000]
    except (TypeError, ValueError):
        return False, "bbox_non_numeric"
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return False, "bbox_non_finite"

    if is_point_only:
        if not c.allow_point_only:
            return False, "point_only_excluded"
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        if not (0.0 <= cx <= 1000.0 and 0.0 <= cy <= 1000.0):
            return False, "point_offscreen"
        return True, ""

    if x1 <= x0 or y1 <= y0:
        return False, "bbox_degenerate"
    if x1 <= 0.0 or y1 <= 0.0 or x0 >= 1000.0 or y0 >= 1000.0:
        return False, "bbox_offscreen"

    raw_area = (x1 - x0) * (y1 - y0)
    cx0, cy0 = max(0.0, x0), max(0.0, y0)
    cx1, cy1 = min(1000.0, x1), min(1000.0, y1)
    clipped_area = max(0.0, cx1 - cx0) * max(0.0, cy1 - cy0)
    oob_frac = 1.0 - (clipped_area / max(raw_area, 1e-9))
    if oob_frac > c.max_oob_frac:
        return False, "bbox_clipped"

    bw_px = (cx1 - cx0) / 1000.0 * float(orig_w)
    bh_px = (cy1 - cy0) / 1000.0 * float(orig_h)
    if min(bw_px, bh_px) < float(c.min_box_side_px):
        return False, "bbox_too_small"

    area_frac = clipped_area / 1_000_000.0
    max_area = c.max_proui_area_frac if is_proui_bucket else c.max_general_area_frac
    if area_frac > max_area:
        return False, "bbox_too_large"
    return True, ""


def compute_crop_edge_variance(
    image: Image.Image,
    bbox_norm1000: Sequence[float],
) -> tuple[float, float]:
    """Compute ``(rgb_std, edge_grad_std)`` inside a bbox crop (pure NumPy/PIL).

    Used to verify that a candidate bbox actually encloses a visible UI control
    (non-flat pixels / non-zero edges) rather than blank background.
    """
    w, h = image.size
    x0 = max(0, min(w - 1, int(math.floor(float(bbox_norm1000[0]) / 1000.0 * w))))
    y0 = max(0, min(h - 1, int(math.floor(float(bbox_norm1000[1]) / 1000.0 * h))))
    x1 = max(x0 + 1, min(w, int(math.ceil(float(bbox_norm1000[2]) / 1000.0 * w))))
    y1 = max(y0 + 1, min(h, int(math.ceil(float(bbox_norm1000[3]) / 1000.0 * h))))
    crop = np.asarray(image.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.float32)
    rgb_std = float(crop.std())
    if crop.shape[0] < 2 or crop.shape[1] < 2:
        return rgb_std, 0.0
    gray = 0.299 * crop[..., 0] + 0.587 * crop[..., 1] + 0.114 * crop[..., 2]
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    h_min = min(gx.shape[0], gy.shape[0])
    w_min = min(gx.shape[1], gy.shape[1])
    mag = np.sqrt(gx[:h_min, :w_min] ** 2 + gy[:h_min, :w_min] ** 2)
    return rgb_std, float(mag.std())


def _bbox_iou_norm(a: Sequence[float], b: Sequence[float]) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(area_a + area_b - inter, 1e-9)


def _passes_teacher_consistency(
    bbox_norm1000: Sequence[float],
    orig_w: int,
    orig_h: int,
    signal: TeacherFilterSignal,
    image: Image.Image | None,
    cfg: DataFilterConfig,
) -> bool:
    """Return True if annotation passes UI-Venus-1.5 native-res teacher consistency.

    Discards a UIA/AT-SPI sample ONLY when ALL three fail:
      1. GT center disagrees with every teacher top-k point by > ``teacher_max_dist_px``,
      2. teacher probability inside the GT box < ``teacher_min_box_prob``, AND
      3. visual edge/gradient variance does not reach ``teacher_edge_var_rescue_thresh``.
    """
    if float(signal.in_box_prob) >= float(cfg.teacher_min_box_prob):
        return True
    gt_cx_px = 0.5 * (float(bbox_norm1000[0]) + float(bbox_norm1000[2])) / 1000.0 * float(orig_w)
    gt_cy_px = 0.5 * (float(bbox_norm1000[1]) + float(bbox_norm1000[3])) / 1000.0 * float(orig_h)
    if signal.top_k_points_px:
        min_dist = min(
            math.hypot(gt_cx_px - float(px), gt_cy_px - float(py))
            for px, py in signal.top_k_points_px
        )
        if min_dist <= float(cfg.teacher_max_dist_px):
            return True
    edge_var = signal.edge_variance
    if edge_var is None and isinstance(image, Image.Image):
        _, edge_var = compute_crop_edge_variance(image, bbox_norm1000)
    if edge_var is not None and float(edge_var) >= float(cfg.teacher_edge_var_rescue_thresh):
        return True
    return False


def _screenshot_key(sample: Any, idx: int) -> str:
    for field_name in ("image_sha256", "filename", "image_path", "url"):
        val = str(_get_field(sample, field_name, "") or "").strip()
        if val:
            return val
    extra = _get_field(sample, "extra", None)
    if isinstance(extra, Mapping) and extra.get("screenshot_id"):
        return str(extra["screenshot_id"])
    return f"__unique_idx_{idx}"


def filter_grounding_samples(
    samples: Sequence[Any],
    cfg: DataFilterConfig | None = None,
    teacher_signals: Mapping[int, TeacherFilterSignal] | Sequence[TeacherFilterSignal | None] | None = None,
    leakage_index: Any | None = None,
) -> tuple[list[Any], FilterAuditReport]:
    """Filter grounding samples through the full v12 hygiene + sanity + teacher pipeline.

    Args:
        samples: Sequence of ``NormalizedGroundingSample`` or dict-like rows.
        cfg: :class:`DataFilterConfig`; defaults used when None.
        teacher_signals: Optional per-index :class:`TeacherFilterSignal` lookup
            (mapping ``idx -> signal`` or sequence aligned with ``samples``).
        leakage_index: Optional ``ZeroLeakageIndex`` (v2 4-hash + quadrant) instance
            to enforce perceptual visual leakage filtering alongside string-tag checks.

    Returns:
        ``(kept_samples, report)`` preserving input order for all retained samples.
    """
    c = cfg or DataFilterConfig()
    drop_counts: Counter[str] = Counter()
    src_in: Counter[str] = Counter()
    src_kept: Counter[str] = Counter()
    src_drops: dict[str, Counter[str]] = defaultdict(Counter)

    stage1_survivors: list[tuple[int, Any, str]] = []

    for idx, sample in enumerate(samples):
        src = str(_get_field(sample, "source_name", "unknown") or "unknown").strip().lower()
        src_in[src] += 1

        def _drop(reason: str) -> None:
            drop_counts[reason] += 1
            src_drops[src][reason] += 1

        # 1. Blocked eval / closed-API leakage tags + optional v2 perceptual hash index
        if is_blocked_source(
            src,
            str(_get_field(sample, "raw_source_tag", "") or ""),
            str(_get_field(sample, "filename", "") or ""),
            str(_get_field(sample, "url", "") or ""),
        ):
            _drop("blocked_source_tag")
            continue
        if leakage_index is not None and hasattr(leakage_index, "check_sample"):
            leaked, _leak_reason = leakage_index.check_sample(
                image=_get_field(sample, "image", None),
                filename=str(_get_field(sample, "filename", "") or ""),
                url=str(_get_field(sample, "url", "") or ""),
                raw_source_tag=str(_get_field(sample, "raw_source_tag", "") or ""),
            )
            if leaked:
                _drop("perceptual_eval_leakage")
                continue

        # 2. Caption hygiene
        instr = str(_get_field(sample, "instruction", "") or "")
        if c.drop_programmatic_captions:
            bad_cap, cap_reason = is_programmatic_or_ambiguous_caption(
                instr, max_chars=c.max_caption_chars
            )
            if bad_cap:
                _drop(cap_reason)
                continue
        elif not instr.strip():
            _drop("caption_empty")
            continue

        # 3. Bbox geometry sanity (+ clamp admitted minor-OOB boxes into [0, 1000]!)
        orig_size = _get_field(sample, "orig_size", None)
        if not isinstance(orig_size, (list, tuple)) or len(orig_size) != 2:
            _drop("invalid_image_size")
            continue
        orig_w, orig_h = int(orig_size[0]), int(orig_size[1])
        bbox = _get_field(sample, "bbox_norm1000", None)
        is_pt_only = bool(_get_field(sample, "is_point_only", False))
        bucket = map_source_to_v12_bucket(src, str(_get_field(sample, "platform", "") or ""))
        is_proui = bucket in ("pro_ui_synth", "pro_ui_real_linux", "gui360")
        ok_box, box_reason = validate_bbox_norm1000(
            bbox,
            orig_w,
            orig_h,
            is_point_only=is_pt_only,
            is_proui_bucket=is_proui,
            cfg=c,
        )
        if not ok_box:
            _drop(box_reason)
            continue

        # R2-P2-2 fix: clamp minor-OOB coordinates for BOTH bbox AND point-only rows into [0, 1000]!
        if bbox is not None:
            clamped_bbox = [
                max(0.0, min(1000.0, float(bbox[0]))),
                max(0.0, min(1000.0, float(bbox[1]))),
                max(0.0, min(1000.0, float(bbox[2]))),
                max(0.0, min(1000.0, float(bbox[3]))),
            ]
            if clamped_bbox != [float(v) for v in bbox]:
                if isinstance(sample, Mapping):
                    sample = dict(sample)
                    sample["bbox_norm1000"] = clamped_bbox
                    if "point_norm1000" in sample and sample["point_norm1000"] is not None:
                        pt = sample["point_norm1000"]
                        sample["point_norm1000"] = [
                            max(clamped_bbox[0], min(clamped_bbox[2], float(pt[0]))),
                            max(clamped_bbox[1], min(clamped_bbox[3], float(pt[1]))),
                        ]
                else:
                    import copy as _copy

                    sample = _copy.copy(sample)
                    sample.bbox_norm1000 = clamped_bbox
                    if getattr(sample, "point_norm1000", None) is not None:
                        pt = sample.point_norm1000
                        sample.point_norm1000 = [
                            max(clamped_bbox[0], min(clamped_bbox[2], float(pt[0]))),
                            max(clamped_bbox[1], min(clamped_bbox[3], float(pt[1]))),
                        ]
                bbox = clamped_bbox

        # 4. Visual crop variance check (when image present and enabled)
        img = _get_field(sample, "image", None)
        if c.min_crop_rgb_std > 0.0 and isinstance(img, Image.Image) and not is_pt_only:
            rgb_std, _ = compute_crop_edge_variance(img, bbox)
            if rgb_std < float(c.min_crop_rgb_std):
                _drop("crop_flat_rgb")
                continue

        # 5. Optional teacher consistency filter on noisy UIA/AT-SPI sources
        sig: TeacherFilterSignal | None = None
        if teacher_signals is not None:
            if isinstance(teacher_signals, Mapping):
                sig = teacher_signals.get(idx)
            elif idx < len(teacher_signals):
                sig = teacher_signals[idx]
        if (
            c.enable_teacher_filter
            and sig is not None
            and not is_pt_only
            and src in c.teacher_filter_sources
        ):
            if not _passes_teacher_consistency(bbox, orig_w, orig_h, sig, img, c):
                _drop("teacher_inconsistent_uia")
                continue

        stage1_survivors.append((idx, sample, src))

    # 6. Per-screenshot duplicate-coordinate conflicting-caption filter
    conflicted_indices: set[int] = set()
    if c.dedup_conflicting_coords and len(stage1_survivors) > 1:
        by_screen: dict[str, list[tuple[int, Any, str]]] = defaultdict(list)
        for item in stage1_survivors:
            by_screen[_screenshot_key(item[1], item[0])].append(item)
        for items in by_screen.values():
            if len(items) < 2:
                continue
            n = len(items)
            boxes = [_get_field(it[1], "bbox_norm1000") for it in items]
            caps = [_normalize_caption_key(str(_get_field(it[1], "instruction", ""))) for it in items]
            centers = [
                (0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3])))
                for b in boxes
            ]
            for i in range(n):
                for j in range(i + 1, n):
                    if caps[i] == caps[j]:
                        continue
                    dist = math.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1])
                    iou = _bbox_iou_norm(boxes[i], boxes[j])
                    if dist <= float(c.dup_center_tol_norm) or iou >= float(c.dup_iou_thresh):
                        conflicted_indices.add(items[i][0])
                        conflicted_indices.add(items[j][0])

    kept: list[Any] = []
    for idx, sample, src in stage1_survivors:
        if idx in conflicted_indices:
            drop_counts["duplicate_coord_conflicting_caption"] += 1
            src_drops[src]["duplicate_coord_conflicting_caption"] += 1
            continue
        kept.append(sample)
        src_kept[src] += 1

    per_source: dict[str, dict[str, Any]] = {}
    for src, total in src_in.items():
        k = src_kept[src]
        per_source[src] = {
            "total_in": total,
            "kept": k,
            "dropped": total - k,
            "clean_rate": round(float(k) / float(total), 6) if total > 0 else 0.0,
            "drop_reasons": dict(sorted(src_drops[src].items())),
        }

    report = FilterAuditReport(
        total_in=len(samples),
        total_kept=len(kept),
        drop_reasons=dict(drop_counts),
        per_source=per_source,
    )
    return kept, report


def map_source_to_v12_bucket(source_name: str, platform: str = "") -> str:
    """Map raw dataset source name + platform to one of the 8 Blueprint Section 3.1 buckets."""
    s = str(source_name or "").strip().lower()
    p = str(platform or "").strip().lower()
    if "synth" in s:
        return "pro_ui_synth"
    if "real_linux" in s or "blender" in s or "pro_ui_real" in s:
        return "pro_ui_real_linux"
    if "gui360" in s:
        return "gui360"
    if "aria_ui" in s or "ariaui" in s:
        return "aria_ui_desktop"
    if "osatlas_windows" in s or "os_atlas_windows" in s or ("osatlas" in s and p == "windows"):
        return "osatlas_windows"
    if (
        "macos" in s
        or "linux" in s
        or "showui" in s
        or p in ("macos", "linux")
    ):
        return "macos_linux_showui"
    if "jedi" in s or "waveui" in s or "wave_ui" in s:
        return "jedi_waveui"
    if "aguvis" in s or "uground" in s:
        return "aguvis_uground"
    return s or "other"


def compute_v12_sampling_weights(
    samples: Sequence[Any],
    cfg: V12SamplingMixConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute per-sample v12 sampling weights with hard ``max_pack_weight_ratio <= 3.0``.

    Matches Blueprint Section 3.1:
      - Balances buckets toward ``V12_TARGET_SOURCE_SHARES``.
      - Upsamples ``osatlas_macos`` (2x) inside the macOS/Linux/ShowUI bucket to prevent
        v11's -9.94pp macOS collapse.
      - Caps ``osatlas_windows`` multiplier at ``windows_weight_cap`` (1.2x).
      - Optionally zeros point-only rows (``aguvis``/``uground``) for GRPO runs.
      - Enforces ``max(w_active) / min(w_active) <= max_pack_weight_ratio`` (<= 3.0)
        via log-space geometric compression around the median so no noisy UIA pack
        can ever dominate the sampler.

    Returns:
        ``(weights [N] float64 normalized to sum to 1 over active rows, audit_info)``.
    """
    c = cfg or V12SamplingMixConfig()
    n = len(samples)
    if n == 0:
        return np.zeros((0,), dtype=np.float64), {"active_count": 0, "weight_ratio": 1.0}

    buckets: list[str] = []
    platforms: list[str] = []
    sources: list[str] = []
    active = np.ones(n, dtype=bool)
    for i, s in enumerate(samples):
        src = str(_get_field(s, "source_name", "") or "").strip().lower()
        plat = str(_get_field(s, "platform", "") or "").strip().lower()
        is_pt = bool(_get_field(s, "is_point_only", False))
        sources.append(src)
        platforms.append(plat)
        b = map_source_to_v12_bucket(src, plat)
        buckets.append(b)
        if c.grpo_exclude_point_only and (is_pt or b == "aguvis_uground"):
            active[i] = False

    if not np.any(active):
        return np.zeros((n,), dtype=np.float64), {"active_count": 0, "weight_ratio": 1.0}

    bucket_counts = Counter(b for b, a in zip(buckets, active) if a)
    present_buckets = set(bucket_counts.keys())
    raw_targets = {
        b: float(c.target_shares.get(b, 1.0 / max(len(present_buckets), 1)))
        for b in present_buckets
    }
    target_sum = sum(raw_targets.values())
    norm_targets = {b: v / max(target_sum, 1e-12) for b, v in raw_targets.items()}

    raw_w = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if not active[i]:
            continue
        b = buckets[i]
        w = norm_targets[b] / float(bucket_counts[b])
        if b == "macos_linux_showui" and ("macos" in sources[i] or platforms[i] == "macos"):
            w *= float(c.macos_upsample_mult)
        raw_w[i] = w

    # Normalize active weights around median == 1.0 before applying per-source & global caps.
    med = float(np.median(raw_w[active]))
    if med > 0.0:
        raw_w[active] = raw_w[active] / med

    # Cap Windows desktop multiplier at windows_weight_cap (Blueprint: <= 1.2x).
    for i in range(n):
        if active[i] and buckets[i] == "osatlas_windows":
            raw_w[i] = min(raw_w[i], float(c.windows_weight_cap))

    # Enforce hard global ratio cap: max(w_active) / min(w_active) <= max_pack_weight_ratio.
    act_vals = raw_w[active]
    w_min = float(act_vals.min())
    w_max = float(act_vals.max())
    cap = float(c.max_pack_weight_ratio)
    if w_min > 0.0 and (w_max / w_min) > cap:
        log_w = np.log(act_vals)
        lo, hi = float(log_w.min()), float(log_w.max())
        # Monotone affine compression in log-space preserves exact rank order while
        # guaranteeing exp(hi') / exp(lo') == cap exactly.
        scale = math.log(cap) / max(hi - lo, 1e-12)
        center = float(np.median(log_w))
        raw_w[active] = np.exp((log_w - center) * scale)

    act_vals = raw_w[active]
    final_ratio = float(act_vals.max() / max(float(act_vals.min()), 1e-12))
    probs = raw_w / max(float(raw_w.sum()), 1e-12)

    bucket_shares: dict[str, float] = defaultdict(float)
    for i in range(n):
        if active[i]:
            bucket_shares[buckets[i]] += float(probs[i])

    info = {
        "active_count": int(active.sum()),
        "excluded_count": int((~active).sum()),
        "weight_ratio": final_ratio,
        "bucket_shares": {k: round(v, 6) for k, v in sorted(bucket_shares.items())},
        "bucket_counts": dict(sorted(bucket_counts.items())),
    }
    return probs, info


def sample_balanced_v12_indices(
    samples: Sequence[Any],
    num_draws: int,
    cfg: V12SamplingMixConfig | None = None,
    seed: int = 42,
) -> tuple[list[int], dict[str, Any]]:
    """Draw ``num_draws`` sample indices using the capped v12 balanced sampling weights."""
    probs, info = compute_v12_sampling_weights(samples, cfg=cfg)
    if len(samples) == 0 or num_draws <= 0 or float(probs.sum()) <= 0.0:
        return [], info
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(len(samples), size=int(num_draws), replace=True, p=probs)
    return [int(i) for i in chosen.tolist()], info
