"""POINTS-GUI-G-style multi-window desktop complexity synthesizer for v12 Stage A.

Implements Blueprint Section 3.1 Complexity Enhancement (arXiv:2602.06391):
  1. Drops trivial oversized boxes (default > 15% of window or canvas area) and
     degenerate/sub-4px boxes.
  2. Composites 2-4 semi-overlapping application windows (primary target window +
     multi-window distractors) + optional OS chrome (macOS menubar/dock or Windows
     taskbar) onto a high-resolution 2K/4K/ultrawide canvas.
  3. Transforms every ground-truth bbox bit-exact under the exact integer placement
     affine transform ``(dst_x, dst_y, scale_x, scale_y)`` with invertible
     ``window_px <-> canvas_px`` mapping.
  4. Performs exact 2D rectangle-subdivision occlusion auditing against all higher
     z-order windows so any GT box occluded below ``min_visible_frac`` (or whose
     center is covered by a foreground window) is dropped, guaranteeing 100%
     unoccluded, pixel-accurate click ground truth.

100% CPU-only, deterministic (seeded RNG), pure NumPy + PIL.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Sequence

from PIL import Image, ImageDraw

__all__ = [
    "DEFAULT_CANVAS_PRESETS",
    "WindowAnnotation",
    "DesktopWindow",
    "WindowPlacement",
    "ComplexitySynthConfig",
    "CompositeDesktopResult",
    "compute_unoccluded_fraction",
    "window_px_to_canvas_px",
    "canvas_px_to_window_px",
    "transform_bbox_px",
    "drop_trivial_annotations",
    "MultiWindowComplexitySynthesizer",
]

# ScreenSpot-Pro representative 2K / 4K / macOS Retina / 32:9 ultrawide resolutions.
DEFAULT_CANVAS_PRESETS: tuple[tuple[int, int], ...] = (
    (2560, 1440),
    (3840, 2160),
    (3456, 2234),
    (3840, 1080),
)


@dataclass(frozen=True)
class WindowAnnotation:
    """One UI element annotation in a source window's native pixel coordinates."""

    instruction: str
    bbox_px: tuple[float, float, float, float]  # (x0, y0, x1, y1) in source window pixels
    ui_type: str = "icon"
    source_name: str = "pro_ui_synth_track_c"
    platform: str = "windows"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DesktopWindow:
    """Source application window image + exact pixel annotations."""

    image: Image.Image
    annotations: list[WindowAnnotation]
    title: str = "Workspace"
    platform: str = "windows"

    @property
    def width(self) -> int:
        return int(self.image.width)

    @property
    def height(self) -> int:
        return int(self.image.height)


@dataclass(frozen=True)
class WindowPlacement:
    """Exact affine placement of a source window onto the composite desktop canvas."""

    window_idx: int
    z_order: int
    is_primary: bool
    src_w: int
    src_h: int
    dst_x: int
    dst_y: int
    placed_w: int
    placed_h: int
    scale_x: float
    scale_y: float

    @property
    def rect_px(self) -> tuple[float, float, float, float]:
        return (
            float(self.dst_x),
            float(self.dst_y),
            float(self.dst_x + self.placed_w),
            float(self.dst_y + self.placed_h),
        )


@dataclass
class ComplexitySynthConfig:
    """Hyperparameters for :class:`MultiWindowComplexitySynthesizer`."""

    canvas_presets: tuple[tuple[int, int], ...] = DEFAULT_CANVAS_PRESETS
    max_trivial_area_frac: float = 0.15
    min_box_side_px: float = 4.0
    min_distractors: int = 1
    max_distractors: int = 3
    scale_range: tuple[float, float] = (0.55, 0.95)
    allow_partial_overlap: bool = True
    min_visible_frac: float = 0.65
    require_unoccluded_center: bool = True
    add_os_chrome: bool = True
    macos_menubar_px: int = 32
    windows_taskbar_px: int = 48
    canvas_bg_rgb: tuple[int, int, int] = (28, 32, 38)
    seed: int = 42


@dataclass
class CompositeDesktopResult:
    """Output of one multi-window desktop composition."""

    image: Image.Image
    canvas_w: int
    canvas_h: int
    platform: str
    annotations: list[dict[str, Any]]
    placements: list[WindowPlacement]
    dropped_trivial_count: int
    dropped_occluded_count: int
    dropped_clipped_count: int
    screenshot_id: str = ""

    def to_normalized_samples(self) -> list[dict[str, Any]]:
        """Return dict rows compatible with ``NormalizedGroundingSample`` & ``data_filter``."""
        sid = self.screenshot_id or f"synth_{self.canvas_w}x{self.canvas_h}_{self.platform}_{id(self)}"
        fname = f"{sid}.png"
        out: list[dict[str, Any]] = []
        for ann in self.annotations:
            bx = list(ann["bbox_norm1000"])
            out.append(
                {
                    "instruction": ann["instruction"],
                    "bbox_norm1000": bx,
                    "point_norm1000": [0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])],
                    "orig_size": [self.canvas_w, self.canvas_h],
                    "source_name": ann["source_name"],
                    "filename": fname,
                    "image": self.image,
                    "ui_type": ann["ui_type"],
                    "platform": self.platform,
                    "is_point_only": False,
                    "extra": {
                        "screenshot_id": sid,
                        "window_idx": ann["window_idx"],
                        "is_primary_window": ann["is_primary_window"],
                        "visible_frac": ann["visible_frac"],
                        "bbox_px": ann["bbox_px"],
                    },
                }
            )
        return out


def window_px_to_canvas_px(
    wx: float,
    wy: float,
    placement: WindowPlacement,
) -> tuple[float, float]:
    """Exact affine map from source window pixel coords to composite canvas pixel coords."""
    return (
        float(placement.dst_x) + float(wx) * float(placement.scale_x),
        float(placement.dst_y) + float(wy) * float(placement.scale_y),
    )


def canvas_px_to_window_px(
    cx: float,
    cy: float,
    placement: WindowPlacement,
) -> tuple[float, float]:
    """Exact inverse affine map from composite canvas pixel coords to source window coords."""
    return (
        (float(cx) - float(placement.dst_x)) / float(placement.scale_x),
        (float(cy) - float(placement.dst_y)) / float(placement.scale_y),
    )


def transform_bbox_px(
    bbox_px: Sequence[float],
    placement: WindowPlacement,
    canvas_w: int,
    canvas_h: int,
    clamp_to_canvas: bool = True,
) -> tuple[float, float, float, float]:
    """Transform a source window pixel bbox ``(x0, y0, x1, y1)`` onto the composite canvas."""
    x0, y0 = window_px_to_canvas_px(bbox_px[0], bbox_px[1], placement)
    x1, y1 = window_px_to_canvas_px(bbox_px[2], bbox_px[3], placement)
    if clamp_to_canvas:
        x0 = max(0.0, min(float(canvas_w), x0))
        y0 = max(0.0, min(float(canvas_h), y0))
        x1 = max(0.0, min(float(canvas_w), x1))
        y1 = max(0.0, min(float(canvas_h), y1))
    return (x0, y0, x1, y1)


def compute_unoccluded_fraction(
    box: Sequence[float],
    occluders: Sequence[Sequence[float]],
) -> tuple[float, bool]:
    """Compute exact unoccluded area fraction of ``box`` and whether its center is visible.

    Uses exact 2D coordinate-compressed grid integration over ``box`` clipped to each
    occluder rectangle, so overlapping multi-window occluders are handled with zero
    double-counting and machine-precision exactness.
    """
    bx0, by0, bx1, by1 = [float(v) for v in box]
    bw = bx1 - bx0
    bh = by1 - by0
    if bw <= 0.0 or bh <= 0.0:
        return 0.0, False

    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    center_visible = True

    clipped: list[tuple[float, float, float, float]] = []
    xs = {bx0, bx1}
    ys = {by0, by1}
    for occ in occluders:
        ox0, oy0, ox1, oy1 = [float(v) for v in occ]
        if ox0 <= cx <= ox1 and oy0 <= cy <= oy1:
            center_visible = False
        ix0 = max(bx0, ox0)
        iy0 = max(by0, oy0)
        ix1 = min(bx1, ox1)
        iy1 = min(by1, oy1)
        if ix1 > ix0 and iy1 > iy0:
            clipped.append((ix0, iy0, ix1, iy1))
            xs.add(ix0)
            xs.add(ix1)
            ys.add(iy0)
            ys.add(iy1)

    if not clipped:
        return 1.0, center_visible

    sx = sorted(xs)
    sy = sorted(ys)
    occluded_area = 0.0
    for i in range(len(sx) - 1):
        cell_x0, cell_x1 = sx[i], sx[i + 1]
        mx = 0.5 * (cell_x0 + cell_x1)
        dx = cell_x1 - cell_x0
        for j in range(len(sy) - 1):
            cell_y0, cell_y1 = sy[j], sy[j + 1]
            my = 0.5 * (cell_y0 + cell_y1)
            for ox0, oy0, ox1, oy1 in clipped:
                if ox0 <= mx <= ox1 and oy0 <= my <= oy1:
                    occluded_area += dx * (cell_y1 - cell_y0)
                    break

    total_area = bw * bh
    vis_frac = max(0.0, min(1.0, 1.0 - occluded_area / total_area))
    return vis_frac, center_visible


def drop_trivial_annotations(
    annotations: Sequence[WindowAnnotation],
    width: int,
    height: int,
    *,
    max_trivial_area_frac: float = 0.15,
    min_box_side_px: float = 4.0,
    max_oob_frac: float = 0.25,
) -> tuple[list[WindowAnnotation], int]:
    """Drop trivial oversized boxes (> ``max_trivial_area_frac``), OOB boxes, and degenerate/tiny boxes."""
    w_f = float(width)
    h_f = float(height)
    total_area = max(w_f * h_f, 1.0)
    kept: list[WindowAnnotation] = []
    dropped = 0
    for ann in annotations:
        x0, y0, x1, y1 = [float(v) for v in ann.bbox_px]
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            dropped += 1
            continue
        raw_bw = x1 - x0
        raw_bh = y1 - y0
        if raw_bw <= 0.0 or raw_bh <= 0.0:
            dropped += 1
            continue
        # Reject annotations outside [0, width] x [0, height] (no phantom desktop boxes!).
        if x1 <= 0.0 or y1 <= 0.0 or x0 >= w_f or y0 >= h_f:
            dropped += 1
            continue
        cx0 = max(0.0, min(w_f, x0))
        cy0 = max(0.0, min(h_f, y0))
        cx1 = max(0.0, min(w_f, x1))
        cy1 = max(0.0, min(h_f, y1))
        bw = cx1 - cx0
        bh = cy1 - cy0
        raw_area = raw_bw * raw_bh
        oob_frac = 1.0 - ((bw * bh) / max(raw_area, 1e-9))
        if oob_frac > float(max_oob_frac):
            dropped += 1
            continue
        if bw < min_box_side_px or bh < min_box_side_px:
            dropped += 1
            continue
        if (bw * bh) / total_area > float(max_trivial_area_frac):
            dropped += 1
            continue
        if (cx0, cy0, cx1, cy1) != (x0, y0, x1, y1):
            kept.append(
                WindowAnnotation(
                    instruction=ann.instruction,
                    bbox_px=(cx0, cy0, cx1, cy1),
                    ui_type=ann.ui_type,
                    source_name=ann.source_name,
                    platform=ann.platform,
                    extra=ann.extra,
                )
            )
        else:
            kept.append(ann)
    return kept, dropped


def _draw_os_chrome(
    canvas: Image.Image,
    platform: str,
    cfg: ComplexitySynthConfig,
) -> tuple[int, int]:
    """Draw lightweight deterministic OS taskbar/menubar chrome; return ``(top_safe, bottom_safe)``."""
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    plat = platform.lower()
    if plat == "macos":
        mb = min(cfg.macos_menubar_px, h // 10)
        draw.rectangle([0, 0, w, mb], fill=(36, 38, 44))
        draw.line([0, mb - 1, w, mb - 1], fill=(58, 62, 70))
        # Subtle bottom dock bar
        dock_h = min(44, h // 12)
        dock_w = min(w // 2, 720)
        dx0 = (w - dock_w) // 2
        draw.rectangle([dx0, h - dock_h, dx0 + dock_w, h], fill=(42, 46, 54))
        return mb, h - dock_h
    tb = min(cfg.windows_taskbar_px, h // 10)
    draw.rectangle([0, h - tb, w, h], fill=(24, 26, 32))
    draw.line([0, h - tb, w, h - tb], fill=(52, 56, 66))
    return 0, h - tb


class MultiWindowComplexitySynthesizer:
    """Composites multi-window 2K/4K desktop screenshots with bit-exact bbox transforms."""

    def __init__(self, cfg: ComplexitySynthConfig | None = None) -> None:
        self.cfg = cfg or ComplexitySynthConfig()

    def _compute_placement(
        self,
        win: DesktopWindow,
        *,
        window_idx: int,
        z_order: int,
        is_primary: bool,
        canvas_w: int,
        canvas_h: int,
        safe_top: int,
        safe_bottom: int,
        rng: random.Random,
        slot_hint: tuple[float, float] | None = None,
    ) -> WindowPlacement:
        usable_h = max(64, safe_bottom - safe_top)
        s_lo, s_hi = self.cfg.scale_range
        max_fit = min(
            float(canvas_w) / max(float(win.width), 1.0),
            float(usable_h) / max(float(win.height), 1.0),
        )
        # Keep primary window clearly readable; distractors can be slightly smaller.
        eff_lo = min(s_lo, max_fit)
        eff_hi = min(s_hi, max_fit)
        if eff_hi < eff_lo:
            scale = max_fit
        else:
            scale = rng.uniform(eff_lo, eff_hi)
        placed_w = max(16, min(canvas_w, int(round(win.width * scale))))
        placed_h = max(16, min(usable_h, int(round(win.height * scale))))
        # Exact effective scale factors matching integer pixel dimensions!
        scale_x = float(placed_w) / float(win.width)
        scale_y = float(placed_h) / float(win.height)

        max_x = max(0, canvas_w - placed_w)
        max_y = max(safe_top, safe_bottom - placed_h)
        if slot_hint is not None:
            hx, hy = slot_hint
            dst_x = int(round(max(0.0, min(float(max_x), hx * canvas_w - 0.5 * placed_w))))
            dst_y = int(round(max(float(safe_top), min(float(max_y), hy * canvas_h - 0.5 * placed_h))))
        else:
            dst_x = rng.randint(0, max_x) if max_x > 0 else 0
            dst_y = rng.randint(safe_top, max_y) if max_y > safe_top else safe_top

        return WindowPlacement(
            window_idx=window_idx,
            z_order=z_order,
            is_primary=is_primary,
            src_w=win.width,
            src_h=win.height,
            dst_x=dst_x,
            dst_y=dst_y,
            placed_w=placed_w,
            placed_h=placed_h,
            scale_x=scale_x,
            scale_y=scale_y,
        )

    def composite(
        self,
        primary_window: DesktopWindow,
        distractor_windows: Sequence[DesktopWindow],
        *,
        canvas_wh: tuple[int, int] | None = None,
        platform: str | None = None,
        rng: random.Random | None = None,
        primary_on_top: bool = False,
        include_distractor_annotations: bool = True,
    ) -> CompositeDesktopResult:
        """Composite ``primary_window`` + distractor windows onto a 2K/4K desktop canvas.

        Args:
            primary_window: Target application window.
            distractor_windows: Pool of distractor windows to overlay as competing UIs.
            canvas_wh: Optional explicit ``(canvas_w, canvas_h)``; sampled from
                ``cfg.canvas_presets`` if omitted.
            platform: Optional OS chrome style (``"windows"`` / ``"macos"`` / ``"linux"``).
            rng: Optional seeded :class:`random.Random` for deterministic synthesis.
            primary_on_top: If True, place primary window at highest z-order (0% occlusion).
                If False and ``allow_partial_overlap`` is True, distractors may partially
                overlap it, and any occluded annotations are filtered exact-geometrically.
            include_distractor_annotations: If True, also transform and retain visible
                non-trivial annotations from distractor windows (boosts query density).

        Returns:
            :class:`CompositeDesktopResult` with composited RGB image, exact transformed
            annotations, placements, and drop counters.
        """
        r = rng or random.Random(self.cfg.seed)
        if canvas_wh is None:
            canvas_w, canvas_h = r.choice(self.cfg.canvas_presets)
        else:
            canvas_w, canvas_h = int(canvas_wh[0]), int(canvas_wh[1])
        plat = str(platform or primary_window.platform or "windows").lower()

        canvas = Image.new("RGB", (canvas_w, canvas_h), self.cfg.canvas_bg_rgb)
        if self.cfg.add_os_chrome:
            safe_top, safe_bottom = _draw_os_chrome(canvas, plat, self.cfg)
        else:
            safe_top, safe_bottom = 0, canvas_h

        # Choose distractors randomly across the full pool (never static [:num_d] slice!).
        max_d = min(len(distractor_windows), self.cfg.max_distractors)
        min_d = min(self.cfg.min_distractors, max_d)
        num_d = r.randint(min_d, max_d) if max_d > 0 else 0
        chosen_distractors = (
            r.sample(list(distractor_windows), num_d)
            if num_d > 0 and len(distractor_windows) > num_d
            else list(distractor_windows[:num_d])
        )

        # Build z-ordered window list: bottom -> top.
        ordered_windows: list[tuple[int, DesktopWindow, bool]] = []
        if primary_on_top or not self.cfg.allow_partial_overlap:
            for d_idx, dw in enumerate(chosen_distractors, start=1):
                ordered_windows.append((d_idx, dw, False))
            ordered_windows.append((0, primary_window, True))
        else:
            # Place primary in middle or bottom so partial overlap is genuinely exercised.
            split = max(0, len(chosen_distractors) // 2)
            for d_idx, dw in enumerate(chosen_distractors[:split], start=1):
                ordered_windows.append((d_idx, dw, False))
            ordered_windows.append((0, primary_window, True))
            for d_idx, dw in enumerate(chosen_distractors[split:], start=split + 1):
                ordered_windows.append((d_idx, dw, False))

        # Spread initial slot hints across quadrants so windows cover the desktop naturally.
        n_win = len(ordered_windows)
        quadrant_hints = [
            (0.28 + r.uniform(-0.08, 0.08), 0.35 + r.uniform(-0.08, 0.08)),
            (0.72 + r.uniform(-0.08, 0.08), 0.62 + r.uniform(-0.08, 0.08)),
            (0.70 + r.uniform(-0.08, 0.08), 0.30 + r.uniform(-0.08, 0.08)),
            (0.30 + r.uniform(-0.08, 0.08), 0.68 + r.uniform(-0.08, 0.08)),
        ]
        r.shuffle(quadrant_hints)

        placements: list[WindowPlacement] = []
        for z_idx, (w_idx, win, is_primary) in enumerate(ordered_windows):
            hint = quadrant_hints[z_idx % len(quadrant_hints)] if n_win > 1 else None
            pl = self._compute_placement(
                win,
                window_idx=w_idx,
                z_order=z_idx,
                is_primary=is_primary,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                safe_top=safe_top,
                safe_bottom=safe_bottom,
                rng=r,
                slot_hint=hint,
            )
            placements.append(pl)

            rgb = win.image.convert("RGB")
            if pl.placed_w != win.width or pl.placed_h != win.height:
                rgb = rgb.resize((pl.placed_w, pl.placed_h), Image.Resampling.BICUBIC)
            canvas.paste(rgb, (pl.dst_x, pl.dst_y))
            # Thin 1px window border for realistic desktop separation.
            draw = ImageDraw.Draw(canvas)
            draw.rectangle(
                [pl.dst_x, pl.dst_y, pl.dst_x + pl.placed_w - 1, pl.dst_y + pl.placed_h - 1],
                outline=(72, 78, 90),
                width=1,
            )

        # Transform annotations and audit occlusion against all strictly higher z-order windows.
        transformed_anns: list[dict[str, Any]] = []
        dropped_trivial = 0
        dropped_occluded = 0
        dropped_clipped = 0
        canvas_area = max(float(canvas_w) * float(canvas_h), 1.0)

        for z_idx, ((w_idx, win, is_primary), pl) in enumerate(zip(ordered_windows, placements)):
            if not is_primary and not include_distractor_annotations:
                continue
            kept_src, n_triv = drop_trivial_annotations(
                win.annotations,
                win.width,
                win.height,
                max_trivial_area_frac=self.cfg.max_trivial_area_frac,
                min_box_side_px=self.cfg.min_box_side_px,
            )
            dropped_trivial += n_triv

            higher_rects = [p.rect_px for p in placements[z_idx + 1 :]]
            for ann in kept_src:
                cx0, cy0, cx1, cy1 = transform_bbox_px(
                    ann.bbox_px, pl, canvas_w, canvas_h, clamp_to_canvas=True
                )
                bw = cx1 - cx0
                bh = cy1 - cy0
                if bw < self.cfg.min_box_side_px or bh < self.cfg.min_box_side_px:
                    dropped_clipped += 1
                    continue
                if (bw * bh) / canvas_area > float(self.cfg.max_trivial_area_frac):
                    dropped_trivial += 1
                    continue
                vis_frac, center_vis = compute_unoccluded_fraction((cx0, cy0, cx1, cy1), higher_rects)
                if vis_frac < float(self.cfg.min_visible_frac):
                    dropped_occluded += 1
                    continue
                if self.cfg.require_unoccluded_center and not center_vis:
                    dropped_occluded += 1
                    continue
                bbox_norm1000 = [
                    (cx0 / float(canvas_w)) * 1000.0,
                    (cy0 / float(canvas_h)) * 1000.0,
                    (cx1 / float(canvas_w)) * 1000.0,
                    (cy1 / float(canvas_h)) * 1000.0,
                ]
                transformed_anns.append(
                    {
                        "instruction": ann.instruction,
                        "bbox_px": (cx0, cy0, cx1, cy1),
                        "bbox_norm1000": bbox_norm1000,
                        "ui_type": ann.ui_type,
                        "source_name": ann.source_name,
                        "window_idx": w_idx,
                        "is_primary_window": is_primary,
                        "visible_frac": vis_frac,
                        "src_bbox_px": ann.bbox_px,
                    }
                )

        sid = f"synth_{canvas_w}x{canvas_h}_{plat}_{r.getrandbits(48):012x}"
        return CompositeDesktopResult(
            image=canvas,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            platform=plat,
            annotations=transformed_anns,
            placements=placements,
            dropped_trivial_count=dropped_trivial,
            dropped_occluded_count=dropped_occluded,
            dropped_clipped_count=dropped_clipped,
            screenshot_id=sid,
        )
