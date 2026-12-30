"""Deterministic pure-CPU synthetic desktop GUI episode simulator.

Part of the Executioner `v12_lab` Stage B (policy + Jury) toolchain, job
``v12_24_sb_synth_gui_env``.  The module renders synthetic desktop scenes
(windows, menu bars, toolbars with tiny icons, tab strips, forms with text
inputs / checkboxes / buttons, status bars, dropdown menus and modal
dialogs) into numpy RGB arrays - no X11, no GPU, no external assets.

Three artifacts are produced for every environment state:

1. **State snapshots** - ``uint8`` ``(H, W, 3)`` pixel frames plus a stable
   SHA-1 frame hash (see :func:`frame_hash`).
2. **Ground-truth element trees** - the full list of UI elements with pixel
   bboxes, roles, text content and visibility/focus/checked state
   (:meth:`SynthGuiEnv.get_ground_truth`).  This is the synthetic analogue of
   a CDP/DOM accessibility tree.
3. **Scripted oracle episodes** - deterministic action sequences that solve
   generated tasks, recorded as step dicts compatible with the unified
   Executioner trajectory schema (``helix-exec-v1``; see ``schema.py`` in the
   parent ``training/`` directory).  Episode provenance is
   ``procedural_headless_canvas``, which is on the schema allowlist.

Determinism
-----------
All layout randomness comes from ``random.Random(seed)``; rendering is pure
numpy.  The same ``(seed, action sequence)`` always yields byte-identical
frames and element trees on a given CPython version.  Known-answer frame/GT
hashes are pinned in ``test_module.py`` as a regression gate.

Zero GT peeking / leakage discipline
------------------------------------
* Policies under test receive :meth:`SynthGuiEnv.observe` output only:
  pixels, frame hash, goal text, checklist statuses and string slots.  No
  element ids, bboxes or other ground truth is included.
* Ground truth is served exclusively via :meth:`SynthGuiEnv.get_ground_truth`
  and is consumed only by the scripted oracle and the Jury verifier, which
  run in separate environment instances from policy evaluation.
* Evaluation seeds are chosen by the caller and should be disjoint from any
  tuning seeds; every frame is hashed so divergence is detectable.

Coordinate conventions
----------------------
* Pixel coordinates are ``(x, y)`` floats in ``[0, W] x [0, H]``; element
  rects are half-open ``[x0, y0, x1, y1)``.
* Normalized coordinates use the teacher-native ``norm_0_1000`` space with
  the exact same formulas as ``schema.py`` (:func:`px_to_norm1000`,
  :func:`norm1000_to_px`).
* Dirty regions between consecutive frames are aligned to the 32 px merged
  patch grid with Loom token tiers 32/64/128 and 208-token keyframes,
  mirroring ``schema.align_dirty_bbox`` (:func:`align_dirty_bbox`).

Example
-------
>>> import random
>>> import synth_gui_env as S
>>> env = S.SynthGuiEnv(seed=7)
>>> env.reset()
>>> task = S.make_task(env, "fill_and_submit", random.Random(107))
>>> episode = S.run_oracle_episode(env, task)
>>> episode["oracle_verified"]
True
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

# ---------------------------------------------------------------------------
# Constants (mirroring training/schema.py where noted)
# ---------------------------------------------------------------------------

MERGED_PATCH_PX = 32          # 32x32 px per merged LLM token (schema.py)
TOKEN_ALIGN_MULT = 32         # Loom token alignment multiple (schema.py)
FULL_KEYFRAME_TOKENS = 208    # 384x384 global + 256x256 fovea (schema.py)
DIRTY_RAW_TOKEN_KEYFRAME_THRESHOLD = 128  # raw merged tokens above -> keyframe

STRING_SLOT_NAMES: tuple[str, ...] = tuple(f"$S{i}" for i in range(8))

# HID bitmask - identical mapping to schema.py HID_BITS.
HID_BITS: dict[str, int] = {
    "W": 1 << 0,
    "A": 1 << 1,
    "S": 1 << 2,
    "D": 1 << 3,
    "SHIFT": 1 << 4,
    "SPACE": 1 << 5,
    "R": 1 << 6,
    "CTRL": 1 << 7,
    "ALT": 1 << 8,
    "ENTER": 1 << 9,
    "ESC": 1 << 10,
    "TAB": 1 << 11,
    "BACKSPACE": 1 << 12,
    "LMB": 1 << 13,
    "RMB": 1 << 14,
    "MMB": 1 << 15,
}

DEFAULT_VIEWPORT: tuple[int, int] = (640, 480)
MAX_INPUT_CHARS = 40
SIMULATED_FRAME_MS = 33.0  # 30 fps simulated timestamps (deterministic)

INTERACTIVE_ROLES: frozenset[str] = frozenset({
    "button", "text_input", "tab", "icon", "checkbox", "menu_header", "menu_item",
})

PROVENANCE = "procedural_headless_canvas"  # on schema.py allowlist
SCHEMA_VERSION = "helix-exec-v1"

# ---------------------------------------------------------------------------
# 3x5 bitmap font (each glyph = 5 rows, 3 bits per row, bit 2 = leftmost)
# ---------------------------------------------------------------------------

_FONT_ROWS: dict[str, tuple[int, int, int, int, int]] = {
    "A": (2, 5, 7, 5, 5), "B": (6, 5, 6, 5, 6), "C": (3, 4, 4, 4, 3),
    "D": (6, 5, 5, 5, 6), "E": (7, 4, 6, 4, 7), "F": (7, 4, 6, 4, 4),
    "G": (3, 4, 5, 5, 3), "H": (5, 5, 7, 5, 5), "I": (7, 2, 2, 2, 7),
    "J": (1, 1, 1, 5, 2), "K": (5, 5, 6, 5, 5), "L": (4, 4, 4, 4, 7),
    "M": (5, 7, 7, 5, 5), "N": (5, 7, 5, 5, 5), "O": (2, 5, 5, 5, 2),
    "P": (6, 5, 6, 4, 4), "Q": (2, 5, 5, 6, 3), "R": (6, 5, 6, 5, 5),
    "S": (3, 4, 2, 1, 6), "T": (7, 2, 2, 2, 2), "U": (5, 5, 5, 5, 7),
    "V": (5, 5, 5, 5, 2), "W": (5, 5, 7, 7, 5), "X": (5, 5, 2, 5, 5),
    "Y": (5, 5, 2, 2, 2), "Z": (7, 1, 2, 4, 7),
    "0": (7, 5, 5, 5, 7), "1": (2, 6, 2, 2, 7), "2": (6, 1, 2, 4, 7),
    "3": (6, 1, 2, 1, 6), "4": (5, 5, 7, 1, 1), "5": (7, 4, 6, 1, 6),
    "6": (3, 4, 6, 5, 2), "7": (7, 1, 2, 2, 2), "8": (2, 5, 2, 5, 2),
    "9": (2, 5, 3, 1, 6),
    " ": (0, 0, 0, 0, 0), ".": (0, 0, 0, 0, 2), ",": (0, 0, 0, 2, 4),
    ":": (0, 2, 0, 2, 0), ";": (0, 2, 0, 2, 4), "@": (2, 5, 7, 4, 3),
    "-": (0, 0, 7, 0, 0), "_": (0, 0, 0, 0, 7), "/": (1, 1, 2, 4, 4),
    "+": (0, 2, 7, 2, 0), "!": (2, 2, 2, 0, 2), "?": (6, 1, 2, 0, 2),
    "(": (1, 2, 2, 2, 1), ")": (4, 2, 2, 2, 4), "'": (2, 2, 0, 0, 0),
    "%": (5, 1, 2, 4, 5), "#": (5, 7, 5, 7, 5), "*": (0, 5, 2, 5, 0),
    "=": (0, 7, 0, 7, 0), "<": (1, 2, 4, 2, 1), ">": (4, 2, 1, 2, 4),
    "[": (6, 4, 4, 4, 6), "]": (3, 1, 1, 1, 3),
}


def _build_glyph_pixels() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Precompute (dx, dy) pixel offsets for every glyph (vectorized drawing)."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ch, rows in _FONT_ROWS.items():
        dxs: list[int] = []
        dys: list[int] = []
        for ry, bits in enumerate(rows):
            for rx in range(3):
                if bits & (1 << (2 - rx)):
                    dxs.append(rx)
                    dys.append(ry)
        out[ch] = (np.array(dxs, dtype=np.int64), np.array(dys, dtype=np.int64))
    return out


_GLYPH_PIXELS = _build_glyph_pixels()
FONT_CHARS: frozenset[str] = frozenset(_FONT_ROWS)

# ---------------------------------------------------------------------------
# 8x8 icon bitmaps ("#" = foreground, "." = background)
# ---------------------------------------------------------------------------

ICON_PATTERNS: dict[str, tuple[str, ...]] = {
    "save": (
        "########", "#......#", "#.####.#", "#......#",
        "#.####.#", "#.####.#", "#.####.#", "########",
    ),
    "folder": (
        "........", ".#####..", "#.....#.", "#.....##",
        "#.......", "#.......", "#.......", "########",
    ),
    "search": (
        "..###...", ".#...#..", ".#...#..", ".#...#..",
        "..###...", "...#....", "....#...", ".....#..",
    ),
    "gear": (
        "...#....", "..#.#...", ".#####..", "###.###.",
        ".#####..", "..#.#...", "...#....", "........",
    ),
    "trash": (
        "..####..", "...##...", ".######.", ".#....#.",
        ".#.##.#.", ".#.##.#.", ".#....#.", "..####..",
    ),
    "info": (
        "...##...", "...##...", "........", "..####..",
        "...##...", "...##...", "...##...", "..####..",
    ),
}
ICON_NAMES: tuple[str, ...] = tuple(ICON_PATTERNS)
_ICON_ARRAYS: dict[str, np.ndarray] = {
    name: np.array([[c == "#" for c in row] for row in rows], dtype=bool)
    for name, rows in ICON_PATTERNS.items()
}

ICON_COLORS: tuple[tuple[int, int, int], ...] = (
    (120, 200, 255), (255, 190, 120), (140, 230, 160),
    (230, 140, 180), (200, 200, 120), (160, 170, 255),
)

COLORS: dict[str, tuple[int, int, int]] = {
    "desktop": (36, 39, 46),
    "window": (48, 52, 64),
    "window_border": (84, 90, 108),
    "dialog": (58, 62, 76),
    "title_bar": (60, 65, 80),
    "menu_bar": (52, 56, 68),
    "menu_dropdown": (66, 70, 86),
    "toolbar": (44, 48, 58),
    "tab_strip": (40, 43, 52),
    "tab_active": (48, 52, 64),
    "tab_inactive": (62, 66, 80),
    "input_bg": (28, 30, 38),
    "input_border": (110, 115, 130),
    "button": (70, 78, 96),
    "button_border": (104, 114, 140),
    "status_bar": (42, 45, 55),
    "checkbox_border": (160, 165, 180),
    "check": (90, 200, 120),
    "accent": (90, 160, 250),
    "text": (205, 210, 220),
    "text_bright": (230, 235, 240),
    "text_dim": (150, 155, 165),
}

WINDOW_TITLES: tuple[str, ...] = ("Files", "Editor", "Settings", "Browser", "Notes", "Terminal")
LABEL_POOL: tuple[str, ...] = ("Name", "Email", "Path", "Query", "User", "Host", "File", "Tag")
BUTTON_POOL: tuple[str, ...] = ("OK", "Cancel", "Apply", "Submit", "Search", "Delete", "Refresh")
BUTTON_ACTIONS: dict[str, str] = {
    "Submit": "submit", "Apply": "apply", "OK": "ok", "Cancel": "cancel",
}
MENU_STRUCTURE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("File", ("New", "Open", "Save", "Quit")),
    ("Edit", ("Cut", "Copy", "Paste")),
    ("View", ("Zoom In", "Zoom Out", "Refresh")),
    ("Help", ("About", "Docs")),
)
STATUS_TEXTS: tuple[str, ...] = ("Ready", "Done", "Loading...", "3 items")
CHECKBOX_LABELS: tuple[str, ...] = ("Auto-save", "Enable", "Show hidden")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Rect:
    """Half-open integer pixel rectangle ``[x0, y0, x1, y1)``."""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def center(self) -> tuple[float, float]:
        """Center point as floats (oracle click target)."""
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    def contains(self, x: float, y: float) -> bool:
        """Half-open containment test used by hit testing."""
        return self.x0 <= x < self.x1 and self.y0 <= y < self.y1

    def as_list(self) -> list[int]:
        return [self.x0, self.y0, self.x1, self.y1]


def px_to_norm1000(x_px: float, y_px: float, width: int, height: int) -> tuple[float, float]:
    """Pixel -> 0-1000 normalized coordinates (same formula as schema.py)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid viewport dimensions: {width}x{height}")
    return (x_px / width) * 1000.0, (y_px / height) * 1000.0


def norm1000_to_px(
    x_norm: float, y_norm: float, width: int, height: int, clamp: bool = True
) -> tuple[float, float]:
    """0-1000 normalized -> pixel coordinates (same formula as schema.py)."""
    px = (x_norm / 1000.0) * width
    py = (y_norm / 1000.0) * height
    if clamp:
        px = min(max(px, 0.0), float(max(width - 1, 0)))
        py = min(max(py, 0.0), float(max(height - 1, 0)))
    return px, py


def align_dirty_bbox(
    bbox: list[int] | tuple[int, int, int, int],
    viewport_w: int,
    viewport_h: int,
    align: int = MERGED_PATCH_PX,
    min_tokens: int = TOKEN_ALIGN_MULT,
) -> dict[str, Any]:
    """Pad a pixel dirty bbox to 32 px multiples and a Loom token tier.

    Mirrors ``schema.align_dirty_bbox`` exactly: raw merged-token counts above
    ``DIRTY_RAW_TOKEN_KEYFRAME_THRESHOLD`` (128) become a 208-token keyframe,
    otherwise the token count is rounded up to a multiple of 32 (min 32).
    """
    x0, y0, x1, y1 = [int(v) for v in bbox]
    x0 = max(0, min(x0, viewport_w))
    y0 = max(0, min(y0, viewport_h))
    x1 = max(x0, min(x1, viewport_w))
    y1 = max(y0, min(y1, viewport_h))

    if x1 <= x0 or y1 <= y0:
        return {
            "bbox_px": [0, 0, 0, 0],
            "patch_coords": [0, 0, 0, 0],
            "merged_tokens": 0,
            "padded_tokens": min_tokens,
            "is_keyframe": False,
        }

    ax0 = (x0 // align) * align
    ay0 = (y0 // align) * align
    ax1 = min(viewport_w, ((x1 + align - 1) // align) * align)
    ay1 = min(viewport_h, ((y1 + align - 1) // align) * align)

    gw = max(1, (ax1 - ax0 + align - 1) // align)
    gh = max(1, (ay1 - ay0 + align - 1) // align)
    raw_tokens = gw * gh

    if raw_tokens > DIRTY_RAW_TOKEN_KEYFRAME_THRESHOLD:
        padded_tokens = FULL_KEYFRAME_TOKENS
        is_keyframe = True
    else:
        padded_tokens = max(
            min_tokens,
            ((raw_tokens + TOKEN_ALIGN_MULT - 1) // TOKEN_ALIGN_MULT) * TOKEN_ALIGN_MULT,
        )
        is_keyframe = False

    return {
        "bbox_px": [ax0, ay0, ax1, ay1],
        "patch_coords": [ax0 // align, ay0 // align, ax1 // align, ay1 // align],
        "merged_tokens": raw_tokens,
        "padded_tokens": padded_tokens,
        "is_keyframe": is_keyframe,
    }


def frame_hash(frame: np.ndarray) -> str:
    """Stable 16-hex-char SHA-1 hash of a uint8 RGB frame."""
    return hashlib.sha1(np.ascontiguousarray(frame).tobytes()).hexdigest()[:16]


def text_width(text: str, scale: int = 1) -> int:
    """Rendered width of ``text`` in pixels (3x5 font, 1 px spacing, ``scale``)."""
    if not text:
        return 0
    return len(text) * 4 * scale - scale


# ---------------------------------------------------------------------------
# Element / scene model
# ---------------------------------------------------------------------------

@dataclass
class Element:
    """One node of the ground-truth UI element tree.

    Dynamic state (``visible``, ``focused``, ``checked``, ``content``) lives on
    the element so the GT export always reflects the current environment state.
    """

    element_id: str
    role: str
    rect: Rect
    text: str = ""
    parent_id: str | None = None
    z: int = 0
    visible: bool = True
    enabled: bool = True
    focused: bool = False
    checked: bool = False
    content: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, viewport: tuple[int, int]) -> dict[str, Any]:
        """JSON-serializable GT record with px and norm1000 centers."""
        cx, cy = self.rect.center()
        nx, ny = px_to_norm1000(cx, cy, viewport[0], viewport[1])
        return {
            "element_id": self.element_id,
            "role": self.role,
            "bbox_px": self.rect.as_list(),
            "center_px": [cx, cy],
            "center_norm1000": [min(max(nx, 0.0), 1000.0), min(max(ny, 0.0), 1000.0)],
            "text": self.text,
            "content": self.content,
            "visible": self.visible,
            "enabled": self.enabled,
            "focused": self.focused,
            "checked": self.checked,
            "parent_id": self.parent_id,
            "z": self.z,
            "meta": dict(self.meta),
        }


# ---------------------------------------------------------------------------
# Rendering primitives (pure numpy)
# ---------------------------------------------------------------------------

def _clip(rect: Rect, w: int, h: int) -> tuple[int, int, int, int]:
    return (
        max(0, rect.x0), max(0, rect.y0),
        min(w, rect.x1), min(h, rect.y1),
    )


def fill_rect(img: np.ndarray, rect: Rect, color: tuple[int, int, int]) -> None:
    """Fill ``rect`` with an RGB color, clipped to the canvas."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _clip(rect, w, h)
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = color


def draw_border(img: np.ndarray, rect: Rect, color: tuple[int, int, int], t: int = 1) -> None:
    """Draw a ``t``-pixel border inside ``rect``."""
    fill_rect(img, Rect(rect.x0, rect.y0, rect.x1, rect.y0 + t), color)
    fill_rect(img, Rect(rect.x0, rect.y1 - t, rect.x1, rect.y1), color)
    fill_rect(img, Rect(rect.x0, rect.y0, rect.x0 + t, rect.y1), color)
    fill_rect(img, Rect(rect.x1 - t, rect.y0, rect.x1, rect.y1), color)


def draw_text(
    img: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int],
    clip: Rect | tuple[int, int, int, int] | None = None,
) -> None:
    """Draw ``text`` with the built-in 3x5 font (uppercase-mapped, vectorized).

    Unknown characters render as ``?``.  ``clip`` optionally restricts drawing
    to a sub-rectangle (used to keep input text inside its field).
    """
    h, w = img.shape[:2]
    if clip is None:
        cx0, cy0, cx1, cy1 = 0, 0, w, h
    elif isinstance(clip, Rect):
        cx0, cy0, cx1, cy1 = _clip(clip, w, h)
    else:
        cx0, cy0, cx1, cy1 = clip
    cursor = x
    for ch in text:
        dxs, dys = _GLYPH_PIXELS.get(ch.upper(), _GLYPH_PIXELS["?"])
        xs = cursor + dxs
        ys = y + dys
        valid = (xs >= cx0) & (xs < cx1) & (ys >= cy0) & (ys < cy1)
        if valid.any():
            img[ys[valid], xs[valid]] = color
        cursor += 4


def draw_icon(img: np.ndarray, rect: Rect, pattern: str, color: tuple[int, int, int]) -> None:
    """Draw an 8x8 icon pattern nearest-neighbor scaled to ``rect`` (square)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _clip(rect, w, h)
    if x1 <= x0 or y1 <= y0:
        return
    arr = _ICON_ARRAYS.get(pattern, _ICON_ARRAYS["info"])
    size = rect.width
    idx = (np.arange(size) * 8) // max(size, 1)
    mask = arr[idx][:, idx]
    sub = img[y0:y1, x0:x1]
    m = mask[: sub.shape[0], : sub.shape[1]]
    sub[m] = color


def _draw_element(img: np.ndarray, el: Element, env: "SynthGuiEnv") -> None:
    """Render a single element according to its role."""
    r = el.rect
    role = el.role
    if role == "desktop":
        return  # background already filled by render()
    if role == "window":
        fill_rect(img, r, COLORS["window"])
        draw_border(img, r, COLORS["window_border"])
    elif role == "dialog":
        fill_rect(img, r, COLORS["dialog"])
        draw_border(img, r, COLORS["window_border"])
    elif role == "title_bar":
        fill_rect(img, r, COLORS["title_bar"])
        draw_text(img, r.x0 + 4, r.y0 + 6, el.text, COLORS["text_bright"], clip=r)
    elif role == "menu_bar":
        fill_rect(img, r, COLORS["menu_bar"])
    elif role == "menu_header":
        fill_rect(img, r, COLORS["menu_bar"])
        if env.open_menu == el.element_id:
            fill_rect(img, Rect(r.x0, r.y1 - 2, r.x1, r.y1), COLORS["accent"])
        draw_text(img, r.x0 + 5, r.y0 + 4, el.text, COLORS["text"], clip=r)
    elif role == "menu_item":
        fill_rect(img, r, COLORS["menu_dropdown"])
        draw_border(img, r, COLORS["window_border"])
        draw_text(img, r.x0 + 6, r.y0 + 4, el.text, COLORS["text_bright"], clip=r)
    elif role == "toolbar":
        fill_rect(img, r, COLORS["toolbar"])
    elif role == "icon":
        draw_icon(img, r, el.meta.get("icon", "info"), el.meta.get("color", ICON_COLORS[0]))
    elif role == "tab_strip":
        fill_rect(img, r, COLORS["tab_strip"])
    elif role == "tab":
        active = bool(el.meta.get("active"))
        fill_rect(img, r, COLORS["tab_active"] if active else COLORS["tab_inactive"])
        if active:
            fill_rect(img, Rect(r.x0, r.y0, r.x1, r.y0 + 2), COLORS["accent"])
        draw_text(
            img, r.x0 + 6, r.y0 + 5, el.text,
            COLORS["text_bright"] if active else COLORS["text_dim"], clip=r,
        )
    elif role == "label":
        draw_text(img, r.x0, r.y0 + 2, el.text, COLORS["text"], clip=r)
    elif role == "text_input":
        fill_rect(img, r, COLORS["input_bg"])
        draw_border(img, r, COLORS["accent"] if el.focused else COLORS["input_border"])
        inner = Rect(r.x0 + 1, r.y0 + 1, r.x1 - 1, r.y1 - 1)
        if el.content:
            draw_text(img, r.x0 + 3, r.y0 + 5, el.content, COLORS["text_bright"], clip=inner)
        if el.focused:
            cursor_x = r.x0 + 3 + text_width(el.content)
            if cursor_x < r.x1 - 2:
                fill_rect(img, Rect(cursor_x, r.y0 + 4, cursor_x + 1, r.y1 - 4), COLORS["accent"])
    elif role == "checkbox":
        fill_rect(img, r, COLORS["input_bg"])
        draw_border(img, r, COLORS["checkbox_border"])
        if el.checked:
            fill_rect(img, Rect(r.x0 + 2, r.y0 + 2, r.x1 - 2, r.y1 - 2), COLORS["check"])
    elif role == "button":
        fill_rect(img, r, COLORS["button"])
        draw_border(img, r, COLORS["button_border"])
        tw = text_width(el.text)
        tx = r.x0 + max(3, (r.width - tw) // 2)
        draw_text(img, tx, r.y0 + 5, el.text, COLORS["text_bright"], clip=r)
    elif role == "status_bar":
        fill_rect(img, r, COLORS["status_bar"])
        draw_text(img, r.x0 + 4, r.y0 + 4, el.text, COLORS["text_dim"], clip=r)


# ---------------------------------------------------------------------------
# Procedural scene generation
# ---------------------------------------------------------------------------

def generate_scene(rng: random.Random, width: int, height: int) -> list[Element]:
    """Generate a deterministic desktop scene from ``rng``.

    Layout guarantees (relied upon by the task generators):

    * Window ``w0`` is the topmost window (highest z among windows), so its
      elements are never occluded by other windows.
    * ``w0`` has >= 2 tabs; tab 0 has exactly 2 required text inputs, one
      checkbox, and the buttons ``Submit``/``Apply``/``Cancel`` in that order.
    * Every window has the menu headers File/Edit/View/Help, and Help contains
      an ``About`` item that opens a modal dialog.
    * A modal dialog element set (``dlg.*``) exists but starts hidden.
    * Toolbar icons come in sizes 8/12/16 px (the "tiny <25px" regime that
      dominates ScreenSpot-Pro failures in the v10 forensics).
    """
    elements: list[Element] = []

    def add(el: Element) -> Element:
        elements.append(el)
        return el

    add(Element("desktop", "desktop", Rect(0, 0, width, height), z=0))

    n_windows = rng.randint(1, 3)
    titles = rng.sample(WINDOW_TITLES, n_windows)
    for wi in range(n_windows):
        # w0 gets the highest window z-band so it is never occluded.
        base = 10 + (n_windows - 1 - wi) * 10
        forced = wi == 0
        ww = rng.randint(280, min(430, width - 10))
        wh = rng.randint(260, min(350, height - 10))
        wx = rng.randint(0, width - ww)
        wy = rng.randint(0, height - wh)
        win_id = f"w{wi}"

        add(Element(win_id, "window", Rect(wx, wy, wx + ww, wy + wh), z=base, meta={"win": wi}))
        add(Element(f"{win_id}.title", "title_bar", Rect(wx, wy, wx + ww, wy + 18),
                   text=titles[wi], parent_id=win_id, z=base + 1, meta={"win": wi}))

        # Menu bar + headers + (initially hidden) dropdown items.
        add(Element(f"{win_id}.menubar", "menu_bar", Rect(wx, wy + 18, wx + ww, wy + 32),
                   parent_id=win_id, z=base + 1, meta={"win": wi}))
        mx = wx + 4
        for hi, (hname, items) in enumerate(MENU_STRUCTURE):
            hw = text_width(hname) + 10
            hdr_id = f"{win_id}.menu{hi}"
            add(Element(hdr_id, "menu_header", Rect(mx, wy + 18, mx + hw, wy + 32),
                       text=hname, parent_id=f"{win_id}.menubar", z=base + 2,
                       meta={"win": wi, "header_index": hi}))
            iw = max([text_width(t) for t in items] + [40]) + 12
            for ji, item in enumerate(items):
                add(Element(f"{hdr_id}.item{ji}", "menu_item",
                           Rect(mx, wy + 32 + ji * 14, mx + iw, wy + 32 + (ji + 1) * 14),
                           text=item, parent_id=hdr_id, z=95, visible=False,
                           meta={"win": wi, "command": "about" if item == "About" else "noop"}))
            mx += hw + 2

        # Toolbar with tiny icons.
        add(Element(f"{win_id}.toolbar", "toolbar", Rect(wx, wy + 32, wx + ww, wy + 52),
                   parent_id=win_id, z=base + 1, meta={"win": wi}))
        ix = wx + 6
        for k in range(rng.randint(3, 6)):
            size = rng.choice([8, 12, 16])
            if ix + size > wx + ww - 4:
                break
            name = rng.choice(ICON_NAMES)
            add(Element(f"{win_id}.icon{k}", "icon",
                       Rect(ix, wy + 32 + (20 - size) // 2, ix + size, wy + 32 + (20 - size) // 2 + size),
                       text=name, parent_id=f"{win_id}.toolbar", z=base + 2,
                       meta={"win": wi, "icon": name, "color": rng.choice(ICON_COLORS)}))
            ix += size + 6

        # Tab strip (26 px tall tabs -> non-tiny click targets).
        n_tabs = rng.randint(2, 4) if forced else rng.randint(1, 3)
        tab_y0, tab_y1 = wy + 52, wy + 78
        add(Element(f"{win_id}.tabstrip", "tab_strip", Rect(wx, tab_y0, wx + ww, tab_y1),
                   parent_id=win_id, z=base + 1, meta={"win": wi}))
        tab_w = min(72, (ww - 8) // n_tabs)
        for t in range(n_tabs):
            tx = wx + 4 + t * tab_w
            add(Element(f"{win_id}.tab{t}", "tab", Rect(tx, tab_y0, tx + tab_w - 2, tab_y1),
                       text=f"Tab{t + 1}", parent_id=f"{win_id}.tabstrip", z=base + 2,
                       meta={"win": wi, "tab_index": t, "active": t == 0}))

        # Per-tab content: form rows (label + text input), checkbox, buttons.
        cx0, cy0 = wx + 6, wy + 74
        cx1, cy1 = wx + ww - 6, wy + wh - 20
        content_h = cy1 - cy0
        for t in range(n_tabs):
            tab_forced = forced and t == 0
            if tab_forced:
                n_rows = 2
            else:
                max_rows = max(1, (content_h - 62) // 24)
                n_rows = rng.randint(1, min(3, max_rows))
            labels = rng.sample(LABEL_POOL, n_rows)
            for r in range(n_rows):
                ry = cy0 + 4 + r * 24
                add(Element(f"{win_id}.tab{t}.label{r}", "label",
                           Rect(cx0, ry, cx0 + 56, ry + 12), text=labels[r],
                           parent_id=f"{win_id}.tab{t}", z=base + 2, visible=t == 0,
                           meta={"win": wi, "tab": t}))
                add(Element(f"{win_id}.tab{t}.input{r}", "text_input",
                           Rect(cx0 + 60, ry - 2, cx0 + 60 + 130, ry + 14),
                           parent_id=f"{win_id}.tab{t}", z=base + 2, visible=t == 0,
                           meta={"win": wi, "tab": t,
                                 "required": True if tab_forced else rng.random() < 0.6}))
            y_after_rows = cy0 + 4 + n_rows * 24
            has_check = True if tab_forced else (rng.random() < 0.6)
            if has_check and y_after_rows + 10 <= cy1 - 22:
                cb_label = "Enable" if tab_forced else rng.choice(CHECKBOX_LABELS)
                add(Element(f"{win_id}.tab{t}.check", "checkbox",
                           Rect(cx0, y_after_rows + 2, cx0 + 10, y_after_rows + 12),
                           parent_id=f"{win_id}.tab{t}", z=base + 2, visible=t == 0,
                           checked=rng.random() < 0.5, meta={"win": wi, "tab": t}))
                add(Element(f"{win_id}.tab{t}.checklabel", "label",
                           Rect(cx0 + 14, y_after_rows + 1,
                                cx0 + 14 + text_width(cb_label), y_after_rows + 13),
                           text=cb_label, parent_id=f"{win_id}.tab{t}", z=base + 2,
                           visible=t == 0, meta={"win": wi, "tab": t}))
                y_buttons = y_after_rows + 20
            else:
                y_buttons = y_after_rows + 4
            if tab_forced:
                btn_texts = ["Submit", "Apply", "Cancel"]
            else:
                btn_texts = [rng.choice(BUTTON_POOL) for _ in range(rng.randint(1, 3))]
            bx = cx0
            for b, btext in enumerate(btn_texts):
                bw = text_width(btext) + 16
                if bx + bw > cx1:
                    break
                add(Element(f"{win_id}.tab{t}.btn{b}", "button",
                           Rect(bx, y_buttons, bx + bw, y_buttons + 16), text=btext,
                           parent_id=f"{win_id}.tab{t}", z=base + 2, visible=t == 0,
                           meta={"win": wi, "tab": t,
                                 "action": BUTTON_ACTIONS.get(btext, "noop")}))
                bx += bw + 6

        add(Element(f"{win_id}.status", "status_bar",
                   Rect(wx, wy + wh - 14, wx + ww, wy + wh),
                   text=rng.choice(STATUS_TEXTS), parent_id=win_id, z=base + 1,
                   meta={"win": wi}))

    # Modal dialog element set (hidden until a task/action opens it).
    dw, dh = 220, 120
    dx, dy = (width - dw) // 2, (height - dh) // 2
    add(Element("dlg", "dialog", Rect(dx, dy, dx + dw, dy + dh), z=100, visible=False,
               meta={"group": "dlg"}))
    add(Element("dlg.title", "title_bar", Rect(dx, dy, dx + dw, dy + 18), text="Dialog",
               parent_id="dlg", z=101, visible=False, meta={"group": "dlg"}))
    add(Element("dlg.msg", "label", Rect(dx + 10, dy + 30, dx + dw - 10, dy + 46), text="",
               parent_id="dlg", z=101, visible=False, meta={"group": "dlg"}))
    add(Element("dlg.btn.ok", "button", Rect(dx + dw - 150, dy + dh - 24, dx + dw - 90, dy + dh - 8),
               text="OK", parent_id="dlg", z=101, visible=False,
               meta={"group": "dlg", "action": "dlg_ok"}))
    add(Element("dlg.btn.cancel", "button", Rect(dx + dw - 84, dy + dh - 24, dx + dw - 10, dy + dh - 8),
               text="Cancel", parent_id="dlg", z=101, visible=False,
               meta={"group": "dlg", "action": "dlg_cancel"}))
    return elements


# ---------------------------------------------------------------------------
# Tasks, conditions and oracles
# ---------------------------------------------------------------------------

@dataclass
class Condition:
    """A single Jury-checkable goal condition evaluated against env state."""

    text: str
    check: Callable[["SynthGuiEnv"], bool]


@dataclass
class Task:
    """A scripted task: goal text, Jury conditions and the oracle action list.

    Oracle click actions reference ``target_element_id``; the environment
    resolves the current element center at execution time, so oracles stay
    valid across state changes (e.g. a dialog that appears mid-episode).
    """

    task_id: str
    task_type: str
    goal: str
    conditions: list[Condition]
    oracle: list[dict[str, Any]]
    max_steps: int = 12


def _gen_fill_and_submit(env: "SynthGuiEnv", rng: random.Random) -> Task:
    name = rng.choice(["Alice", "Bob", "Carol", "David", "Erin"])
    email = f"{name.lower()}@example.com"
    in0 = env.by_id["w0.tab0.input0"]
    in1 = env.by_id["w0.tab0.input1"]
    submit = env.by_id["w0.tab0.btn0"]  # forced button order: Submit, Apply, Cancel
    ok = env.by_id["dlg.btn.ok"]
    conditions = [
        Condition(f"name input holds '{name}'",
                  lambda e: e.by_id[in0.element_id].content == name),
        Condition(f"email input holds '{email}'",
                  lambda e: e.by_id[in1.element_id].content == email),
        Condition("form submitted via confirm dialog",
                  lambda e: e.flags.get("submitted") is True),
    ]
    oracle = [
        {"type": "click", "target_element_id": in0.element_id},
        {"type": "type", "text": name, "slot": "$S0"},
        {"type": "click", "target_element_id": in1.element_id},
        {"type": "type", "text": email, "slot": "$S1"},
        {"type": "click", "target_element_id": submit.element_id},
        {"type": "click", "target_element_id": ok.element_id},
    ]
    return Task(
        task_id=f"fill_and_submit:{name}",
        task_type="fill_and_submit",
        goal=f"Fill the form on Tab 1: set Name to '{name}' and Email to '{email}', "
             f"then click Submit and confirm the dialog.",
        conditions=conditions,
        oracle=oracle,
        max_steps=10,
    )


def _gen_menu_about(env: "SynthGuiEnv", rng: random.Random) -> Task:
    header = env.by_id["w0.menu3"]  # Help
    about = env.by_id["w0.menu3.item0"]  # About
    ok = env.by_id["dlg.btn.ok"]
    conditions = [
        Condition("Help > About dialog was opened",
                  lambda e: e.flags.get("about_seen") is True),
        Condition("dialog dismissed with OK",
                  lambda e: e.flags.get("about_ack") is True and e.dialog_kind is None),
    ]
    oracle = [
        {"type": "click", "target_element_id": header.element_id},
        {"type": "click", "target_element_id": about.element_id},
        {"type": "click", "target_element_id": ok.element_id},
    ]
    return Task(
        task_id="menu_about",
        task_type="menu_about",
        goal="Open the Help menu, click About, then dismiss the dialog with OK.",
        conditions=conditions,
        oracle=oracle,
        max_steps=8,
    )


def _gen_tab_button(env: "SynthGuiEnv", rng: random.Random) -> Task:
    tab = env.by_id["w0.tab1"]
    btn = env.by_id["w0.tab1.btn0"]
    conditions = [
        Condition("Tab 2 is active",
                  lambda e: e.active_tab.get(0) == 1),
        Condition(f"button '{btn.text}' on Tab 2 clicked",
                  lambda e: e.flags.get(f"clicked:{btn.element_id}") is True),
    ]
    oracle = [
        {"type": "click", "target_element_id": tab.element_id},
        {"type": "click", "target_element_id": btn.element_id},
    ]
    return Task(
        task_id=f"tab_button:{btn.text}",
        task_type="tab_button",
        goal=f"Switch to Tab 2 and click its '{btn.text}' button.",
        conditions=conditions,
        oracle=oracle,
        max_steps=8,
    )


def _gen_toggle_checkbox(env: "SynthGuiEnv", rng: random.Random) -> Task:
    cb = env.by_id["w0.tab0.check"]
    label = env.by_id["w0.tab0.checklabel"].text
    apply_btn = env.by_id["w0.tab0.btn1"]  # forced order: Submit, Apply, Cancel
    target = not cb.checked
    conditions = [
        Condition(f"checkbox '{label}' is {'checked' if target else 'unchecked'}",
                  lambda e: e.by_id[cb.element_id].checked == target),
        Condition("Apply button clicked",
                  lambda e: e.flags.get(f"clicked:{apply_btn.element_id}") is True),
    ]
    oracle = [
        {"type": "click", "target_element_id": cb.element_id},
        {"type": "click", "target_element_id": apply_btn.element_id},
    ]
    return Task(
        task_id=f"toggle_checkbox:{'on' if target else 'off'}",
        task_type="toggle_checkbox",
        goal=f"Set the '{label}' checkbox to {'checked' if target else 'unchecked'} "
             f"and click Apply.",
        conditions=conditions,
        oracle=oracle,
        max_steps=8,
    )


TASK_GENERATORS: dict[str, Callable[["SynthGuiEnv", random.Random], Task]] = {
    "fill_and_submit": _gen_fill_and_submit,
    "menu_about": _gen_menu_about,
    "tab_button": _gen_tab_button,
    "toggle_checkbox": _gen_toggle_checkbox,
}
TASK_TYPES: tuple[str, ...] = tuple(TASK_GENERATORS)


def make_task(env: "SynthGuiEnv", task_type: str, rng: random.Random) -> Task:
    """Build a task of ``task_type`` against the env's current scene."""
    if task_type not in TASK_GENERATORS:
        raise ValueError(f"unknown task_type {task_type!r}; choose from {TASK_TYPES}")
    return TASK_GENERATORS[task_type](env, rng)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class SynthGuiEnv:
    """Deterministic synthetic desktop GUI environment (pure CPU, no X11).

    Parameters
    ----------
    viewport:
        ``(width, height)`` of the rendered desktop in pixels.
    seed:
        Master seed; :meth:`reset` re-derives the whole scene from it.

    Notes
    -----
    * :meth:`observe` is the policy-safe observation (pixels + task text only).
    * :meth:`get_ground_truth` exposes the full element tree for oracles and
      Jury verifiers only.
    * :meth:`step` accepts actions:
      ``{"type": "click", "x": px, "y": px}`` (optionally
      ``"coord_space": "norm1000"``), ``{"type": "click",
      "target_element_id": ...}`` (oracle privilege: resolves the GT center),
      ``{"type": "type", "text": ..., "slot": "$S0"}``,
      ``{"type": "key", "key": "TAB"|"ENTER"|"ESC"|"BACKSPACE"}`` and
      ``{"type": "wait"}``.
    """

    def __init__(self, viewport: tuple[int, int] = DEFAULT_VIEWPORT, seed: int = 0) -> None:
        self.viewport = (int(viewport[0]), int(viewport[1]))
        self.seed = int(seed)
        self._last_frame: np.ndarray | None = None
        self._last_frame_hash: str = ""
        self.reset(self.seed)

    # -- lifecycle ---------------------------------------------------------

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        """Regenerate the scene from ``seed`` (or the current seed) and return obs."""
        if seed is not None:
            self.seed = int(seed)
        rng = random.Random(self.seed)
        self.elements: list[Element] = generate_scene(rng, *self.viewport)
        self.by_id: dict[str, Element] = {e.element_id: e for e in self.elements}
        wins = sorted({e.meta["win"] for e in self.elements if "win" in e.meta})
        self.active_tab: dict[int, int] = {wi: 0 for wi in wins}
        self.open_menu: str | None = None
        self.dialog_kind: str | None = None
        self.pending_submit = False
        self.flags: dict[str, Any] = {}
        self.string_slots: dict[str, str] = {name: "" for name in STRING_SLOT_NAMES}
        self.task: Task | None = None
        self.checklist: list[dict[str, str]] = []
        self.step_count = 0
        self.invalid_actions = 0
        self.ineffective_clicks = 0
        self.last_clicked: str | None = None
        self._last_frame = None
        self._last_frame_hash = ""
        return self.observe()

    def set_task(self, task: Task) -> None:
        """Attach a task; builds the checklist and evaluates initial conditions."""
        self.task = task
        self.checklist = [{"text": c.text, "status": "pending"} for c in task.conditions]
        for i, cond in enumerate(task.conditions):
            if cond.check(self):
                self.checklist[i]["status"] = "done"

    # -- observations --------------------------------------------------------

    def render(self) -> np.ndarray:
        """Render the current state to a ``(H, W, 3)`` uint8 RGB frame."""
        w, h = self.viewport
        img = np.empty((h, w, 3), dtype=np.uint8)
        img[:] = COLORS["desktop"]
        for el in sorted(self.elements, key=lambda e: e.z):
            if el.visible:
                _draw_element(img, el, self)
        self._last_frame = img
        self._last_frame_hash = frame_hash(img)
        return img

    @property
    def last_frame_hash(self) -> str:
        """Hash of the most recent :meth:`render` call ('' before first render)."""
        return self._last_frame_hash

    def observe(self, frame: np.ndarray | None = None) -> dict[str, Any]:
        """Policy-safe observation: pixels + task text, never ground truth."""
        if frame is None:
            frame = self.render()
        if frame is self._last_frame:
            fh = self._last_frame_hash
        else:
            fh = frame_hash(frame)
        return {
            "pixels": frame,
            "frame_hash": fh,
            "goal": self.task.goal if self.task else "",
            "checklist": [dict(c) for c in self.checklist],
            "string_slots": dict(self.string_slots),
            "step_count": self.step_count,
        }

    def get_ground_truth(self) -> dict[str, Any]:
        """Full ground-truth element tree (oracle/Jury use only, never policies)."""
        focused = next((e.element_id for e in self.elements if e.focused), None)
        return {
            "viewport": [self.viewport[0], self.viewport[1]],
            "seed": self.seed,
            "elements": [e.to_dict(self.viewport) for e in self.elements],
            "active_tabs": {str(k): v for k, v in self.active_tab.items()},
            "open_menu": self.open_menu,
            "dialog_kind": self.dialog_kind,
            "focused_element_id": focused,
        }

    def checklist_cursor(self) -> int:
        """Index of the first non-done checklist item (len if all done)."""
        for i, c in enumerate(self.checklist):
            if c["status"] != "done":
                return i
        return len(self.checklist)

    # -- hit testing ---------------------------------------------------------

    def hit_test(self, x: float, y: float) -> Element | None:
        """Topmost visible element containing ``(x, y)`` (max z, then tree order).

        While a modal dialog is open, only dialog elements are hit-testable.
        """
        best: Element | None = None
        best_key: tuple[int, int] = (-1, -1)
        for idx, el in enumerate(self.elements):
            if not el.visible or not el.enabled:
                continue
            if self.dialog_kind is not None and el.meta.get("group") != "dlg":
                continue
            if el.rect.contains(x, y):
                key = (el.z, idx)
                if key > best_key:
                    best_key = key
                    best = el
        return best

    def _focused_input(self) -> Element | None:
        return next((e for e in self.elements if e.role == "text_input" and e.focused), None)

    # -- state mutators ------------------------------------------------------

    def _open_menu(self, header: Element) -> None:
        self._close_menu()
        for el in self.elements:
            if el.role == "menu_item" and el.parent_id == header.element_id:
                el.visible = True
        self.open_menu = header.element_id

    def _close_menu(self) -> None:
        for el in self.elements:
            if el.role == "menu_item" and el.visible:
                el.visible = False
        self.open_menu = None

    def _open_dialog(self, kind: str, message: str) -> None:
        self.dialog_kind = kind
        for el in self.elements:
            if el.meta.get("group") == "dlg":
                el.visible = True
        self.by_id["dlg.msg"].text = message

    def _close_dialog(self) -> None:
        for el in self.elements:
            if el.meta.get("group") == "dlg":
                el.visible = False
        self.dialog_kind = None

    def _do_submit(self, win: int, tab: int) -> None:
        inputs = [
            e for e in self.elements
            if e.role == "text_input" and e.meta.get("win") == win and e.meta.get("tab") == tab
        ]
        required = [e for e in inputs if e.meta.get("required")]
        if required and all(e.content.strip() for e in required):
            self.pending_submit = True
            self._open_dialog("confirm", "Submit form?")
        else:
            self.pending_submit = False
            self._open_dialog("error", "Missing required fields")

    def _apply_click(self, hit: Element, info: dict[str, Any]) -> None:
        role = hit.role
        self.last_clicked = hit.element_id
        if role in INTERACTIVE_ROLES:
            info["effective"] = True
        else:
            self.ineffective_clicks += 1

        # Clicking anywhere except the open menu's items closes the menu.
        if self.open_menu is not None and role != "menu_item" and hit.element_id != self.open_menu:
            self._close_menu()

        if role == "menu_header":
            if self.open_menu == hit.element_id:
                self._close_menu()
            else:
                self._open_menu(hit)
        elif role == "menu_item":
            self.flags[f"menu:{hit.text}"] = True
            self._close_menu()
            if hit.meta.get("command") == "about":
                self.flags["about_seen"] = True
                self._open_dialog("about", "SynthApp 1.0")
        elif role == "tab":
            wi = hit.meta["win"]
            t = hit.meta["tab_index"]
            self.active_tab[wi] = t
            for el in self.elements:
                if el.meta.get("win") == wi and "tab" in el.meta:
                    el.visible = el.meta["tab"] == t
                if el.role == "tab" and el.meta.get("win") == wi:
                    el.meta["active"] = el.meta.get("tab_index") == t
        elif role == "text_input":
            for el in self.elements:
                if el.role == "text_input":
                    el.focused = False
            hit.focused = True
        elif role == "checkbox":
            hit.checked = not hit.checked
        elif role == "button":
            self.flags[f"clicked:{hit.element_id}"] = True
            action = hit.meta.get("action", "noop")
            if action == "submit":
                self._do_submit(hit.meta["win"], hit.meta["tab"])
            elif action == "apply":
                self.flags["applied"] = True
            elif action == "dlg_ok":
                kind = self.dialog_kind
                if kind == "confirm" and self.pending_submit:
                    self.flags["submitted"] = True
                    info["reversible"] = False  # form submission is irreversible
                elif kind == "about":
                    self.flags["about_ack"] = True
                self._close_dialog()
                self.pending_submit = False
            elif action == "dlg_cancel":
                self._close_dialog()
                self.pending_submit = False
        elif role == "icon":
            self.flags[f"clicked:{hit.element_id}"] = True
        # decorative roles (window/title/menu_bar/toolbar/status/label/desktop): no-op

    def _apply_key(self, key: str, info: dict[str, Any]) -> None:
        if key == "ESC":
            if self.open_menu is not None:
                self._close_menu()
                info["effective"] = True
            elif self.dialog_kind is not None:
                self._close_dialog()
                self.pending_submit = False
                info["effective"] = True
        elif key == "ENTER":
            if self.dialog_kind is not None:
                self._apply_click(self.by_id["dlg.btn.ok"], info)
                info["effective"] = True
            else:
                focused = self._focused_input()
                if focused is not None:
                    win, tab = focused.meta["win"], focused.meta["tab"]
                    btn = next(
                        (e for e in self.elements
                         if e.role == "button" and e.meta.get("win") == win
                         and e.meta.get("tab") == tab and e.meta.get("action") == "submit"),
                        None,
                    )
                    if btn is not None:
                        self._apply_click(btn, info)
                        info["effective"] = True
        elif key == "TAB":
            inputs = sorted(
                (e for e in self.elements if e.role == "text_input" and e.visible),
                key=lambda e: e.element_id,
            )
            if inputs:
                cur = self._focused_input()
                idx = inputs.index(cur) if cur in inputs else -1
                nxt = inputs[(idx + 1) % len(inputs)]
                for el in self.elements:
                    if el.role == "text_input":
                        el.focused = False
                nxt.focused = True
                info["effective"] = True
        elif key == "BACKSPACE":
            focused = self._focused_input()
            if focused is not None and focused.content:
                focused.content = focused.content[:-1]
                info["effective"] = True

    # -- stepping ------------------------------------------------------------

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        """Apply one action; returns an info dict (reward, done, targets, flags).

        Reward: +1.0 per newly satisfied Jury condition, +1.0 completion bonus
        when all conditions hold, -0.05 per invalid action.
        """
        info: dict[str, Any] = {
            "invalid": False, "effective": False, "newly_completed": [],
            "done": False, "reversible": True, "target_xy": None,
            "target_element_id": None, "target_bbox_px": None,
            "hit_element_id": None, "action_kind": "wait",
            "hid_bitmask": 0, "type_slot": None, "intended_hit": None,
            "reward": 0.0,
        }
        atype = action.get("type", "wait")

        if atype == "click":
            info["action_kind"] = "click"
            info["hid_bitmask"] = HID_BITS["LMB"]
            if "target_element_id" in action:
                el = self.by_id[action["target_element_id"]]
                x, y = el.rect.center()
                info["target_element_id"] = el.element_id
                info["target_bbox_px"] = el.rect.as_list()
            else:
                x, y = float(action["x"]), float(action["y"])
                if action.get("coord_space") == "norm1000":
                    x, y = norm1000_to_px(x, y, *self.viewport)
            raw_x, raw_y = x, y
            if "intended_element_id" in action:
                tgt = self.by_id.get(action["intended_element_id"])
                info["intended_hit"] = bool(tgt is not None and tgt.rect.contains(raw_x, raw_y))
            vw, vh = self.viewport
            if not (0.0 <= x <= vw and 0.0 <= y <= vh):
                info["invalid"] = True
                x = min(max(x, 0.0), float(vw))
                y = min(max(y, 0.0), float(vh))
            info["target_xy"] = [float(x), float(y)]
            hit = self.hit_test(x, y)
            info["hit_element_id"] = hit.element_id if hit is not None else None
            if self.dialog_kind is not None and (hit is None or hit.meta.get("group") != "dlg"):
                info["invalid"] = True  # click outside an open modal dialog
            elif hit is not None:
                self._apply_click(hit, info)
        elif atype == "type":
            info["action_kind"] = "type_slot"
            slot = action.get("slot", "$S0")
            if slot not in STRING_SLOT_NAMES:
                info["invalid"] = True
                slot = "$S0"
            info["type_slot"] = slot
            focused = self._focused_input()
            text = _sanitize_text(action.get("text", ""))
            if focused is None:
                info["invalid"] = True
            else:
                focused.content = (focused.content + text)[:MAX_INPUT_CHARS]
                self.string_slots[slot] = text
                info["effective"] = True
        elif atype == "key":
            info["action_kind"] = "hotkey"
            key = str(action.get("key", "")).upper()
            info["hid_bitmask"] = HID_BITS.get(key, 0)
            self._apply_key(key, info)
        elif atype == "wait":
            pass
        else:
            info["invalid"] = True

        if info["invalid"]:
            self.invalid_actions += 1

        newly: list[str] = []
        if self.task is not None:
            for i, cond in enumerate(self.task.conditions):
                if self.checklist[i]["status"] != "done" and cond.check(self):
                    self.checklist[i]["status"] = "done"
                    newly.append(cond.text)
        info["newly_completed"] = newly
        done = bool(
            self.task is not None
            and self.checklist
            and all(c["status"] == "done" for c in self.checklist)
        )
        info["done"] = done
        reward = 1.0 * len(newly) - (0.05 if info["invalid"] else 0.0)
        if done:
            reward += 1.0
        info["reward"] = reward
        self.step_count += 1
        return info


def _sanitize_text(text: Any) -> str:
    """Keep printable ASCII only, capped at :data:`MAX_INPUT_CHARS`."""
    return "".join(ch for ch in str(text) if 32 <= ord(ch) < 127)[:MAX_INPUT_CHARS]


# ---------------------------------------------------------------------------
# Episode recording (schema helix-exec-v1 compatible)
# ---------------------------------------------------------------------------

def _build_step_record(
    env: SynthGuiEnv,
    step_idx: int,
    info: dict[str, Any],
    prev_frame: np.ndarray | None,
    frame: np.ndarray,
    fh: str,
    prev_target: list[float],
) -> dict[str, Any]:
    """Build one schema-compatible step dict from an env transition."""
    w, h = env.viewport
    if prev_frame is None:
        bbox = [0, 0, w, h]
        px_pct = 100.0
    else:
        diff = np.any(prev_frame != frame, axis=2)
        px_pct = round(float(diff.mean()) * 100.0, 4)
        if diff.any():
            ys, xs = np.nonzero(diff)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        else:
            bbox = [0, 0, 0, 0]
    aligned = align_dirty_bbox(bbox, w, h)
    is_keyframe = bool(prev_frame is None or aligned["is_keyframe"])
    padded = FULL_KEYFRAME_TOKENS if is_keyframe else int(aligned["padded_tokens"])

    if info["target_xy"] is not None:
        target_xy = [float(info["target_xy"][0]), float(info["target_xy"][1])]
    else:
        target_xy = [float(prev_target[0]), float(prev_target[1])]
    if info["action_kind"] == "click":
        mouse_delta = [round(target_xy[0] - prev_target[0], 4),
                       round(target_xy[1] - prev_target[1], 4)]
    else:
        mouse_delta = [0.0, 0.0]
    nx, ny = px_to_norm1000(target_xy[0], target_xy[1], w, h)
    nx = min(max(nx, 0.0), 1000.0)
    ny = min(max(ny, 0.0), 1000.0)

    if info["done"]:
        transition = "done"
    elif info["newly_completed"]:
        transition = "advance_checklist"
    else:
        transition = "stay"

    rec: dict[str, Any] = {
        "step_idx": step_idx,
        "timestamp_ms": round(step_idx * SIMULATED_FRAME_MS, 3),
        "keyframe": f"mem://frame/{fh}",
        "is_keyframe": is_keyframe,
        "dirty_bbox_crop": None if is_keyframe else f"mem://crop/{fh}",
        "dirty_bbox_px": [int(v) for v in aligned["bbox_px"]],
        "patch_coords": [int(v) for v in aligned["patch_coords"]],
        "padded_tokens": int(padded),
        "px_changed_pct": px_pct,
        "checklist_cursor": env.checklist_cursor(),
        "checklist_state": [c["status"] for c in env.checklist],
        "string_slots": dict(env.string_slots),
        "target_xy": [round(target_xy[0], 4), round(target_xy[1], 4)],
        "target_xy_norm1000": [round(nx, 4), round(ny, 4)],
        "mouse_delta": mouse_delta,
        "hid_bitmask": int(info["hid_bitmask"]),
        "type_slot": info["type_slot"],
        "state_transition": transition,
        "reversible": bool(info["reversible"]),
        "perturbation": "none",
        # --- extensions beyond the base schema ---
        "action_kind": info["action_kind"],
        "target_element_id": info["target_element_id"],
        "target_bbox_px": info["target_bbox_px"],
        "hit_element_id": info["hit_element_id"],
        "reward": round(float(info["reward"]), 4),
        "done": bool(info["done"]),
        "invalid": bool(info["invalid"]),
        "effective": bool(info["effective"]),
        "frame_hash": fh,
    }
    if info.get("intended_hit") is not None:
        rec["intended_hit"] = bool(info["intended_hit"])
    return rec


def verify_final_state(env: SynthGuiEnv, task: Task) -> dict[str, Any]:
    """Jury verifier: check every task condition against the final env state."""
    items: list[dict[str, Any]] = []
    for i, cond in enumerate(task.conditions):
        ok = bool(cond.check(env))
        items.append({"text": cond.text, "satisfied": ok})
        if ok and i < len(env.checklist):
            env.checklist[i]["status"] = "done"
    score = sum(1 for it in items if it["satisfied"]) / max(1, len(items))
    return {
        "verified": all(it["satisfied"] for it in items),
        "score": round(score, 4),
        "items": items,
    }


def oracle_policy(task: Task) -> Callable[[SynthGuiEnv, dict[str, Any]], dict[str, Any]]:
    """Policy that replays the task's scripted oracle actions in order."""
    actions = list(task.oracle)
    state = {"idx": 0}

    def policy(env: SynthGuiEnv, obs: dict[str, Any]) -> dict[str, Any]:
        if state["idx"] >= len(actions):
            return {"type": "wait"}
        action = dict(actions[state["idx"]])
        state["idx"] += 1
        return action

    return policy


def run_episode(
    env: SynthGuiEnv,
    task: Task,
    policy: Callable[[SynthGuiEnv, dict[str, Any]], dict[str, Any]],
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run one episode of ``policy`` on ``env`` for ``task``; return the record.

    The returned dict follows the unified Executioner trajectory schema
    (``helix-exec-v1``) with ``provenance="procedural_headless_canvas"`` and
    per-step records compatible with ``schema.validate_step``.  Frames are
    referenced in-memory (``mem://frame/<hash>``) - no image files are written.
    """
    env.set_task(task)
    limit = max_steps if max_steps is not None else task.max_steps
    obs = env.observe()
    steps: list[dict[str, Any]] = []
    prev_frame: np.ndarray | None = None
    prev_target = [0.0, 0.0]
    total_reward = 0.0
    for i in range(limit):
        action = policy(env, obs)
        info = env.step(action)
        frame = env.render()
        fh = env.last_frame_hash
        rec = _build_step_record(env, i, info, prev_frame, frame, fh, prev_target)
        steps.append(rec)
        total_reward += float(info["reward"])
        prev_frame = frame
        prev_target = rec["target_xy"]
        obs = env.observe(frame)
        if info["done"]:
            break
    jury = verify_final_state(env, task)
    return {
        "episode_id": f"{task.task_id}:seed{env.seed}",
        "task_id": task.task_id,
        "task_type": task.task_type,
        "goal": task.goal,
        "seed": env.seed,
        "viewport": [env.viewport[0], env.viewport[1]],
        "provenance": PROVENANCE,
        "schema_version": SCHEMA_VERSION,
        "checklist": [dict(c) for c in env.checklist],
        "string_slots_init": {name: "" for name in STRING_SLOT_NAMES},
        "steps": steps,
        "num_steps": len(steps),
        "total_reward": round(total_reward, 4),
        "invalid_actions": env.invalid_actions,
        "final_frame_hash": env.last_frame_hash,
        "oracle_verified": jury["verified"],
        "jury": jury,
    }


def run_oracle_episode(env: SynthGuiEnv, task: Task) -> dict[str, Any]:
    """Convenience wrapper: run the task's scripted oracle on ``env``."""
    return run_episode(env, task, oracle_policy(task))


__all__ = [
    "MERGED_PATCH_PX", "TOKEN_ALIGN_MULT", "FULL_KEYFRAME_TOKENS",
    "STRING_SLOT_NAMES", "HID_BITS", "DEFAULT_VIEWPORT", "INTERACTIVE_ROLES",
    "PROVENANCE", "SCHEMA_VERSION", "ICON_PATTERNS", "ICON_NAMES", "COLORS",
    "FONT_CHARS", "Rect", "Element", "Condition", "Task",
    "px_to_norm1000", "norm1000_to_px", "align_dirty_bbox", "frame_hash",
    "text_width", "fill_rect", "draw_border", "draw_text", "draw_icon",
    "generate_scene", "TASK_GENERATORS", "TASK_TYPES", "make_task",
    "SynthGuiEnv", "verify_final_state", "oracle_policy",
    "run_episode", "run_oracle_episode",
]
