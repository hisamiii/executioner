"""Unified Executioner trajectory schema, validation, and dirty-patch helpers.

Matches SPEC.md (3-tier Judge/Jury/Executioner), BENCH_STEP0B.md (32px merged
patch grid & 32-token Loom alignment: M=32/64/208), and BENCH_TEACHER_SHOOTOUT.md
(mistral-5-flash 0-1000 grounding + deepseek-v4-1-flash-1017 checklists).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

# ---- Vision / Dirty-Patch Geometry (verified from mmproj-LFM3-VL-2B-F16.gguf) ----
PATCH_SIZE = 16
SPATIAL_MERGE_SIZE = 2
MERGED_PATCH_PX = PATCH_SIZE * SPATIAL_MERGE_SIZE  # 32x32 px per merged LLM token
TOKEN_ALIGN_MULT = 32  # Loom pp32=10.92ms < pp16=15.38ms; always align to 32 tokens
FULL_KEYFRAME_TOKENS = 208  # 384x384 global (144) + 256x256 fovea (64)
DIRTY_CROP_TIERS: tuple[tuple[int, int, int], ...] = (
    # (M_tokens, crop_h_px, crop_w_px) - all 32px-aligned & 32-token-aligned
    (32, 128, 256),   # 4x8 merged patches, 44.04 GFLOPs
    (64, 256, 256),   # 8x8 merged patches, 88.89 GFLOPs
    (128, 256, 512),  # 8x16 merged patches, 181.00 GFLOPs
)

# ---- Action Spaces ----
NUM_STRING_SLOTS = 8
STRING_SLOT_NAMES = tuple(f"$S{i}" for i in range(NUM_STRING_SLOTS))

STATE_TRANSITIONS: tuple[str, ...] = (
    "stay",
    "advance_checklist",
    "retry",
    "backtrack",
    "done",
    "escalate",
)
STATE_TRANSITION_TO_ID = {name: i for i, name in enumerate(STATE_TRANSITIONS)}

# HID bitmask (matches SPEC.md W/A/S/D/Shift/Space/R/LMB/RMB + desktop keys)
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
HID_NUM_BITS = len(HID_BITS)

# 100% ToS-clean teacher allowlist (no closed-lab distillation)
ALLOWED_PROVENANCE_SOURCES = frozenset({
    "procedural_dom_cdp",
    "procedural_dom_bidi",
    "procedural_headless_canvas",
    "mindustry_headless_hook",
    "mistral-5-flash",
    "mistral-5-nano",
    "deepseek-v4-1-flash-1017",
    "human_demo",
})

# Production teacher API rules from BENCH_TEACHER_SHOOTOUT.md
TEACHER_GROUNDING_CONFIG: dict[str, Any] = {
    "model": "mistral-5-flash",
    "coord_space": "norm_0_1000",
    "reasoning_effort": "low",
    "max_tokens": 4096,
}
TEACHER_CHECKLIST_CONFIG: dict[str, Any] = {
    "model": "deepseek-v4-1-flash-1017",
    "temperature": 0.0,
    "max_tokens": 512,
}

# Perturbation tags for DAgger self-recovery training
PERTURBATION_TYPES = frozenset({
    "none",
    "simulated_misclick",
    "popup_interruption",
    "focus_loss",
    "scroll_overshoot",
})


def norm1000_to_px(
    x_norm: float,
    y_norm: float,
    width: int,
    height: int,
    clamp: bool = True,
) -> tuple[float, float]:
    """Convert mistral-5-flash native 0-1000 coords to pixel coordinates."""
    px = (x_norm / 1000.0) * width
    py = (y_norm / 1000.0) * height
    if clamp:
        px = min(max(px, 0.0), float(max(width - 1, 0)))
        py = min(max(py, 0.0), float(max(height - 1, 0)))
    return px, py


def px_to_norm1000(x_px: float, y_px: float, width: int, height: int) -> tuple[float, float]:
    """Convert pixel coordinates to 0-1000 normalized range."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid viewport dimensions: {width}x{height}")
    return (x_px / width) * 1000.0, (y_px / height) * 1000.0


def align_dirty_bbox(
    bbox: list[int] | tuple[int, int, int, int],
    viewport_w: int,
    viewport_h: int,
    align: int = MERGED_PATCH_PX,
    min_tokens: int = 32,
) -> dict[str, Any]:
    """Pad a pixel dirty bbox [x0, y0, x1, y1] to 32px multiples and 32-token tier.

    Returns dict with aligned pixel bbox, patch grid coordinates [gx0, gy0, gx1, gy1],
    merged token count M (aligned to multiple of 32), and whether full refresh is needed.
    """
    x0, y0, x1, y1 = [int(v) for v in bbox]
    x0 = max(0, min(x0, viewport_w))
    y0 = max(0, min(y0, viewport_h))
    x1 = max(x0, min(x1, viewport_w))
    y1 = max(y0, min(y1, viewport_h))

    if x1 <= x0 or y1 <= y0:
        # Empty diff -> still return a valid 32px-aligned minimal region around (0, 0)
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

    if raw_tokens > 128:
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


def hid_mask_from_names(names: list[str] | tuple[str, ...]) -> int:
    """Encode list of HID key/button names into a uint16 bitmask."""
    mask = 0
    for name in names:
        key = name.upper()
        if key not in HID_BITS:
            raise ValueError(f"unknown HID bit name: {name!r}")
        mask |= HID_BITS[key]
    return mask


def hid_names_from_mask(mask: int) -> list[str]:
    """Decode uint16 HID bitmask back to ordered key/button names."""
    return [name for name, bit in HID_BITS.items() if mask & bit]


@dataclass
class ChecklistItem:
    index: int
    text: str
    status: str = "pending"  # "pending" | "active" | "done" | "skipped"
    reversible: bool = True
    hotkey: str | None = None
    slot: str | None = None  # optional "$S0".."$S7"


@dataclass
class ExecutionerStep:
    """Single Executioner motor tick in the unified trajectory schema."""

    step_idx: int
    timestamp_ms: float
    # Visual delta fields
    keyframe: str  # relative path to full viewport PNG (or reference to latest keyframe)
    is_keyframe: bool
    dirty_bbox_crop: str | None  # relative path to 32px-aligned dirty crop PNG (or None)
    dirty_bbox_px: list[int]  # [x0, y0, x1, y1]
    patch_coords: list[int]  # [gx0, gy0, gx1, gy1] in 32px merged-patch coords
    padded_tokens: int  # 32, 64, 128, or 208 (keyframe)
    px_changed_pct: float  # 0.0 .. 100.0
    # Cognitive / checklist state
    checklist_cursor: int
    checklist_state: list[str]  # ["done", "active", "pending", ...]
    string_slots: dict[str, str]  # {"$S0": ..., ..., "$S7": ...}
    # Motor action heads
    target_xy: list[float]  # [x_px, y_px] absolute viewport coordinates
    target_xy_norm1000: list[float]  # [x_1000, y_1000] normalized coordinates
    mouse_delta: list[float]  # [dx_px, dy_px] relative from previous cursor
    hid_bitmask: int  # uint16 bitmask (W/A/S/D/Shift/Space/R/.../LMB/RMB/MMB)
    type_slot: str | None  # None or "$S0".."$S7"
    state_transition: str  # stay|advance_checklist|retry|backtrack|done|escalate
    # Reversibility / grounding oracle / DAgger metadata
    reversible: bool = True
    perturbation: str = "none"
    target_bbox_px: list[float] | None = None  # passive CDP/BiDi/DOM GT bbox [x0,y0,x1,y1]
    target_element_id: str | None = None
    action_kind: str = "click"  # click|drag|type_slot|hotkey|scroll|wait|escalate|done
    prev_px_changed_pct: float = 0.0
    note: str = ""


@dataclass
class ExecutionerTrajectory:
    """Complete multi-step trajectory with oracle end-state verification."""

    traj_id: str
    task_id: str
    app_name: str
    goal: str
    provenance: str  # must be in ALLOWED_PROVENANCE_SOURCES
    viewport: list[int]  # [width, height]
    checklist: list[dict[str, Any]]
    string_slots_init: dict[str, str]
    steps: list[dict[str, Any]]
    oracle_verified: bool
    oracle_details: dict[str, Any]
    escalation_count: int = 0
    recovery_events: int = 0
    total_wall_ms: float = 0.0
    schema_version: str = "helix-exec-v1"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_step(step: dict[str, Any], viewport: list[int], checklist_len: int) -> list[str]:
    """Validate a single step record. Returns list of error strings (empty = valid)."""
    errs: list[str] = []
    required = {
        "step_idx",
        "timestamp_ms",
        "keyframe",
        "is_keyframe",
        "dirty_bbox_crop",
        "dirty_bbox_px",
        "patch_coords",
        "padded_tokens",
        "px_changed_pct",
        "checklist_cursor",
        "checklist_state",
        "string_slots",
        "target_xy",
        "target_xy_norm1000",
        "mouse_delta",
        "hid_bitmask",
        "type_slot",
        "state_transition",
        "reversible",
        "perturbation",
    }
    missing = required - set(step.keys())
    if missing:
        errs.append(f"missing keys: {sorted(missing)}")
        return errs

    vw, vh = int(viewport[0]), int(viewport[1])
    if not isinstance(step["step_idx"], int) or step["step_idx"] < 0:
        errs.append(f"invalid step_idx: {step['step_idx']!r}")

    px_chg = step["px_changed_pct"]
    if not isinstance(px_chg, (int, float)) or not math.isfinite(px_chg) or not (0.0 <= px_chg <= 100.0):
        errs.append(f"px_changed_pct out of [0,100]: {px_chg!r}")

    bbox = step["dirty_bbox_px"]
    if not (isinstance(bbox, list) and len(bbox) == 4):
        errs.append(f"dirty_bbox_px must be 4 ints: {bbox!r}")
    else:
        x0, y0, x1, y1 = bbox
        if not (0 <= x0 <= x1 <= vw and 0 <= y0 <= y1 <= vh):
            errs.append(f"dirty_bbox_px out of bounds {viewport}: {bbox}")

    pcoords = step["patch_coords"]
    if not (isinstance(pcoords, list) and len(pcoords) == 4):
        errs.append(f"patch_coords must be 4 ints: {pcoords!r}")

    ptok = step["padded_tokens"]
    if ptok not in (32, 64, 96, 128, FULL_KEYFRAME_TOKENS):
        errs.append(f"padded_tokens not Loom 32-aligned or keyframe 208: {ptok!r}")

    cur = step["checklist_cursor"]
    if not isinstance(cur, int) or not (0 <= cur <= max(checklist_len, 0)):
        errs.append(f"checklist_cursor out of range [0,{checklist_len}]: {cur!r}")

    slots = step["string_slots"]
    if not isinstance(slots, dict) or set(slots.keys()) != set(STRING_SLOT_NAMES):
        errs.append(f"string_slots keys must be exactly $S0..$S7, got {sorted(slots.keys()) if isinstance(slots, dict) else type(slots)}")

    txy = step["target_xy"]
    if not (isinstance(txy, list) and len(txy) == 2 and 0.0 <= txy[0] <= vw and 0.0 <= txy[1] <= vh):
        errs.append(f"target_xy out of bounds {viewport}: {txy!r}")

    tn = step["target_xy_norm1000"]
    if not (isinstance(tn, list) and len(tn) == 2 and 0.0 <= tn[0] <= 1000.0 and 0.0 <= tn[1] <= 1000.0):
        errs.append(f"target_xy_norm1000 out of [0,1000]: {tn!r}")

    md = step["mouse_delta"]
    if not (isinstance(md, list) and len(md) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in md)):
        errs.append(f"mouse_delta invalid: {md!r}")

    hm = step["hid_bitmask"]
    if not isinstance(hm, int) or not (0 <= hm < (1 << HID_NUM_BITS)):
        errs.append(f"hid_bitmask out of range: {hm!r}")

    ts = step["type_slot"]
    if ts is not None and ts not in STRING_SLOT_NAMES:
        errs.append(f"invalid type_slot: {ts!r}")

    st = step["state_transition"]
    if st not in STATE_TRANSITIONS:
        errs.append(f"invalid state_transition: {st!r}")

    pert = step["perturbation"]
    if pert not in PERTURBATION_TYPES:
        errs.append(f"invalid perturbation: {pert!r}")

    if not isinstance(step["reversible"], bool):
        errs.append(f"reversible must be bool: {step['reversible']!r}")

    return errs


def validate_trajectory(traj: dict[str, Any], base_dir: Path | None = None) -> list[str]:
    """Validate an entire trajectory dict and optionally verify referenced image files."""
    errs: list[str] = []
    if traj.get("schema_version") != "helix-exec-v1":
        errs.append(f"bad schema_version: {traj.get('schema_version')!r}")
    if traj.get("provenance") not in ALLOWED_PROVENANCE_SOURCES:
        errs.append(f"disallowed or unknown provenance: {traj.get('provenance')!r}")
    vp = traj.get("viewport")
    if not (isinstance(vp, list) and len(vp) == 2 and vp[0] > 0 and vp[1] > 0):
        errs.append(f"invalid viewport: {vp!r}")
        return errs
    steps = traj.get("steps")
    if not isinstance(steps, list) or len(steps) == 0:
        errs.append("steps must be a non-empty list")
        return errs
    checklist = traj.get("checklist", [])
    if not isinstance(checklist, list):
        errs.append("checklist must be a list")
        return errs

    for i, step in enumerate(steps):
        if step.get("step_idx") != i:
            errs.append(f"step {i}: non-contiguous step_idx={step.get('step_idx')!r}")
        for se in validate_step(step, vp, len(checklist)):
            errs.append(f"step {i}: {se}")
        if base_dir is not None:
            kf = step.get("keyframe")
            if kf and not (base_dir / kf).is_file():
                errs.append(f"step {i}: missing keyframe file {base_dir / kf}")
            dc = step.get("dirty_bbox_crop")
            if dc and not (base_dir / dc).is_file():
                errs.append(f"step {i}: missing dirty_bbox_crop file {base_dir / dc}")

    return errs


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
