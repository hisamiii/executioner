"""Deterministic multi-template query generator with exact sibling spatial graphs."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any


def _ordinal(n: int) -> str:
    if 10 <= (n % 100) <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _screen_quadrant(cx: float, cy: float, w: int, h: int) -> str:
    horiz = "left" if cx < w * 0.33 else ("right" if cx > w * 0.67 else "center")
    vert = "top" if cy < h * 0.33 else ("bottom" if cy > h * 0.67 else "middle")
    if vert == "middle" and horiz == "center":
        return "center of the screen"
    if vert == "middle":
        return f"{horiz} side"
    if horiz == "center":
        return f"{vert} bar"
    return f"{vert} {horiz}"


@dataclass
class SelectedAnnotation:
    bbox_xyxy: list[float]  # [x0, y0, x1, y1] exact physical pixels
    bbox_norm1000: list[float]
    point_norm1000: list[float]
    instruction: str
    elem_type: str  # "icon" | "text"
    query_family: str  # "functional" | "visual_icon" | "spatial" | "label"
    icon_name: str
    concept_id: str
    region: str
    tool_id: str
    min_px: float
    max_px: float
    area_frac: float
    is_present: bool = True


def _sanitize_box(raw_box: list[float], w: int, h: int) -> list[float] | None:
    if len(raw_box) != 4:
        return None
    x0, y0, x1, y1 = [float(v) for v in raw_box]
    x0 = max(0.0, min(float(w), x0))
    y0 = max(0.0, min(float(h), y0))
    x1 = max(0.0, min(float(w), x1))
    y1 = max(0.0, min(float(h), y1))
    bw = x1 - x0
    bh = y1 - y0
    if bw < 6.0 or bh < 6.0:
        return None
    if (bw * bh) / max(1.0, float(w * h)) > 0.25:
        return None
    return [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def _iou(a: list[float], b: list[float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-6, aa + ab - inter)


def _compute_sibling_relations(elems: list[dict[str, Any]]) -> None:
    """Attach exact horizontal/vertical ordinal index and nearest neighbor inside each group."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for el in elems:
        gid = str(el.get("group_id") or "")
        if gid:
            groups.setdefault(gid, []).append(el)

    for gid, items in groups.items():
        if len(items) < 2:
            continue
        xs = [0.5 * (it["box"][0] + it["box"][2]) for it in items]
        ys = [0.5 * (it["box"][1] + it["box"][3]) for it in items]
        spread_x = max(xs) - min(xs)
        spread_y = max(ys) - min(ys)

        if spread_x >= spread_y:
            ordered = sorted(items, key=lambda it: (it["box"][0], it["box"][1]))
            n = len(ordered)
            for i, it in enumerate(ordered):
                it["_axis"] = "h"
                it["_idx"] = i + 1
                it["_idx_rev"] = n - i
                it["_total"] = n
                if i > 0:
                    it["_prev"] = ordered[i - 1]
                if i + 1 < n:
                    it["_next"] = ordered[i + 1]
        else:
            ordered = sorted(items, key=lambda it: (it["box"][1], it["box"][0]))
            n = len(ordered)
            for i, it in enumerate(ordered):
                it["_axis"] = "v"
                it["_idx"] = i + 1
                it["_idx_rev"] = n - i
                it["_total"] = n
                if i > 0:
                    it["_prev"] = ordered[i - 1]
                if i + 1 < n:
                    it["_next"] = ordered[i + 1]


def _short_anchor_name(el: dict[str, Any]) -> str:
    label = str(el.get("label") or "").strip()
    if label:
        return f'"{label}"'
    vis = el.get("visual_tags") or []
    if vis:
        return f"the {vis[0]}"
    funcs = el.get("func_phrases") or []
    if funcs:
        return f"the {funcs[0]} button"
    return "the neighboring button"


def _build_query_for_element(
    el: dict[str, Any],
    w: int,
    h: int,
    rng: random.Random,
    used_instructions: set[str],
) -> tuple[str, str]:
    elem_type = el["elem_type"]
    region_label = str(el.get("region_label") or el.get("region") or "toolbar").replace("_", " ")
    row_ctx = str(el.get("row_context") or "").strip()
    label = str(el.get("label") or "").strip()
    funcs: list[str] = list(el.get("func_phrases") or [])
    vis: list[str] = list(el.get("visual_tags") or [])
    cx = 0.5 * (el["box"][0] + el["box"][2])
    cy = 0.5 * (el["box"][1] + el["box"][3])
    quad = _screen_quadrant(cx, cy, w, h)

    candidates: list[tuple[str, str]] = []

    if elem_type == "icon":
        # Family 1: functional intent
        for fp in funcs:
            if row_ctx:
                candidates.append(("functional", f"{fp} for {row_ctx}"))
                candidates.append(("functional", f"click the {fp} button on {row_ctx}"))
            else:
                candidates.append(("functional", fp))
                candidates.append(("functional", f"{fp} icon"))
                candidates.append(("functional", f"click to {fp}"))
                candidates.append(("functional", f"{fp} in the {region_label}"))
        # Family 2: visual / iconographic
        for vt in vis:
            if row_ctx:
                candidates.append(("visual_icon", f"{vt} on {row_ctx}"))
                candidates.append(("visual_icon", f"the {vt} for {row_ctx}"))
            else:
                candidates.append(("visual_icon", vt))
                candidates.append(("visual_icon", f"the {vt} in the {region_label}"))
                candidates.append(("visual_icon", f"{vt} at the {quad}"))
        # Family 3: spatial-relational from exact sibling bbox graph
        axis = el.get("_axis")
        idx = el.get("_idx")
        idx_rev = el.get("_idx_rev")
        total = el.get("_total", 0)
        if axis == "h" and idx and total >= 3:
            if idx <= 6:
                candidates.append(("spatial", f"the {_ordinal(idx)} icon from the left in the {region_label}"))
            if idx_rev and idx_rev <= 4:
                candidates.append(("spatial", f"the {_ordinal(idx_rev)} icon from the right in the {region_label}"))
            if funcs:
                candidates.append(("spatial", f"{funcs[0]} icon at the {quad}"))
        elif axis == "v" and idx and total >= 3:
            if idx <= 7:
                candidates.append(("spatial", f"the {_ordinal(idx)} icon from the top in the {region_label}"))
            if idx_rev and idx_rev <= 4:
                candidates.append(("spatial", f"the {_ordinal(idx_rev)} icon from the bottom in the {region_label}"))
        prev_el = el.get("_prev")
        next_el = el.get("_next")
        if prev_el is not None and not row_ctx:
            rel_word = "to the right of" if axis == "h" else "directly below"
            if prev_el.get("concept_id") != el.get("concept_id"):
                anc = _short_anchor_name(prev_el)
                prefix = f"{funcs[0]} icon " if (funcs and rng.random() < 0.4) else "the icon "
                candidates.append(("spatial", f"{prefix}{rel_word} {anc} in the {region_label}"))
        if next_el is not None and not row_ctx:
            rel_word = "to the left of" if axis == "h" else "directly above"
            if next_el.get("concept_id") != el.get("concept_id"):
                anc = _short_anchor_name(next_el)
                prefix = f"{funcs[0]} icon " if (funcs and rng.random() < 0.4) else "the icon "
                candidates.append(("spatial", f"{prefix}{rel_word} {anc} in the {region_label}"))
    else:
        # Text / tab / menu / control targets
        if label:
            candidates.append(("label", f"{label}"))
            candidates.append(("label", f"click {label} in the {region_label}"))
            candidates.append(("label", f"the {label} button"))
            if "tab" in region_label:
                candidates.append(("label", f"switch to the {label} tab"))
            elif "menu" in region_label:
                candidates.append(("label", f"open the {label} menu"))
            elif "popup" in region_label or "context" in region_label:
                candidates.append(("label", f"select {label} from the open menu"))
            elif "sheet" in region_label:
                candidates.append(("label", f"switch to sheet {label}"))
            elif "tree" in region_label or "explorer" in region_label or "outliner" in region_label:
                candidates.append(("label", f"select {label} in the {region_label}"))
            candidates.append(("spatial", f"{label} at the {quad}"))
        for fp in funcs:
            candidates.append(("functional", fp))

    if not candidates:
        fallback = label or (funcs[0] if funcs else "control")
        return f"click {fallback} in the {region_label}", ("label" if label else "functional")

    # Prefer balanced family weights for icon targets
    if elem_type == "icon":
        fam_weights = {"functional": 0.42, "visual_icon": 0.28, "spatial": 0.30}
        avail_fams = sorted({f for f, _ in candidates})
        chosen_fam = rng.choices(
            avail_fams,
            weights=[fam_weights.get(f, 0.2) for f in avail_fams],
            k=1,
        )[0]
        fam_cands = [c for c in candidates if c[0] == chosen_fam]
        rng.shuffle(fam_cands)
        for fam, text in fam_cands:
            if text.lower() not in used_instructions:
                return text, fam

    rng.shuffle(candidates)
    for fam, text in candidates:
        if text.lower() not in used_instructions:
            return text, fam
    return candidates[0][1], candidates[0][0]


def select_and_generate_annotations(
    raw_elements: list[dict[str, Any]],
    width: int,
    height: int,
    rng: random.Random,
    min_count: int = 12,
    max_count: int = 20,
    min_icon_ratio: float = 0.58,
) -> list[SelectedAnnotation]:
    """Filter valid unoccluded DOM elements, compute spatial graph, and emit 12-20 queries."""
    valid: list[dict[str, Any]] = []
    for raw in raw_elements:
        if not raw.get("visible", True):
            continue
        box = _sanitize_box(raw.get("bbox_px", []), width, height)
        if box is None:
            continue
        elem_type = "icon" if raw.get("elem_type") == "icon" else "text"
        # Skip duplicate overlapping boxes
        if any(_iou(box, prev["box"]) > 0.75 for prev in valid):
            continue
        rec = dict(raw)
        rec["box"] = box
        rec["elem_type"] = elem_type
        rec["bw"] = box[2] - box[0]
        rec["bh"] = box[3] - box[1]
        rec["min_px"] = min(rec["bw"], rec["bh"])
        rec["max_px"] = max(rec["bw"], rec["bh"])
        rec["area_frac"] = (rec["bw"] * rec["bh"]) / max(1.0, float(width * height))
        valid.append(rec)

    if not valid:
        return []

    _compute_sibling_relations(valid)

    # Bias selection heavily toward pure tiny icons (<25px) while preserving text & popup variety
    icons_tiny = [e for e in valid if e["elem_type"] == "icon" and e["max_px"] < 25.0]
    icons_other = [e for e in valid if e["elem_type"] == "icon" and e["max_px"] >= 25.0]
    texts_popup = [e for e in valid if e["elem_type"] == "text" and "popup" in str(e.get("region", ""))]
    texts_other = [e for e in valid if e["elem_type"] == "text" and "popup" not in str(e.get("region", ""))]

    rng.shuffle(icons_tiny)
    rng.shuffle(icons_other)
    rng.shuffle(texts_popup)
    rng.shuffle(texts_other)

    target_k = rng.randint(min_count, max_count)
    target_k = min(target_k, len(valid))
    want_icons = min(len(icons_tiny) + len(icons_other), max(int(round(target_k * min_icon_ratio)), target_k - 6))

    # Avoid taking too many identical concepts inside the same image
    chosen: list[dict[str, Any]] = []
    concept_counts: dict[str, int] = {}

    def _try_pick(pool: list[dict[str, Any]], cap: int, max_per_concept: int = 2) -> None:
        for el in pool:
            if len(chosen) >= cap:
                return
            cid = str(el.get("concept_id") or "")
            if cid and concept_counts.get(cid, 0) >= max_per_concept:
                continue
            chosen.append(el)
            if cid:
                concept_counts[cid] = concept_counts.get(cid, 0) + 1

    # Prioritise tiny icons first, then other icons, then open popup items, then other text controls
    _try_pick(icons_tiny, want_icons, max_per_concept=1)
    if len(chosen) < want_icons:
        _try_pick(icons_tiny, want_icons, max_per_concept=2)
    if len(chosen) < want_icons:
        _try_pick(icons_other, want_icons, max_per_concept=2)

    # Reserve at least 1-2 popup items when a popup is open
    _try_pick(texts_popup, min(target_k, len(chosen) + 2), max_per_concept=2)
    _try_pick(texts_other, target_k, max_per_concept=2)
    if len(chosen) < target_k:
        for pool in (icons_tiny, icons_other, texts_popup, texts_other):
            for el in pool:
                if len(chosen) >= target_k:
                    break
                if el not in chosen:
                    chosen.append(el)

    rng.shuffle(chosen)

    used_instructions: set[str] = set()
    out: list[SelectedAnnotation] = []
    for el in chosen:
        inst, qfam = _build_query_for_element(el, width, height, rng, used_instructions)
        used_instructions.add(inst.lower())
        x0, y0, x1, y1 = el["box"]
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        bbox_norm = [
            round((x0 / width) * 1000.0, 2),
            round((y0 / height) * 1000.0, 2),
            round((x1 / width) * 1000.0, 2),
            round((y1 / height) * 1000.0, 2),
        ]
        pt_norm = [
            round((cx / width) * 1000.0, 2),
            round((cy / height) * 1000.0, 2),
        ]
        out.append(
            SelectedAnnotation(
                bbox_xyxy=el["box"],
                bbox_norm1000=bbox_norm,
                point_norm1000=pt_norm,
                instruction=inst,
                elem_type=el["elem_type"],
                query_family=qfam,
                icon_name=str(el.get("icon_name") or ""),
                concept_id=str(el.get("concept_id") or ""),
                region=str(el.get("region") or ""),
                tool_id=str(el.get("tool_id") or ""),
                min_px=round(float(el["min_px"]), 2),
                max_px=round(float(el["max_px"]), 2),
                area_frac=round(float(el["area_frac"]), 6),
                is_present=True,
            )
        )
    return out
