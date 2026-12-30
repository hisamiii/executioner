#!/usr/bin/env python3
"""Stage A grounding evaluation harness for ScreenSpot-v2 and held-out ScreenSpot-Pro.

Kill-gates (enforced strictly):
  - ScreenSpot-v2 (HongxinLi/ScreenSpot_v2):       >= 75.0% point-in-bbox accuracy
  - ScreenSpot-Pro (likaixin/ScreenSpot-Pro):      >= 40.0% point-in-bbox accuracy
    with <25px tiny-icon slice and per-application breakdown.

Emits JSON report and markdown summary.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stage_a_data import (  # noqa: E402
    HF_REPOS,
    HIGH_RES_THREE_STAGE_MIN_DIM,
    MID_ZOOM_MAX_H,
    MID_ZOOM_MAX_W,
    STAGE1_GRID_H,
    STAGE1_GRID_W,
    STAGE1_IMAGE_H,
    STAGE1_IMAGE_W,
    STAGE1_MAX_TEXT_TOKENS,
    STAGE1_NUM_PATCHES,
    STAGE1_PRESET_NAMES,
    STAGE1_RAW_GRID_H,
    STAGE1_RAW_GRID_W,
    STAGE2_GRID_H,
    STAGE2_GRID_W,
    STAGE2_IMAGE_H,
    STAGE2_IMAGE_W,
    STAGE2_MAX_TEXT_TOKENS,
    STAGE2_NUM_PATCHES,
    STAGE2_RAW_GRID_H,
    STAGE2_RAW_GRID_W,
    NormalizedGroundingSample,
    compute_mid_zoom_transform,
    compute_zoom_crop_transform,
    extract_mid_zoom_pil,
    extract_zoom_crop_pil,
    get_stage_a_v2_geometry,
    infer_stage1_preset_from_head_config,
    letterbox_image,
    letterbox_norm1000_to_orig_norm1000,
    mid_zoom_norm1000_to_orig_norm1000,
    normalize_screenspot_pro_row,
    normalize_screenspot_v2_row,
    should_use_three_stage,
    zoom_norm1000_to_orig_norm1000,
)
from v12.top2_zoom import (  # noqa: E402
    CropVerificationCandidate,
    SelectiveTop2ZoomRouter,
    Top2ZoomConfig,
    compute_2x_pass2_crop_box,
    plan_ultrawide_two_pane_crops,
    summarize_trigger_rates,
)

KILL_GATE_SCREENSPOT_V2 = 0.75
KILL_GATE_SCREENSPOT_PRO = 0.40
TINY_ICON_PX_THRESHOLD = 25.0
ADAPTIVE_TILE_MIN_AREA = 3_200_000
ADAPTIVE_TILE_ULTRAWIDE_ASPECT = 2.2
ADAPTIVE_TILE_QHD_4K_AREA_SPLIT = 6_000_000


@dataclass
class GroundingEvalItem:
    benchmark: str
    hit: bool
    pred_xy_norm1000: list[float]
    gt_bbox_norm1000: list[float]
    center_err_norm1000: float
    bbox_min_px: float
    is_tiny_lt25px: bool
    ui_type: str
    platform: str
    application: str


def point_in_bbox_norm1000(px: float, py: float, bbox: list[float]) -> bool:
    x0, y0, x1, y1 = bbox
    return (x0 <= px <= x1) and (y0 <= py <= y1)


def bbox_min_dim_px(bbox_norm1000: list[float], orig_size: list[int]) -> float:
    w_px = ((bbox_norm1000[2] - bbox_norm1000[0]) / 1000.0) * float(orig_size[0])
    h_px = ((bbox_norm1000[3] - bbox_norm1000[1]) / 1000.0) * float(orig_size[1])
    return min(max(w_px, 0.0), max(h_px, 0.0))


def _finite_round(val: Any, ndigits: int) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def build_eval_pred_record(
    sample: NormalizedGroundingSample,
    *,
    benchmark: str,
    index: int,
    pred_xy_norm1000: Sequence[float],
    stage1_xy_norm1000: Sequence[float] | None = None,
    stage2_xy_norm1000: Sequence[float] | None = None,
    stage3_xy_norm1000: Sequence[float] | None = None,
    entropy_norm: float | None = None,
    stage1_entropy_norm: float | None = None,
    stage2_entropy_norm: float | None = None,
    stage3_entropy_norm: float | None = None,
    present_logit: float | None = None,
    ptr_peak_conf: float | None = None,
    split: str = "",
    coord_mode: str = "",
    used_three_stage: bool | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical per-sample JSONL record for paired ScreenSpot forensics (NaN-safe)."""
    bbox = [float(v) for v in sample.bbox_norm1000]
    px, py = float(pred_xy_norm1000[0]), float(pred_xy_norm1000[1])
    ow, oh = int(sample.orig_size[0]), int(sample.orig_size[1])
    min_px = bbox_min_dim_px(bbox, sample.orig_size)
    bw_px = max(0.0, (bbox[2] - bbox[0]) / 1000.0 * float(ow))
    bh_px = max(0.0, (bbox[3] - bbox[1]) / 1000.0 * float(oh))
    area_px2 = bw_px * bh_px
    is_ultrawide = bool(float(ow) / float(max(oh, 1)) > 2.1)
    gcx = 0.5 * (bbox[0] + bbox[2])
    gcy = 0.5 * (bbox[1] + bbox[3])
    center_err = math.hypot(px - gcx, py - gcy) if (math.isfinite(px) and math.isfinite(py)) else None
    eff_used_3s = bool(stage3_xy_norm1000 is not None) if used_three_stage is None else bool(used_three_stage)

    rec: dict[str, Any] = {
        "benchmark": str(benchmark),
        "split": str(split or ""),
        "index": int(index),
        "filename": getattr(sample, "filename", None),
        "instruction": str(sample.instruction),
        "application": str(sample.application or ""),
        "platform": str(sample.platform or ""),
        "ui_type": str(sample.ui_type or ""),
        "orig_size": [ow, oh],
        "gt_bbox_norm1000": bbox,
        "bbox_min_px": _finite_round(min_px, 3),
        "area_px2": _finite_round(area_px2, 2),
        "is_tiny_lt25px": bool(min_px < TINY_ICON_PX_THRESHOLD),
        "is_ultrawide": is_ultrawide,
        "coord_mode": str(coord_mode or ""),
        "used_three_stage": eff_used_3s,
        "pred_xy_norm1000": [_finite_round(px, 4), _finite_round(py, 4)],
        "center_err_norm1000": _finite_round(center_err, 4),
        "hit": bool(math.isfinite(px) and math.isfinite(py) and point_in_bbox_norm1000(px, py, bbox)),
    }
    if stage1_xy_norm1000 is not None:
        s1x, s1y = float(stage1_xy_norm1000[0]), float(stage1_xy_norm1000[1])
        rec["stage1_xy_norm1000"] = [_finite_round(s1x, 4), _finite_round(s1y, 4)]
        rec["stage1_hit"] = bool(math.isfinite(s1x) and math.isfinite(s1y) and point_in_bbox_norm1000(s1x, s1y, bbox))
    if stage2_xy_norm1000 is not None:
        s2x, s2y = float(stage2_xy_norm1000[0]), float(stage2_xy_norm1000[1])
        rec["stage2_xy_norm1000"] = [_finite_round(s2x, 4), _finite_round(s2y, 4)]
        rec["stage2_hit"] = bool(math.isfinite(s2x) and math.isfinite(s2y) and point_in_bbox_norm1000(s2x, s2y, bbox))
    if stage3_xy_norm1000 is not None:
        s3x, s3y = float(stage3_xy_norm1000[0]), float(stage3_xy_norm1000[1])
        rec["stage3_xy_norm1000"] = [_finite_round(s3x, 4), _finite_round(s3y, 4)]
        rec["stage3_hit"] = bool(math.isfinite(s3x) and math.isfinite(s3y) and point_in_bbox_norm1000(s3x, s3y, bbox))
    eff_ent = entropy_norm if entropy_norm is not None else stage1_entropy_norm
    if eff_ent is not None:
        rec["entropy_norm"] = _finite_round(eff_ent, 6)
    if stage1_entropy_norm is not None:
        rec["stage1_entropy_norm"] = _finite_round(stage1_entropy_norm, 6)
    if stage2_entropy_norm is not None:
        rec["stage2_entropy_norm"] = _finite_round(stage2_entropy_norm, 6)
    if stage3_entropy_norm is not None:
        rec["stage3_entropy_norm"] = _finite_round(stage3_entropy_norm, 6)
    if present_logit is not None:
        rec["present_logit"] = _finite_round(present_logit, 5)
    if ptr_peak_conf is not None:
        rec["ptr_peak_conf"] = _finite_round(ptr_peak_conf, 6)
    if extra:
        for ek, ev in extra.items():
            if isinstance(ev, float) and not math.isfinite(ev):
                rec[ek] = None
            else:
                rec[ek] = ev
    return rec


def save_eval_predictions_jsonl(path: Path | str, records: Sequence[dict[str, Any]]) -> Path:
    """Persist per-sample evaluation predictions as newline-delimited JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, allow_nan=False) + "\n")
    return p


def _rate(items: list[GroundingEvalItem]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"hits": 0, "total": 0, "acc": None, "acc_exact": None}
    hits = sum(1 for x in items if x.hit)
    exact = hits / n
    return {"hits": hits, "total": n, "acc": round(exact, 4), "acc_exact": exact}


def score_predictions(
    samples: list[NormalizedGroundingSample],
    preds_xy_norm1000: list[list[float]],
    benchmark: str,
    kill_gate: float,
) -> dict[str, Any]:
    """Deterministically score predicted [x, y] (0-1000) points against GT bboxes."""
    if len(samples) != len(preds_xy_norm1000):
        raise ValueError(f"sample/pred length mismatch: {len(samples)} vs {len(preds_xy_norm1000)}")
    items: list[GroundingEvalItem] = []
    for idx_s, (s, pxy) in enumerate(zip(samples, preds_xy_norm1000)):
        if not isinstance(pxy, (list, tuple)) or len(pxy) < 2:
            raise ValueError(f"invalid prediction at index {idx_s}: expected 2-element [x, y], got {pxy!r}")
        try:
            px, py = float(pxy[0]), float(pxy[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"non-numeric prediction at index {idx_s}: {pxy!r}") from exc
        if not (math.isfinite(px) and math.isfinite(py)):
            raise ValueError(f"non-finite prediction at index {idx_s}: [{px}, {py}]")
        hit = point_in_bbox_norm1000(px, py, s.bbox_norm1000)
        min_px = bbox_min_dim_px(s.bbox_norm1000, s.orig_size)
        err = ((px - s.point_norm1000[0]) ** 2 + (py - s.point_norm1000[1]) ** 2) ** 0.5
        items.append(
            GroundingEvalItem(
                benchmark=benchmark,
                hit=hit,
                pred_xy_norm1000=[round(px, 2), round(py, 2)],
                gt_bbox_norm1000=[round(v, 2) for v in s.bbox_norm1000],
                center_err_norm1000=round(err, 2),
                bbox_min_px=round(min_px, 2),
                is_tiny_lt25px=min_px < TINY_ICON_PX_THRESHOLD,
                ui_type=s.ui_type or "unknown",
                platform=s.platform or "unknown",
                application=s.application or "unknown",
            )
        )

    overall = _rate(items)
    # P1 #5: compare kill-gate against UNROUNDED exact hits / total float!
    acc_exact = overall["acc_exact"] if overall["acc_exact"] is not None else 0.0
    by_ui_type: dict[str, list[GroundingEvalItem]] = defaultdict(list)
    by_platform: dict[str, list[GroundingEvalItem]] = defaultdict(list)
    by_app: dict[str, list[GroundingEvalItem]] = defaultdict(list)
    tiny_items: list[GroundingEvalItem] = []
    for it in items:
        by_ui_type[it.ui_type].append(it)
        by_platform[it.platform].append(it)
        by_app[it.application].append(it)
        if it.is_tiny_lt25px:
            tiny_items.append(it)

    mean_err = round(sum(it.center_err_norm1000 for it in items) / max(len(items), 1), 2)
    return {
        "benchmark": benchmark,
        "kill_gate": kill_gate,
        "passed_kill_gate": acc_exact >= kill_gate,
        "overall": overall,
        "mean_center_err_norm1000": mean_err,
        "tiny_lt25px": _rate(tiny_items),
        "by_ui_type": {k: _rate(v) for k, v in sorted(by_ui_type.items())},
        "by_platform": {k: _rate(v) for k, v in sorted(by_platform.items())},
        "by_application": {k: _rate(v) for k, v in sorted(by_app.items())},
    }


def predict_two_stage_zero_gt(
    image: Any,
    instruction: str,
    stage1_predict_fn: Callable[[Any, str], Any],
    stage2_predict_fn: Callable[[Any, str], Any],
    overview_h: int = STAGE1_IMAGE_H,
    overview_w: int = STAGE1_IMAGE_W,
    crop_h: int = STAGE2_IMAGE_H,
    crop_w: int = STAGE2_IMAGE_W,
    coord_mode: str = "fused_local",
    fusion_alpha: float = 0.5,
    high_res_threshold: int = HIGH_RES_THREE_STAGE_MIN_DIM,
    stage1_high_res_unified: bool = True,
) -> dict[str, Any]:
    """Zero-GT-peeking 2-stage coarse -> 1:1 native foveated zoom-crop inference.

    Notice the signature intentionally accepts ONLY (image, instruction) and NEVER
    receives ground-truth bbox or point coordinates:
      1. Aspect-preserving letterbox `image` to (overview_h, overview_w).
      2. Run stage1_predict_fn on letterboxed overview -> (x1_lb, y1_lb) in [0, 1000].
      3. Unproject (x1_lb, y1_lb) to original norm1000 -> (x1_orig, y1_orig).
      4. Crop native 1:1 (crop_h, crop_w) patch centered STRICTLY at (x1_orig, y1_orig)
         with zero jitter and edge clamping.
      5. Run stage2_predict_fn on native 1:1 crop -> (x2_crop, y2_crop) in [0, 1000].
      6. Unproject (x2_crop, y2_crop) back to original norm1000 -> (x2_orig, y2_orig).
    """
    ow, oh = image.size
    is_hi = should_use_three_stage(ow, oh, threshold_px=high_res_threshold)
    lb_img, lb_tf = letterbox_image(image, target_h=overview_h, target_w=overview_w)
    raw_s1 = stage1_predict_fn(lb_img, instruction)
    # P1-4 cross-harness parity: align Stage-1 high-res unified routing across 2-stage & 3-stage.
    s1_route_mode = "unified" if (stage1_high_res_unified and is_hi) else coord_mode
    s1_unp = _unpack_stage_pred(raw_s1, coord_mode=s1_route_mode, fusion_alpha=fusion_alpha)
    p1_lb = s1_unp["xy_norm1000"]
    s1_ent = raw_s1.get("entropy_norm") if isinstance(raw_s1, dict) else None
    x1_orig, y1_orig = letterbox_norm1000_to_orig_norm1000(float(p1_lb[0]), float(p1_lb[1]), lb_tf, clamp=True)

    zc_tf = compute_zoom_crop_transform(
        orig_w=ow,
        orig_h=oh,
        center_x_norm1000=x1_orig,
        center_y_norm1000=y1_orig,
        crop_h=crop_h,
        crop_w=crop_w,
        jitter_x_px=0.0,
        jitter_y_px=0.0,
        clamp_to_bounds=True,
    )
    crop_img = extract_zoom_crop_pil(image, zc_tf)
    raw_s2 = stage2_predict_fn(crop_img, instruction)
    s2_ent = raw_s2.get("entropy_norm") if isinstance(raw_s2, dict) else None
    p2_unp = _unpack_stage_pred(raw_s2, coord_mode=coord_mode, fusion_alpha=fusion_alpha)
    p2_crop = p2_unp["xy_norm1000"]
    x2_orig, y2_orig = zoom_norm1000_to_orig_norm1000(float(p2_crop[0]), float(p2_crop[1]), zc_tf, clamp=True)

    return {
        "stage1_xy_norm1000": [x1_orig, y1_orig],
        "stage2_xy_norm1000": [x2_orig, y2_orig],
        "stage1_lb_xy_norm1000": [float(p1_lb[0]), float(p1_lb[1])],
        "stage2_crop_xy_norm1000": [float(p2_crop[0]), float(p2_crop[1])],
        "stage1_entropy_norm": s1_ent,
        "stage2_entropy_norm": s2_ent,
        "present_logit": p2_unp.get("present_logit"),
        "ptr_peak_conf": p2_unp.get("ptr_peak_conf"),
        "letterbox": lb_tf,
        "zoom_crop": zc_tf,
    }


def predict_foveal_two_pass_zero_gt(
    image: Any,
    instruction: str,
    stage1_predict_fn: Callable[[Any, str], Any],
    stage2_predict_fn: Callable[[Any, str], Any],
    crop_w: int = 672,
    crop_h: int = 672,
    adaptive: bool = False,
    top2_gate_ratio: float | None = 0.60,
    min_separation_patches: float = 2.0,
    letterbox_stage1: bool = True,
    overview_h: int = STAGE1_IMAGE_H,
    overview_w: int = STAGE1_IMAGE_W,
    coord_mode: str = "fused_local",
    fusion_alpha: float = 0.5,
) -> dict[str, Any]:
    """Plug-and-play continuous peak-centered foveal zoom eval hook (#702).

    Consistently letterboxes Stage-1 to `(overview_h, overview_w)` and unprojects
    heatmap peaks / fallback coords back to original image coordinates (matching
    `--foveal-zoom` in `main()`), with zero GT peeking and zero retraining required
    on `stage_a_v6/merged_strict` checkpoints.
    """
    from foveal_zoom import compute_foveal_crop_box, locate_heatmap_peaks, map_foveal_point_to_full, run_foveal_two_pass_eval

    if not letterbox_stage1:
        res = run_foveal_two_pass_eval(
            image=image,
            instruction=instruction,
            stage1_fn=stage1_predict_fn,
            stage2_fn=stage2_predict_fn,
            crop_w=crop_w,
            crop_h=crop_h,
            adaptive=adaptive,
            top2_gate_ratio=top2_gate_ratio,
            min_separation_patches=min_separation_patches,
        )
        res["stage2_xy_norm1000"] = list(res["xy_norm1000"])
        return res

    ow, oh = image.size
    lb_img, lb_tf = letterbox_image(image, target_h=overview_h, target_w=overview_w)
    s1_raw = stage1_predict_fn(lb_img, instruction)

    peaks_orig: list[dict[str, Any]] = []
    if isinstance(s1_raw, dict) and any(
        s1_raw.get(k) is not None for k in ("pointer_logits", "pointer_attn", "heatmap")
    ):
        if s1_raw.get("pointer_logits") is not None:
            hm = s1_raw["pointer_logits"]
            is_prob = False
        elif s1_raw.get("pointer_attn") is not None:
            hm = s1_raw["pointer_attn"]
            is_prob = True
        else:
            hm = s1_raw["heatmap"]
            is_prob = bool(s1_raw.get("heatmap_is_prob", False))
        ghw = s1_raw.get("grid_hw")
        gh = int(ghw[0]) if ghw is not None else s1_raw.get("grid_h")
        gw = int(ghw[1]) if ghw is not None else s1_raw.get("grid_w")
        sp_raw = s1_raw.get("subpatch_xy")
        sp_xy = (float(sp_raw[0]), float(sp_raw[1])) if sp_raw is not None else None
        gate = float(top2_gate_ratio) if top2_gate_ratio is not None else 1.1
        raw_peaks = locate_heatmap_peaks(
            hm,
            grid_h=gh,
            grid_w=gw,
            top_k=2 if top2_gate_ratio is not None else 1,
            is_prob=is_prob,
            min_separation_patches=min_separation_patches,
            subpatch_xy=sp_xy,
            peak_conf_ratio=gate,
        )
        for pk in raw_peaks:
            cx_o, cy_o = letterbox_norm1000_to_orig_norm1000(pk.x_norm * 1000.0, pk.y_norm * 1000.0, lb_tf, clamp=True)
            peaks_orig.append({"x_norm": cx_o / 1000.0, "y_norm": cy_o / 1000.0, "confidence": pk.confidence, "rank": pk.rank})
        # Audit #1 P1-2: honor coord_mode (e.g. fused_local / simcc_local) for peak-0 instead of discarding SimCC!
        if peaks_orig and str(coord_mode or "unified").lower() not in ("unified", "pointer", "legacy"):
            p1_mode = _unpack_stage_pred(s1_raw, coord_mode=coord_mode, fusion_alpha=fusion_alpha)["xy_norm1000"]
            cx_m, cy_m = letterbox_norm1000_to_orig_norm1000(float(p1_mode[0]), float(p1_mode[1]), lb_tf, clamp=True)
            peaks_orig[0]["x_norm"] = cx_m / 1000.0
            peaks_orig[0]["y_norm"] = cy_m / 1000.0
    else:
        p1 = _unpack_stage_pred(s1_raw, coord_mode=coord_mode, fusion_alpha=fusion_alpha)["xy_norm1000"]
        cx_o, cy_o = letterbox_norm1000_to_orig_norm1000(float(p1[0]), float(p1[1]), lb_tf, clamp=True)
        peaks_orig.append({"x_norm": cx_o / 1000.0, "y_norm": cy_o / 1000.0, "confidence": 1.0, "rank": 0})

    candidates: list[dict[str, Any]] = []
    for pk in peaks_orig:
        box = compute_foveal_crop_box(
            center_x_norm=pk["x_norm"],
            center_y_norm=pk["y_norm"],
            img_w=ow,
            img_h=oh,
            crop_w=crop_w,
            crop_h=crop_h,
            adaptive=adaptive,
            integer_align=True,
        )
        s2_unp = _unpack_stage_pred(
            stage2_predict_fn(box.crop_pil(image), instruction),
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
        )
        xf, yf = map_foveal_point_to_full(
            s2_unp["xy_norm1000"][0] / 1000.0,
            s2_unp["xy_norm1000"][1] / 1000.0,
            box,
            clamp=True,
        )
        has_conf = (s2_unp["present_logit"] is not None) or (s2_unp["ptr_peak_conf"] is not None)
        comb = float(s2_unp["score"]) if has_conf else float(pk["confidence"])
        candidates.append(
            {
                "peak": pk,
                "crop_box": box,
                "full_xy_norm01": [xf, yf],
                "full_xy_norm1000": [xf * 1000.0, yf * 1000.0],
                "stage2_score": float(s2_unp["score"]),
                "present_logit": s2_unp["present_logit"],
                "ptr_peak_conf": s2_unp["ptr_peak_conf"],
                "combined_score": comb,
            }
        )

    best = max(candidates, key=lambda c: (c["combined_score"], c["peak"]["confidence"], -c["peak"]["rank"]))
    return {
        "xy_norm01": best["full_xy_norm01"],
        "xy_norm1000": best["full_xy_norm1000"],
        "stage1_xy_norm1000": [peaks_orig[0]["x_norm"] * 1000.0, peaks_orig[0]["y_norm"] * 1000.0],
        "stage2_xy_norm1000": list(best["full_xy_norm1000"]),
        "selected_rank": best["peak"]["rank"],
        "selected_crop_box": best["crop_box"],
        "num_stage2_calls": len(candidates),
        "candidates": candidates,
        "letterbox": lb_tf,
    }


def score_two_stage_predictions(
    samples: list[NormalizedGroundingSample],
    preds_stage1_xy_norm1000: list[list[float]],
    preds_stage2_xy_norm1000: list[list[float]],
    benchmark: str,
    kill_gate: float,
) -> dict[str, Any]:
    """Score BOTH 1-stage and 2-stage predictions (incl. <25px tiny-icon recovery)."""
    if not (len(samples) == len(preds_stage1_xy_norm1000) == len(preds_stage2_xy_norm1000)):
        raise ValueError(
            f"length mismatch: samples={len(samples)}, s1={len(preds_stage1_xy_norm1000)}, s2={len(preds_stage2_xy_norm1000)}"
        )
    rep1 = score_predictions(samples, preds_stage1_xy_norm1000, benchmark, kill_gate)
    rep2 = score_predictions(samples, preds_stage2_xy_norm1000, benchmark, kill_gate)

    recovered = 0
    regressed = 0
    tiny_recovered = 0
    tiny_regressed = 0
    for s, p1, p2 in zip(samples, preds_stage1_xy_norm1000, preds_stage2_xy_norm1000):
        h1 = point_in_bbox_norm1000(float(p1[0]), float(p1[1]), s.bbox_norm1000)
        h2 = point_in_bbox_norm1000(float(p2[0]), float(p2[1]), s.bbox_norm1000)
        is_tiny = bbox_min_dim_px(s.bbox_norm1000, s.orig_size) < TINY_ICON_PX_THRESHOLD
        if (not h1) and h2:
            recovered += 1
            if is_tiny:
                tiny_recovered += 1
        elif h1 and (not h2):
            regressed += 1
            if is_tiny:
                tiny_regressed += 1

    acc1 = rep1["overall"]["acc_exact"] or 0.0
    acc2 = rep2["overall"]["acc_exact"] or 0.0
    t1 = rep1["tiny_lt25px"]["acc_exact"]
    t2 = rep2["tiny_lt25px"]["acc_exact"]
    return {
        "benchmark": benchmark,
        "kill_gate": kill_gate,
        "passed_kill_gate_stage1": rep1["passed_kill_gate"],
        "passed_kill_gate_stage2": rep2["passed_kill_gate"],
        "passed_kill_gate": rep2["passed_kill_gate"],
        "stage1": rep1,
        "stage2": rep2,
        "delta_acc": round(acc2 - acc1, 4),
        "delta_mean_err_norm1000": round(rep2["mean_center_err_norm1000"] - rep1["mean_center_err_norm1000"], 2),
        "tiny_lt25px_delta_acc": round((t2 - t1), 4) if (t1 is not None and t2 is not None) else None,
        "recovered_count": recovered,
        "regressed_count": regressed,
        "tiny_recovered_count": tiny_recovered,
        "tiny_regressed_count": tiny_regressed,
    }


def predict_v12_top2_zoom_zero_gt(
    image: Any,
    instruction: str,
    stage1_predict_fn: Callable[[Any, str], Any],
    stage2_fine_predict_fn: Callable[[Any, str], Any] | None = None,
    *,
    overview_h: int = STAGE1_IMAGE_H,
    overview_w: int = STAGE1_IMAGE_W,
    grid_h: int | None = None,
    grid_w: int | None = None,
    coord_mode: str = "fused_local",
    fusion_alpha: float = 0.5,
    top2_cfg: Top2ZoomConfig | None = None,
    use_ultrawide_two_pane: bool = True,
    ultrawide_overlap_frac: float = 0.08,
    use_pass3_fine_snap: bool = True,
    pass3_crop_w: int = 448,
    pass3_crop_h: int = 256,
) -> dict[str, Any]:
    """Locked R2 production zero-GT inference geometry powered by canonical v12.top2_zoom.

    Pipeline (100% zero GT peeking):
      1. Optional 32:9 ultrawide 2-pane 16:9 split (`plan_ultrawide_two_pane_crops`, W/H > 2.1, 8% overlap),
         routing panes by `present_logit + 0.5 * log(peak_conf)`.
      2. Stage-1 pointer heatmap -> `SelectiveTop2ZoomRouter.plan(...)` (1-pass FHD <2000px,
         1-crop Q1-Q3 0.35x, Top-2 NMS peak verification on ambiguous Q4/Q5).
      3. Optional conditional Pass-3 2x fine snap (`compute_2x_pass2_crop_box`, default 448x256)
         when `router.should_escalate_fine_snap(...)` or high entropy / low calibrated `p_hit`.
    """
    ow, oh = image.size
    gh = int(grid_h) if grid_h is not None else max(1, int(overview_h) // 32)
    gw = int(grid_w) if grid_w is not None else max(1, int(overview_w) // 32)
    cfg = top2_cfg or Top2ZoomConfig(grid_h=gh, grid_w=gw)
    router = SelectiveTop2ZoomRouter(cfg)

    def _run_s1_on_img(pil_img: Any) -> tuple[dict[str, Any], Any, list[float], Any]:
        lb_img, lb_tf = letterbox_image(pil_img, target_h=overview_h, target_w=overview_w)
        raw = stage1_predict_fn(lb_img, instruction)
        unp = _unpack_stage_pred(raw, coord_mode="unified", fusion_alpha=fusion_alpha)
        xy_lb = unp["xy_norm1000"]
        ox, oy = letterbox_norm1000_to_orig_norm1000(float(xy_lb[0]), float(xy_lb[1]), lb_tf, clamp=True)
        return (raw if isinstance(raw, dict) else {"xy_norm1000": xy_lb}), lb_tf, [ox, oy], unp

    # Step 1: Ultrawide 32:9 2-pane split (W/H > 2.1) when enabled
    used_uw_two_pane = False
    pane_box = None
    if use_ultrawide_two_pane:
        panes = plan_ultrawide_two_pane_crops(
            ow, oh, overlap_frac=ultrawide_overlap_frac, ultrawide_ar_thresh=cfg.ultrawide_ar_thresh
        )
    else:
        panes = []
    if len(panes) == 2:
        used_uw_two_pane = True
        best_pane_score = -1e18
        best_pane_tuple = None
        for pb in panes:
            pane_img = pb.crop_image(image)
            raw_p, lb_p, xy_p_local, unp_p = _run_s1_on_img(pane_img)
            pl_raw = unp_p.get("present_logit")
            pl = float(pl_raw) if pl_raw is not None else 0.0
            if not math.isfinite(pl):
                pl = -1e9
            pc_raw = unp_p.get("ptr_peak_conf")
            pc = float(pc_raw) if pc_raw is not None else 0.5
            if (not math.isfinite(pc)) or pc <= 0.0:
                pc = 1e-6
            pc = max(1e-6, pc)
            sc = pl + cfg.score_conf_weight * math.log(pc)
            if not math.isfinite(sc):
                sc = -1e18
            if best_pane_tuple is None or sc > best_pane_score:
                best_pane_score = sc
                best_pane_tuple = (pb, pane_img, raw_p, lb_p, xy_p_local, unp_p)
        assert best_pane_tuple is not None
        pane_box, active_img, raw_s1, lb_tf, xy_active, unp_s1 = best_pane_tuple
        active_w, active_h = pane_box.width, pane_box.height
        x1_orig, y1_orig = pane_box.crop_norm1000_to_orig_norm1000(xy_active[0], xy_active[1])
    else:
        active_img = image
        active_w, active_h = ow, oh
        raw_s1, lb_tf, [x1_orig, y1_orig], unp_s1 = _run_s1_on_img(image)

    hm = raw_s1.get("pointer_logits")
    if hm is None:
        hm = raw_s1.get("heatmap")
    if hm is None:
        # Construct peaked synthetic logits in active-view letterbox grid coords when predictor only returned coords
        import numpy as _np
        xy_lb_fb = unp_s1.get("xy_norm1000") or ([xy_active[0], xy_active[1]] if pane_box is not None else [x1_orig, y1_orig])
        lx_fb = float(xy_lb_fb[0]) if math.isfinite(float(xy_lb_fb[0])) else 500.0
        ly_fb = float(xy_lb_fb[1]) if math.isfinite(float(xy_lb_fb[1])) else 500.0
        gx_i = min(gw - 1, max(0, int(round(lx_fb / 1000.0 * gw - 0.5))))
        gy_i = min(gh - 1, max(0, int(round(ly_fb / 1000.0 * gh - 0.5))))
        hm = _np.full((gh * gw,), -10.0, dtype=_np.float32)
        hm[gy_i * gw + gx_i] = 10.0
    p_hit = raw_s1.get("p_hit")
    p_hit_f = float(p_hit) if p_hit is not None else None
    if p_hit_f is not None and not math.isfinite(p_hit_f):
        p_hit_f = None
    dec = router.plan(
        hm,
        orig_w=active_w,
        orig_h=active_h,
        p_hit=p_hit_f,
        letterbox_tf=lb_tf,
        unproject_letterbox=True,
    )

    # Step 2: Selective Pass-2 mid-zoom (0 crops on FHD, 1 crop on Q1-Q3, 2 crops on Q4/Q5)
    x2_orig, y2_orig = x1_orig, y1_orig
    escalate_fine = False
    disagreement = 0.0
    present_out = unp_s1.get("present_logit")
    peak_conf_out = unp_s1.get("ptr_peak_conf")
    if dec.num_crops > 0 and dec.crop_boxes:
        cands: list[CropVerificationCandidate] = []
        for pk, cb in zip(dec.peaks[: len(dec.crop_boxes)], dec.crop_boxes):
            crop_pil = cb.crop_image(active_img)
            raw_c, lb_c, _, unp_c = _run_s1_on_img(crop_pil)
            unp_cm = _unpack_stage_pred(raw_c, coord_mode=coord_mode, fusion_alpha=fusion_alpha)
            cx_lb, cy_lb = unp_cm["xy_norm1000"]
            cx_crop, cy_crop = letterbox_norm1000_to_orig_norm1000(float(cx_lb), float(cy_lb), lb_c, clamp=True)
            c_pl_raw = unp_c.get("present_logit")
            c_pl = float(c_pl_raw) if (c_pl_raw is not None and math.isfinite(float(c_pl_raw))) else 0.0
            c_pc_raw = unp_c.get("ptr_peak_conf")
            c_pc = float(c_pc_raw) if (c_pc_raw is not None and math.isfinite(float(c_pc_raw))) else None
            cands.append(
                CropVerificationCandidate(
                    peak=pk,
                    crop_box=cb,
                    pred_crop_norm1000=(cx_crop, cy_crop),
                    present_logit=c_pl,
                    crop_peak_conf=c_pc,
                )
            )
        p1_active = (float(xy_active[0]), float(xy_active[1])) if pane_box is not None else (float(x1_orig), float(y1_orig))
        ver = router.select_winner(cands, pass1_orig_norm1000=p1_active)
        ax2, ay2 = ver.pred_orig_norm1000
        if pane_box is not None:
            x2_orig, y2_orig = pane_box.crop_norm1000_to_orig_norm1000(ax2, ay2)
        else:
            x2_orig, y2_orig = ax2, ay2
        escalate_fine = bool(ver.escalate_fine_snap)
        disagreement = float(ver.disagreement_norm1000)
        win_c = cands[ver.winner_idx]
        present_out = win_c.present_logit
        peak_conf_out = win_c.crop_peak_conf

    # Step 3: Conditional Pass-3 2x fine snap (448x256 -> 2x M=448 or 672x384 -> 2x M=1008)
    x3_orig, y3_orig = x2_orig, y2_orig
    used_pass3 = False
    should_p3 = (
        use_pass3_fine_snap
        and max(ow, oh) >= cfg.high_res_min_dim
        and (
            escalate_fine
            or dec.entropy_norm > cfg.entropy_thresh
            or (p_hit_f is not None and p_hit_f < cfg.p_hit_thresh)
        )
    )
    if should_p3:
        used_pass3 = True
        p3_box = compute_2x_pass2_crop_box(
            orig_w=ow,
            orig_h=oh,
            center_x_norm1000=x2_orig,
            center_y_norm1000=y2_orig,
            crop_w=pass3_crop_w,
            crop_h=pass3_crop_h,
        )
        p3_img = p3_box.crop_image(image)
        fine_fn = stage2_fine_predict_fn if stage2_fine_predict_fn is not None else stage1_predict_fn
        if stage2_fine_predict_fn is not None:
            target_hw = getattr(stage2_fine_predict_fn, "_stage_target_hw", None)
            if target_hw is not None:
                lb_p3, lb_tf3 = letterbox_image(p3_img, target_h=int(target_hw[0]), target_w=int(target_hw[1]))
                raw_p3 = fine_fn(lb_p3, instruction)
                p3_unp = _unpack_stage_pred(raw_p3, coord_mode=coord_mode, fusion_alpha=fusion_alpha)
                p3_xy = p3_unp["xy_norm1000"]
                p3_cx, p3_cy = letterbox_norm1000_to_orig_norm1000(float(p3_xy[0]), float(p3_xy[1]), lb_tf3, clamp=True)
                x3_orig, y3_orig = p3_box.crop_norm1000_to_orig_norm1000(p3_cx, p3_cy)
            else:
                raw_p3 = fine_fn(p3_img, instruction)
                p3_unp = _unpack_stage_pred(raw_p3, coord_mode=coord_mode, fusion_alpha=fusion_alpha)
                p3_xy = p3_unp["xy_norm1000"]
                x3_orig, y3_orig = p3_box.crop_norm1000_to_orig_norm1000(float(p3_xy[0]), float(p3_xy[1]))
        else:
            lb_p3, lb_tf3 = letterbox_image(p3_img, target_h=overview_h, target_w=overview_w)
            raw_p3 = fine_fn(lb_p3, instruction)
            p3_unp = _unpack_stage_pred(raw_p3, coord_mode=coord_mode, fusion_alpha=fusion_alpha)
            p3_xy = p3_unp["xy_norm1000"]
            p3_cx, p3_cy = letterbox_norm1000_to_orig_norm1000(float(p3_xy[0]), float(p3_xy[1]), lb_tf3, clamp=True)
            x3_orig, y3_orig = p3_box.crop_norm1000_to_orig_norm1000(p3_cx, p3_cy)

    return {
        "stage1_xy_norm1000": [float(x1_orig), float(y1_orig)],
        "stage2_xy_norm1000": [float(x2_orig), float(y2_orig)],
        "stage3_xy_norm1000": [float(x3_orig), float(y3_orig)],
        "final_xy_norm1000": [float(x3_orig), float(y3_orig)],
        "decision": dec,
        "regime": dec.regime,
        "num_crops": int(dec.num_crops),
        "triggered_top2": bool(dec.triggered_top2),
        "used_ultrawide_two_pane": used_uw_two_pane,
        "used_pass3_fine_snap": used_pass3,
        "disagreement_norm1000": disagreement,
        "stage1_entropy_norm": float(dec.entropy_norm),
        "present_logit": present_out,
        "ptr_peak_conf": peak_conf_out,
        "p_hit": p_hit_f,
    }


def predict_three_stage_zero_gt(
    image: Any,
    instruction: str,
    stage1_predict_fn: Callable[[Any, str], Any],
    stage2_fine_predict_fn: Callable[[Any, str], Any],
    mid_predict_fn: Callable[[Any, str], Any] | None = None,
    overview_h: int = STAGE1_IMAGE_H,
    overview_w: int = STAGE1_IMAGE_W,
    crop_h: int = STAGE2_IMAGE_H,
    crop_w: int = STAGE2_IMAGE_W,
    high_res_threshold: int = HIGH_RES_THREE_STAGE_MIN_DIM,
    max_mid_crop_w: int = MID_ZOOM_MAX_W,
    max_mid_crop_h: int = MID_ZOOM_MAX_H,
    coord_mode: str = "fused_local",
    fusion_alpha: float = 0.5,
    stage1_high_res_unified: bool = True,
) -> dict[str, Any]:
    """Zero-GT-peeking 3-stage coarse -> Mid-2x -> 1:1 native zoom inference.

    Intentionally accepts ONLY (image, instruction) and NEVER receives ground-truth coords:
      - Stage 1 (coarse): full screen -> letterbox (overview_h, overview_w) -> (x1, y1).
      - If max(orig_w, orig_h) >= high_res_threshold (default 2000px):
          - Stage 2 (Mid-2x): aspect-matched clamped window min(orig_w, 1792) x min(orig_h, 1024)
            centered strictly at (x1, y1) -> letterbox (overview_h, overview_w) -> (x2, y2).
          - Stage 3 (Fine 1:1): native (crop_h, crop_w) patch centered strictly at (x2, y2) -> (x3, y3).
      - Else (< 2000px):
          - Fast 2-stage fallback: Stage 2 (Mid) is bypassed (x2, y2) = (x1, y1), and
            Stage 3 (Fine 1:1) crops directly around (x1, y1) -> (x3, y3).
    """
    ow, oh = image.size
    use_3s = should_use_three_stage(ow, oh, threshold_px=high_res_threshold)
    lb_img, lb_tf = letterbox_image(image, target_h=overview_h, target_w=overview_w)
    raw_s1 = stage1_predict_fn(lb_img, instruction)
    # v10 forensics (+4.11pp S1 routing): on high-res (>=2000px) screens, route Stage 1 with pure 2D pointer
    # ('unified') instead of simcc-blended 'fused_local' to avoid -5.44pp coarse capture drag.
    s1_route_mode = "unified" if (stage1_high_res_unified and use_3s) else coord_mode
    s1_unp = _unpack_stage_pred(raw_s1, coord_mode=s1_route_mode, fusion_alpha=fusion_alpha)
    p1_lb = s1_unp["xy_norm1000"]
    s1_ent = raw_s1.get("entropy_norm") if isinstance(raw_s1, dict) else None
    x1_orig, y1_orig = letterbox_norm1000_to_orig_norm1000(float(p1_lb[0]), float(p1_lb[1]), lb_tf, clamp=True)
    mid_tf = None
    p2_mid_local: list[float] | None = None
    s2_ent: float | None = None
    if use_3s:
        mid_fn = mid_predict_fn if mid_predict_fn is not None else stage1_predict_fn
        mid_tf = compute_mid_zoom_transform(
            orig_w=ow,
            orig_h=oh,
            center_x_norm1000=x1_orig,
            center_y_norm1000=y1_orig,
            target_h=overview_h,
            target_w=overview_w,
            max_crop_w=max_mid_crop_w,
            max_crop_h=max_mid_crop_h,
        )
        mid_img = extract_mid_zoom_pil(image, mid_tf)
        raw_s2 = mid_fn(mid_img, instruction)
        s2_ent = raw_s2.get("entropy_norm") if isinstance(raw_s2, dict) else None
        raw_p2 = _unpack_stage_pred(raw_s2, coord_mode=coord_mode, fusion_alpha=fusion_alpha)["xy_norm1000"]
        p2_mid_local = [float(raw_p2[0]), float(raw_p2[1])]
        x2_orig, y2_orig = mid_zoom_norm1000_to_orig_norm1000(p2_mid_local[0], p2_mid_local[1], mid_tf, clamp=True)
    else:
        x2_orig, y2_orig = x1_orig, y1_orig

    zc_tf = compute_zoom_crop_transform(
        orig_w=ow,
        orig_h=oh,
        center_x_norm1000=x2_orig,
        center_y_norm1000=y2_orig,
        crop_h=crop_h,
        crop_w=crop_w,
        jitter_x_px=0.0,
        jitter_y_px=0.0,
        clamp_to_bounds=True,
    )
    crop_img = extract_zoom_crop_pil(image, zc_tf)
    raw_s3 = stage2_fine_predict_fn(crop_img, instruction)
    s3_ent = raw_s3.get("entropy_norm") if isinstance(raw_s3, dict) else None
    p3_unp = _unpack_stage_pred(raw_s3, coord_mode=coord_mode, fusion_alpha=fusion_alpha)
    p3_crop = p3_unp["xy_norm1000"]
    x3_orig, y3_orig = zoom_norm1000_to_orig_norm1000(float(p3_crop[0]), float(p3_crop[1]), zc_tf, clamp=True)

    return {
        "used_three_stage": use_3s,
        "stage1_xy_norm1000": [x1_orig, y1_orig],
        "stage2_xy_norm1000": [x2_orig, y2_orig],
        "stage3_xy_norm1000": [x3_orig, y3_orig],
        "stage1_lb_xy_norm1000": [float(p1_lb[0]), float(p1_lb[1])],
        "stage2_mid_xy_norm1000": p2_mid_local,
        "stage3_crop_xy_norm1000": [float(p3_crop[0]), float(p3_crop[1])],
        "stage1_entropy_norm": s1_ent,
        "stage2_entropy_norm": s2_ent,
        "stage3_entropy_norm": s3_ent,
        "present_logit": p3_unp.get("present_logit"),
        "ptr_peak_conf": p3_unp.get("ptr_peak_conf"),
        "letterbox": lb_tf,
        "mid_zoom": mid_tf,
        "zoom_crop": zc_tf,
    }


def predict_two_pass_m1008_zoom_zero_gt(
    image: Any,
    instruction: str,
    stage1_predict_fn: Callable[[Any, str], Any],
    overview_h: int = STAGE1_IMAGE_H,
    overview_w: int = STAGE1_IMAGE_W,
    zoom_crop_frac: float = 0.35,
    coord_mode: str = "fused_local",
    fusion_alpha: float = 0.5,
) -> dict[str, Any]:
    """Zero-GT 2-pass eval: Pass 1 full M=1008 (pure unified_ptr routing) -> Pass 2 0.35x aspect-preserving M=1008 crop."""
    ow, oh = image.size
    lb_img, lb_tf = letterbox_image(image, target_h=overview_h, target_w=overview_w)
    raw_s1 = stage1_predict_fn(lb_img, instruction)
    p1_ptr_lb = _unpack_stage_pred(raw_s1, coord_mode="unified", fusion_alpha=fusion_alpha)["xy_norm1000"]
    p1_fused_lb = _unpack_stage_pred(raw_s1, coord_mode=coord_mode, fusion_alpha=fusion_alpha)["xy_norm1000"]
    x1_ptr, y1_ptr = letterbox_norm1000_to_orig_norm1000(float(p1_ptr_lb[0]), float(p1_ptr_lb[1]), lb_tf, clamp=True)
    x1_fused, y1_fused = letterbox_norm1000_to_orig_norm1000(float(p1_fused_lb[0]), float(p1_fused_lb[1]), lb_tf, clamp=True)

    frac = max(0.15, min(1.0, float(zoom_crop_frac)))
    cw = max(1, min(ow, int(round(float(ow) * frac))))
    ch = max(1, min(oh, int(round(float(oh) * frac))))
    mid_tf = compute_mid_zoom_transform(
        orig_w=ow,
        orig_h=oh,
        center_x_norm1000=x1_ptr,
        center_y_norm1000=y1_ptr,
        target_h=overview_h,
        target_w=overview_w,
        crop_w_override=cw,
        crop_h_override=ch,
    )
    zoom_img = extract_mid_zoom_pil(image, mid_tf)
    raw_p2 = stage1_predict_fn(zoom_img, instruction)
    p2_local = _unpack_stage_pred(raw_p2, coord_mode=coord_mode, fusion_alpha=fusion_alpha)["xy_norm1000"]
    x2_orig, y2_orig = mid_zoom_norm1000_to_orig_norm1000(float(p2_local[0]), float(p2_local[1]), mid_tf, clamp=True)
    return {
        "stage1_ptr_xy_norm1000": [x1_ptr, y1_ptr],
        "stage1_fused_xy_norm1000": [x1_fused, y1_fused],
        "pass2_zoom_xy_norm1000": [x2_orig, y2_orig],
        "letterbox": lb_tf,
        "mid_zoom": mid_tf,
    }


def predict_ground_cascade_zero_gt(
    image: Any,
    instruction: str,
    stage1_predict_fn: Callable[[Any, str], Any],
    overview_h: int = STAGE1_IMAGE_H,
    overview_w: int = STAGE1_IMAGE_W,
    zoom_crop_frac: float = 0.35,
    agreement_tau_norm1000: float = 25.0,
    fovea_alpha: float = 8.0,
    fovea_sigma: float = 0.10,
    coord_mode: str = "unified",
    fusion_alpha: float = 0.5,
) -> dict[str, Any]:
    """Zero-GT GroundCascade agreement gate: s1 -> fovea_cluster; escalate to rigid 0.35x only on disagreement."""
    import math as _math
    import numpy as _np
    from stage_a.foveafocus import FoveatedWarp2D, cluster_peaks_norm01

    ow, oh = image.size
    lb_img, lb_tf = letterbox_image(image, target_h=overview_h, target_w=overview_w)
    raw_s1 = stage1_predict_fn(lb_img, instruction)
    u1 = _unpack_stage_pred(raw_s1, coord_mode=coord_mode, fusion_alpha=fusion_alpha)
    p1_lb = u1["xy_norm1000"]
    x1, y1 = letterbox_norm1000_to_orig_norm1000(float(p1_lb[0]), float(p1_lb[1]), lb_tf, clamp=True)

    # Extract heatmap peaks via r=2 2D NMS (zero GT peeking, matching probe_v10_foveafocus.py)
    peaks_norm01: list[tuple[float, float, float]] = []
    hm = raw_s1.get("pointer_heatmap") if isinstance(raw_s1, dict) else None
    if hm is None and isinstance(raw_s1, dict) and raw_s1.get("pointer_attn") is not None and raw_s1.get("grid_hw") is not None:
        gh_p, gw_p = raw_s1["grid_hw"]
        pa = raw_s1["pointer_attn"]
        hm = (pa.detach().float().cpu().numpy() if hasattr(pa, "detach") else _np.asarray(pa, dtype=_np.float64)).reshape(int(gh_p), int(gw_p))
    if hm is not None:
        hm_arr = _np.asarray(hm, dtype=_np.float64)
        if hm_arr.ndim == 2 and hm_arr.size > 0:
            if not bool(_np.isfinite(hm_arr).all()):
                raise ValueError("predict_ground_cascade_zero_gt received non-finite pointer_heatmap values")
            gh, gw = hm_arr.shape
            order = _np.argsort(-hm_arr.ravel(), kind="stable")
            suppressed = _np.zeros((gh, gw), dtype=bool)
            nms_r = 2
            for idx in order:
                if len(peaks_norm01) >= 16:
                    break
                gy, gx = divmod(int(idx), gw)
                if suppressed[gy, gx]:
                    continue
                val = float(hm_arr[gy, gx])
                if val <= 0.0:
                    break
                lx = ((gx + 0.5) / float(gw)) * 1000.0
                ly = ((gy + 0.5) / float(gh)) * 1000.0
                ox, oy = letterbox_norm1000_to_orig_norm1000(lx, ly, lb_tf, clamp=True)
                peaks_norm01.append((ox / 1000.0, oy / 1000.0, val))
                y0, y1_s = max(0, gy - nms_r), min(gh, gy + nms_r + 1)
                x0, x1_s = max(0, gx - nms_r), min(gw, gx + nms_r + 1)
                suppressed[y0:y1_s, x0:x1_s] = True
    if not peaks_norm01:
        peaks_norm01 = [(x1 / 1000.0, y1 / 1000.0, 1.0)]

    clusters = cluster_peaks_norm01(peaks_norm01)
    alpha_eff = float(fovea_alpha) * float(max(1, len(clusters)))
    fw = FoveatedWarp2D.build(
        orig_w=ow,
        orig_h=oh,
        peaks_norm01=clusters,
        target_w=overview_w,
        target_h=overview_h,
        alpha=alpha_eff,
        sigma=float(fovea_sigma),
    )
    fov_img = fw.apply_to_pil(image)
    raw_fov = stage1_predict_fn(fov_img, instruction)
    p_fov_lb = _unpack_stage_pred(raw_fov, coord_mode=coord_mode, fusion_alpha=fusion_alpha)["xy_norm1000"]
    xf, yf = fw.warped_lb_norm1000_to_orig_norm1000(float(p_fov_lb[0]), float(p_fov_lb[1]))

    dist = _math.hypot(x1 - xf, y1 - yf)
    if dist <= float(agreement_tau_norm1000):
        return {
            "final_xy_norm1000": [xf, yf],
            "stage1_xy_norm1000": [x1, y1],
            "fovea_cluster_xy_norm1000": [xf, yf],
            "rigid_zoom_xy_norm1000": None,
            "s1_fovea_dist_norm1000": dist,
            "escalated": False,
            "num_passes": 2,
            "num_clusters": len(clusters),
        }

    frac = max(0.15, min(1.0, float(zoom_crop_frac)))
    cw = max(1, min(ow, int(round(float(ow) * frac))))
    ch = max(1, min(oh, int(round(float(oh) * frac))))
    mid_tf = compute_mid_zoom_transform(
        orig_w=ow,
        orig_h=oh,
        center_x_norm1000=x1,
        center_y_norm1000=y1,
        target_h=overview_h,
        target_w=overview_w,
        crop_w_override=cw,
        crop_h_override=ch,
    )
    zoom_img = extract_mid_zoom_pil(image, mid_tf)
    raw_p3 = stage1_predict_fn(zoom_img, instruction)
    p3_local = _unpack_stage_pred(raw_p3, coord_mode=coord_mode, fusion_alpha=fusion_alpha)["xy_norm1000"]
    x3, y3 = mid_zoom_norm1000_to_orig_norm1000(float(p3_local[0]), float(p3_local[1]), mid_tf, clamp=True)
    return {
        "final_xy_norm1000": [x3, y3],
        "stage1_xy_norm1000": [x1, y1],
        "fovea_cluster_xy_norm1000": [xf, yf],
        "rigid_zoom_xy_norm1000": [x3, y3],
        "s1_fovea_dist_norm1000": dist,
        "escalated": True,
        "num_passes": 3,
        "num_clusters": len(clusters),
    }


def score_three_stage_predictions(
    samples: list[NormalizedGroundingSample],
    preds_stage1_xy_norm1000: list[list[float]],
    preds_stage2_xy_norm1000: list[list[float]],
    preds_stage3_xy_norm1000: list[list[float]],
    benchmark: str,
    kill_gate: float,
) -> dict[str, Any]:
    """Score Stage 1 (coarse), Stage 2 (Mid-2x), and Stage 3 (1:1 fine) predictions."""
    if not (len(samples) == len(preds_stage1_xy_norm1000) == len(preds_stage2_xy_norm1000) == len(preds_stage3_xy_norm1000)):
        raise ValueError(
            f"length mismatch: samples={len(samples)}, s1={len(preds_stage1_xy_norm1000)}, "
            f"s2={len(preds_stage2_xy_norm1000)}, s3={len(preds_stage3_xy_norm1000)}"
        )
    rep1 = score_predictions(samples, preds_stage1_xy_norm1000, benchmark, kill_gate)
    rep2 = score_predictions(samples, preds_stage2_xy_norm1000, benchmark, kill_gate)
    rep3 = score_predictions(samples, preds_stage3_xy_norm1000, benchmark, kill_gate)

    def _transitions(pa: list[list[float]], pb: list[list[float]]) -> tuple[int, int, int, int]:
        rec = reg = trec = treg = 0
        for s, a, b in zip(samples, pa, pb):
            ha = point_in_bbox_norm1000(float(a[0]), float(a[1]), s.bbox_norm1000)
            hb = point_in_bbox_norm1000(float(b[0]), float(b[1]), s.bbox_norm1000)
            is_tiny = bbox_min_dim_px(s.bbox_norm1000, s.orig_size) < TINY_ICON_PX_THRESHOLD
            if (not ha) and hb:
                rec += 1
                if is_tiny:
                    trec += 1
            elif ha and (not hb):
                reg += 1
                if is_tiny:
                    treg += 1
        return rec, reg, trec, treg

    rec12, reg12, trec12, treg12 = _transitions(preds_stage1_xy_norm1000, preds_stage2_xy_norm1000)
    rec23, reg23, trec23, treg23 = _transitions(preds_stage2_xy_norm1000, preds_stage3_xy_norm1000)
    rec13, reg13, trec13, treg13 = _transitions(preds_stage1_xy_norm1000, preds_stage3_xy_norm1000)

    acc1 = rep1["overall"]["acc_exact"] or 0.0
    acc2 = rep2["overall"]["acc_exact"] or 0.0
    acc3 = rep3["overall"]["acc_exact"] or 0.0
    three_stage_count = sum(1 for s in samples if should_use_three_stage(s.orig_size[0], s.orig_size[1]))
    return {
        "benchmark": benchmark,
        "kill_gate": kill_gate,
        "three_stage_used_count": three_stage_count,
        "passed_kill_gate_stage1": rep1["passed_kill_gate"],
        "passed_kill_gate_stage2": rep2["passed_kill_gate"],
        "passed_kill_gate_stage3": rep3["passed_kill_gate"],
        "passed_kill_gate": rep3["passed_kill_gate"],
        "stage1": rep1,
        "stage2": rep2,
        "stage3": rep3,
        "delta_acc_s1_to_s2": round(acc2 - acc1, 4),
        "delta_acc_s2_to_s3": round(acc3 - acc2, 4),
        "delta_acc": round(acc3 - acc1, 4),
        "delta_mean_err_s1_to_s2": round(rep2["mean_center_err_norm1000"] - rep1["mean_center_err_norm1000"], 2),
        "delta_mean_err_s2_to_s3": round(rep3["mean_center_err_norm1000"] - rep2["mean_center_err_norm1000"], 2),
        "delta_mean_err_norm1000": round(rep3["mean_center_err_norm1000"] - rep1["mean_center_err_norm1000"], 2),
        "recovered_s1_to_s2": rec12,
        "regressed_s1_to_s2": reg12,
        "recovered_s2_to_s3": rec23,
        "regressed_s2_to_s3": reg23,
        "recovered_count": rec13,
        "regressed_count": reg13,
        "tiny_recovered_s1_to_s2": trec12,
        "tiny_regressed_s1_to_s2": treg12,
        "tiny_recovered_s2_to_s3": trec23,
        "tiny_regressed_s2_to_s3": treg23,
        "tiny_recovered_count": trec13,
        "tiny_regressed_count": treg13,
    }


def should_use_adaptive_tiling(
    orig_w: int,
    orig_h: int,
    min_area: int = ADAPTIVE_TILE_MIN_AREA,
    ultrawide_aspect: float = ADAPTIVE_TILE_ULTRAWIDE_ASPECT,
) -> bool:
    """Area/aspect trigger for adaptive tiling (replaces naive max(W, H) >= 2000).

    Triggers when `W * H >= 3_200_000` (QHD/4K/5K) OR landscape ultrawide `W / H > 2.2`
    (32:9 / 21:9 monitors). Skips `1920x1080` desktop (`2.07M px`) and `1080x2400`
    portrait mobile (`2.59M px`, note `H/W = 2.222` is a phone ratio, not ultrawide).
    """
    ow, oh = int(orig_w), int(orig_h)
    if ow <= 0 or oh <= 0:
        return False
    return (ow * oh) >= int(min_area) or (ow >= 2560 and (float(ow) / float(oh)) > float(ultrawide_aspect))


def compute_adaptive_tiles(
    orig_w: int,
    orig_h: int,
    stage1_w: int = STAGE1_IMAGE_W,
    stage1_h: int = STAGE1_IMAGE_H,
    min_area: int = ADAPTIVE_TILE_MIN_AREA,
    ultrawide_aspect: float = ADAPTIVE_TILE_ULTRAWIDE_ASPECT,
    qhd_4k_area_split: int = ADAPTIVE_TILE_QHD_4K_AREA_SPLIT,
    tile_frac_2x2: float = 0.60,
    tile_frac_3x3: float = 0.40,
) -> list[dict[str, Any]]:
    """Return aspect-aware adaptive tiles targeting ~0.55-0.65x per-tile scale (ZERO GT).

    - Landscape ultrawide (`W / H > 2.2`): `1x3` or `1x4` horizontal strips matched to
      `stage1_w / stage1_h` aspect ratio (letterbox padding < 15%, typically ~0%).
    - QHD / medium high-res (`W * H < 6e6`): `2x2` overlapping grid (`tile_frac=0.60`).
    - 4K / 5K (`W * H >= 6e6`): `3x3` overlapping grid (`tile_frac=0.40`).
    - Below trigger (`1920x1080`, `1080x2400` mobile, etc.): returns `[]`.
    """
    import math as _math

    ow, oh = int(orig_w), int(orig_h)
    if not should_use_adaptive_tiling(ow, oh, min_area=min_area, ultrawide_aspect=ultrawide_aspect):
        return []

    area = ow * oh
    aspect = float(ow) / float(oh)
    if aspect > float(ultrawide_aspect):
        target_aspect = float(max(1, int(stage1_w))) / float(max(1, int(stage1_h)))
        tw = max(1, min(ow, int(round(float(oh) * target_aspect))))
        th = oh
        min_cols = 1 if ow <= tw else (1 + int(_math.ceil(float(ow - tw) / max(1.0, 0.85 * float(tw)))))
        base_cols = 4 if (area >= int(qhd_4k_area_split) or (float(ow) / float(tw)) > 2.55) else 3
        n_cols = max(base_cols, min_cols)
        if n_cols == 1:
            xs = [0]
        else:
            xs = [int(round(float(ow - tw) * float(c) / float(n_cols - 1))) for c in range(n_cols)]
        grid_tag = f"1x{n_cols}"
        return [
            {"name": f"s0c{c}", "x0": x0, "y0": 0, "x1": x0 + tw, "y1": th, "grid": grid_tag}
            for c, x0 in enumerate(xs)
        ]

    if area < int(qhd_4k_area_split):
        tf = float(max(0.50, min(0.95, tile_frac_2x2)))
        tw = max(1, min(ow, int(round(float(ow) * tf))))
        th = max(1, min(oh, int(round(float(oh) * tf))))
        x_hi = max(0, ow - tw)
        y_hi = max(0, oh - th)
        return [
            {"name": "q00", "x0": 0, "y0": 0, "x1": tw, "y1": th, "grid": "2x2"},
            {"name": "q01", "x0": x_hi, "y0": 0, "x1": x_hi + tw, "y1": th, "grid": "2x2"},
            {"name": "q10", "x0": 0, "y0": y_hi, "x1": tw, "y1": y_hi + th, "grid": "2x2"},
            {"name": "q11", "x0": x_hi, "y0": y_hi, "x1": x_hi + tw, "y1": y_hi + th, "grid": "2x2"},
        ]

    # 4K / 5K: 3x3 overlapping grid (tile_frac=0.40 -> ~25% overlap per axis, ~0.59x scale)
    tf3 = float(max(0.35, min(0.60, tile_frac_3x3)))
    tw = max(1, min(ow, int(round(float(ow) * tf3))))
    th = max(1, min(oh, int(round(float(oh) * tf3))))
    xs = [int(round(float(ow - tw) * float(c) / 2.0)) for c in range(3)]
    ys = [int(round(float(oh - th) * float(r) / 2.0)) for r in range(3)]
    tiles: list[dict[str, Any]] = []
    for r, y0 in enumerate(ys):
        for c, x0 in enumerate(xs):
            tiles.append({"name": f"r{r}c{c}", "x0": x0, "y0": y0, "x1": x0 + tw, "y1": y0 + th, "grid": "3x3"})
    return tiles


def compute_overlapping_2x2_tiles(
    orig_w: int,
    orig_h: int,
    tile_frac: float = 0.60,
    min_dim: int = HIGH_RES_THREE_STAGE_MIN_DIM,
) -> list[dict[str, Any]]:
    """Return 4 overlapping 2x2 quadrant boxes (pure geometry, ZERO GT inputs).

    Returns an empty list if max(orig_w, orig_h) < min_dim.
    """
    ow, oh = int(orig_w), int(orig_h)
    if max(ow, oh) < int(min_dim):
        return []
    tf = float(max(0.50, min(0.95, tile_frac)))
    tw = max(1, min(ow, int(round(float(ow) * tf))))
    th = max(1, min(oh, int(round(float(oh) * tf))))
    x_hi = max(0, ow - tw)
    y_hi = max(0, oh - th)
    return [
        {"name": "q00", "x0": 0, "y0": 0, "x1": tw, "y1": th},
        {"name": "q01", "x0": x_hi, "y0": 0, "x1": x_hi + tw, "y1": th},
        {"name": "q10", "x0": 0, "y0": y_hi, "x1": tw, "y1": y_hi + th},
        {"name": "q11", "x0": x_hi, "y0": y_hi, "x1": x_hi + tw, "y1": y_hi + th},
    ]


def fuse_grounding_coords(
    ptr2d_xy_norm1000: Sequence[float] | None,
    simcc_xy_norm1000: Sequence[float] | None,
    alpha: float = 0.5,
) -> list[float]:
    """Fuse 2D Patch-Pointer and 1D SimCC coordinates in normalized [0, 1000] space."""
    import math as _math

    def _finite_xy(xy: Sequence[float], label: str) -> tuple[float, float]:
        x, y = float(xy[0]), float(xy[1])
        if not (_math.isfinite(x) and _math.isfinite(y)):
            raise ValueError(f"non-finite {label} coordinates in fuse_grounding_coords: ({x}, {y})")
        return x, y

    if ptr2d_xy_norm1000 is not None and simcc_xy_norm1000 is not None:
        alpha_f = float(alpha)
        if not _math.isfinite(alpha_f):
            raise ValueError(f"non-finite alpha in fuse_grounding_coords: {alpha!r}")
        px, py = _finite_xy(ptr2d_xy_norm1000, "ptr2d")
        sx, sy = _finite_xy(simcc_xy_norm1000, "simcc")
        a = max(0.0, min(1.0, alpha_f))
        return [
            max(0.0, min(1000.0, a * px + (1.0 - a) * sx)),
            max(0.0, min(1000.0, a * py + (1.0 - a) * sy)),
        ]
    if ptr2d_xy_norm1000 is not None:
        px, py = _finite_xy(ptr2d_xy_norm1000, "ptr2d")
        return [max(0.0, min(1000.0, px)), max(0.0, min(1000.0, py))]
    if simcc_xy_norm1000 is not None:
        sx, sy = _finite_xy(simcc_xy_norm1000, "simcc")
        return [max(0.0, min(1000.0, sx)), max(0.0, min(1000.0, sy))]
    return [500.0, 500.0]


def _score_tile_candidate(present_logit: float | None, ptr_peak_conf: float | None) -> float:
    """Symmetric 2x2 tile ranking score: present_logit + 0.5 * log(ptr_peak_conf)."""
    import math as _math

    if present_logit is not None and ptr_peak_conf is not None:
        return float(present_logit) + 0.5 * _math.log(max(float(ptr_peak_conf), 1e-6))
    if present_logit is not None:
        return float(present_logit)
    if ptr_peak_conf is not None:
        return _math.log(max(float(ptr_peak_conf), 1e-6))
    return 0.0


def _unpack_stage_pred(raw_pred: Any, coord_mode: str = "unified", fusion_alpha: float = 0.5) -> dict[str, Any]:
    """Normalize legacy (x, y) tuple or rich Stage-A-v4/v5 dict output."""
    if isinstance(raw_pred, dict):
        unified_xy = raw_pred.get("unified_xy_norm1000")
        ptr_xy = raw_pred.get("ptr2d_xy_norm1000")
        simcc_local_xy = raw_pred.get("simcc_local_xy_norm1000")
        simcc_xy = raw_pred.get("simcc_xy_norm1000")
        fused_local_xy = raw_pred.get("fused_local_xy_norm1000")
        base_xy = raw_pred.get("xy_norm1000")
        mode = str(coord_mode or "unified").lower()
        if mode in ("unified", "pointer", "legacy") and unified_xy is not None:
            chosen = [float(unified_xy[0]), float(unified_xy[1])]
        elif mode == "simcc_local" and simcc_local_xy is not None:
            chosen = [float(simcc_local_xy[0]), float(simcc_local_xy[1])]
        elif mode == "simcc" and simcc_xy is not None:
            chosen = [float(simcc_xy[0]), float(simcc_xy[1])]
        elif mode == "fused_local" and (unified_xy is not None and simcc_local_xy is not None) and abs(float(fusion_alpha) - 0.5) > 1e-9:
            # Audit #1 P2-2: honor explicit non-default fusion_alpha even when fused_local_xy_norm1000 is precomputed.
            chosen = fuse_grounding_coords(unified_xy, simcc_local_xy, alpha=fusion_alpha)
        elif mode == "fused_local" and fused_local_xy is not None:
            chosen = [float(fused_local_xy[0]), float(fused_local_xy[1])]
        elif mode == "fused_local" and (unified_xy is not None or simcc_local_xy is not None):
            chosen = fuse_grounding_coords(unified_xy, simcc_local_xy, alpha=fusion_alpha)
        elif mode == "ptr2d" and ptr_xy is not None:
            chosen = [float(ptr_xy[0]), float(ptr_xy[1])]
        elif mode == "fused" and (ptr_xy is not None or simcc_xy is not None):
            chosen = fuse_grounding_coords(ptr_xy, simcc_xy, alpha=fusion_alpha)
        elif base_xy is not None:
            chosen = [float(base_xy[0]), float(base_xy[1])]
        elif unified_xy is not None:
            chosen = [float(unified_xy[0]), float(unified_xy[1])]
        else:
            raise ValueError(f"prediction dict missing coordinate key: {sorted(raw_pred.keys())}")
        pres = raw_pred.get("present_logit")
        peak = raw_pred.get("ptr_peak_conf")
        score = _score_tile_candidate(
            float(pres) if pres is not None else None,
            float(peak) if peak is not None else None,
        )
        return {
            "xy_norm1000": chosen,
            "score": score,
            "present_logit": float(pres) if pres is not None else None,
            "ptr_peak_conf": float(peak) if peak is not None else None,
            "unified_xy_norm1000": [float(unified_xy[0]), float(unified_xy[1])] if unified_xy is not None else None,
            "ptr2d_xy_norm1000": [float(ptr_xy[0]), float(ptr_xy[1])] if ptr_xy is not None else None,
            "simcc_local_xy_norm1000": [float(simcc_local_xy[0]), float(simcc_local_xy[1])] if simcc_local_xy is not None else None,
            "simcc_xy_norm1000": [float(simcc_xy[0]), float(simcc_xy[1])] if simcc_xy is not None else None,
            "fused_local_xy_norm1000": [float(fused_local_xy[0]), float(fused_local_xy[1])] if fused_local_xy is not None else None,
        }
    return {
        "xy_norm1000": [float(raw_pred[0]), float(raw_pred[1])],
        "score": 0.0,
        "present_logit": None,
        "ptr_peak_conf": None,
        "unified_xy_norm1000": None,
        "ptr2d_xy_norm1000": None,
        "simcc_local_xy_norm1000": None,
        "simcc_xy_norm1000": None,
        "fused_local_xy_norm1000": None,
    }


def predict_tiled_2x2_three_stage_zero_gt(
    image: Any,
    instruction: str,
    stage1_predict_fn: Any,
    stage2_mid_predict_fn: Any,
    stage2_fine_predict_fn: Any,
    stage1_h: int = STAGE1_IMAGE_H,
    stage1_w: int = STAGE1_IMAGE_W,
    mid_max_w: int = MID_ZOOM_MAX_W,
    mid_max_h: int = MID_ZOOM_MAX_H,
    crop_h: int = STAGE2_IMAGE_H,
    crop_w: int = STAGE2_IMAGE_W,
    tile_frac: float = 0.60,
    min_dim: int = HIGH_RES_THREE_STAGE_MIN_DIM,
    coord_mode: str = "fused",
    fusion_alpha: float = 0.5,
    adaptive: bool = False,
    tile_beam_k: int = 1,
    keep_full_candidate: bool = False,
    min_area: int = ADAPTIVE_TILE_MIN_AREA,
    ultrawide_aspect: float = ADAPTIVE_TILE_ULTRAWIDE_ASPECT,
    qhd_4k_area_split: int = ADAPTIVE_TILE_QHD_4K_AREA_SPLIT,
) -> dict[str, Any]:
    """Zero-GT tiled Stage-1 -> Mid-2x -> 1:1 fine inference (legacy 2x2 or adaptive Top-K beam).

    CRITICAL: Accepts NO ground-truth bbox/point arguments!
    - When `adaptive=False` (legacy v4/v5 compat): uses `compute_overlapping_2x2_tiles`.
    - When `adaptive=True` (Stage A v6): uses area/aspect trigger + `1x3/1x4` ultrawide /
      `2x2` QHD / `3x3` 4K/5K tiles via `compute_adaptive_tiles`.
    - When `keep_full_candidate=True`: keeps `"full"` in the ranking pool.
    - When `tile_beam_k > 1`: routes top-K ranked Stage-1 candidates into Stage-2 Mid-2x
      + Stage-3 `1:1` native zoom (`crop_h x crop_w`) and picks final click strictly by
      native `1:1` `present_logit + 0.5 * log(ptr_peak_conf)`.
    """
    ow, oh = image.size
    if adaptive:
        tiles = compute_adaptive_tiles(
            ow,
            oh,
            stage1_w=stage1_w,
            stage1_h=stage1_h,
            min_area=min_area,
            ultrawide_aspect=ultrawide_aspect,
            qhd_4k_area_split=qhd_4k_area_split,
            tile_frac_2x2=tile_frac,
            tile_frac_3x3=0.40,
        )
    else:
        tiles = compute_overlapping_2x2_tiles(ow, oh, tile_frac=tile_frac, min_dim=min_dim)
    tile_grid = str(tiles[0].get("grid", "2x2")) if tiles else "full"

    # Full-screen Stage 1 baseline candidate (also provides single-frame 1-stage coord!)
    lb_full_img, lb_full_tf = letterbox_image(image, target_h=stage1_h, target_w=stage1_w)
    full_pred = _unpack_stage_pred(stage1_predict_fn(lb_full_img, instruction), coord_mode=coord_mode, fusion_alpha=fusion_alpha)
    full_x, full_y = letterbox_norm1000_to_orig_norm1000(full_pred["xy_norm1000"][0], full_pred["xy_norm1000"][1], lb_full_tf, clamp=True)
    candidates: list[dict[str, Any]] = [
        {
            "name": "full",
            "score": full_pred["score"],
            "present_logit": full_pred["present_logit"],
            "ptr_peak_conf": full_pred["ptr_peak_conf"],
            "orig_xy_norm1000": [full_x, full_y],
            "ptr2d_xy_norm1000": (
                list(letterbox_norm1000_to_orig_norm1000(full_pred["ptr2d_xy_norm1000"][0], full_pred["ptr2d_xy_norm1000"][1], lb_full_tf, clamp=True))
                if full_pred["ptr2d_xy_norm1000"] is not None
                else None
            ),
            "simcc_xy_norm1000": (
                list(letterbox_norm1000_to_orig_norm1000(full_pred["simcc_xy_norm1000"][0], full_pred["simcc_xy_norm1000"][1], lb_full_tf, clamp=True))
                if full_pred["simcc_xy_norm1000"] is not None
                else None
            ),
        }
    ]

    for tile in tiles:
        x0, y0, x1, y1 = int(tile["x0"]), int(tile["y0"]), int(tile["x1"]), int(tile["y1"])
        tw, th = max(1, x1 - x0), max(1, y1 - y0)
        tile_crop = image.crop((x0, y0, x1, y1))
        lb_t_img, lb_t_tf = letterbox_image(tile_crop, target_h=stage1_h, target_w=stage1_w)
        tp = _unpack_stage_pred(stage1_predict_fn(lb_t_img, instruction), coord_mode=coord_mode, fusion_alpha=fusion_alpha)
        tx_tile, ty_tile = letterbox_norm1000_to_orig_norm1000(tp["xy_norm1000"][0], tp["xy_norm1000"][1], lb_t_tf, clamp=True)
        tx_orig = max(0.0, min(1000.0, (float(x0) + (tx_tile / 1000.0) * float(tw)) / float(max(ow, 1)) * 1000.0))
        ty_orig = max(0.0, min(1000.0, (float(y0) + (ty_tile / 1000.0) * float(th)) / float(max(oh, 1)) * 1000.0))

        def _map_tile_xy(xy: list[float] | None) -> list[float] | None:
            if xy is None:
                return None
            lx, ly = letterbox_norm1000_to_orig_norm1000(xy[0], xy[1], lb_t_tf, clamp=True)
            return [
                max(0.0, min(1000.0, (float(x0) + (lx / 1000.0) * float(tw)) / float(max(ow, 1)) * 1000.0)),
                max(0.0, min(1000.0, (float(y0) + (ly / 1000.0) * float(th)) / float(max(oh, 1)) * 1000.0)),
            ]

        candidates.append(
            {
                "name": str(tile["name"]),
                "score": tp["score"],
                "present_logit": tp["present_logit"],
                "ptr_peak_conf": tp["ptr_peak_conf"],
                "orig_xy_norm1000": [tx_orig, ty_orig],
                "ptr2d_xy_norm1000": _map_tile_xy(tp["ptr2d_xy_norm1000"]),
                "simcc_xy_norm1000": _map_tile_xy(tp["simcc_xy_norm1000"]),
            }
        )

    tile_candidates = [c for c in candidates if c["name"] != "full"]
    if keep_full_candidate or not tile_candidates:
        rank_pool = candidates
    else:
        rank_pool = tile_candidates

    use_3s = bool(tiles)
    beam_k = max(1, min(int(tile_beam_k), len(rank_pool)))
    top_candidates = sorted(rank_pool, key=lambda c: float(c["score"]), reverse=True)[:beam_k]

    beam_results: list[dict[str, Any]] = []
    for cand in top_candidates:
        cx1, cy1 = float(cand["orig_xy_norm1000"][0]), float(cand["orig_xy_norm1000"][1])
        c_mid_tf = None
        if use_3s:
            c_mid_tf = compute_mid_zoom_transform(
                orig_w=ow,
                orig_h=oh,
                center_x_norm1000=cx1,
                center_y_norm1000=cy1,
                max_crop_w=mid_max_w,
                max_crop_h=mid_max_h,
                target_h=stage1_h,
                target_w=stage1_w,
            )
            mid_img = extract_mid_zoom_pil(image, c_mid_tf)
            p2 = _unpack_stage_pred(stage2_mid_predict_fn(mid_img, instruction), coord_mode=coord_mode, fusion_alpha=fusion_alpha)
            cx2, cy2 = mid_zoom_norm1000_to_orig_norm1000(p2["xy_norm1000"][0], p2["xy_norm1000"][1], c_mid_tf, clamp=True)
        else:
            cx2, cy2 = cx1, cy1

        c_zc_tf = compute_zoom_crop_transform(
            orig_w=ow,
            orig_h=oh,
            center_x_norm1000=cx2,
            center_y_norm1000=cy2,
            crop_h=crop_h,
            crop_w=crop_w,
            jitter_x_px=0.0,
            jitter_y_px=0.0,
            clamp_to_bounds=True,
        )
        crop_img = extract_zoom_crop_pil(image, c_zc_tf)
        p3 = _unpack_stage_pred(stage2_fine_predict_fn(crop_img, instruction), coord_mode=coord_mode, fusion_alpha=fusion_alpha)
        cx3, cy3 = zoom_norm1000_to_orig_norm1000(p3["xy_norm1000"][0], p3["xy_norm1000"][1], c_zc_tf, clamp=True)
        has_native_score = (p3["present_logit"] is not None) or (p3["ptr_peak_conf"] is not None)
        native_score = float(p3["score"]) if has_native_score else float(cand["score"])
        beam_results.append(
            {
                "name": str(cand["name"]),
                "stage1_score": float(cand["score"]),
                "native_score": native_score,
                "native_present_logit": p3["present_logit"],
                "native_ptr_peak_conf": p3["ptr_peak_conf"],
                "stage1_xy_norm1000": [cx1, cy1],
                "stage2_xy_norm1000": [cx2, cy2],
                "stage3_xy_norm1000": [cx3, cy3],
                "mid_zoom": c_mid_tf,
                "zoom_crop": c_zc_tf,
            }
        )

    best_beam = max(beam_results, key=lambda r: (float(r["native_score"]), float(r["stage1_score"])))
    x1_win, y1_win = best_beam["stage1_xy_norm1000"]
    x2_orig, y2_orig = best_beam["stage2_xy_norm1000"]
    x3_orig, y3_orig = best_beam["stage3_xy_norm1000"]

    return {
        "used_tiled_2x2": use_3s,
        "adaptive": bool(adaptive),
        "tile_grid": tile_grid,
        "tile_beam_k": beam_k,
        "winning_tile": best_beam["name"],
        "winning_score": float(best_beam["native_score"] if beam_k > 1 else best_beam["stage1_score"]),
        "beam_candidates": beam_results,
        "tile_candidates": candidates,
        "stage1_full_xy_norm1000": [full_x, full_y],
        "stage1_tiled_xy_norm1000": [x1_win, y1_win],
        "stage2_xy_norm1000": [x2_orig, y2_orig],
        "stage3_xy_norm1000": [x3_orig, y3_orig],
        "mid_zoom": best_beam["mid_zoom"],
        "zoom_crop": best_beam["zoom_crop"],
        "coord_mode": coord_mode,
    }


def predict_adaptive_tiled_three_stage_zero_gt(
    image: Any,
    instruction: str,
    stage1_predict_fn: Any,
    stage2_mid_predict_fn: Any,
    stage2_fine_predict_fn: Any,
    stage1_h: int = STAGE1_IMAGE_H,
    stage1_w: int = STAGE1_IMAGE_W,
    mid_max_w: int = MID_ZOOM_MAX_W,
    mid_max_h: int = MID_ZOOM_MAX_H,
    crop_h: int = STAGE2_IMAGE_H,
    crop_w: int = STAGE2_IMAGE_W,
    tile_beam_k: int = 2,
    keep_full_candidate: bool = True,
    coord_mode: str = "fused_local",
    fusion_alpha: float = 0.5,
) -> dict[str, Any]:
    """Stage A v6 default zero-GT adaptive tiling + Top-2 beam + global 'full' + fused_local."""
    return predict_tiled_2x2_three_stage_zero_gt(
        image=image,
        instruction=instruction,
        stage1_predict_fn=stage1_predict_fn,
        stage2_mid_predict_fn=stage2_mid_predict_fn,
        stage2_fine_predict_fn=stage2_fine_predict_fn,
        stage1_h=stage1_h,
        stage1_w=stage1_w,
        mid_max_w=mid_max_w,
        mid_max_h=mid_max_h,
        crop_h=crop_h,
        crop_w=crop_w,
        coord_mode=coord_mode,
        fusion_alpha=fusion_alpha,
        adaptive=True,
        tile_beam_k=tile_beam_k,
        keep_full_candidate=keep_full_candidate,
    )


def score_tiled_three_stage_predictions(
    samples: Sequence[NormalizedGroundingSample],
    preds_s1_full_norm1000: Sequence[Sequence[float]],
    preds_s3_un_tiled_norm1000: Sequence[Sequence[float]],
    preds_s3_tiled_norm1000: Sequence[Sequence[float]],
    benchmark: str,
    kill_gate: float,
    tiled_used_flags: Sequence[bool] | None = None,
    coord_mode_preds: dict[str, Sequence[Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """Score 1-stage, 3-stage, and 2x2+3-stage separately (plus optional head comparison)."""
    r1 = score_predictions(samples, preds_s1_full_norm1000, benchmark=benchmark, kill_gate=kill_gate)
    r3 = score_predictions(samples, preds_s3_un_tiled_norm1000, benchmark=benchmark, kill_gate=kill_gate)
    rt = score_predictions(samples, preds_s3_tiled_norm1000, benchmark=benchmark, kill_gate=kill_gate)
    a1 = r1["overall"].get("acc_exact") if r1["overall"].get("acc_exact") is not None else (r1["overall"]["acc"] or 0.0)
    a3 = r3["overall"].get("acc_exact") if r3["overall"].get("acc_exact") is not None else (r3["overall"]["acc"] or 0.0)
    at = rt["overall"].get("acc_exact") if rt["overall"].get("acc_exact") is not None else (rt["overall"]["acc"] or 0.0)
    mode_reports: dict[str, Any] = {}
    if coord_mode_preds:
        for mname, mpreds in coord_mode_preds.items():
            mr = score_predictions(samples, mpreds, benchmark=benchmark, kill_gate=kill_gate)
            mode_reports[mname] = {
                "acc": mr["overall"]["acc"],
                "hits": mr["overall"]["hits"],
                "total": mr["overall"]["total"],
                "mean_center_err_norm1000": mr["mean_center_err_norm1000"],
            }
    return {
        "benchmark": benchmark,
        "kill_gate": float(kill_gate),
        "stage1_full": r1,
        "stage3_untiled": r3,
        "stage3_tiled_2x2": rt,
        "tiled_used_count": sum(1 for f in tiled_used_flags if f) if tiled_used_flags is not None else 0,
        "delta_s1_to_s3": round(a3 - a1, 6),
        "delta_s3_to_tiled_2x2": round(at - a3, 6),
        "delta_s1_to_tiled_2x2": round(at - a1, 6),
        "passed_kill_gate_tiled_2x2": bool(rt["passed_kill_gate"]),
        "coord_mode_comparison": mode_reports,
    }


def _fmt_acc_pct_for_gate(overall: dict[str, Any], gate: float, passed: bool) -> str:
    acc_val = overall.get("acc_exact")
    if acc_val is None:
        acc_val = overall.get("acc") or 0.0
    pct = float(acc_val) * 100.0
    s2 = f"{pct:.2f}%"
    # Never display a rounded percentage that contradicts the exact kill-gate verdict.
    if (not passed and round(pct, 2) >= round(float(gate) * 100.0, 2)) or (
        passed and round(pct, 2) < round(float(gate) * 100.0, 2)
    ):
        return f"{pct:.4f}%"
    return s2


def render_tiled_three_stage_markdown_summary(reports: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# Stage A v4 Tiled 2x2 + Three-Stage Grounding Evaluation Summary", ""]
    for rep in reports:
        r1, r3, rt = rep["stage1_full"], rep["stage3_untiled"], rep["stage3_tiled_2x2"]
        o1, o3, ot = r1["overall"], r3["overall"], rt["overall"]
        a1 = (o1.get("acc_exact") if o1.get("acc_exact") is not None else (o1["acc"] or 0.0)) * 100.0
        a3 = (o3.get("acc_exact") if o3.get("acc_exact") is not None else (o3["acc"] or 0.0)) * 100.0
        at_s = _fmt_acc_pct_for_gate(ot, rep["kill_gate"], bool(rep["passed_kill_gate_tiled_2x2"]))
        gate_pct = rep["kill_gate"] * 100.0
        status = "PASS" if rep["passed_kill_gate_tiled_2x2"] else "FAIL"
        lines.append(f"## {rep['benchmark']} - {status} (2x2+3-stage: {at_s} vs gate {gate_pct:.1f}%)")
        lines.append(f"- 1-stage (full): `{o1['hits']}/{o1['total']}` (`{a1:.2f}%`), err `{r1['mean_center_err_norm1000']}`")
        lines.append(f"- 3-stage (single-frame->mid-2x->1:1): `{o3['hits']}/{o3['total']}` (`{a3:.2f}%`), err `{r3['mean_center_err_norm1000']}`")
        lines.append(f"- 2x2+3-stage (zero-GT tiled->mid-2x->1:1): `{ot['hits']}/{ot['total']}` (`{at_s}`), err `{rt['mean_center_err_norm1000']}`")
        lines.append(f"- Delta 3-stage -> 2x2+3-stage: `{rep['delta_s3_to_tiled_2x2']*100:+.2f}%`")
        cm = rep.get("coord_mode_comparison") or {}
        if cm:
            parts = [f"{k}=`{(v['acc'] or 0.0)*100:.2f}%`" for k, v in cm.items()]
            lines.append("- Coord mode compare: " + " | ".join(parts))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_three_stage_markdown_summary(reports: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# Stage A v3 Three-Stage Grounding Evaluation Summary", ""]
    for rep in reports:
        s1, s2, s3 = rep["stage1"], rep["stage2"], rep["stage3"]
        ov1, ov2, ov3 = s1["overall"], s2["overall"], s3["overall"]
        a1 = (ov1["acc"] or 0.0) * 100.0
        a2 = (ov2["acc"] or 0.0) * 100.0
        a3 = (ov3["acc"] or 0.0) * 100.0
        gate_pct = rep["kill_gate"] * 100.0
        status = "PASS" if rep["passed_kill_gate_stage3"] else "FAIL"
        lines.append(f"## {rep['benchmark']} - {status} (Stage 3: {a3:.2f}% vs gate {gate_pct:.1f}%)")
        lines.append(f"- 3-stage high-res rows (`>= {HIGH_RES_THREE_STAGE_MIN_DIM}px`): `{rep.get('three_stage_used_count', 0)}/{ov3['total']}`")
        lines.append(f"- Stage 1 (coarse `{STAGE1_IMAGE_H}x{STAGE1_IMAGE_W}`): `{ov1['hits']}/{ov1['total']}` (`{a1:.2f}%`), mean err `{s1['mean_center_err_norm1000']}`")
        lines.append(f"- Stage 2 (mid-2x up to `{MID_ZOOM_MAX_W}x{MID_ZOOM_MAX_H}` -> `{STAGE1_IMAGE_H}x{STAGE1_IMAGE_W}`): `{ov2['hits']}/{ov2['total']}` (`{a2:.2f}%`), mean err `{s2['mean_center_err_norm1000']}`")
        lines.append(f"- Stage 3 (1:1 fine `{STAGE2_IMAGE_H}x{STAGE2_IMAGE_W}`): `{ov3['hits']}/{ov3['total']}` (`{a3:.2f}%`), mean err `{s3['mean_center_err_norm1000']}`")
        lines.append(
            f"- Delta s1->s2: `{rep['delta_acc_s1_to_s2']*100:+.2f}%` (rec `{rep['recovered_s1_to_s2']}`, reg `{rep['regressed_s1_to_s2']}`) | "
            f"s2->s3: `{rep['delta_acc_s2_to_s3']*100:+.2f}%` (rec `{rep['recovered_s2_to_s3']}`, reg `{rep['regressed_s2_to_s3']}`) | "
            f"total: `{rep['delta_acc']*100:+.2f}%`"
        )
        ti1, ti2, ti3 = s1["tiny_lt25px"], s2["tiny_lt25px"], s3["tiny_lt25px"]
        if ti3["total"] > 0:
            lines.append(
                f"- Tiny icons (`<25px`): s1 `{ti1['hits']}/{ti1['total']}` (`{(ti1['acc'] or 0)*100:.2f}%`) -> "
                f"s2 `{ti2['hits']}/{ti2['total']}` (`{(ti2['acc'] or 0)*100:.2f}%`) -> "
                f"s3 `{ti3['hits']}/{ti3['total']}` (`{(ti3['acc'] or 0)*100:.2f}%`)"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_two_stage_markdown_summary(reports: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# Stage A v2 Two-Stage Grounding Evaluation Summary", ""]
    for rep in reports:
        s1 = rep["stage1"]
        s2 = rep["stage2"]
        ov1, ov2 = s1["overall"], s2["overall"]
        a1 = (ov1["acc"] or 0.0) * 100.0
        a2 = (ov2["acc"] or 0.0) * 100.0
        gate_pct = rep["kill_gate"] * 100.0
        status = "PASS" if rep["passed_kill_gate_stage2"] else "FAIL"
        lines.append(f"## {rep['benchmark']} - {status} (Stage 2: {a2:.2f}% vs gate {gate_pct:.1f}%)")
        lines.append(f"- Stage 1 (overview `{STAGE1_IMAGE_H}x{STAGE1_IMAGE_W}`): `{ov1['hits']}/{ov1['total']}` (`{a1:.2f}%`), mean err `{s1['mean_center_err_norm1000']}`")
        lines.append(f"- Stage 2 (1:1 zoom `{STAGE2_IMAGE_H}x{STAGE2_IMAGE_W}`): `{ov2['hits']}/{ov2['total']}` (`{a2:.2f}%`), mean err `{s2['mean_center_err_norm1000']}`")
        lines.append(f"- Delta: `{rep['delta_acc']*100:+.2f}%` acc, `{rep['delta_mean_err_norm1000']:+.2f}` err, recovered `{rep['recovered_count']}`, regressed `{rep['regressed_count']}`")
        ti1, ti2 = s1["tiny_lt25px"], s2["tiny_lt25px"]
        if ti2["total"] > 0:
            ta1 = (ti1["acc"] or 0.0) * 100.0
            ta2 = (ti2["acc"] or 0.0) * 100.0
            lines.append(f"- Tiny icons (`<25px`): Stage 1 `{ti1['hits']}/{ti1['total']}` (`{ta1:.2f}%`) -> Stage 2 `{ti2['hits']}/{ti2['total']}` (`{ta2:.2f}%`), recovered `{rep['tiny_recovered_count']}`, regressed `{rep['tiny_regressed_count']}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_markdown_summary(reports: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# Stage A Grounding Evaluation Summary", ""]
    for rep in reports:
        ov = rep["overall"]
        acc_s = _fmt_acc_pct_for_gate(ov, rep["kill_gate"], bool(rep["passed_kill_gate"]))
        gate_pct = rep["kill_gate"] * 100.0
        status = "PASS" if rep["passed_kill_gate"] else "FAIL"
        lines.append(f"## {rep['benchmark']} - {status} ({acc_s} vs gate {gate_pct:.1f}%)")
        lines.append(f"- Overall: `{ov['hits']}/{ov['total']}` (`{acc_s}`), mean center error: `{rep['mean_center_err_norm1000']}` (0-1000)")
        ti = rep["tiny_lt25px"]
        if ti["total"] > 0:
            lines.append(f"- Tiny icons (`<25px` min dim): `{ti['hits']}/{ti['total']}` (`{(ti['acc'] or 0.0)*100:.2f}%`)")
        if rep["by_ui_type"]:
            ui_str = ", ".join(f"{k}: {v['hits']}/{v['total']} ({(v['acc'] or 0)*100:.1f}%)" for k, v in rep["by_ui_type"].items())
            lines.append(f"- By UI type: {ui_str}")
        if rep["by_platform"]:
            pl_str = ", ".join(f"{k}: {v['hits']}/{v['total']} ({(v['acc'] or 0)*100:.1f}%)" for k, v in rep["by_platform"].items())
            lines.append(f"- By platform: {pl_str}")
        if rep["benchmark"] == "screenspot_pro" and rep["by_application"]:
            lines.append("")
            lines.append("| Application | Hits / Total | Acc |")
            lines.append("|---|---:|---:|")
            for app, st in rep["by_application"].items():
                lines.append(f"| `{app}` | {st['hits']}/{st['total']} | {(st['acc'] or 0)*100:.1f}% |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def evaluate_hf_benchmarks(
    predict_fn: Callable[[NormalizedGroundingSample], list[float]],
    max_samples: int | None = None,
    include_v2: bool = True,
    include_pro: bool = True,
    save_preds_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run live HF ScreenSpot-v2 and ScreenSpot-Pro evaluations via a caller predict_fn."""
    from datasets import load_dataset  # type: ignore
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
    from PIL import Image

    reports: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []
    if include_v2:
        ds = load_dataset(HF_REPOS["screenspot_v2"], split="test", streaming=True)
        samples: list[NormalizedGroundingSample] = []
        preds: list[list[float]] = []
        for i, row in enumerate(ds):
            s = normalize_screenspot_v2_row(row, variant="hongxinli")
            if s is None:
                continue
            p_xy = predict_fn(s)
            samples.append(s)
            preds.append(p_xy)
            if save_preds_path is not None:
                pred_records.append(
                    build_eval_pred_record(
                        s,
                        benchmark="screenspot_v2",
                        index=len(samples) - 1,
                        pred_xy_norm1000=p_xy,
                        stage1_xy_norm1000=p_xy,
                    )
                )
            if max_samples is not None and len(samples) >= max_samples:
                break
        reports.append(score_predictions(samples, preds, "screenspot_v2", KILL_GATE_SCREENSPOT_V2))

    if include_pro:
        files = list_repo_files(HF_REPOS["screenspot_pro"], repo_type="dataset")
        ann_files = sorted(f for f in files if f.startswith("annotations/") and f.endswith(".json"))
        samples = []
        preds = []
        for af in ann_files:
            local_ann = hf_hub_download(HF_REPOS["screenspot_pro"], filename=af, repo_type="dataset")
            rows = json.loads(Path(local_ann).read_text(encoding="utf-8"))
            for row in rows:
                img_rel = f"images/{row['img_filename']}"
                local_img = hf_hub_download(HF_REPOS["screenspot_pro"], filename=img_rel, repo_type="dataset")
                img = Image.open(local_img).convert("RGB")
                s = normalize_screenspot_pro_row(row, image=img, image_path=local_img)
                if s is None:
                    continue
                p_xy = predict_fn(s)
                samples.append(s)
                preds.append(p_xy)
                if save_preds_path is not None:
                    pred_records.append(
                        build_eval_pred_record(
                            s,
                            benchmark="screenspot_pro",
                            index=len(samples) - 1,
                            pred_xy_norm1000=p_xy,
                            stage1_xy_norm1000=p_xy,
                        )
                    )
                if max_samples is not None and len(samples) >= max_samples:
                    break
            if max_samples is not None and len(samples) >= max_samples:
                break
        reports.append(score_predictions(samples, preds, "screenspot_pro", KILL_GATE_SCREENSPOT_PRO))
    if save_preds_path is not None:
        save_eval_predictions_jsonl(save_preds_path, pred_records)
    return reports


def run_self_test() -> dict[str, Any]:
    """Verify scoring math, tiny-icon (<25px) slicing, and kill-gate markdown emission."""
    ss_v2_samples = [
        NormalizedGroundingSample("close window", [900, 100, 960, 160], [930, 130], [1000, 1000], "screenspot_v2", ui_type="icon", platform="windows"),
        NormalizedGroundingSample("submit", [100, 200, 300, 260], [200, 230], [1000, 1000], "screenspot_v2", ui_type="text", platform="web"),
        NormalizedGroundingSample("menu", [500, 500, 540, 540], [520, 520], [1000, 1000], "screenspot_v2", ui_type="icon", platform="macos"),
        NormalizedGroundingSample("search", [50, 50, 200, 90], [125, 70], [1000, 1000], "screenspot_v2", ui_type="text", platform="android"),
    ]
    ss_v2_preds = [[930, 130], [200, 230], [520, 520], [900, 900]]  # 3/4 = 75% (exact pass)
    rep_v2 = score_predictions(ss_v2_samples, ss_v2_preds, "screenspot_v2", KILL_GATE_SCREENSPOT_V2)

    ss_pro_samples = [
        # 3840x2160 where 0.005 * 2160 = 10.8px < 25px -> tiny icon!
        NormalizedGroundingSample("tiny icon", [100, 100, 106, 105], [103, 102.5], [3840, 2160], "screenspot_pro", ui_type="icon", platform="macos", application="android_studio"),
        NormalizedGroundingSample("render button", [400, 400, 500, 450], [450, 425], [3840, 2160], "screenspot_pro", ui_type="text", platform="windows", application="blender"),
    ]
    ss_pro_preds = [[103, 103], [10, 10]]  # 1/2 = 50% (pass >= 40%)
    rep_pro = score_predictions(ss_pro_samples, ss_pro_preds, "screenspot_pro", KILL_GATE_SCREENSPOT_PRO)

    md = render_markdown_summary([rep_v2, rep_pro])
    pred_records = [
        build_eval_pred_record(s, benchmark="screenspot_v2", index=i, pred_xy_norm1000=p, stage1_xy_norm1000=p)
        for i, (s, p) in enumerate(zip(ss_v2_samples, ss_v2_preds))
    ] + [
        build_eval_pred_record(s, benchmark="screenspot_pro", index=i, pred_xy_norm1000=p, stage1_xy_norm1000=p)
        for i, (s, p) in enumerate(zip(ss_pro_samples, ss_pro_preds))
    ]
    return {"reports": [rep_v2, rep_pro], "markdown": md, "pred_records": pred_records}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage A eval (ScreenSpot-v2 + held-out ScreenSpot-Pro)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--save-preds", type=Path, default=None, help="Optional per-sample JSONL output path for paired forensics")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--model-dir", type=Path, default=None, help="Merged LFM3-VL-2B dir")
    ap.add_argument("--heads-path", type=Path, default=None, help="action_heads.fp16.safetensors")
    ap.add_argument("--two-stage", action="store_true", help="Run zero-GT-peeking 2-stage coarse->1:1 zoom eval")
    ap.add_argument("--three-stage", action="store_true", help="Run zero-GT-peeking 3-stage coarse->mid-2x->1:1 zoom eval (2-stage on <2000px)")
    ap.add_argument("--foveal-zoom", action="store_true", help="Continuous peak-centered foveal zoom two-pass eval")
    ap.add_argument("--foveal-crop-size", type=int, default=0, help="Foveal crop width (0=native 512x416 Stage-2 aspect, >0 scales 512:416)")
    ap.add_argument("--foveal-top2-gate", type=float, default=0.60, help="Confidence ratio gate for optional top-2 foveal crop")
    ap.add_argument("--use-local-3x3", action="store_true", default=False, help="Audit #3 P1-1: use smooth local 3x3 expected patch pointer decoding (default False preserves legacy parity)")
    ap.add_argument(
        "--coord-mode",
        type=str,
        default="fused_local",
        choices=("fused_local", "simcc_local", "unified", "simcc", "ptr2d", "fused"),
        help="Coordinate decoding mode across Stage 1/2/3 (default: fused_local to match micro_val)",
    )
    ap.add_argument("--fusion-alpha", type=float, default=0.5, help="Fusion weight alpha for fused_local/fused coord modes")
    ap.add_argument(
        "--stage1-preset",
        type=str,
        default="auto",
        choices=("auto",) + STAGE1_PRESET_NAMES,
        help="Stage-1 coarse resolution preset ('auto' reads stage1_h/stage1_w/stage1_preset from head_config.json)",
    )
    ap.add_argument(
        "--two-pass-m1008-zoom",
        action="store_true",
        default=False,
        help="v10 forensics: run 2-pass s1_ptr -> 0.35x M=1008 crop-zoom eval reporting s1_ptr, s1_fused, and pass2_zoom",
    )
    ap.add_argument(
        "--zoom-crop-frac",
        type=float,
        default=0.35,
        help="Aspect-preserving crop fraction for --two-pass-m1008-zoom (default: 0.35)",
    )
    ap.add_argument(
        "--ground-cascade",
        action="store_true",
        default=False,
        help="v11: GroundCascade agreement gate (s1 vs fovea_cluster -> escalate to rigid 0.35x on disagreement)",
    )
    ap.add_argument(
        "--ground-cascade-tau",
        type=float,
        default=25.0,
        help="v11: L2 agreement threshold in norm1000 between s1 and fovea_cluster (default: 25.0)",
    )
    ap.add_argument(
        "--v12-top2-zoom",
        action="store_true",
        default=False,
        help="v12: locked R2 geometry via v12.top2_zoom (32:9 UW 2-pane + Q4/Q5 Top-2 + conditional Pass-3 2x snap)",
    )
    ap.add_argument(
        "--v12-ultrawide-two-pane",
        action="store_true",
        default=True,
        help="v12: enable 32:9 ultrawide 2-pane 16:9 split inside --v12-top2-zoom (default True)",
    )
    ap.add_argument("--no-v12-ultrawide-two-pane", action="store_false", dest="v12_ultrawide_two_pane")
    ap.add_argument(
        "--v12-pass3-fine-snap",
        action="store_true",
        default=True,
        help="v12: enable conditional Pass-3 2x fine snap inside --v12-top2-zoom (default True)",
    )
    ap.add_argument("--no-v12-pass3-fine-snap", action="store_false", dest="v12_pass3_fine_snap")
    ap.add_argument("--v12-pass3-crop-w", type=int, default=448, help="v12: Pass-3 2x fine-snap crop width (448 or 672)")
    ap.add_argument("--v12-pass3-crop-h", type=int, default=256, help="v12: Pass-3 2x fine-snap crop height (256 or 384)")
    return ap.parse_args(argv)


def resolve_stage1_preset_for_eval(
    heads_path: Path,
    head_config_path: Path | None = None,
    stage1_preset: str = "auto",
) -> str:
    """Resolve Stage-1 coarse preset cleanly: explicit override OR auto-detect from head_config.json."""
    preset_s = str(stage1_preset or "auto").strip()
    if preset_s != "auto":
        if preset_s not in STAGE1_PRESET_NAMES:
            raise ValueError(f"Unknown stage1_preset={preset_s!r}; expected one of {STAGE1_PRESET_NAMES}")
        return preset_s
    cfg_path = head_config_path or (heads_path.parent / "head_config.json")
    if cfg_path.is_file():
        try:
            head_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse head_config.json at {cfg_path}: {exc}") from exc
        if not isinstance(head_cfg, dict):
            raise ValueError(f"Invalid head_config.json at {cfg_path}: expected JSON object, got {type(head_cfg).__name__}")
        raw_preset = head_cfg.get("stage1_preset")
        if raw_preset is not None:
            if not isinstance(raw_preset, str) or raw_preset not in STAGE1_PRESET_NAMES:
                raise ValueError(
                    f"Unknown stage1_preset={raw_preset!r} in {cfg_path}; expected one of {STAGE1_PRESET_NAMES}"
                )
            return raw_preset
        sh, sw = head_cfg.get("stage1_h"), head_cfg.get("stage1_w")
        if sh is not None and sw is not None:
            try:
                sh_i, sw_i = int(sh), int(sw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid stage1_h/stage1_w=({sh!r}, {sw!r}) in {cfg_path}") from exc
            matched_preset = None
            for preset in STAGE1_PRESET_NAMES:
                g = get_stage_a_v2_geometry(preset)
                if g["image_h"] == sh_i and g["image_w"] == sw_i:
                    matched_preset = preset
                    break
            if matched_preset is None:
                raise ValueError(
                    f"Unrecognized stage1 resolution ({sh_i}x{sw_i}) in {cfg_path}; expected one of {STAGE1_PRESET_NAMES}"
                )
            return matched_preset
        return infer_stage1_preset_from_head_config(head_cfg)
    return "stage1"


def build_real_two_stage_predict_fns(
    model_dir: Path,
    heads_path: Path,
    head_config_path: Path | None = None,
    return_rich: bool = False,
    coord_mode: str = "fused_local",
    fusion_alpha: float = 0.5,
    stage1_preset: str = "auto",
    return_heatmap: bool = False,
    use_local_3x3: bool = False,
) -> tuple[Callable[[Any, str], Any], Callable[[Any, str], Any]]:
    """Load merged LFM3-VL-2B + action_heads.fp16.safetensors and return (stage1_fn, stage2_fn).

    Stage 1 runs on configured stage1_preset ('auto' detects from head_config.json;
    default 512x896 letterboxed overview (M=448, S=512); stage1_m720 640x1152 M=720;
    stage1_m1008 768x1344 M=1008).
    Stage 2 runs on 416x512 1:1 native zoom crop (M=208, S=256).
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore
    from stage_a_data import (
        LFM3_MERGE_SIZE,
        build_static_lfm3_input_ids,
        get_stage_a_v2_geometry,
        image_to_static_tensor,
        lfm3_patchify_tensor,
    )
    from contextlib import nullcontext
    from train_executioner import (
        ExecutionerActionHeads,
        ExecutionerConfig,
        InnerZoomPointerHead,
        build_patch_centers_and_step,
        capture_mid_layer_hidden_states,
        decode_pointer_coords_norm1000,
        extract_post_llm_patch_and_last_hidden,
        load_executioner_config_from_head_config,
        load_unified_action_heads,
        precompute_static_vision_kwargs,
    )

    is_xla = False
    xm = None
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        accel = torch.accelerator.current_accelerator()
        device = torch.device(str(accel.type)) if accel is not None else torch.device("cpu")
        dtype = torch.bfloat16 if device.type in ("tpu", "cuda", "xla") else torch.float32
    else:
        try:
            import torch_xla.core.xla_model as _xm  # type: ignore
            device = _xm.xla_device()
            xm = _xm
            is_xla = True
            dtype = torch.bfloat16
        except Exception:
            if torch.cuda.is_available():
                device = torch.device("cuda")
                dtype = torch.bfloat16
            else:
                device = torch.device("cpu")
                dtype = torch.float32

    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), trust_remote_code=True, dtype=dtype
    ).to(device).eval()

    cfg_path = head_config_path or (heads_path.parent / "head_config.json")
    if cfg_path.is_file():
        head_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = load_executioner_config_from_head_config(head_cfg)
    else:
        cfg = ExecutionerConfig(chunk_k=1)
    effective_preset = resolve_stage1_preset_for_eval(heads_path, head_config_path=head_config_path, stage1_preset=stage1_preset)

    class _HeadBundle(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_step1 = ExecutionerActionHeads(cfg).to(device=device, dtype=dtype)

    bundle = _HeadBundle().eval()
    load_unified_action_heads(bundle, heads_path, device)
    simcc_head = None
    simcc_path = heads_path.parent / "simcc_aux_head.fp16.pt"
    if return_rich and simcc_path.is_file():
        from optim_and_losses import load_simcc_aux_head

        simcc_head = load_simcc_aux_head(
            simcc_path, d_model=cfg.d_model, device=device, dtype=dtype, n_bins_x=256, n_bins_y=256
        )

    def _make_stage_fn(
        img_h: int,
        img_w: int,
        raw_h: int,
        raw_w: int,
        grid_h: int,
        grid_w: int,
        num_patches: int,
        max_text_tokens: int,
    ) -> Callable[[Any, str], Any]:
        vis_kwargs = precompute_static_vision_kwargs(1, raw_h, raw_w, LFM3_MERGE_SIZE, device=device)
        grid_thw_cpu = torch.tensor([[1, raw_h, raw_w]], dtype=torch.long)
        pmask = torch.ones((1, num_patches), dtype=torch.bool, device=device)
        p_centers, p_step = build_patch_centers_and_step(grid_h, grid_w, device=device, dtype=torch.float32)

        def _fn(pil_img: Any, instruction: str) -> Any:
            pv_chw = image_to_static_tensor(pil_img, img_h, img_w).unsqueeze(0)
            pv_3d, _, _ = lfm3_patchify_tensor(pv_chw)
            pv_2d = pv_3d.reshape(-1, pv_3d.shape[-1]).to(device=device, dtype=dtype)
            tok_ids = processor.tokenizer.encode(f"Locate UI element: {instruction}", add_special_tokens=False)
            built = build_static_lfm3_input_ids(tok_ids, num_image_tokens=num_patches, max_text_tokens=max_text_tokens)
            with torch.no_grad():
                use_iz = isinstance(getattr(bundle.head_step1, "pointer", None), InnerZoomPointerHead)
                iz_taps = bundle.head_step1.pointer.tap_layers if use_iz else ()
                tap_ctx = capture_mid_layer_hidden_states(model.model.language_model, iz_taps) if use_iz else nullcontext()
                with tap_ctx as cap_mid:
                    out_vl = model.model(
                        input_ids=built["input_ids"].unsqueeze(0).to(device),
                        attention_mask=built["attention_mask"].unsqueeze(0).to(device),
                        pixel_values=pv_2d,
                        image_grid_thw=grid_thw_cpu,
                        use_cache=False,
                        return_dict=True,
                        image_position_ids=vis_kwargs["image_position_ids"],
                        image_cu_seqlens=vis_kwargs["image_cu_seqlens"],
                        image_max_seqlen=vis_kwargs["image_max_seqlen"],
                    )
                last_idx_dev = built["last_token_idx"].unsqueeze(0).to(device)
                patch_toks, act_h = extract_post_llm_patch_and_last_hidden(
                    out_vl.last_hidden_state,
                    last_idx_dev,
                    num_patches=num_patches,
                    image_start_idx=2,
                )
                mid_states = None
                if use_iz and isinstance(cap_mid, dict):
                    mid_states = {}
                    for l_idx in iz_taps:
                        mpt, mact = extract_post_llm_patch_and_last_hidden(
                            cap_mid[l_idx],
                            last_idx_dev,
                            num_patches=num_patches,
                            image_start_idx=2,
                        )
                        mid_states[l_idx] = (mact, mpt)
                if getattr(bundle.head_step1, "patch_ptr_2d", None) is not None:
                    pred = bundle.head_step1(
                        act_h,
                        patch_toks,
                        patch_mask=pmask,
                        patch_centers_norm=p_centers,
                        patch_step_norm=p_step,
                        grid_hw=(grid_h, grid_w),
                        mid_layer_states=mid_states,
                    )
                else:
                    pred = bundle.head_step1(act_h, patch_toks, patch_mask=pmask, mid_layer_states=mid_states)
                if is_xla and xm is not None:
                    xm.mark_step()
                sub_x, sub_y = [float(v) for v in pred["subpatch_xy"][0].float().cpu().tolist()]
                if use_local_3x3:
                    dec_xy = decode_pointer_coords_norm1000(
                        pred["pointer_logits"], pred["subpatch_xy"], grid_h, grid_w, use_local_3x3=True
                    )
                    legacy_xy = [float(v) for v in dec_xy[0].float().cpu().tolist()]
                else:
                    ptr_idx = int(pred["pointer_logits"][0].argmax().item())
                    gy = ptr_idx // grid_w
                    gx = ptr_idx % grid_w
                    legacy_xy = [((gx + sub_x) / float(grid_w)) * 1000.0, ((gy + sub_y) / float(grid_h)) * 1000.0]
                if not return_rich:
                    return legacy_xy
                present_logit = (
                    float(pred["present_logit"][0].float().cpu().item()) if "present_logit" in pred else None
                )
                pa_f = pred["pointer_attn"][0].float()
                peak_conf = float(pa_f.max().cpu().item())
                lp_f = torch.nn.functional.log_softmax(pred["pointer_logits"][0].float(), dim=-1)
                p_f = lp_f.exp()
                ent_norm = float((-(p_f * lp_f).sum() / math.log(max(int(lp_f.shape[-1]), 2))).clamp(0.0, 1.0).cpu().item())
                simcc_xy = None
                simcc_local_xy = None
                if simcc_head is not None:
                    if getattr(simcc_head, "accepts_pointer_logits", False):
                        lx, ly = simcc_head(
                            act_h.to(dtype=simcc_head.proj.weight.dtype),
                            pointer_logits=pred["pointer_logits"],
                            grid_hw=(grid_h, grid_w),
                        )
                    else:
                        lx, ly = simcc_head(act_h.to(dtype=simcc_head.proj.weight.dtype))
                    simcc_xy = [float(v) for v in simcc_head.expected_xy_norm1000(lx, ly)[0].float().cpu().tolist()]
                    if hasattr(simcc_head, "local_window_xy_norm1000"):
                        simcc_local_xy = [float(v) for v in simcc_head.local_window_xy_norm1000(lx, ly, half_window=5)[0].float().cpu().tolist()]
                    else:
                        simcc_local_xy = list(simcc_xy)
                fused_local_xy = fuse_grounding_coords(legacy_xy, simcc_local_xy, alpha=fusion_alpha)
                chosen = fused_local_xy if coord_mode == "fused_local" else (simcc_local_xy if (coord_mode == "simcc_local" and simcc_local_xy is not None) else legacy_xy)
                p_hit_val = (
                    float(pred["p_hit"][0].float().cpu().item()) if "p_hit" in pred else None
                )
                log_expected_err_val = (
                    float(pred["log_expected_err"][0].float().cpu().item())
                    if "log_expected_err" in pred
                    else None
                )
                out_dict = {
                    "xy_norm1000": chosen,
                    "unified_xy_norm1000": legacy_xy,
                    "ptr2d_xy_norm1000": legacy_xy,
                    "simcc_local_xy_norm1000": simcc_local_xy,
                    "simcc_xy_norm1000": simcc_xy,
                    "fused_local_xy_norm1000": fused_local_xy,
                    "present_logit": present_logit,
                    "ptr_peak_conf": peak_conf,
                    "entropy_norm": ent_norm,
                    "p_hit": p_hit_val,
                    "log_expected_err": log_expected_err_val,
                }
                if return_heatmap:
                    pa_cpu = pred["pointer_attn"][0].float().cpu()
                    out_dict["pointer_logits"] = pred["pointer_logits"][0].float().cpu()
                    out_dict["pointer_attn"] = pa_cpu
                    out_dict["pointer_heatmap"] = pa_cpu.reshape(grid_h, grid_w).numpy()
                    out_dict["subpatch_xy"] = [sub_x, sub_y]
                    out_dict["grid_hw"] = (grid_h, grid_w)
                return out_dict

        _fn._stage_target_hw = (int(img_h), int(img_w))  # type: ignore[attr-defined]
        return _fn

    g1 = get_stage_a_v2_geometry(effective_preset)
    g2 = get_stage_a_v2_geometry("stage2")
    s1_fn = _make_stage_fn(
        g1["image_h"], g1["image_w"], g1["raw_grid_h"], g1["raw_grid_w"],
        g1["grid_h"], g1["grid_w"], g1["num_patches"], g1["max_text_tokens"],
    )
    s2_fn = _make_stage_fn(
        g2["image_h"], g2["image_w"], g2["raw_grid_h"], g2["raw_grid_w"],
        g2["grid_h"], g2["grid_w"], g2["num_patches"], g2["max_text_tokens"],
    )
    return s1_fn, s2_fn


def evaluate_hf_two_stage_benchmarks(
    stage1_predict_fn: Callable[[Any, str], Any],
    stage2_predict_fn: Callable[[Any, str], Any],
    max_samples: int | None = None,
    include_v2: bool = True,
    include_pro: bool = True,
    coord_mode: str = "fused_local",
    fusion_alpha: float = 0.5,
    stage1_preset: str = "stage1",
    save_preds_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run zero-GT-peeking 2-stage eval across ScreenSpot-v2 and ScreenSpot-Pro."""
    from datasets import load_dataset  # type: ignore
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
    from PIL import Image

    g1 = get_stage_a_v2_geometry(stage1_preset)
    reports: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []
    if include_v2:
        ds = load_dataset(HF_REPOS["screenspot_v2"], split="test", streaming=True)
        samples: list[NormalizedGroundingSample] = []
        p1s: list[list[float]] = []
        p2s: list[list[float]] = []
        for row in ds:
            s = normalize_screenspot_v2_row(row, variant="hongxinli")
            if s is None or s.image is None:
                continue
            res = predict_two_stage_zero_gt(
                s.image,
                s.instruction,
                stage1_predict_fn,
                stage2_predict_fn,
                overview_h=g1["image_h"],
                overview_w=g1["image_w"],
                coord_mode=coord_mode,
                fusion_alpha=fusion_alpha,
            )
            samples.append(s)
            p1s.append(res["stage1_xy_norm1000"])
            p2s.append(res["stage2_xy_norm1000"])
            if save_preds_path is not None:
                pred_records.append(
                    build_eval_pred_record(
                        s,
                        benchmark="screenspot_v2",
                        index=len(samples) - 1,
                        pred_xy_norm1000=res["stage2_xy_norm1000"],
                        stage1_xy_norm1000=res["stage1_xy_norm1000"],
                        stage2_xy_norm1000=res["stage2_xy_norm1000"],
                        stage1_entropy_norm=res.get("stage1_entropy_norm"),
                        stage2_entropy_norm=res.get("stage2_entropy_norm"),
                        present_logit=res.get("present_logit"),
                        ptr_peak_conf=res.get("ptr_peak_conf"),
                        split="full",
                        coord_mode=str(coord_mode),
                        used_three_stage=False,
                    )
                )
            if max_samples is not None and len(samples) >= max_samples:
                break
        rep_v2 = score_two_stage_predictions(samples, p1s, p2s, "screenspot_v2", KILL_GATE_SCREENSPOT_V2)
        rep_v2["coord_mode"] = str(coord_mode)
        rep_v2["stage1_preset"] = str(stage1_preset)
        reports.append(rep_v2)

    if include_pro:
        files = list_repo_files(HF_REPOS["screenspot_pro"], repo_type="dataset")
        ann_files = sorted(f for f in files if f.startswith("annotations/") and f.endswith(".json"))
        samples = []
        p1s = []
        p2s = []
        for af in ann_files:
            local_ann = hf_hub_download(HF_REPOS["screenspot_pro"], filename=af, repo_type="dataset")
            rows = json.loads(Path(local_ann).read_text(encoding="utf-8"))
            for row in rows:
                img_rel = f"images/{row['img_filename']}"
                local_img = hf_hub_download(HF_REPOS["screenspot_pro"], filename=img_rel, repo_type="dataset")
                img = Image.open(local_img).convert("RGB")
                s = normalize_screenspot_pro_row(row, image=img, image_path=local_img)
                if s is None or s.image is None:
                    continue
                res = predict_two_stage_zero_gt(
                    s.image,
                    s.instruction,
                    stage1_predict_fn,
                    stage2_predict_fn,
                    overview_h=g1["image_h"],
                    overview_w=g1["image_w"],
                    coord_mode=coord_mode,
                    fusion_alpha=fusion_alpha,
                )
                samples.append(s)
                p1s.append(res["stage1_xy_norm1000"])
                p2s.append(res["stage2_xy_norm1000"])
                if save_preds_path is not None:
                    pred_records.append(
                        build_eval_pred_record(
                            s,
                            benchmark="screenspot_pro",
                            index=len(samples) - 1,
                            pred_xy_norm1000=res["stage2_xy_norm1000"],
                            stage1_xy_norm1000=res["stage1_xy_norm1000"],
                            stage2_xy_norm1000=res["stage2_xy_norm1000"],
                            stage1_entropy_norm=res.get("stage1_entropy_norm"),
                            stage2_entropy_norm=res.get("stage2_entropy_norm"),
                            present_logit=res.get("present_logit"),
                            ptr_peak_conf=res.get("ptr_peak_conf"),
                            split="full",
                            coord_mode=str(coord_mode),
                            used_three_stage=False,
                        )
                    )
                if max_samples is not None and len(samples) >= max_samples:
                    break
            if max_samples is not None and len(samples) >= max_samples:
                break
        rep_pro = score_two_stage_predictions(samples, p1s, p2s, "screenspot_pro", KILL_GATE_SCREENSPOT_PRO)
        rep_pro["coord_mode"] = str(coord_mode)
        rep_pro["stage1_preset"] = str(stage1_preset)
        reports.append(rep_pro)
    if save_preds_path is not None:
        save_eval_predictions_jsonl(save_preds_path, pred_records)
    return reports


def evaluate_hf_three_stage_benchmarks(
    stage1_predict_fn: Callable[[Any, str], Any],
    stage2_fine_predict_fn: Callable[[Any, str], Any],
    mid_predict_fn: Callable[[Any, str], Any] | None = None,
    max_samples: int | None = None,
    include_v2: bool = True,
    include_pro: bool = True,
    coord_mode: str = "fused_local",
    fusion_alpha: float = 0.5,
    stage1_preset: str = "stage1",
    save_preds_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run zero-GT-peeking 3-stage eval (2-stage on <2000px) across ScreenSpot-v2 and ScreenSpot-Pro."""
    from datasets import load_dataset  # type: ignore
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
    from PIL import Image

    g1 = get_stage_a_v2_geometry(stage1_preset)
    reports: list[dict[str, Any]] = []
    pred_records: list[dict[str, Any]] = []
    if include_v2:
        ds = load_dataset(HF_REPOS["screenspot_v2"], split="test", streaming=True)
        samples: list[NormalizedGroundingSample] = []
        p1s: list[list[float]] = []
        p2s: list[list[float]] = []
        p3s: list[list[float]] = []
        for row in ds:
            s = normalize_screenspot_v2_row(row, variant="hongxinli")
            if s is None or s.image is None:
                continue
            res = predict_three_stage_zero_gt(
                s.image,
                s.instruction,
                stage1_predict_fn,
                stage2_fine_predict_fn,
                mid_predict_fn=mid_predict_fn,
                overview_h=g1["image_h"],
                overview_w=g1["image_w"],
                coord_mode=coord_mode,
                fusion_alpha=fusion_alpha,
            )
            samples.append(s)
            p1s.append(res["stage1_xy_norm1000"])
            p2s.append(res["stage2_xy_norm1000"])
            p3s.append(res["stage3_xy_norm1000"])
            if save_preds_path is not None:
                pred_records.append(
                    build_eval_pred_record(
                        s,
                        benchmark="screenspot_v2",
                        index=len(samples) - 1,
                        pred_xy_norm1000=res["stage3_xy_norm1000"],
                        stage1_xy_norm1000=res["stage1_xy_norm1000"],
                        stage2_xy_norm1000=res["stage2_xy_norm1000"],
                        stage3_xy_norm1000=res["stage3_xy_norm1000"],
                        stage1_entropy_norm=res.get("stage1_entropy_norm"),
                        stage2_entropy_norm=res.get("stage2_entropy_norm"),
                        stage3_entropy_norm=res.get("stage3_entropy_norm"),
                        present_logit=res.get("present_logit"),
                        ptr_peak_conf=res.get("ptr_peak_conf"),
                        split="full",
                        coord_mode=str(coord_mode),
                        used_three_stage=bool(res.get("used_three_stage", False)),
                    )
                )
            if max_samples is not None and len(samples) >= max_samples:
                break
        rep_v2 = score_three_stage_predictions(samples, p1s, p2s, p3s, "screenspot_v2", KILL_GATE_SCREENSPOT_V2)
        rep_v2["coord_mode"] = str(coord_mode)
        rep_v2["stage1_preset"] = str(stage1_preset)
        reports.append(rep_v2)

    if include_pro:
        files = list_repo_files(HF_REPOS["screenspot_pro"], repo_type="dataset")
        ann_files = sorted(f for f in files if f.startswith("annotations/") and f.endswith(".json"))
        samples = []
        p1s = []
        p2s = []
        p3s = []
        for af in ann_files:
            local_ann = hf_hub_download(HF_REPOS["screenspot_pro"], filename=af, repo_type="dataset")
            rows = json.loads(Path(local_ann).read_text(encoding="utf-8"))
            for row in rows:
                img_rel = f"images/{row['img_filename']}"
                local_img = hf_hub_download(HF_REPOS["screenspot_pro"], filename=img_rel, repo_type="dataset")
                img = Image.open(local_img).convert("RGB")
                s = normalize_screenspot_pro_row(row, image=img, image_path=local_img)
                if s is None or s.image is None:
                    continue
                res = predict_three_stage_zero_gt(
                    s.image,
                    s.instruction,
                    stage1_predict_fn,
                    stage2_fine_predict_fn,
                    mid_predict_fn=mid_predict_fn,
                    overview_h=g1["image_h"],
                    overview_w=g1["image_w"],
                    coord_mode=coord_mode,
                    fusion_alpha=fusion_alpha,
                )
                samples.append(s)
                p1s.append(res["stage1_xy_norm1000"])
                p2s.append(res["stage2_xy_norm1000"])
                p3s.append(res["stage3_xy_norm1000"])
                if save_preds_path is not None:
                    pred_records.append(
                        build_eval_pred_record(
                            s,
                            benchmark="screenspot_pro",
                            index=len(samples) - 1,
                            pred_xy_norm1000=res["stage3_xy_norm1000"],
                            stage1_xy_norm1000=res["stage1_xy_norm1000"],
                            stage2_xy_norm1000=res["stage2_xy_norm1000"],
                            stage3_xy_norm1000=res["stage3_xy_norm1000"],
                            stage1_entropy_norm=res.get("stage1_entropy_norm"),
                            stage2_entropy_norm=res.get("stage2_entropy_norm"),
                            stage3_entropy_norm=res.get("stage3_entropy_norm"),
                            present_logit=res.get("present_logit"),
                            ptr_peak_conf=res.get("ptr_peak_conf"),
                            split="full",
                            coord_mode=str(coord_mode),
                            used_three_stage=bool(res.get("used_three_stage", False)),
                        )
                    )
                if max_samples is not None and len(samples) >= max_samples:
                    break
            if max_samples is not None and len(samples) >= max_samples:
                break
        rep_pro = score_three_stage_predictions(samples, p1s, p2s, p3s, "screenspot_pro", KILL_GATE_SCREENSPOT_PRO)
        rep_pro["coord_mode"] = str(coord_mode)
        rep_pro["stage1_preset"] = str(stage1_preset)
        reports.append(rep_pro)
    if save_preds_path is not None:
        save_eval_predictions_jsonl(save_preds_path, pred_records)
    return reports


def build_real_predict_fn(
    model_dir: Path,
    heads_path: Path,
    head_config_path: Path | None = None,
    max_text_tokens: int | None = None,
    stage1_preset: str = "auto",
    coord_mode: str = "unified",
    fusion_alpha: float = 0.5,
    use_local_3x3: bool = False,
) -> Callable[[NormalizedGroundingSample], list[float]]:
    """Load merged LFM3-VL-2B + unified action_heads.fp16.safetensors and return predict_fn."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore
    from stage_a_data import (
        LFM3_MERGE_SIZE,
        build_static_lfm3_input_ids,
        image_to_static_tensor,
        lfm3_patchify_tensor,
    )
    eff_preset = resolve_stage1_preset_for_eval(
        heads_path,
        head_config_path=head_config_path,
        stage1_preset=stage1_preset,
    )
    g_eval = get_stage_a_v2_geometry(eff_preset)
    eval_img_h = int(g_eval["image_h"])
    eval_img_w = int(g_eval["image_w"])
    eval_grid_h = int(g_eval["grid_h"])
    eval_grid_w = int(g_eval["grid_w"])
    eval_raw_h = int(g_eval["raw_grid_h"])
    eval_raw_w = int(g_eval["raw_grid_w"])
    eval_num_patches = int(g_eval["num_patches"])
    eff_max_text = int(g_eval["max_text_tokens"]) if max_text_tokens is None else int(max_text_tokens)
    from contextlib import nullcontext
    from train_executioner import (
        ExecutionerActionHeads,
        ExecutionerConfig,
        InnerZoomPointerHead,
        build_patch_centers_and_step,
        capture_mid_layer_hidden_states,
        decode_pointer_coords_norm1000,
        extract_post_llm_patch_and_last_hidden,
        load_executioner_config_from_head_config,
        load_unified_action_heads,
        precompute_static_vision_kwargs,
    )

    is_xla = False
    xm = None
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        accel = torch.accelerator.current_accelerator()
        device = torch.device(str(accel.type)) if accel is not None else torch.device("cpu")
        dtype = torch.bfloat16 if device.type in ("tpu", "cuda", "xla") else torch.float32
    else:
        try:
            import torch_xla.core.xla_model as _xm  # type: ignore
            device = _xm.xla_device()
            xm = _xm
            is_xla = True
            dtype = torch.bfloat16
        except Exception:
            if torch.cuda.is_available():
                device = torch.device("cuda")
                dtype = torch.bfloat16
            else:
                device = torch.device("cpu")
                dtype = torch.float32

    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_dir), trust_remote_code=True, dtype=dtype
    ).to(device).eval()

    cfg_path = head_config_path or (heads_path.parent / "head_config.json")
    if cfg_path.is_file():
        from train_executioner import load_executioner_config_from_head_config
        head_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = load_executioner_config_from_head_config(head_cfg)
    else:
        cfg = ExecutionerConfig(chunk_k=1)

    class _HeadBundle(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_step1 = ExecutionerActionHeads(cfg).to(device=device, dtype=dtype)

    bundle = _HeadBundle().eval()
    load_unified_action_heads(bundle, heads_path, device)
    simcc_head = None
    simcc_path = heads_path.parent / "simcc_aux_head.fp16.pt"
    if simcc_path.is_file():
        from optim_and_losses import load_simcc_aux_head
        simcc_head = load_simcc_aux_head(
            simcc_path, d_model=cfg.d_model, device=device, dtype=dtype, n_bins_x=256, n_bins_y=256
        )
    patch_centers_1, patch_step_1 = build_patch_centers_and_step(eval_grid_h, eval_grid_w, device=device)

    # Precompute static vision rotary/attention kwargs ONCE on target device (fixes cross-device RoPE crash!)
    vis_kwargs = precompute_static_vision_kwargs(
        batch_size=1,
        raw_grid_h=eval_raw_h,
        raw_grid_w=eval_raw_w,
        merge_size=LFM3_MERGE_SIZE,
        device=device,
    )
    grid_thw_cpu = torch.tensor([[1, eval_raw_h, eval_raw_w]], dtype=torch.long)

    def _predict(sample: NormalizedGroundingSample) -> list[float]:
        from stage_a_data import letterbox_image, letterbox_norm1000_to_orig_norm1000

        # P2.12 fix: preserve aspect ratio via letterbox using resolved stage1_preset geometry!
        lb_img, lb_tf = letterbox_image(sample.image, target_h=eval_img_h, target_w=eval_img_w)
        pv_chw = image_to_static_tensor(lb_img, eval_img_h, eval_img_w).unsqueeze(0)
        pv_3d, _, _ = lfm3_patchify_tensor(pv_chw)
        pv_2d = pv_3d.reshape(-1, pv_3d.shape[-1]).to(device=device, dtype=dtype)
        tok_ids = processor.tokenizer.encode(f"Locate UI element: {sample.instruction}", add_special_tokens=False)
        built = build_static_lfm3_input_ids(tok_ids, num_image_tokens=eval_num_patches, max_text_tokens=eff_max_text)
        input_ids = built["input_ids"].unsqueeze(0).to(device)
        attn_mask = built["attention_mask"].unsqueeze(0).to(device)
        last_idx = built["last_token_idx"].unsqueeze(0).to(device)

        with torch.no_grad():
            use_iz = isinstance(getattr(bundle.head_step1, "pointer", None), InnerZoomPointerHead)
            iz_taps = bundle.head_step1.pointer.tap_layers if use_iz else ()
            tap_ctx = capture_mid_layer_hidden_states(model.model.language_model, iz_taps) if use_iz else nullcontext()
            with tap_ctx as cap_mid:
                out_vl = model.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    pixel_values=pv_2d,
                    image_grid_thw=grid_thw_cpu,
                    use_cache=False,
                    return_dict=True,
                    image_position_ids=vis_kwargs["image_position_ids"],
                    image_cu_seqlens=vis_kwargs["image_cu_seqlens"],
                    image_max_seqlen=vis_kwargs["image_max_seqlen"],
                )
            patch_toks, act_h = extract_post_llm_patch_and_last_hidden(
                out_vl.last_hidden_state, last_idx, num_patches=eval_num_patches, image_start_idx=2
            )
            mid_states = None
            if use_iz and isinstance(cap_mid, dict):
                mid_states = {}
                for l_idx in iz_taps:
                    mpt, mact = extract_post_llm_patch_and_last_hidden(
                        cap_mid[l_idx], last_idx, num_patches=eval_num_patches, image_start_idx=2
                    )
                    mid_states[l_idx] = (mact, mpt)
            pred = bundle.head_step1(act_h, patch_toks, mid_layer_states=mid_states)
            if is_xla and xm is not None:
                xm.mark_step()
            xy_uni = decode_pointer_coords_norm1000(
                pred["pointer_logits"],
                pred["subpatch_xy"],
                grid_h=eval_grid_h,
                grid_w=eval_grid_w,
                use_local_3x3=bool(use_local_3x3),
            )[0].float().cpu().tolist()
            cx_lb, cy_lb = float(xy_uni[0]), float(xy_uni[1])
            cm = str(coord_mode).lower()
            if cm != "unified" and simcc_head is not None:
                if getattr(simcc_head, "accepts_pointer_logits", False):
                    lx, ly = simcc_head(
                        act_h.to(dtype=simcc_head.proj.weight.dtype),
                        pred["pointer_logits"],
                        (eval_grid_h, eval_grid_w),
                    )
                else:
                    lx, ly = simcc_head(act_h.to(dtype=simcc_head.proj.weight.dtype))
                if cm in ("simcc_local", "fused_local"):
                    s_xy = simcc_head.local_window_xy_norm1000(lx, ly)[0].float().cpu().tolist()
                else:
                    s_xy = simcc_head.expected_xy_norm1000(lx, ly)[0].float().cpu().tolist()
                if cm in ("simcc", "simcc_local"):
                    cx_lb, cy_lb = float(s_xy[0]), float(s_xy[1])
                elif cm in ("fused", "fused_local"):
                    cx_lb, cy_lb = fuse_grounding_coords(xy_uni, s_xy, alpha=float(fusion_alpha))
        cx_1000, cy_1000 = letterbox_norm1000_to_orig_norm1000(cx_lb, cy_lb, lb_tf, clamp=True)
        return [cx_1000, cy_1000]

    return _predict


def main() -> int:
    args = parse_args()
    if args.self_test:
        res = run_self_test()
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res["reports"], indent=2), encoding="utf-8")
        if args.out_md:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(res["markdown"], encoding="utf-8")
        if args.save_preds:
            save_eval_predictions_jsonl(args.save_preds, res.get("pred_records", []))
        print(res["markdown"])
        return 0
    if args.model_dir is None or args.heads_path is None:
        raise ValueError("pass --self-test or both --model-dir and --heads-path")
    # R2-P0-2 fix: fail-closed when mutually exclusive inference modes are combined (never silently drop one!).
    active_modes = [
        flag
        for flag, enabled in (
            ("--foveal-zoom", bool(args.foveal_zoom)),
            ("--ground-cascade", bool(args.ground_cascade)),
            ("--two-pass-m1008-zoom", bool(args.two_pass_m1008_zoom)),
            ("--three-stage", bool(args.three_stage)),
            ("--two-stage", bool(args.two_stage)),
            ("--v12-top2-zoom", bool(getattr(args, "v12_top2_zoom", False))),
        )
        if enabled
    ]
    if len(active_modes) > 1:
        raise ValueError(
            f"Mutually exclusive eval modes cannot be combined: {', '.join(active_modes)}; "
            "run each evaluation mode in its own command."
        )
    coord_mode = str(args.coord_mode)
    fusion_alpha = float(args.fusion_alpha)
    effective_preset = resolve_stage1_preset_for_eval(args.heads_path, stage1_preset=str(args.stage1_preset))
    g1_eval = get_stage_a_v2_geometry(effective_preset)
    use_local_3x3 = bool(getattr(args, "use_local_3x3", False))
    if args.foveal_zoom:
        s1_fn, s2_fn = build_real_two_stage_predict_fns(
            args.model_dir,
            args.heads_path,
            return_rich=True,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            stage1_preset=effective_preset,
            return_heatmap=True,
            use_local_3x3=use_local_3x3,
        )
        crop_sz = int(args.foveal_crop_size)
        # Audit #1 P1-2: match Stage-2 native 512x416 aspect so Stage-2 crop is never stretched!
        fov_crop_w = 512 if crop_sz <= 0 else crop_sz
        fov_crop_h = 416 if crop_sz <= 0 else max(32, int(round(crop_sz * (416.0 / 512.0))))
        gate_r = float(args.foveal_top2_gate) if float(args.foveal_top2_gate) > 0.0 else None

        def _foveal_predict(sample: Any) -> list[float]:
            res = predict_foveal_two_pass_zero_gt(
                image=sample.image,
                instruction=sample.instruction,
                stage1_predict_fn=s1_fn,
                stage2_predict_fn=s2_fn,
                overview_h=g1_eval["image_h"],
                overview_w=g1_eval["image_w"],
                crop_w=fov_crop_w,
                crop_h=fov_crop_h,
                top2_gate_ratio=gate_r,
                letterbox_stage1=True,
                coord_mode=coord_mode,
                fusion_alpha=fusion_alpha,
            )
            return list(res["xy_norm1000"])

        reports = evaluate_hf_benchmarks(_foveal_predict, max_samples=args.max_samples, save_preds_path=args.save_preds)
        for rep in reports:
            rep["coord_mode"] = coord_mode
            rep["stage1_preset"] = effective_preset
            rep["use_local_3x3"] = use_local_3x3
        md = render_markdown_summary(reports)
    elif args.ground_cascade:
        from datasets import load_dataset  # type: ignore
        from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
        from PIL import Image

        s1_fn, _ = build_real_two_stage_predict_fns(
            args.model_dir,
            args.heads_path,
            return_rich=True,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            stage1_preset=effective_preset,
            return_heatmap=True,
            use_local_3x3=use_local_3x3,
        )
        gc_tau = float(getattr(args, "ground_cascade_tau", 25.0))
        reports = []
        gc_pred_records: list[dict[str, Any]] = []
        for bench_name, gate in [
            ("screenspot_v2", KILL_GATE_SCREENSPOT_V2),
            ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO),
        ]:
            samples: list[NormalizedGroundingSample] = []
            p1_all: list[list[float]] = []
            fov_all: list[list[float]] = []
            final_all: list[list[float]] = []
            n_escalated = 0
            if bench_name == "screenspot_v2":
                ds = load_dataset(HF_REPOS["screenspot_v2"], split="test", streaming=True)
                for row in ds:
                    s = normalize_screenspot_v2_row(row, variant="hongxinli")
                    if s is None or s.image is None:
                        continue
                    res = predict_ground_cascade_zero_gt(
                        image=s.image,
                        instruction=s.instruction,
                        stage1_predict_fn=s1_fn,
                        overview_h=g1_eval["image_h"],
                        overview_w=g1_eval["image_w"],
                        zoom_crop_frac=float(args.zoom_crop_frac),
                        agreement_tau_norm1000=gc_tau,
                        coord_mode=coord_mode,
                        fusion_alpha=fusion_alpha,
                    )
                    samples.append(s)
                    p1_all.append(res["stage1_xy_norm1000"])
                    fov_all.append(res["fovea_cluster_xy_norm1000"])
                    final_all.append(res["final_xy_norm1000"])
                    n_escalated += int(bool(res["escalated"]))
                    if args.save_preds is not None:
                        gc_pred_records.append(
                            build_eval_pred_record(
                                s,
                                benchmark=bench_name,
                                index=len(samples) - 1,
                                pred_xy_norm1000=res["final_xy_norm1000"],
                                stage1_xy_norm1000=res["stage1_xy_norm1000"],
                                stage2_xy_norm1000=res["fovea_cluster_xy_norm1000"],
                                stage3_xy_norm1000=res["final_xy_norm1000"],
                                split="full",
                                coord_mode=str(coord_mode),
                                used_three_stage=bool(res["escalated"]),
                                extra={"escalated": bool(res["escalated"])},
                            )
                        )
                    if args.max_samples is not None and len(samples) >= args.max_samples:
                        break
            else:
                files = list_repo_files(HF_REPOS["screenspot_pro"], repo_type="dataset")
                ann_files = sorted(f for f in files if f.startswith("annotations/") and f.endswith(".json"))
                for af in ann_files:
                    local_ann = hf_hub_download(HF_REPOS["screenspot_pro"], filename=af, repo_type="dataset")
                    rows = json.loads(Path(local_ann).read_text(encoding="utf-8"))
                    for row in rows:
                        img_rel = f"images/{row['img_filename']}"
                        local_img = hf_hub_download(HF_REPOS["screenspot_pro"], filename=img_rel, repo_type="dataset")
                        img = Image.open(local_img).convert("RGB")
                        s = normalize_screenspot_pro_row(row, image=img, image_path=local_img)
                        if s is None or s.image is None:
                            continue
                        res = predict_ground_cascade_zero_gt(
                            image=s.image,
                            instruction=s.instruction,
                            stage1_predict_fn=s1_fn,
                            overview_h=g1_eval["image_h"],
                            overview_w=g1_eval["image_w"],
                            zoom_crop_frac=float(args.zoom_crop_frac),
                            agreement_tau_norm1000=gc_tau,
                            coord_mode=coord_mode,
                            fusion_alpha=fusion_alpha,
                        )
                        samples.append(s)
                        p1_all.append(res["stage1_xy_norm1000"])
                        fov_all.append(res["fovea_cluster_xy_norm1000"])
                        final_all.append(res["final_xy_norm1000"])
                        n_escalated += int(bool(res["escalated"]))
                        if args.save_preds is not None:
                            gc_pred_records.append(
                                build_eval_pred_record(
                                    s,
                                    benchmark=bench_name,
                                    index=len(samples) - 1,
                                    pred_xy_norm1000=res["final_xy_norm1000"],
                                    stage1_xy_norm1000=res["stage1_xy_norm1000"],
                                    stage2_xy_norm1000=res["fovea_cluster_xy_norm1000"],
                                    stage3_xy_norm1000=res["final_xy_norm1000"],
                                    split="full",
                                    coord_mode=str(coord_mode),
                                    used_three_stage=bool(res["escalated"]),
                                    extra={"escalated": bool(res["escalated"])},
                                )
                            )
                        if args.max_samples is not None and len(samples) >= args.max_samples:
                            break
                    if args.max_samples is not None and len(samples) >= args.max_samples:
                        break
            rep_s1 = score_predictions(samples, p1_all, bench_name, gate)
            rep_fov = score_predictions(samples, fov_all, bench_name, gate)
            rep_fin = score_predictions(samples, final_all, bench_name, gate)
            n_tot = max(1, len(samples))
            esc_rate = n_escalated / float(n_tot)
            reports.append(
                {
                    "benchmark": bench_name,
                    "kill_gate": gate,
                    "stage1_preset": effective_preset,
                    "coord_mode": coord_mode,
                    "zoom_crop_frac": float(args.zoom_crop_frac),
                    "ground_cascade_tau": gc_tau,
                    "use_local_3x3": use_local_3x3,
                    "escalation_rate": round(esc_rate, 4),
                    "saved_3rd_calls_pct": round((1.0 - esc_rate) * 100.0, 2),
                    "passed_kill_gate": rep_fin["passed_kill_gate"],
                    "stage1": rep_s1,
                    "fovea_cluster": rep_fov,
                    "ground_cascade": rep_fin,
                }
            )
        lines = [f"# Stage A v11 GroundCascade Eval (tau={gc_tau:.1f})", ""]
        lines.append("| Benchmark | s1 | fovea_cluster | GroundCascade | 3rd Calls Saved | Gate |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for r in reports:
            s1a = (r["stage1"]["overall"]["acc_exact"] or 0.0) * 100.0
            fva = (r["fovea_cluster"]["overall"]["acc_exact"] or 0.0) * 100.0
            gca = (r["ground_cascade"]["overall"]["acc_exact"] or 0.0) * 100.0
            lines.append(f"| {r['benchmark']} | {s1a:.2f}% | {fva:.2f}% | **{gca:.2f}%** | {r['saved_3rd_calls_pct']:.1f}% | {'PASS' if r['passed_kill_gate'] else 'FAIL'} |")
        if args.save_preds is not None:
            save_eval_predictions_jsonl(args.save_preds, gc_pred_records)
        md = "\n".join(lines) + "\n"
    elif args.two_pass_m1008_zoom:
        from datasets import load_dataset  # type: ignore
        from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
        from PIL import Image

        s1_fn, _ = build_real_two_stage_predict_fns(
            args.model_dir,
            args.heads_path,
            return_rich=True,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            stage1_preset=effective_preset,
            use_local_3x3=use_local_3x3,
        )
        reports = []
        tp_pred_records: list[dict[str, Any]] = []
        for bench_name, gate in [
            ("screenspot_v2", KILL_GATE_SCREENSPOT_V2),
            ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO),
        ]:
            samples: list[NormalizedGroundingSample] = []
            p1_ptr_all: list[list[float]] = []
            p1_fused_all: list[list[float]] = []
            p2_zoom_all: list[list[float]] = []
            if bench_name == "screenspot_v2":
                ds = load_dataset(HF_REPOS["screenspot_v2"], split="test", streaming=True)
                for row in ds:
                    s = normalize_screenspot_v2_row(row, variant="hongxinli")
                    if s is None or s.image is None:
                        continue
                    res = predict_two_pass_m1008_zoom_zero_gt(
                        image=s.image,
                        instruction=s.instruction,
                        stage1_predict_fn=s1_fn,
                        overview_h=g1_eval["image_h"],
                        overview_w=g1_eval["image_w"],
                        zoom_crop_frac=float(args.zoom_crop_frac),
                        coord_mode=coord_mode,
                        fusion_alpha=fusion_alpha,
                    )
                    samples.append(s)
                    p1_ptr_all.append(res["stage1_ptr_xy_norm1000"])
                    p1_fused_all.append(res["stage1_fused_xy_norm1000"])
                    p2_zoom_all.append(res["pass2_zoom_xy_norm1000"])
                    if args.save_preds is not None:
                        tp_pred_records.append(
                            build_eval_pred_record(
                                s,
                                benchmark=bench_name,
                                index=len(samples) - 1,
                                pred_xy_norm1000=res["pass2_zoom_xy_norm1000"],
                                stage1_xy_norm1000=res["stage1_ptr_xy_norm1000"],
                                stage2_xy_norm1000=res["pass2_zoom_xy_norm1000"],
                                split="full",
                                coord_mode=str(coord_mode),
                                used_three_stage=False,
                            )
                        )
                    if args.max_samples is not None and len(samples) >= args.max_samples:
                        break
            else:
                files = list_repo_files(HF_REPOS["screenspot_pro"], repo_type="dataset")
                ann_files = sorted(f for f in files if f.startswith("annotations/") and f.endswith(".json"))
                for af in ann_files:
                    local_ann = hf_hub_download(HF_REPOS["screenspot_pro"], filename=af, repo_type="dataset")
                    rows = json.loads(Path(local_ann).read_text(encoding="utf-8"))
                    for row in rows:
                        img_rel = f"images/{row['img_filename']}"
                        local_img = hf_hub_download(HF_REPOS["screenspot_pro"], filename=img_rel, repo_type="dataset")
                        img = Image.open(local_img).convert("RGB")
                        s = normalize_screenspot_pro_row(row, image=img, image_path=local_img)
                        if s is None or s.image is None:
                            continue
                        res = predict_two_pass_m1008_zoom_zero_gt(
                            image=s.image,
                            instruction=s.instruction,
                            stage1_predict_fn=s1_fn,
                            overview_h=g1_eval["image_h"],
                            overview_w=g1_eval["image_w"],
                            zoom_crop_frac=float(args.zoom_crop_frac),
                            coord_mode=coord_mode,
                            fusion_alpha=fusion_alpha,
                        )
                        samples.append(s)
                        p1_ptr_all.append(res["stage1_ptr_xy_norm1000"])
                        p1_fused_all.append(res["stage1_fused_xy_norm1000"])
                        p2_zoom_all.append(res["pass2_zoom_xy_norm1000"])
                        if args.save_preds is not None:
                            tp_pred_records.append(
                                build_eval_pred_record(
                                    s,
                                    benchmark=bench_name,
                                    index=len(samples) - 1,
                                    pred_xy_norm1000=res["pass2_zoom_xy_norm1000"],
                                    stage1_xy_norm1000=res["stage1_ptr_xy_norm1000"],
                                    stage2_xy_norm1000=res["pass2_zoom_xy_norm1000"],
                                    split="full",
                                    coord_mode=str(coord_mode),
                                    used_three_stage=False,
                                )
                            )
                        if args.max_samples is not None and len(samples) >= args.max_samples:
                            break
                    if args.max_samples is not None and len(samples) >= args.max_samples:
                        break
            rep_ptr = score_predictions(samples, p1_ptr_all, bench_name, gate)
            rep_fused = score_predictions(samples, p1_fused_all, bench_name, gate)
            rep_p2 = score_predictions(samples, p2_zoom_all, bench_name, gate)
            reports.append(
                {
                    "benchmark": bench_name,
                    "kill_gate": gate,
                    "stage1_preset": effective_preset,
                    "coord_mode": coord_mode,
                    "zoom_crop_frac": float(args.zoom_crop_frac),
                    "use_local_3x3": use_local_3x3,
                    "passed_kill_gate": rep_p2["passed_kill_gate"],
                    "stage1_ptr": rep_ptr,
                    "stage1_fused": rep_fused,
                    "pass2_zoom": rep_p2,
                    "delta_ptr_vs_fused_s1": round(
                        (rep_ptr["overall"]["acc_exact"] or 0.0) - (rep_fused["overall"]["acc_exact"] or 0.0), 4
                    ),
                    "delta_p2_vs_s1_ptr": round(
                        (rep_p2["overall"]["acc_exact"] or 0.0) - (rep_ptr["overall"]["acc_exact"] or 0.0), 4
                    ),
                }
            )
        lines = ["# Stage A 2-Pass s1_ptr -> 0.35x M=1008 Zoom Eval", ""]
        lines.append("| Benchmark | s1_fused | s1_ptr | pass2_zoom (0.35x) | tiny <25px (p2) | Gate |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for r in reports:
            s1f = (r["stage1_fused"]["overall"]["acc_exact"] or 0.0) * 100.0
            s1p = (r["stage1_ptr"]["overall"]["acc_exact"] or 0.0) * 100.0
            p2 = (r["pass2_zoom"]["overall"]["acc_exact"] or 0.0) * 100.0
            t2 = (r["pass2_zoom"].get("tiny_lt25px", {}).get("acc_exact") or 0.0) * 100.0
            lines.append(f"| {r['benchmark']} | {s1f:.2f}% | {s1p:.2f}% | **{p2:.2f}%** | {t2:.2f}% | {'PASS' if r['passed_kill_gate'] else 'FAIL'} |")
        if args.save_preds is not None:
            save_eval_predictions_jsonl(args.save_preds, tp_pred_records)
        md = "\n".join(lines) + "\n"
    elif getattr(args, "v12_top2_zoom", False):
        from datasets import load_dataset  # type: ignore
        from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore
        from PIL import Image

        s1_fn, _ = build_real_two_stage_predict_fns(
            args.model_dir,
            args.heads_path,
            return_rich=True,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            stage1_preset=effective_preset,
            return_heatmap=True,
            use_local_3x3=use_local_3x3,
        )
        t2_cfg = Top2ZoomConfig(
            grid_h=int(g1_eval["grid_h"]),
            grid_w=int(g1_eval["grid_w"]),
            peak2_rel_conf_thresh=float(args.foveal_top2_gate) if float(args.foveal_top2_gate) > 0.0 else 0.45,
        )
        reports = []
        v12_pred_records: list[dict[str, Any]] = []
        for bench_name, gate in [
            ("screenspot_v2", KILL_GATE_SCREENSPOT_V2),
            ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO),
        ]:
            samples = []
            p1_all = []
            p2_all = []
            p3_all = []
            decisions = []
            if bench_name == "screenspot_v2":
                ds = load_dataset(HF_REPOS["screenspot_v2"], split="test", streaming=True)
                iter_rows = []
                for row in ds:
                    s = normalize_screenspot_v2_row(row, variant="hongxinli")
                    if s is not None and s.image is not None:
                        iter_rows.append(s)
                    if args.max_samples is not None and len(iter_rows) >= args.max_samples:
                        break
            else:
                files = list_repo_files(HF_REPOS["screenspot_pro"], repo_type="dataset")
                ann_files = sorted(f for f in files if f.startswith("annotations/") and f.endswith(".json"))
                iter_rows = []
                for af in ann_files:
                    local_ann = hf_hub_download(HF_REPOS["screenspot_pro"], filename=af, repo_type="dataset")
                    rows = json.loads(Path(local_ann).read_text(encoding="utf-8"))
                    for row in rows:
                        img_rel = f"images/{row['img_filename']}"
                        local_img = hf_hub_download(HF_REPOS["screenspot_pro"], filename=img_rel, repo_type="dataset")
                        img = Image.open(local_img).convert("RGB")
                        s = normalize_screenspot_pro_row(row, image=img, image_path=local_img)
                        if s is not None and s.image is not None:
                            iter_rows.append(s)
                        if args.max_samples is not None and len(iter_rows) >= args.max_samples:
                            break
                    if args.max_samples is not None and len(iter_rows) >= args.max_samples:
                        break
            for s in iter_rows:
                # R3-P1-1 fix: pass stage2_fine_predict_fn=None so Pass-3 448x256/672x384 crops
                # route through aspect-preserving letterboxed s1_fn (0% AR distortion, 2x-3x upscale),
                # never anisotropic 512x416 s2_fn!
                res = predict_v12_top2_zoom_zero_gt(
                    s.image,
                    s.instruction,
                    s1_fn,
                    None,
                    overview_h=g1_eval["image_h"],
                    overview_w=g1_eval["image_w"],
                    grid_h=g1_eval["grid_h"],
                    grid_w=g1_eval["grid_w"],
                    coord_mode=coord_mode,
                    fusion_alpha=fusion_alpha,
                    top2_cfg=t2_cfg,
                    use_ultrawide_two_pane=bool(args.v12_ultrawide_two_pane),
                    use_pass3_fine_snap=bool(args.v12_pass3_fine_snap),
                    pass3_crop_w=int(args.v12_pass3_crop_w),
                    pass3_crop_h=int(args.v12_pass3_crop_h),
                )
                samples.append(s)
                p1_all.append(res["stage1_xy_norm1000"])
                p2_all.append(res["stage2_xy_norm1000"])
                p3_all.append(res["stage3_xy_norm1000"])
                decisions.append(res["decision"])
                if args.save_preds is not None:
                    v12_pred_records.append(
                        build_eval_pred_record(
                            s,
                            benchmark=bench_name,
                            index=len(samples) - 1,
                            pred_xy_norm1000=res["final_xy_norm1000"],
                            stage1_xy_norm1000=res["stage1_xy_norm1000"],
                            stage2_xy_norm1000=res["stage2_xy_norm1000"],
                            stage3_xy_norm1000=res["stage3_xy_norm1000"],
                            stage1_entropy_norm=res.get("stage1_entropy_norm"),
                            present_logit=res.get("present_logit"),
                            ptr_peak_conf=res.get("ptr_peak_conf"),
                            split="full",
                            coord_mode=str(coord_mode),
                            used_three_stage=bool(res["used_pass3_fine_snap"]),
                            extra={
                                "regime": res["regime"],
                                "num_crops": res["num_crops"],
                                "triggered_top2": res["triggered_top2"],
                                "used_ultrawide_two_pane": res["used_ultrawide_two_pane"],
                                "used_pass3_fine_snap": res["used_pass3_fine_snap"],
                            },
                        )
                    )
            rep = score_three_stage_predictions(samples, p1_all, p2_all, p3_all, bench_name, gate)
            rep["coord_mode"] = coord_mode
            rep["stage1_preset"] = effective_preset
            rep["use_local_3x3"] = use_local_3x3
            rep["trigger_summary"] = summarize_trigger_rates(decisions)
            reports.append(rep)
        if args.save_preds is not None:
            save_eval_predictions_jsonl(args.save_preds, v12_pred_records)
        md = render_three_stage_markdown_summary(reports)
    elif args.three_stage:
        s1_fn, s2_fn = build_real_two_stage_predict_fns(
            args.model_dir,
            args.heads_path,
            return_rich=True,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            stage1_preset=effective_preset,
            use_local_3x3=use_local_3x3,
        )
        reports = evaluate_hf_three_stage_benchmarks(
            s1_fn,
            s2_fn,
            max_samples=args.max_samples,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            stage1_preset=effective_preset,
            save_preds_path=args.save_preds,
        )
        for rep in reports:
            rep["use_local_3x3"] = use_local_3x3
        md = render_three_stage_markdown_summary(reports)
    elif args.two_stage:
        s1_fn, s2_fn = build_real_two_stage_predict_fns(
            args.model_dir,
            args.heads_path,
            return_rich=True,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            stage1_preset=effective_preset,
            use_local_3x3=use_local_3x3,
        )
        reports = evaluate_hf_two_stage_benchmarks(
            s1_fn,
            s2_fn,
            max_samples=args.max_samples,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            stage1_preset=effective_preset,
            save_preds_path=args.save_preds,
        )
        md = render_two_stage_markdown_summary(reports)
    else:
        predict_fn = build_real_predict_fn(
            args.model_dir,
            args.heads_path,
            stage1_preset=effective_preset,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            use_local_3x3=use_local_3x3,
        )
        reports = evaluate_hf_benchmarks(predict_fn, max_samples=args.max_samples, save_preds_path=args.save_preds)
        for rep in reports:
            rep["stage1_preset"] = effective_preset
            rep["coord_mode"] = coord_mode
            rep["use_local_3x3"] = use_local_3x3
        md = render_markdown_summary(reports)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    print(md)
    all_pass = all(r["passed_kill_gate"] for r in reports)
    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
