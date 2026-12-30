"""Test-time continuous peak-centered foveal zoom inference for LFM3-VL-2B.

100% plug-and-play on existing `stage_a_v6/merged_strict` checkpoints with ZERO
retraining. Avoids splitting small icons across fixed tile seams by:

1. Taking the Stage-1 full-screen pointer heatmap (`pointer_logits` / `pointer_attn`)
   and locating the top-1 (and optional confidence-gated top-2) peak `(x*, y*)`
   in continuous normalized `[0, 1]` coordinates (with optional sub-patch or local
   3x3 centroid refinement).
2. Computing a native-resolution square or aspect-preserving foveal crop window
   (e.g. `512x512`, `672x672`, or resolution-adaptive) centered right on `(x*, y*)`
   with exact edge/corner clamping (never shrinking the window unless the image
   itself is smaller than the crop, and handling 32:9 ultrawides cleanly).
3. Running Stage-2 pointer prediction on the centered crop and mapping
   `(x_crop, y_crop)` back to exact full-screen normalized `[0, 1]` (and `[0, 1000]`)
   coordinates with round-trip error `< 1e-6`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class FovealPeak:
    """Single detected peak on the Stage-1 pointer heatmap."""

    x_norm: float  # [0, 1] continuous
    y_norm: float  # [0, 1] continuous
    patch_row: int
    patch_col: int
    confidence: float  # probability in [0, 1]
    rank: int  # 0 = top-1, 1 = top-2, ...
    score_ratio_to_top1: float  # conf / top1_conf in [0, 1]

    @property
    def xy_norm01(self) -> tuple[float, float]:
        return (self.x_norm, self.y_norm)

    @property
    def xy_norm1000(self) -> tuple[float, float]:
        return (self.x_norm * 1000.0, self.y_norm * 1000.0)


@dataclass(frozen=True)
class FovealCropBox:
    """Exact native-resolution foveal crop bounds inside an `(img_w, img_h)` image.

    Coordinates `x0, y0, x1, y1` are exact pixel boundaries matching `crop_pil`:
      `crop_w = x1 - x0`, `crop_h = y1 - y0`, `0 <= x0 < x1 <= img_w`, `0 <= y0 < y1 <= img_h`.
    Using identical bounds in `crop_pil` and `map_foveal_point_to_full` guarantees
    exact coordinate round-trip (`err < 1e-6`).
    """

    x0: float
    y0: float
    x1: float
    y1: float
    img_w: int
    img_h: int
    center_x_norm: float
    center_y_norm: float
    was_clamped_x: bool = False
    was_clamped_y: bool = False

    @property
    def crop_w(self) -> float:
        return self.x1 - self.x0

    @property
    def crop_h(self) -> float:
        return self.y1 - self.y0

    def to_int_box(self) -> tuple[int, int, int, int]:
        return (int(round(self.x0)), int(round(self.y0)), int(round(self.x1)), int(round(self.y1)))

    def crop_pil(self, image: Any) -> Any:
        return image.crop(self.to_int_box())


def _to_numpy_2d_probs(
    heatmap: Any,
    grid_h: int | None = None,
    grid_w: int | None = None,
    is_prob: bool = False,
) -> np.ndarray:
    """Convert tensor/ndarray/sequence heatmap to a float64 2D probability map `[H, W]`."""
    if hasattr(heatmap, "detach"):
        arr = heatmap.detach().float().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(heatmap, dtype=np.float64)

    if not np.isfinite(arr).all():
        raise ValueError("heatmap contains non-finite values (NaN or Inf)")

    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 2 and arr.shape[0] == 1 and (
        (grid_h is not None and int(grid_h) > 1)
        or (grid_w is not None and int(grid_w) != arr.shape[1])
    ):
        arr = arr[0]

    if arr.ndim == 1:
        n = int(arr.size)
        if grid_h is not None and grid_w is not None:
            gh, gw = int(grid_h), int(grid_w)
            if gh * gw != n:
                raise ValueError(f"grid_h*grid_w={gh*gw} does not match heatmap size {n}")
        elif grid_h is not None:
            gh = int(grid_h)
            if n % gh != 0:
                raise ValueError(f"heatmap size {n} not divisible by grid_h={gh}")
            gw = n // gh
        elif grid_w is not None:
            gw = int(grid_w)
            if n % gw != 0:
                raise ValueError(f"heatmap size {n} not divisible by grid_w={gw}")
            gh = n // gw
        else:
            side = int(round(math.sqrt(float(n))))
            if side * side != n:
                raise ValueError(f"non-square 1D heatmap of size {n} requires grid_h and grid_w")
            gh, gw = side, side
        arr = arr.reshape(gh, gw)
    elif arr.ndim != 2:
        raise ValueError(f"expected 1D or 2D heatmap, got shape {arr.shape}")

    if not is_prob:
        m = float(np.max(arr))
        exp = np.exp(arr - m)
        denom = float(np.sum(exp))
        probs = exp / max(denom, 1e-12)
    else:
        probs = np.clip(arr, 0.0, None)
        s = float(np.sum(probs))
        if s > 0.0:
            probs = probs / s
    return probs


def _refine_peak_continuous(
    probs: np.ndarray,
    row: int,
    col: int,
    subpatch_xy: tuple[float, float] | None = None,
    use_local_3x3: bool = True,
) -> tuple[float, float]:
    """Refine discrete patch `(row, col)` to continuous `(x_norm, y_norm)` in `[0, 1]`."""
    gh, gw = probs.shape
    if subpatch_xy is not None:
        if not (math.isfinite(float(subpatch_xy[0])) and math.isfinite(float(subpatch_xy[1]))):
            raise ValueError(f"non-finite subpatch_xy: {subpatch_xy!r}")
        sx = float(max(0.0, min(1.0, subpatch_xy[0])))
        sy = float(max(0.0, min(1.0, subpatch_xy[1])))
        return (
            float(max(0.0, min(1.0, (col + sx) / float(gw)))),
            float(max(0.0, min(1.0, (row + sy) / float(gh)))),
        )
    if not use_local_3x3:
        return ((col + 0.5) / float(gw), (row + 0.5) / float(gh))

    r0 = max(0, row - 1)
    r1 = min(gh, row + 2)
    c0 = max(0, col - 1)
    c1 = min(gw, col + 2)
    win = probs[r0:r1, c0:c1]
    w_sum = float(np.sum(win))
    if w_sum <= 1e-12:
        return ((col + 0.5) / float(gw), (row + 0.5) / float(gh))
    rs = np.arange(r0, r1, dtype=np.float64)[:, None] + 0.5
    cs = np.arange(c0, c1, dtype=np.float64)[None, :] + 0.5
    cy = float(np.sum(win * rs) / w_sum) / float(gh)
    cx = float(np.sum(win * cs) / w_sum) / float(gw)
    if not (math.isfinite(cx) and math.isfinite(cy)):
        raise ValueError(f"non-finite refined peak coordinates: ({cx}, {cy})")
    return (float(max(0.0, min(1.0, cx))), float(max(0.0, min(1.0, cy))))


def locate_heatmap_peaks(
    heatmap: Any,
    grid_h: int | None = None,
    grid_w: int | None = None,
    top_k: int = 2,
    is_prob: bool = False,
    min_separation_patches: float = 2.0,
    subpatch_xy: tuple[float, float] | None = None,
    peak_conf_ratio: float = 0.0,
    min_abs_conf: float = 0.0,
    use_local_3x3: bool = True,
) -> list[FovealPeak]:
    """Locate top-1 (and optional confidence-gated top-2+) continuous heatmap peaks.

    Uses greedy spatial non-maximum suppression with radius `min_separation_patches`
    so top-2 always inspects a genuinely distinct screen region rather than an
    adjacent cell of the same icon.
    """
    probs = _to_numpy_2d_probs(heatmap, grid_h=grid_h, grid_w=grid_w, is_prob=is_prob)
    gh, gw = probs.shape
    k = max(1, int(top_k))
    min_sep2 = float(min_separation_patches) ** 2

    work = probs.copy()
    peaks: list[FovealPeak] = []
    top1_conf = 0.0

    for rank in range(k):
        flat_idx = int(np.argmax(work))
        r = flat_idx // gw
        c = flat_idx % gw
        conf = float(work[r, c])
        if rank == 0:
            top1_conf = max(conf, 1e-12)
            ratio = 1.0
        else:
            if conf <= 0.0:
                break
            ratio = conf / top1_conf
            if ratio < float(peak_conf_ratio) or conf < float(min_abs_conf):
                break

        sp = subpatch_xy if rank == 0 else None
        xn, yn = _refine_peak_continuous(probs, r, c, subpatch_xy=sp, use_local_3x3=use_local_3x3)
        peaks.append(
            FovealPeak(
                x_norm=xn,
                y_norm=yn,
                patch_row=r,
                patch_col=c,
                confidence=conf,
                rank=rank,
                score_ratio_to_top1=ratio,
            )
        )

        # Suppress neighborhood around chosen peak.
        rr = np.arange(gh, dtype=np.float64)[:, None] - float(r)
        cc = np.arange(gw, dtype=np.float64)[None, :] - float(c)
        suppress = (rr * rr + cc * cc) <= min_sep2
        work[suppress] = -1.0

    return peaks


def compute_foveal_crop_box(
    center_x_norm: float,
    center_y_norm: float,
    img_w: int,
    img_h: int,
    crop_w: int = 672,
    crop_h: int = 672,
    adaptive: bool = False,
    adaptive_frac: float = 0.35,
    preserve_aspect: bool = False,
    min_crop: int = 256,
    max_crop: int = 1024,
    integer_align: bool = True,
) -> FovealCropBox:
    """Compute a native-resolution foveal crop box centered at `(center_x_norm, center_y_norm)`.

    - Never splits icons on fixed tile seams: window shifts continuously with the peak.
    - Clamps inward at edges/corners without shrinking the window (only shrinks when
      `crop_w > img_w` or `crop_h > img_h`, e.g. on small images).
    - Handles extreme aspect ratios including 32:9 ultrawides (e.g. `5120x1440`, `3840x1080`).
    - When `integer_align=True` (default), rounds `(x0, y0, x1, y1)` to exact pixel
      integers so `box.crop_pil(image)` and `map_foveal_point_to_full(..., box)` match
      to floating-point precision (`err < 1e-12`).
    """
    iw = int(img_w)
    ih = int(img_h)
    if iw <= 0 or ih <= 0:
        raise ValueError(f"invalid image size: img_w={iw}, img_h={ih}")

    if not (math.isfinite(float(center_x_norm)) and math.isfinite(float(center_y_norm))):
        raise ValueError(f"non-finite crop center: ({center_x_norm!r}, {center_y_norm!r})")
    cx_n = float(max(0.0, min(1.0, float(center_x_norm))))
    cy_n = float(max(0.0, min(1.0, float(center_y_norm))))

    if adaptive:
        short_side = float(min(iw, ih))
        base = int(round(short_side * float(adaptive_frac)))
        base = max(int(min_crop), min(int(max_crop), base))
        if preserve_aspect:
            img_aspect = float(iw) / float(ih)
            aspect = max(0.5, min(2.0, img_aspect))
            if aspect >= 1.0:
                eff_h = base
                eff_w = int(round(base * aspect))
            else:
                eff_w = base
                eff_h = int(round(base / aspect))
        else:
            eff_w = base
            eff_h = base
    elif preserve_aspect:
        target_area = float(crop_w) * float(crop_h)
        img_aspect = float(iw) / float(ih)
        # Clamp extreme ultrawide aspect distortion so foveal zoom stays focused around the peak.
        eff_aspect = max(0.5, min(2.0, img_aspect))
        eff_w = int(round(math.sqrt(target_area * eff_aspect)))
        eff_h = int(round(math.sqrt(target_area / eff_aspect)))
    else:
        eff_w = int(crop_w)
        eff_h = int(crop_h)

    eff_w = max(1, min(iw, eff_w))
    eff_h = max(1, min(ih, eff_h))

    cx_px = cx_n * float(iw)
    cy_px = cy_n * float(ih)

    raw_x0 = cx_px - 0.5 * float(eff_w)
    raw_y0 = cy_px - 0.5 * float(eff_h)

    was_clamped_x = (raw_x0 < 0.0) or (raw_x0 + float(eff_w) > float(iw))
    was_clamped_y = (raw_y0 < 0.0) or (raw_y0 + float(eff_h) > float(ih))

    x0 = max(0.0, min(float(iw - eff_w), raw_x0))
    y0 = max(0.0, min(float(ih - eff_h), raw_y0))

    if integer_align:
        ix0 = int(round(x0))
        iy0 = int(round(y0))
        ix0 = max(0, min(iw - eff_w, ix0))
        iy0 = max(0, min(ih - eff_h, iy0))
        x0, y0 = float(ix0), float(iy0)
        x1, y1 = float(ix0 + eff_w), float(iy0 + eff_h)
    else:
        x1 = x0 + float(eff_w)
        y1 = y0 + float(eff_h)

    return FovealCropBox(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        img_w=iw,
        img_h=ih,
        center_x_norm=cx_n,
        center_y_norm=cy_n,
        was_clamped_x=was_clamped_x,
        was_clamped_y=was_clamped_y,
    )


def map_foveal_point_to_full(
    x_crop: float,
    y_crop: float,
    crop_box: FovealCropBox,
    clamp: bool = True,
    coord_scale: float = 1.0,
) -> tuple[float, float]:
    """Map crop-local `(x_crop, y_crop)` in `[0, coord_scale]` back to full-screen `[0, coord_scale]`."""
    scale = float(coord_scale)
    if scale <= 0.0:
        raise ValueError(f"coord_scale must be > 0, got {coord_scale}")
    u = float(x_crop) / scale
    v = float(y_crop) / scale
    x_px = crop_box.x0 + u * crop_box.crop_w
    y_px = crop_box.y0 + v * crop_box.crop_h
    xf = x_px / float(crop_box.img_w)
    yf = y_px / float(crop_box.img_h)
    if clamp:
        xf = max(0.0, min(1.0, xf))
        yf = max(0.0, min(1.0, yf))
    return (xf * scale, yf * scale)


def map_full_point_to_foveal(
    x_full: float,
    y_full: float,
    crop_box: FovealCropBox,
    clamp: bool = False,
    coord_scale: float = 1.0,
) -> tuple[float, float]:
    """Exact inverse of `map_foveal_point_to_full`."""
    scale = float(coord_scale)
    if scale <= 0.0:
        raise ValueError(f"coord_scale must be > 0, got {coord_scale}")
    x_px = (float(x_full) / scale) * float(crop_box.img_w)
    y_px = (float(y_full) / scale) * float(crop_box.img_h)
    u = (x_px - crop_box.x0) / max(crop_box.crop_w, 1e-12)
    v = (y_px - crop_box.y0) / max(crop_box.crop_h, 1e-12)
    if clamp:
        u = max(0.0, min(1.0, u))
        v = max(0.0, min(1.0, v))
    return (u * scale, v * scale)


def _extract_xy_and_score_from_pred(
    raw_pred: Any,
    coord_scale: float = 1000.0,
) -> tuple[tuple[float, float], float, float | None, float | None]:
    """Normalize prediction output from `eval_stage_a` or simple `(x, y)` callables."""
    if isinstance(raw_pred, dict):
        xy = None
        in_scale = float(coord_scale)
        for key, key_scale in (
            ("fused_local_xy_norm1000", 1000.0),
            ("unified_xy_norm1000", 1000.0),
            ("xy_norm1000", 1000.0),
            ("xy_norm01", 1.0),
            ("xy", float(coord_scale)),
        ):
            val = raw_pred.get(key)
            if val is not None:
                xy = val
                in_scale = key_scale
                break
        if xy is None:
            raise ValueError(f"prediction dict missing coordinate key: {sorted(raw_pred.keys())}")
        x01 = float(xy[0]) / in_scale
        y01 = float(xy[1]) / in_scale
        if not (math.isfinite(x01) and math.isfinite(y01)):
            raise ValueError(f"non-finite prediction coordinates: {xy!r}")
        pres = raw_pred.get("present_logit")
        peak = raw_pred.get("ptr_peak_conf")
        pres_f = float(pres) if pres is not None else None
        peak_f = float(peak) if peak is not None else None
        if pres_f is not None and peak_f is not None:
            score = pres_f + 0.5 * math.log(max(peak_f, 1e-6))
        elif pres_f is not None:
            score = pres_f
        elif peak_f is not None:
            score = math.log(max(peak_f, 1e-6))
        else:
            score = 0.0
        return (max(0.0, min(1.0, x01)), max(0.0, min(1.0, y01))), score, pres_f, peak_f

    # Plain (x, y) tuple/list
    x01 = float(raw_pred[0]) / float(coord_scale)
    y01 = float(raw_pred[1]) / float(coord_scale)
    if not (math.isfinite(x01) and math.isfinite(y01)):
        raise ValueError(f"non-finite prediction coordinates: {raw_pred!r}")
    return (max(0.0, min(1.0, x01)), max(0.0, min(1.0, y01))), 0.0, None, None


def run_foveal_two_pass_eval(
    image: Any,
    instruction: str,
    stage1_fn: Callable[[Any, str], Any],
    stage2_fn: Callable[[Any, str], Any],
    crop_w: int = 672,
    crop_h: int = 672,
    adaptive: bool = False,
    adaptive_frac: float = 0.35,
    preserve_aspect: bool = False,
    min_crop: int = 256,
    max_crop: int = 1024,
    top2_gate_ratio: float | None = 0.60,
    min_separation_patches: float = 2.0,
    stage1_coord_scale: float = 1000.0,
    stage2_coord_scale: float = 1000.0,
    use_local_3x3: bool = True,
) -> dict[str, Any]:
    """Plug-and-play zero-GT-peeking continuous peak-centered two-pass evaluation hook.

    Accepts ANY `stage1_fn(image, instruction)` returning either:
      - a rich dict with `pointer_logits` or `pointer_attn` or `heatmap` (plus optional
        `grid_hw` and `subpatch_xy`), OR
      - a fallback coordinate dict/tuple (`xy_norm1000`, `unified_xy_norm1000`, `(x, y)`).

    When `top2_gate_ratio` is set (e.g. `0.60`), runs a second foveal Stage-2 crop on
    peak #2 ONLY if `peak2_conf / peak1_conf >= top2_gate_ratio`, and selects the
    higher-scoring Stage-2 candidate (using `present_logit` / `ptr_peak_conf`).
    """
    img_w, img_h = image.size
    s1_raw = stage1_fn(image, instruction)

    # Extract continuous peak(s) from Stage-1 heatmap when available.
    peaks: list[FovealPeak]
    if isinstance(s1_raw, dict) and any(
        k in s1_raw and s1_raw[k] is not None for k in ("pointer_logits", "pointer_attn", "heatmap")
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
        top_k = 2 if top2_gate_ratio is not None else 1
        gate = float(top2_gate_ratio) if top2_gate_ratio is not None else 1.1
        peaks = locate_heatmap_peaks(
            hm,
            grid_h=gh,
            grid_w=gw,
            top_k=top_k,
            is_prob=is_prob,
            min_separation_patches=min_separation_patches,
            subpatch_xy=sp_xy,
            peak_conf_ratio=gate,
            use_local_3x3=use_local_3x3,
        )
    else:
        (x1, y1), s1_score, _, _ = _extract_xy_and_score_from_pred(s1_raw, coord_scale=stage1_coord_scale)
        peaks = [
            FovealPeak(
                x_norm=x1,
                y_norm=y1,
                patch_row=0,
                patch_col=0,
                confidence=s1_score,
                rank=0,
                score_ratio_to_top1=1.0,
            )
        ]

    candidates: list[dict[str, Any]] = []
    for peak in peaks:
        box = compute_foveal_crop_box(
            center_x_norm=peak.x_norm,
            center_y_norm=peak.y_norm,
            img_w=img_w,
            img_h=img_h,
            crop_w=crop_w,
            crop_h=crop_h,
            adaptive=adaptive,
            adaptive_frac=adaptive_frac,
            preserve_aspect=preserve_aspect,
            min_crop=min_crop,
            max_crop=max_crop,
            integer_align=True,
        )
        crop_img = box.crop_pil(image)
        s2_raw = stage2_fn(crop_img, instruction)
        (x_crop_01, y_crop_01), s2_score, pres_l, peak_c = _extract_xy_and_score_from_pred(
            s2_raw, coord_scale=stage2_coord_scale
        )
        x_full_01, y_full_01 = map_foveal_point_to_full(
            x_crop_01, y_crop_01, box, clamp=True, coord_scale=1.0
        )
        candidates.append(
            {
                "peak": peak,
                "crop_box": box,
                "crop_xy_norm01": [x_crop_01, y_crop_01],
                "full_xy_norm01": [x_full_01, y_full_01],
                "full_xy_norm1000": [x_full_01 * 1000.0, y_full_01 * 1000.0],
                "stage2_score": s2_score,
                "present_logit": pres_l,
                "ptr_peak_conf": peak_c,
                "combined_score": (s2_score if (pres_l is not None or peak_c is not None) else peak.confidence),
            }
        )

    best = max(candidates, key=lambda c: (c["combined_score"], c["peak"].confidence, -c["peak"].rank))
    return {
        "xy_norm01": best["full_xy_norm01"],
        "xy_norm1000": best["full_xy_norm1000"],
        "stage1_xy_norm01": [peaks[0].x_norm, peaks[0].y_norm],
        "stage1_xy_norm1000": [peaks[0].x_norm * 1000.0, peaks[0].y_norm * 1000.0],
        "selected_rank": best["peak"].rank,
        "selected_crop_box": best["crop_box"],
        "num_stage2_calls": len(candidates),
        "stage1_peaks": peaks,
        "candidates": candidates,
    }


__all__ = [
    "FovealCropBox",
    "FovealPeak",
    "compute_foveal_crop_box",
    "locate_heatmap_peaks",
    "map_foveal_point_to_full",
    "map_full_point_to_foveal",
    "run_foveal_two_pass_eval",
]
