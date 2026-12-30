"""Multi-query spatial packing, hard-negative / tile-routing builders, and background prefetcher."""

from __future__ import annotations

import io
import math
import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image

from stage_a.data_types import *  # noqa: F401,F403
from stage_a.data_types import _clamp, _clamp_bbox_norm1000, _decode_bytes_image, _infer_image_wh, _is_blocked_source_tag, _make_sample  # noqa: F401
from stage_a.geometry import *  # noqa: F401,F403
from stage_a.encoding import *  # noqa: F401,F403

_PREFETCH_SENTINEL = object()

def compute_pack_sampling_weights(
    packs: Sequence[MultiQueryPack],
    small_px_threshold: float = 35.0,
    small_weight_mult: float = 2.5,
    dense_desktop_mult: float = 2.0,
    tiny_area_frac_threshold: float = 0.0008,
    windows_desktop_mult: float = 1.0,
    max_weight_ratio: float | None = None,
    synth_max_frac: float | None = None,
    pack_k: int | None = None,
) -> list[float]:
    """Compute positive sampling weights for oversampling small UI elements & dense desktop sources.

    - Packs from DENSE_DESKTOP_SOURCE_NAMES get multiplied by `dense_desktop_mult`.
    - Packs from Windows desktop sources get multiplied by `windows_desktop_mult`.
    - Packs containing at least one non-point-only bbox whose min pixel side is
      `< small_px_threshold` OR whose normalized area fraction is `< tiny_area_frac_threshold`
      get multiplied by `small_weight_mult` (scaled smoothly up to +0.5x extra for high-density
      packs with multiple small targets).
    - When `max_weight_ratio` is set (e.g. `3.0` for `stage_a_v7_pro_desktop`), caps every weight
      to `min(weights) * max_weight_ratio` so high-weight desktop screenshots cannot oversample 10x-20x.
    - When `synth_max_frac` is set (e.g. `0.20` for Stage A v8), scales down synthetic source packs
      (`pro_ui_synth_track_c` / `extra_wds` synth tags) so their combined sampling probability never
      exceeds `synth_max_frac` whenever real packs are present.
    """
    if synth_max_frac is not None:
        sf = float(synth_max_frac)
        if not math.isfinite(sf) or sf < 0.0 or sf > 1.0:
            raise ValueError(f"synth_max_frac must be in [0.0, 1.0], got {synth_max_frac!r}")
    weights: list[float] = []
    is_synth_flags: list[bool] = []
    for p in packs:
        w = 1.0
        src = str(p.source_name or "").strip().lower()
        q_srcs = [str(q.get("source_name") or "").strip().lower() for q in p.queries]
        is_synth = is_synthetic_source_name(src) or any(is_synthetic_source_name(q_src) for q_src in q_srcs)
        is_synth_flags.append(is_synth)
        if src in DENSE_DESKTOP_SOURCE_NAMES or any(q_src in DENSE_DESKTOP_SOURCE_NAMES for q_src in q_srcs):
            w *= float(dense_desktop_mult)
        if float(windows_desktop_mult) != 1.0:
            is_win = ("windows" in src) or ("gui360" in src) or any(("windows" in q_src or "gui360" in q_src) for q_src in q_srcs)
            if is_win:
                w *= float(windows_desktop_mult)

        ow = float(max(1, int(p.orig_w)))
        oh = float(max(1, int(p.orig_h)))
        small_hits = 0
        for q in p.queries:
            if bool(q.get("is_point_only", False)):
                continue
            bx = q.get("bbox_norm1000")
            if not isinstance(bx, (list, tuple)) or len(bx) != 4:
                continue
            bw_n = max(0.0, float(bx[2]) - float(bx[0]))
            bh_n = max(0.0, float(bx[3]) - float(bx[1]))
            bw_px = (bw_n / 1000.0) * ow
            bh_px = (bh_n / 1000.0) * oh
            min_px = min(bw_px, bh_px)
            area_frac = (bw_n / 1000.0) * (bh_n / 1000.0)
            if min_px < float(small_px_threshold) or (area_frac > 0.0 and area_frac < float(tiny_area_frac_threshold)):
                small_hits += 1
        if small_hits > 0:
            # Smooth bonus for multiple small elements without exploding weight on dense dumps
            extra = min(0.5, 0.1 * float(small_hits - 1))
            w *= float(small_weight_mult) + extra
        weights.append(max(1e-6, w))
    if max_weight_ratio is not None and weights:
        # Cap high-weight packs BEFORE synth_max_frac scaling so within-real and within-synth
        # ratios strictly obey max_weight_ratio (and global ratio obeys it when synth_max_frac is None).
        ratio = max(1.0, float(max_weight_ratio))
        w_min = min(weights)
        w_cap = max(1e-6, w_min * ratio)
        weights = [min(w, w_cap) for w in weights]
    if synth_max_frac is not None and weights:
        # P1-1c + R2-P1-1 fix: use effective queries drawn per pack (min(pack_k, len(queries))
        # when pack_k is set) and scale synthetic packs uniformly so synth_max_frac is strictly
        # honored (never clobbered by a post-scaling floor raise!) while preserving within-group
        # max_weight_ratio invariants for both real and synthetic pools.
        sf = float(synth_max_frac)
        q_counts = [
            min(int(pack_k), max(1, len(p.queries))) if (pack_k is not None and int(pack_k) > 0) else max(1, len(p.queries))
            for p in packs
        ]
        synth_qw = sum(w * qc for w, qc, flag in zip(weights, q_counts, is_synth_flags) if flag)
        real_qw = sum(w * qc for w, qc, flag in zip(weights, q_counts, is_synth_flags) if not flag)
        if synth_qw > 0.0 and real_qw > 0.0:
            cur_frac = synth_qw / (synth_qw + real_qw)
            if cur_frac > sf:
                if sf <= 0.0:
                    weights = [0.0 if flag else w for w, flag in zip(weights, is_synth_flags)]
                elif sf < 1.0:
                    target_synth_qw = (sf / (1.0 - sf)) * real_qw
                    scale = target_synth_qw / synth_qw
                    weights = [(w * scale) if flag else w for w, flag in zip(weights, is_synth_flags)]
    return weights


@dataclass
class MultiQueryPack:
    """One compressed screenshot shared across up to K grounding annotations."""

    image_sha256: str
    jpeg_bytes: bytes
    orig_w: int
    orig_h: int
    queries: list[dict[str, Any]]
    source_name: str = ""
    filename: str = ""


def encode_image_to_jpeg_bytes(
    image: Image.Image,
    max_side: int | None = None,
    quality: int = 85,
) -> bytes:
    """Compress PIL image to JPEG bytes for compact RAM caching (~30 KB/img)."""
    rgb = image.convert("RGB")
    if max_side is not None and max_side > 0:
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = float(max_side) / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=int(quality), optimize=False)
    return buf.getvalue()


def decode_jpeg_bytes_to_pil(raw: bytes) -> Image.Image:
    """Decode compressed JPEG/PNG bytes into RGB PIL Image."""
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def decode_jpeg_bytes_to_u8(raw: bytes) -> torch.Tensor:
    """Decode compressed JPEG/PNG bytes directly to [3, H, W] uint8 tensor."""
    pil = decode_jpeg_bytes_to_pil(raw)
    arr = np.asarray(pil, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


def _spatial_cluster_queries(
    qlist: list[dict[str, Any]],
    k: int,
    orig_w: int,
    orig_h: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Order per-image queries into k-sized spatial neighborhoods with randomized anchors.

    Maximizes in-crop multi-query survival (eff_util) on Stage-2 1:1 zoom crops and
    Stage-1 multiscale crops without dropping annotations or changing static shapes.
    """
    n = len(qlist)
    if n <= k or k <= 1:
        return qlist
    ow = float(max(orig_w, 1))
    oh = float(max(orig_h, 1))
    pts = np.empty((n, 2), dtype=np.float32)
    for i, q in enumerate(qlist):
        pt = q["point_norm1000"]
        pts[i, 0] = (float(pt[0]) / 1000.0) * ow
        pts[i, 1] = (float(pt[1]) / 1000.0) * oh
    remaining = np.ones(n, dtype=bool)
    ordered: list[dict[str, Any]] = []
    # Seed order is randomized so anchor selection stays unbiased across the screen.
    seed_perm = rng.permutation(n)
    for s_idx in seed_perm:
        si = int(s_idx)
        if not remaining[si]:
            continue
        remaining[si] = False
        ordered.append(qlist[si])
        if k > 1 and remaining.any():
            rem_idxs = np.flatnonzero(remaining)
            d2 = np.sum((pts[rem_idxs] - pts[si]) ** 2, axis=1)
            take_n = min(k - 1, len(rem_idxs))
            if take_n < len(rem_idxs):
                nearest_local = np.argpartition(d2, take_n - 1)[:take_n]
            else:
                nearest_local = np.arange(len(rem_idxs))
            for li in nearest_local:
                ri = int(rem_idxs[int(li)])
                remaining[ri] = False
                ordered.append(qlist[ri])
    return ordered


def group_annotations_into_multiquery_packs(
    records: Sequence[dict[str, Any]],
    pack_size_k: int = 8,
    split_oversized: bool = True,
    seed: int = 0,
    spatial_pack: bool = False,
) -> list[MultiQueryPack]:
    """Group annotation records sharing image_sha256 into K-sized MultiQueryPacks.

    Each record must provide: image_sha256, jpeg_bytes, orig_w, orig_h, instruction,
    bbox_norm1000, point_norm1000 (optional: source_name, filename, input_ids).
    """
    k = int(pack_size_k)
    if k < 1:
        raise ValueError(f"pack_size_k must be >= 1, got {pack_size_k}")
    by_sha: dict[str, list[dict[str, Any]]] = {}
    img_meta: dict[str, tuple[bytes, int, int, str, str]] = {}
    for rec in records:
        sha = str(rec["image_sha256"])
        if not sha:
            raise ValueError("annotation record missing non-empty image_sha256")
        if sha not in img_meta:
            img_meta[sha] = (
                rec["jpeg_bytes"],
                int(rec["orig_w"]),
                int(rec["orig_h"]),
                str(rec.get("source_name", "")),
                str(rec.get("filename", "")),
            )
            by_sha[sha] = []
        by_sha[sha].append(
            {
                "instruction": str(rec["instruction"]),
                "bbox_norm1000": [float(v) for v in rec["bbox_norm1000"]],
                "point_norm1000": [float(v) for v in rec["point_norm1000"]],
                "source_name": str(rec.get("source_name", "")),
                "filename": str(rec.get("filename", "")),
                "token_ids": rec.get("token_ids"),
                "is_point_only": bool(rec.get("is_point_only", False)),
            }
        )

    rng = np.random.default_rng(seed)
    packs: list[MultiQueryPack] = []
    for sha in sorted(by_sha.keys()):
        qlist = list(by_sha[sha])
        raw_bytes, ow, oh, src, fn = img_meta[sha]
        if len(qlist) > 1:
            if spatial_pack:
                qlist = _spatial_cluster_queries(qlist, k=k, orig_w=ow, orig_h=oh, rng=rng)
            else:
                perm = rng.permutation(len(qlist))
                qlist = [qlist[int(i)] for i in perm]
        if split_oversized:
            for start in range(0, len(qlist), k):
                packs.append(
                    MultiQueryPack(
                        image_sha256=sha,
                        jpeg_bytes=raw_bytes,
                        orig_w=ow,
                        orig_h=oh,
                        queries=qlist[start : start + k],
                        source_name=src,
                        filename=fn,
                    )
                )
        else:
            packs.append(
                MultiQueryPack(
                    image_sha256=sha,
                    jpeg_bytes=raw_bytes,
                    orig_w=ow,
                    orig_h=oh,
                    queries=qlist[:k],
                    source_name=src,
                    filename=fn,
                )
            )
    return packs


def repack_packs_spatially(
    packs: Sequence[MultiQueryPack],
    pack_size_k: int,
    seed: int = 0,
    split_oversized: bool = True,
) -> list[MultiQueryPack]:
    """Re-cluster existing MultiQueryPacks per image_sha256 into spatially grouped K-packs.

    Allows enabling spatial_pack=True when reloading a pre-built cache from disk
    without re-downloading or re-encoding JPEGs.
    """
    k = int(pack_size_k)
    if k < 1:
        raise ValueError(f"pack_size_k must be >= 1, got {pack_size_k}")
    by_sha: dict[str, list[dict[str, Any]]] = {}
    meta: dict[str, MultiQueryPack] = {}
    for p in packs:
        sha = str(p.image_sha256)
        if sha not in meta:
            meta[sha] = p
            by_sha[sha] = []
        by_sha[sha].extend(p.queries)

    rng = np.random.default_rng(seed)
    out: list[MultiQueryPack] = []
    for sha in sorted(by_sha.keys()):
        p0 = meta[sha]
        qlist = list(by_sha[sha])
        if len(qlist) > 1:
            qlist = _spatial_cluster_queries(qlist, k=k, orig_w=p0.orig_w, orig_h=p0.orig_h, rng=rng)
        if split_oversized:
            for start in range(0, len(qlist), k):
                out.append(
                    MultiQueryPack(
                        image_sha256=sha,
                        jpeg_bytes=p0.jpeg_bytes,
                        orig_w=p0.orig_w,
                        orig_h=p0.orig_h,
                        queries=qlist[start : start + k],
                        source_name=p0.source_name,
                        filename=p0.filename,
                    )
                )
        else:
            out.append(
                MultiQueryPack(
                    image_sha256=sha,
                    jpeg_bytes=p0.jpeg_bytes,
                    orig_w=p0.orig_w,
                    orig_h=p0.orig_h,
                    queries=qlist[:k],
                    source_name=p0.source_name,
                    filename=p0.filename,
                )
            )
    return out


def _default_tokenize_instruction(text: str, vocab_size: int = 1024, max_len: int = 61) -> list[int]:
    words = text.lower().split()
    out: list[int] = []
    for w in words[:max_len]:
        digest = hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest()
        out.append((int.from_bytes(digest, "little") % max(vocab_size - 16, 1)) + 16)
    return out or [16]


def _find_hard_negative_crop_transform(
    orig_w: int,
    orig_h: int,
    gt_bbox_norm1000: Sequence[float],
    crop_w: int,
    crop_h: int,
    rng: Any | None = None,
    min_gap_px: float = 8.0,
    extra_avoid_bboxes: Sequence[Sequence[float]] | None = None,
) -> ZoomCropTransform | None:
    """Find a crop box on the same image disjoint from gt_bbox_norm1000 (and any duplicate-instruction bboxes)."""
    ow, oh = int(orig_w), int(orig_h)
    cw, ch = int(crop_w), int(crop_h)
    if ow <= cw and oh <= ch:
        return None
    avoid_boxes_px: list[tuple[float, float, float, float]] = []
    all_bxs: list[Sequence[float]] = [gt_bbox_norm1000]
    if extra_avoid_bboxes:
        all_bxs.extend(extra_avoid_bboxes)
    for bx in all_bxs:
        avoid_boxes_px.append(
            (
                (float(bx[0]) / 1000.0) * float(ow) - float(min_gap_px),
                (float(bx[1]) / 1000.0) * float(oh) - float(min_gap_px),
                (float(bx[2]) / 1000.0) * float(ow) + float(min_gap_px),
                (float(bx[3]) / 1000.0) * float(oh) + float(min_gap_px),
            )
        )
    gx0, gy0, gx1, gy1 = avoid_boxes_px[0]

    def _is_disjoint(x0: int, y0: int) -> bool:
        x1 = x0 + cw
        y1 = y0 + ch
        for ax0, ay0, ax1, ay1 in avoid_boxes_px:
            if not ((x1 <= ax0) or (x0 >= ax1) or (y1 <= ay0) or (y0 >= ay1)):
                return False
        return True

    max_x0 = max(0, ow - cw)
    max_y0 = max(0, oh - ch)
    # P0.3 fix: sample random disjoint crops (and shuffled 2x2 quadrants) BEFORE any deterministic fallback!
    quadrants: list[tuple[int, int]] = [
        (0, 0),
        (max_x0, 0),
        (0, max_y0),
        (max_x0, max_y0),
    ]
    candidates: list[tuple[int, int]] = []
    if rng is not None:
        # 24 uniform random positions across full valid interior + edges FIRST (kills (0,0) corner bias!).
        for _ in range(24):
            candidates.append((int(rng.randint(0, max_x0)), int(rng.randint(0, max_y0))))
        shuffled_q = list(quadrants)
        rng.shuffle(shuffled_q)
        candidates.extend(shuffled_q)
    else:
        # Deterministic fallback when rng is None: pick corners farthest from GT center first!
        gt_cx = 0.5 * (gx0 + gx1)
        gt_cy = 0.5 * (gy0 + gy1)
        quadrants.sort(
            key=lambda xy: ((xy[0] + 0.5 * cw - gt_cx) ** 2 + (xy[1] + 0.5 * ch - gt_cy) ** 2),
            reverse=True,
        )
        candidates.extend(quadrants)
    for x0, y0 in candidates:
        if _is_disjoint(x0, y0):
            cx_n = ((float(x0) + 0.5 * float(cw)) / float(max(ow, 1))) * 1000.0
            cy_n = ((float(y0) + 0.5 * float(ch)) / float(max(oh, 1))) * 1000.0
            return compute_zoom_crop_transform(
                orig_w=ow,
                orig_h=oh,
                center_x_norm1000=cx_n,
                center_y_norm1000=cy_n,
                crop_h=ch,
                crop_w=cw,
                jitter_x_px=0.0,
                jitter_y_px=0.0,
                clamp_to_bounds=True,
            )
    return None


def make_canonical_ref_key(image_sha256: str, stage: str, instruction_text: str) -> str:
    """Single canonical GRPO ref key shared by precompute, filter_packs, and lookup_batch."""
    dig = hashlib.blake2b(str(instruction_text).strip().encode("utf-8"), digest_size=8).hexdigest()
    return f"{str(image_sha256)}:{str(stage)}:{dig}"


def build_multiquery_pack_sample(
    pack: MultiQueryPack,
    stage: str = "stage1",
    pack_size_k: int = 8,
    tokenizer_fn: Callable[[str], list[int]] | None = None,
    max_text_tokens: int | None = None,
    jitter_px: float = 160.0,
    rng: Any | None = None,
    sigma_patches: float = 0.85,
    multiscale_prob: float = 0.0,
    multiscale_scale_range: tuple[float, float] = (0.45, 0.70),
    m1008_zoom_crop_prob: float = 0.0,
    m1008_zoom_scale_range: tuple[float, float] = (0.35, 0.50),
    m1008_zoom_min_dim: int = 1280,
    fovea_warp_prob: float = 0.0,
    fovea_alpha_range: tuple[float, float] = (5.0, 10.0),
    fovea_sigma_range: tuple[float, float] = (0.08, 0.14),
    stage2_offcenter_jitter_frac: float = 0.0,
    hard_negative_crop_prob: float = 0.0,
    stage1_hard_neg_on_full: bool = True,
    full_hard_negative_prob: float | None = None,
) -> dict[str, Any]:
    """Decode one MultiQueryPack into ONE image tensor + K static-shape query targets.

    - stage='stage1':
        - By default (multiscale_prob=0.0): aspect-preserving 512x896 letterbox overview.
        - With multiscale_prob>0.0 (Stage A v3 default ~0.45): mixes full-screen views with
          random mid-scale crops (0.35x..0.70x of full image around a sampled anchor query
          with random off-center shift) resized/letterboxed to 512x896 so the model learns
          the Mid-2x zoom pass natively. Queries outside the crop window are masked out.
    - stage='stage2': 1:1 native 416x512 foveated zoom crop centered around a sampled
      anchor query (so all queries 0..K-1 get zoom crops across epochs) with random
      +/-jitter_px offset (M=208, S=256). Queries outside the crop window are cleanly
      masked out (query_mask=0.0).
    When an image has fewer than K valid queries (or 0 valid after extreme jitter),
    tail slots are safely padded with a valid attention_mask template and
    query_mask=0.0 so softmax never produces NaN and tensor shapes remain 100% static.
    """
    geom = get_stage_a_v2_geometry(stage)
    k = int(pack_size_k)
    img_h, img_w = geom["image_h"], geom["image_w"]
    grid_h, grid_w = geom["grid_h"], geom["grid_w"]
    num_patches = geom["num_patches"]
    t_max = int(geom["max_text_tokens"] if max_text_tokens is None else max_text_tokens)
    seq_len = 2 + num_patches + 1 + t_max

    pil = decode_jpeg_bytes_to_pil(pack.jpeg_bytes)
    actual_w, actual_h = pil.size
    tok_fn = tokenizer_fn or (lambda txt: _default_tokenize_instruction(txt, vocab_size=1024, max_len=t_max))

    def _encode_q_ids(q: dict[str, Any]) -> dict[str, torch.Tensor]:
        tids = q.get("token_ids")
        if tids is None:
            tids = tok_fn(f"Locate UI element: {q['instruction']}")
        return build_static_lfm3_input_ids(
            list(tids),
            num_image_tokens=num_patches,
            max_text_tokens=t_max,
        )

    input_ids = torch.full((k, seq_len), LFM3_PAD_TOKEN_ID, dtype=torch.long)
    attention_mask = torch.zeros((k, seq_len), dtype=torch.long)
    last_token_idx = torch.zeros((k,), dtype=torch.long)
    pointer_idx = torch.zeros((k,), dtype=torch.long)
    gaussian_heatmap = torch.zeros((k, num_patches), dtype=torch.float32)
    subpatch_xy = torch.zeros((k, 2), dtype=torch.float32)
    target_bbox = torch.zeros((k, 4), dtype=torch.float32)
    target_point = torch.zeros((k, 2), dtype=torch.float32)
    query_mask = torch.zeros((k,), dtype=torch.float32)
    present_target = torch.zeros((k,), dtype=torch.float32)
    is_point_only = torch.zeros((k,), dtype=torch.bool)
    orig_wh = torch.full((k, 2), float(max(actual_w, 1)), dtype=torch.float32)
    orig_wh[:, 1] = float(max(actual_h, 1))
    view_w, view_h = actual_w, actual_h
    is_hard_negative = False

    # (built, bx, pt, present_val, is_pt_bool)
    valid_encoded: list[tuple[dict[str, torch.Tensor], list[float], list[float], float, bool]] = []
    valid_instructions: list[str] = []
    if is_stage1_preset(stage):
        use_m1008_zoom = False
        use_fovea_warp = False
        can_m1008_zoom = (
            stage == "stage1_m1008"
            and float(m1008_zoom_crop_prob) > 0.0
            and max(actual_w, actual_h) >= int(m1008_zoom_min_dim)
            and len(pack.queries) > 0
        )
        can_fovea = float(fovea_warp_prob) > 0.0 and len(pack.queries) > 0
        if can_m1008_zoom or can_fovea:
            p_zoom = float(m1008_zoom_crop_prob) if can_m1008_zoom else 0.0
            p_fovea = float(fovea_warp_prob) if can_fovea else 0.0
            u_aug = rng.random() if rng is not None else 0.0
            if can_m1008_zoom and (u_aug < p_zoom if rng is not None else p_zoom >= 1.0):
                use_m1008_zoom = True
            elif can_fovea and (u_aug < p_zoom + p_fovea if rng is not None else p_fovea >= 1.0):
                use_fovea_warp = True
        use_mid_crop = bool(use_m1008_zoom)
        # v12 P0-5 fix: decouple multiscale_prob and hard_negative_crop_prob from fovea_warp_prob
        # so Mid-2x crops and Stage-1 hard negatives stay active whenever requested.
        eff_ms_prob = float(multiscale_prob)
        eff_hn_prob_s1 = float(hard_negative_crop_prob)
        eff_full_hn_prob = eff_hn_prob_s1 if full_hard_negative_prob is None else float(full_hard_negative_prob)
        if not use_mid_crop and not use_fovea_warp and eff_ms_prob > 0.0 and len(pack.queries) > 0:
            if rng is not None:
                use_mid_crop = rng.random() < eff_ms_prob
            else:
                use_mid_crop = eff_ms_prob >= 1.0
        want_full_hn = False
        if (
            not use_mid_crop
            and not use_fovea_warp
            and stage1_hard_neg_on_full
            and eff_full_hn_prob > 0.0
            and len(pack.queries) > 0
        ):
            want_full_hn = (
                (rng.random() < eff_full_hn_prob)
                if rng is not None
                else (eff_full_hn_prob >= 1.0)
            )
            if want_full_hn:
                use_mid_crop = True
        if use_mid_crop:
            eff_range = m1008_zoom_scale_range if use_m1008_zoom else multiscale_scale_range
            s_lo, s_hi = float(eff_range[0]), float(eff_range[1])
            if s_lo > s_hi or s_lo <= 0.0 or s_hi > 1.0:
                raise ValueError(f"invalid multiscale_scale_range={eff_range!r}")
            anchor_idx = int(rng.randrange(len(pack.queries))) if (rng is not None and len(pack.queries) > 1) else 0
            anchor = pack.queries[anchor_idx]
            sc = float(rng.uniform(s_lo, s_hi)) if rng is not None else 0.5 * (s_lo + s_hi)
            cw = max(1, min(actual_w, int(round(float(actual_w) * sc))))
            ch = max(1, min(actual_h, int(round(float(actual_h) * sc))))
            if not use_m1008_zoom:
                # Aspect-match standard mid-zoom crops to target geometry so train matches eval_batched.py
                # (zero letterbox padding waste on ultrawide AR=3.556 screens).
                _tgt_ar = float(img_w) / float(max(img_h, 1))
                if cw * float(img_h) > ch * float(img_w):
                    cw = max(1, min(actual_w, int(round(ch * _tgt_ar))))
                else:
                    ch = max(1, min(actual_h, int(round(cw / _tgt_ar))))
            # Optional hard-negative crop on stage1 (disabled on explicit m1008_zoom positive crops).
            want_hn = bool(want_full_hn) and (not use_m1008_zoom)
            if (not use_m1008_zoom) and (not want_hn) and float(hard_negative_crop_prob) > 0.0 and anchor.get("bbox_norm1000") is not None:
                want_hn = (rng.random() < float(hard_negative_crop_prob)) if rng is not None else (float(hard_negative_crop_prob) >= 1.0)
            _dup_bxs_s1 = [
                q["bbox_norm1000"]
                for i_q, q in enumerate(pack.queries)
                if i_q != anchor_idx
                and q.get("bbox_norm1000") is not None
                and str(q.get("instruction", "")).strip().lower() == str(anchor.get("instruction", "")).strip().lower()
            ]
            hn_tf = _find_hard_negative_crop_transform(actual_w, actual_h, anchor["bbox_norm1000"], cw, ch, rng=rng, extra_avoid_bboxes=_dup_bxs_s1) if (want_hn and anchor.get("bbox_norm1000") is not None) else None
            if hn_tf is not None:
                is_hard_negative = True
                mid_tf = compute_mid_zoom_transform(
                    orig_w=actual_w,
                    orig_h=actual_h,
                    center_x_norm1000=((hn_tf.left + hn_tf.right) * 0.5 / float(max(actual_w, 1))) * 1000.0,
                    center_y_norm1000=((hn_tf.top + hn_tf.bottom) * 0.5 / float(max(actual_h, 1))) * 1000.0,
                    target_h=img_h,
                    target_w=img_w,
                    crop_w_override=cw,
                    crop_h_override=ch,
                    jitter_x_px=0.0,
                    jitter_y_px=0.0,
                )
                image_u8 = extract_mid_zoom_u8(pil, mid_tf)
                transform_meta = mid_tf
                view_w, view_h = int(mid_tf.crop_w), int(mid_tf.crop_h)
                # P0.3/P1.9 fix: evaluate ALL K pack queries against the hard-neg crop!
                valid_encoded.append((_encode_q_ids(anchor), [0.0, 0.0, 0.0, 0.0], [500.0, 500.0], 0.0, bool(anchor.get("is_point_only", False))))
                valid_instructions.append(str(anchor.get("instruction", "")))
                _other_qs = [q for i_q, q in enumerate(pack.queries) if i_q != anchor_idx]
                if rng is not None and len(_other_qs) > 1:
                    rng.shuffle(_other_qs)
                for q in _other_qs:
                    if len(valid_encoded) >= k:
                        break
                    q_pt = q["point_norm1000"]
                    q_bx = q.get("bbox_norm1000") or [q_pt[0], q_pt[1], q_pt[0], q_pt[1]]
                    qx_px = (float(q_pt[0]) / 1000.0) * float(mid_tf.orig_w)
                    qy_px = (float(q_pt[1]) / 1000.0) * float(mid_tf.orig_h)
                    bx0_px = (float(q_bx[0]) / 1000.0) * float(mid_tf.orig_w)
                    by0_px = (float(q_bx[1]) / 1000.0) * float(mid_tf.orig_h)
                    bx1_px = (float(q_bx[2]) / 1000.0) * float(mid_tf.orig_w)
                    by1_px = (float(q_bx[3]) / 1000.0) * float(mid_tf.orig_h)
                    inside = (float(mid_tf.crop_x0) <= qx_px <= float(mid_tf.crop_x1) and float(mid_tf.crop_y0) <= qy_px <= float(mid_tf.crop_y1))
                    disjoint = (bx1_px <= float(mid_tf.crop_x0)) or (bx0_px >= float(mid_tf.crop_x1)) or (by1_px <= float(mid_tf.crop_y0)) or (by0_px >= float(mid_tf.crop_y1))
                    if inside:
                        mx, my = orig_norm1000_to_mid_zoom_norm1000(q_pt[0], q_pt[1], mid_tf, clamp=True)
                        bx, _ = orig_bbox_norm1000_to_mid_zoom_norm1000(q_bx, mid_tf, clamp=True)
                        valid_encoded.append((_encode_q_ids(q), bx, [mx, my], 1.0, bool(q.get("is_point_only", False))))
                        valid_instructions.append(str(q.get("instruction", "")))
                    elif disjoint:
                        valid_encoded.append((_encode_q_ids(q), [0.0, 0.0, 0.0, 0.0], [500.0, 500.0], 0.0, bool(q.get("is_point_only", False))))
                        valid_instructions.append(str(q.get("instruction", "")))
            else:
                # Off-center jitter keeps anchor (and full GT bbox on m1008_zoom) strictly inside crop with margin.
                if use_m1008_zoom and anchor.get("bbox_norm1000") is not None:
                    abx = anchor["bbox_norm1000"]
                    ax0 = (float(abx[0]) / 1000.0) * float(actual_w)
                    ay0 = (float(abx[1]) / 1000.0) * float(actual_h)
                    ax1 = (float(abx[2]) / 1000.0) * float(actual_w)
                    ay1 = (float(abx[3]) / 1000.0) * float(actual_h)
                    acx = (float(anchor["point_norm1000"][0]) / 1000.0) * float(actual_w)
                    acy = (float(anchor["point_norm1000"][1]) / 1000.0) * float(actual_h)
                    margin_x = min(0.08 * float(cw), max(0.0, 0.5 * (float(cw) - (ax1 - ax0)) - 1.0))
                    margin_y = min(0.08 * float(ch), max(0.0, 0.5 * (float(ch) - (ay1 - ay0)) - 1.0))
                    # Ensure crop [cx - cw/2, cx + cw/2] contains [ax0 - margin_x, ax1 + margin_x]
                    cx_lo = (ax1 + margin_x) - 0.5 * float(cw)
                    cx_hi = (ax0 - margin_x) + 0.5 * float(cw)
                    cy_lo = (ay1 + margin_y) - 0.5 * float(ch)
                    cy_hi = (ay0 - margin_y) + 0.5 * float(ch)
                    if cx_lo > cx_hi:
                        cx_lo = cx_hi = 0.5 * (ax0 + ax1)
                    if cy_lo > cy_hi:
                        cy_lo = cy_hi = 0.5 * (ay0 + ay1)
                    jx_lo = max(-0.40 * float(cw), cx_lo - acx)
                    jx_hi = min(0.40 * float(cw), cx_hi - acx)
                    jy_lo = max(-0.40 * float(ch), cy_lo - acy)
                    jy_hi = min(0.40 * float(ch), cy_hi - acy)
                    if jx_lo > jx_hi:
                        jx = 0.5 * (jx_lo + jx_hi)
                    else:
                        jx = float(rng.uniform(jx_lo, jx_hi)) if rng is not None else 0.0
                    if jy_lo > jy_hi:
                        jy = 0.5 * (jy_lo + jy_hi)
                    else:
                        jy = float(rng.uniform(jy_lo, jy_hi)) if rng is not None else 0.0
                else:
                    max_jx = 0.40 * float(cw)
                    max_jy = 0.40 * float(ch)
                    if rng is not None:
                        jx = float(rng.uniform(-max_jx, max_jx))
                        jy = float(rng.uniform(-max_jy, max_jy))
                    else:
                        jx = 0.0
                        jy = 0.0
                mid_tf = compute_mid_zoom_transform(
                    orig_w=actual_w,
                    orig_h=actual_h,
                    center_x_norm1000=anchor["point_norm1000"][0],
                    center_y_norm1000=anchor["point_norm1000"][1],
                    target_h=img_h,
                    target_w=img_w,
                    crop_w_override=cw,
                    crop_h_override=ch,
                    jitter_x_px=jx,
                    jitter_y_px=jy,
                )
                image_u8 = extract_mid_zoom_u8(pil, mid_tf)
                transform_meta = mid_tf
                view_w, view_h = int(mid_tf.crop_w), int(mid_tf.crop_h)
                _other_qs = [q for i, q in enumerate(pack.queries) if i != anchor_idx]
                if rng is not None and len(_other_qs) > 1:
                    rng.shuffle(_other_qs)
                ordered_queries = [anchor] + _other_qs
                for q in ordered_queries:
                    if len(valid_encoded) >= k:
                        break
                    # Check bounds strictly in crop pixel space BEFORE letterboxing so padded margins never admit out-of-crop targets.
                    qx_px = (float(q["point_norm1000"][0]) / 1000.0) * float(mid_tf.orig_w)
                    qy_px = (float(q["point_norm1000"][1]) / 1000.0) * float(mid_tf.orig_h)
                    if not (float(mid_tf.crop_x0) <= qx_px <= float(mid_tf.crop_x1) and float(mid_tf.crop_y0) <= qy_px <= float(mid_tf.crop_y1)):
                        continue
                    mx, my = orig_norm1000_to_mid_zoom_norm1000(q["point_norm1000"][0], q["point_norm1000"][1], mid_tf, clamp=True)
                    bx, _ = orig_bbox_norm1000_to_mid_zoom_norm1000(q["bbox_norm1000"], mid_tf, clamp=True)
                    valid_encoded.append((_encode_q_ids(q), bx, [mx, my], 1.0, bool(q.get("is_point_only", False))))
                    valid_instructions.append(str(q.get("instruction", "")))
        elif use_fovea_warp:
            from stage_a.foveafocus import sample_training_fovea_warp

            anchor_idx = int(rng.randrange(len(pack.queries))) if (rng is not None and len(pack.queries) > 1) else 0
            anchor = pack.queries[anchor_idx]
            fw = sample_training_fovea_warp(
                orig_w=actual_w,
                orig_h=actual_h,
                anchor_point_norm1000=anchor["point_norm1000"],
                target_w=img_w,
                target_h=img_h,
                rng=rng,
                alpha_range=fovea_alpha_range,
                sigma_range=fovea_sigma_range,
            )
            image_u8 = fw.apply_to_u8(pil)
            transform_meta = fw
            # P0-3a fix: warped bboxes live in warped letterbox canvas (img_w x img_h) and MUST include anchor!
            view_w, view_h = int(img_w), int(img_h)
            other_qs = [q for i_q, q in enumerate(pack.queries) if i_q != anchor_idx]
            if k <= 1:
                s1_qs = [anchor]
            elif rng is not None and len(other_qs) > (k - 1):
                s1_qs = [anchor] + rng.sample(other_qs, k - 1)
            else:
                s1_qs = [anchor] + other_qs[: k - 1]
            for q in s1_qs:
                bx = fw.orig_bbox_norm1000_to_warped_lb_norm1000(q["bbox_norm1000"])
                px, py = fw.orig_norm1000_to_warped_lb_norm1000(q["point_norm1000"][0], q["point_norm1000"][1])
                valid_encoded.append((_encode_q_ids(q), bx, [px, py], 1.0, bool(q.get("is_point_only", False))))
                valid_instructions.append(str(q.get("instruction", "")))
        else:
            image_u8, lb_tf = letterbox_image_to_u8(pil, target_h=img_h, target_w=img_w)
            transform_meta = lb_tf
            s1_qs = rng.sample(pack.queries, k) if (rng is not None and len(pack.queries) > k) else pack.queries[:k]
            for q in s1_qs:
                bx = orig_bbox_norm1000_to_letterbox_norm1000(q["bbox_norm1000"], lb_tf)
                px, py = orig_norm1000_to_letterbox_norm1000(q["point_norm1000"][0], q["point_norm1000"][1], lb_tf)
                valid_encoded.append((_encode_q_ids(q), bx, [px, py], 1.0, bool(q.get("is_point_only", False))))
                valid_instructions.append(str(q.get("instruction", "")))
    else:
        if rng is not None and len(pack.queries) > 1:
            anchor_idx = int(rng.randrange(len(pack.queries)))
        else:
            anchor_idx = 0
        anchor = pack.queries[anchor_idx]
        want_hn = False
        if float(hard_negative_crop_prob) > 0.0 and anchor.get("bbox_norm1000") is not None:
            want_hn = (rng.random() < float(hard_negative_crop_prob)) if rng is not None else (float(hard_negative_crop_prob) >= 1.0)
        _dup_bxs_s2 = [
            q["bbox_norm1000"]
            for i_q, q in enumerate(pack.queries)
            if i_q != anchor_idx
            and q.get("bbox_norm1000") is not None
            and str(q.get("instruction", "")).strip().lower() == str(anchor.get("instruction", "")).strip().lower()
        ]
        hn_tf = _find_hard_negative_crop_transform(actual_w, actual_h, anchor["bbox_norm1000"], img_w, img_h, rng=rng, extra_avoid_bboxes=_dup_bxs_s2) if want_hn else None
        if hn_tf is not None:
            is_hard_negative = True
            zc_tf = hn_tf
            crop_pil = extract_zoom_crop_pil(pil, zc_tf)
            arr = np.asarray(crop_pil, dtype=np.uint8)
            image_u8 = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()
            transform_meta = zc_tf
            view_w, view_h = int(zc_tf.crop_w), int(zc_tf.crop_h)
            # P0.3/P1.9 fix: evaluate ALL K pack queries against the hard-neg crop!
            valid_encoded.append((_encode_q_ids(anchor), [0.0, 0.0, 0.0, 0.0], [500.0, 500.0], 0.0, bool(anchor.get("is_point_only", False))))
            valid_instructions.append(str(anchor.get("instruction", "")))
            _other_qs = [q for i_q, q in enumerate(pack.queries) if i_q != anchor_idx]
            if rng is not None and len(_other_qs) > 1:
                rng.shuffle(_other_qs)
            for q in _other_qs:
                if len(valid_encoded) >= k:
                    break
                q_pt = q["point_norm1000"]
                q_bx = q.get("bbox_norm1000") or [q_pt[0], q_pt[1], q_pt[0], q_pt[1]]
                raw_px, raw_py = orig_norm1000_to_zoom_norm1000(q_pt[0], q_pt[1], zc_tf, clamp=False)
                bx0_px = (float(q_bx[0]) / 1000.0) * float(actual_w)
                by0_px = (float(q_bx[1]) / 1000.0) * float(actual_h)
                bx1_px = (float(q_bx[2]) / 1000.0) * float(actual_w)
                by1_px = (float(q_bx[3]) / 1000.0) * float(actual_h)
                inside = 0.0 <= raw_px <= 1000.0 and 0.0 <= raw_py <= 1000.0
                disjoint = (bx1_px <= float(zc_tf.left)) or (bx0_px >= float(zc_tf.right)) or (by1_px <= float(zc_tf.top)) or (by0_px >= float(zc_tf.bottom))
                if inside:
                    bx, _ = orig_bbox_norm1000_to_zoom_norm1000(q_bx, zc_tf, clamp=True)
                    valid_encoded.append((_encode_q_ids(q), bx, [raw_px, raw_py], 1.0, bool(q.get("is_point_only", False))))
                    valid_instructions.append(str(q.get("instruction", "")))
                elif disjoint:
                    valid_encoded.append((_encode_q_ids(q), [0.0, 0.0, 0.0, 0.0], [500.0, 500.0], 0.0, bool(q.get("is_point_only", False))))
                    valid_instructions.append(str(q.get("instruction", "")))
        else:
            # Stage A v4: +/- off-center zoom-crop jitter fraction (e.g. 0.35 -> +/- 35% of crop w/h).
            eff_jx = max(float(jitter_px), float(stage2_offcenter_jitter_frac) * float(img_w))
            eff_jy = max(float(jitter_px), float(stage2_offcenter_jitter_frac) * float(img_h))
            if rng is not None:
                jx = float(rng.uniform(-eff_jx, eff_jx)) if eff_jx > 0 else 0.0
                jy = float(rng.uniform(-eff_jy, eff_jy)) if eff_jy > 0 else 0.0
            else:
                jx = 0.0
                jy = 0.0
            zc_tf = compute_zoom_crop_transform(
                actual_w,
                actual_h,
                center_x_norm1000=anchor["point_norm1000"][0],
                center_y_norm1000=anchor["point_norm1000"][1],
                crop_h=img_h,
                crop_w=img_w,
                jitter_x_px=jx,
                jitter_y_px=jy,
                clamp_to_bounds=True,
            )
            crop_pil = extract_zoom_crop_pil(pil, zc_tf)
            arr = np.asarray(crop_pil, dtype=np.uint8)
            image_u8 = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()
            transform_meta = zc_tf
            view_w, view_h = int(zc_tf.crop_w), int(zc_tf.crop_h)
            # Keep anchor ordered first if inside crop, then remaining in-crop queries.
            _other_qs = [q for i, q in enumerate(pack.queries) if i != anchor_idx]
            if rng is not None and len(_other_qs) > 1:
                rng.shuffle(_other_qs)
            ordered_queries = [anchor] + _other_qs
            for q in ordered_queries:
                if len(valid_encoded) >= k:
                    break
                raw_px, raw_py = orig_norm1000_to_zoom_norm1000(
                    q["point_norm1000"][0], q["point_norm1000"][1], zc_tf, clamp=False
                )
                if not (0.0 <= raw_px <= 1000.0 and 0.0 <= raw_py <= 1000.0):
                    continue
                bx, _ = orig_bbox_norm1000_to_zoom_norm1000(q["bbox_norm1000"], zc_tf, clamp=True)
                valid_encoded.append((_encode_q_ids(q), bx, [raw_px, raw_py], 1.0, bool(q.get("is_point_only", False))))
                valid_instructions.append(str(q.get("instruction", "")))

    orig_wh[:, 0] = float(max(view_w, 1))
    orig_wh[:, 1] = float(max(view_h, 1))

    for slot, (built, bx, pt, pres_val, is_pt_val) in enumerate(valid_encoded[:k]):
        input_ids[slot] = built["input_ids"]
        attention_mask[slot] = built["attention_mask"]
        last_token_idx[slot] = built["last_token_idx"]
        hm, pidx, sub = build_gaussian_heatmap(
            pt[0], pt[1], grid_h=grid_h, grid_w=grid_w, sigma_patches=sigma_patches
        )
        pointer_idx[slot] = pidx
        gaussian_heatmap[slot] = hm
        subpatch_xy[slot] = sub
        target_bbox[slot] = torch.tensor(bx, dtype=torch.float32)
        target_point[slot] = torch.tensor(pt, dtype=torch.float32)
        query_mask[slot] = 1.0
        present_target[slot] = float(pres_val)
        is_point_only[slot] = bool(is_pt_val)

    # Fill padded tail slots with safe valid template ids so attention_mask is NEVER all-zero
    # (prevents softmax NaN even when valid_encoded is empty under extreme jitter).
    if valid_encoded:
        tmpl = valid_encoded[0][0]
    else:
        tmpl = build_static_lfm3_input_ids(
            [16],
            num_image_tokens=num_patches,
            max_text_tokens=t_max,
        )
    for slot in range(len(valid_encoded), k):
        input_ids[slot] = tmpl["input_ids"]
        attention_mask[slot] = tmpl["attention_mask"]
        last_token_idx[slot] = tmpl["last_token_idx"]
        gaussian_heatmap[slot, 0] = 1.0

    return {
        "image_u8": image_u8,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "last_token_idx": last_token_idx,
        "pointer_idx": pointer_idx,
        "gaussian_heatmap": gaussian_heatmap,
        "subpatch_xy": subpatch_xy,
        "target_bbox_norm1000": target_bbox,
        "target_point_norm1000": target_point,
        "query_mask": query_mask,
        "present_target": present_target,
        "is_point_only": is_point_only,
        "orig_wh": orig_wh,
        "is_hard_negative": is_hard_negative,
        "num_valid_queries": len(valid_encoded),
        "query_instructions": (valid_instructions[:k] + [""] * max(0, k - len(valid_instructions)))[:k],
        "stage": stage,
        "transform": transform_meta,
    }


def build_grouped_tile_routing_batch(
    pack: MultiQueryPack,
    stage: str = "stage1",
    query_idx: int = 0,
    max_tiles: int = 4,
    tokenizer_fn: Callable[[str], list[int]] | None = None,
    max_text_tokens: int | None = None,
    rng: Any | None = None,
    sigma_patches: float = 0.85,
) -> dict[str, Any]:
    """Build a grouped sibling-tile batch from ONE screenshot for listwise tile-router training.

    Uses aspect-aware grid (`1x3/1x4` ultrawide, `2x2` QHD/<=6M, `3x3` 4K/5K) and selects up to
    `max_tiles` (default 4) sibling tiles guaranteed to include GT-containing positive tile(s)
    AND disjoint negative sibling tile(s) whenever available, shuffled uniformly (zero (0,0) bias).
    """
    geom = get_stage_a_v2_geometry(stage)
    img_h, img_w = geom["image_h"], geom["image_w"]
    grid_h, grid_w = geom["grid_h"], geom["grid_w"]
    num_patches = geom["num_patches"]
    t_max = int(geom["max_text_tokens"] if max_text_tokens is None else max_text_tokens)
    seq_len = 2 + num_patches + 1 + t_max

    pil = decode_jpeg_bytes_to_pil(pack.jpeg_bytes)
    ow, oh = pil.size
    q = pack.queries[int(query_idx) % max(len(pack.queries), 1)]
    bx_norm = q.get("bbox_norm1000") or [
        q["point_norm1000"][0],
        q["point_norm1000"][1],
        q["point_norm1000"][0],
        q["point_norm1000"][1],
    ]
    gx0 = float(bx_norm[0]) / 1000.0 * float(ow)
    gy0 = float(bx_norm[1]) / 1000.0 * float(oh)
    gx1 = float(bx_norm[2]) / 1000.0 * float(ow)
    gy1 = float(bx_norm[3]) / 1000.0 * float(oh)
    gpx = float(q["point_norm1000"][0]) / 1000.0 * float(ow)
    gpy = float(q["point_norm1000"][1]) / 1000.0 * float(oh)

    # Always generate at least a 2x2 sibling grid for contrastive tile-router supervision
    # (or 1x3/1x4 on ultrawide, 3x3 on 4K/5K).
    aspect = float(ow) / float(max(oh, 1))
    area = ow * oh
    if aspect > 2.2:
        target_aspect = float(img_w) / float(max(img_h, 1))
        tw = max(1, min(ow, int(round(float(oh) * target_aspect))))
        n_cols = 4 if area >= 6_000_000 else 3
        xs = [int(round(float(ow - tw) * float(c) / float(n_cols - 1))) for c in range(n_cols)]
        all_tiles = [(x0, 0, x0 + tw, oh) for x0 in xs]
        tile_grid = f"1x{n_cols}"
    elif area >= 6_000_000:
        tw = max(1, min(ow, int(round(float(ow) * 0.40))))
        th = max(1, min(oh, int(round(float(oh) * 0.40))))
        xs = [int(round(float(ow - tw) * float(c) / 2.0)) for c in range(3)]
        ys = [int(round(float(oh - th) * float(r) / 2.0)) for r in range(3)]
        all_tiles = [(x0, y0, x0 + tw, y0 + th) for y0 in ys for x0 in xs]
        tile_grid = "3x3"
    else:
        tw = max(1, min(ow, int(round(float(ow) * 0.60))))
        th = max(1, min(oh, int(round(float(oh) * 0.60))))
        x_hi, y_hi = max(0, ow - tw), max(0, oh - th)
        all_tiles = [(0, 0, tw, th), (x_hi, 0, x_hi + tw, th), (0, y_hi, tw, y_hi + th), (x_hi, y_hi, x_hi + tw, y_hi + th)]
        tile_grid = "2x2"

    pos_tiles: list[tuple[int, int, int, int]] = []
    neg_tiles: list[tuple[int, int, int, int]] = []
    for tb in all_tiles:
        tx0, ty0, tx1, ty1 = tb
        overlaps = (
            (gx1 > tx0 and gx0 < tx1 and gy1 > ty0 and gy0 < ty1)
            if (gx1 > gx0 and gy1 > gy0)
            else (tx0 <= gpx <= tx1 and ty0 <= gpy <= ty1)
        )
        if overlaps:
            pos_tiles.append(tb)
        else:
            neg_tiles.append(tb)

    t_cap = max(2, int(max_tiles))
    if rng is not None:
        pos_shuf = list(pos_tiles)
        neg_shuf = list(neg_tiles)
        rng.shuffle(pos_shuf)
        rng.shuffle(neg_shuf)
    else:
        pos_shuf, neg_shuf = list(pos_tiles), list(neg_tiles)

    chosen_tiles: list[tuple[tuple[int, int, int, int], float]] = []
    if pos_shuf and neg_shuf:
        n_pos = min(len(pos_shuf), max(1, t_cap // 2))
        for tb in pos_shuf[:n_pos]:
            chosen_tiles.append((tb, 1.0))
        for tb in neg_shuf[: max(0, t_cap - len(chosen_tiles))]:
            chosen_tiles.append((tb, 0.0))
        # Backfill if fewer negs than needed
        for tb in pos_shuf[n_pos:]:
            if len(chosen_tiles) >= t_cap:
                break
            chosen_tiles.append((tb, 1.0))
    else:
        pool = [(tb, 1.0) for tb in pos_shuf] + [(tb, 0.0) for tb in neg_shuf]
        chosen_tiles = pool[:t_cap]
    if rng is not None:
        rng.shuffle(chosen_tiles)

    tok_fn = tokenizer_fn or (lambda txt: _default_tokenize_instruction(txt, vocab_size=1024, max_len=t_max))
    tids = q.get("token_ids")
    if tids is None:
        tids = tok_fn(f"Locate UI element: {q['instruction']}")
    built = build_static_lfm3_input_ids(list(tids), num_image_tokens=num_patches, max_text_tokens=t_max)

    n_real = len(chosen_tiles)
    # STATIC XLA SHAPE INVARIANT: always emit fixed `t_cap` (default T=4) slots across ALL
    # aspect ratios (e.g. 1x3 ultrawide is padded to T=4 with tile_valid_mask=[1,1,1,0]).
    images_u8 = torch.zeros((t_cap, 3, img_h, img_w), dtype=torch.uint8)
    input_ids = built["input_ids"].unsqueeze(0).expand(t_cap, seq_len).clone()
    attention_mask = built["attention_mask"].unsqueeze(0).expand(t_cap, seq_len).clone()
    last_token_idx = built["last_token_idx"].unsqueeze(0).expand(t_cap).clone()
    tile_contains_gt = torch.zeros((t_cap,), dtype=torch.float32)
    tile_valid_mask = torch.zeros((t_cap,), dtype=torch.float32)
    tile_boxes_px = torch.zeros((t_cap, 4), dtype=torch.float32)
    target_bbox = torch.zeros((t_cap, 4), dtype=torch.float32)
    target_point = torch.full((t_cap, 2), 500.0, dtype=torch.float32)
    gaussian_heatmap = torch.zeros((t_cap, num_patches), dtype=torch.float32)
    gaussian_heatmap[:, 0] = 1.0
    subpatch_xy = torch.zeros((t_cap, 2), dtype=torch.float32)
    pointer_idx = torch.zeros((t_cap,), dtype=torch.long)
    orig_wh = torch.ones((t_cap, 2), dtype=torch.float32)
    sample_weight = torch.zeros((t_cap,), dtype=torch.float32)
    is_point_only = torch.full((t_cap,), bool(q.get("is_point_only", False)), dtype=torch.bool)

    for idx, ((tx0, ty0, tx1, ty1), label) in enumerate(chosen_tiles[:t_cap]):
        crop = pil.crop((tx0, ty0, tx1, ty1))
        im_u8, lb_tf = letterbox_image_to_u8(crop, target_h=img_h, target_w=img_w)
        images_u8[idx] = im_u8
        tile_valid_mask[idx] = 1.0
        sample_weight[idx] = 1.0
        tile_contains_gt[idx] = label
        tile_boxes_px[idx] = torch.tensor([float(tx0), float(ty0), float(tx1), float(ty1)], dtype=torch.float32)
        tw_f, th_f = float(max(1, tx1 - tx0)), float(max(1, ty1 - ty0))
        orig_wh[idx] = torch.tensor([tw_f, th_f], dtype=torch.float32)
        if label > 0.5:
            # Map GT point/bbox from original screenshot into tile-local -> letterbox norm1000.
            px_loc = max(0.0, min(1000.0, ((float(q["point_norm1000"][0]) / 1000.0 * float(ow)) - float(tx0)) / tw_f * 1000.0))
            py_loc = max(0.0, min(1000.0, ((float(q["point_norm1000"][1]) / 1000.0 * float(oh)) - float(ty0)) / th_f * 1000.0))
            bx_loc = _clamp_bbox_norm1000(
                (gx0 - float(tx0)) / tw_f * 1000.0,
                (gy0 - float(ty0)) / th_f * 1000.0,
                (gx1 - float(tx0)) / tw_f * 1000.0,
                (gy1 - float(ty0)) / th_f * 1000.0,
            )
            lx, ly = orig_norm1000_to_letterbox_norm1000(px_loc, py_loc, lb_tf)
            lbx = orig_bbox_norm1000_to_letterbox_norm1000(bx_loc, lb_tf)
            target_point[idx] = torch.tensor([lx, ly], dtype=torch.float32)
            target_bbox[idx] = torch.tensor(lbx, dtype=torch.float32)
            hm, pidx, sub = build_gaussian_heatmap(lx, ly, grid_h=grid_h, grid_w=grid_w, sigma_patches=sigma_patches)
            gaussian_heatmap[idx] = hm
            pointer_idx[idx] = pidx
            subpatch_xy[idx] = sub

    valid_b = tile_valid_mask > 0.5
    has_pair = bool(((tile_contains_gt > 0.5) & valid_b).any().item() and ((tile_contains_gt < 0.5) & valid_b).any().item())
    return {
        "images_u8": images_u8,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "last_token_idx": last_token_idx,
        "pointer_idx": pointer_idx,
        "gaussian_heatmap": gaussian_heatmap,
        "subpatch_xy": subpatch_xy,
        "target_bbox_norm1000": target_bbox,
        "target_point_norm1000": target_point,
        "present_target": tile_contains_gt.clone(),
        "tile_contains_gt": tile_contains_gt,
        "tile_valid_mask": tile_valid_mask,
        "tile_boxes_px": tile_boxes_px,
        "num_valid_tiles": min(n_real, t_cap),
        "orig_wh": orig_wh,
        "sample_weight": sample_weight,
        "is_point_only": is_point_only,
        "has_contrastive_pair": has_pair,
        "tile_grid": tile_grid,
        "tile_src_size": (ow, oh),
        "stage": stage,
    }


def pack_tile_routing_siblings(
    gb: dict[str, Any],
    pack: MultiQueryPack,
    *,
    primary_query_idx: int,
    pack_k: int,
    stage: str = "stage1",
    tokenizer_fn: Callable[[str], list[int]] | None = None,
    max_text_tokens: int | None = None,
    allow_hard_neg_siblings: bool = False,
    rng: Any | None = None,
    sigma_patches: float = 0.85,
    decoded_size: tuple[int, int] | None = None,
) -> dict[str, torch.Tensor]:
    """Pack sibling queries from the SAME screenshot into tile-routing query slots 1..pack_k-1.

    Slot 0 of every tile ALWAYS holds the primary routing query from `gb` so listwise
    tile-routing loss extraction `present_logit.reshape(-1, pack_k)[:n_tile_slots, 0]`
    remains exact. Slots 1..pack_k-1 are filled with:
      1. Distinct in-tile positive sibling queries (present_target=1, sample_weight=1)
      2. Distinct disjoint hard-negative sibling queries (if allow_hard_neg_siblings=True)
      3. Zero-masked dummy pad slots only when no eligible siblings remain (static XLA shape).
    """
    k = int(pack_k)
    if k < 1:
        raise ValueError(f"pack_k must be >= 1, got {pack_k}")
    t_fixed = int(gb["input_ids"].shape[0])
    seq_len = int(gb["input_ids"].shape[1])
    num_p = int(gb["gaussian_heatmap"].shape[1])
    if k == 1:
        return {
            "input_ids": gb["input_ids"],
            "attention_mask": gb["attention_mask"],
            "last_token_idx": gb["last_token_idx"],
            "pointer_idx": gb["pointer_idx"],
            "gaussian_heatmap": gb["gaussian_heatmap"],
            "subpatch_xy": gb["subpatch_xy"],
            "target_bbox_norm1000": gb["target_bbox_norm1000"],
            "target_point_norm1000": gb["target_point_norm1000"],
            "sample_weight": gb["sample_weight"],
            "present_target": gb["present_target"],
            "is_point_only": gb["is_point_only"],
            "orig_wh": gb["orig_wh"],
        }

    geom = get_stage_a_v2_geometry(stage)
    img_h, img_w = int(geom["image_h"]), int(geom["image_w"])
    grid_h, grid_w = int(geom["grid_h"]), int(geom["grid_w"])
    inferred_t_max = seq_len - (2 + num_p + 1)
    if max_text_tokens is not None:
        t_max = int(max_text_tokens)
        if 2 + num_p + 1 + t_max != seq_len:
            raise ValueError(
                f"pack_tile_routing_siblings max_text_tokens={t_max} conflicts with gb seq_len={seq_len} (num_patches={num_p})"
            )
    elif inferred_t_max > 0:
        t_max = inferred_t_max
    else:
        t_max = int(geom["max_text_tokens"])
    src_wh = decoded_size if decoded_size is not None else gb.get("tile_src_size")
    if src_wh is not None and len(src_wh) == 2:
        ow, oh = float(max(int(src_wh[0]), 1)), float(max(int(src_wh[1]), 1))
    else:
        ow, oh = float(max(int(pack.orig_w), 1)), float(max(int(pack.orig_h), 1))
    tok_fn = tokenizer_fn or (lambda txt: _default_tokenize_instruction(txt, vocab_size=1024, max_len=t_max))

    prim_idx = int(primary_query_idx) % max(len(pack.queries), 1)
    sib_indices = [i for i in range(len(pack.queries)) if i != prim_idx]
    if rng is not None and len(sib_indices) > 1:
        rng.shuffle(sib_indices)

    # Pre-tokenize sibling queries once per tile-routing group.
    sib_built: dict[int, dict[str, torch.Tensor]] = {}
    sib_boxes_px: dict[int, tuple[float, float, float, float, float, float, bool]] = {}
    for si in sib_indices:
        sq = pack.queries[si]
        pt = sq["point_norm1000"]
        px0 = float(pt[0]) / 1000.0 * ow
        py0 = float(pt[1]) / 1000.0 * oh
        bx = sq.get("bbox_norm1000") or [pt[0], pt[1], pt[0], pt[1]]
        gx0 = float(bx[0]) / 1000.0 * ow
        gy0 = float(bx[1]) / 1000.0 * oh
        gx1 = float(bx[2]) / 1000.0 * ow
        gy1 = float(bx[3]) / 1000.0 * oh
        is_box = (gx1 > gx0) and (gy1 > gy0)
        sib_boxes_px[si] = (gx0, gy0, gx1, gy1, px0, py0, is_box)

    def _get_built(si: int) -> dict[str, torch.Tensor]:
        b = sib_built.get(si)
        if b is None:
            sq = pack.queries[si]
            tids = sq.get("token_ids")
            if tids is None:
                tids = tok_fn(f"Locate UI element: {sq['instruction']}")
            b = build_static_lfm3_input_ids(list(tids), num_image_tokens=num_p, max_text_tokens=t_max)
            sib_built[si] = b
        return b

    ids_out: list[torch.Tensor] = []
    amask_out: list[torch.Tensor] = []
    last_out: list[torch.Tensor] = []
    ptr_out: list[torch.Tensor] = []
    hm_out: list[torch.Tensor] = []
    sub_out: list[torch.Tensor] = []
    tbx_out: list[torch.Tensor] = []
    tpt_out: list[torch.Tensor] = []
    sw_out: list[torch.Tensor] = []
    pres_out: list[torch.Tensor] = []
    po_out: list[torch.Tensor] = []
    owh_out: list[torch.Tensor] = []

    pad_k = k - 1
    tile_valid = gb["tile_valid_mask"]
    tile_boxes = gb["tile_boxes_px"]
    for ti in range(t_fixed):
        t_ids = gb["input_ids"][ti : ti + 1].expand(k, seq_len).clone()
        t_amask = gb["attention_mask"][ti : ti + 1].expand(k, seq_len).clone()
        t_last = gb["last_token_idx"][ti : ti + 1].expand(k).clone()
        t_ptr = torch.cat([gb["pointer_idx"][ti : ti + 1], torch.zeros((pad_k,), dtype=torch.long)], dim=0)
        t_hm = torch.zeros((k, num_p), dtype=torch.float32)
        t_hm[0] = gb["gaussian_heatmap"][ti]
        t_hm[1:, 0] = 1.0
        t_sub = torch.cat([gb["subpatch_xy"][ti : ti + 1], torch.zeros((pad_k, 2), dtype=torch.float32)], dim=0)
        t_tbx = torch.cat([gb["target_bbox_norm1000"][ti : ti + 1], torch.zeros((pad_k, 4), dtype=torch.float32)], dim=0)
        t_tpt = torch.cat([gb["target_point_norm1000"][ti : ti + 1], torch.full((pad_k, 2), 500.0, dtype=torch.float32)], dim=0)
        t_sw = torch.cat([gb["sample_weight"][ti : ti + 1], torch.zeros((pad_k,), dtype=torch.float32)], dim=0)
        t_pres = torch.cat([gb["present_target"][ti : ti + 1], torch.zeros((pad_k,), dtype=torch.float32)], dim=0)
        t_po = torch.cat([gb["is_point_only"][ti : ti + 1], torch.ones((pad_k,), dtype=torch.bool)], dim=0)
        t_owh = gb["orig_wh"][ti : ti + 1].expand(k, 2).clone()

        if float(tile_valid[ti].item()) > 0.5 and sib_indices:
            tx0, ty0, tx1, ty1 = [float(v) for v in tile_boxes[ti].tolist()]
            tw_i = max(1, int(round(tx1 - tx0)))
            th_i = max(1, int(round(ty1 - ty0)))
            tw_f, th_f = float(tw_i), float(th_i)
            pos_sibs: list[int] = []
            neg_sibs: list[int] = []
            for si in sib_indices:
                gx0, gy0, gx1, gy1, px0, py0, is_box = sib_boxes_px[si]
                overlaps = (gx1 > tx0 and gx0 < tx1 and gy1 > ty0 and gy0 < ty1) if is_box else (tx0 <= px0 <= tx1 and ty0 <= py0 <= ty1)
                if overlaps:
                    pos_sibs.append(si)
                elif allow_hard_neg_siblings:
                    neg_sibs.append(si)
            chosen = [(si, True) for si in pos_sibs[:pad_k]]
            if len(chosen) < pad_k and neg_sibs:
                chosen.extend((si, False) for si in neg_sibs[: pad_k - len(chosen)])
            if chosen:
                lb_tf = compute_letterbox_transform(orig_w=tw_i, orig_h=th_i, target_h=img_h, target_w=img_w)
                for offset, (si, is_pos) in enumerate(chosen):
                    slot = 1 + offset
                    sq = pack.queries[si]
                    sb = _get_built(si)
                    t_ids[slot] = sb["input_ids"]
                    t_amask[slot] = sb["attention_mask"]
                    t_last[slot] = sb["last_token_idx"]
                    t_sw[slot] = 1.0
                    t_po[slot] = bool(sq.get("is_point_only", False))
                    if is_pos:
                        gx0, gy0, gx1, gy1, px0, py0, _ = sib_boxes_px[si]
                        px_loc = max(0.0, min(1000.0, (px0 - tx0) / tw_f * 1000.0))
                        py_loc = max(0.0, min(1000.0, (py0 - ty0) / th_f * 1000.0))
                        bx_loc = _clamp_bbox_norm1000(
                            (gx0 - tx0) / tw_f * 1000.0,
                            (gy0 - ty0) / th_f * 1000.0,
                            (gx1 - tx0) / tw_f * 1000.0,
                            (gy1 - ty0) / th_f * 1000.0,
                        )
                        lx, ly = orig_norm1000_to_letterbox_norm1000(px_loc, py_loc, lb_tf)
                        lbx = orig_bbox_norm1000_to_letterbox_norm1000(bx_loc, lb_tf)
                        hm, pidx, sub = build_gaussian_heatmap(lx, ly, grid_h=grid_h, grid_w=grid_w, sigma_patches=sigma_patches)
                        t_hm[slot] = hm
                        t_ptr[slot] = pidx
                        t_sub[slot] = sub
                        t_tbx[slot] = torch.tensor(lbx, dtype=torch.float32)
                        t_tpt[slot] = torch.tensor([lx, ly], dtype=torch.float32)
                        t_pres[slot] = 1.0
                    else:
                        t_pres[slot] = 0.0

        ids_out.append(t_ids)
        amask_out.append(t_amask)
        last_out.append(t_last)
        ptr_out.append(t_ptr)
        hm_out.append(t_hm)
        sub_out.append(t_sub)
        tbx_out.append(t_tbx)
        tpt_out.append(t_tpt)
        sw_out.append(t_sw)
        pres_out.append(t_pres)
        po_out.append(t_po)
        owh_out.append(t_owh)

    return {
        "input_ids": torch.cat(ids_out, dim=0),
        "attention_mask": torch.cat(amask_out, dim=0),
        "last_token_idx": torch.cat(last_out, dim=0),
        "pointer_idx": torch.cat(ptr_out, dim=0),
        "gaussian_heatmap": torch.cat(hm_out, dim=0),
        "subpatch_xy": torch.cat(sub_out, dim=0),
        "target_bbox_norm1000": torch.cat(tbx_out, dim=0),
        "target_point_norm1000": torch.cat(tpt_out, dim=0),
        "sample_weight": torch.cat(sw_out, dim=0),
        "present_target": torch.cat(pres_out, dim=0),
        "is_point_only": torch.cat(po_out, dim=0),
        "orig_wh": torch.cat(owh_out, dim=0),
    }


def make_synthetic_stage_a_samples(num_samples: int = 16, seed: int = 0) -> list[NormalizedGroundingSample]:
    """Deterministic synthetic grounding samples for offline CPU tests & dry-runs."""
    rng = np.random.default_rng(seed)
    samples: list[NormalizedGroundingSample] = []
    for i in range(num_samples):
        arr = rng.integers(0, 255, size=(128, 160, 3), dtype=np.uint8)
        cx = float(rng.uniform(100, 900))
        cy = float(rng.uniform(100, 900))
        bw = float(rng.uniform(40, 140))
        bh = float(rng.uniform(40, 120))
        bx = _clamp_bbox_norm1000(cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        samples.append(
            NormalizedGroundingSample(
                instruction=f"click target button {i}",
                bbox_norm1000=bx,
                point_norm1000=[cx, cy],
                orig_size=[160, 128],
                source_name="synthetic",
                image=Image.fromarray(arr),
                filename=f"synth_{i}.png",
            )
        )
    return samples



class ThreadedMultiqueryPrefetcher:
    """Persistent multi-worker CPU JPEG decode + letterbox/zoom-crop prefetcher.

    Reuses a single ThreadPoolExecutor across batches (no per-batch thread churn)
    and propagates worker exceptions immediately via sentinel (no queue deadlock).
    """

    def __init__(
        self,
        packs: list[MultiQueryPack],
        stage: str,
        batch_images: int,
        pack_k: int = 8,
        tokenizer_fn: Callable[[str], list[int]] | None = None,
        jitter_px: float = 160.0,
        num_workers: int = 44,
        queue_size: int = 16,
        seed: int = 42,
        multiscale_prob: float = 0.0,
        multiscale_scale_range: tuple[float, float] = (0.45, 0.70),
        m1008_zoom_crop_prob: float = 0.0,
        m1008_zoom_scale_range: tuple[float, float] = (0.35, 0.50),
        m1008_zoom_min_dim: int = 1280,
        fovea_warp_prob: float = 0.0,
        fovea_alpha_range: tuple[float, float] = (5.0, 10.0),
        fovea_sigma_range: tuple[float, float] = (0.08, 0.14),
        sample_weights: list[float] | None = None,
        stage2_offcenter_jitter_frac: float = 0.0,
        hard_negative_crop_prob: float = 0.0,
        tile_routing_prob: float = 0.0,
        tile_routing_max_tiles: int = 4,
        emit_ref_cache_keys: bool = False,
        group_full_view_batches: bool = False,
        pin_memory: bool = False,
        max_text_tokens: int | None = None,
    ) -> None:
        if not packs:
            raise ValueError("packs must be non-empty")
        if sample_weights is not None and len(sample_weights) != len(packs):
            raise ValueError(f"sample_weights length {len(sample_weights)} != len(packs) {len(packs)}")
        self.packs = packs
        self.stage = stage
        self.max_text_tokens = int(max_text_tokens) if max_text_tokens is not None else None
        self.geom = get_stage_a_v2_geometry(stage, max_text_tokens=self.max_text_tokens)
        self.batch_images = int(batch_images)
        self.pack_k = int(pack_k)
        self.tokenizer_fn = tokenizer_fn
        self.jitter_px = float(jitter_px)
        self.multiscale_prob = float(multiscale_prob) if is_stage1_preset(stage) else 0.0
        self.multiscale_scale_range = (float(multiscale_scale_range[0]), float(multiscale_scale_range[1]))
        self.m1008_zoom_crop_prob = float(m1008_zoom_crop_prob) if stage == "stage1_m1008" else 0.0
        self.m1008_zoom_scale_range = (float(m1008_zoom_scale_range[0]), float(m1008_zoom_scale_range[1]))
        self.m1008_zoom_min_dim = int(m1008_zoom_min_dim)
        self.fovea_warp_prob = float(fovea_warp_prob) if is_stage1_preset(stage) else 0.0
        self.fovea_alpha_range = (float(fovea_alpha_range[0]), float(fovea_alpha_range[1]))
        self.fovea_sigma_range = (float(fovea_sigma_range[0]), float(fovea_sigma_range[1]))
        self.stage2_offcenter_jitter_frac = float(stage2_offcenter_jitter_frac)
        self.hard_negative_crop_prob = float(hard_negative_crop_prob)
        self.tile_routing_max_tiles = max(2, int(tile_routing_max_tiles))
        # STATIC XLA SHAPE INVARIANT: grouped tile routing always uses fixed T=tile_routing_max_tiles (default 4).
        self.tile_routing_prob = (
            float(tile_routing_prob)
            if (is_stage1_preset(stage) and self.batch_images >= self.tile_routing_max_tiles)
            else 0.0
        )
        self.emit_ref_cache_keys = bool(emit_ref_cache_keys) and is_stage1_preset(stage)
        self.group_full_view_batches = bool(group_full_view_batches) and is_stage1_preset(stage)
        self.pin_memory = bool(pin_memory)
        self.sample_weights = [float(max(0.0, w)) for w in sample_weights] if sample_weights is not None else None
        if self.sample_weights is not None:
            import itertools

            self._cum_weights: list[float] | None = list(itertools.accumulate(self.sample_weights))
        else:
            self._cum_weights = None
        self.num_workers = max(1, min(int(num_workers), max(self.batch_images, 1)))
        self.seed = int(seed)
        self._q: queue.Queue[Any] = queue.Queue(maxsize=max(2, int(queue_size)))
        self._stop = threading.Event()
        self._exc: BaseException | None = None
        self._executor = ThreadPoolExecutor(max_workers=self.num_workers)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _collate_packs(self, chunk: list[MultiQueryPack], rng_seed: int) -> dict[str, torch.Tensor]:
        batch_ms_prob = self.multiscale_prob
        batch_hn_prob = self.hard_negative_crop_prob
        batch_full_hn_prob: float | None = None
        batch_zoom_prob = self.m1008_zoom_crop_prob
        batch_fovea_prob = self.fovea_warp_prob
        if self.group_full_view_batches and (
            self.multiscale_prob > 0.0
            or self.hard_negative_crop_prob > 0.0
            or self.m1008_zoom_crop_prob > 0.0
            or self.fovea_warp_prob > 0.0
        ):
            # P0-3b fix: exact conditional probability partition for non-full branch so
            # P(full | non_full) == 0.0, P(hn_full) == rem*(1-ms)*hn exact, and P(hn | mid_crop) == hn!
            z = max(0.0, min(1.0, self.m1008_zoom_crop_prob))
            fv = max(0.0, min(1.0 - z, self.fovea_warp_prob))
            rem = max(0.0, 1.0 - z - fv)
            ms = max(0.0, min(1.0, self.multiscale_prob))
            hn = max(0.0, min(1.0, self.hard_negative_crop_prob))
            p_full = rem * (1.0 - ms) * (1.0 - hn)
            p_non_full = 1.0 - p_full
            r_fv = random.Random(rng_seed * 6151 + 29)
            if p_non_full <= 0.0 or r_fv.random() < p_full:
                batch_ms_prob = 0.0
                batch_hn_prob = 0.0
                batch_full_hn_prob = 0.0
                batch_zoom_prob = 0.0
                batch_fovea_prob = 0.0
            else:
                batch_zoom_prob = min(1.0, z / p_non_full)
                batch_fovea_prob = min(max(0.0, 1.0 - batch_zoom_prob), fv / p_non_full)
                ms_or_hn = ms + (1.0 - ms) * hn
                if ms_or_hn > 0.0:
                    batch_ms_prob = min(1.0, ms / ms_or_hn)
                    # Conditional on NOT zoom, NOT fovea, NOT mid_crop inside non_full: MUST be full_hn!
                    batch_full_hn_prob = 1.0 if hn > 0.0 else 0.0
                    # Keep mid_crop's internal hard-negative probability uninflated at exact hn!
                    batch_hn_prob = hn
                else:
                    batch_ms_prob = 0.0
                    batch_full_hn_prob = 0.0
                    batch_hn_prob = 0.0

        def _decode_one(idx_pack: tuple[int, MultiQueryPack]) -> dict[str, Any]:
            i, p = idx_pack
            r = random.Random(rng_seed * 10007 + i)
            return build_multiquery_pack_sample(
                p,
                stage=self.stage,
                pack_size_k=self.pack_k,
                tokenizer_fn=self.tokenizer_fn,
                max_text_tokens=self.max_text_tokens,
                jitter_px=self.jitter_px,
                rng=r,
                multiscale_prob=batch_ms_prob,
                multiscale_scale_range=self.multiscale_scale_range,
                m1008_zoom_crop_prob=batch_zoom_prob,
                m1008_zoom_scale_range=self.m1008_zoom_scale_range,
                m1008_zoom_min_dim=self.m1008_zoom_min_dim,
                fovea_warp_prob=batch_fovea_prob,
                fovea_alpha_range=self.fovea_alpha_range,
                fovea_sigma_range=self.fovea_sigma_range,
                stage2_offcenter_jitter_frac=self.stage2_offcenter_jitter_frac,
                hard_negative_crop_prob=batch_hn_prob,
                full_hard_negative_prob=batch_full_hn_prob,
            )

        t_fixed = self.tile_routing_max_tiles
        emit_tile_keys = self.tile_routing_prob > 0.0 and len(chunk) >= t_fixed
        n_groups = (len(chunk) // t_fixed) if emit_tile_keys else 0
        want_tile_batch = False
        if emit_tile_keys:
            r_sched = random.Random(rng_seed * 7919 + 13)
            want_tile_batch = r_sched.random() < self.tile_routing_prob

        if want_tile_batch and n_groups > 0:
            def _decode_group(gi: int) -> tuple[dict[str, Any], int]:
                r_g = random.Random(rng_seed * 10007 + gi * 31 + 7)
                p = chunk[gi]
                q_idx = r_g.randrange(max(len(p.queries), 1)) if p.queries else 0
                gb = build_grouped_tile_routing_batch(
                    p,
                    stage=self.stage,
                    query_idx=q_idx,
                    max_tiles=t_fixed,
                    tokenizer_fn=self.tokenizer_fn,
                    max_text_tokens=self.max_text_tokens,
                    rng=r_g,
                )
                return gb, q_idx

            groups = list(self._executor.map(_decode_group, range(n_groups)))
            # Pack each fixed T=4 group into `t_fixed` image slots (query slot 0 holds
            # the primary routing query; slots 1..pack_k-1 pack real sibling queries from
            # the same screenshot instead of zero-masking, falling back to pad only when
            # no eligible sibling remains so XLA tensor shapes stay 100% static).
            imgs_list: list[torch.Tensor] = []
            ids_list: list[torch.Tensor] = []
            amask_list: list[torch.Tensor] = []
            last_list: list[torch.Tensor] = []
            ptr_list: list[torch.Tensor] = []
            hm_list: list[torch.Tensor] = []
            sub_list: list[torch.Tensor] = []
            tbx_list: list[torch.Tensor] = []
            tpt_list: list[torch.Tensor] = []
            sw_list: list[torch.Tensor] = []
            pres_list: list[torch.Tensor] = []
            po_list: list[torch.Tensor] = []
            owh_list: list[torch.Tensor] = []
            tile_gt_rows: list[torch.Tensor] = []
            tile_valid_rows: list[torch.Tensor] = []
            tile_boxes_rows: list[torch.Tensor] = []

            for gi, (gb, q_idx) in enumerate(groups):
                imgs_list.append(gb["images_u8"])
                tile_gt_rows.append(gb["tile_contains_gt"])
                tile_valid_rows.append(gb["tile_valid_mask"])
                tile_boxes_rows.append(gb["tile_boxes_px"])
                r_sib = random.Random(rng_seed * 10007 + gi * 31 + 19)
                packed_g = pack_tile_routing_siblings(
                    gb,
                    chunk[gi],
                    primary_query_idx=q_idx,
                    pack_k=self.pack_k,
                    stage=self.stage,
                    tokenizer_fn=self.tokenizer_fn,
                    max_text_tokens=self.max_text_tokens,
                    allow_hard_neg_siblings=(self.hard_negative_crop_prob > 0.0),
                    rng=r_sib,
                )
                ids_list.append(packed_g["input_ids"])
                amask_list.append(packed_g["attention_mask"])
                last_list.append(packed_g["last_token_idx"])
                ptr_list.append(packed_g["pointer_idx"])
                hm_list.append(packed_g["gaussian_heatmap"])
                sub_list.append(packed_g["subpatch_xy"])
                tbx_list.append(packed_g["target_bbox_norm1000"])
                tpt_list.append(packed_g["target_point_norm1000"])
                sw_list.append(packed_g["sample_weight"])
                pres_list.append(packed_g["present_target"])
                po_list.append(packed_g["is_point_only"])
                owh_list.append(packed_g["orig_wh"])

            # Fill any remainder image slots (when batch_images % 4 != 0) with standard packs.
            rem_start = n_groups * t_fixed
            if rem_start < len(chunk):
                rem_items = list(self._executor.map(_decode_one, [(rem_start + j, chunk[rem_start + j]) for j in range(len(chunk) - rem_start)]))
                for it in rem_items:
                    imgs_list.append(it["image_u8"].unsqueeze(0))
                    ids_list.append(it["input_ids"])
                    amask_list.append(it["attention_mask"])
                    last_list.append(it["last_token_idx"])
                    ptr_list.append(it["pointer_idx"])
                    hm_list.append(it["gaussian_heatmap"])
                    sub_list.append(it["subpatch_xy"])
                    tbx_list.append(it["target_bbox_norm1000"])
                    tpt_list.append(it["target_point_norm1000"])
                    sw_list.append(it["query_mask"])
                    pres_list.append(it["present_target"])
                    po_list.append(it["is_point_only"])
                    owh_list.append(it["orig_wh"])
                tile_boxes_rows.append(torch.zeros((len(rem_items), 4), dtype=torch.float32))

            out_tile = {
                "images_u8": torch.cat(imgs_list, dim=0),
                "input_ids": torch.cat(ids_list, dim=0),
                "attention_mask": torch.cat(amask_list, dim=0),
                "last_token_idx": torch.cat(last_list, dim=0),
                "pointer_idx": torch.cat(ptr_list, dim=0),
                "gaussian_heatmap": torch.cat(hm_list, dim=0),
                "subpatch_xy": torch.cat(sub_list, dim=0),
                "target_bbox_norm1000": torch.cat(tbx_list, dim=0),
                "target_point_norm1000": torch.cat(tpt_list, dim=0),
                "sample_weight": torch.cat(sw_list, dim=0),
                "present_target": torch.cat(pres_list, dim=0),
                "is_point_only": torch.cat(po_list, dim=0),
                "orig_wh": torch.cat(owh_list, dim=0),
                "tile_contains_gt": torch.stack(tile_gt_rows, dim=0),
                "tile_valid_mask": torch.stack(tile_valid_rows, dim=0),
                "tile_boxes_px": torch.cat(tile_boxes_rows, dim=0),
            }
            if self.pin_memory and torch.cuda.is_available():
                for k_t, v_t in list(out_tile.items()):
                    if isinstance(v_t, torch.Tensor) and v_t.device.type == "cpu":
                        out_tile[k_t] = v_t.pin_memory()
            return out_tile

        items = list(self._executor.map(_decode_one, enumerate(chunk)))
        out = {
            "images_u8": torch.stack([it["image_u8"] for it in items], dim=0),
            "input_ids": torch.cat([it["input_ids"] for it in items], dim=0),
            "attention_mask": torch.cat([it["attention_mask"] for it in items], dim=0),
            "last_token_idx": torch.cat([it["last_token_idx"] for it in items], dim=0),
            "pointer_idx": torch.cat([it["pointer_idx"] for it in items], dim=0),
            "gaussian_heatmap": torch.cat([it["gaussian_heatmap"] for it in items], dim=0),
            "subpatch_xy": torch.cat([it["subpatch_xy"] for it in items], dim=0),
            "target_bbox_norm1000": torch.cat([it["target_bbox_norm1000"] for it in items], dim=0),
            "target_point_norm1000": torch.cat([it["target_point_norm1000"] for it in items], dim=0),
            "sample_weight": torch.cat([it["query_mask"] for it in items], dim=0),
            "present_target": torch.cat([it["present_target"] for it in items], dim=0),
            "is_point_only": torch.cat([it["is_point_only"] for it in items], dim=0),
            "orig_wh": torch.cat([it["orig_wh"] for it in items], dim=0),
        }
        if emit_tile_keys:
            out["tile_contains_gt"] = torch.zeros((n_groups, t_fixed), dtype=torch.float32)
            out["tile_valid_mask"] = torch.zeros((n_groups, t_fixed), dtype=torch.float32)
            out["tile_boxes_px"] = torch.zeros((len(chunk), 4), dtype=torch.float32)
        if self.emit_ref_cache_keys:
            ref_keys: list[tuple[Any, ...] | None] = []
            offline_ref_keys: list[str | None] = []
            all_cacheable = True
            for p, it in zip(chunk, items):
                is_det = (not bool(it.get("is_hard_negative", False))) and (type(it.get("transform")).__name__ == "LetterboxTransform")
                ids_t = it["input_ids"]
                q_insts = it.get("query_instructions") or []
                for qi in range(int(ids_t.shape[0])):
                    if is_det:
                        dig = hashlib.blake2b(ids_t[qi].numpy().tobytes(), digest_size=8).digest()
                        ref_keys.append((p.image_sha256, self.stage, dig))
                        inst_str = str(q_insts[qi]) if qi < len(q_insts) else ""
                        if inst_str.strip():
                            offline_ref_keys.append(make_canonical_ref_key(p.image_sha256, self.stage, inst_str))
                        else:
                            offline_ref_keys.append(None)
                    else:
                        ref_keys.append(None)
                        offline_ref_keys.append(None)
                        all_cacheable = False
            if all_cacheable:
                out["_ref_cache_keys"] = ref_keys
            if all_cacheable and any(k is not None for k in offline_ref_keys):
                out["_offline_ref_keys"] = offline_ref_keys
            if any(k is not None for k in offline_ref_keys):
                out["_teacher_kd_keys"] = offline_ref_keys
        if self.pin_memory and torch.cuda.is_available():
            for k_t, v_t in list(out.items()):
                if isinstance(v_t, torch.Tensor) and v_t.device.type == "cpu":
                    out[k_t] = v_t.pin_memory()
        return out

    def _run(self) -> None:
        try:
            rng = random.Random(self.seed)
            order = list(range(len(self.packs)))
            batch_idx = 0
            while not self._stop.is_set():
                if self._cum_weights is not None:
                    while not self._stop.is_set():
                        idxs = rng.choices(order, cum_weights=self._cum_weights, k=self.batch_images)
                        chunk = [self.packs[i] for i in idxs]
                        batch = self._collate_packs(chunk, rng_seed=self.seed + batch_idx)
                        batch_idx += 1
                        while not self._stop.is_set():
                            try:
                                self._q.put(batch, timeout=0.5)
                                break
                            except queue.Full:
                                continue
                    return
                rng.shuffle(order)
                for start in range(0, len(order), self.batch_images):
                    if self._stop.is_set():
                        return
                    idxs = order[start : start + self.batch_images]
                    if len(idxs) < self.batch_images:
                        idxs = idxs + [idxs[i % len(idxs)] for i in range(self.batch_images - len(idxs))]
                    chunk = [self.packs[i] for i in idxs]
                    batch = self._collate_packs(chunk, rng_seed=self.seed + batch_idx)
                    batch_idx += 1
                    while not self._stop.is_set():
                        try:
                            self._q.put(batch, timeout=0.5)
                            break
                        except queue.Full:
                            continue
        except BaseException as exc:
            self._exc = exc
            # Never silently drop sentinel: evict one stale batch if queue is full, then deliver sentinel.
            while not self._stop.is_set():
                try:
                    self._q.put(_PREFETCH_SENTINEL, timeout=0.2)
                    break
                except queue.Full:
                    try:
                        self._q.get_nowait()
                    except queue.Empty:
                        continue

    def next_batch(self, timeout_s: float = 120.0) -> dict[str, torch.Tensor]:
        item = self._q.get(timeout=timeout_s)
        if item is _PREFETCH_SENTINEL:
            if self._exc is not None:
                raise RuntimeError(f"prefetcher worker failed: {self._exc}") from self._exc
            raise RuntimeError("prefetcher stopped unexpectedly")
        return item

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._executor.shutdown(wait=False, cancel_futures=True)


def partition_packs_into_two_buckets(
    packs: Sequence[MultiQueryPack],
    sparse_k: int = 2,
    dense_k: int = 8,
    split_threshold: int = 2,
    spatial_repack_dense: bool = True,
) -> tuple[list[MultiQueryPack], list[MultiQueryPack], dict[str, Any]]:
    """#727 Spec E-1: Partition packs into 2 static-shape buckets (k=2 sparse / k=8 dense).

    - Packs with len(queries) <= split_threshold go into `sparse_packs` (packed at sparse_k=2).
    - Packs with len(queries) > split_threshold are repacked (spatially clustered when enabled)
      into chunks of <= dense_k=8 in `dense_packs`.
    - Guarantees ZERO query drop (`total_queries_out == total_queries_in`) and returns
      query-proportional `sparse_prob` so TPU/CUDA torch.compile traces only 2 static graphs.
    """
    sk = max(1, int(sparse_k))
    dk = max(sk, int(dense_k))
    thr = max(1, int(split_threshold))
    sparse_raw: list[MultiQueryPack] = []
    dense_raw: list[MultiQueryPack] = []
    total_q_in = 0
    for p in packs:
        nq = len(p.queries)
        if nq <= 0:
            continue
        total_q_in += nq
        if nq <= thr:
            sparse_raw.append(p)
        else:
            dense_raw.append(p)

    sparse_packs = repack_packs_spatially(sparse_raw, pack_size_k=sk) if (sparse_raw and any(len(p.queries) > sk for p in sparse_raw)) else list(sparse_raw)
    dense_packs = repack_packs_spatially(dense_raw, pack_size_k=dk) if (dense_raw and spatial_repack_dense) else (
        repack_packs_spatially(dense_raw, pack_size_k=dk) if (dense_raw and any(len(p.queries) > dk for p in dense_raw)) else list(dense_raw)
    )
    sparse_q = sum(len(p.queries) for p in sparse_packs)
    dense_q = sum(len(p.queries) for p in dense_packs)
    total_q_out = sparse_q + dense_q
    if total_q_out != total_q_in:
        raise RuntimeError(f"2-bucket partition query drop detected: in={total_q_in} out={total_q_out}")
    total_slots = len(sparse_packs) * sk + len(dense_packs) * dk
    slot_util = float(total_q_out) / float(max(total_slots, 1))
    sparse_prob = float(sparse_q) / float(max(total_q_out, 1))
    stats = {
        "sparse_k": sk,
        "dense_k": dk,
        "split_threshold": thr,
        "sparse_packs": len(sparse_packs),
        "dense_packs": len(dense_packs),
        "sparse_queries": sparse_q,
        "dense_queries": dense_q,
        "total_queries_in": total_q_in,
        "total_queries_out": total_q_out,
        "slot_utilization": round(slot_util, 4),
        "sparse_prob": round(sparse_prob, 4),
    }
    return sparse_packs, dense_packs, stats


class TwoBucketPackPrefetcher:
    """#727 Spec E-1: 2-bucket static-shape prefetcher (`k=2` sparse / `k=8` dense).

    Wraps two ThreadedMultiqueryPrefetcher instances and yields `(bucket_name, pack_k, batch)`
    sampled proportionally by query count so torch.compile compiles only 2 static tree shapes.
    """

    def __init__(
        self,
        packs: Sequence[MultiQueryPack],
        stage: str,
        batch_images_sparse: int,
        batch_images_dense: int,
        sparse_k: int = 2,
        dense_k: int = 8,
        split_threshold: int = 2,
        max_text_tokens: int | None = 32,
        tokenizer_fn: Callable[[str], list[int]] | None = None,
        jitter_px: float = 160.0,
        num_workers: int = 8,
        queue_size: int = 8,
        seed: int = 42,
        multiscale_prob: float = 0.0,
        multiscale_scale_range: tuple[float, float] = (0.45, 0.70),
        m1008_zoom_crop_prob: float = 0.0,
        m1008_zoom_scale_range: tuple[float, float] = (0.35, 0.50),
        m1008_zoom_min_dim: int = 1280,
        fovea_warp_prob: float = 0.0,
        fovea_alpha_range: tuple[float, float] = (5.0, 10.0),
        fovea_sigma_range: tuple[float, float] = (0.08, 0.14),
        sample_weights: Sequence[float] | None = None,
        stage2_offcenter_jitter_frac: float = 0.42,
        hard_negative_crop_prob: float = 0.0,
        tile_routing_prob: float = 0.0,
        tile_routing_max_tiles: int = 4,
        emit_ref_cache_keys: bool = False,
        group_full_view_batches: bool = False,
        pin_memory: bool = False,
    ) -> None:
        sparse_packs, dense_packs, self.stats = partition_packs_into_two_buckets(
            packs, sparse_k=sparse_k, dense_k=dense_k, split_threshold=split_threshold
        )
        # P1-1c fix: map per-pack sample_weights onto partitioned sparse/dense buckets by image_sha256!
        sparse_w: list[float] | None = None
        dense_w: list[float] | None = None
        if sample_weights is not None:
            if len(sample_weights) != len(packs):
                raise ValueError(f"sample_weights length {len(sample_weights)} != packs length {len(packs)}")
            w_by_sha: dict[str, float] = {}
            for p_orig, w_orig in zip(packs, sample_weights):
                w_by_sha[p_orig.image_sha256] = max(w_by_sha.get(p_orig.image_sha256, 0.0), float(w_orig))
            sparse_w = [w_by_sha.get(p.image_sha256, 1.0) for p in sparse_packs] if sparse_packs else None
            dense_w = [w_by_sha.get(p.image_sha256, 1.0) for p in dense_packs] if dense_packs else None

        self.sparse_k = int(sparse_k)
        self.dense_k = int(dense_k)
        self.sparse_prob = float(self.stats["sparse_prob"])
        self._rng = random.Random(int(seed))
        self.sparse_pf = (
            ThreadedMultiqueryPrefetcher(
                packs=sparse_packs,
                stage=stage,
                batch_images=int(batch_images_sparse),
                pack_k=self.sparse_k,
                tokenizer_fn=tokenizer_fn,
                jitter_px=jitter_px,
                num_workers=max(1, int(num_workers) // 2),
                queue_size=queue_size,
                seed=int(seed) + 17,
                multiscale_prob=multiscale_prob,
                multiscale_scale_range=multiscale_scale_range,
                m1008_zoom_crop_prob=m1008_zoom_crop_prob,
                m1008_zoom_scale_range=m1008_zoom_scale_range,
                m1008_zoom_min_dim=m1008_zoom_min_dim,
                fovea_warp_prob=fovea_warp_prob,
                fovea_alpha_range=fovea_alpha_range,
                fovea_sigma_range=fovea_sigma_range,
                sample_weights=sparse_w,
                stage2_offcenter_jitter_frac=stage2_offcenter_jitter_frac,
                hard_negative_crop_prob=hard_negative_crop_prob,
                tile_routing_prob=tile_routing_prob,
                tile_routing_max_tiles=tile_routing_max_tiles,
                emit_ref_cache_keys=emit_ref_cache_keys,
                group_full_view_batches=group_full_view_batches,
                pin_memory=pin_memory,
                max_text_tokens=max_text_tokens,
            )
            if sparse_packs
            else None
        )
        self.dense_pf = (
            ThreadedMultiqueryPrefetcher(
                packs=dense_packs,
                stage=stage,
                batch_images=int(batch_images_dense),
                pack_k=self.dense_k,
                tokenizer_fn=tokenizer_fn,
                jitter_px=jitter_px,
                num_workers=max(1, int(num_workers) // 2),
                queue_size=queue_size,
                seed=int(seed) + 53,
                multiscale_prob=multiscale_prob,
                multiscale_scale_range=multiscale_scale_range,
                m1008_zoom_crop_prob=m1008_zoom_crop_prob,
                m1008_zoom_scale_range=m1008_zoom_scale_range,
                m1008_zoom_min_dim=m1008_zoom_min_dim,
                fovea_warp_prob=fovea_warp_prob,
                fovea_alpha_range=fovea_alpha_range,
                fovea_sigma_range=fovea_sigma_range,
                sample_weights=dense_w,
                stage2_offcenter_jitter_frac=stage2_offcenter_jitter_frac,
                hard_negative_crop_prob=hard_negative_crop_prob,
                tile_routing_prob=tile_routing_prob,
                tile_routing_max_tiles=tile_routing_max_tiles,
                emit_ref_cache_keys=emit_ref_cache_keys,
                group_full_view_batches=group_full_view_batches,
                pin_memory=pin_memory,
                max_text_tokens=max_text_tokens,
            )
            if dense_packs
            else None
        )
        if self.sparse_pf is None and self.dense_pf is None:
            raise ValueError("TwoBucketPackPrefetcher received 0 non-empty packs")

    def next_bucket_batch(self, timeout_s: float = 120.0) -> tuple[str, int, dict[str, torch.Tensor]]:
        if self.sparse_pf is not None and self.dense_pf is not None:
            use_sparse = self._rng.random() < self.sparse_prob
        else:
            use_sparse = self.sparse_pf is not None
        if use_sparse:
            assert self.sparse_pf is not None
            return "sparse", self.sparse_k, self.sparse_pf.next_batch(timeout_s=timeout_s)
        assert self.dense_pf is not None
        return "dense", self.dense_k, self.dense_pf.next_batch(timeout_s=timeout_s)

    def close(self) -> None:
        if self.sparse_pf is not None:
            self.sparse_pf.close()
        if self.dense_pf is not None:
            self.dense_pf.close()

