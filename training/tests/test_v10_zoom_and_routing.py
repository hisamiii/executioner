#!/usr/bin/env python3
"""Deterministic CPU unit tests for v10 forensics wins:
1. 0.35x-0.50x M=1008 zoom-crop augmentation + strict GT-bbox-in-crop + exact round-trip coordinate math.
2. Pure unified_ptr Stage-1 routing on >=2000px screens (and coord_mode preservation on <2000px).
3. 2-pass s1_ptr -> 0.35x M=1008 crop-zoom zero-GT inference & round-trip mapping.
"""
from __future__ import annotations

import io
import random
import sys
from pathlib import Path

from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from eval_stage_a import predict_three_stage_zero_gt, predict_two_pass_m1008_zoom_zero_gt
from stage_a.geometry import (
    MidZoomTransform,
    mid_zoom_norm1000_to_orig_norm1000,
    orig_norm1000_to_mid_zoom_norm1000,
)
from stage_a.prefetch import MultiQueryPack, build_multiquery_pack_sample


def _make_jpeg_bytes(w: int, h: int) -> bytes:
    im = Image.new("RGB", (w, h), (32, 64, 96))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_m1008_zoom_crop_bbox_strictly_inside_and_roundtrip() -> None:
    ow, oh = 2560, 1440
    jpg = _make_jpeg_bytes(ow, oh)
    # Test 50 deterministic seeds across interior + near-edge GT bboxes
    bboxes = [
        [480.0, 510.0, 505.0, 535.0],
        [12.0, 18.0, 30.0, 36.0],
        [960.0, 940.0, 988.0, 975.0],
        [150.0, 820.0, 220.0, 860.0],
    ]
    for seed in range(50):
        bx = bboxes[seed % len(bboxes)]
        pt = [0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])]
        pack = MultiQueryPack(
            image_sha256=f"sha_{seed}",
            jpeg_bytes=jpg,
            orig_w=ow,
            orig_h=oh,
            source_name="test_hi_res",
            queries=[
                {
                    "instruction": "click tiny icon",
                    "bbox_norm1000": bx,
                    "point_norm1000": pt,
                    "token_ids": [1, 2, 3, 4],
                    "is_point_only": False,
                }
            ],
        )
        rng = random.Random(1000 + seed)
        out = build_multiquery_pack_sample(
            pack,
            stage="stage1_m1008",
            pack_size_k=1,
            max_text_tokens=32,
            rng=rng,
            multiscale_prob=0.0,
            m1008_zoom_crop_prob=1.0,
            m1008_zoom_scale_range=(0.35, 0.50),
            m1008_zoom_min_dim=1280,
        )
        tf = out["transform"]
        assert isinstance(tf, MidZoomTransform), f"Expected MidZoomTransform, got {type(tf)}"
        frac_w = tf.crop_w / float(ow)
        frac_h = tf.crop_h / float(oh)
        assert 0.34 <= frac_w <= 0.51 and 0.34 <= frac_h <= 0.51, f"crop frac out of range: {frac_w}, {frac_h}"

        # GT bbox must lie strictly inside [crop_x0, crop_x1] x [crop_y0, crop_y1]
        ax0 = (bx[0] / 1000.0) * ow
        ay0 = (bx[1] / 1000.0) * oh
        ax1 = (bx[2] / 1000.0) * ow
        ay1 = (bx[3] / 1000.0) * oh
        assert tf.crop_x0 <= ax0 + 1e-3 and ax1 <= tf.crop_x1 + 1e-3
        assert tf.crop_y0 <= ay0 + 1e-3 and ay1 <= tf.crop_y1 + 1e-3

        # Exact round-trip coordinate math: target_point_norm1000 -> orig_norm1000 == pt
        remapped_pt = out["target_point_norm1000"][0].tolist()
        rt_x, rt_y = mid_zoom_norm1000_to_orig_norm1000(remapped_pt[0], remapped_pt[1], tf, clamp=False)
        assert abs(rt_x - pt[0]) < 1e-3 and abs(rt_y - pt[1]) < 1e-3, f"roundtrip err: ({rt_x},{rt_y}) vs {pt}"

        # Remapped bbox corners also round-trip cleanly
        remapped_bx = out["target_bbox_norm1000"][0].tolist()
        rtx0, rty0 = mid_zoom_norm1000_to_orig_norm1000(remapped_bx[0], remapped_bx[1], tf, clamp=False)
        rtx1, rty1 = mid_zoom_norm1000_to_orig_norm1000(remapped_bx[2], remapped_bx[3], tf, clamp=False)
        assert abs(rtx0 - bx[0]) < 1e-3 and abs(rty0 - bx[1]) < 1e-3
        assert abs(rtx1 - bx[2]) < 1e-3 and abs(rty1 - bx[3]) < 1e-3


def test_m1008_zoom_crop_skipped_below_1280px() -> None:
    ow, oh = 1024, 768
    pack = MultiQueryPack(
        image_sha256="sha_lowres",
        jpeg_bytes=_make_jpeg_bytes(ow, oh),
        orig_w=ow,
        orig_h=oh,
        source_name="test_low_res",
        queries=[
            {
                "instruction": "click button",
                "bbox_norm1000": [400.0, 400.0, 500.0, 500.0],
                "point_norm1000": [450.0, 450.0],
                "token_ids": [1, 2, 3],
                "is_point_only": False,
            }
        ],
    )
    out = build_multiquery_pack_sample(
        pack,
        stage="stage1_m1008",
        pack_size_k=1,
        max_text_tokens=32,
        rng=random.Random(7),
        multiscale_prob=0.0,
        m1008_zoom_crop_prob=1.0,
        m1008_zoom_min_dim=1280,
    )
    assert type(out["transform"]).__name__ == "LetterboxTransform"


def test_high_res_s1_uses_unified_ptr_routing_and_two_pass_zoom() -> None:
    hi_img = Image.new("RGB", (3840, 2160), (10, 20, 30))
    lo_img = Image.new("RGB", (1280, 720), (10, 20, 30))

    # Rich pred where unified_ptr=(200, 300) and fused_local=(800, 700)
    def fake_s1(_im, _inst):
        return {
            "xy_norm1000": [800.0, 700.0],
            "unified_xy_norm1000": [200.0, 300.0],
            "fused_local_xy_norm1000": [800.0, 700.0],
        }

    def fake_s2(_im, _inst):
        return {"xy_norm1000": [500.0, 500.0], "unified_xy_norm1000": [500.0, 500.0], "fused_local_xy_norm1000": [500.0, 500.0]}

    # High-res (>=2000px) must route Stage-1 via unified_ptr (200, 300), NOT fused_local (800, 700)
    res_hi = predict_three_stage_zero_gt(hi_img, "click", fake_s1, fake_s2, overview_h=768, overview_w=1344, coord_mode="fused_local")
    assert res_hi["used_three_stage"] is True
    assert abs(res_hi["stage1_lb_xy_norm1000"][0] - 200.0) < 1e-4
    assert abs(res_hi["stage1_lb_xy_norm1000"][1] - 300.0) < 1e-4

    # Low-res (<2000px) must keep coord_mode='fused_local' (800, 700)
    res_lo = predict_three_stage_zero_gt(lo_img, "click", fake_s1, fake_s2, overview_h=768, overview_w=1344, coord_mode="fused_local")
    assert res_lo["used_three_stage"] is False
    assert abs(res_lo["stage1_lb_xy_norm1000"][0] - 800.0) < 1e-4

    # 2-pass s1_ptr -> 0.35x M=1008 zoom: verify exact 0.35x crop dimensions and both s1_ptr + s1_fused reported
    calls = []

    def tracking_s1(im, _inst):
        calls.append(im.size)
        if len(calls) == 1:
            return {"xy_norm1000": [800.0, 700.0], "unified_xy_norm1000": [500.0, 500.0], "fused_local_xy_norm1000": [800.0, 700.0]}
        return {"xy_norm1000": [500.0, 500.0], "unified_xy_norm1000": [500.0, 500.0], "fused_local_xy_norm1000": [500.0, 500.0]}

    res_2p = predict_two_pass_m1008_zoom_zero_gt(hi_img, "click", tracking_s1, overview_h=768, overview_w=1344, zoom_crop_frac=0.35, coord_mode="fused_local")
    assert len(calls) == 2
    assert res_2p["mid_zoom"].crop_w == int(round(3840 * 0.35))
    assert res_2p["mid_zoom"].crop_h == int(round(2160 * 0.35))
    assert abs(res_2p["stage1_ptr_xy_norm1000"][0] - 500.0) < 1.0
    assert abs(res_2p["stage1_fused_xy_norm1000"][0] - 800.0) < 1.0
    assert abs(res_2p["pass2_zoom_xy_norm1000"][0] - 500.0) < 1.0
