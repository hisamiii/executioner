#!/usr/bin/env python3
"""Unit tests for FoveaFocus invertible density warp & zero-GT-peeking guarantees."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROBES_DIR = Path(__file__).resolve().parent
if str(PROBES_DIR) not in sys.path:
    sys.path.insert(0, str(PROBES_DIR))

import probe_v10_foveafocus as pf  # noqa: E402


def test_axis_warp_roundtrip_single_and_multi_peak() -> None:
    configs = [
        ([0.5], [1.0], 8.0, 0.10),
        ([0.02], [1.0], 8.0, 0.10),
        ([0.98], [1.0], 8.0, 0.10),
        ([0.15, 0.85], [0.6, 0.4], 8.0, 0.10),
        ([0.10, 0.50, 0.90], [0.5, 0.3, 0.2], 12.0, 0.08),
    ]
    xs = np.linspace(0.0, 1.0, 101)
    for centers, weights, alpha, sigma in configs:
        w = pf.AxisWarp1D.build(centers, weights, alpha=alpha, sigma=sigma)
        assert abs(w.forward_scalar(0.0)) < 1e-12
        assert abs(w.forward_scalar(1.0) - 1.0) < 1e-12
        # Check strict monotonicity and exact scalar round-trip
        us = [w.forward_scalar(float(x)) for x in xs]
        assert all(us[i] < us[i + 1] for i in range(len(us) - 1))
        max_err_scalar = max(abs(w.inverse_scalar(u) - float(x)) for x, u in zip(xs, us))
        assert max_err_scalar < 1e-8, f"scalar round-trip err {max_err_scalar}"
        # Check vectorized inverse matches scalar
        inv_vec = w.inverse_array(np.asarray(us))
        max_err_vec = float(np.max(np.abs(inv_vec - xs)))
        assert max_err_vec < 1e-8, f"vec round-trip err {max_err_vec}"
        # Check peak magnification > 1.5x at primary center
        assert w.deriv_scalar(centers[0]) > 1.5


def test_2d_warp_roundtrip_and_image_pixel_correspondence() -> None:
    # 16:9 4K screen + ultrawide 32:9 + 4:3 screen
    for ow, oh in [(3840, 2160), (5120, 1440), (2560, 1600), (1920, 1080)]:
        peaks = [(0.23, 0.77, 0.7), (0.81, 0.19, 0.3)]
        warp = pf.FoveatedWarp2D.build(ow, oh, peaks, target_w=1344, target_h=768, alpha=8.0, sigma=0.10)
        for ox in [0.0, 50.0, 230.0, 500.0, 810.0, 999.0, 1000.0]:
            for oy in [0.0, 190.0, 500.0, 770.0, 1000.0]:
                lx, ly = warp.orig_norm1000_to_warped_lb_norm1000(ox, oy)
                rx, ry = warp.warped_lb_norm1000_to_orig_norm1000(lx, ly)
                err = max(abs(rx - ox), abs(ry - oy))
                assert err < 1e-4, f"2D roundtrip err {err} for {(ow, oh)} at {(ox, oy)}"

    # Verify visual pixel correspondence: paint a bright marker at a known point in orig image
    ow, oh = 640, 360
    arr = np.zeros((oh, ow, 3), dtype=np.uint8)
    tx, ty = 160, 270  # orig_norm1000 = (250, 750)
    arr[ty - 2 : ty + 3, tx - 2 : tx + 3] = 255
    img = Image.fromarray(arr, mode="RGB")
    warp = pf.FoveatedWarp2D.build(ow, oh, [(0.25, 0.75, 1.0)], target_w=672, target_h=384, alpha=6.0, sigma=0.12)
    warped_img = warp.apply_to_pil(img)
    w_arr = np.asarray(warped_img)
    # Find centroid of bright pixels in warped image
    ys, xs = np.where(w_arr[:, :, 0] > 180)
    assert len(xs) > 0, "marker lost during warp"
    lx = (float(xs.mean()) + 0.5) / 672.0 * 1000.0
    ly = (float(ys.mean()) + 0.5) / 384.0 * 1000.0
    rx, ry = warp.warped_lb_norm1000_to_orig_norm1000(lx, ly)
    orig_tx = (tx + 0.5) / ow * 1000.0
    orig_ty = (ty + 0.5) / oh * 1000.0
    assert abs(rx - orig_tx) < 3.0 and abs(ry - orig_ty) < 3.0, f"pixel warp mismatch {(rx, ry)} vs {(orig_tx, orig_ty)}"


def test_cluster_peaks_and_zero_gt_peeking() -> None:
    # Close peaks merge; distant high-prob peak stays; low-prob noise dropped
    peaks = [
        (0.20, 0.30, 0.50),
        (0.24, 0.32, 0.25),  # within 0.12 -> merges with #0
        (0.80, 0.75, 0.18),  # >= 0.20 * 0.50 = 0.10 -> kept as cluster #2
        (0.50, 0.50, 0.03),  # < 0.10 -> dropped
    ]
    cl = pf.cluster_peaks_norm01(peaks, rel_thresh=0.20, merge_radius=0.12, max_clusters=3)
    assert len(cl) == 2
    assert abs(cl[0][2] - 0.75) < 1e-9
    assert abs(cl[1][0] - 0.80) < 1e-9

    # Static check: no function computing warp/crop/clusters references gt_bbox or gt_cx
    for fn in [pf.AxisWarp1D.build, pf.FoveatedWarp2D.build, pf.FoveatedWarp2D.apply_to_pil, pf.cluster_peaks_norm01]:
        src = inspect.getsource(fn)
        assert "gt_" not in src and "bbox" not in src, f"GT reference found in {fn.__name__}"


if __name__ == "__main__":
    test_axis_warp_roundtrip_single_and_multi_peak()
    test_2d_warp_roundtrip_and_image_pixel_correspondence()
    test_cluster_peaks_and_zero_gt_peeking()
    print("ALL 3 FOVEAFOCUS UNIT TESTS PASSED")
