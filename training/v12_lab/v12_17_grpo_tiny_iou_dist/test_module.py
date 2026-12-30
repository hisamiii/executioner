"""Deterministic unit tests for ``tiny_iou_reward.py`` (job v12_17_grpo_tiny_iou_dist).

Run with:
    ./training/.venv/bin/python test_module.py

No pytest dependency: plain unittest + asserts, fixed-seed generators, CPU-only,
full suite runs in a few seconds.  On success the script writes ``metrics.json``
(next to this file) with the exact required keys and exits 0; on failure it
writes metrics with ``test_exit != 0`` and exits non-zero.

Test highlights:
  * GIoU/DIoU/IoU checked against hand-computed reference values.
  * Scale invariance: identical relative offsets on a tiny (<25px) box and a
    20x larger box must give identical shaped rewards (floor-free config) and
    near-identical rewards (default config).
  * Hard-zero-collapse protection: on all-miss groups the binary reward has
    EXACTLY zero group std / zero advantage, while the shaper keeps std > 0.
  * Gradient SNR vs binary hit/miss (and vs the legacy absolute-25px reward)
    on synthetic tiny vs large boxes, at scale-invariant offsets and at
    realistic native-pixel miss distances drawn from the real ScreenSpot-Pro
    error distribution.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
import unittest
from pathlib import Path

import torch

from tiny_iou_reward import (
    TinyIconRewardShaper,
    TinyRewardConfig,
    binary_hit_reward,
    box_diou,
    box_giou,
    box_iou,
    gradient_snr,
    group_relative_advantage,
    legacy_stage2_reward,
    normalized_l2_reward,
    point_diou_reward,
    scale_invariant_gaussian,
    smooth_inside_bonus,
)

WORK_DIR = Path(__file__).resolve().parent
JSONL_PATH = Path(
    "./training/results/"
    "stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
)

# Collected quantitative metrics -> written into metrics.json["key_metrics"].
METRICS: dict = {}

# ---------------------------------------------------------------------------
# canonical synthetic geometry (norm1000, matching stage_a_grpo.py convention)
# ---------------------------------------------------------------------------
CX, CY = 500.0, 500.0
# tiny icon: 24x18 native px on 1920x1080 (4:3, min side < 25px)
TINY_BW, TINY_BH = 24.0 / 1920.0 * 1000.0, 18.0 / 1080.0 * 1000.0  # 12.5, 16.667
# large box: exactly 20x the tiny box (480x360 native px, same aspect ratio)
LARGE_BW, LARGE_BH = 20.0 * TINY_BW, 20.0 * TINY_BH  # 250.0, 333.333
# tiny icon on a 4K screen: 20x20 native px
TINY4K_BW, TINY4K_BH = 20.0 / 3840.0 * 1000.0, 20.0 / 2160.0 * 1000.0  # 5.208, 9.259

WH_1920 = (1920.0, 1080.0)
WH_4K = (3840.0, 2160.0)


def make_box(cx: float, cy: float, bw: float, bh: float) -> list[float]:
    return [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]


TINY_BOX = make_box(CX, CY, TINY_BW, TINY_BH)
LARGE_BOX = make_box(CX, CY, LARGE_BW, LARGE_BH)
TINY4K_BOX = make_box(CX, CY, TINY4K_BW, TINY4K_BH)


def sample_preds(box: list[float], n: int = 128, seed: int = 1217) -> torch.Tensor:
    """Scale-invariant prediction sampling around ``box``.

    First half: uniform inside the box (offsets up to +-0.75 of the half
    extents).  Second half: outside at 1-4 GT diagonals along seeded random
    directions.  Because all offsets are expressed relative to the box size,
    the same seed yields exactly scaled configurations for scaled boxes.
    """
    g = torch.Generator().manual_seed(seed)
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    bw = box[2] - box[0]
    bh = box[3] - box[1]
    diag = math.hypot(bw, bh)
    n_in = n // 2
    frac = (torch.rand(n_in, 2, generator=g) * 2.0 - 1.0) * 0.75
    inside = torch.stack([cx + frac[:, 0] * bw / 2.0, cy + frac[:, 1] * bh / 2.0], dim=-1)
    ang = torch.rand(n - n_in, generator=g) * 2.0 * math.pi
    dist = 1.0 + 3.0 * torch.rand(n - n_in, generator=g)
    outside = torch.stack(
        [cx + torch.cos(ang) * dist * diag, cy + torch.sin(ang) * dist * diag], dim=-1
    )
    return torch.cat([inside, outside], dim=0)


def _expand_box(box: list[float], n: int) -> torch.Tensor:
    return torch.tensor(box, dtype=torch.float32).unsqueeze(0).expand(n, 4)


def _expand_wh(wh: tuple[float, float], n: int) -> torch.Tensor:
    return torch.tensor(wh, dtype=torch.float32).unsqueeze(0).expand(n, 2)


class TestTinyIouReward(unittest.TestCase):
    """All tests are deterministic (fixed seeds) and CPU-only."""

    # ------------------------------------------------------------------
    def test_01_reference_iou_giou_diou_values(self) -> None:
        """IoU/GIoU/DIoU match hand-computed reference values exactly."""
        cases = [
            # (pred, gt, iou, giou, diou)
            ([0, 0, 2, 2], [1, 1, 3, 3], 1 / 7, -5 / 63, 2 / 63),
            ([0, 0, 1, 1], [2, 2, 3, 3], 0.0, -7 / 9, -4 / 9),
            ([0, 0, 4, 4], [1, 1, 2, 2], 1 / 16, 1 / 16, 0.046875),
            ([3, 3, 9, 9], [3, 3, 9, 9], 1.0, 1.0, 1.0),
        ]
        max_err = {"iou": 0.0, "giou": 0.0, "diou": 0.0}
        for pred, gt, e_iou, e_giou, e_diou in cases:
            p = torch.tensor([pred], dtype=torch.float32)
            g = torch.tensor([gt], dtype=torch.float32)
            iou = float(box_iou(p, g)[0])
            giou = float(box_giou(p, g)[0])
            diou = float(box_diou(p, g)[0])
            max_err["iou"] = max(max_err["iou"], abs(iou - e_iou))
            max_err["giou"] = max(max_err["giou"], abs(giou - e_giou))
            max_err["diou"] = max(max_err["diou"], abs(diou - e_diou))
            self.assertAlmostEqual(iou, e_iou, places=5)
            self.assertAlmostEqual(giou, e_giou, places=5)
            self.assertAlmostEqual(diou, e_diou, places=5)
        METRICS["reference_max_abs_err"] = max_err
        self.assertLess(max(max_err.values()), 1e-5)

    # ------------------------------------------------------------------
    def test_02_reward_bounds_random_boxes(self) -> None:
        """IoU in [0,1], GIoU/DIoU in [-1,1], GIoU <= IoU, DIoU <= IoU (512 random pairs)."""
        g = torch.Generator().manual_seed(17)
        n = 512

        def rand_boxes() -> torch.Tensor:
            cx = 100.0 + 800.0 * torch.rand(n, generator=g)
            cy = 100.0 + 800.0 * torch.rand(n, generator=g)
            bw = 5.0 + 295.0 * torch.rand(n, generator=g)
            bh = 5.0 + 295.0 * torch.rand(n, generator=g)
            return torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=-1)

        pb, gb = rand_boxes(), rand_boxes()
        iou = box_iou(pb, gb)
        giou = box_giou(pb, gb)
        diou = box_diou(pb, gb)
        self.assertGreaterEqual(float(iou.min()), 0.0)
        self.assertLessEqual(float(iou.max()), 1.0)
        self.assertGreaterEqual(float(giou.min()), -1.0 - 1e-5)
        self.assertLessEqual(float(giou.max()), 1.0 + 1e-5)
        self.assertGreaterEqual(float(diou.min()), -1.0 - 1e-5)
        self.assertLessEqual(float(diou.max()), 1.0 + 1e-5)
        self.assertTrue(bool((giou <= iou + 1e-5).all()))
        self.assertTrue(bool((diou <= iou + 1e-5).all()))
        METRICS["bounds_random_boxes"] = {
            "n": n,
            "iou_min": float(iou.min()),
            "iou_max": float(iou.max()),
            "giou_min": float(giou.min()),
            "giou_max": float(giou.max()),
            "diou_min": float(diou.min()),
            "diou_max": float(diou.max()),
        }

    # ------------------------------------------------------------------
    def test_03_smooth_inside_bonus_shape(self) -> None:
        """Smooth inside bonus: ~1 deep inside, ~0 far outside, ~0.5 at edge,
        strictly monotone along a ray, non-zero gradient at the edge."""
        box = torch.tensor(TINY_BOX, dtype=torch.float32)
        center = torch.tensor([[CX, CY]])
        far = torch.tensor([[CX + 200.0, CY + 200.0]])
        edge = torch.tensor([[TINY_BOX[0], CY]])  # left-edge midpoint
        b_center = float(smooth_inside_bonus(center, box)[0])
        b_far = float(smooth_inside_bonus(far, box)[0])
        b_edge = float(smooth_inside_bonus(edge, box)[0])
        self.assertGreater(b_center, 0.95)
        self.assertLess(b_far, 1e-3)
        self.assertGreater(b_edge, 0.3)
        self.assertLess(b_edge, 0.6)
        # strictly decreasing along +x ray (offsets in units of bw)
        offs = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]) * TINY_BW
        ray = torch.stack([CX + offs, torch.full_like(offs, CY)], dim=-1)
        vals = smooth_inside_bonus(ray, box)
        self.assertTrue(bool((vals[:-1] > vals[1:]).all()))
        # non-zero gradient at the edge (binary hit has none)
        p = edge.clone().requires_grad_(True)
        r = smooth_inside_bonus(p, box)
        grad = torch.autograd.grad(r.sum(), p)[0]
        self.assertGreater(float(grad.abs().sum()), 1e-3)
        METRICS["smooth_inside_bonus"] = {
            "at_center": b_center,
            "at_edge_midpoint": b_edge,
            "far_outside": b_far,
            "edge_grad_abs_sum": float(grad.abs().sum()),
        }

    # ------------------------------------------------------------------
    def test_04_scale_invariance_exact(self) -> None:
        """With collapse floors disabled, every shaped term is EXACTLY scale
        invariant: tiny box vs 20x large box at identical relative offsets."""
        cfg = TinyRewardConfig(gauss_sigma_floor_norm=0.0, inside_tau_min_norm=0.0)
        shaper = TinyIconRewardShaper(cfg)
        preds_t = sample_preds(TINY_BOX, n=128, seed=1217)
        preds_l = sample_preds(LARGE_BOX, n=128, seed=1217)
        out_t = shaper.reward(preds_t, torch.tensor(TINY_BOX))
        out_l = shaper.reward(preds_l, torch.tensor(LARGE_BOX))
        max_dev = 0.0
        for key in (
            "reward",
            "r_inside",
            "r_gauss",
            "r_l2",
            "r_diou_point",
            "r_lifeline",
            "d_center_norm",
            "d_box_norm",
        ):
            dev = float((out_t[key] - out_l[key]).abs().max())
            max_dev = max(max_dev, dev)
            self.assertLess(dev, 1e-4, f"scale invariance violated for {key}: {dev}")
        METRICS["scale_invariance_max_abs_dev_floor0"] = max_dev

    # ------------------------------------------------------------------
    def test_05_scale_invariance_default_floor(self) -> None:
        """With default collapse-protection floors the deviation stays small."""
        shaper = TinyIconRewardShaper()
        preds_t = sample_preds(TINY_BOX, n=128, seed=1217)
        preds_l = sample_preds(LARGE_BOX, n=128, seed=1217)
        out_t = shaper.reward(preds_t, torch.tensor(TINY_BOX))
        out_l = shaper.reward(preds_l, torch.tensor(LARGE_BOX))
        devs = {
            key: float((out_t[key] - out_l[key]).abs().max())
            for key in ("reward", "r_inside", "r_gauss", "r_l2", "r_diou_point", "r_lifeline")
        }
        METRICS["scale_invariance_max_abs_dev_default_floor"] = devs
        self.assertLess(devs["reward"], 0.05)
        # floors only affect the Gaussian term materially; L2/DIoU/lifeline exact
        self.assertLess(devs["r_l2"], 1e-4)
        self.assertLess(devs["r_diou_point"], 1e-4)
        self.assertLess(devs["r_lifeline"], 1e-4)

    # ------------------------------------------------------------------
    def test_06_tiny_detection(self) -> None:
        """is_tiny matches stage_a_grpo.py: min native-px side < 25 (strict)."""
        shaper = TinyIconRewardShaper()

        def tiny(box: list[float], wh: tuple[float, float]) -> bool:
            return bool(
                shaper.is_tiny(
                    torch.tensor([box], dtype=torch.float32),
                    torch.tensor([wh], dtype=torch.float32),
                )[0]
            )

        self.assertTrue(tiny(TINY_BOX, WH_1920))  # 24x18 px
        self.assertTrue(tiny(TINY4K_BOX, WH_4K))  # 20x20 px on 4K
        self.assertFalse(tiny(LARGE_BOX, WH_1920))  # 480x360 px
        # NOTE: the exact 25.0px boundary is fp32-rounding sensitive (25/1920*1000
        # round-trips to 24.99996px in fp32 -- identical behavior to
        # stage_a_grpo.py), so the boundary is tested with 0.01px margins.
        self.assertFalse(tiny(make_box(CX, CY, 25.01 / 1920 * 1000, 50.0 / 1080 * 1000), WH_1920))
        self.assertTrue(tiny(make_box(CX, CY, 24.99 / 1920 * 1000, 50.0 / 1080 * 1000), WH_1920))

    # ------------------------------------------------------------------
    def test_07_hard_zero_collapse_protection(self) -> None:
        """All-miss groups (G=8, realistic 80-400px misses on a 4K tiny icon):
        binary reward collapses EXACTLY (std=0, adv=0); the shaper does not."""
        g = torch.Generator().manual_seed(717)
        bsz, grp = 8, 8
        dists_px = 80.0 + 320.0 * torch.rand(bsz, grp, generator=g)
        angs = 2.0 * math.pi * torch.rand(bsz, grp, generator=g)
        off_x = torch.cos(angs) * dists_px / WH_4K[0] * 1000.0
        off_y = torch.sin(angs) * dists_px / WH_4K[1] * 1000.0
        preds = torch.stack([CX + off_x, CY + off_y], dim=-1)  # [B,G,2]
        gt = _expand_box(TINY4K_BOX, bsz)  # [B,4]
        wh = _expand_wh(WH_4K, bsz)

        r_bin = binary_hit_reward(preds, gt)
        adv_bin, st_bin = group_relative_advantage(r_bin)
        std_bin = float(r_bin.std(dim=-1, unbiased=False).mean())
        self.assertEqual(std_bin, 0.0)  # exact hard-zero collapse
        self.assertEqual(float(adv_bin.abs().max()), 0.0)
        self.assertEqual(st_bin["collapsed_group_frac"], 1.0)

        r_leg = legacy_stage2_reward(preds, gt, wh)
        adv_leg, st_leg = group_relative_advantage(r_leg)
        std_leg = float(r_leg.std(dim=-1, unbiased=False).mean())

        shaper = TinyIconRewardShaper()
        out = shaper.reward(preds, gt, orig_wh=wh)
        r_sh = out["reward"]
        adv_sh, st_sh = shaper.group_advantage(r_sh)
        std_sh = float(r_sh.std(dim=-1, unbiased=False).mean())

        self.assertTrue(bool(out["is_tiny"].all()))
        self.assertGreater(std_sh, 0.01)
        self.assertGreater(std_sh, 5.0 * max(std_leg, 1e-12))
        self.assertEqual(st_sh["collapsed_group_frac"], 0.0)
        self.assertGreater(float(adv_sh.abs().max()), 0.1)
        self.assertLess(abs(float(adv_sh.mean())), 1e-5)
        METRICS["group_collapse_all_miss"] = {
            "n_groups": bsz,
            "group_size": grp,
            "miss_distance_px_range": [80.0, 400.0],
            "binary_group_std": std_bin,
            "binary_adv_abs_max": float(adv_bin.abs().max()),
            "binary_collapsed_frac": st_bin["collapsed_group_frac"],
            "legacy_group_std": std_leg,
            "legacy_adv_abs_max": float(adv_leg.abs().max()),
            "legacy_collapsed_frac": st_leg["collapsed_group_frac"],
            "shaper_group_std": std_sh,
            "shaper_adv_abs_max": float(adv_sh.abs().max()),
            "shaper_collapsed_frac": st_sh["collapsed_group_frac"],
            "shaper_over_legacy_std_ratio": std_sh / max(std_leg, 1e-12),
        }

    # ------------------------------------------------------------------
    def test_08_gradient_snr_binary_vs_shaper(self) -> None:
        """Gradient SNR toward GT center, binary vs legacy vs shaper, on tiny
        vs large boxes at scale-invariant relative offsets (N=128 each)."""
        shaper = TinyIconRewardShaper()
        n = 128
        results: dict[str, dict] = {}
        for scale, box in (("tiny", TINY_BOX), ("large", LARGE_BOX)):
            preds = sample_preds(box, n=n, seed=1217)
            gt = _expand_box(box, n)
            wh = _expand_wh(WH_1920, n)
            arms = {
                "binary": lambda p, gt=gt: binary_hit_reward(p, gt),
                "legacy": lambda p, gt=gt, wh=wh: legacy_stage2_reward(p, gt, wh),
                "shaper": lambda p, gt=gt: shaper.reward(p, gt)["reward"],
            }
            for arm, fn in arms.items():
                results[f"{arm}_{scale}"] = gradient_snr(fn, preds, gt)

        for scale in ("tiny", "large"):
            rb = results[f"binary_{scale}"]
            self.assertFalse(rb["has_grad_path"])
            self.assertEqual(rb["snr"], 0.0)
            self.assertEqual(rb["nonzero_grad_frac"], 0.0)
            rs = results[f"shaper_{scale}"]
            self.assertTrue(rs["has_grad_path"])
            self.assertEqual(rs["nonzero_grad_frac"], 1.0)
            self.assertGreaterEqual(rs["toward_center_frac"], 0.95)
            self.assertGreater(rs["snr"], 0.5)

        ratio = results["shaper_tiny"]["snr"] / max(results["shaper_large"]["snr"], 1e-12)
        self.assertGreater(ratio, 0.5)
        self.assertLess(ratio, 2.0)
        self.assertGreater(results["shaper_tiny"]["snr"], results["legacy_tiny"]["snr"])
        METRICS["gradient_snr_scale_invariant_offsets"] = {
            k: {kk: vv for kk, vv in v.items()} for k, v in results.items()
        }
        METRICS["gradient_snr_shaper_tiny_over_large"] = ratio

    # ------------------------------------------------------------------
    def test_09_gradient_snr_realistic_miss_distances(self) -> None:
        """Tiny 20px icon on 4K, per-distance gradient comparison at realistic
        native miss distances (30/83.41/150/227.3/400 px -- quantiles of the real
        ScreenSpot-Pro tiny-icon s1 error distribution; median 83.41px, mean
        227.3px).  The legacy absolute-25px exponential decays with NATIVE
        distance while the shaper decays with box DIAGONALS, so the shaper's
        gradient advantage grows from ~2.5x at 30px to >100x at the mean miss
        distance and >1000x at 400px.  Binary SNR is exactly 0 everywhere."""
        shaper = TinyIconRewardShaper()
        n = 64
        dists = [30.0, 83.41, 150.0, 227.3, 400.0]
        per_distance: dict[str, dict] = {}
        for d in dists:
            g = torch.Generator().manual_seed(917)
            angs = 2.0 * math.pi * torch.rand(n, generator=g)
            off_x = torch.cos(angs) * d / WH_4K[0] * 1000.0
            off_y = torch.sin(angs) * d / WH_4K[1] * 1000.0
            preds = torch.stack([CX + off_x, CY + off_y], dim=-1)
            gt = _expand_box(TINY4K_BOX, n)
            wh = _expand_wh(WH_4K, n)
            rb = gradient_snr(lambda p: binary_hit_reward(p, gt), preds, gt)
            rl = gradient_snr(lambda p: legacy_stage2_reward(p, gt, wh), preds, gt)
            rs = gradient_snr(lambda p: shaper.reward(p, gt)["reward"], preds, gt)
            ratio = rs["mean_grad_norm"] / max(rl["mean_grad_norm"], 1e-30)
            per_distance[f"{d}px"] = {
                "binary_snr": rb["snr"],
                "legacy_mean_grad_norm": rl["mean_grad_norm"],
                "shaper_mean_grad_norm": rs["mean_grad_norm"],
                "shaper_over_legacy_grad_ratio": ratio,
                "legacy_snr": rl["snr"],
                "shaper_snr": rs["snr"],
                "shaper_nonzero_grad_frac": rs["nonzero_grad_frac"],
                "shaper_toward_center_frac": rs["toward_center_frac"],
            }
            self.assertEqual(rb["snr"], 0.0)
            self.assertEqual(rs["nonzero_grad_frac"], 1.0)
            self.assertGreater(ratio, 2.0)
        # at/beyond the real MEAN miss distance the legacy 25px-absolute scale
        # has decayed orders of magnitude more than the scale-invariant shaper
        self.assertGreater(per_distance["227.3px"]["shaper_over_legacy_grad_ratio"], 50.0)
        self.assertGreater(per_distance["400.0px"]["shaper_over_legacy_grad_ratio"], 1000.0)
        METRICS["gradient_snr_realistic_miss_tiny4k"] = {
            "miss_distances_px": dists,
            "note": "median real tiny s1 err = 83.41px, mean = 227.3px (4K native)",
            "per_distance": per_distance,
        }

    # ------------------------------------------------------------------
    def test_10_reward_monotonicity(self) -> None:
        """Total shaped reward strictly decreases along rays away from center
        (tiny and large boxes, +x and 45-degree directions)."""
        shaper = TinyIconRewardShaper()
        violations = 0
        for box in (TINY_BOX, LARGE_BOX):
            bw = box[2] - box[0]
            bh = box[3] - box[1]
            diag = math.hypot(bw, bh)
            dists = torch.tensor([0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0]) * diag
            for dxu, dyu in ((1.0, 0.0), (math.sqrt(0.5), math.sqrt(0.5))):
                pts = torch.stack([CX + dists * dxu, CY + dists * dyu], dim=-1)
                vals = shaper.reward(pts, torch.tensor(box))["reward"]
                violations += int((vals[:-1] <= vals[1:]).sum())
        METRICS["monotonicity_violations"] = violations
        self.assertEqual(violations, 0)

    # ------------------------------------------------------------------
    def test_11_group_advantage_normalization(self) -> None:
        """GRPO advantage: zero-mean/unit-std per non-collapsed group; collapsed
        groups flagged and zeroed."""
        g = torch.Generator().manual_seed(11)
        r = torch.randn(64, 8, generator=g)
        adv, stats = group_relative_advantage(r)
        self.assertLess(float(adv.mean(dim=-1).abs().max()), 1e-5)
        stds = adv.std(dim=-1, unbiased=False)
        self.assertGreater(float(stds.min()), 0.9)
        self.assertLess(float(stds.max()), 1.1)
        self.assertEqual(stats["collapsed_group_frac"], 0.0)
        # collapsed groups: constant rewards -> zero advantage, flagged
        r_mix = torch.cat([r, torch.ones(4, 8)], dim=0)
        adv_mix, stats_mix = group_relative_advantage(r_mix)
        self.assertEqual(float(adv_mix[64:].abs().max()), 0.0)
        self.assertAlmostEqual(stats_mix["collapsed_group_frac"], 4.0 / 68.0, places=6)
        METRICS["group_advantage"] = {
            "adv_mean_abs_max": float(adv.mean(dim=-1).abs().max()),
            "adv_std_min": float(stds.min()),
            "adv_std_max": float(stds.max()),
            "collapsed_frac_mixed": stats_mix["collapsed_group_frac"],
        }

    # ------------------------------------------------------------------
    def test_12_determinism(self) -> None:
        """Same inputs -> bit-identical outputs (reward components and SNR)."""
        shaper = TinyIconRewardShaper()
        preds = sample_preds(TINY_BOX, n=64, seed=5)
        gt = torch.tensor(TINY_BOX)
        out1 = shaper.reward(preds, gt)
        out2 = shaper.reward(preds, gt)
        for key in out1:
            self.assertTrue(torch.equal(out1[key], out2[key]), key)
        fn = lambda p: shaper.reward(p, _expand_box(TINY_BOX, p.shape[0]))["reward"]
        s1 = gradient_snr(fn, preds, _expand_box(TINY_BOX, 64))
        s2 = gradient_snr(fn, preds, _expand_box(TINY_BOX, 64))
        self.assertEqual(s1, s2)
        METRICS["determinism"] = {"bit_identical_repeat": True}

    # ------------------------------------------------------------------
    def test_13_real_data_context(self) -> None:
        """Read-only aggregate context from the reference forensics JSONL
        (no per-sample GT coordinates are used by any trainable component)."""
        self.assertTrue(JSONL_PATH.is_file(), f"reference JSONL missing: {JSONL_PATH}")
        with open(JSONL_PATH, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        n = len(rows)
        tiny = [r for r in rows if r.get("is_tiny_lt25px")]
        n_tiny = len(tiny)
        self.assertEqual(n, 1581)
        self.assertEqual(n_tiny, 880)
        min_dims = [float(r["min_dim_px"]) for r in tiny]
        median_min_dim = statistics.median(min_dims)
        hit_rate = sum(1 for r in tiny if r.get("s1_hit_unified")) / n_tiny
        errs = [float(r["s1_err_uni"]) for r in tiny if r.get("s1_err_uni") is not None]
        median_err = statistics.median(errs)
        legacy_r_dist_at_median_err = 0.25 * math.exp(-median_err / 25.0)
        # motivation checks: tiny icons dominate and mostly miss -> binary collapse
        self.assertGreater(n_tiny / n, 0.5)
        self.assertLess(hit_rate, 0.15)
        self.assertLess(legacy_r_dist_at_median_err, 0.01)
        METRICS["real_data_context"] = {
            "source": str(JSONL_PATH),
            "n_rows": n,
            "n_tiny_lt25px": n_tiny,
            "tiny_frac": n_tiny / n,
            "tiny_min_dim_px_median": median_min_dim,
            "tiny_min_dim_px_min": min(min_dims),
            "tiny_s1_hit_rate": hit_rate,
            "tiny_s1_err_px_median": median_err,
            "legacy_r_dist_at_tiny_median_err": legacy_r_dist_at_median_err,
        }


# ---------------------------------------------------------------------------
# metrics.json writer + entry point
# ---------------------------------------------------------------------------

LEAKAGE_CHECK = (
    "No fitting or model training occurs anywhere in this job: the shaper is a pure, "
    "parameter-free function (0 trainable params) of (predicted coords, GT bbox) used solely "
    "to score GRPO rollouts, exactly like the existing verifiable geometric rewards in "
    "stage_a_grpo.py. GT boxes are never inputs to any policy/network -- only to the reward "
    "scorer -- so zero GT peeking by construction. Unit tests use only synthetic boxes from "
    "fixed-seed torch.Generator instances (seeds 5/11/17/717/917/1217) plus READ-ONLY aggregate "
    "counts (n_rows, n_tiny, medians, hit rate) over the reference forensics JSONL; no "
    "per-sample GT coordinates feed any trainable component and no weights are updated. There "
    "is no train/test split because nothing is fit; the JSONL is opened read-only and never "
    "written. All file writes are confined to the job working directory."
)

NOTES = (
    "Continuous scale-invariant GRPO reward shaper for tiny icons (<25px): smooth sigmoid "
    "inside-box bonus + scale-invariant Gaussian kernel + normalized-L2 distance shaping + "
    "point-DIoU + always-on wide lifeline term (hard-zero-collapse protection), plus box "
    "GIoU/DIoU for box-emitting policies. Measured on synthetic tiny vs large boxes: binary "
    "hit/miss has no gradient path at all (SNR=0, nonzero-grad-frac=0) and EXACTLY zero group "
    "variance on all-miss groups, while the shaper reaches nonzero-grad-frac=1.0 with positive "
    "gradient SNR at both scales (near-identical SNR across a 20x scale change) and keeps "
    "group std > 0 on all-miss groups where binary collapses exactly. See NOTES.md for "
    "formulas, full numbers, and the v12 integration recommendation."
)


def main() -> int:
    t0 = time.perf_counter()
    suite = unittest.TestLoader().loadTestsFromTestCase(TestTinyIouReward)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    runtime = time.perf_counter() - t0

    tests_failed = len(result.failures) + len(result.errors)
    tests_passed = result.testsRun - tests_failed
    test_exit = 0 if result.wasSuccessful() else 1

    key_metrics = dict(METRICS)
    key_metrics["trainable_params"] = 0
    key_metrics["test_runtime_sec"] = round(runtime, 3)

    metrics = {
        "job_id": "v12_17_grpo_tiny_iou_dist",
        "subcat": "v12_heads_and_grpo",
        "title": "Continuous tiny-icon (<25px) GIoU/DIoU + L2 GRPO reward shaper",
        "test_exit": int(test_exit),
        "tests_passed": int(tests_passed),
        "tests_failed": int(tests_failed),
        "key_metrics": key_metrics,
        "leakage_check": LEAKAGE_CHECK,
        "notes": NOTES,
    }
    out_path = WORK_DIR / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if test_exit == 0 else "FAIL"
    print("=" * 60)
    print(f"{status}: {tests_passed}/{result.testsRun} tests passed, "
          f"{tests_failed} failed in {runtime:.2f}s")
    print(f"metrics written to {out_path}")
    print("=" * 60)
    return test_exit


if __name__ == "__main__":
    sys.exit(main())
