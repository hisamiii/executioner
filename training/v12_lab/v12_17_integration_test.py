#!/usr/bin/env python3
"""CPU-only smoke test for v12_17 TinyIconRewardShaper integration.

Verifies that the shaper produces stronger, better-directed gradients than
the legacy stage-2 reward on synthetic tiny-icon miss cases — the core claim
justifying integration into stage_a_grpo.compute_grpo_rewards.

Run:
    ./training/.venv/bin/python \
        ./training/v12_lab/v12_17_integration_test.py

Exit 0 iff all checks pass. CPU-only, deterministic (fixed seeds), no network,
no GPU/NPU, no reads outside the v12_lab directory.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
V12_17_DIR = HERE / "v12_17_grpo_tiny_iou_dist"
if str(V12_17_DIR) not in sys.path:
    sys.path.insert(0, str(V12_17_DIR))

from tiny_iou_reward import (  # noqa: E402
    TinyIconRewardShaper,
    TinyRewardConfig,
    gradient_snr,
    group_relative_advantage,
    legacy_stage2_reward,
)

SEED = 20261223
RESULTS: dict[str, object] = {}
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)
    RESULTS[name] = {"pass": cond, "detail": detail}


def make_tiny_miss_batch(
    n: int,
    orig_w: int = 3840,
    orig_h: int = 2160,
    tiny_px_max: float = 25.0,
    miss_dist_px_range: tuple[float, float] = (40.0, 300.0),
    seed: int = SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthetic batch of tiny-icon GT boxes + miss predictions at realistic 4K distances.

    Returns (pred_xy [N,2] norm1000, gt_box [N,4] norm1000, orig_wh [N,2]).
    """
    g = torch.Generator().manual_seed(seed)
    orig_wh = torch.tensor([[float(orig_w), float(orig_h)]], dtype=torch.float32).expand(n, 2).clone()

    # Tiny GT boxes: min side < tiny_px_max native px, random position.
    bw_px = torch.rand(n, generator=g) * (tiny_px_max - 8.0) + 8.0   # 8..25 px
    bh_px = torch.rand(n, generator=g) * (tiny_px_max - 8.0) + 8.0
    bw_norm = bw_px / orig_w * 1000.0
    bh_norm = bh_px / orig_h * 1000.0
    cx_norm = torch.rand(n, generator=g) * (1000.0 - bw_norm) + bw_norm / 2.0
    cy_norm = torch.rand(n, generator=g) * (1000.0 - bh_norm) + bh_norm / 2.0
    gt_box = torch.stack(
        [cx_norm - bw_norm / 2.0, cy_norm - bh_norm / 2.0,
         cx_norm + bw_norm / 2.0, cy_norm + bh_norm / 2.0],
        dim=-1,
    )  # [N, 4]

    # Miss predictions: offset from GT center by realistic tiny-icon miss distance.
    miss_px = torch.rand(n, generator=g) * (miss_dist_px_range[1] - miss_dist_px_range[0]) + miss_dist_px_range[0]
    angle = torch.rand(n, generator=g) * 2.0 * math.pi
    dx_norm = miss_px * torch.cos(angle) / orig_w * 1000.0
    dy_norm = miss_px * torch.sin(angle) / orig_h * 1000.0
    pred_xy = torch.stack([cx_norm + dx_norm, cy_norm + dy_norm], dim=-1).clamp(0.0, 1000.0)  # [N, 2]

    return pred_xy, gt_box, orig_wh


def main() -> int:
    print("=" * 72)
    print("v12_17 integration smoke test — TinyIconRewardShaper vs legacy reward")
    print(f"torch {torch.__version__} | device=cpu | seed={SEED}")
    print("=" * 72)

    shaper = TinyIconRewardShaper()
    n = 256

    # ------------------------------------------------------------------
    # Test 1: gradient SNR on tiny-icon misses — shaper vs legacy
    # ------------------------------------------------------------------
    print("\n[1] gradient SNR on synthetic tiny-icon misses (n=%d, 4K 3840x2160)" % n)
    pred_xy, gt_box, orig_wh = make_tiny_miss_batch(n)

    # Verify all GT boxes are indeed tiny (< 25px min side)
    is_tiny = shaper.is_tiny(gt_box, orig_wh)
    check("all_gt_boxes_tiny", bool(is_tiny.all()), f"{int(is_tiny.sum())}/{n} tiny")

    # Verify all predictions are misses (outside GT box)
    px, py = pred_xy[:, 0], pred_xy[:, 1]
    inside = (px >= gt_box[:, 0]) & (px <= gt_box[:, 2]) & (py >= gt_box[:, 1]) & (py <= gt_box[:, 3])
    check("all_predictions_miss", not bool(inside.any()), f"{int((~inside).sum())}/{n} miss")

    # Legacy reward gradient SNR
    def legacy_fn(p: torch.Tensor) -> torch.Tensor:
        return legacy_stage2_reward(p, gt_box, orig_wh)

    snr_legacy = gradient_snr(legacy_fn, pred_xy, gt_box)
    print(f"  legacy:  snr={snr_legacy['snr']:.4f}  signal={snr_legacy['signal']:.6f}  "
          f"nonzero_grad_frac={snr_legacy['nonzero_grad_frac']:.4f}  "
          f"toward_center_frac={snr_legacy['toward_center_frac']:.4f}  "
          f"mean_grad_norm={snr_legacy['mean_grad_norm']:.8f}")

    # Shaper reward gradient SNR
    def shaper_fn(p: torch.Tensor) -> torch.Tensor:
        return shaper.reward(pred_xy=p, gt_box=gt_box)["reward"]

    snr_shaper = gradient_snr(shaper_fn, pred_xy, gt_box)
    print(f"  shaper:  snr={snr_shaper['snr']:.4f}  signal={snr_shaper['signal']:.6f}  "
          f"nonzero_grad_frac={snr_shaper['nonzero_grad_frac']:.4f}  "
          f"toward_center_frac={snr_shaper['toward_center_frac']:.4f}  "
          f"mean_grad_norm={snr_shaper['mean_grad_norm']:.8f}")

    RESULTS["snr_legacy"] = snr_legacy
    RESULTS["snr_shaper"] = snr_shaper

    check("shaper_has_grad_path", snr_shaper["has_grad_path"])
    check("shaper_nonzero_grad_all", snr_shaper["nonzero_grad_frac"] >= 0.99,
          f"{snr_shaper['nonzero_grad_frac']:.4f}")
    check("shaper_toward_center_majority", snr_shaper["toward_center_frac"] > 0.9,
          f"{snr_shaper['toward_center_frac']:.4f}")
    check("shaper_grad_norm_gt_legacy",
          snr_shaper["mean_grad_norm"] > snr_legacy["mean_grad_norm"] * 2.0,
          f"shaper={snr_shaper['mean_grad_norm']:.8f} vs legacy={snr_legacy['mean_grad_norm']:.8f} "
          f"({snr_shaper['mean_grad_norm'] / max(snr_legacy['mean_grad_norm'], 1e-12):.1f}x)")

    # ------------------------------------------------------------------
    # Test 1b: gradient at mean miss distance (227px) — where legacy decays
    # ------------------------------------------------------------------
    print("\n[1b] gradient at mean miss distance (227px, 4K) — legacy dense term ~3e-5")
    pred_far, gt_far, owh_far = make_tiny_miss_batch(
        128, miss_dist_px_range=(220.0, 235.0), seed=SEED + 10
    )
    snr_legacy_far = gradient_snr(
        lambda p: legacy_stage2_reward(p, gt_far, owh_far), pred_far, gt_far
    )
    snr_shaper_far = gradient_snr(
        lambda p: shaper.reward(pred_xy=p, gt_box=gt_far)["reward"], pred_far, gt_far
    )
    grad_ratio_far = snr_shaper_far["mean_grad_norm"] / max(snr_legacy_far["mean_grad_norm"], 1e-12)
    print(f"  legacy:  mean_grad_norm={snr_legacy_far['mean_grad_norm']:.10f}")
    print(f"  shaper:  mean_grad_norm={snr_shaper_far['mean_grad_norm']:.10f}  ratio={grad_ratio_far:.1f}x")
    RESULTS["snr_legacy_far"] = snr_legacy_far
    RESULTS["snr_shaper_far"] = snr_shaper_far
    check("shaper_grad_dominates_at_mean_miss", grad_ratio_far > 5.0, f"{grad_ratio_far:.1f}x")

    # ------------------------------------------------------------------
    # Test 2: group collapse — all-miss groups at large miss distances
    # ------------------------------------------------------------------
    print("\n[2] group collapse on all-miss groups (G=8, miss 200-400px, 4K)")
    n_groups = 64
    g_size = 8
    # Use large miss distances where legacy dense term exp(-d/25px) decays to ~0
    pred_g, gt_g, owh_g = make_tiny_miss_batch(
        n_groups * g_size, miss_dist_px_range=(200.0, 400.0), seed=SEED + 1
    )
    pred_g = pred_g.reshape(n_groups, g_size, 2)
    gt_g = gt_g.reshape(n_groups, g_size, 4)
    owh_g = owh_g.reshape(n_groups, g_size, 2)

    # Legacy rewards per group
    legacy_rewards = legacy_stage2_reward(pred_g, gt_g, owh_g)  # [n_groups, G]
    _, legacy_stats = group_relative_advantage(legacy_rewards)
    print(f"  legacy:  collapsed_frac={legacy_stats['collapsed_group_frac']:.4f}  "
          f"mean_std={legacy_stats['mean_group_std']:.10f}  min_std={legacy_stats['min_group_std']:.10f}")

    # Shaper rewards per group
    shaper_rewards = shaper.reward(pred_xy=pred_g, gt_box=gt_g)["reward"]  # [n_groups, G]
    _, shaper_stats = group_relative_advantage(shaper_rewards)
    print(f"  shaper:  collapsed_frac={shaper_stats['collapsed_group_frac']:.4f}  "
          f"mean_std={shaper_stats['mean_group_std']:.10f}  min_std={shaper_stats['min_group_std']:.10f}")

    RESULTS["legacy_group_stats"] = legacy_stats
    RESULTS["shaper_group_stats"] = shaper_stats

    # At large miss distances the legacy dense term decays toward zero,
    # so group std is very small. The shaper's lifeline term keeps std healthy.
    std_ratio = shaper_stats["mean_group_std"] / max(legacy_stats["mean_group_std"], 1e-12)
    check("legacy_std_much_smaller_than_shaper", std_ratio > 3.0,
          f"shaper/legacy std ratio={std_ratio:.1f}x (legacy={legacy_stats['mean_group_std']:.10f}, shaper={shaper_stats['mean_group_std']:.10f})")
    check("shaper_no_collapsed_groups", shaper_stats["collapsed_group_frac"] == 0.0,
          f"{shaper_stats['collapsed_group_frac']:.4f}")
    check("shaper_min_std_positive", shaper_stats["min_group_std"] > 1e-6,
          f"{shaper_stats['min_group_std']:.8f}")

    # ------------------------------------------------------------------
    # Test 3: reward magnitude at realistic miss distances
    # ------------------------------------------------------------------
    print("\n[3] reward magnitude at realistic tiny-icon miss distances")
    # Median tiny miss ~83px, mean ~227px on 4K (from forensics)
    for label, dist_px in [("median_83px", 83.0), ("mean_227px", 227.0)]:
        pred_d, gt_d, owh_d = make_tiny_miss_batch(
            32, miss_dist_px_range=(dist_px - 1.0, dist_px + 1.0), seed=SEED + 2
        )
        r_legacy = legacy_stage2_reward(pred_d, gt_d, owh_d).mean().item()
        r_shaper = shaper.reward(pred_xy=pred_d, gt_box=gt_d)["reward"].mean().item()
        ratio = r_shaper / max(r_legacy, 1e-12)
        print(f"  {label}: legacy={r_legacy:.6f}  shaper={r_shaper:.6f}  ratio={ratio:.1f}x")
        RESULTS[f"reward_{label}"] = {"legacy": r_legacy, "shaper": r_shaper, "ratio": ratio}
        check(f"shaper_reward_stronger_{label}", ratio > 5.0, f"{ratio:.1f}x")

    # ------------------------------------------------------------------
    # Test 4: scale invariance — same relative offset, different box sizes
    # ------------------------------------------------------------------
    print("\n[4] scale invariance — same relative miss at 20px vs 400px boxes")
    g = torch.Generator().manual_seed(SEED + 3)
    for label, box_px in [("tiny_20px", 20.0), ("large_400px", 400.0)]:
        bw_norm = box_px / 3840.0 * 1000.0
        bh_norm = box_px / 2160.0 * 1000.0
        cx, cy = 500.0, 500.0
        gt = torch.tensor([[cx - bw_norm / 2, cy - bh_norm / 2, cx + bw_norm / 2, cy + bh_norm / 2]])
        # Miss at 2x box diagonal from center (same relative offset)
        diag_norm = math.sqrt(bw_norm ** 2 + bh_norm ** 2)
        pred = torch.tensor([[cx + 2.0 * diag_norm, cy]])
        r = shaper.reward(pred_xy=pred, gt_box=gt)["reward"].item()
        print(f"  {label}: shaper_reward={r:.6f}")
        RESULTS[f"scale_inv_{label}"] = r

    tiny_r = RESULTS["scale_inv_tiny_20px"]
    large_r = RESULTS["scale_inv_large_400px"]
    scale_dev = abs(tiny_r - large_r) / max(abs(tiny_r), abs(large_r), 1e-12)
    check("scale_invariance_dev_small", scale_dev < 0.05, f"dev={scale_dev:.4f}")

    # ------------------------------------------------------------------
    # Test 5: patched compute_grpo_rewards simulation
    # ------------------------------------------------------------------
    print("\n[5] simulated patched compute_grpo_rewards (stage-2, flag on vs off)")
    pred_s, gt_s, owh_s = make_tiny_miss_batch(64, seed=SEED + 4)
    pred_s = pred_s.reshape(8, 8, 2)   # [B=8, G=8, 2]
    gt_s = gt_s.reshape(8, 8, 4)[:, 0, :]  # [B=8, 4] — one GT box per query
    owh_s = owh_s.reshape(8, 8, 2)[:, 0, :]  # [B=8, 2]

    # Legacy path (flag off) — replica of stage_a_grpo stage-2 non-gui_g2
    px_s = pred_s[..., 0].float()
    py_s = pred_s[..., 1].float()
    bx = gt_s.float()
    x0, y0, x1, y1 = bx[:, 0:1], bx[:, 1:2], bx[:, 2:3], bx[:, 3:4]
    inside_s = (px_s >= x0) & (px_s <= x1) & (py_s >= y0) & (py_s <= y1)
    r_hit_s = inside_s.to(torch.float32)
    nx = torch.minimum(torch.maximum(px_s, x0), x1)
    ny = torch.minimum(torch.maximum(py_s, y0), y1)
    ow = owh_s[:, 0:1].float().clamp_min(1.0)
    oh = owh_s[:, 1:2].float().clamp_min(1.0)
    dx_px = (px_s - nx) * (ow / 1000.0)
    dy_px = (py_s - ny) * (oh / 1000.0)
    d_box_px = torch.sqrt(dx_px * dx_px + dy_px * dy_px + 1e-8) * (~inside_s).to(torch.float32)
    r_dist_s = 0.25 * torch.exp(-d_box_px / 25.0)
    reward_off = r_hit_s + r_dist_s  # [B, G]

    # Shaper path (flag on) — what Section D of the patch produces
    reward_on = shaper.reward(pred_xy=pred_s, gt_box=gt_s, orig_wh=owh_s)["reward"]  # [B, G]

    adv_off, stats_off = group_relative_advantage(reward_off)
    adv_on, stats_on = group_relative_advantage(reward_on)

    print(f"  flag off: collapsed_frac={stats_off['collapsed_group_frac']:.4f}  "
          f"mean|adv|={adv_off.abs().mean().item():.6f}")
    print(f"  flag on:  collapsed_frac={stats_on['collapsed_group_frac']:.4f}  "
          f"mean|adv|={adv_on.abs().mean().item():.6f}")

    RESULTS["sim_flag_off"] = stats_off
    RESULTS["sim_flag_on"] = stats_on

    check("sim_flag_on_no_collapse", stats_on["collapsed_group_frac"] == 0.0)
    check("sim_flag_on_adv_nonzero", adv_on.abs().mean().item() > 0.01,
          f"{adv_on.abs().mean().item():.6f}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 72)
    if FAILURES:
        print(f"FAIL: {len(FAILURES)} check(s) failed: {FAILURES}")
        print("=" * 72)
        return 1
    print("PASS: all checks passed")
    print("=" * 72)

    # Write metrics
    metrics_path = HERE / "v12_17_integration_test_metrics.json"
    def _jsonable(o):
        if isinstance(o, dict):
            return {k: _jsonable(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_jsonable(v) for v in o]
        if isinstance(o, torch.Tensor):
            return o.tolist()
        if isinstance(o, (int, float, str, bool)) or o is None:
            return o
        return str(o)
    metrics_path.write_text(json.dumps(_jsonable(RESULTS), indent=2) + "\n")
    print(f"metrics written to {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
