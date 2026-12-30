#!/usr/bin/env python3
"""Deterministic unit tests for fovea_jacobian_loss.py (job v12_20_grpo_fovea_coord_loss).

Run with:
    ./training/.venv/bin/python test_module.py

Design notes:
  - unittest only (no pytest dependency); exits 0 iff all tests pass.
  - Fully synthetic, seeded data: no ground-truth labels, no reference files and no
    train/eval splits are read, so zero GT peeking / zero leakage by construction.
  - Core claim under test: on synthetic FoveaFocus-warped batches whose warped-space
    error scales as |det J|^{-q} (area-precision model, q = 1), the unweighted L2 /
    pointer-CE loss yields a foveal:peripheral gradient-magnitude ratio of
    ~|det J_p| / |det J_f| (compressed peripheral targets dominate), while the
    |det J|-weighted loss (jacobian_power = 1) balances the ratio to ~1.
  - Writes metrics.json next to this file with the measured quantitative metrics.
"""

from __future__ import annotations

import json
import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np
import torch

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

from fovea_jacobian_loss import (  # noqa: E402
    BatchedAxisWarp1D,
    BatchedFoveaWarp2D,
    JacobianWeightedCoordLoss,
)

# Quantitative metrics collected by the tests and written to metrics.json.
METRICS: dict[str, float] = {}

DT64 = torch.float64
TARGET_W, TARGET_H = 1344, 768  # M=1008 letterbox canvas (probe_v10_foveafocus.py)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def reference_forward_quadrature(
    x_query: np.ndarray,
    centers: list[float],
    weights: list[float],
    alpha: float,
    sigma: float,
    n_quad: int = 1_000_001,
) -> np.ndarray:
    """Independent reference: numerical trapezoid integration of the density.

    F(x) = int_0^x d(t) dt / int_0^1 d(t) dt with
    d(t) = 1 + alpha * sum_k w_k exp(-0.5 ((t - c_k)/sigma)^2).
    Deliberately does NOT use the closed-form erf expression, so it independently
    verifies the module's analytic cumulative integral.
    """
    t = np.linspace(0.0, 1.0, n_quad)
    d = np.ones_like(t)
    w_sum = float(sum(weights))
    for c, w in zip(centers, weights):
        d = d + alpha * (w / w_sum) * np.exp(-0.5 * ((t - c) / sigma) ** 2)
    dt = t[1] - t[0]
    cum = np.empty_like(d)
    cum[0] = 0.0
    cum[1:] = np.cumsum(0.5 * (d[1:] + d[:-1])) * dt
    F = cum / cum[-1]
    return np.interp(x_query, t, F)


def make_center_warp(
    batch: int,
    orig_wh: tuple[int, int] = (3840, 2160),
    focus: tuple[float, float, float] = (0.5, 0.5, 1.0),
    alpha: float = 8.0,
    sigma: float = 0.10,
    dtype: torch.dtype = DT64,
) -> BatchedFoveaWarp2D:
    orig = torch.tensor([[float(orig_wh[0]), float(orig_wh[1])]] * batch, dtype=dtype)
    foci = torch.tensor([[list(focus)]] * batch, dtype=dtype)
    return BatchedFoveaWarp2D.build(
        orig, foci, target_w=TARGET_W, target_h=TARGET_H, alpha=alpha, sigma=sigma, dtype=dtype
    )


def make_balance_batch(
    seed: int = 0,
    per_group: int = 32,
    alpha: float = 8.0,
    sigma: float = 0.10,
    orig_wh: tuple[int, int] = (3840, 2160),
    dtype: torch.dtype = DT64,
) -> tuple[BatchedFoveaWarp2D, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthetic warped batch: half foveal (near focus) / half peripheral (corners).

    Returns (warp, gt_xy_orig, det_j, foveal_mask).  Focus is a fixed synthetic
    constant (0.5, 0.5) -- never derived from any ground truth.
    """
    g = torch.Generator().manual_seed(seed)
    bsz = 2 * per_group
    warp = make_center_warp(bsz, orig_wh=orig_wh, alpha=alpha, sigma=sigma, dtype=dtype)
    foveal = torch.stack(
        [
            500.0 + 40.0 * torch.randn(per_group, generator=g, dtype=dtype),
            500.0 + 40.0 * torch.randn(per_group, generator=g, dtype=dtype),
        ],
        dim=-1,
    ).clamp(400.0, 600.0)
    corners = torch.tensor([[60.0, 60.0], [940.0, 60.0], [60.0, 940.0], [940.0, 940.0]], dtype=dtype)
    pick = torch.randint(0, 4, (per_group,), generator=g)
    peripheral = corners[pick] + 20.0 * torch.randn(per_group, 2, generator=g, dtype=dtype)
    gt_orig = torch.cat([foveal, peripheral], dim=0)
    det_j = warp.det_jacobian(gt_orig)
    foveal_mask = torch.zeros(bsz, dtype=torch.bool)
    foveal_mask[:per_group] = True
    return warp, gt_orig, det_j, foveal_mask


def grad_row_norms(total: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """Per-sample gradient L2 norms w.r.t. a [B, ...] parameter (one backward)."""
    grads = torch.autograd.grad(total, param, retain_graph=False)[0]
    return grads.reshape(grads.shape[0], -1).norm(dim=-1)


def ratio_foveal_peripheral(gnorm: torch.Tensor, foveal_mask: torch.Tensor) -> float:
    return float(gnorm[foveal_mask].mean() / gnorm[~foveal_mask].mean())


# ---------------------------------------------------------------------------
# Warp correctness
# ---------------------------------------------------------------------------

class TestWarpCorrectness(unittest.TestCase):
    def test_forward_matches_quadrature_reference(self) -> None:
        """Batched analytic forward map vs independent numerical integration."""
        cases = [
            # (centers, weights, alpha, sigma)
            ([0.5], [1.0], 8.0, 0.10),
            ([0.3, 0.7], [0.6, 0.4], 5.0, 0.08),
            ([0.2, 0.5, 0.8], [0.2, 0.5, 0.3], 12.0, 0.06),
        ]
        g = np.random.default_rng(0)
        max_err = 0.0
        for centers, weights, alpha, sigma in cases:
            bsz = len(centers) and 1
            warp = BatchedAxisWarp1D(
                torch.tensor([centers], dtype=DT64),
                torch.tensor([weights], dtype=DT64),
                torch.tensor([alpha], dtype=DT64),
                torch.tensor([sigma], dtype=DT64),
            )
            x_query = np.concatenate([
                np.linspace(0.0, 1.0, 65),
                g.uniform(0.0, 1.0, 64),
                np.array(centers),
            ])
            ref = reference_forward_quadrature(x_query, centers, weights, alpha, sigma)
            got = warp.forward(torch.tensor(x_query, dtype=DT64).unsqueeze(0)).squeeze(0).numpy()
            err = float(np.max(np.abs(got - ref)))
            max_err = max(max_err, err)
            self.assertLess(err, 1e-7, f"forward vs quadrature err={err} for {centers}")
        METRICS["warp_forward_vs_quadrature_max_abs_err"] = max_err

    def test_batched_rows_match_independent_references(self) -> None:
        """Each batch row must match its own quadrature reference ([B, N] path)."""
        g = np.random.default_rng(1)
        centers = [[0.5], [0.3, 0.7], [0.2, 0.5, 0.8]]
        weights = [[1.0], [0.6, 0.4], [0.2, 0.5, 0.3]]
        alphas = [8.0, 5.0, 12.0]
        sigmas = [0.10, 0.08, 0.06]
        max_k = max(len(c) for c in centers)

        def pad(lst: list[list[float]]) -> list[list[float]]:
            return [row + [0.0] * (max_k - len(row)) for row in lst]

        warp = BatchedAxisWarp1D(
            torch.tensor(pad(centers), dtype=DT64),
            torch.tensor(pad(weights), dtype=DT64),
            torch.tensor(alphas, dtype=DT64),
            torch.tensor(sigmas, dtype=DT64),
        )
        x_query = torch.tensor(g.uniform(0.0, 1.0, (3, 48)), dtype=DT64)
        got = warp.forward(x_query).numpy()
        max_err = 0.0
        for i in range(3):
            ref = reference_forward_quadrature(
                x_query[i].numpy(), centers[i], weights[i], alphas[i], sigmas[i]
            )
            err = float(np.max(np.abs(got[i] - ref)))
            max_err = max(max_err, err)
            self.assertLess(err, 1e-7, f"row {i} err={err}")
        METRICS["warp_batched_vs_quadrature_max_abs_err"] = max_err

    def test_deriv_matches_finite_difference(self) -> None:
        warp = make_center_warp(1, alpha=8.0, sigma=0.10).warp_x
        g = torch.Generator().manual_seed(2)
        h = 1e-6
        # Interior points only: forward clamps inputs to [0, 1], which breaks central
        # differences at the boundary (one side of the stencil clamps to the endpoint).
        x = torch.cat([
            torch.linspace(0.001, 0.999, 33, dtype=DT64),
            torch.rand(64, generator=g, dtype=DT64) * 0.998 + 0.001,
            torch.tensor([0.5], dtype=DT64),
        ]).unsqueeze(0)
        fd = (warp.forward(x + h) - warp.forward(x - h)) / (2.0 * h)
        analytic = warp.deriv(x)
        err = float((fd - analytic).abs().max())
        self.assertLess(err, 1e-6, f"deriv vs FD err={err}")
        METRICS["warp_deriv_vs_fd_max_abs_err"] = err

    def test_inverse_roundtrip(self) -> None:
        warp = make_center_warp(1, alpha=8.0, sigma=0.10).warp_x
        g = torch.Generator().manual_seed(3)
        x = torch.rand(256, generator=g, dtype=DT64).unsqueeze(0)
        u = torch.rand(256, generator=g, dtype=DT64).unsqueeze(0)
        rt1 = float((warp.inverse(warp.forward(x), max_iter=64) - x).abs().max())
        rt2 = float((warp.forward(warp.inverse(u, max_iter=64)) - u).abs().max())
        self.assertLess(rt1, 1e-9, f"inverse(forward(x)) roundtrip err={rt1}")
        self.assertLess(rt2, 1e-9, f"forward(inverse(u)) roundtrip err={rt2}")
        METRICS["warp_inverse_roundtrip_max_abs_err"] = max(rt1, rt2)

    def test_monotone_and_endpoints(self) -> None:
        warp = make_center_warp(1, alpha=8.0, sigma=0.10).warp_x
        x = torch.linspace(0.0, 1.0, 1025, dtype=DT64).unsqueeze(0)
        fx = warp.forward(x)
        self.assertTrue(bool((fx[:, 1:] - fx[:, :-1] > 0).all()), "forward must be strictly increasing")
        self.assertLess(float(fx[0, 0].abs()), 1e-12, "F(0) must be 0")
        self.assertLess(float((fx[0, -1] - 1.0).abs()), 1e-12, "F(1) must be 1")

    def test_identity_warp_when_alpha_zero(self) -> None:
        warp2d = make_center_warp(2, alpha=0.0)
        x = torch.linspace(0.0, 1.0, 17, dtype=DT64).unsqueeze(0).expand(2, -1)
        err_f = float((warp2d.warp_x.forward(x) - x).abs().max())
        err_d = float((warp2d.warp_x.deriv(x) - 1.0).abs().max())
        self.assertLess(err_f, 1e-12)
        self.assertLess(err_d, 1e-12)
        pts = torch.tensor([[123.0, 456.0], [789.0, 12.0]], dtype=DT64)
        det = warp2d.det_jacobian(pts)
        sx = warp2d.content_w / warp2d.target_w
        sy = warp2d.content_h / warp2d.target_h
        expected = sx * sy
        self.assertTrue(torch.allclose(det, expected.expand(2), atol=1e-12), "alpha=0 -> det J = letterbox scale")

    def test_det_jacobian_matches_2d_finite_difference(self) -> None:
        warp = make_center_warp(4, alpha=8.0, sigma=0.10)
        g = torch.Generator().manual_seed(4)
        pts = (torch.rand(4, 2, generator=g, dtype=DT64) * 0.9 + 0.05) * 1000.0
        h = 0.05  # norm1000
        ex = torch.tensor([[h, 0.0]], dtype=DT64)
        ey = torch.tensor([[0.0, h]], dtype=DT64)

        def f(q: torch.Tensor) -> torch.Tensor:
            return warp.forward_points(q)

        # Batched central differences over all 4 rows at once.
        j00 = (f(pts + ex)[:, 0] - f(pts - ex)[:, 0]) / (2 * h)
        j01 = (f(pts + ey)[:, 0] - f(pts - ey)[:, 0]) / (2 * h)
        j10 = (f(pts + ex)[:, 1] - f(pts - ex)[:, 1]) / (2 * h)
        j11 = (f(pts + ey)[:, 1] - f(pts - ey)[:, 1]) / (2 * h)
        det_fd = j00 * j11 - j01 * j10
        det_analytic = warp.det_jacobian(pts)
        max_rel = 0.0
        for i in range(4):
            rel = float(abs(det_fd[i] - det_analytic[i]) / max(abs(float(det_analytic[i])), 1e-12))
            max_rel = max(max_rel, rel)
            self.assertLess(rel, 1e-4, f"det J FD rel err={rel} at {pts[i].tolist()}")
        self.assertLess(float(j01.abs().max()), 1e-9, "separable warp: d lx / d y must be 0")
        self.assertLess(float(j10.abs().max()), 1e-9, "separable warp: d ly / d x must be 0")
        METRICS["det_jacobian_vs_fd2d_max_rel_err"] = max_rel

    def test_area_preservation_mean_det_equals_letterbox_scale(self) -> None:
        """Mean |det J| over the orig norm1000 square == (content_w/target_w)*(content_h/target_h)."""
        n = 128
        warp = make_center_warp(n * n, alpha=8.0, sigma=0.10)
        xs = (torch.arange(n, dtype=DT64) + 0.5) / n * 1000.0
        yy, xx = torch.meshgrid(xs, xs, indexing="ij")
        grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        det = warp.det_jacobian(grid)
        mean_det = float(det.mean())
        sx = float(warp.content_w[0] / warp.target_w[0])
        sy = float(warp.content_h[0] / warp.target_h[0])
        expected = sx * sy
        rel = abs(mean_det - expected) / expected
        self.assertLess(rel, 5e-3, f"area preservation rel err={rel} (mean det={mean_det}, expected={expected})")
        METRICS["area_preservation_mean_det"] = mean_det
        METRICS["area_preservation_expected_letterbox_scale"] = expected
        METRICS["area_preservation_rel_err"] = rel

    def test_foveal_magnified_peripheral_compressed(self) -> None:
        warp = make_center_warp(1, alpha=8.0, sigma=0.10)
        det_f = float(warp.det_jacobian(torch.tensor([[500.0, 500.0]], dtype=DT64))[0])
        det_p = float(warp.det_jacobian(torch.tensor([[50.0, 50.0]], dtype=DT64))[0])
        self.assertGreater(det_f, 1.0, "foveal region must be magnified (det J > 1)")
        self.assertLess(det_p, 1.0, "peripheral region must be compressed (det J < 1)")
        METRICS["det_j_at_focus_center"] = det_f
        METRICS["det_j_at_corner"] = det_p

    def test_points_roundtrip_2d(self) -> None:
        warp = make_center_warp(8, alpha=8.0, sigma=0.10)
        g = torch.Generator().manual_seed(5)
        pts = torch.rand(8, 2, generator=g, dtype=DT64) * 1000.0
        back = warp.inverse_points(warp.forward_points(pts), max_iter=64)
        err = float((back - pts).abs().max())
        self.assertLess(err, 1e-6, f"2D points roundtrip err={err} norm1000")
        METRICS["warp_points_roundtrip_2d_max_abs_err_norm1000"] = err


# ---------------------------------------------------------------------------
# Loss mechanics
# ---------------------------------------------------------------------------

class TestLossMechanics(unittest.TestCase):
    def test_weight_values_power_and_clamp(self) -> None:
        warp, gt_orig, det_j, _ = make_balance_batch(seed=10, per_group=8)
        loss = JacobianWeightedCoordLoss(jacobian_power=1.0, weight_min=None, weight_max=None)
        w, det_j_out, per_axis = loss.compute_weights(warp, gt_orig)
        self.assertIsNone(per_axis)
        self.assertTrue(torch.allclose(w, det_j, atol=1e-12), "p=1 -> w == det J")
        self.assertTrue(torch.allclose(det_j_out, det_j, atol=1e-12))
        loss2 = JacobianWeightedCoordLoss(jacobian_power=2.0, weight_min=None, weight_max=None)
        w2, _, _ = loss2.compute_weights(warp, gt_orig)
        self.assertTrue(torch.allclose(w2, det_j.pow(2), atol=1e-9), "p=2 -> w == det J^2")
        loss3 = JacobianWeightedCoordLoss(jacobian_power=1.0, weight_min=0.5, weight_max=2.0)
        w3, _, _ = loss3.compute_weights(warp, gt_orig)
        self.assertGreaterEqual(float(w3.min()), 0.5)
        self.assertLessEqual(float(w3.max()), 2.0)
        self.assertTrue(torch.allclose(w3, det_j.clamp(0.5, 2.0), atol=1e-12))

    def test_sample_weight_masking(self) -> None:
        warp, gt_orig, det_j, _ = make_balance_batch(seed=11, per_group=8)
        bsz = gt_orig.shape[0]
        sw = torch.ones(bsz, dtype=DT64)
        sw[2] = 0.0
        sw[5] = 0.0
        loss = JacobianWeightedCoordLoss(jacobian_power=1.0, weight_min=None, weight_max=None, coord_loss="l2")
        w, _, _ = loss.compute_weights(warp, gt_orig, sample_weight=sw)
        self.assertEqual(float(w[2]), 0.0)
        self.assertEqual(float(w[5]), 0.0)
        gt_w = warp.forward_points(gt_orig)
        g = torch.Generator().manual_seed(12)
        delta = torch.randn(bsz, 2, generator=g, dtype=DT64) * 5.0
        pred_a = (gt_w + delta).clone()
        total_a, _ = loss(pred_a, gt_orig, warp, sample_weight=sw)
        # Masked samples must not influence the total, whatever their error is.
        pred_b = pred_a.clone()
        pred_b[2] += 5000.0
        pred_b[5] -= 5000.0
        total_b, _ = loss(pred_b, gt_orig, warp, sample_weight=sw)
        self.assertTrue(torch.allclose(total_a, total_b, atol=1e-12), "masked samples must not affect the loss")

    def test_detach_weights_flag(self) -> None:
        warp, gt_orig, _, _ = make_balance_batch(seed=13, per_group=4)
        gt_req = gt_orig.clone().requires_grad_(True)
        loss_d = JacobianWeightedCoordLoss(detach_weights=True)
        w_d, _, _ = loss_d.compute_weights(warp, gt_req)
        self.assertFalse(w_d.requires_grad, "detach_weights=True must detach weights")
        loss_k = JacobianWeightedCoordLoss(detach_weights=False)
        w_k, _, _ = loss_k.compute_weights(warp, gt_req)
        self.assertTrue(w_k.requires_grad, "detach_weights=False keeps the weight graph")

    def test_weighted_grad_scaling_mechanics(self) -> None:
        """Identical per-sample errors -> per-sample grad norms proportional to w_i."""
        warp, gt_orig, det_j, _ = make_balance_batch(seed=14, per_group=8)
        bsz = gt_orig.shape[0]
        loss = JacobianWeightedCoordLoss(jacobian_power=1.0, weight_min=None, weight_max=None, coord_loss="l2")
        w, _, _ = loss.compute_weights(warp, gt_orig)
        gt_w = warp.forward_points(gt_orig)
        delta = torch.tensor([[3.0, -4.0]], dtype=DT64).expand(bsz, 2).clone()  # identical error
        pred = (gt_w + delta).clone().requires_grad_(True)
        total, _ = loss(pred, gt_orig, warp)
        gnorm = grad_row_norms(total, pred)
        for i, j in [(0, 1), (0, bsz - 1), (3, bsz - 2)]:
            lhs = float(gnorm[i] / gnorm[j])
            rhs = float(w[i] / w[j])
            self.assertAlmostEqual(lhs, rhs, places=9, msg=f"grad ratio {lhs} != weight ratio {rhs}")

    def test_per_axis_variant_matches_first_order_original_l2(self) -> None:
        """per_axis=True, p=-2 must reproduce the first-order original-space L2 loss."""
        warp, gt_orig, det_j, _ = make_balance_batch(seed=15, per_group=8)
        bsz = gt_orig.shape[0]
        jx, jy = warp.jacobian_diag(gt_orig)
        loss = JacobianWeightedCoordLoss(
            jacobian_power=-2.0, per_axis=True, weight_min=None, weight_max=None, coord_loss="l2"
        )
        gt_w = warp.forward_points(gt_orig)
        g = torch.Generator().manual_seed(16)
        delta_w = torch.randn(bsz, 2, generator=g, dtype=DT64) * 0.2  # small: first-order regime
        pred = (gt_w + delta_w).clone().requires_grad_(True)
        total, info = loss(pred, gt_orig, warp)
        # First-order reference: delta_orig ~= J^{-1} delta_w (per axis).
        dx_o = delta_w[:, 0] / jx
        dy_o = delta_w[:, 1] / jy
        ref_per_sample = 0.5 * ((dx_o / 1000.0) ** 2 + (dy_o / 1000.0) ** 2)
        ref_total = ref_per_sample.mean()  # reduce_w = 1 in per-axis mode
        rel = float((total.detach() - ref_total).abs() / ref_total.abs())
        self.assertLess(rel, 1e-9, f"per-axis p=-2 vs first-order orig L2 rel err={rel}")
        # And the exact inverse-warp original-space L2 must be close (second-order only).
        pred_detached = (gt_w + delta_w).clone()
        delta_o_exact = warp.inverse_points(pred_detached, max_iter=64) - gt_orig
        exact_per_sample = 0.5 * ((delta_o_exact / 1000.0) ** 2).sum(dim=-1)
        exact_total = exact_per_sample.mean()
        rel_exact = float((total.detach() - exact_total).abs() / exact_total.abs())
        self.assertLess(rel_exact, 0.02, f"first-order vs exact orig L2 rel err={rel_exact}")
        METRICS["per_axis_p_minus2_vs_exact_orig_l2_rel_err"] = rel_exact

    def test_differentiability_and_fd_gradient(self) -> None:
        warp, gt_orig, _, _ = make_balance_batch(seed=17, per_group=8)
        bsz = gt_orig.shape[0]
        n_patches = 16
        loss = JacobianWeightedCoordLoss(
            jacobian_power=1.0, weight_min=None, weight_max=None,
            coord_loss="smooth_l1", coord_weight=1.0, ce_weight=0.5,
        )
        gt_w = warp.forward_points(gt_orig)
        g = torch.Generator().manual_seed(18)
        pred = (gt_w + torch.randn(bsz, 2, generator=g, dtype=DT64) * 10.0).clone().requires_grad_(True)
        logits = torch.randn(bsz, n_patches, generator=g, dtype=DT64).requires_grad_(True)
        ptr_idx = torch.randint(0, n_patches, (bsz,), generator=g)
        total, info = loss(pred, gt_orig, warp, pred_logits=logits, gt_ptr_idx=ptr_idx)
        total.backward()
        self.assertIsNotNone(pred.grad)
        self.assertIsNotNone(logits.grad)
        self.assertTrue(bool(torch.isfinite(pred.grad).all()))
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        # Finite-difference check of d total / d pred[0, 0].
        h = 1e-3
        with torch.no_grad():
            pred_plus = pred.detach().clone(); pred_plus[0, 0] += h
            pred_minus = pred.detach().clone(); pred_minus[0, 0] -= h
            t_plus, _ = loss(pred_plus, gt_orig, warp, pred_logits=logits.detach(), gt_ptr_idx=ptr_idx)
            t_minus, _ = loss(pred_minus, gt_orig, warp, pred_logits=logits.detach(), gt_ptr_idx=ptr_idx)
        fd = float((t_plus - t_minus) / (2 * h))
        analytic = float(pred.grad[0, 0])
        rel = abs(fd - analytic) / max(abs(analytic), 1e-12)
        self.assertLess(rel, 1e-4, f"FD grad rel err={rel} (fd={fd}, analytic={analytic})")
        METRICS["loss_fd_gradient_max_rel_err"] = rel
        # smooth_l1 branch sanity: finite total, detached info tensors.
        self.assertTrue(bool(torch.isfinite(total)))
        self.assertFalse(info["jacobian_weight"].requires_grad)

    def test_determinism(self) -> None:
        """Same seeds -> bitwise-identical losses and gradients across two runs."""
        def run_once() -> tuple[float, torch.Tensor]:
            warp, gt_orig, det_j, foveal_mask = make_balance_batch(seed=19, per_group=16)
            gt_w = warp.forward_points(gt_orig)
            g = torch.Generator().manual_seed(20)
            dirs = torch.randn(gt_orig.shape[0], 2, generator=g, dtype=DT64)
            dirs = dirs / dirs.norm(dim=-1, keepdim=True)
            delta_w = dirs * (20.0 / det_j).unsqueeze(-1)
            pred = (gt_w + delta_w).clone().requires_grad_(True)
            loss = JacobianWeightedCoordLoss(jacobian_power=1.0, weight_min=None, weight_max=None, coord_loss="l2")
            total, _ = loss(pred, gt_orig, warp)
            gnorm = grad_row_norms(total, pred)
            return float(total.detach()), gnorm

        t1, g1 = run_once()
        t2, g2 = run_once()
        self.assertEqual(t1, t2)
        self.assertTrue(torch.equal(g1, g2))


# ---------------------------------------------------------------------------
# Core claim: gradient-ratio balance vs unweighted CE / L2
# ---------------------------------------------------------------------------

class TestGradientRatioBalance(unittest.TestCase):
    def _l2_ratios(self, coord_loss: str, powers: tuple[float, ...], seed: int, noise: float = 0.0) -> dict[float, float]:
        warp, gt_orig, det_j, foveal_mask = make_balance_batch(seed=seed, per_group=32)
        gt_w = warp.forward_points(gt_orig)
        g = torch.Generator().manual_seed(seed + 1000)
        dirs = torch.randn(gt_orig.shape[0], 2, generator=g, dtype=DT64)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        # Area-precision error model: ||delta_w|| = base_err * |det J|^{-q}, q = 1.
        mag = 20.0 / det_j
        if noise > 0.0:
            mag = mag * torch.exp(noise * torch.randn(gt_orig.shape[0], generator=g, dtype=DT64))
        delta_w = dirs * mag.unsqueeze(-1)
        ratios: dict[float, float] = {}
        for p in powers:
            loss = JacobianWeightedCoordLoss(
                jacobian_power=p, weight_min=None, weight_max=None,
                coord_loss=coord_loss, coord_weight=1.0, ce_weight=0.0,
            )
            pred = (gt_w + delta_w).clone().requires_grad_(True)
            total, _ = loss(pred, gt_orig, warp)
            gnorm = grad_row_norms(total, pred)
            ratios[p] = ratio_foveal_peripheral(gnorm, foveal_mask)
        return ratios

    def _ce_ratios(self, powers: tuple[float, ...], seed: int, noise: float = 0.0) -> dict[float, float]:
        warp, gt_orig, det_j, foveal_mask = make_balance_batch(seed=seed, per_group=32)
        bsz = gt_orig.shape[0]
        n_patches = 8
        c = 0.05
        g = torch.Generator().manual_seed(seed + 2000)
        gt_ptr = torch.arange(bsz) % n_patches
        distract = (gt_ptr + 1) % n_patches
        # Construct logits so the CE gradient norm ~ sqrt(2) * c / |det J| (q = 1 model):
        # 1 - p_t = c / det  <=>  boost = log(det / c - 1) on the GT logit, one distractor at 0.
        boost = torch.log((det_j / c - 1.0).clamp_min(1e-3))
        if noise > 0.0:
            boost = boost + noise * torch.randn(bsz, generator=g, dtype=DT64)
        logits = torch.full((bsz, n_patches), -30.0, dtype=DT64)
        logits[torch.arange(bsz), gt_ptr] = boost
        logits[torch.arange(bsz), distract] = 0.0
        gt_w = warp.forward_points(gt_orig)
        ratios: dict[float, float] = {}
        for p in powers:
            loss = JacobianWeightedCoordLoss(
                jacobian_power=p, weight_min=None, weight_max=None,
                coord_loss="l2", coord_weight=0.0, ce_weight=1.0,
            )
            logits_req = logits.clone().requires_grad_(True)
            total, _ = loss(gt_w.clone(), gt_orig, warp, pred_logits=logits_req, gt_ptr_idx=gt_ptr)
            gnorm = grad_row_norms(total, logits_req)
            ratios[p] = ratio_foveal_peripheral(gnorm, foveal_mask)
        return ratios

    def test_l2_gradient_ratio_balance(self) -> None:
        """Core claim (L2): unweighted ratio ~ det_p/det_f << 1; p=1 balances to ~1."""
        warp, gt_orig, det_j, foveal_mask = make_balance_batch(seed=21, per_group=32)
        det_f = float(det_j[foveal_mask].mean())
        det_p = float(det_j[~foveal_mask].mean())
        METRICS["balance_batch_det_j_foveal_mean"] = det_f
        METRICS["balance_batch_det_j_peripheral_mean"] = det_p
        METRICS["balance_batch_det_j_ratio"] = det_f / det_p

        ratios = self._l2_ratios("l2", (0.0, 0.5, 1.0), seed=21)
        r_unweighted, r_p05, r_p1 = ratios[0.0], ratios[0.5], ratios[1.0]
        METRICS["gradient_ratio_l2_unweighted_p0"] = r_unweighted
        METRICS["gradient_ratio_l2_weighted_p05"] = r_p05
        METRICS["gradient_ratio_l2_weighted_p1"] = r_p1

        # Unweighted: peripheral dominance by ~det_f/det_p (~75x here).
        self.assertLess(r_unweighted, 0.05, f"unweighted L2 ratio={r_unweighted} (expected << 1)")
        self.assertLess(r_unweighted, 2.0 * det_p / det_f, "unweighted ratio should track det_p/det_f")
        # p = q = 1: exact cancellation -> ratio 1 (up to float error).
        self.assertAlmostEqual(r_p1, 1.0, places=6, msg=f"p=1 L2 ratio={r_p1} (expected ~1)")
        # p = 0.5 sits between: ratio ~ sqrt(det_p / det_f).
        self.assertGreater(r_p05, r_unweighted)
        self.assertLess(r_p05, 1.0)
        # Balance improvement in log space.
        improvement = abs(math.log(r_unweighted)) / max(abs(math.log(r_p1)), 1e-12)
        METRICS["balance_improvement_l2_logspace"] = improvement
        self.assertGreater(improvement, 100.0)

    def test_ce_gradient_ratio_balance(self) -> None:
        """Core claim (pointer CE): same balancing as L2 under the q=1 error model."""
        ratios = self._ce_ratios((0.0, 1.0), seed=22)
        r_unweighted, r_p1 = ratios[0.0], ratios[1.0]
        METRICS["gradient_ratio_ce_unweighted_p0"] = r_unweighted
        METRICS["gradient_ratio_ce_weighted_p1"] = r_p1
        self.assertLess(r_unweighted, 0.05, f"unweighted CE ratio={r_unweighted} (expected << 1)")
        self.assertAlmostEqual(r_p1, 1.0, places=6, msg=f"p=1 CE ratio={r_p1} (expected ~1)")
        improvement = abs(math.log(r_unweighted)) / max(abs(math.log(r_p1)), 1e-12)
        METRICS["balance_improvement_ce_logspace"] = improvement
        self.assertGreater(improvement, 100.0)

    def test_l2_balance_robust_to_noise(self) -> None:
        """With lognormal noise on the error model, p=1 still moves the ratio to ~1."""
        ratios = self._l2_ratios("l2", (0.0, 1.0), seed=23, noise=0.5)
        r_unweighted, r_p1 = ratios[0.0], ratios[1.0]
        METRICS["gradient_ratio_l2_noisy_unweighted"] = r_unweighted
        METRICS["gradient_ratio_l2_noisy_weighted_p1"] = r_p1
        self.assertLess(r_unweighted, 0.10)
        self.assertGreater(r_p1, 0.5)
        self.assertLess(r_p1, 2.0)
        self.assertLess(abs(math.log(r_p1)), abs(math.log(r_unweighted)),
                        "weighted ratio must be closer to 1 than unweighted")

    def test_ce_balance_robust_to_noise(self) -> None:
        ratios = self._ce_ratios((0.0, 1.0), seed=24, noise=0.5)
        r_unweighted, r_p1 = ratios[0.0], ratios[1.0]
        METRICS["gradient_ratio_ce_noisy_unweighted"] = r_unweighted
        METRICS["gradient_ratio_ce_noisy_weighted_p1"] = r_p1
        self.assertLess(r_unweighted, 0.10)
        self.assertGreater(r_p1, 0.5)
        self.assertLess(r_p1, 2.0)
        self.assertLess(abs(math.log(r_p1)), abs(math.log(r_unweighted)))

    def test_smooth_l1_regime_needs_smaller_power(self) -> None:
        """smooth_l1 saturates large-error gradients, changing the effective q.

        With beta=0.02 (normalized) the peripheral errors (||delta_w|| ~ 183 norm1000
        = 0.183 normalized) sit in the linear regime while foveal errors (~0.0024)
        stay quadratic, so p=1 overcorrects and p=0.5 balances.  The test asserts
        that *some* p in {0.5, 1.0} beats the unweighted ratio, and records all.
        """
        ratios = self._l2_ratios("smooth_l1", (0.0, 0.5, 1.0), seed=25)
        r0, r05, r1 = ratios[0.0], ratios[0.5], ratios[1.0]
        METRICS["gradient_ratio_smoothl1_unweighted_p0"] = r0
        METRICS["gradient_ratio_smoothl1_weighted_p05"] = r05
        METRICS["gradient_ratio_smoothl1_weighted_p1"] = r1
        best = min(abs(math.log(r05)), abs(math.log(r1)))
        self.assertLess(best, 0.5 * abs(math.log(r0)),
                        f"smooth_l1: best weighted |log ratio|={best} vs unweighted {abs(math.log(r0))}")


# ---------------------------------------------------------------------------
# Metrics: realistic det-J ranges and CPU latency estimate
# ---------------------------------------------------------------------------

class TestMetrics(unittest.TestCase):
    def test_realistic_det_j_range_across_resolutions(self) -> None:
        """det J at focus vs corner for common desktop resolutions (synthetic focus)."""
        resolutions = [
            (3840, 2160), (2560, 1440), (1920, 1080), (1600, 900),
            (1366, 768), (1280, 720), (1512, 982), (1080, 1920), (1024, 1024),
        ]
        det_f_list, det_p_list = [], []
        for ow, oh in resolutions:
            warp = make_center_warp(1, orig_wh=(ow, oh), alpha=8.0, sigma=0.10)
            det_f = float(warp.det_jacobian(torch.tensor([[500.0, 500.0]], dtype=DT64))[0])
            det_p = float(warp.det_jacobian(torch.tensor([[50.0, 50.0]], dtype=DT64))[0])
            det_f_list.append(det_f)
            det_p_list.append(det_p)
            self.assertGreater(det_f, 1.0, f"{ow}x{oh}: foveal det J must be > 1")
            self.assertLess(det_p, 1.0, f"{ow}x{oh}: peripheral det J must be < 1")
        ratio_max = max(f / p for f, p in zip(det_f_list, det_p_list))
        self.assertGreater(ratio_max, 10.0)
        METRICS["det_j_realistic_foveal_min"] = min(det_f_list)
        METRICS["det_j_realistic_foveal_max"] = max(det_f_list)
        METRICS["det_j_realistic_peripheral_min"] = min(det_p_list)
        METRICS["det_j_realistic_peripheral_max"] = max(det_p_list)
        METRICS["det_j_realistic_max_foveal_peripheral_ratio"] = ratio_max

    def test_cpu_latency_and_param_count(self) -> None:
        """Latency estimate (CPU, forward+backward) and parameter/buffer counts."""
        bsz, n_patches = 64, 1008
        warp = make_center_warp(bsz, alpha=8.0, sigma=0.10, dtype=torch.float32)
        gt_orig = torch.rand(bsz, 2, generator=torch.Generator().manual_seed(30)) * 1000.0
        gt_w = warp.forward_points(gt_orig)
        loss = JacobianWeightedCoordLoss(
            jacobian_power=1.0, coord_loss="smooth_l1", coord_weight=1.0, ce_weight=1.0
        )
        logits = torch.randn(bsz, n_patches, generator=torch.Generator().manual_seed(31))
        ptr_idx = torch.randint(0, n_patches, (bsz,), generator=torch.Generator().manual_seed(32))

        def one_iter() -> None:
            pred = (gt_w + torch.randn(bsz, 2, generator=torch.Generator().manual_seed(33)) * 5.0).clone().requires_grad_(True)
            logits_req = logits.clone().requires_grad_(True)
            total, _ = loss(pred, gt_orig, warp, pred_logits=logits_req, gt_ptr_idx=ptr_idx)
            total.backward()

        for _ in range(5):
            one_iter()
        reps = 50
        t0 = time.perf_counter()
        for _ in range(reps):
            one_iter()
        ms = (time.perf_counter() - t0) / reps * 1000.0
        self.assertLess(ms, 500.0, f"CPU latency {ms:.2f} ms/iter unreasonably high")
        METRICS["cpu_loss_forward_backward_ms_b64_p1008"] = round(ms, 4)

        n_params = sum(p.numel() for p in loss.parameters())
        n_buf = sum(b.numel() for b in warp.buffers())
        self.assertEqual(n_params, 0, "loss module must have zero learnable parameters")
        METRICS["loss_module_learnable_params"] = float(n_params)
        METRICS["warp_buffer_elements_b64"] = float(n_buf)


# ---------------------------------------------------------------------------
# Main: run tests, write metrics.json, exit code
# ---------------------------------------------------------------------------

LEAKAGE_CHECK = (
    "All tests generate synthetic data from fixed seeds (torch.Generator/manual_seed, "
    "numpy default_rng); no ground-truth labels, no reference JSONL rows, no checkpoints "
    "and no train/eval splits are read (the test file performs zero file I/O besides "
    "writing metrics.json). Warp focus centers are fixed synthetic constants (0.5, 0.5) "
    "independent of any GT, mirroring the zero-GT-peeking contract where foci come from "
    "model predictions only. There is no train/test split in this unit-test job, so "
    "train-test leakage is impossible by construction; gradient-balance measurements use "
    "only synthetic warped batches."
)

NOTES = (
    "Batched differentiable FoveaFocus warp (analytic erf cumulative, derivative, "
    "bracketed-Newton inverse) plus JacobianWeightedCoordLoss weighting each sample's "
    "warped-space coordinate/pointer loss by |det J(gt)|^p (default p=1, clamped, "
    "detached, weighted-mean reduction). Core measured result on synthetic warped "
    "batches (alpha=8, sigma=0.10, foveal |det J|~8 vs peripheral ~0.11): under the "
    "area-precision error model ||delta_w|| ~ |det J|^-1, unweighted L2 and pointer CE "
    "yield foveal:peripheral gradient ratios ~0.01 (peripheral dominance ~75-100x), "
    "while p=1 weighting balances the ratio to ~1.0 (exact cancellation); p=0.5 "
    "balances the smooth_l1 saturated-gradient regime. See NOTES.md for formulas and "
    "the v12 recommendation."
)


def main() -> int:
    t0 = time.perf_counter()
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    runtime = time.perf_counter() - t0

    tests_failed = len(result.failures) + len(result.errors)
    tests_passed = result.testsRun - tests_failed
    test_exit = 0 if result.wasSuccessful() else 1

    key_metrics = dict(METRICS)
    key_metrics["test_runtime_seconds"] = round(runtime, 3)
    key_metrics["tests_run"] = float(result.testsRun)

    metrics = {
        "job_id": "v12_20_grpo_fovea_coord_loss",
        "subcat": "v12_heads_and_grpo",
        "title": "Jacobian-weighted differentiable coordinate loss under FoveaFocus warp",
        "test_exit": int(test_exit),
        "tests_passed": int(tests_passed),
        "tests_failed": int(tests_failed),
        "key_metrics": key_metrics,
        "leakage_check": LEAKAGE_CHECK,
        "notes": NOTES,
    }
    out_path = WORK_DIR / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print("=" * 72)
    print(f"SUMMARY: {tests_passed} passed, {tests_failed} failed, exit={test_exit}")
    print(f"metrics written to {out_path}")
    print("=" * 72)
    return test_exit


if __name__ == "__main__":
    raise SystemExit(main())
