#!/usr/bin/env python
"""Deterministic unit tests for aepo_adv_norm.py (job v12_18_grpo_aepo_adv_norm).

Run with:
    ./training/.venv/bin/python test_module.py

Uses stdlib unittest only (no pytest dependency). Prints a per-test PASS/FAIL
line plus a final summary, writes metrics.json next to this script, and exits
0 iff every test passed. All tensors are tiny; the full suite runs in a few
seconds on CPU. Test inputs are synthetic and seeded — no dataset, checkpoint,
or label file is read by any test (zero GT peeking); the only external file
read is the frozen v10 forensics JSONL (eval predictions), used read-only for
descriptive entropy statistics in metrics.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import torch  # noqa: E402

from aepo_adv_norm import (  # noqa: E402
    AEPOConfig,
    DynamicKLController,
    aepo_grpo_loss,
    aepo_normalize_advantages,
    asymmetric_clip_surrogate,
    k3_kl,
    policy_entropy_norm,
)

# Measurements collected by tests and folded into metrics.json key_metrics.
MEASUREMENTS: dict[str, float] = {}

JSONL_PATH = "./training/results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"


def _finite(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all().item())


# ---------------------------------------------------------------------------
# Advantage normalizer
# ---------------------------------------------------------------------------

class TestAdvantageNormalizer(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_all_zero_rewards_zero_adv(self) -> None:
        r = torch.zeros(4, 8)
        adv, info = aepo_normalize_advantages(r)
        self.assertTrue(_finite(adv))
        self.assertEqual(float(adv.abs().max()), 0.0)
        self.assertTrue(bool(info["degenerate_mask"].all()))
        self.assertEqual(float(info["active_mask"].sum()), 0.0)

    def test_all_one_rewards_zero_adv(self) -> None:
        r = torch.ones(4, 8)
        adv, info = aepo_normalize_advantages(r)
        self.assertTrue(_finite(adv))
        self.assertEqual(float(adv.abs().max()), 0.0)
        self.assertTrue(bool(info["degenerate_mask"].all()))

    def test_constant_group_any_magnitude(self) -> None:
        # Constant rewards must be degenerate at ANY scale (scale-aware tol),
        # including large magnitudes where float32 rounding of the mean could
        # otherwise leave a spurious non-zero std.
        for val in (3.7, -2.5, 1e6, 1e-6):
            r = torch.full((3, 8), val)
            adv, info = aepo_normalize_advantages(r)
            self.assertTrue(_finite(adv), msg=f"val={val}")
            self.assertEqual(float(adv.abs().max()), 0.0, msg=f"val={val}")
            self.assertTrue(bool(info["degenerate_mask"].all()), msg=f"val={val}")

    def test_exact_group_centering(self) -> None:
        g = torch.Generator().manual_seed(1234)
        r = torch.rand((256, 8), generator=g) * 2.0 - 0.5
        adv, info = aepo_normalize_advantages(r)
        active = info["active_mask"] > 0.5
        self.assertTrue(bool(active.all()))  # random rewards: no degenerate rows
        means = adv.mean(dim=-1)
        max_abs = float(means.abs().max())
        MEASUREMENTS["max_abs_group_centering_error"] = max_abs
        self.assertLessEqual(max_abs, 1e-5)
        # std-normalized: active groups should have roughly unit-scale adv
        self.assertGreater(float(adv.abs().max()), 0.5)

    def test_centering_with_entropy_boost(self) -> None:
        # Re-centering must hold even after the AEPO negative-advantage boost.
        g = torch.Generator().manual_seed(7)
        r = torch.rand((64, 8), generator=g)
        ent = torch.rand(64, generator=g)
        adv, info = aepo_normalize_advantages(r, entropy_norm=ent, neg_adv_boost=0.25)
        max_abs = float(adv.mean(dim=-1).abs().max())
        self.assertLessEqual(max_abs, 1e-5)

    def test_degenerate_mask_mixed_batch(self) -> None:
        r = torch.tensor([
            [0.0] * 8,                    # degenerate (all 0)
            [1.0] * 8,                    # degenerate (all 1)
            [0.0, 1.0, 0.0, 1.0, 0.5, 0.25, 0.75, 0.1],  # active
            [2.0] * 8,                    # degenerate (constant)
        ])
        adv, info = aepo_normalize_advantages(r)
        dm = info["degenerate_mask"]
        self.assertEqual(dm.tolist(), [True, True, False, True])
        self.assertEqual(float(adv[0].abs().max()), 0.0)
        self.assertEqual(float(adv[1].abs().max()), 0.0)
        self.assertEqual(float(adv[3].abs().max()), 0.0)
        self.assertGreater(float(adv[2].abs().max()), 0.0)
        MEASUREMENTS["degenerate_groups_in_mixed_batch"] = 3.0

    def test_nan_inf_rewards_sanitized(self) -> None:
        r = torch.tensor([
            [float("nan"), 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],   # NaN -> 0: mixed, active
            [float("inf"), float("-inf"), 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],  # Inf -> 0: active
            [float("nan")] * 8,                                   # all NaN -> all 0: degenerate
        ])
        adv, info = aepo_normalize_advantages(r, sanitize=True)
        self.assertTrue(_finite(adv))
        self.assertTrue(_finite(info["group_std"]))
        self.assertTrue(_finite(info["rewards_sanitized"]))
        # Rows 0 and 1 remain active with finite advantages after sanitization.
        self.assertFalse(bool(info["degenerate_mask"][0]))
        self.assertFalse(bool(info["degenerate_mask"][1]))
        self.assertGreater(float(adv[0].abs().max()), 0.0)
        # Row 2 becomes constant 0.0 after sanitization -> degenerate -> zero adv.
        self.assertTrue(bool(info["degenerate_mask"][2]))
        self.assertEqual(float(adv[2].abs().max()), 0.0)

    def test_single_sample_group(self) -> None:
        r = torch.tensor([[0.3], [0.9]])  # G=1: std is always 0
        adv, info = aepo_normalize_advantages(r)
        self.assertTrue(_finite(adv))
        self.assertEqual(float(adv.abs().max()), 0.0)
        self.assertTrue(bool(info["degenerate_mask"].all()))

    def test_two_sample_group(self) -> None:
        r = torch.tensor([[0.0, 1.0]])
        adv, info = aepo_normalize_advantages(r, adv_eps=1e-4)
        self.assertFalse(bool(info["degenerate_mask"][0]))
        # mean=0.5, std=0.5 -> adv ~= [-0.9998, +0.9998], exactly centered
        self.assertAlmostEqual(float(adv[0, 0]), -float(adv[0, 1]), places=6)
        self.assertAlmostEqual(float(adv[0].mean()), 0.0, places=6)
        self.assertAlmostEqual(float(adv[0, 1]), 0.5 / 0.5001, places=3)

    def test_invalid_rows_zeroed(self) -> None:
        g = torch.Generator().manual_seed(3)
        r = torch.rand((4, 8), generator=g)
        vm = torch.tensor([1.0, 0.0, 1.0, 0.0])
        adv, info = aepo_normalize_advantages(r, valid_mask=vm)
        self.assertEqual(float(adv[1].abs().max()), 0.0)
        self.assertEqual(float(adv[3].abs().max()), 0.0)
        self.assertGreater(float(adv[0].abs().max()), 0.0)
        self.assertEqual(info["active_mask"].tolist(), [1.0, 0.0, 1.0, 0.0])

    def test_large_magnitude_rewards(self) -> None:
        g = torch.Generator().manual_seed(11)
        r = torch.rand((8, 8), generator=g) * 1e6
        adv, info = aepo_normalize_advantages(r)
        self.assertTrue(_finite(adv))
        self.assertLessEqual(float(adv.mean(dim=-1).abs().max()), 1e-2)

    def test_advantage_detached(self) -> None:
        r = torch.rand((4, 8), requires_grad=True)
        adv, _ = aepo_normalize_advantages(r)
        self.assertFalse(adv.requires_grad)

    def test_entropy_neg_boost_scales_negatives(self) -> None:
        # Same rewards; low entropy must yield strictly larger-magnitude
        # negative advantages than high entropy (boost = 1 + 0.25 * (1 - H)).
        r = torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 0.2, 0.1, 0.9]])
        adv_lo, _ = aepo_normalize_advantages(
            r, entropy_norm=torch.zeros(1), neg_adv_boost=0.25
        )
        adv_hi, _ = aepo_normalize_advantages(
            r, entropy_norm=torch.ones(1), neg_adv_boost=0.25
        )
        adv_no, _ = aepo_normalize_advantages(r, neg_adv_boost=0.0)
        neg_lo = adv_lo[adv_lo < 0].abs().mean()
        neg_hi = adv_hi[adv_hi < 0].abs().mean()
        neg_no = adv_no[adv_no < 0].abs().mean()
        self.assertGreater(float(neg_lo), float(neg_hi))
        self.assertGreater(float(neg_hi), float(neg_no) * 0.999)  # hi ~ no boost
        self.assertLessEqual(float(adv_lo.mean().abs()), 1e-5)

    def test_bad_shapes_raise(self) -> None:
        with self.assertRaises(ValueError):
            aepo_normalize_advantages(torch.zeros(8))  # not [B, G]
        with self.assertRaises(ValueError):
            aepo_normalize_advantages(torch.zeros(4, 8), valid_mask=torch.ones(4, 8))


# ---------------------------------------------------------------------------
# Asymmetric clip surrogate
# ---------------------------------------------------------------------------

class TestAsymmetricClip(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def _loss_for(self, ratio: float, adv: float, eps_pos: float, eps_neg: float):
        new_lp = torch.tensor([[math.log(ratio)]], requires_grad=True)
        old_lp = torch.zeros(1, 1)
        a = torch.tensor([[adv]])
        loss, _ = asymmetric_clip_surrogate(new_lp, old_lp, a, eps_pos=eps_pos, eps_neg=eps_neg)
        loss.backward()
        return float(loss), float(new_lp.grad[0, 0])

    def test_symmetric_matches_standard_ppo(self) -> None:
        g = torch.Generator().manual_seed(5)
        new_lp = torch.randn(8, 8, generator=g) * 0.5
        old_lp = torch.randn(8, 8, generator=g) * 0.5
        a = torch.randn(8, 8, generator=g)
        eps = 0.2
        loss, _ = asymmetric_clip_surrogate(new_lp, old_lp, a, eps_pos=eps, eps_neg=eps)
        ratio = torch.exp(new_lp - old_lp)
        clipped = ratio.clamp(1 - eps, 1 + eps)
        ref = -torch.minimum(ratio * a, clipped * a).mean()
        self.assertAlmostEqual(float(loss), float(ref), places=6)

    def test_asymmetric_pos_clip_binds(self) -> None:
        # adv>0, ratio=1.25, eps_pos=0.2 -> clipped at 1.2, zero grad.
        loss, grad = self._loss_for(1.25, +1.0, eps_pos=0.2, eps_neg=0.3)
        self.assertAlmostEqual(loss, -1.2, places=5)
        self.assertEqual(grad, 0.0)

    def test_asymmetric_neg_clip_wider_flows(self) -> None:
        # adv<0, ratio=0.75: with eps_neg=0.3 the bound is 0.7 -> NOT clipped
        # (gradient flows); with eps_neg=0.2 the bound is 0.8 -> clipped.
        loss_w, grad_w = self._loss_for(0.75, -1.0, eps_pos=0.2, eps_neg=0.3)
        loss_n, grad_n = self._loss_for(0.75, -1.0, eps_pos=0.2, eps_neg=0.2)
        self.assertNotEqual(grad_w, 0.0)          # wide downside: still learning
        self.assertEqual(grad_n, 0.0)             # narrow downside: clipped
        self.assertAlmostEqual(loss_w, 0.75, places=5)
        self.assertAlmostEqual(loss_n, 0.8, places=5)

    def test_zero_grad_beyond_clip_neg(self) -> None:
        # adv<0, ratio=0.5 < 1-eps_neg=0.7 -> clipped, zero grad.
        loss, grad = self._loss_for(0.5, -1.0, eps_pos=0.2, eps_neg=0.3)
        self.assertAlmostEqual(loss, 0.7, places=5)
        self.assertEqual(grad, 0.0)

    def test_grad_flows_inside_clip(self) -> None:
        loss, grad = self._loss_for(1.1, +1.0, eps_pos=0.2, eps_neg=0.3)
        self.assertAlmostEqual(loss, -1.1, places=5)
        self.assertAlmostEqual(grad, -1.1, places=4)  # d(-ratio*A)/d(new_lp) = -ratio*A

    def test_ratio_overflow_safety(self) -> None:
        new_lp = torch.tensor([[1000.0, -1000.0]], requires_grad=True)
        old_lp = torch.zeros(1, 2)
        a = torch.tensor([[1.0, -1.0]])
        loss, info = asymmetric_clip_surrogate(new_lp, old_lp, a)
        self.assertTrue(_finite(loss))
        self.assertTrue(_finite(info["max_ratio"]))
        loss.backward()
        self.assertTrue(_finite(new_lp.grad))
        # exp(10) cap, not exp(1000) = inf
        self.assertLessEqual(float(info["max_ratio"]), math.exp(10.0) + 1e-3)

    def test_eps_tensor_broadcast(self) -> None:
        g = torch.Generator().manual_seed(9)
        new_lp = torch.randn(4, 8, generator=g) * 0.3
        old_lp = torch.zeros(4, 8)
        a = torch.randn(4, 8, generator=g)
        eps_neg_rows = torch.tensor([[0.1], [0.2], [0.3], [0.4]])
        loss, info = asymmetric_clip_surrogate(
            new_lp, old_lp, a, eps_pos=0.2, eps_neg=eps_neg_rows
        )
        self.assertTrue(_finite(loss))
        self.assertTrue(_finite(info["clip_frac"]))

    def test_row_mask_zero_rows_contribute_nothing(self) -> None:
        g = torch.Generator().manual_seed(13)
        new_lp = torch.randn(3, 8, generator=g, requires_grad=True)
        old_lp = torch.zeros(3, 8)
        a = torch.randn(3, 8, generator=g)
        m = torch.tensor([1.0, 0.0, 0.0])
        loss_masked, _ = asymmetric_clip_surrogate(new_lp, old_lp, a, row_mask=m)
        loss_row0, _ = asymmetric_clip_surrogate(new_lp[:1], old_lp[:1], a[:1])
        self.assertAlmostEqual(float(loss_masked), float(loss_row0), places=6)

    def test_all_zero_adv_zero_loss_zero_grad(self) -> None:
        new_lp = torch.randn(4, 8, requires_grad=True)
        old_lp = torch.zeros(4, 8)
        a = torch.zeros(4, 8)
        loss, _ = asymmetric_clip_surrogate(new_lp, old_lp, a)
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertEqual(float(new_lp.grad.abs().max()), 0.0)


# ---------------------------------------------------------------------------
# Dynamic KL controller
# ---------------------------------------------------------------------------

class TestDynamicKLController(unittest.TestCase):
    def test_beta_increases_when_kl_high(self) -> None:
        c = DynamicKLController(target_kl=0.02, init_beta=0.02, lr=0.5, deadband=0.25)
        b1 = c.update(0.10)  # 5x target -> err=4 -> beta up
        self.assertGreater(b1, 0.02)

    def test_beta_decreases_when_kl_low(self) -> None:
        c = DynamicKLController(target_kl=0.02, init_beta=0.02, lr=0.5, deadband=0.25)
        b1 = c.update(0.001)  # err ~ -0.95 -> beta down
        self.assertLess(b1, 0.02)
        self.assertGreater(b1, 0.0)

    def test_deadband_no_change(self) -> None:
        c = DynamicKLController(target_kl=0.02, init_beta=0.02, deadband=0.25)
        b1 = c.update(0.022)  # err=0.1 within deadband
        self.assertEqual(b1, 0.02)

    def test_beta_clamped_max(self) -> None:
        c = DynamicKLController(target_kl=0.02, init_beta=0.02, max_beta=0.5, lr=0.5, deadband=0.0)
        for _ in range(50):
            b = c.update(1.0)
        self.assertEqual(b, 0.5)

    def test_beta_clamped_min(self) -> None:
        c = DynamicKLController(target_kl=0.02, init_beta=0.02, min_beta=0.001, lr=0.5, deadband=0.0)
        for _ in range(50):
            b = c.update(0.0)
        self.assertEqual(b, 0.001)

    def test_nan_observation_skipped(self) -> None:
        c = DynamicKLController(target_kl=0.02, init_beta=0.02)
        self.assertEqual(c.update(float("nan")), 0.02)
        self.assertEqual(c.update(float("inf")), 0.02)

    def test_extreme_kl_no_overflow(self) -> None:
        c = DynamicKLController(target_kl=0.02, init_beta=0.02, max_beta=0.5, lr=0.5, deadband=0.0)
        b = c.update(1e12)  # would overflow a naive exp(lr*err)
        self.assertEqual(b, 0.5)
        self.assertTrue(math.isfinite(b))

    def test_beta_always_positive_and_bounded(self) -> None:
        c = DynamicKLController(target_kl=0.05, init_beta=0.05, min_beta=0.0, max_beta=0.5)
        for kl in (0.0, 0.01, 0.05, 0.2, 1.0, 0.001, 0.049, 0.051):
            b = c.update(kl)
            self.assertGreaterEqual(b, 0.0)
            self.assertLessEqual(b, 0.5)

    def test_state_dict_roundtrip(self) -> None:
        c = DynamicKLController(target_kl=0.02, init_beta=0.02)
        c.update(0.2)
        c2 = DynamicKLController(target_kl=0.02, init_beta=0.02)
        c2.load_state_dict(c.state_dict())
        self.assertAlmostEqual(c2.beta, c.beta, places=12)

    def test_bad_bounds_raise(self) -> None:
        with self.assertRaises(ValueError):
            DynamicKLController(min_beta=0.5, max_beta=0.1)


# ---------------------------------------------------------------------------
# k3 KL estimator
# ---------------------------------------------------------------------------

class TestK3KL(unittest.TestCase):
    def test_nonnegative(self) -> None:
        g = torch.Generator().manual_seed(21)
        new_lp = torch.randn(64, 8, generator=g)
        ref_lp = torch.randn(64, 8, generator=g)
        kl = k3_kl(new_lp, ref_lp)
        self.assertTrue(bool((kl >= 0.0).all()))

    def test_zero_when_equal(self) -> None:
        lp = torch.randn(16, 8)
        kl = k3_kl(lp, lp.clone())
        self.assertEqual(float(kl.abs().max()), 0.0)

    def test_grad_flows_only_to_new(self) -> None:
        new_lp = torch.randn(4, 8, requires_grad=True)
        ref_lp = torch.randn(4, 8, requires_grad=True)
        k3_kl(new_lp, ref_lp).sum().backward()
        self.assertTrue(_finite(new_lp.grad))
        self.assertIsNone(ref_lp.grad)


# ---------------------------------------------------------------------------
# Entropy helper
# ---------------------------------------------------------------------------

class TestEntropy(unittest.TestCase):
    def test_uniform_max_entropy(self) -> None:
        logits = torch.zeros(2, 1008)
        ent_norm, ent_raw = policy_entropy_norm(logits)
        self.assertAlmostEqual(float(ent_norm[0]), 1.0, places=5)
        self.assertAlmostEqual(float(ent_raw[0]), math.log(1008), places=4)

    def test_peaked_low_entropy(self) -> None:
        logits = torch.zeros(1, 1008)
        logits[0, 0] = 100.0
        ent_norm, _ = policy_entropy_norm(logits)
        self.assertLess(float(ent_norm[0]), 0.05)

    def test_bounds(self) -> None:
        g = torch.Generator().manual_seed(31)
        logits = torch.randn(32, 256, generator=g) * 5.0
        ent_norm, ent_raw = policy_entropy_norm(logits)
        self.assertTrue(bool((ent_norm >= 0.0).all()))
        self.assertTrue(bool((ent_norm <= 1.0).all()))
        self.assertTrue(bool((ent_raw >= 0.0).all()))


# ---------------------------------------------------------------------------
# Full loss wiring
# ---------------------------------------------------------------------------

def _mixed_batch(seed: int = 0):
    """B=6, G=8 batch covering every degenerate edge case."""
    g = torch.Generator().manual_seed(seed)
    b_sz, g_sz, p = 6, 8, 64
    rewards = torch.zeros(b_sz, g_sz)
    rewards[0] = 0.0                                   # all-0 group
    rewards[1] = 1.0                                   # all-1 group
    rewards[2] = torch.rand(g_sz, generator=g)         # healthy mixed group
    rewards[3] = torch.full((g_sz,), float("nan"))      # all-NaN -> sanitized to all-0: degenerate
    rewards[4] = torch.rand(g_sz, generator=g)         # invalid row (mask 0)
    rewards[5] = torch.rand(g_sz, generator=g) * 1e6   # large-scale mixed group
    valid = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    new_lp = (torch.randn(b_sz, g_sz, generator=g) * 0.3).requires_grad_(True)
    old_lp = (new_lp.detach() + torch.randn(b_sz, g_sz, generator=g) * 0.05)
    ref_lp = old_lp - 0.1
    logits = (torch.randn(b_sz, p, generator=g) * 2.0).requires_grad_(True)
    return rewards, valid, new_lp, old_lp, ref_lp, logits


class TestFullLoss(unittest.TestCase):
    def test_nan_free_gradients_mixed_batch(self) -> None:
        rewards, valid, new_lp, old_lp, ref_lp, logits = _mixed_batch()
        cfg = AEPOConfig()
        ctrl = DynamicKLController(
            target_kl=cfg.target_kl, init_beta=cfg.init_beta_kl,
            min_beta=cfg.min_beta_kl, max_beta=cfg.max_beta_kl,
            lr=cfg.kl_lr, deadband=cfg.kl_deadband,
        )
        loss, m = aepo_grpo_loss(
            new_lp, old_lp, rewards,
            ref_log_probs=ref_lp, valid_mask=valid,
            policy_logits=logits, beta_kl=ctrl.beta, cfg=cfg,
        )
        self.assertTrue(_finite(loss))
        loss.backward()
        self.assertTrue(_finite(new_lp.grad))
        self.assertTrue(_finite(logits.grad))
        gmax = max(float(new_lp.grad.abs().max()), float(logits.grad.abs().max()))
        MEASUREMENTS["max_abs_gradient_mixed_batch"] = gmax
        self.assertGreater(gmax, 0.0)  # gradients actually flow
        for k, v in m.items():
            self.assertTrue(_finite(v), msg=f"metric {k} not finite")
        # Rows 0,1,3 degenerate; row 4 invalid -> active rows = {2,5} only.
        self.assertAlmostEqual(float(m["active_frac"]), 2.0 / 5.0, places=5)
        self.assertAlmostEqual(float(m["degenerate_frac"]), 3.0 / 5.0, places=5)
        MEASUREMENTS["full_loss_value_mixed_batch"] = float(loss)

    def test_all_degenerate_batch(self) -> None:
        g = torch.Generator().manual_seed(1)
        b_sz, g_sz = 4, 8
        rewards = torch.stack([
            torch.zeros(g_sz), torch.ones(g_sz),
            torch.full((g_sz,), 2.0), torch.full((g_sz,), -1.0),
        ])
        new_lp = (torch.randn(b_sz, g_sz, generator=g) * 0.3).requires_grad_(True)
        old_lp = new_lp.detach().clone()
        ref_lp = old_lp - 0.05
        logits = (torch.randn(b_sz, 32, generator=g)).requires_grad_(True)
        loss, m = aepo_grpo_loss(
            new_lp, old_lp, rewards, ref_log_probs=ref_lp,
            policy_logits=logits, beta_kl=0.02,
        )
        self.assertTrue(_finite(loss))
        self.assertEqual(float(m["pg_loss"]), 0.0)       # no PG signal anywhere
        self.assertEqual(float(m["active_frac"]), 0.0)
        loss.backward()
        self.assertTrue(_finite(new_lp.grad))            # KL/entropy grads finite
        self.assertTrue(_finite(logits.grad))

    def test_determinism(self) -> None:
        rewards, valid, new_lp, old_lp, ref_lp, logits = _mixed_batch(seed=42)
        with torch.no_grad():
            l1, m1 = aepo_grpo_loss(new_lp, old_lp, rewards, ref_log_probs=ref_lp,
                                    valid_mask=valid, policy_logits=logits, beta_kl=0.02)
            l2, m2 = aepo_grpo_loss(new_lp, old_lp, rewards, ref_log_probs=ref_lp,
                                    valid_mask=valid, policy_logits=logits, beta_kl=0.02)
        self.assertTrue(torch.equal(l1, l2))
        for k in m1:
            self.assertTrue(torch.equal(m1[k], m2[k]), msg=k)

    def test_beta_kl_zero_skips_ref(self) -> None:
        rewards, valid, new_lp, old_lp, _, logits = _mixed_batch(seed=5)
        loss, m = aepo_grpo_loss(new_lp, old_lp, rewards, ref_log_probs=None,
                                 valid_mask=valid, policy_logits=logits, beta_kl=0.0)
        self.assertTrue(_finite(loss))
        self.assertEqual(float(m["kl_loss"]), 0.0)

    def test_beta_kl_nonzero_requires_ref(self) -> None:
        rewards, valid, new_lp, old_lp, _, logits = _mixed_batch(seed=6)
        with self.assertRaises(ValueError):
            aepo_grpo_loss(new_lp, old_lp, rewards, ref_log_probs=None,
                           valid_mask=valid, policy_logits=logits, beta_kl=0.02)

    def test_no_policy_logits_disables_entropy_terms(self) -> None:
        rewards, valid, new_lp, old_lp, ref_lp, _ = _mixed_batch(seed=8)
        loss, m = aepo_grpo_loss(new_lp, old_lp, rewards, ref_log_probs=ref_lp,
                                 valid_mask=valid, policy_logits=None, beta_kl=0.02)
        self.assertTrue(_finite(loss))
        self.assertEqual(float(m["entropy_bonus"]), 0.0)
        self.assertEqual(float(m["entropy_norm_mean"]), 0.0)

    def test_kl_controller_closed_loop(self) -> None:
        # Simulate 30 optimization steps: policy drifts (new_lp moves away from
        # ref), observed KL rises, controller must raise beta; then policy
        # re-anchors, KL falls, beta must fall back.
        rewards, valid, new_lp, old_lp, ref_lp, logits = _mixed_batch(seed=9)
        cfg = AEPOConfig()
        ctrl = DynamicKLController(
            target_kl=cfg.target_kl, init_beta=cfg.init_beta_kl,
            min_beta=cfg.min_beta_kl, max_beta=cfg.max_beta_kl,
            lr=cfg.kl_lr, deadband=cfg.kl_deadband,
        )
        betas = []
        with torch.no_grad():
            for step in range(30):
                drift = 0.02 * step  # increasingly off-reference policy
                lp = ref_lp + drift
                _, m = aepo_grpo_loss(lp, old_lp, rewards, ref_log_probs=ref_lp,
                                      valid_mask=valid, policy_logits=logits,
                                      beta_kl=ctrl.beta, cfg=cfg)
                betas.append(ctrl.update(float(m["kl_loss"])))
        self.assertGreater(betas[-1], betas[0])          # beta rose with KL
        self.assertLessEqual(max(betas), cfg.max_beta_kl)
        # Now re-anchor: KL ~ 0 -> beta must decrease from its peak.
        peak = ctrl.beta
        with torch.no_grad():
            for _ in range(10):
                _, m = aepo_grpo_loss(ref_lp, old_lp, rewards, ref_log_probs=ref_lp,
                                      valid_mask=valid, policy_logits=logits,
                                      beta_kl=ctrl.beta, cfg=cfg)
                ctrl.update(float(m["kl_loss"]))
        self.assertLess(ctrl.beta, peak)
        MEASUREMENTS["kl_controller_beta_start"] = float(betas[0])
        MEASUREMENTS["kl_controller_beta_peak"] = float(max(betas))
        MEASUREMENTS["kl_controller_beta_final"] = float(ctrl.beta)


# ---------------------------------------------------------------------------
# Benchmarks + real-data descriptive stats (for metrics.json)
# ---------------------------------------------------------------------------

def _benchmark() -> dict[str, float]:
    g = torch.Generator().manual_seed(123)
    b_sz, g_sz, p = 32, 8, 1008
    rewards = torch.rand(b_sz, g_sz, generator=g)
    new_lp = torch.randn(b_sz, g_sz, generator=g) * 0.3
    old_lp = torch.randn(b_sz, g_sz, generator=g) * 0.3
    ref_lp = torch.randn(b_sz, g_sz, generator=g) * 0.3
    logits = torch.randn(b_sz, p, generator=g) * 2.0
    cfg = AEPOConfig()

    def one_call():
        return aepo_grpo_loss(new_lp, old_lp, rewards, ref_log_probs=ref_lp,
                              policy_logits=logits, beta_kl=0.02, cfg=cfg)

    for _ in range(5):
        one_call()
    n = 50
    t0 = time.perf_counter()
    for _ in range(n):
        one_call()
    ms = (time.perf_counter() - t0) / n * 1000.0
    return {
        "latency_ms_per_loss_call_b32_g8_p1008_cpu": round(ms, 4),
        "param_count": 0.0,  # pure function module + 1-float controller state
    }


def _real_data_stats() -> dict[str, float]:
    """Read-only descriptive stats over the frozen v10 forensics JSONL.

    These are EVAL predictions from the frozen v10 checkpoint (never training
    labels); they are used only to size AEPO hyperparameters, never to fit
    anything (param_count=0).
    """
    out: dict[str, float] = {}
    if not os.path.exists(JSONL_PATH):
        return out
    ents: list[float] = []
    hits: list[float] = []
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "s1_entropy_norm" in row:
                ents.append(float(row["s1_entropy_norm"]))
            if "s1_hit_unified" in row:
                hits.append(1.0 if row["s1_hit_unified"] else 0.0)
    n = len(ents)
    if n == 0:
        return out
    mean = sum(ents) / n
    var = sum((e - mean) ** 2 for e in ents) / n
    out["real_data_rows"] = float(n)
    out["real_entropy_norm_mean"] = round(mean, 6)
    out["real_entropy_norm_std"] = round(math.sqrt(var), 6)
    out["real_entropy_norm_min"] = round(min(ents), 6)
    out["real_entropy_norm_max"] = round(max(ents), 6)
    out["real_frac_entropy_below_target_0p20"] = round(
        sum(1 for e in ents if e < 0.20) / n, 6
    )
    if hits:
        p_hit = sum(hits) / len(hits)
        out["real_s1_hit_rate"] = round(p_hit, 6)
        # Monte-Carlo (seeded): fraction of G=8 binary-reward rollout groups
        # that are degenerate (all-same reward) at the observed hit rate —
        # the exact case the zero-variance guard must absorb.
        import random
        rng = random.Random(0)
        trials, degen = 20000, 0
        for _ in range(trials):
            first = rng.random() < p_hit
            if all((rng.random() < p_hit) == first for _ in range(7)):
                degen += 1
        out["simulated_degenerate_group_frac_g8_binary"] = round(degen / trials, 6)
    return out


# ---------------------------------------------------------------------------
# Main: run suite, write metrics.json, exit non-zero on any failure
# ---------------------------------------------------------------------------

def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in (
        TestAdvantageNormalizer,
        TestAsymmetricClip,
        TestDynamicKLController,
        TestK3KL,
        TestEntropy,
        TestFullLoss,
    ):
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2)
    t0 = time.perf_counter()
    result = runner.run(suite)
    wall = time.perf_counter() - t0

    tests_run = result.testsRun
    failed = len(result.failures) + len(result.errors)
    passed = tests_run - failed
    exit_code = 0 if failed == 0 else 1

    key_metrics: dict[str, float] = {
        "tests_run": float(tests_run),
        "test_wall_time_s": round(wall, 3),
        "max_abs_group_centering_error": MEASUREMENTS.get("max_abs_group_centering_error", float("nan")),
        "max_abs_gradient_mixed_batch": MEASUREMENTS.get("max_abs_gradient_mixed_batch", float("nan")),
        "degenerate_groups_in_mixed_batch": MEASUREMENTS.get("degenerate_groups_in_mixed_batch", 0.0),
        "kl_controller_beta_start": MEASUREMENTS.get("kl_controller_beta_start", float("nan")),
        "kl_controller_beta_peak": MEASUREMENTS.get("kl_controller_beta_peak", float("nan")),
        "kl_controller_beta_final": MEASUREMENTS.get("kl_controller_beta_final", float("nan")),
    }
    key_metrics.update(_benchmark())
    key_metrics.update(_real_data_stats())

    metrics = {
        "job_id": "v12_18_grpo_aepo_adv_norm",
        "subcat": "v12_heads_and_grpo",
        "title": "AEPO entropy-weighted asymmetric-clip GRPO advantage normalizer",
        "test_exit": int(exit_code),
        "tests_passed": int(passed),
        "tests_failed": int(failed),
        "key_metrics": key_metrics,
        "leakage_check": (
            "Zero GT peeking / zero train-test leakage: (1) the module is a pure "
            "function of caller-supplied rollout tensors (rewards, log-probs, "
            "logits) — it reads no dataset, bbox, label, or checkpoint file; "
            "(2) all unit tests use seeded synthetic tensors only; (3) the only "
            "external file read is the frozen v10 forensics JSONL of EVAL "
            "predictions (read-only), used solely for descriptive entropy "
            "statistics that size AEPO hyperparameters — nothing is fit "
            "(param_count=0), no train/test split is performed, and no ground-"
            "truth bbox ever enters a loss, gradient, or model-selection "
            "decision; (4) frozen v11 files and all paths outside this job "
            "directory were treated as strictly read-only."
        ),
        "notes": (
            "AEPO advantage normalizer + asymmetric PPO/GRPO clip + dynamic KL "
            "beta controller, CPU-only ($0 CU). Degenerate zero-variance groups "
            "(all-0 / all-1 / constant rewards at any scale, NaN-sanitized rows, "
            "G=1) yield exactly-zero advantages with NaN-free gradients; active "
            "groups are exactly re-centered (max |mean(A)| reported in "
            "key_metrics). Asymmetric clip uses eps_pos=0.2 / eps_neg=0.3 with "
            "entropy-widened downside; DynamicKLController targets kl=0.02 with "
            "beta in [0, 0.5]. See NOTES.md for formulas and the v12 "
            "integration recommendation."
        ),
    }

    out_path = os.path.join(_HERE, "metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")

    print("")
    print("=" * 70)
    print(f"SUMMARY: {passed}/{tests_run} tests passed, {failed} failed "
          f"(exit {exit_code}, wall {wall:.2f}s)")
    print(f"metrics.json written to {out_path}")
    print("=" * 70)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
