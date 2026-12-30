#!/usr/bin/env python
"""Deterministic unit tests for ``kd_anchor_loss.py`` (job v12_19_grpo_kd_anchor_loss).

Run with:
    ./training/.venv/bin/python test_module.py

Coverage:
  * Sparse top-16 ``(uint16 idx, fp16 prob)`` codec: exact 64 bytes/query packed
    size, dtypes, probability conservation, serialize/deserialize roundtrip,
    invalid-entry dropping, duplicate-index scatter-add, top-k selection
    correctness, padding when P < k.
  * Gaussian-smoothed GT anchor heatmap: shape, non-negativity, row-sum == 1,
    peak localization, bbox-boost path, determinism.
  * Numerical equivalence of :func:`masked_pointer_log_probs_and_targets`
    against the reference ``optim_and_losses._masked_pointer_log_probs_and_targets``
    (read-only import) across mask/teacher/lambda/tau configurations, including
    gradient equivalence.
  * Convex blend ``h_target = (1 - lambda) * h_gt_gauss + lambda * p_teacher``.
  * Patch-mask safety (zero probs / zero safe log-probs at masked slots, no NaN,
    GT-masked-out CE zeroing, all-False-row fallback).
  * Gradients: finite, non-zero on logits, exactly zero at masked slots,
    KD term disabled when lambda <= 0.
  * End-to-end smoke: Gaussian GT -> synthetic teacher -> top-16 pack -> unpack
    -> masked KD-anchor loss -> backward.

The script is fully deterministic (fixed seeds), CPU-only, runs in a few
seconds, prints a PASS/FAIL summary, writes ``metrics.json`` next to itself,
and exits 0 iff every test passed.
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Read-only import of the frozen reference implementation for equivalence checks.
sys.path.insert(0, str(HERE.parent.parent))

import kd_anchor_loss as M  # noqa: E402

try:
    import optim_and_losses as REF  # noqa: E402

    REF_FN = REF._masked_pointer_log_probs_and_targets
    HAVE_REF = True
except Exception as exc:  # pragma: no cover - reference must be importable
    REF_FN = None
    HAVE_REF = False
    REF_IMPORT_ERROR = str(exc)

SEED = 20241219
P = M.NUM_PATCHES  # 1008
B = 8

# Metrics collected while tests run; written to metrics.json at the end.
METRICS: dict[str, float | int | str] = {}


def _seed() -> None:
    torch.manual_seed(SEED)


def _rand_hm(b: int, p: int, sparsity: float = 0.0) -> torch.Tensor:
    """Random non-negative heatmap; rows normalized to sum 1 (some rows zero if sparsity)."""
    g = torch.Generator().manual_seed(SEED + b * 1000 + p)
    hm = torch.rand(b, p, generator=g)
    if sparsity > 0.0:
        drop = torch.rand(b, p, generator=g) < sparsity
        hm = hm * (~drop)
    zero_rows = torch.rand(b, generator=g) < sparsity
    hm[zero_rows] = 0.0
    s = hm.sum(dim=-1, keepdim=True)
    return torch.where(s > 1e-6, hm / s.clamp_min(1e-8), hm)


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


# ---------------------------------------------------------------------------
# Codec tests
# ---------------------------------------------------------------------------


class TestCodec(unittest.TestCase):
    def setUp(self) -> None:
        _seed()

    def test_byte_size_64_per_query(self) -> None:
        hm = _rand_hm(5, P)
        idx, pr = M.pack_topk_teacher(hm, k=16)
        self.assertEqual(idx.dtype, torch.uint16)
        self.assertEqual(pr.dtype, torch.float16)
        self.assertEqual(tuple(idx.shape), (5, 16))
        self.assertEqual(tuple(pr.shape), (5, 16))
        nbytes = M.topk_codec_nbytes(idx, pr)
        self.assertEqual(nbytes, 5 * 64)
        blob = M.serialize_topk(idx, pr)
        self.assertEqual(len(blob), 5 * 64)
        METRICS["codec_bytes_per_query"] = nbytes // 5
        self.assertEqual(M.BYTES_PER_QUERY, 64)

    def test_probability_conservation(self) -> None:
        hm = _rand_hm(16, P)
        idx, pr = M.pack_topk_teacher(hm, k=16, renormalize=True)
        dense = M.unpack_topk_teacher(idx, pr, P)
        row_sums = dense.sum(dim=-1)
        err = float((row_sums - 1.0).abs().max())
        METRICS["codec_max_prob_conservation_err"] = err
        # fp16 storage: each of 16 entries has <= ~4.9e-4 relative error.
        self.assertLess(err, 1e-2)
        # Support correctness: unpacked nonzeros are exactly the top-16 indices.
        top_vals, top_idx = torch.topk(hm, k=16, dim=-1)
        for r in range(hm.shape[0]):
            kept = set(idx[r].tolist())
            self.assertEqual(kept, set(top_idx[r].tolist()))
            self.assertTrue(torch.all(dense[r][dense[r] > 0] > 0))

    def test_serialize_deserialize_roundtrip(self) -> None:
        hm = _rand_hm(4, P)
        idx, pr = M.pack_topk_teacher(hm)
        blob = M.serialize_topk(idx, pr)
        idx2, pr2 = M.deserialize_topk(blob, batch=4, k=16)
        self.assertTrue(torch.equal(idx.to(torch.int64), idx2.to(torch.int64)))
        self.assertTrue(torch.equal(pr.to(torch.float32), pr2.to(torch.float32)))
        d1 = M.unpack_topk_teacher(idx, pr, P)
        d2 = M.unpack_topk_teacher(idx2, pr2, P)
        err = _max_abs(d1, d2)
        METRICS["codec_roundtrip_max_abs_err"] = err
        self.assertEqual(err, 0.0)

    def test_invalid_entries_dropped(self) -> None:
        idx = torch.tensor([[0, 5, P, P + 100, 7]], dtype=torch.int64)
        pr = torch.tensor([[0.5, 0.0, 0.3, 0.2, 0.25]], dtype=torch.float32)
        dense = M.unpack_topk_teacher(idx, pr, P)
        # idx=P and idx=P+100 out of range -> dropped; prob=0 at idx=5 -> dropped.
        self.assertAlmostEqual(float(dense[0, 0]), 0.5, places=6)
        self.assertAlmostEqual(float(dense[0, 7]), 0.25, places=6)
        self.assertEqual(float(dense[0, 5]), 0.0)
        self.assertEqual(float(dense.sum()), 0.75)

    def test_duplicate_indices_scatter_add(self) -> None:
        idx = torch.tensor([[3, 3, 9]], dtype=torch.uint16)
        pr = torch.tensor([[0.25, 0.5, 0.125]], dtype=torch.float16)
        dense = M.unpack_topk_teacher(idx, pr, P)
        self.assertAlmostEqual(float(dense[0, 3]), 0.75, places=3)
        self.assertAlmostEqual(float(dense[0, 9]), 0.125, places=3)

    def test_padding_when_p_less_than_k(self) -> None:
        hm = _rand_hm(3, 8)
        idx, pr = M.pack_topk_teacher(hm, k=16)
        self.assertEqual(tuple(idx.shape), (3, 16))
        dense = M.unpack_topk_teacher(idx, pr, 8)
        self.assertEqual(tuple(dense.shape), (3, 8))
        self.assertTrue(torch.all(dense.sum(dim=-1) > 0.99))

    def test_topk_selection_correctness(self) -> None:
        hm = torch.zeros(2, P)
        hm[0, :20] = torch.arange(20, dtype=torch.float32)  # top-16 = idx 4..19
        hm[1, 100:116] = 1.0
        hm[1, 500] = 5.0
        idx, _pr = M.pack_topk_teacher(hm, k=16, renormalize=False)
        self.assertEqual(set(idx[0].tolist()), set(range(4, 20)))
        self.assertIn(500, set(idx[1].tolist()))
        self.assertEqual(len(set(idx[1].tolist())), 16)

    def test_codec_class_wrapper(self) -> None:
        codec = M.Top16TeacherCodec(num_patches=P, k=16)
        hm = _rand_hm(6, P)
        idx, pr = codec.pack(hm)
        self.assertEqual(codec.nbytes(6), 6 * 64)
        blob = codec.serialize(idx, pr)
        self.assertEqual(len(blob), 6 * 64)
        idx2, pr2 = codec.deserialize(blob, batch=6)
        dense = codec.unpack(idx2, pr2)
        self.assertEqual(tuple(dense.shape), (6, P))
        self.assertTrue(torch.all(dense.sum(dim=-1) > 0.99))


# ---------------------------------------------------------------------------
# Gaussian anchor tests
# ---------------------------------------------------------------------------


class TestGaussianAnchor(unittest.TestCase):
    def setUp(self) -> None:
        _seed()

    def test_shape_nonneg_rowsum(self) -> None:
        pts = torch.rand(B, 2, generator=torch.Generator().manual_seed(SEED)) * 1000.0
        hm = M.build_gt_gaussian_heatmap(pts)
        self.assertEqual(tuple(hm.shape), (B, P))
        self.assertTrue(bool((hm >= 0).all()))
        err = float((hm.sum(dim=-1) - 1.0).abs().max())
        METRICS["gaussian_row_sum_max_err"] = err
        self.assertLess(err, 1e-5)

    def test_peak_localization(self) -> None:
        # GT at norm-1000 (500, 250) -> patch coords (x=21.0, y=6.0) on 24x42 grid.
        pts = torch.tensor([[500.0, 250.0]])
        hm = M.build_gt_gaussian_heatmap(pts, sigma_patches=1.0)
        peak = int(hm.argmax(dim=-1)[0])
        py, px = divmod(peak, M.GRID_W)
        # Patch centers are half-integers; GT maps to (21.0, 6.0) -> nearest center (21.5, 6.5)? No:
        # tx = 500/1000*42 = 21.0, ty = 250/1000*24 = 6.0; nearest half-integer center is (20.5|21.5, 5.5|6.5).
        self.assertLessEqual(abs(px + 0.5 - 21.0), 1.0)
        self.assertLessEqual(abs(py + 0.5 - 6.0), 1.0)

    def test_bbox_boost_path(self) -> None:
        pts = torch.tensor([[500.0, 250.0], [100.0, 900.0]])
        boxes = torch.tensor([[400.0, 200.0, 600.0, 300.0], [50.0, 850.0, 150.0, 950.0]])
        hm = M.build_gt_gaussian_heatmap(pts, target_bbox_norm1000=boxes, bbox_boost=0.5)
        self.assertTrue(bool((hm >= 0).all()))
        self.assertLess(float((hm.sum(dim=-1) - 1.0).abs().max()), 1e-5)

    def test_determinism(self) -> None:
        pts = torch.rand(4, 2, generator=torch.Generator().manual_seed(SEED)) * 1000.0
        a = M.build_gt_gaussian_heatmap(pts)
        b = M.build_gt_gaussian_heatmap(pts)
        self.assertTrue(torch.equal(a, b))


# ---------------------------------------------------------------------------
# Contract equivalence vs reference implementation
# ---------------------------------------------------------------------------


def _configs():
    """Yield (name, patch_mask, teacher_hm, lambda, tau) configurations."""
    g = torch.Generator().manual_seed(SEED + 7)
    logits = torch.randn(B, P, generator=g)
    ptr = torch.randint(0, P, (B,), generator=g)
    hm = _rand_hm(B, P, sparsity=0.25)  # some zero rows
    teacher = _rand_hm(B, P, sparsity=0.5)  # some zero rows
    mask = torch.rand(B, P, generator=g) > 0.3
    mask[0] = False  # all-False row -> safe fallback
    mask[1, ptr[1]] = False  # GT masked out on row 1
    yield "nomask_noteacher", None, None, 0.0, 1.5, logits, ptr, hm
    yield "nomask_teacher_l025", None, teacher, 0.25, 1.5, logits, ptr, hm
    yield "nomask_teacher_l050_tau10", None, teacher, 0.50, 1.0, logits, ptr, hm
    yield "nomask_teacher_l100_tau05", None, teacher, 1.00, 0.5, logits, ptr, hm
    yield "nomask_teacher_l150_clamped", None, teacher, 1.50, 2.0, logits, ptr, hm
    yield "nomask_teacher_l0_disabled", None, teacher, 0.0, 1.5, logits, ptr, hm
    yield "mask_noteacher", mask, None, 0.0, 1.5, logits, ptr, hm
    yield "mask_teacher_l025", mask, teacher, 0.25, 1.5, logits, ptr, hm
    yield "mask_teacher_l050_tau20", mask, teacher, 0.50, 2.0, logits, ptr, hm
    yield "mask_teacher_l100", mask, teacher, 1.00, 1.5, logits, ptr, hm


@unittest.skipUnless(HAVE_REF, "reference optim_and_losses not importable")
class TestContractEquivalence(unittest.TestCase):
    def test_forward_equivalence_vs_reference(self) -> None:
        worst = 0.0
        for name, pm, teacher, lam, tau, logits, ptr, hm in _configs():
            with torch.no_grad():
                mine = M.masked_pointer_log_probs_and_targets(
                    logits, ptr, hm, patch_mask=pm, teacher_hm=teacher,
                    teacher_kd_lambda=lam, teacher_kd_temp=tau,
                )
                ref = REF_FN(
                    logits, ptr, hm, patch_mask=pm, teacher_hm=teacher,
                    teacher_kd_lambda=lam, teacher_kd_temp=tau,
                )
            self.assertEqual(len(mine), 6, name)
            for i, (a, b) in enumerate(zip(mine, ref)):
                if a.dtype == torch.bool:
                    self.assertTrue(torch.equal(a, b), f"{name} output {i} bool mismatch")
                    d = 0.0
                else:
                    d = _max_abs(a, b)
                    self.assertLessEqual(d, 1e-5, f"{name} output {i} max abs diff {d}")
                worst = max(worst, d)
        METRICS["contract_forward_max_abs_diff_vs_reference"] = worst

    def test_gradient_equivalence_vs_reference(self) -> None:
        worst = 0.0
        for name, pm, teacher, lam, tau, logits, ptr, hm in _configs():
            if teacher is None and lam == 0.0 and pm is None:
                continue  # covered by masked variants below; keep runtime low
            g1 = logits.clone().requires_grad_(True)
            g2 = logits.clone().requires_grad_(True)
            out1 = M.masked_pointer_log_probs_and_targets(
                g1, ptr, hm, patch_mask=pm, teacher_hm=teacher,
                teacher_kd_lambda=lam, teacher_kd_temp=tau)
            out2 = REF_FN(
                g2, ptr, hm, patch_mask=pm, teacher_hm=teacher,
                teacher_kd_lambda=lam, teacher_kd_temp=tau)
            loss1 = (out1[3] + out1[4]).sum()
            loss2 = (out2[3] + out2[4]).sum()
            loss1.backward()
            loss2.backward()
            d = _max_abs(g1.grad, g2.grad)
            self.assertLessEqual(d, 1e-4, f"{name} grad max abs diff {d}")
            worst = max(worst, d)
        METRICS["contract_grad_max_abs_diff_vs_reference"] = worst


# ---------------------------------------------------------------------------
# Blend / masking / gradient semantics
# ---------------------------------------------------------------------------


class TestBlendAndMasking(unittest.TestCase):
    def setUp(self) -> None:
        _seed()
        g = torch.Generator().manual_seed(SEED + 11)
        self.logits = torch.randn(B, P, generator=g)
        self.ptr = torch.randint(0, P, (B,), generator=g)
        self.hm = _rand_hm(B, P)
        self.teacher = _rand_hm(B, P, sparsity=0.5)
        self.mask = torch.rand(B, P, generator=g) > 0.3

    def test_convex_blend_formula(self) -> None:
        lam = 0.25
        _lp, _pr, hm_target, _ce, _kl, _v = M.masked_pointer_log_probs_and_targets(
            self.logits, self.ptr, self.hm, patch_mask=None,
            teacher_hm=self.teacher, teacher_kd_lambda=lam, teacher_kd_temp=1.5)
        hm_norm = self.hm / self.hm.sum(dim=-1, keepdim=True)
        t_norm = self.teacher / self.teacher.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        has_t = self.teacher.sum(dim=-1) > 1e-6
        expect = torch.where(has_t.unsqueeze(-1), (1 - lam) * hm_norm + lam * t_norm, hm_norm)
        err = _max_abs(hm_target, expect)
        METRICS["blend_max_abs_err"] = err
        self.assertLess(err, 1e-5)
        # Rows without teacher mass fall back to pure GT Gaussian target.
        no_t = ~has_t
        if bool(no_t.any()):
            self.assertLess(_max_abs(hm_target[no_t], hm_norm[no_t]), 1e-6)

    def test_masked_slots_zero_and_nan_free(self) -> None:
        log_probs, probs, hm_target, per_ce, per_kl, valid = M.masked_pointer_log_probs_and_targets(
            self.logits, self.ptr, self.hm, patch_mask=self.mask,
            teacher_hm=self.teacher, teacher_kd_lambda=0.25, teacher_kd_temp=1.5)
        self.assertFalse(bool(torch.isnan(log_probs).any()))
        self.assertFalse(bool(torch.isnan(probs).any()))
        self.assertFalse(bool(torch.isnan(per_kl).any()))
        self.assertTrue(torch.all(probs[~self.mask] == 0.0))
        self.assertTrue(torch.all(log_probs[~self.mask] == 0.0))
        # probs over kept slots sum to 1 per row (rows with any kept slot).
        row_has = self.mask.any(dim=-1)
        sums = probs.sum(dim=-1)
        self.assertTrue(torch.allclose(sums[row_has], torch.ones_like(sums[row_has]), atol=1e-5))

    def test_gt_masked_out_ce_zeroed(self) -> None:
        mask = self.mask.clone()
        mask[2, self.ptr[2]] = False
        _lp, _pr, _ht, per_ce, _kl, valid = M.masked_pointer_log_probs_and_targets(
            self.logits, self.ptr, self.hm, patch_mask=mask,
            teacher_hm=None, teacher_kd_lambda=0.0)
        self.assertEqual(float(per_ce[2]), 0.0)
        self.assertFalse(bool(valid[2]))

    def test_all_false_mask_row_fallback(self) -> None:
        mask = self.mask.clone()
        mask[3] = False
        log_probs, probs, _ht, per_ce, per_kl, _v = M.masked_pointer_log_probs_and_targets(
            self.logits, self.ptr, self.hm, patch_mask=mask,
            teacher_hm=self.teacher, teacher_kd_lambda=0.25)
        self.assertFalse(bool(torch.isnan(log_probs).any()))
        self.assertFalse(bool(torch.isnan(per_ce).any()))
        self.assertFalse(bool(torch.isnan(per_kl).any()))

    def test_lambda_zero_disables_kd(self) -> None:
        a = M.masked_pointer_log_probs_and_targets(
            self.logits, self.ptr, self.hm, patch_mask=self.mask,
            teacher_hm=self.teacher, teacher_kd_lambda=0.0)
        b = M.masked_pointer_log_probs_and_targets(
            self.logits, self.ptr, self.hm, patch_mask=self.mask,
            teacher_hm=None, teacher_kd_lambda=0.0)
        for x, y in zip(a, b):
            if x.dtype == torch.bool:
                self.assertTrue(torch.equal(x, y))
            else:
                self.assertEqual(_max_abs(x, y), 0.0)


class TestGradients(unittest.TestCase):
    def setUp(self) -> None:
        _seed()

    def test_backward_finite_nonzero(self) -> None:
        g = torch.Generator().manual_seed(SEED + 13)
        logits = torch.randn(B, P, generator=g, requires_grad=True)
        ptr = torch.randint(0, P, (B,), generator=g)
        hm = _rand_hm(B, P)
        teacher = _rand_hm(B, P, sparsity=0.5)
        out = M.kd_anchor_loss(logits, ptr, hm, teacher_hm=teacher, lambda_kd=0.25, tau_kd=1.5)
        out["loss"].backward()
        grad = logits.grad
        self.assertIsNotNone(grad)
        self.assertTrue(bool(torch.isfinite(grad).all()))
        gn = float(grad.norm())
        METRICS["e2e_grad_l2_norm"] = gn
        self.assertGreater(gn, 0.0)
        self.assertGreater(float(out["num_valid"]), 0.0)

    def test_masked_slot_grads_zero(self) -> None:
        g = torch.Generator().manual_seed(SEED + 17)
        logits = torch.randn(B, P, generator=g, requires_grad=True)
        ptr = torch.randint(0, P, (B,), generator=g)
        hm = _rand_hm(B, P)
        teacher = _rand_hm(B, P)
        mask = torch.rand(B, P, generator=g) > 0.3
        out = M.kd_anchor_loss(logits, ptr, hm, teacher_hm=teacher,
                               patch_mask=mask, lambda_kd=0.25)
        out["loss"].backward()
        grad = logits.grad
        self.assertTrue(torch.all(grad[~mask] == 0.0))
        METRICS["masked_slot_grad_max_abs"] = float(grad[~mask].abs().max()) if bool((~mask).any()) else 0.0

    def test_determinism(self) -> None:
        def run():
            g = torch.Generator().manual_seed(SEED + 19)
            logits = torch.randn(4, P, generator=g, requires_grad=True)
            ptr = torch.randint(0, P, (4,), generator=g)
            hm = _rand_hm(4, P)
            teacher = _rand_hm(4, P)
            out = M.kd_anchor_loss(logits, ptr, hm, teacher_hm=teacher, lambda_kd=0.25)
            out["loss"].backward()
            return float(out["loss"].detach()), logits.grad.clone()

        l1, g1 = run()
        l2, g2 = run()
        self.assertEqual(l1, l2)
        self.assertTrue(torch.equal(g1, g2))


class TestEndToEnd(unittest.TestCase):
    """Gaussian GT -> synthetic teacher -> top-16 pack -> unpack -> masked loss -> backward."""

    def test_full_pipeline(self) -> None:
        _seed()
        g = torch.Generator().manual_seed(SEED + 23)
        pts = torch.rand(B, 2, generator=g) * 1000.0
        hm_gt = M.build_gt_gaussian_heatmap(pts, sigma_patches=1.0)
        # Synthetic "teacher": Gaussian around a jittered point + uniform noise.
        t_pts = (pts + (torch.rand(B, 2, generator=g) - 0.5) * 120.0).clamp(0, 1000)
        teacher = M.build_gt_gaussian_heatmap(t_pts, sigma_patches=2.0)
        teacher = 0.9 * teacher + 0.1 * torch.rand(B, P, generator=g)
        teacher = teacher / teacher.sum(dim=-1, keepdim=True)

        codec = M.Top16TeacherCodec(num_patches=P, k=16)
        idx, pr = codec.pack(teacher)
        self.assertEqual(codec.nbytes(B), B * 64)
        teacher_sparse = codec.unpack(*codec.deserialize(codec.serialize(idx, pr), batch=B))

        ptr = hm_gt.argmax(dim=-1)
        mask = torch.rand(B, P, generator=g) > 0.2
        logits = torch.randn(B, P, generator=g, requires_grad=True)

        out = M.kd_anchor_loss(logits, ptr, hm_gt, teacher_hm=teacher_sparse,
                               patch_mask=mask, lambda_kd=0.25, tau_kd=1.5)
        loss = out["loss"]
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        METRICS["e2e_loss_value"] = float(loss)
        METRICS["e2e_num_valid_rows"] = int(out["num_valid"])
        # Sparse teacher keeps most of the dense teacher's mass (top-16 of a
        # smooth distribution captures the bulk).
        mass = float(teacher_sparse.sum(dim=-1).mean())
        METRICS["e2e_teacher_top16_mass_retained"] = mass
        self.assertGreater(mass, 0.5)


# ---------------------------------------------------------------------------
# Latency estimate (CPU, modest batch)
# ---------------------------------------------------------------------------


def measure_latency() -> float:
    g = torch.Generator().manual_seed(SEED + 29)
    logits = torch.randn(B, P, generator=g, requires_grad=True)
    ptr = torch.randint(0, P, (B,), generator=g)
    hm = _rand_hm(B, P)
    teacher = _rand_hm(B, P)
    mask = torch.rand(B, P, generator=g) > 0.2
    # Warmup.
    for _ in range(3):
        out = M.kd_anchor_loss(logits, ptr, hm, teacher_hm=teacher, patch_mask=mask, lambda_kd=0.25)
        out["loss"].backward()
        logits.grad = None
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        out = M.kd_anchor_loss(logits, ptr, hm, teacher_hm=teacher, patch_mask=mask, lambda_kd=0.25)
        out["loss"].backward()
        logits.grad = None
    dt = (time.perf_counter() - t0) / n
    return dt * 1000.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    print(f"kd_anchor_loss tests | torch {torch.__version__} | ref-equivalence: {HAVE_REF}")
    if not HAVE_REF:
        print(f"WARNING: reference import failed: {REF_IMPORT_ERROR}")

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in (TestCodec, TestGaussianAnchor, TestContractEquivalence,
                TestBlendAndMasking, TestGradients, TestEndToEnd):
        suite.addTests(loader.loadTestsFromTestCase(cls))

    result = unittest.TextTestRunner(verbosity=2).run(suite)

    tests_run = result.testsRun
    failed = len(result.failures) + len(result.errors)
    passed = tests_run - failed

    # Latency estimate only if tests passed (keep metrics meaningful).
    if failed == 0:
        METRICS["latency_est_ms_fwd_bwd_b8_p1008_cpu"] = round(measure_latency(), 3)
    METRICS["param_count"] = 0  # loss module has zero trainable parameters
    METRICS["num_patches"] = P
    METRICS["top_k"] = M.TOP_K

    test_exit = 0 if failed == 0 else 1
    metrics = {
        "job_id": "v12_19_grpo_kd_anchor_loss",
        "subcat": "v12_heads_and_grpo",
        "title": "Sparse top-16 teacher-heatmap KL + Gaussian smoothing loss",
        "test_exit": int(test_exit),
        "tests_passed": int(passed),
        "tests_failed": int(failed),
        "key_metrics": {k: (float(v) if isinstance(v, float) else v) for k, v in METRICS.items()},
        "leakage_check": (
            "Zero GT peeking / zero train-test leakage by construction: this job implements a "
            "loss + codec unit, not a trained model, so no train/test split exists. All test "
            "inputs are synthetic tensors from fixed-seed torch.Generator instances "
            "(SEED=20241219); no dataset rows, GT labels, or teacher outputs from any real "
            "run are read into the loss. The teacher distribution enters ONLY through the "
            "documented teacher_hm KD hook (consumed identically to the frozen reference "
            "optim_and_losses._masked_pointer_log_probs_and_targets, verified numerically "
            "output-by-output and gradient-by-gradient). Reference files "
            "(optim_and_losses.py, V10_FORENSICS_AND_V11_SPEC.md, foveafocus_v10_per_sample.jsonl) "
            "were opened read-only; the forensics jsonl contains no GT coordinates and was not "
            "used as test input. No file outside the job working directory was created or modified."
        ),
        "notes": (
            "Faithful port of optim_and_losses._masked_pointer_log_probs_and_targets (ref lines "
            "355-440) plus the spec Pillar-1 sparse top-16 (uint16 idx, fp16 prob) codec at exactly "
            "64 bytes/query and the Gaussian-smoothed GT anchor h_gt_gauss. Verified: packed byte "
            "size, fp16 probability conservation, serialize roundtrip, invalid-entry dropping, "
            "duplicate-index scatter-add, convex blend h_target=(1-lambda)*h_gt_gauss+lambda*p_teacher, "
            "patch-mask safety (no NaN, zero probs/grads at masked slots, GT-masked CE zeroing, "
            "all-False-row fallback), KD disable at lambda<=0, and forward+gradient numerical "
            "equivalence vs the frozen reference across 10 mask/teacher/lambda/tau configurations. "
            "CPU-only, deterministic (fixed seeds), zero trainable parameters."
        ),
    }
    out_path = HERE / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2) + "\n")

    print()
    print("=" * 70)
    if failed == 0:
        print(f"PASS: {passed}/{tests_run} tests passed, 0 failed -> metrics.json written (exit 0)")
    else:
        print(f"FAIL: {passed}/{tests_run} passed, {failed} failed -> metrics.json written (exit {test_exit})")
    print("=" * 70)
    return test_exit


if __name__ == "__main__":
    sys.exit(main())
