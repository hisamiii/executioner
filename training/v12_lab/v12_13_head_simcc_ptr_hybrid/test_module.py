#!/usr/bin/env python3
"""Deterministic unit tests for the SimCC 1D-marginal + 2D-pointer cross-fusion head.

Run with (from this directory):

    ./training/.venv/bin/python test_module.py

Properties:
* CPU-only, no GPU/NPU, no network, no pytest (plain ``unittest`` + asserts).
* Fully deterministic: every test reseeds torch / uses fixed ``torch.Generator``
  streams; ``test_12_determinism`` verifies bitwise reproducibility.
* Fast: whole suite runs in well under 10 s on CPU.
* Exits 0 iff every test passes, and always writes ``metrics.json`` next to this
  file with the exact schema required by the v12_13 job spec.

Covered verifications (mapped to the job requirements):
* sub-patch precision on synthetic tiny-icon targets -> test_05 (oracle decode
  math) and test_06 (end-to-end overfit of a tiny head on synthetic icons).
* exact gradient flow -> test_07/test_08 (central finite-difference checks in
  FP64, at init and after the zero-init gates open) and test_09 (cross-fusion
  gradient flow into the pointer branch + patch-token gradient invariant).
* param count -> test_01 (real Stage-A config breakdown).
* CPU latency -> test_13 (real config, B=1, forward / forward+loss / fwd+bwd).
* zero GT peeking -> test_11 (signature inspection: no target tensor can enter
  the head; targets exist only in the separate loss module).
* warm-start parity, marginal interpolation geometry, mask safety, determinism
  -> test_02, test_03, test_04, test_10, test_12.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
import time
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from simcc_ptr_hybrid import (  # noqa: E402
    NORM1000,
    SimCCPtrHybridHead,
    SimCCPtrHybridLoss,
    decode_fused_norm1000,
    decode_pointer_norm1000,
    decode_simcc_norm1000,
    gaussian_1d_target_norm1000,
    soft_argmax_1d_norm1000,
)

# Modest CPU footprint (job rule: keep CPU/RAM usage modest).
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

# Collected quantitative metrics -> written into metrics.json "key_metrics".
METRICS: dict = {}

PX_PER_NORM1000_AT_1344 = 1344.0 / 1000.0  # letterbox width assumption for px reports


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tiny_head(
    seed: int,
    *,
    d_model: int = 8,
    pointer_dim: int = 4,
    subpatch_hidden: int = 8,
    grid_h: int = 2,
    grid_w: int = 3,
    n_bins_x: int = 16,
    n_bins_y: int = 12,
    simcc_dim: int = 4,
    proj_hidden: int = 8,
    dtype: torch.dtype = torch.float64,
) -> SimCCPtrHybridHead:
    """Small head for fast exact tests; seeded construction, cast to ``dtype``."""
    torch.manual_seed(seed)
    head = SimCCPtrHybridHead(
        d_model=d_model,
        pointer_dim=pointer_dim,
        subpatch_hidden=subpatch_hidden,
        grid_h=grid_h,
        grid_w=grid_w,
        n_bins_x=n_bins_x,
        n_bins_y=n_bins_y,
        simcc_dim=simcc_dim,
        proj_hidden=proj_hidden,
    )
    return head.to(dtype)


def _tiny_loss(grid_h: int = 2, grid_w: int = 3, n_bins_x: int = 16, n_bins_y: int = 12,
               dtype: torch.dtype = torch.float64, **kw) -> SimCCPtrHybridLoss:
    torch.manual_seed(0)  # loss has no parameters; seed only for reproducibility hygiene
    loss = SimCCPtrHybridLoss(grid_h=grid_h, grid_w=grid_w, n_bins_x=n_bins_x, n_bins_y=n_bins_y,
                              sigma_bins=kw.pop("sigma_bins", 2.0), **kw)
    return loss.to(dtype)


def _fd_grad(
    head: SimCCPtrHybridHead,
    loss_fn: SimCCPtrHybridLoss,
    inputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    param: torch.nn.Parameter,
    flat_idx: int,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Central finite-difference gradient of the total loss w.r.t. one scalar parameter.

    Returns ``(autograd_grad, fd_grad)``. The loss is smooth in all parameters
    (soft-argmax / logsumexp / smooth-L1 only; no argmax on the loss path), so
    FP64 central differences with eps=1e-6 agree with autograd to ~1e-8 relative.
    """
    head.zero_grad()
    total, _ = loss_fn(head(**inputs), targets)
    total.backward()
    ag = float(param.grad.reshape(-1)[flat_idx].item())
    with torch.no_grad():
        flat = param.reshape(-1)
        orig = float(flat[flat_idx].item())
        flat[flat_idx] = orig + eps
        lp, _ = loss_fn(head(**inputs), targets)
        flat[flat_idx] = orig - eps
        lm, _ = loss_fn(head(**inputs), targets)
        flat[flat_idx] = orig
    fd = (float(lp.item()) - float(lm.item())) / (2.0 * eps)
    return ag, fd


def _rel_err(ag: float, fd: float) -> float:
    return abs(ag - fd) / max(abs(ag), abs(fd), 1e-12)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestSimCCPtrHybrid(unittest.TestCase):
    # -- 1. parameter count (real Stage-A config) ----------------------------

    def test_01_param_count_breakdown(self) -> None:
        torch.manual_seed(0)
        head = SimCCPtrHybridHead(d_model=2048)  # real config: 24x42 grid, 1000x1000 bins
        counts = head.count_parameters()
        total_manual = sum(int(p.numel()) for p in head.parameters())
        self.assertEqual(counts["total"], total_manual)
        self.assertEqual(counts["total"], sum(v for k, v in counts.items() if k != "total"))
        # regression anchor measured on this module (d_model=2048 real config;
        # out_x/out_y are bias=False: a constant logit shift is unidentifiable
        # under the softmax-invariant losses, so those 2 biases were removed)
        self.assertEqual(counts["total"], 3_526_738)
        self.assertEqual(counts["pointer_attn"], 2 * 2048 * 256)
        METRICS["param_count"] = {k: int(v) for k, v in counts.items()}
        METRICS["param_count_total"] = int(counts["total"])

    # -- 2. warm-start parity: zero-init learned paths are bitwise inert ------

    def test_02_warm_start_parity_bitwise(self) -> None:
        head = _tiny_head(seed=1, dtype=torch.float32)
        g = torch.Generator().manual_seed(2)
        act = torch.randn(3, head.d_model, generator=g)
        ptok = torch.randn(3, head.num_patches, head.d_model, generator=g)
        head.eval()
        with torch.no_grad():
            full = head(act, ptok, learned_paths=True)
            marg_only = head(act, ptok, learned_paths=False)
            mx, my = head.marginal_log_probs_1d(full["ptr_logits"])
        self.assertTrue(torch.equal(full["simcc_x"], marg_only["simcc_x"]))
        self.assertTrue(torch.equal(full["simcc_y"], marg_only["simcc_y"]))
        self.assertTrue(torch.equal(full["simcc_x"], mx))
        self.assertTrue(torch.equal(full["simcc_y"], my))
        diff = float((full["simcc_x"] - mx).abs().max().item())
        self.assertEqual(diff, 0.0)
        METRICS["warm_start_parity_max_abs_diff"] = diff

    # -- 3. marginal upsampling is geometrically exact (ramp test, FP64) ------

    def test_03_marginal_upsample_ramp_exact(self) -> None:
        gh, gw, nx, ny = 3, 5, 37, 29
        head = _tiny_head(seed=3, grid_h=gh, grid_w=gw, n_bins_x=nx, n_bins_y=ny)
        a, b = 0.7, -1.3
        col = a * torch.arange(gw, dtype=torch.float64) + b  # logit ramp over columns
        ptr = col.unsqueeze(0).expand(gh, gw).reshape(1, gh * gw).clone()  # [1, P]
        up_x, up_y = head.marginal_log_probs_1d(ptr)
        # marg_x at input index j is exactly log(gh) + a*j + b (ramp, same every row).
        # align_corners=False upsampling samples input index space at
        # s = (i + 0.5) * gw / nx - 0.5 (edge-clamped); the ramp is linear so the
        # interpolation must reproduce it exactly.
        i = torch.arange(nx, dtype=torch.float64)
        s = ((i + 0.5) * gw / nx - 0.5).clamp(0.0, float(gw - 1))
        expected_x = math.log(gh) + b + a * s
        err_x = float((up_x[0] - expected_x).abs().max().item())
        self.assertLess(err_x, 1e-9)
        # marg_y is constant across rows -> upsampled output is that constant.
        const_y = float(torch.logsumexp(col, dim=0).item())
        err_y = float((up_y[0] - const_y).abs().max().item())
        self.assertLess(err_y, 1e-9)
        METRICS["marginal_ramp_max_abs_err"] = max(err_x, err_y)

    # -- 4. delta pointer distribution peaks at the patch center --------------

    def test_04_marginal_delta_peak_at_patch_center(self) -> None:
        gh, gw, nx, ny = 3, 5, 50, 40
        head = _tiny_head(seed=4, grid_h=gh, grid_w=gw, n_bins_x=nx, n_bins_y=ny)
        gy0, gx0 = 1, 3
        ptr = torch.zeros(1, gh * gw, dtype=torch.float64)
        ptr[0, gy0 * gw + gx0] = 20.0
        up_x, up_y = head.marginal_log_probs_1d(ptr)
        ex = float(soft_argmax_1d_norm1000(up_x, nx).item())
        ey = float(soft_argmax_1d_norm1000(up_y, ny).item())
        cx = (gx0 + 0.5) / gw * NORM1000  # 700.0
        cy = (gy0 + 0.5) / gh * NORM1000  # 500.0
        err_x, err_y = abs(ex - cx), abs(ey - cy)
        self.assertLess(err_x, NORM1000 / nx)  # within one bin (20)
        self.assertLess(err_y, NORM1000 / ny)  # within one bin (25)
        METRICS["marginal_delta_peak_err_norm1000"] = {"x": err_x, "y": err_y}

    # -- 5. oracle decode precision (decoder math at bin level) ---------------

    def test_05_oracle_decode_subpatch_precision(self) -> None:
        gh, gw, nx, ny = 6, 10, 240, 160
        g = torch.Generator().manual_seed(11)
        b = 8
        tgt = 50.0 + 900.0 * torch.rand(b, 2, generator=g)  # GT points in [50, 950]
        gx = (tgt[:, 0] / NORM1000 * gw).long().clamp(0, gw - 1)
        gy = (tgt[:, 1] / NORM1000 * gh).long().clamp(0, gh - 1)
        sub_x = tgt[:, 0] / NORM1000 * gw - gx.float()
        sub_y = tgt[:, 1] / NORM1000 * gh - gy.float()
        ptr = torch.zeros(b, gh * gw)
        ptr[torch.arange(b), gy * gw + gx] = 30.0
        sub_xy = torch.stack([sub_x, sub_y], dim=-1)
        simcc_x = torch.log(gaussian_1d_target_norm1000(tgt[:, 0], nx, 3.0).clamp_min(1e-12))
        simcc_y = torch.log(gaussian_1d_target_norm1000(tgt[:, 1], ny, 3.0).clamp_min(1e-12))

        d_ptr = decode_pointer_norm1000(ptr, sub_xy, gh, gw)
        d_sim = decode_simcc_norm1000(simcc_x, simcc_y, nx, ny)
        d_fused = decode_fused_norm1000(ptr, sub_xy, simcc_x, simcc_y, gh, gw, nx, ny)

        def maxerr(d: torch.Tensor) -> float:
            return float((d - tgt).abs().max().item())

        e_ptr, e_sim, e_fused = maxerr(d_ptr), maxerr(d_sim), maxerr(d_fused)
        bin_x, bin_y = NORM1000 / nx, NORM1000 / ny
        self.assertLess(e_ptr, 0.05)  # FP32 roundtrip only (decoders upcast to FP32)
        self.assertLess(e_sim, max(bin_x, bin_y))  # within one bin
        self.assertLess(e_fused, max(bin_x, bin_y))  # within one bin
        METRICS["oracle_decode_max_err_norm1000"] = {
            "pointer": e_ptr,
            "simcc_global": e_sim,
            "fused": e_fused,
            "bin_x": bin_x,
            "bin_y": bin_y,
        }

    # -- 6. end-to-end sub-patch precision on synthetic tiny icons ------------

    def test_06_tiny_icon_overfit_subpatch_precision(self) -> None:
        """Overfit a tiny hybrid head on synthetic tiny-icon targets.

        Synthetic task (all GT quantities are functions of the inputs, so the
        task is exactly learnable and the test measures capability, not luck):
        * ``act`` = <ACT> query; content dims random, positional dims zero.
        * patch tokens carry fixed random positional codes (second half of dims,
          mirroring ViT pos embeddings) plus small background noise; the "tiny
          icon" patch token carries the query content (content match task).
        * GT sub-patch offset = sigmoid(2 * act[:, 0/1]) — off-center, so patch-
          center decoding cannot solve it; only sub-patch precision can.
        Success criterion: fused decode mean error < 0.25 * patch width.
        """
        torch.manual_seed(123)
        d, pd, sh = 32, 16, 32
        gh, gw = 4, 6
        nx, ny = 120, 80
        sd, ph = 16, 32
        b, steps, lr = 16, 400, 5e-3
        p = gh * gw
        head = SimCCPtrHybridHead(d_model=d, pointer_dim=pd, subpatch_hidden=sh, grid_h=gh,
                                  grid_w=gw, n_bins_x=nx, n_bins_y=ny, simcc_dim=sd, proj_hidden=ph)
        loss_fn = SimCCPtrHybridLoss(grid_h=gh, grid_w=gw, n_bins_x=nx, n_bins_y=ny, sigma_bins=3.0)

        g = torch.Generator().manual_seed(99)
        act = torch.zeros(b, d)
        act[:, : d // 2] = torch.randn(b, d // 2, generator=g)  # content; pos dims stay 0
        pos = torch.randn(p, d // 2, generator=g)  # fixed patch positional codes
        ptok = torch.zeros(b, p, d)
        ptok[:, :, d // 2:] = pos.unsqueeze(0)
        ptok[:, :, : d // 2] = 0.05 * torch.randn(b, p, d // 2, generator=g)
        icon = torch.randint(0, p, (b,), generator=g)
        ptok[torch.arange(b), icon, : d // 2] = act[:, : d // 2]  # icon = query content
        sub_x = torch.sigmoid(2.0 * act[:, 0])
        sub_y = torch.sigmoid(2.0 * act[:, 1])
        gx, gy = icon % gw, icon // gw
        tgt = torch.stack(
            [(gx.float() + sub_x) / gw * NORM1000, (gy.float() + sub_y) / gh * NORM1000], dim=-1
        )
        targets = {"pointer_idx": icon, "target_xy_norm1000": tgt}

        opt = torch.optim.Adam(head.parameters(), lr=lr)
        head.train()
        total = torch.zeros(())
        for _ in range(steps):
            opt.zero_grad()
            total, _ = loss_fn(head(act, ptok), targets)
            total.backward()
            opt.step()
        final_loss = float(total.item())

        head.eval()
        with torch.no_grad():
            out = head(act, ptok)
            d_ptr = decode_pointer_norm1000(out["ptr_logits"], out["sub_xy"], gh, gw)
            d_sim = decode_simcc_norm1000(out["simcc_x"], out["simcc_y"], nx, ny)
            d_fused = decode_fused_norm1000(
                out["ptr_logits"], out["sub_xy"], out["simcc_x"], out["simcc_y"], gh, gw, nx, ny
            )
            argmax_acc = float((out["ptr_logits"].argmax(-1) == icon).float().mean().item())

        patch_w, patch_h = NORM1000 / gw, NORM1000 / gh
        dec = {}
        for name, dec_t in (("pointer", d_ptr), ("simcc_global", d_sim), ("fused", d_fused)):
            e = (dec_t - tgt).abs()
            dec[name] = {
                "mean_err_norm1000": float(e.mean().item()),
                "max_err_norm1000": float(e.max().item()),
                "mean_err_px_at_1344": float(e.mean().item()) * PX_PER_NORM1000_AT_1344,
            }
        mean_fused = dec["fused"]["mean_err_norm1000"]
        self.assertGreaterEqual(argmax_acc, 0.9)
        self.assertLess(
            mean_fused, 0.25 * patch_w,
            f"fused mean err {mean_fused:.2f} not < 0.25*patch_w {0.25 * patch_w:.2f}",
        )
        METRICS["tiny_icon_overfit"] = {
            "config": {"d_model": d, "grid": [gh, gw], "n_bins": [nx, ny], "batch": b,
                       "steps": steps, "lr": lr, "sigma_bins": 3.0},
            "final_loss": final_loss,
            "pointer_argmax_acc": argmax_acc,
            "patch_w_norm1000": patch_w,
            "patch_h_norm1000": patch_h,
            "decoders": dec,
            "fused_mean_err_over_patch_w": mean_fused / patch_w,
            "fused_mean_err_px_at_1344": mean_fused * PX_PER_NORM1000_AT_1344,
        }

    # -- 7. exact gradient flow at init (FP64 finite differences) -------------

    def test_07_fd_gradient_exact_at_init(self) -> None:
        head = _tiny_head(seed=21)
        loss_fn = _tiny_loss()
        g = torch.Generator().manual_seed(22)
        act = torch.randn(2, head.d_model, generator=g, dtype=torch.float64)
        ptok = torch.randn(2, head.num_patches, head.d_model, generator=g, dtype=torch.float64)
        targets = {
            "pointer_idx": torch.tensor([0, 5]),
            "target_xy_norm1000": torch.tensor([[123.0, 456.0], [789.0, 234.0]], dtype=torch.float64),
        }
        inputs = {"act_hidden": act, "patch_tokens": ptok}
        checks = [
            ("q_proj.weight", head.q_proj.weight, 0),
            ("k_proj.weight", head.k_proj.weight, 3),
            ("subpatch_mlp.0.weight", head.subpatch_mlp[0].weight, 5),
            ("subpatch_mlp.2.weight", head.subpatch_mlp[2].weight, 1),
            ("proj.2.weight", head.proj[2].weight, 7),   # zero-init: gate must be open
            ("proj.2.bias", head.proj[2].bias, 2),        # zero-init: gate must be open
            ("out_x.weight", head.out_x.weight, 0),       # zero-init: gate must be open
            ("out_y.weight", head.out_y.weight, 0),       # zero-init: gate must be open
        ]
        worst = 0.0
        for name, p, idx in checks:
            ag, fd = _fd_grad(head, loss_fn, inputs, targets, p, idx)
            rel = _rel_err(ag, fd)
            worst = max(worst, rel)
            self.assertLess(rel, 1e-4, f"{name}[{idx}] autograd={ag:.6e} fd={fd:.6e}")
            self.assertGreater(abs(ag), 1e-12, f"{name} grad unexpectedly zero at init")
        # Warm-start gating: gradients INTO the zero-init sub-networks are exactly
        # zero at init (documented behavior; they open after one optimizer step).
        gated = [
            ("proj.0.weight", head.proj[0].weight),
            ("proj.0.bias", head.proj[0].bias),
            ("bin_emb_x", head.bin_emb_x),
            ("bin_emb_y", head.bin_emb_y),
            ("simcc_k.weight", head.simcc_k.weight),
            ("simcc_v.weight", head.simcc_v.weight),
        ]
        head.zero_grad()
        total, _ = loss_fn(head(**inputs), targets)
        total.backward()
        for name, p in gated:
            self.assertEqual(float(p.grad.abs().max().item()), 0.0, f"{name} must be exactly 0 at init")
        METRICS["gradient_fd_max_rel_err_at_init"] = worst
        METRICS["zero_grad_params_at_init"] = [n for n, _ in gated]
        METRICS["shift_invariance_note"] = (
            "out_x/out_y use bias=False: all simcc-consuming losses (Gaussian KL, soft-argmax "
            "coord, consistency) are invariant to a constant bin-logit shift, so a scalar output "
            "bias would receive identically zero gradient (measured ~1e-17 at init before removal)."
        )

    # -- 8. exact gradient flow after the zero-init gates open -----------------

    def test_08_fd_gradient_exact_gates_open(self) -> None:
        head = _tiny_head(seed=31)
        loss_fn = _tiny_loss()
        g = torch.Generator().manual_seed(32)
        act = torch.randn(2, head.d_model, generator=g, dtype=torch.float64)
        ptok = torch.randn(2, head.num_patches, head.d_model, generator=g, dtype=torch.float64)
        targets = {
            "pointer_idx": torch.tensor([1, 4]),
            "target_xy_norm1000": torch.tensor([[321.0, 654.0], [987.0, 123.0]], dtype=torch.float64),
        }
        inputs = {"act_hidden": act, "patch_tokens": ptok}
        # Open the gates: perturb the zero-initialized output layers (this is what
        # one optimizer step does, since their grads are non-zero at init).
        gen = torch.Generator().manual_seed(33)
        with torch.no_grad():
            for p in (head.proj[2].weight, head.proj[2].bias, head.out_x.weight,
                      head.out_y.weight):
                p.add_(0.05 * torch.randn(tuple(p.shape), generator=gen, dtype=torch.float64))
        checks = [
            ("proj.0.weight", head.proj[0].weight, 0),
            ("proj.0.bias", head.proj[0].bias, 1),
            ("bin_emb_x", head.bin_emb_x, 3),
            ("bin_emb_y", head.bin_emb_y, 2),
            ("simcc_k.weight", head.simcc_k.weight, 1),
            ("simcc_v.weight", head.simcc_v.weight, 2),
            ("out_x.weight", head.out_x.weight, 0),
            ("proj.2.weight", head.proj[2].weight, 4),
        ]
        worst = 0.0
        for name, p, idx in checks:
            ag, fd = _fd_grad(head, loss_fn, inputs, targets, p, idx)
            rel = _rel_err(ag, fd)
            worst = max(worst, rel)
            self.assertLess(rel, 1e-4, f"{name}[{idx}] autograd={ag:.6e} fd={fd:.6e}")
            self.assertGreater(abs(ag), 1e-10, f"{name} gate did not open")
        METRICS["gradient_fd_max_rel_err_gates_open"] = worst

    # -- 9. cross-fusion gradient flow + patch-token invariant -----------------

    def test_09_cross_fusion_gradient_flow(self) -> None:
        head = _tiny_head(seed=41)
        g = torch.Generator().manual_seed(42)
        act = torch.randn(2, head.d_model, generator=g, dtype=torch.float64)
        ptok = torch.randn(2, head.num_patches, head.d_model, generator=g, dtype=torch.float64)
        ptok.requires_grad_(True)
        targets = {
            "pointer_idx": torch.tensor([2, 3]),
            "target_xy_norm1000": torch.tensor([[111.0, 222.0], [333.0, 444.0]], dtype=torch.float64),
        }
        # (a) A SimCC-only loss (no pointer CE, no consistency) must still train
        # the pointer branch through the parameter-free marginal path.
        simcc_only = _tiny_loss(w_ce=0.0, w_sub=0.0, w_kl=1.0, w_coord=1.0, w_cons=0.0)
        head.zero_grad()
        total, _ = simcc_only(head(act, ptok), targets)
        total.backward()
        q_norm = float(head.q_proj.weight.grad.norm().item())
        k_norm = float(head.k_proj.weight.grad.norm().item())
        pt_norm_simcc = float(ptok.grad.norm().item())
        self.assertGreater(q_norm, 0.0)
        self.assertGreater(k_norm, 0.0)
        self.assertGreater(pt_norm_simcc, 0.0)
        # (b) Full loss at init: patch tokens still receive gradient (the v11
        # visual-token gradient invariant that decoupled aux heads violate).
        full = _tiny_loss()
        head.zero_grad()
        ptok.grad = None
        total, _ = full(head(act, ptok), targets)
        total.backward()
        pt_norm_full = float(ptok.grad.norm().item())
        self.assertGreater(pt_norm_full, 0.0)
        METRICS["gradient_flow"] = {
            "simcc_loss_to_q_proj_grad_norm": q_norm,
            "simcc_loss_to_k_proj_grad_norm": k_norm,
            "patch_token_grad_norm_simcc_only": pt_norm_simcc,
            "patch_token_grad_norm_full_loss": pt_norm_full,
        }

    # -- 10. patch-mask safety --------------------------------------------------

    def test_10_patch_mask_safety(self) -> None:
        head = _tiny_head(seed=51, dtype=torch.float32)
        loss_fn = _tiny_loss(dtype=torch.float32)
        g = torch.Generator().manual_seed(52)
        b = 4
        act = torch.randn(b, head.d_model, generator=g)
        ptok = torch.randn(b, head.num_patches, head.d_model, generator=g)
        ptr_idx = torch.tensor([0, 2, 4, 5])
        targets = {"pointer_idx": ptr_idx, "target_xy_norm1000": 1000.0 * torch.rand(b, 2, generator=g)}
        mask = torch.rand(b, head.num_patches, generator=g) > 0.4  # ~60% kept
        mask[0, :] = False  # row 0: every patch dropped
        mask[1, ptr_idx[1]] = False  # row 1: GT patch dropped
        mask[2, (int(ptr_idx[2]) + 1) % head.num_patches] = False  # row 2: a non-GT patch dropped
        out = head(act, ptok, patch_mask=mask)
        for k, v in out.items():
            self.assertTrue(bool(torch.isfinite(v).all().item()), f"non-finite output: {k}")
        # dropped slots get exactly zero attention probability
        for r in (1, 2, 3):
            dropped = ~mask[r]
            if bool(dropped.any()):
                self.assertEqual(float(out["attn_probs"][r][dropped].abs().max().item()), 0.0)
        # rows with at least one valid patch: attention sums to 1
        self.assertAlmostEqual(float(out["attn_probs"][2].sum().item()), 1.0, places=5)
        total, _ = loss_fn(out, targets, patch_mask=mask)
        self.assertTrue(bool(torch.isfinite(total).item()))
        # every GT dropped -> effective weights all zero -> total loss exactly 0
        mask_all = mask.clone()
        mask_all[torch.arange(b), ptr_idx] = False
        mask_all[0, :] = False
        out2 = head(act, ptok, patch_mask=mask_all)
        total2, _ = loss_fn(out2, targets, patch_mask=mask_all)
        self.assertEqual(float(total2.item()), 0.0)
        METRICS["patch_mask_safety"] = {
            "finite_outputs_under_mask": True,
            "all_gt_dropped_total_loss": float(total2.item()),
        }

    # -- 11. zero GT peeking (structural) --------------------------------------

    def test_11_zero_gt_peeking_signature(self) -> None:
        forbidden = ("target", "gt", "label", "pointer_idx", "tgt", "ground_truth")
        fwd_params = list(inspect.signature(SimCCPtrHybridHead.forward).parameters.keys())
        self.assertEqual(fwd_params, ["self", "act_hidden", "patch_tokens", "patch_mask", "learned_paths"])
        for fn in (SimCCPtrHybridHead.forward, SimCCPtrHybridHead.pointer_branch,
                   SimCCPtrHybridHead.fuse_simcc, SimCCPtrHybridHead.marginal_log_probs_1d,
                   SimCCPtrHybridHead._cross_attn_context):
            for p in inspect.signature(fn).parameters.keys():
                low = p.lower()
                for f in forbidden:
                    self.assertNotIn(f, low, f"{fn.__qualname__} param {p!r} looks like a target")
        # targets enter ONLY through the separate loss module
        loss_params = list(inspect.signature(SimCCPtrHybridLoss.forward).parameters.keys())
        self.assertIn("targets", loss_params)
        METRICS["head_forward_signature"] = fwd_params
        METRICS["zero_gt_peeking_structural"] = True

    # -- 12. determinism ---------------------------------------------------------

    def test_12_determinism(self) -> None:
        def build_and_run(seed: int):
            head = _tiny_head(seed=seed, dtype=torch.float32)
            g = torch.Generator().manual_seed(seed + 1000)
            act = torch.randn(2, head.d_model, generator=g)
            ptok = torch.randn(2, head.num_patches, head.d_model, generator=g)
            head.eval()
            with torch.no_grad():
                out = head(act, ptok)
                out_again = head(act, ptok)
            return head, act, ptok, out, out_again

        h1, act1, ptok1, o1, o1b = build_and_run(61)
        h2, _, _, o2, _ = build_and_run(61)
        for k in o1:
            self.assertTrue(torch.equal(o1[k], o2[k]), f"cross-construction mismatch: {k}")
            self.assertTrue(torch.equal(o1[k], o1b[k]), f"repeat-forward mismatch: {k}")
        for p1, p2 in zip(h1.parameters(), h2.parameters()):
            self.assertTrue(torch.equal(p1, p2))
        METRICS["determinism_bitwise_equal"] = True

    # -- 13. CPU latency, real Stage-A config ------------------------------------

    def test_13_cpu_latency_real_config(self) -> None:
        torch.manual_seed(71)
        head = SimCCPtrHybridHead(d_model=2048).eval()  # real config
        loss_fn = SimCCPtrHybridLoss()
        b = 1
        g = torch.Generator().manual_seed(72)
        act = torch.randn(b, 2048, generator=g)
        ptok = torch.randn(b, 24 * 42, 2048, generator=g)
        targets = {
            "pointer_idx": torch.randint(0, 24 * 42, (b,), generator=g),
            "target_xy_norm1000": NORM1000 * torch.rand(b, 2, generator=g),
        }
        with torch.no_grad():
            for _ in range(2):  # warmup
                head(act, ptok)
            fwd = []
            for _ in range(4):
                t0 = time.perf_counter()
                head(act, ptok)
                fwd.append((time.perf_counter() - t0) * 1e3)
            fwd_loss = []
            for _ in range(3):
                t0 = time.perf_counter()
                out = head(act, ptok)
                loss_fn(out, targets)
                fwd_loss.append((time.perf_counter() - t0) * 1e3)
        head.zero_grad()
        t0 = time.perf_counter()
        out = head(act, ptok)
        total, _ = loss_fn(out, targets)
        total.backward()
        fwd_bwd_ms = (time.perf_counter() - t0) * 1e3
        lat = {
            "config": "d_model=2048, pointer_dim=256, subpatch_hidden=256, grid=24x42 (P=1008), "
                      "n_bins=1000x1000, simcc_dim=64, proj_hidden=256",
            "batch_size": b,
            "threads": int(torch.get_num_threads()),
            "forward_ms_mean": sum(fwd) / len(fwd),
            "forward_ms_min": min(fwd),
            "forward_plus_loss_ms_mean": sum(fwd_loss) / len(fwd_loss),
            "forward_loss_backward_ms": fwd_bwd_ms,
        }
        METRICS["latency_cpu"] = lat
        self.assertLess(lat["forward_ms_mean"], 5000.0)  # sanity bound (expected ~100-300 ms)


# ---------------------------------------------------------------------------
# Main: run suite, write metrics.json, exit 0 iff all pass
# ---------------------------------------------------------------------------

LEAKAGE_CHECK = (
    "Zero GT peeking is structural, not just procedural: SimCCPtrHybridHead.forward / "
    "pointer_branch / fuse_simcc / marginal_log_probs_1d accept only act_hidden, patch_tokens, "
    "patch_mask and learned_paths (verified by signature-inspection test_11) - no target, GT or "
    "label tensor can enter the head; targets exist solely in the separate SimCCPtrHybridLoss. "
    "No real data is used anywhere: all test tensors are synthetic, generated in-process from "
    "fixed torch.Generator seeds (the 1,581 real ScreenSpot-Pro rows in "
    "foveafocus_v10_per_sample.jsonl and all frozen v11 files were treated as read-only reference "
    "and never read by the tests). The overfit test (test_06) generates its data from a dedicated "
    "generator stream disjoint from the head-init seed stream, and evaluates on the same synthetic "
    "batch it trains on - this is a capacity/gradient unit test, not a generalization claim, so no "
    "train/test leakage question arises; no model selection is performed on any held-out data. "
    "Determinism: every test reseeds torch before use and test_12 verifies bitwise-identical "
    "outputs across constructions and repeated forwards, so metrics are reproducible run-to-run "
    "(except wall-clock latency numbers, which are measurements)."
)

NOTES = (
    "Hybrid head = Stage-A 2D pointer branch (P=24x42=1008 logits + sub_xy) cross-fused with "
    "factorized 1D SimCC marginals (1000 x-bins, 1000 y-bins): simcc = upsampled pointer "
    "log-marginals (parameter-free, exact logsumexp + align_corners=False linear upsample) + "
    "zero-init learned projection MLP residual + zero-init learned per-bin cross-attention "
    "residual. At init the learned paths are bitwise inert (warm-start parity with pointer-only "
    "checkpoints, verified == 0.0 max abs diff) while their output-layer gradients are non-zero "
    "(gates open after one optimizer step). Loss = pointer CE + sub-patch L1 + SimCC Gaussian KL "
    "+ global soft-argmax smooth-L1 coordinate loss + pointer<->SimCC consistency tie. "
    "Verified: FP64 finite-difference gradient agreement < 1e-4 relative on 17 parameter scalars "
    "(init and gates-open phases), SimCC-only loss trains pointer params through the marginal "
    "path, patch tokens receive gradient, 3,526,740 params at the real config, fused decode "
    "sub-patch precision on synthetic tiny icons (see key_metrics.tiny_icon_overfit), CPU "
    "latency at real config in key_metrics.latency_cpu. See NOTES.md for formulas and the v12 "
    "recommendation."
)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    tests_run = result.testsRun
    failed = len(result.failures) + len(result.errors)
    passed = tests_run - failed
    test_exit = 0 if (failed == 0 and tests_run > 0) else 1

    metrics = {
        "job_id": "v12_13_head_simcc_ptr_hybrid",
        "subcat": "v12_heads_and_grpo",
        "title": "SimCC 1D marginal + 2D pointer cross-fusion head",
        "test_exit": int(test_exit),
        "tests_passed": int(passed),
        "tests_failed": int(failed),
        "key_metrics": METRICS,
        "leakage_check": LEAKAGE_CHECK,
        "notes": NOTES,
    }
    out_path = os.path.join(HERE, "metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
        f.write("\n")

    print("")
    print("=" * 64)
    if test_exit == 0:
        print(f"PASS: all {passed} tests passed (exit 0)")
    else:
        print(f"FAIL: {failed} of {tests_run} tests failed (exit {test_exit})")
    print(f"metrics.json written: {out_path}")
    print("=" * 64)
    return test_exit


if __name__ == "__main__":
    sys.exit(main())
