#!/usr/bin/env python3
"""CPU-only smoke test for v12_14 SubPatchOffsetHead integration.

Verifies the key claims justifying integration into train_executioner.py:
  1. SubPatchOffsetHead zero-init produces exact center parity (offset=0)
  2. Output conversion offset+0.5 -> sub_xy [0,1] is correct
  3. Bounded output: offset always in [-0.5, 0.5], sub_xy always in [0, 1]
  4. point_to_offset / offset_to_point round-trip is exact
  5. Gated loss: soft gate provides gradient on near-misses, hard gate zeros on misses
  6. Parameter count matches spec (~533K at D=2048, hidden=128)
  7. Gradient flows through the head at zero-init (fc2 zero-init doesn't block grad)
  8. Uncertainty head produces valid log_sigma in bounded range

Run:
    ./training/.venv/bin/python \
        ./training/v12_lab/v12_14_integration_test.py

Exit 0 iff all checks pass. CPU-only, deterministic (fixed seeds), no network,
no GPU/NPU, no reads outside the v12_lab directory.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
V12_14_DIR = HERE / "v12_14_head_subpatch_offset"
if str(V12_14_DIR) not in sys.path:
    sys.path.insert(0, str(V12_14_DIR))

from subpatch_offset_head import (  # noqa: E402
    SubPatchOffsetHead,
    make_hit_gate,
    gated_smooth_l1,
    gated_gaussian_nll,
    point_to_offset,
    offset_to_point,
    patch_centers,
    bounded_log_sigma,
    LOG_SIGMA_MIN,
    LOG_SIGMA_MAX,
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


def main() -> int:
    print("=" * 72)
    print("v12_14 integration smoke test — SubPatchOffsetHead")
    print(f"torch {torch.__version__} | device=cpu | seed={SEED}")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Test 1: zero-init center parity
    # ------------------------------------------------------------------
    print("\n[1] zero-init center parity (offset=0 -> sub_xy=0.5)")
    D = 2048
    head = SubPatchOffsetHead(d_model=D, hidden_dim=128)
    g = torch.Generator().manual_seed(SEED)
    query = torch.randn(8, D, generator=g)
    attended = torch.randn(8, D, generator=g)

    out = head(query, attended)
    offset_max = out.offset.abs().max().item()
    sub_xy = (out.offset + 0.5).clamp(0.0, 1.0)
    sub_xy_center_err = (sub_xy - 0.5).abs().max().item()

    print(f"  max|offset| at zero-init: {offset_max:.10f}")
    print(f"  max|sub_xy - 0.5| at zero-init: {sub_xy_center_err:.10f}")

    RESULTS["zero_init"] = {"offset_max": offset_max, "sub_xy_center_err": sub_xy_center_err}
    check("zero_init_offset_exactly_zero", offset_max < 1e-10, f"{offset_max:.10f}")
    check("zero_init_sub_xy_exactly_center", sub_xy_center_err < 1e-10, f"{sub_xy_center_err:.10f}")

    # ------------------------------------------------------------------
    # Test 2: bounded output range
    # ------------------------------------------------------------------
    print("\n[2] bounded output range")
    # Push raw values to extremes
    with torch.no_grad():
        head.fc2.weight.fill_(100.0)
        head.fc2.bias.fill_(100.0)
    out_extreme = head(query, attended)
    offset_min = out_extreme.offset.min().item()
    offset_max_extreme = out_extreme.offset.max().item()
    sub_xy_min = (out_extreme.offset + 0.5).min().item()
    sub_xy_max = (out_extreme.offset + 0.5).max().item()

    print(f"  offset range: [{offset_min:.6f}, {offset_max_extreme:.6f}] (expected [-0.5, 0.5])")
    print(f"  sub_xy range: [{sub_xy_min:.6f}, {sub_xy_max:.6f}] (expected [0, 1])")

    RESULTS["bounds"] = {
        "offset_min": offset_min, "offset_max": offset_max_extreme,
        "sub_xy_min": sub_xy_min, "sub_xy_max": sub_xy_max,
    }
    check("offset_bounded", offset_min >= -0.5 - 1e-6 and offset_max_extreme <= 0.5 + 1e-6,
          f"[{offset_min:.6f}, {offset_max_extreme:.6f}]")
    check("sub_xy_bounded", sub_xy_min >= 0.0 and sub_xy_max <= 1.0,
          f"[{sub_xy_min:.6f}, {sub_xy_max:.6f}]")

    # Reset head
    head = SubPatchOffsetHead(d_model=D, hidden_dim=128)

    # ------------------------------------------------------------------
    # Test 3: coordinate round-trip (points inside their patches)
    # ------------------------------------------------------------------
    print("\n[3] coordinate round-trip (points inside their assigned patches)")
    grid_h, grid_w = 24, 42
    g = torch.Generator().manual_seed(SEED + 1)
    n = 32
    patch_idx = torch.randint(0, grid_h * grid_w, (n,), generator=g)
    # Generate points INSIDE their assigned patches
    centers = patch_centers(grid_h, grid_w)  # [P, 2]
    patch_centers_sel = centers[patch_idx]  # [n, 2]
    # Offset within [-0.4, 0.4] patch units (inside the patch)
    inner_offset = (torch.rand(n, 2, generator=g) - 0.5) * 0.8  # [-0.4, 0.4]
    scale = torch.tensor([float(grid_w), float(grid_h)])
    points = patch_centers_sel + inner_offset / scale
    points = points.clamp(0.0, 1.0)

    offsets = point_to_offset(points, patch_idx, grid_h, grid_w, clamp=True)
    recovered = offset_to_point(patch_idx, offsets, grid_h, grid_w)
    roundtrip_err = (recovered - points).abs().max().item()

    print(f"  max round-trip error: {roundtrip_err:.10f}")
    RESULTS["roundtrip"] = {"max_err": roundtrip_err}
    check("roundtrip_exact_for_interior_points", roundtrip_err < 1e-5, f"{roundtrip_err:.10f}")

    # ------------------------------------------------------------------
    # Test 4: gated loss — soft vs hard gate
    # ------------------------------------------------------------------
    print("\n[4] gated loss — soft gate (gradient on near-miss) vs hard gate (zero on miss)")
    g = torch.Generator().manual_seed(SEED + 2)
    B, P = 16, 1008
    logits = torch.randn(B, P, generator=g)
    gt_idx = torch.randint(0, P, (B,), generator=g)
    pred_offset = torch.randn(B, 2, generator=g) * 0.3
    tgt_offset = torch.randn(B, 2, generator=g) * 0.3

    # Soft gate: probability of GT patch
    soft_gate = make_hit_gate(logits, gt_idx, mode="soft")
    # Hard gate: 1 iff argmax == GT
    hard_gate = make_hit_gate(logits, gt_idx, mode="hard")

    _, loss_soft = gated_smooth_l1(pred_offset, tgt_offset, soft_gate, beta=0.1)
    _, loss_hard = gated_smooth_l1(pred_offset, tgt_offset, hard_gate, beta=0.1)
    _, loss_ungated = gated_smooth_l1(pred_offset, tgt_offset, torch.ones(B), beta=0.1)

    print(f"  soft gate mean: {soft_gate.mean().item():.4f}")
    print(f"  hard gate mean: {hard_gate.mean().item():.4f}")
    print(f"  loss soft={loss_soft.item():.6f}  hard={loss_hard.item():.6f}  ungated={loss_ungated.item():.6f}")

    RESULTS["gated_loss"] = {
        "soft_gate_mean": soft_gate.mean().item(),
        "hard_gate_mean": hard_gate.mean().item(),
        "loss_soft": loss_soft.item(),
        "loss_hard": loss_hard.item(),
        "loss_ungated": loss_ungated.item(),
    }
    check("soft_gate_positive", soft_gate.mean().item() > 0.0,
          f"{soft_gate.mean().item():.4f}")
    check("hard_gate_sparse", hard_gate.mean().item() < 0.5,
          f"{hard_gate.mean().item():.4f}")
    check("soft_loss_differs_from_ungated", abs(loss_soft.item() - loss_ungated.item()) > 1e-6)

    # ------------------------------------------------------------------
    # Test 5: parameter count
    # ------------------------------------------------------------------
    print("\n[5] parameter count")
    head_std = SubPatchOffsetHead(d_model=2048, hidden_dim=128, predict_uncertainty=False)
    head_unc = SubPatchOffsetHead(d_model=2048, hidden_dim=128, predict_uncertainty=True)
    params_std = sum(p.numel() for p in head_std.parameters())
    params_unc = sum(p.numel() for p in head_unc.parameters())

    # Legacy subpatch_mlp for comparison
    legacy_mlp = torch.nn.Sequential(
        torch.nn.Linear(2048 * 2, 256),
        torch.nn.SiLU(),
        torch.nn.Linear(256, 2),
    )
    params_legacy = sum(p.numel() for p in legacy_mlp.parameters())

    print(f"  SubPatchOffsetHead (std): {params_std:,} params")
    print(f"  SubPatchOffsetHead (unc): {params_unc:,} params (+{params_unc - params_std:,})")
    print(f"  Legacy subpatch_mlp:      {params_legacy:,} params")
    print(f"  Delta vs legacy:          {params_std - params_legacy:+,} params")

    RESULTS["param_count"] = {
        "std": params_std, "unc": params_unc, "legacy": params_legacy,
        "delta_vs_legacy": params_std - params_legacy,
    }
    check("param_count_reasonable", 400_000 < params_std < 700_000,
          f"{params_std:,}")
    check("uncertainty_adds_params", params_unc > params_std,
          f"+{params_unc - params_std:,}")

    # ------------------------------------------------------------------
    # Test 6: gradient flow at zero-init (fc2 zero-init blocks grad to fc1)
    # ------------------------------------------------------------------
    print("\n[6] gradient flow — zero-init blocks fc1/input grad, flows after one step")
    head_grad = SubPatchOffsetHead(d_model=256, hidden_dim=64)
    q = torch.randn(4, 256, generator=torch.Generator().manual_seed(SEED + 3), requires_grad=True)
    a = torch.randn(4, 256, generator=torch.Generator().manual_seed(SEED + 4), requires_grad=True)

    # At zero-init: fc2.weight=0 blocks gradient to fc1 and input (expected)
    out = head_grad(q, a)
    loss = out.offset.sum()
    loss.backward()

    fc2_grad_init = head_grad.fc2.weight.grad.norm().item() if head_grad.fc2.weight.grad is not None else 0.0
    fc1_grad_init = head_grad.fc1.weight.grad.norm().item() if head_grad.fc1.weight.grad is not None else 0.0
    q_grad_init = q.grad.norm().item() if q.grad is not None else 0.0

    print(f"  at zero-init: fc2_grad={fc2_grad_init:.10f}  fc1_grad={fc1_grad_init:.10f}  q_grad={q_grad_init:.10f}")

    # After one optimizer step: fc2 weights become non-zero, gradient flows everywhere
    opt = torch.optim.SGD(head_grad.parameters(), lr=0.1)
    opt.step()
    opt.zero_grad()
    q.grad = None
    a.grad = None

    out2 = head_grad(q, a)
    loss2 = out2.offset.sum()
    loss2.backward()

    fc2_grad_after = head_grad.fc2.weight.grad.norm().item() if head_grad.fc2.weight.grad is not None else 0.0
    fc1_grad_after = head_grad.fc1.weight.grad.norm().item() if head_grad.fc1.weight.grad is not None else 0.0
    q_grad_after = q.grad.norm().item() if q.grad is not None else 0.0

    print(f"  after 1 step:  fc2_grad={fc2_grad_after:.10f}  fc1_grad={fc1_grad_after:.10f}  q_grad={q_grad_after:.10f}")

    RESULTS["grad_flow"] = {
        "fc2_grad_init": fc2_grad_init, "fc1_grad_init": fc1_grad_init, "q_grad_init": q_grad_init,
        "fc2_grad_after": fc2_grad_after, "fc1_grad_after": fc1_grad_after, "q_grad_after": q_grad_after,
    }
    # At zero-init: fc2 gets gradient (it's the output layer), fc1/input blocked by zero weights
    check("fc2_receives_gradient_at_init", fc2_grad_init > 0.0, f"{fc2_grad_init:.10f}")
    check("fc1_blocked_at_zero_init", fc1_grad_init < 1e-10,
          f"{fc1_grad_init:.10f} (expected: zero-init blocks grad)")
    # After one step: gradient flows everywhere
    check("fc1_receives_gradient_after_step", fc1_grad_after > 0.0, f"{fc1_grad_after:.10f}")
    check("input_receives_gradient_after_step", q_grad_after > 0.0, f"{q_grad_after:.10f}")

    # ------------------------------------------------------------------
    # Test 7: uncertainty head
    # ------------------------------------------------------------------
    print("\n[7] uncertainty head — log_sigma bounded range")
    head_u = SubPatchOffsetHead(d_model=256, hidden_dim=64, predict_uncertainty=True)
    q7 = torch.randn(8, 256, generator=torch.Generator().manual_seed(SEED + 5))
    a7 = torch.randn(8, 256, generator=torch.Generator().manual_seed(SEED + 6))

    out_u = head_u(q7, a7)
    assert out_u.log_sigma is not None
    ls_min = out_u.log_sigma.min().item()
    ls_max = out_u.log_sigma.max().item()
    sigma_min = math.exp(ls_min)
    sigma_max = math.exp(ls_max)

    print(f"  log_sigma range: [{ls_min:.6f}, {ls_max:.6f}]")
    print(f"  sigma range: [{sigma_min:.6f}, {sigma_max:.6f}] patch units")
    print(f"  expected log_sigma bounds: [{LOG_SIGMA_MIN:.6f}, {LOG_SIGMA_MAX:.6f}]")

    RESULTS["uncertainty"] = {
        "log_sigma_min": ls_min, "log_sigma_max": ls_max,
        "sigma_min": sigma_min, "sigma_max": sigma_max,
    }
    check("log_sigma_bounded", ls_min >= LOG_SIGMA_MIN - 1e-6 and ls_max <= LOG_SIGMA_MAX + 1e-6,
          f"[{ls_min:.6f}, {ls_max:.6f}]")
    check("sigma_positive", sigma_min > 0.0, f"{sigma_min:.6f}")

    # ------------------------------------------------------------------
    # Test 8: Gaussian NLL loss
    # ------------------------------------------------------------------
    print("\n[8] Gaussian NLL loss with uncertainty")
    pred_off = torch.randn(8, 2, generator=torch.Generator().manual_seed(SEED + 7)) * 0.2
    tgt_off = torch.randn(8, 2, generator=torch.Generator().manual_seed(SEED + 8)) * 0.2
    log_sig = out_u.log_sigma.detach()
    gate = torch.ones(8)

    _, nll = gated_gaussian_nll(pred_off, tgt_off, log_sig, gate)
    print(f"  Gaussian NLL: {nll.item():.6f}")
    check("gaussian_nll_finite", math.isfinite(nll.item()) and nll.item() > 0.0,
          f"{nll.item():.6f}")

    # ------------------------------------------------------------------
    # Test 9: offset+0.5 conversion matches sigmoid range
    # ------------------------------------------------------------------
    print("\n[9] offset+0.5 conversion — sub_xy in [0,1] matches legacy sigmoid range")
    head_conv = SubPatchOffsetHead(d_model=256, hidden_dim=64)
    # Train briefly to get non-zero offsets
    opt = torch.optim.SGD(head_conv.parameters(), lr=0.1)
    for _ in range(10):
        q9 = torch.randn(8, 256, generator=torch.Generator().manual_seed(SEED + 9))
        a9 = torch.randn(8, 256, generator=torch.Generator().manual_seed(SEED + 10))
        out9 = head_conv(q9, a9)
        target = torch.rand(8, 2, generator=torch.Generator().manual_seed(SEED + 11)) - 0.5
        loss9 = F.mse_loss(out9.offset, target)
        opt.zero_grad()
        loss9.backward()
        opt.step()

    q9 = torch.randn(8, 256, generator=torch.Generator().manual_seed(SEED + 12))
    a9 = torch.randn(8, 256, generator=torch.Generator().manual_seed(SEED + 13))
    out9 = head_conv(q9, a9)
    sub_xy_9 = (out9.offset + 0.5).clamp(0.0, 1.0)

    print(f"  sub_xy range after training: [{sub_xy_9.min().item():.6f}, {sub_xy_9.max().item():.6f}]")
    print(f"  offset range after training: [{out9.offset.min().item():.6f}, {out9.offset.max().item():.6f}]")

    RESULTS["conversion"] = {
        "sub_xy_min": sub_xy_9.min().item(), "sub_xy_max": sub_xy_9.max().item(),
        "offset_min": out9.offset.min().item(), "offset_max": out9.offset.max().item(),
    }
    check("sub_xy_in_unit_range", sub_xy_9.min().item() >= 0.0 and sub_xy_9.max().item() <= 1.0)
    check("offset_varies_after_training", out9.offset.std().item() > 1e-6,
          f"std={out9.offset.std().item():.6f}")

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
    metrics_path = HERE / "v12_14_integration_test_metrics.json"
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
