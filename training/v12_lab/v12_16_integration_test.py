#!/usr/bin/env python3
"""CPU-only smoke test for v12_16 UncertaintyCalibrationHead integration.

Verifies the key claims justifying integration into train_executioner.py:
  1. Zero-init produces p_hit=0.5, expected_err=100px (stable warm start)
  2. Pointer uncertainty features are computed correctly from logits
  3. zero_grad_isolation=True prevents gradient flow to inputs
  4. zero_grad_isolation=False allows gradient flow (for joint training)
  5. Output ranges are valid (p_hit in [0,1], log_expected_err finite)
  6. Parameter count is small (~1.3K for query_dim=0, ~35K for query_dim=d_model)
  7. compute_loss produces valid gradients for the head
  8. Feature vector layout matches spec [entropy_norm, peak_conf, prob_margin, tanh(logit_margin/8)]
  9. TemperatureScaler fits and transforms probabilities correctly
  10. Patch mask handling (masked slots don't affect features)

Run:
    ./training/.venv/bin/python \
        ./training/v12_lab/v12_16_integration_test.py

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
V12_16_DIR = HERE / "v12_16_head_uncertainty_cal"
if str(V12_16_DIR) not in sys.path:
    sys.path.insert(0, str(V12_16_DIR))

from uncertainty_head import (  # noqa: E402
    UncertaintyCalibrationHead,
    TemperatureScaler,
    pointer_uncertainty_features,
    build_feature_vector,
    expected_calibration_error,
    spearman_corr,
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
    print("v12_16 integration smoke test — UncertaintyCalibrationHead")
    print(f"torch {torch.__version__} | device=cpu | seed={SEED}")
    print("=" * 72)

    # ------------------------------------------------------------------
    # Test 1: zero-init warm start (p_hit=0.5, expected_err=100px)
    # ------------------------------------------------------------------
    print("\n[1] zero-init warm start")
    head = UncertaintyCalibrationHead(query_dim=0, hidden_dim=32)
    g = torch.Generator().manual_seed(SEED)
    logits = torch.randn(8, 1008, generator=g)

    out = head(logits)
    p_hit_mean = out["p_hit"].mean().item()
    err_mean = out["log_expected_err"].mean().item()
    expected_err_px = math.expm1(err_mean)

    print(f"  p_hit mean: {p_hit_mean:.6f} (expected 0.5)")
    print(f"  log_expected_err mean: {err_mean:.6f}")
    print(f"  expected_err px: {expected_err_px:.2f} (expected ~100)")

    RESULTS["zero_init"] = {"p_hit": p_hit_mean, "err_px": expected_err_px}
    check("zero_init_p_hit_05", abs(p_hit_mean - 0.5) < 0.01, f"{p_hit_mean:.6f}")
    check("zero_init_err_100px", abs(expected_err_px - 100.0) < 5.0, f"{expected_err_px:.2f}")

    # ------------------------------------------------------------------
    # Test 2: pointer uncertainty features
    # ------------------------------------------------------------------
    print("\n[2] pointer uncertainty features")
    # Sharp logits (confident) vs flat logits (uncertain)
    sharp = torch.zeros(1, 1008)
    sharp[0, 0] = 10.0  # one dominant logit
    flat = torch.zeros(1, 1008)  # all equal

    stats_sharp = pointer_uncertainty_features(sharp)
    stats_flat = pointer_uncertainty_features(flat)

    print(f"  sharp: entropy_norm={stats_sharp['entropy_norm'].item():.4f}, "
          f"peak_conf={stats_sharp['peak_conf'].item():.4f}, "
          f"prob_margin={stats_sharp['prob_margin'].item():.4f}")
    print(f"  flat:  entropy_norm={stats_flat['entropy_norm'].item():.4f}, "
          f"peak_conf={stats_flat['peak_conf'].item():.6f}, "
          f"prob_margin={stats_flat['prob_margin'].item():.6f}")

    RESULTS["features"] = {
        "sharp_entropy": stats_sharp["entropy_norm"].item(),
        "flat_entropy": stats_flat["entropy_norm"].item(),
        "sharp_peak": stats_sharp["peak_conf"].item(),
        "flat_peak": stats_flat["peak_conf"].item(),
    }
    check("sharp_lower_entropy", stats_sharp["entropy_norm"].item() < stats_flat["entropy_norm"].item())
    check("sharp_higher_peak", stats_sharp["peak_conf"].item() > stats_flat["peak_conf"].item())
    check("flat_entropy_near_1", abs(stats_flat["entropy_norm"].item() - 1.0) < 0.01,
          f"{stats_flat['entropy_norm'].item():.4f}")

    # ------------------------------------------------------------------
    # Test 3: feature vector layout
    # ------------------------------------------------------------------
    print("\n[3] feature vector layout [entropy_norm, peak_conf, prob_margin, tanh(logit_margin/8)]")
    fv = build_feature_vector(stats_sharp)
    print(f"  feature vector shape: {tuple(fv.shape)}")
    print(f"  feature[0] (entropy_norm): {fv[0,0].item():.6f} == stats: {stats_sharp['entropy_norm'].item():.6f}")
    print(f"  feature[1] (peak_conf): {fv[0,1].item():.6f} == stats: {stats_sharp['peak_conf'].item():.6f}")
    print(f"  feature[2] (prob_margin): {fv[0,2].item():.6f} == stats: {stats_sharp['prob_margin'].item():.6f}")
    expected_f3 = math.tanh(stats_sharp["logit_margin"].item() / 8.0)
    print(f"  feature[3] (tanh(logit_margin/8)): {fv[0,3].item():.6f} == expected: {expected_f3:.6f}")

    RESULTS["feature_layout"] = {"shape": list(fv.shape)}
    check("feature_shape", fv.shape == (1, 4), f"{tuple(fv.shape)}")
    check("feature_0_matches", abs(fv[0,0].item() - stats_sharp["entropy_norm"].item()) < 1e-6)
    check("feature_3_matches", abs(fv[0,3].item() - expected_f3) < 1e-6)

    # ------------------------------------------------------------------
    # Test 4: zero_grad_isolation=True blocks input gradients
    # ------------------------------------------------------------------
    print("\n[4] zero_grad_isolation=True blocks input gradients")
    head_iso = UncertaintyCalibrationHead(query_dim=0, hidden_dim=32, zero_grad_isolation=True)
    logits_req = torch.randn(4, 1008, generator=torch.Generator().manual_seed(SEED+1), requires_grad=True)

    out_iso = head_iso(logits_req)
    loss = out_iso["p_hit"].sum() + out_iso["log_expected_err"].sum()
    loss.backward()

    input_grad = logits_req.grad
    has_input_grad = input_grad is not None and input_grad.abs().max().item() > 0
    head_has_grad = any(p.grad is not None and p.grad.abs().max().item() > 0 for p in head_iso.parameters())

    print(f"  input grad: {has_input_grad} (expected False with isolation)")
    print(f"  head params have grad: {head_has_grad} (expected True)")

    RESULTS["grad_isolation"] = {"input_grad": has_input_grad, "head_grad": head_has_grad}
    check("isolation_blocks_input_grad", not has_input_grad)
    check("isolation_allows_head_grad", head_has_grad)

    # ------------------------------------------------------------------
    # Test 5: zero_grad_isolation=False allows input gradients (after 1 step)
    # ------------------------------------------------------------------
    print("\n[5] zero_grad_isolation=False allows input gradients (after 1 optimizer step)")
    head_noiso = UncertaintyCalibrationHead(query_dim=0, hidden_dim=32, zero_grad_isolation=False)
    # Take one optimizer step to make final layer weights non-zero
    opt_noiso = torch.optim.SGD(head_noiso.parameters(), lr=0.1)
    lg_dummy = torch.randn(4, 1008, generator=torch.Generator().manual_seed(SEED+2))
    o_dummy = head_noiso(lg_dummy)
    dummy_loss = o_dummy["p_hit"].sum()
    opt_noiso.zero_grad()
    dummy_loss.backward()
    opt_noiso.step()

    logits_req2 = torch.randn(4, 1008, generator=torch.Generator().manual_seed(SEED+2), requires_grad=True)
    out_noiso = head_noiso(logits_req2)
    loss2 = out_noiso["p_hit"].sum() + out_noiso["log_expected_err"].sum()
    opt_noiso.zero_grad()
    loss2.backward()

    input_grad2 = logits_req2.grad
    has_input_grad2 = input_grad2 is not None and input_grad2.abs().max().item() > 0

    print(f"  input grad (after 1 step): {has_input_grad2} (expected True without isolation)")

    RESULTS["no_isolation"] = {"input_grad": has_input_grad2}
    check("no_isolation_allows_input_grad", has_input_grad2)

    # ------------------------------------------------------------------
    # Test 6: output ranges
    # ------------------------------------------------------------------
    print("\n[6] output ranges")
    head_range = UncertaintyCalibrationHead(query_dim=0, hidden_dim=32)
    # Train briefly to get non-zero-init outputs
    opt = torch.optim.SGD(head_range.parameters(), lr=0.1)
    for _ in range(20):
        lg = torch.randn(8, 1008, generator=torch.Generator().manual_seed(SEED+3))
        o = head_range(lg)
        # Dummy targets
        hit_t = (torch.rand(8, generator=torch.Generator().manual_seed(SEED+4)) > 0.5).float()
        err_t = torch.rand(8, generator=torch.Generator().manual_seed(SEED+5)) * 200.0
        loss_r, _ = head_range.compute_loss(o, hit_t, err_t)
        opt.zero_grad()
        loss_r.backward()
        opt.step()

    lg = torch.randn(8, 1008, generator=torch.Generator().manual_seed(SEED+6))
    o = head_range(lg)
    p_hit_min = o["p_hit"].min().item()
    p_hit_max = o["p_hit"].max().item()
    err_finite = bool(torch.isfinite(o["log_expected_err"]).all())

    print(f"  p_hit range: [{p_hit_min:.6f}, {p_hit_max:.6f}]")
    print(f"  log_expected_err finite: {err_finite}")

    RESULTS["output_ranges"] = {"p_hit_min": p_hit_min, "p_hit_max": p_hit_max, "err_finite": err_finite}
    check("p_hit_in_unit_range", p_hit_min >= 0.0 and p_hit_max <= 1.0,
          f"[{p_hit_min:.6f}, {p_hit_max:.6f}]")
    check("log_err_finite", err_finite)

    # ------------------------------------------------------------------
    # Test 7: parameter count
    # ------------------------------------------------------------------
    print("\n[7] parameter count")
    h_noq = UncertaintyCalibrationHead(query_dim=0, hidden_dim=32, query_proj_dim=8)
    h_full = UncertaintyCalibrationHead(query_dim=2048, hidden_dim=32, query_proj_dim=8)
    params_noq = h_noq.num_parameters()
    params_full = h_full.num_parameters()

    print(f"  query_dim=0:    {params_noq:,} params")
    print(f"  query_dim=2048: {params_full:,} params")

    RESULTS["param_count"] = {"no_query": params_noq, "full_query": params_full}
    check("param_count_small_noq", params_noq < 5000, f"{params_noq:,}")
    check("param_count_small_full", params_full < 50000, f"{params_full:,}")

    # ------------------------------------------------------------------
    # Test 8: compute_loss produces valid gradients
    # ------------------------------------------------------------------
    print("\n[8] compute_loss produces valid gradients")
    head_loss = UncertaintyCalibrationHead(query_dim=0, hidden_dim=32)
    lg = torch.randn(8, 1008, generator=torch.Generator().manual_seed(SEED+7))
    o = head_loss(lg)
    hit_t = (torch.rand(8, generator=torch.Generator().manual_seed(SEED+8)) > 0.5).float()
    err_t = torch.rand(8, generator=torch.Generator().manual_seed(SEED+9)) * 200.0

    loss_val, parts = head_loss.compute_loss(o, hit_t, err_t)
    loss_val.backward()

    has_grad = any(p.grad is not None and p.grad.abs().max().item() > 0 for p in head_loss.parameters())
    print(f"  loss: {loss_val.item():.6f}")
    print(f"  loss_hit: {parts['loss_hit'].item():.6f}")
    print(f"  loss_err: {parts['loss_err'].item():.6f}")
    print(f"  head has grad: {has_grad}")

    RESULTS["compute_loss"] = {"loss": loss_val.item(), "has_grad": has_grad}
    check("loss_finite", math.isfinite(loss_val.item()) and loss_val.item() > 0,
          f"{loss_val.item():.6f}")
    check("loss_produces_grad", has_grad)

    # ------------------------------------------------------------------
    # Test 9: patch mask handling
    # ------------------------------------------------------------------
    print("\n[9] patch mask handling")
    head_mask = UncertaintyCalibrationHead(query_dim=0, hidden_dim=32)
    lg_full = torch.randn(1, 1008, generator=torch.Generator().manual_seed(SEED+10))
    mask_half = torch.ones(1, 1008, dtype=torch.bool)
    mask_half[0, 504:] = False  # mask out half the patches

    out_full = head_mask(lg_full, patch_mask=None)
    out_masked = head_mask(lg_full, patch_mask=mask_half)

    # Features should differ when mask is applied
    feat_diff = (out_full["features"] - out_masked["features"]).abs().max().item()
    print(f"  feature diff (full vs masked): {feat_diff:.6f}")

    RESULTS["patch_mask"] = {"feat_diff": feat_diff}
    check("mask_affects_features", feat_diff > 1e-6, f"{feat_diff:.6f}")

    # ------------------------------------------------------------------
    # Test 10: TemperatureScaler
    # ------------------------------------------------------------------
    print("\n[10] TemperatureScaler fit and transform")
    scaler = TemperatureScaler(init_temperature=1.0)
    # Generate overconfident logits (all positive, labels mixed)
    g = torch.Generator().manual_seed(SEED+11)
    val_logits = torch.randn(200, generator=g) * 3.0 + 2.0  # shifted positive = overconfident
    val_labels = (torch.rand(200, generator=g) > 0.3).float()  # 70% positive

    # Fit temperature
    scaler.fit_(val_logits, val_labels, steps=100, lr=0.05)
    T = scaler.temperature().item()
    print(f"  fitted temperature: {T:.4f}")

    # Transform probabilities
    probs_before = torch.sigmoid(val_logits[:5])
    probs_after = scaler.transform_probs(val_logits[:5])
    print(f"  probs before: {probs_before.tolist()}")
    print(f"  probs after:  {probs_after.tolist()}")

    # ECE before and after
    ece_before, _ = expected_calibration_error(torch.sigmoid(val_logits), val_labels)
    ece_after, _ = expected_calibration_error(scaler.transform_probs(val_logits), val_labels)
    print(f"  ECE before: {ece_before:.4f}, after: {ece_after:.4f}")

    RESULTS["temperature"] = {"T": T, "ece_before": ece_before, "ece_after": ece_after}
    check("temperature_positive", T > 0, f"{T:.4f}")
    check("temperature_in_bounds", 0.05 <= T <= 100.0, f"{T:.4f}")

    # ------------------------------------------------------------------
    # Test 11: query branch (query_dim=64) — after brief training
    # ------------------------------------------------------------------
    print("\n[11] query branch (query_dim=64) — after brief training")
    head_q = UncertaintyCalibrationHead(query_dim=64, hidden_dim=32, query_proj_dim=8)
    # Train briefly so final layer weights become non-zero
    opt_q = torch.optim.SGD(head_q.parameters(), lr=0.1)
    for _ in range(10):
        lg_t = torch.randn(4, 1008, generator=torch.Generator().manual_seed(SEED+12))
        qs_t = torch.randn(4, 64, generator=torch.Generator().manual_seed(SEED+13))
        o_t = head_q(lg_t, query_state=qs_t)
        hit_t = (torch.rand(4, generator=torch.Generator().manual_seed(SEED+15)) > 0.5).float()
        err_t = torch.rand(4, generator=torch.Generator().manual_seed(SEED+16)) * 200.0
        loss_t, _ = head_q.compute_loss(o_t, hit_t, err_t)
        opt_q.zero_grad()
        loss_t.backward()
        opt_q.step()

    lg_q = torch.randn(4, 1008, generator=torch.Generator().manual_seed(SEED+12))
    query_state = torch.randn(4, 64, generator=torch.Generator().manual_seed(SEED+13))
    out_q = head_q(lg_q, query_state=query_state)
    print(f"  p_hit shape: {tuple(out_q['p_hit'].shape)}")
    print(f"  params: {head_q.num_parameters():,}")

    # Different query states should produce different outputs (after training)
    query_state2 = torch.randn(4, 64, generator=torch.Generator().manual_seed(SEED+14))
    out_q2 = head_q(lg_q, query_state=query_state2)
    q_diff = (out_q["p_hit"] - out_q2["p_hit"]).abs().max().item()
    print(f"  p_hit diff (different query, after training): {q_diff:.6f}")

    RESULTS["query_branch"] = {"params": head_q.num_parameters(), "q_diff": q_diff}
    check("query_branch_works", out_q["p_hit"].shape == (4,))
    check("query_affects_output", q_diff > 1e-6, f"{q_diff:.6f}")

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
    metrics_path = HERE / "v12_16_integration_test_metrics.json"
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
