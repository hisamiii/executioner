#!/usr/bin/env python
"""Deterministic unit + integration tests for ``uncertainty_head.py`` (job v12_16_head_uncertainty_cal).

Run with:
    ./training/.venv/bin/python test_module.py

Contents
--------
Unit tests (synthetic, fast, fixed seeds):
  * pointer uncertainty features (uniform / peaked / masked logits, stats round-trip)
  * ECE against hand-computed values (perfect / worst / bin-edge cases)
  * Brier score and binary NLL against hand-computed values
  * average-rank / Spearman correlation (ties, perfect monotone)
  * head output ranges, zero-init warm start, loss variants, sample-weight normalization
  * zero-gradient isolation (backbone grads blocked vs flowing)
  * temperature scaling recovers a known temperature and reduces ECE
  * monotonic calibration on synthetic data with known ground truth

Integration experiment (real data, strict CV):
  * 5-fold CV on the 1,581 real ScreenSpot-Pro forensics rows; per fold the head
    trains on the train split only, the temperature scaler fits on the val split
    only, and metrics are computed on the held-out test fold only. Out-of-fold
    predictions pool every row exactly once. Results feed ``metrics.json``.

Exit code 0 iff all tests pass. On completion ``metrics.json`` is written next to
this script with the exact required keys.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from uncertainty_head import (  # noqa: E402
    TemperatureScaler,
    UncertaintyCalibrationHead,
    binary_nll,
    brier_score,
    build_feature_vector,
    coverage_risk_curve,
    expected_calibration_error,
    features_from_statistics,
    fit_temperature_scaler,
    pearson_corr,
    pointer_uncertainty_features,
    rankdata_average,
    spearman_corr,
)

HERE = os.path.dirname(os.path.abspath(__file__))
JSONL_PATH = "./training/results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
METRICS_PATH = os.path.join(HERE, "metrics.json")

# Shared experiment results, populated once and reused by tests + metrics writer.
_EXPERIMENT: dict = {}
_SYNTHETIC: dict = {}
_GRADCHECK: dict = {}


def get_experiment_results() -> dict:
    """Run (once) the strict 5-fold CV experiment on the real forensics rows."""
    if "res" not in _EXPERIMENT:
        _EXPERIMENT["res"] = run_real_data_experiment()
    return _EXPERIMENT["res"]


# ---------------------------------------------------------------------------
# Real-data strict-CV experiment
# ---------------------------------------------------------------------------


def _load_real_rows() -> dict:
    """Load JSONL rows into tensors. Inputs use ONLY inference-time signals.

    Inputs (never GT-derived):
      - pointer-output statistics: s1_entropy_norm, s1_peak_conf, s1_peak_margin_r1
      - query state proxy: platform one-hot (screenshot-observable OS metadata)
    Targets (GT, used only in loss / eval):
      - s1_hit_unified (binary hit), s1_err_uni (pixel error)
    GT-derived fields (area_px2, min_dim_px, is_tiny_lt25px, area_bucket, ui_type,
    all hit/err fields) are NEVER used as inputs.
    """
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    n = len(rows)
    ent = torch.tensor([float(r["s1_entropy_norm"]) for r in rows])
    conf = torch.tensor([float(r["s1_peak_conf"]) for r in rows])
    marg = torch.tensor([float(r["s1_peak_margin_r1"]) for r in rows])
    feats = features_from_statistics(ent, conf, marg)  # [n, 4]
    platforms = sorted({str(r["platform"]) for r in rows})
    plat_index = torch.tensor([platforms.index(str(r["platform"])) for r in rows])
    query = torch.nn.functional.one_hot(plat_index, num_classes=len(platforms)).float()
    hit = torch.tensor([1.0 if bool(r["s1_hit_unified"]) else 0.0 for r in rows])
    err = torch.tensor([float(r["s1_err_uni"]) for r in rows])
    peak_conf_raw = conf.clone()
    return {
        "n": n,
        "feats": feats,
        "query": query,
        "hit": hit,
        "err": err,
        "peak_conf_raw": peak_conf_raw,
        "platforms": platforms,
    }


def _train_head(
    feats: torch.Tensor,
    query: torch.Tensor,
    hit: torch.Tensor,
    err: torch.Tensor,
    train_idx: torch.Tensor,
    *,
    query_dim: int,
    hidden_dim: int = 32,
    query_proj_dim: int = 8,
    epochs: int = 300,
    lr: float = 0.02,
    w_err: float = 0.5,
    seed: int = 0,
) -> UncertaintyCalibrationHead:
    """Full-batch Adam training of the head on the train split only (deterministic)."""
    torch.manual_seed(seed)
    head = UncertaintyCalibrationHead(
        query_dim=query_dim,
        hidden_dim=hidden_dim,
        query_proj_dim=query_proj_dim,
        zero_grad_isolation=True,
    )
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    x_tr, q_tr = feats[train_idx], query[train_idx]
    y_tr, e_tr = hit[train_idx], err[train_idx]
    for _ in range(int(epochs)):
        opt.zero_grad()
        out = head.forward_features(x_tr, q_tr)
        loss, _ = head.compute_loss(out, y_tr, e_tr, w_err=w_err)
        loss.backward()
        opt.step()
    return head


def run_real_data_experiment(n_folds: int = 5, epochs: int = 300, seed: int = 0) -> dict:
    """Strict K-fold CV on the real ScreenSpot-Pro rows (zero train/test leakage).

    Per fold k: test = fold k; the remaining rows are split 85/15 into
    train/val with a fold-specific deterministic seed. The head trains on train
    only; the temperature scaler fits on val only; all metrics are computed on
    the held-out test fold only. Out-of-fold (OOF) predictions pool every row
    exactly once across folds.
    """
    data = _load_real_rows()
    n = data["n"]
    feats, query, hit, err = data["feats"], data["query"], data["hit"], data["err"]
    query_dim = int(query.shape[1])

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    folds = [perm[i::n_folds] for i in range(n_folds)]

    oof_logit = torch.zeros(n)
    oof_prob = torch.zeros(n)
    oof_log_err = torch.zeros(n)
    fold_metrics = []
    head_for_latency = None

    for k in range(n_folds):
        test_idx = folds[k]
        rest = torch.cat([folds[j] for j in range(n_folds) if j != k])
        g2 = torch.Generator().manual_seed(seed * 1000 + 17 + k)
        perm2 = torch.randperm(int(rest.numel()), generator=g2)
        n_val = int(round(0.15 * int(rest.numel())))
        val_idx = rest[perm2[:n_val]]
        train_idx = rest[perm2[n_val:]]

        head = _train_head(
            feats, query, hit, err, train_idx,
            query_dim=query_dim, epochs=epochs, seed=seed * 100 + k,
        )
        if head_for_latency is None:
            head_for_latency = head

        with torch.no_grad():
            out_val = head.forward_features(feats[val_idx], query[val_idx])
            out_test = head.forward_features(feats[test_idx], query[test_idx])
        scaler = fit_temperature_scaler(out_val["p_hit_logit"], hit[val_idx], steps=300, lr=0.05)
        with torch.no_grad():
            probs_test = scaler.transform_probs(out_test["p_hit_logit"])

        oof_logit[test_idx] = out_test["p_hit_logit"]
        oof_prob[test_idx] = probs_test
        oof_log_err[test_idx] = out_test["log_expected_err"]

        ece_b, _ = expected_calibration_error(out_test["p_hit"], hit[test_idx])
        ece_a, _ = expected_calibration_error(probs_test, hit[test_idx])
        fold_metrics.append(
            {
                "fold": k,
                "n_train": int(train_idx.numel()),
                "n_val": int(val_idx.numel()),
                "n_test": int(test_idx.numel()),
                "ece_before": ece_b,
                "ece_after": ece_a,
                "brier_before": brier_score(out_test["p_hit"], hit[test_idx]),
                "brier_after": brier_score(probs_test, hit[test_idx]),
                "nll_before": binary_nll(out_test["p_hit"], hit[test_idx]),
                "nll_after": binary_nll(probs_test, hit[test_idx]),
                "spearman_phit_hit": spearman_corr(probs_test, hit[test_idx]),
                "spearman_log_err": spearman_corr(
                    out_test["log_expected_err"], torch.log1p(err[test_idx])
                ),
                "temperature": float(scaler.temperature()),
            }
        )

    # Pooled out-of-fold metrics (every row predicted exactly once, by a model
    # that never trained on it and whose temperature never saw it).
    probs_before_oof = torch.sigmoid(oof_logit)
    log_err_true = torch.log1p(err)
    ece_before_pool, _ = expected_calibration_error(probs_before_oof, hit)
    ece_after_pool, _ = expected_calibration_error(oof_prob, hit)
    gate = coverage_risk_curve(oof_prob, hit, thresholds=[0.3, 0.5, 0.7])
    baseline_ece, _ = expected_calibration_error(data["peak_conf_raw"], hit)

    def _mean(key: str) -> float:
        return sum(fm[key] for fm in fold_metrics) / len(fold_metrics)

    def _std(key: str) -> float:
        m = _mean(key)
        return math.sqrt(sum((fm[key] - m) ** 2 for fm in fold_metrics) / len(fold_metrics))

    cv_keys = [
        "ece_before", "ece_after", "brier_before", "brier_after",
        "nll_before", "nll_after", "spearman_phit_hit", "spearman_log_err", "temperature",
    ]

    # Latency estimate (CPU, single thread) for the trained head.
    latency = _measure_latency(head_for_latency, feats, query)

    return {
        "n_rows": n,
        "hit_rate": float(hit.mean()),
        "platforms": data["platforms"],
        "n_folds": n_folds,
        "epochs": epochs,
        "fold_metrics": fold_metrics,
        "cv_mean": {k: _mean(k) for k in cv_keys},
        "cv_std": {k: _std(k) for k in cv_keys},
        "pooled_oof": {
            "ece_before": ece_before_pool,
            "ece_after": ece_after_pool,
            "brier_before": brier_score(probs_before_oof, hit),
            "brier_after": brier_score(oof_prob, hit),
            "nll_before": binary_nll(probs_before_oof, hit),
            "nll_after": binary_nll(oof_prob, hit),
            "spearman_phit_hit": spearman_corr(oof_prob, hit),
            "spearman_log_err": spearman_corr(oof_log_err, log_err_true),
            "err_mae_log": float((oof_log_err - log_err_true).abs().mean()),
            "err_mae_px": float((torch.expm1(oof_log_err).clamp_min(0.0) - err).abs().mean()),
            "baseline_peak_conf_ece": baseline_ece,
            "baseline_peak_conf_brier": brier_score(data["peak_conf_raw"], hit),
        },
        "gate": gate,
        "model": {
            "param_count": int(head_for_latency.num_parameters()),
            "hidden_dim": int(head_for_latency.hidden_dim),
            "query_proj_dim": int(head_for_latency.query_proj_dim),
            "query_dim": query_dim,
            "feature_dim": int(UncertaintyCalibrationHead.NUM_POINTER_FEATURES),
        },
        "latency_est_cpu": latency,
    }


def _measure_latency(head: UncertaintyCalibrationHead, feats: torch.Tensor, query: torch.Tensor) -> dict:
    """Rough single-thread CPU latency estimate (ms per sample) for the head forward."""
    out = {}
    with torch.no_grad():
        for batch, iters in ((1, 400), (64, 100)):
            x = feats[:batch]
            q = query[:batch]
            if x.shape[0] < batch:  # tile if fewer rows than batch
                reps = (batch + x.shape[0] - 1) // x.shape[0]
                x = x.repeat(reps, 1)[:batch]
                q = q.repeat(reps, 1)[:batch]
            for _ in range(30):  # warmup
                head.forward_features(x, q)
            t0 = time.perf_counter()
            for _ in range(iters):
                head.forward_features(x, q)
            dt = time.perf_counter() - t0
            out[f"ms_per_sample_batch{batch}"] = (dt / iters) / batch * 1000.0
    out["note"] = "CPU single-thread estimate of head forward only (excludes backbone)"
    return out


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestPointerFeatures(unittest.TestCase):
    def test_uniform_logits(self) -> None:
        logits = torch.ones(2, 8)
        stats = pointer_uncertainty_features(logits)
        self.assertTrue(torch.allclose(stats["entropy_norm"], torch.ones(2), atol=1e-6))
        self.assertTrue(torch.allclose(stats["peak_conf"], torch.full((2,), 0.125), atol=1e-6))
        self.assertTrue(torch.allclose(stats["prob_margin"], torch.zeros(2), atol=1e-6))
        self.assertTrue(torch.allclose(stats["logit_margin"], torch.zeros(2), atol=1e-6))
        self.assertTrue(torch.allclose(stats["entropy_nats"], torch.full((2,), math.log(8.0)), atol=1e-5))

    def test_peaked_logits(self) -> None:
        logits = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
        stats = pointer_uncertainty_features(logits)
        self.assertLess(float(stats["entropy_norm"][0]), 0.05)
        self.assertGreater(float(stats["peak_conf"][0]), 0.99)
        self.assertGreater(float(stats["prob_margin"][0]), 0.99)
        self.assertGreater(float(stats["logit_margin"][0]), 9.0)

    def test_patch_mask(self) -> None:
        logits = torch.ones(2, 4)
        mask = torch.tensor([[True, True, False, False], [False, False, False, False]])
        stats = pointer_uncertainty_features(logits, patch_mask=mask)
        # Row 0: 2 valid patches -> uniform over 2 -> entropy_norm 1, peak 0.5.
        self.assertAlmostEqual(float(stats["entropy_norm"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(stats["peak_conf"][0]), 0.5, places=6)
        self.assertAlmostEqual(float(stats["prob_margin"][0]), 0.0, places=6)
        # Row 1: all-masked row falls back to all-valid -> uniform over 4.
        self.assertAlmostEqual(float(stats["entropy_norm"][1]), 1.0, places=6)
        self.assertAlmostEqual(float(stats["peak_conf"][1]), 0.25, places=6)

    def test_features_from_statistics_roundtrip(self) -> None:
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(64, 32, generator=g)
        stats = pointer_uncertainty_features(logits)
        fv_direct = build_feature_vector(stats)
        fv_rebuilt = features_from_statistics(
            stats["entropy_norm"], stats["peak_conf"], stats["prob_margin"]
        )
        self.assertTrue(torch.allclose(fv_direct, fv_rebuilt, atol=1e-4))

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            pointer_uncertainty_features(torch.ones(3, 1))  # P < 2
        with self.assertRaises(ValueError):
            pointer_uncertainty_features(torch.ones(2, 3, 4))  # not 2D


class TestECE(unittest.TestCase):
    def test_hand_computed(self) -> None:
        # bins [0,0.5), [0.5,1]: bin0 conf 0.10 acc 0.0; bin1 conf 0.90 acc 1.0
        probs = torch.tensor([0.05, 0.15, 0.85, 0.95])
        labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
        ece, _ = expected_calibration_error(probs, labels, n_bins=2)
        self.assertAlmostEqual(ece, 0.10, places=7)

    def test_perfect_calibration(self) -> None:
        probs = torch.tensor([0.25] * 4 + [0.75] * 4)
        labels = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
        ece, _ = expected_calibration_error(probs, labels, n_bins=2)
        self.assertAlmostEqual(ece, 0.0, places=7)

    def test_worst_calibration(self) -> None:
        probs = torch.tensor([0.01] * 4 + [0.99] * 4)
        labels = torch.tensor([1.0] * 4 + [0.0] * 4)
        ece, _ = expected_calibration_error(probs, labels, n_bins=2)
        self.assertAlmostEqual(ece, 0.99, places=7)

    def test_bin_edges(self) -> None:
        probs = torch.tensor([0.0, 1.0])
        labels = torch.tensor([0.0, 1.0])
        ece, detail = expected_calibration_error(probs, labels, n_bins=4)
        self.assertEqual(detail["bin_count"].tolist(), [1, 0, 0, 1])
        self.assertAlmostEqual(ece, 0.0, places=7)

    def test_empty_bins_skipped(self) -> None:
        # 0.07*15=1.05, 0.10*15=1.5, 0.13*15=1.95 -> all three land in bin 1
        # ([1/15, 2/15)); bins 0 and 2..14 are empty and must be skipped.
        probs = torch.tensor([0.07, 0.10, 0.13])
        labels = torch.tensor([0.0, 1.0, 0.0])
        ece, detail = expected_calibration_error(probs, labels, n_bins=15)
        self.assertEqual(detail["bin_count"].tolist(), [0, 3] + [0] * 13)
        # Single populated bin: conf = 0.10, acc = 1/3 -> ECE = |1/3 - 0.10|.
        self.assertAlmostEqual(ece, abs(1.0 / 3.0 - 0.10), places=6)


class TestBrierNLL(unittest.TestCase):
    def test_brier_hand_computed(self) -> None:
        probs = torch.tensor([0.1, 0.9])
        labels = torch.tensor([0.0, 1.0])
        self.assertAlmostEqual(brier_score(probs, labels), 0.01, places=7)
        self.assertAlmostEqual(brier_score(labels, labels), 0.0, places=7)

    def test_nll_hand_computed(self) -> None:
        probs = torch.tensor([0.5, 0.5])
        labels = torch.tensor([0.0, 1.0])
        self.assertAlmostEqual(binary_nll(probs, labels), math.log(2.0), places=6)


class TestRankCorrelation(unittest.TestCase):
    def test_rankdata_ties(self) -> None:
        ranks = rankdata_average(torch.tensor([10.0, 20.0, 20.0, 30.0]))
        self.assertEqual(ranks.tolist(), [1.0, 2.5, 2.5, 4.0])

    def test_spearman_perfect_monotone(self) -> None:
        x = torch.linspace(0.0, 1.0, 50)
        self.assertAlmostEqual(spearman_corr(x, x ** 3), 1.0, places=6)
        self.assertAlmostEqual(spearman_corr(x, -x), -1.0, places=6)

    def test_spearman_with_noise(self) -> None:
        g = torch.Generator().manual_seed(3)
        x = torch.randn(500, generator=g)
        y = x + 0.01 * torch.randn(500, generator=g)
        self.assertGreater(spearman_corr(x, y), 0.99)

    def test_pearson_hand_computed(self) -> None:
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([2.0, 4.0, 6.0])
        self.assertAlmostEqual(pearson_corr(a, b), 1.0, places=6)


class TestHeadOutputsAndLoss(unittest.TestCase):
    def test_output_ranges_and_shapes(self) -> None:
        torch.manual_seed(0)
        head = UncertaintyCalibrationHead(query_dim=5, hidden_dim=16, query_proj_dim=8)
        logits = torch.randn(7, 20)
        q = torch.randn(7, 5)
        out = head(logits, q)
        self.assertEqual(tuple(out["p_hit"].shape), (7,))
        self.assertEqual(tuple(out["log_expected_err"].shape), (7,))
        self.assertEqual(tuple(out["features"].shape), (7, 4))
        self.assertTrue(bool(((out["p_hit"] > 0.0) & (out["p_hit"] < 1.0)).all()))
        self.assertTrue(bool(torch.isfinite(out["log_expected_err"]).all()))
        self.assertIn("stats", out)

    def test_zero_init_warm_start(self) -> None:
        head = UncertaintyCalibrationHead(query_dim=3, hidden_dim=16, query_proj_dim=8)
        out = head.forward_features(torch.zeros(4, 4), torch.zeros(4, 3))
        self.assertTrue(torch.allclose(out["p_hit"], torch.full((4,), 0.5)))
        self.assertTrue(
            torch.allclose(out["log_expected_err"], torch.full((4,), math.log1p(100.0)))
        )

    def test_query_dim_zero(self) -> None:
        head = UncertaintyCalibrationHead(query_dim=0, hidden_dim=16)
        out = head(torch.randn(3, 10))
        self.assertEqual(tuple(out["p_hit"].shape), (3,))
        n_params_no_query = head.num_parameters()
        head_q = UncertaintyCalibrationHead(query_dim=6, hidden_dim=16, query_proj_dim=8)
        self.assertGreater(head_q.num_parameters(), n_params_no_query)

    def test_loss_brier_matches_manual(self) -> None:
        torch.manual_seed(1)
        head = UncertaintyCalibrationHead(query_dim=0, hidden_dim=8)
        with torch.no_grad():
            head.mlp[-1].weight.copy_(torch.randn_like(head.mlp[-1].weight) * 0.1)
        feats = torch.randn(6, 4)
        out = head.forward_features(feats)
        y = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
        err = torch.tensor([5.0, 10.0, 50.0, 100.0, 200.0, 400.0])
        total, parts = head.compute_loss(out, y, err, use_brier=True, w_hit=1.0, w_err=0.0)
        manual = ((out["p_hit"].detach() - y) ** 2).mean()
        self.assertAlmostEqual(float(parts["loss_hit"]), float(manual), places=6)
        self.assertAlmostEqual(float(total.detach()), float(manual), places=6)

    def test_sample_weight_normalization(self) -> None:
        torch.manual_seed(2)
        head = UncertaintyCalibrationHead(query_dim=0, hidden_dim=8)
        with torch.no_grad():
            head.mlp[-1].weight.copy_(torch.randn_like(head.mlp[-1].weight) * 0.1)
        feats = torch.randn(5, 4)
        out = head.forward_features(feats)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0])
        err = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        w = torch.ones(5)
        loss_w, _ = head.compute_loss(out, y, err, sample_weight=w)
        loss_2w, _ = head.compute_loss(out, y, err, sample_weight=2.0 * w)
        self.assertAlmostEqual(float(loss_w.detach()), float(loss_2w.detach()), places=6)
        # Zero-weight row with corrupted target must not change the loss.
        w3 = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0])
        loss_a, _ = head.compute_loss(out, y, err, sample_weight=w3)
        y_bad = y.clone(); y_bad[2] = 1.0 - y_bad[2]
        err_bad = err.clone(); err_bad[2] = 9999.0
        loss_b, _ = head.compute_loss(out, y_bad, err_bad, sample_weight=w3)
        self.assertAlmostEqual(float(loss_a.detach()), float(loss_b.detach()), places=6)


class TestZeroGradIsolation(unittest.TestCase):
    """Zero-gradient isolation: auxiliary loss must (not) reach the backbone.

    Note: the head's final layer is zero-initialized (warm-start parity), so at
    step 0 it blocks gradient to its own inputs even when isolation is off; gradient
    flow begins after the first optimizer step. The checks below therefore run a
    few warmup steps first, then measure gradients on a fresh forward/backward.
    """

    def _backbone_forward(self, isolation: bool):
        torch.manual_seed(0)
        backbone = torch.nn.Linear(6, 8)
        pointer = torch.nn.Linear(8, 12)
        head = UncertaintyCalibrationHead(
            query_dim=8, hidden_dim=16, query_proj_dim=8, zero_grad_isolation=isolation
        )
        x = torch.randn(5, 6)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0])
        err = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
        params = list(backbone.parameters()) + list(pointer.parameters()) + list(head.parameters())
        opt = torch.optim.Adam(params, lr=0.01)

        def forward_loss():
            hidden = torch.relu(backbone(x))
            logits = pointer(hidden)
            out = head(logits, hidden)
            loss, _ = head.compute_loss(out, y, err)
            return logits, loss

        # Warmup: make the zero-init final layer non-zero so gradients can flow.
        for _ in range(5):
            opt.zero_grad()
            _, loss = forward_loss()
            loss.backward()
            opt.step()

        # Fresh grad check.
        opt.zero_grad()
        logits, loss = forward_loss()
        logits.retain_grad()
        loss.backward()
        return backbone, pointer, head, logits

    def test_isolation_blocks_backbone_grad(self) -> None:
        backbone, pointer, head, logits = self._backbone_forward(isolation=True)
        # Head itself still trains.
        head_grad_norm = sum(
            float(p.grad.abs().sum()) for p in head.parameters() if p.grad is not None
        )
        backbone_grad_norm = sum(
            float(p.grad.abs().sum()) for p in backbone.parameters() if p.grad is not None
        )
        pointer_grad_norm = sum(
            float(p.grad.abs().sum()) for p in pointer.parameters() if p.grad is not None
        )
        _GRADCHECK["isolation_on_head_grad_norm"] = head_grad_norm
        _GRADCHECK["isolation_on_backbone_grad_norm"] = backbone_grad_norm
        _GRADCHECK["isolation_on_pointer_grad_norm"] = pointer_grad_norm
        self.assertGreater(head_grad_norm, 0.0)
        # Backbone / pointer receive exactly zero gradient; logits graph is cut.
        self.assertEqual(backbone_grad_norm, 0.0)
        self.assertEqual(pointer_grad_norm, 0.0)
        self.assertTrue(logits.grad is None or float(logits.grad.abs().sum()) == 0.0)

    def test_no_isolation_flows_grad(self) -> None:
        backbone, pointer, head, logits = self._backbone_forward(isolation=False)
        backbone_grad_norm = sum(
            float(p.grad.abs().sum()) for p in backbone.parameters() if p.grad is not None
        )
        pointer_grad_norm = sum(
            float(p.grad.abs().sum()) for p in pointer.parameters() if p.grad is not None
        )
        logits_grad_norm = float(logits.grad.abs().sum()) if logits.grad is not None else 0.0
        _GRADCHECK["isolation_off_backbone_grad_norm"] = backbone_grad_norm
        _GRADCHECK["isolation_off_pointer_grad_norm"] = pointer_grad_norm
        _GRADCHECK["isolation_off_logits_grad_norm"] = logits_grad_norm
        self.assertGreater(backbone_grad_norm, 0.0)
        self.assertGreater(pointer_grad_norm, 0.0)
        self.assertGreater(logits_grad_norm, 0.0)


class TestTemperatureScaling(unittest.TestCase):
    def test_recovers_temperature_and_reduces_ece(self) -> None:
        g = torch.Generator().manual_seed(7)
        n = 4000
        z = torch.randn(n, generator=g)
        p_true = torch.sigmoid(z)
        labels = (torch.rand(n, generator=g) < p_true).float()
        logits_overconfident = 3.0 * z  # model logits overconfident by factor T_true = 3
        perm = torch.randperm(n, generator=g)
        val_idx, test_idx = perm[:2000], perm[2000:]

        ece_before, _ = expected_calibration_error(
            torch.sigmoid(logits_overconfident[test_idx]), labels[test_idx], n_bins=15
        )
        scaler = TemperatureScaler().fit_(
            logits_overconfident[val_idx], labels[val_idx], steps=300, lr=0.05
        )
        probs_after = scaler.transform_probs(logits_overconfident[test_idx])
        ece_after, _ = expected_calibration_error(probs_after, labels[test_idx], n_bins=15)
        t = float(scaler.temperature())

        _SYNTHETIC["temp_test_ece_before"] = ece_before
        _SYNTHETIC["temp_test_ece_after"] = ece_after
        _SYNTHETIC["temp_test_T_recovered"] = t
        _SYNTHETIC["temp_test_T_true"] = 3.0

        self.assertGreater(ece_before, 0.05)  # sanity: overconfidence actually hurts
        self.assertLess(ece_after, 0.06)  # 15-bin ECE noise floor on n=2000 is ~0.04
        self.assertLess(ece_after, 0.5 * ece_before)
        self.assertGreater(t, 2.0)
        self.assertLess(t, 4.5)

    def test_temperature_one_is_identity(self) -> None:
        scaler = TemperatureScaler(init_temperature=1.0)
        logits = torch.randn(10)
        self.assertTrue(torch.allclose(scaler.transform_probs(logits), torch.sigmoid(logits)))


class TestMonotonicSynthetic(unittest.TestCase):
    """Train the head on synthetic data with known monotonic ground truth."""

    def test_monotonic_calibration(self) -> None:
        torch.manual_seed(123)
        # n=6000 keeps the Bernoulli-noise fit honest: with n=2400 the MLP
        # memorizes label noise (rho vs true p drops, fitted T explodes).
        n, num_patches = 6000, 64
        sigma = torch.rand(n, 1) * 3.5 + 0.5  # per-sample logit scale in [0.5, 4.0]
        z = torch.randn(n, num_patches) * sigma
        stats = pointer_uncertainty_features(z)
        ent = stats["entropy_norm"]
        mar = stats["prob_margin"]

        # Ground truth: hit prob decreasing in entropy, increasing in margin.
        logit_true = 3.0 - 5.0 * ent + 4.0 * mar
        p_true = torch.sigmoid(logit_true)
        hit = (torch.rand(n) < p_true).float()
        # Ground truth error (px): increasing in entropy, decreasing in margin.
        log_err_true = 2.0 + 3.0 * ent - 2.0 * mar + 0.3 * torch.randn(n)
        err = torch.expm1(log_err_true).clamp_min(0.0)
        query = torch.randn(n, 6)  # pure-noise query state; head should learn to ignore it

        perm = torch.randperm(n)
        n_test = n // 5
        n_val = n // 5
        test_idx = perm[:n_test]
        val_idx = perm[n_test : n_test + n_val]
        train_idx = perm[n_test + n_val :]

        feats = build_feature_vector(stats)
        head = UncertaintyCalibrationHead(
            query_dim=6, hidden_dim=16, query_proj_dim=8, zero_grad_isolation=True
        )
        opt = torch.optim.Adam(head.parameters(), lr=0.02)
        for _ in range(200):
            opt.zero_grad()
            out = head.forward_features(feats[train_idx], query[train_idx])
            loss, _ = head.compute_loss(out, hit[train_idx], err[train_idx], w_err=0.5)
            loss.backward()
            opt.step()

        with torch.no_grad():
            out_val = head.forward_features(feats[val_idx], query[val_idx])
            out_test = head.forward_features(feats[test_idx], query[test_idx])
        scaler = fit_temperature_scaler(out_val["p_hit_logit"], hit[val_idx], steps=300, lr=0.05)
        with torch.no_grad():
            probs_after = scaler.transform_probs(out_test["p_hit_logit"])

        y_test = hit[test_idx]
        ece_before, _ = expected_calibration_error(out_test["p_hit"], y_test)
        ece_after, _ = expected_calibration_error(probs_after, y_test)
        rho_true = spearman_corr(probs_after, p_true[test_idx])
        rho_ent = spearman_corr(probs_after, ent[test_idx])
        rho_hit = spearman_corr(probs_after, y_test)
        rho_err = spearman_corr(out_test["log_expected_err"], torch.log1p(err[test_idx]))

        # Monotonic calibration: empirical hit rate must increase across predicted-p_hit quintile bins.
        order = torch.argsort(probs_after)
        chunks = torch.chunk(order, 5)
        bin_pred = torch.tensor([float(probs_after[c].mean()) for c in chunks])
        bin_acc = torch.tensor([float(y_test[c].mean()) for c in chunks])
        rho_bins = spearman_corr(bin_pred, bin_acc)

        _SYNTHETIC["monotonic_ece_before"] = ece_before
        _SYNTHETIC["monotonic_ece_after"] = ece_after
        _SYNTHETIC["monotonic_spearman_pred_vs_true_p"] = rho_true
        _SYNTHETIC["monotonic_spearman_pred_vs_entropy"] = rho_ent
        _SYNTHETIC["monotonic_spearman_pred_vs_hit"] = rho_hit
        _SYNTHETIC["monotonic_spearman_log_err"] = rho_err
        _SYNTHETIC["monotonic_bin_spearman"] = rho_bins
        _SYNTHETIC["monotonic_temperature"] = float(scaler.temperature())

        self.assertGreater(rho_true, 0.90)   # recovers the true probability ranking
        self.assertLess(rho_ent, -0.80)      # monotonically decreasing in entropy
        self.assertGreater(rho_hit, 0.40)    # ranks realized hits
        self.assertGreater(rho_err, 0.90)    # error head tracks log-error
        self.assertGreater(rho_bins, 0.90)   # bin-wise monotonic calibration
        self.assertLess(ece_after, 0.05)
        self.assertLess(ece_after, ece_before)


class TestRealDataEndToEnd(unittest.TestCase):
    """Integration test on the 1,581 real ScreenSpot-Pro rows under strict 5-fold CV."""

    def test_cv_metrics_sane(self) -> None:
        res = get_experiment_results()
        self.assertEqual(res["n_rows"], 1581)
        pooled = res["pooled_oof"]
        cv = res["cv_mean"]
        # Ranking quality: calibrated p_hit must rank realized hits (raw features give ~0.39).
        self.assertGreater(pooled["spearman_phit_hit"], 0.30)
        self.assertGreater(cv["spearman_phit_hit"], 0.30)
        # Error head tracks log-error (raw entropy alone gives ~0.53).
        self.assertGreater(pooled["spearman_log_err"], 0.40)
        # Calibration quality: small absolute ECE on held-out folds, both per-fold
        # (CV mean) and pooled out-of-fold.
        self.assertLess(pooled["ece_after"], 0.06)
        self.assertLess(cv["ece_after"], 0.08)
        # Temperature scaling (fit on val only) must not degrade test ECE beyond noise.
        self.assertLessEqual(pooled["ece_after"], pooled["ece_before"] + 0.02)
        self.assertLessEqual(pooled["brier_after"], pooled["brier_before"] + 0.005)
        # The calibrated head must be far better calibrated than the raw peak-confidence
        # baseline (measured baseline ECE ~0.185 on this data).
        self.assertLess(pooled["ece_after"], 0.5 * pooled["baseline_peak_conf_ece"])
        self.assertLess(pooled["brier_after"], pooled["baseline_peak_conf_brier"])
        # Every row predicted exactly once out-of-fold.
        self.assertEqual(sum(fm["n_test"] for fm in res["fold_metrics"]), res["n_rows"])
        # Gate curve sanity: higher threshold -> not more coverage.
        covs = [g["coverage"] for g in res["gate"]]
        self.assertTrue(all(covs[i] >= covs[i + 1] - 1e-9 for i in range(len(covs) - 1)))

    def test_latency_and_param_count_recorded(self) -> None:
        res = get_experiment_results()
        self.assertGreater(res["model"]["param_count"], 0)
        self.assertLess(res["model"]["param_count"], 100_000)  # auxiliary head stays tiny
        self.assertGreater(res["latency_est_cpu"]["ms_per_sample_batch1"], 0.0)


# ---------------------------------------------------------------------------
# metrics.json writer + main
# ---------------------------------------------------------------------------


def build_metrics(test_exit: int, tests_passed: int, tests_failed: int) -> dict:
    """Assemble the metrics.json payload with the exact required keys."""
    res = get_experiment_results()
    pooled = res["pooled_oof"]
    key_metrics = {
        "data": {
            "n_rows": res["n_rows"],
            "hit_rate": res["hit_rate"],
            "n_folds": res["n_folds"],
            "epochs_per_fold": res["epochs"],
            "platforms": res["platforms"],
            "split": "5-fold CV; per fold: test=held-out fold, rest split 85/15 train/val (deterministic seeds)",
        },
        "cv_mean": res["cv_mean"],
        "cv_std": res["cv_std"],
        "cv_folds": res["fold_metrics"],
        "pooled_oof": pooled,
        "gate": res["gate"],
        "model": res["model"],
        "latency_est_cpu": res["latency_est_cpu"],
        "synthetic_tests": dict(_SYNTHETIC),
        "grad_isolation_check": dict(_GRADCHECK),
    }
    return {
        "job_id": "v12_16_head_uncertainty_cal",
        "subcat": "v12_heads_and_grpo",
        "title": "Calibrated pointer + expected-error/entropy confidence head",
        "test_exit": int(test_exit),
        "tests_passed": int(tests_passed),
        "tests_failed": int(tests_failed),
        "key_metrics": key_metrics,
        "leakage_check": (
            "Zero GT peeking / strict CV / zero train-test leakage, enforced by construction: "
            "(1) Inputs are ONLY inference-time signals - pointer-output statistics "
            "(s1_entropy_norm, s1_peak_conf, s1_peak_margin_r1, i.e. entropy/top-1/top-2 margin "
            "of the model's own pass-1 logits) plus a platform one-hot query-state proxy "
            "(screenshot-observable OS metadata). GT-derived fields (area_px2, min_dim_px, "
            "is_tiny_lt25px, area_bucket, ui_type, and every hit/err field) are used exclusively "
            "as loss targets / eval labels, never as inputs. "
            "(2) Strict 5-fold CV: each fold's test split is held out entirely; the head trains "
            "on the train split only; the temperature scaler fits on the val split only; metrics "
            "are computed on the test fold only. Out-of-fold predictions pool all 1,581 rows "
            "exactly once, each produced by a model that never saw that row in train or val. "
            "(3) All splits use fixed torch.Generator seeds (deterministic, reproducible); "
            "training is full-batch Adam on CPU with torch.set_num_threads(1). "
            "(4) Unit tests use purely synthetic data (fixed seeds) and hand-computed values; "
            "no real GT touches feature construction. "
            "(5) Zero-gradient isolation option verified by test: with zero_grad_isolation=True "
            "the auxiliary loss produces exactly zero gradient on backbone/pointer parameters."
        ),
        "notes": (
            "Auxiliary head predicts (p_hit, log_expected_err) from pointer-logit entropy, "
            "top-1/top-2 margin and query state; trained with BCE/Brier + Smooth-L1(log1p err) "
            "and post-hoc validation-fitted temperature scaling; ECE measured with 15 fixed-width "
            "bins. See NOTES.md for formulas, real-data CV findings and the v12 recommendation. "
            "All quantitative metrics are in key_metrics (5-fold CV mean/std, pooled out-of-fold, "
            "gate curve, param count, CPU latency estimate, synthetic-test and grad-isolation checks)."
        ),
    }


def main() -> int:
    torch.set_num_threads(1)
    torch.manual_seed(0)

    t0 = time.perf_counter()
    # Run the real-data experiment first so tests can assert on cached results.
    get_experiment_results()

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    tests_failed = len(result.failures) + len(result.errors)
    tests_passed = result.testsRun - tests_failed
    test_exit = 0 if result.wasSuccessful() else 1

    metrics = build_metrics(test_exit, tests_passed, tests_failed)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=False)
        f.write("\n")

    wall = time.perf_counter() - t0
    print("")
    print("=" * 70)
    if test_exit == 0:
        print(f"ALL TESTS PASSED: {tests_passed}/{result.testsRun} passed, 0 failed")
    else:
        print(f"TESTS FAILED: {tests_passed}/{result.testsRun} passed, {tests_failed} failed")
    print(f"metrics.json written to {METRICS_PATH}")
    print(f"wall time: {wall:.2f}s (torch single-thread CPU)")
    print("=" * 70)
    return test_exit


if __name__ == "__main__":
    sys.exit(main())
