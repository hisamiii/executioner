# v12_16 — Calibrated pointer + expected-error/entropy confidence head

**Job:** `v12_16_head_uncertainty_cal` · **Subcat:** `v12_heads_and_grpo` · **Cost:** $0 CU, CPU-only
**Status:** 28/28 unit + integration tests PASS (exit 0, ~3.4 s wall, deterministic modulo wall-clock latency estimates)

## Deliverables

| File | Contents |
| --- | --- |
| `uncertainty_head.py` | Head module: pointer uncertainty features, `UncertaintyCalibrationHead`, BCE/Brier + Smooth-L1 losses, `TemperatureScaler`, ECE/Brier/NLL metrics, Spearman, coverage-risk curve. Type-hinted, docstringed. |
| `test_module.py` | 28 deterministic tests (unittest, no pytest dependency) + strict 5-fold CV experiment on the 1,581 real ScreenSpot-Pro rows; writes `metrics.json`; exit 0 iff all pass. |
| `metrics.json` | Exact required keys; all quantitative metrics (CV mean/std, per-fold, pooled out-of-fold, gate curve, param count, CPU latency estimate, synthetic + grad-isolation checks). |
| `NOTES.md` | This file. |

Run: `./training/.venv/bin/python test_module.py`

## What the head predicts

Per query, from **inference-time signals only** (pointer logits `[B,P]` + query state `[B,D]`):

- **`p_hit`** — probability the pass-1 pointer hits the target.
- **`log_expected_err`** — `log(1 + expected pixel error)` of the pass-1 point.

## Formulas

Pointer features (`p = softmax(z)`, `K` = valid patches):

```
H(p)        = -Σ_i p_i log p_i
entropy_norm = H(p) / log(K)                    ∈ [0,1]
prob_margin  = p_(1) - p_(2)                    (top-1/top-2 probability margin)
logit_margin = z_(1) - z_(2) = log(p_(1)/p_(2))
feature vec  = [entropy_norm, peak_conf, prob_margin, tanh(logit_margin / 8)]   (4 dims)
```

Head (1,570 params at `query_dim=3, hidden=32, query_proj=8`):

```
h = MLP([features ; Linear(query_state)])  →  (p_hit_logit, log_expected_err)
p_hit = sigmoid(p_hit_logit / T)           T = 1 during head training
```

Losses: `BCE(p_hit, y_hit)` (or Brier `(p−y)²`) + `w_err · SmoothL1(log_expected_err, log1p(err), β=1)`.
Final layer zero-initialized, bias `[0, log1p(100)]` → fresh head starts at `p_hit=0.5`, `err=100 px`.

Temperature scaling (post-hoc, fit on **validation split only**, full-batch Adam on BCE):

```
p_cal = sigmoid(logit / T),  T = exp(log_t) clamped to [0.05, 100]
```

ECE (15 fixed-width bins, `p=1.0` in last bin, empty bins skipped):

```
ECE = Σ_b (n_b / N) · |acc_b − conf_b|
```

Zero-gradient isolation: `zero_grad_isolation=True` detaches logits/query/mask in `forward`, so the aux loss updates **only** the head.

## Test coverage (28 tests)

- **ECE**: hand-computed value (0.10), perfect calibration (0.0), worst case (0.99), bin edges (`p=0`/`p=1`), empty-bin skipping — all exact.
- **Brier / NLL**: hand-computed (0.01, `ln 2`).
- **Features**: uniform logits → `entropy_norm=1`, peaked → `≈0`; patch-mask handling incl. all-masked-row fallback; `features_from_statistics` round-trip vs raw logits (atol 1e-4) — this is the path used for offline JSONL rows.
- **Zero-gradient isolation**: with isolation ON, backbone/pointer grad norms are **exactly 0** while head grad norm = 4.99; with isolation OFF, backbone = 0.051, pointer = 0.018, logits = 0.0065 (measured after 5 warmup steps — see finding 4).
- **Temperature scaling**: synthetic overconfident logits (`logits = 3z`, true `T=3`): ECE **0.161 → 0.043**, recovered **T = 3.19**.
- **Monotonic calibration (synthetic, n=6000, known ground truth)**: Spearman(pred `p_hit`, true `p`) = **0.993**; Spearman(pred, entropy) = **−0.972**; quintile-bin empirical accuracy vs predicted confidence Spearman = **1.000**; error head Spearman vs true log-error = **0.954**; ECE 0.032 → 0.028 after temperature scaling.
- **Real-data end-to-end**: strict 5-fold CV sanity assertions (ranking, calibration, gate monotonicity, fold coverage).

## Real-data findings (1,581 ScreenSpot-Pro rows, strict 5-fold CV)

Inputs: pointer-output statistics only (`s1_entropy_norm`, `s1_peak_conf`, `s1_peak_margin_r1`) + platform one-hot query proxy. GT-derived fields (area, min-dim, tiny flag, ui_type, all hit/err fields) used **only** as targets/eval. Per fold: head trains on train split, temperature fits on val split, metrics on held-out test fold; out-of-fold predictions pool every row exactly once.

| Metric (held-out) | Head (calibrated) | Raw peak-conf baseline |
| --- | ---: | ---: |
| ECE (CV mean / pooled OOF) | **0.055 / 0.021** | 0.185 |
| Brier (pooled OOF) | **0.098** | 0.141 |
| Spearman(`p_hit`, hit) | **0.377** (CV mean) | 0.393 (raw conf, uncalibrated) |
| Spearman(`log_err_pred`, `log1p(err)`) | **0.525** | 0.532 (raw entropy) |
| Fitted temperature | 0.97 ± 0.09 | — |
| Params / CPU latency | 1,570 / ~0.02 ms/sample (batch 1) | — |

Selective-prediction gate (pooled OOF, base hit rate 14.1%):

| Gate | Coverage | Accuracy among selected |
| --- | ---: | ---: |
| `p_hit ≥ 0.3` | 15.7% | **44.2%** (3.1× base) |
| `p_hit ≥ 0.5` | 4.8% | **53.9%** (3.8× base) |
| `p_hit ≥ 0.7` | 0.4% | 57.1% (n=7, noisy) |

Error head: Spearman 0.53 vs true log-error; MAE 1.06 nats (log space) / 169 px (pixel space, mean actual err 227 px).

## Key findings

1. **Raw peak confidence is a badly miscalibrated probability estimate** (ECE 0.185 — the model is overconfident relative to its 14.1% hit rate). The trained head fixes this (ECE 0.014–0.055) while matching the raw features' ranking power (Spearman ≈ 0.37–0.39). Entropy and top-1/top-2 margin are strong, monotone predictors of both hit probability and error magnitude (quintile hit rates fall 42% → 2.8% with rising entropy).
2. **A BCE-trained head is natively near-calibrated** — fitted temperature ≈ 0.97 (near identity), so post-hoc scaling changes real-data ECE only within noise (±0.02). Temperature scaling earns its keep as a **safety net**: on deliberately overconfident logits it cuts ECE 0.161 → 0.043 and recovers the true T (3.19 vs 3.0).
3. **Zero-init final layer blocks input gradients at step 0 even with isolation OFF** (d out/d h = W₃ = 0) — a free warm-start parity property; gradient flow to the backbone begins after the first optimizer step. Verified explicitly in tests.
4. **Small-data overfitting caveat**: with n=2,400 synthetic rows the MLP memorized Bernoulli label noise (Spearman vs true p dropped 0.76 → 0.68 with more epochs, fitted T exploded to 25). At n=6,000 the fit is clean (0.993). For v12 training: use weight decay and/or early stopping on a val split.

## Recommendation for v12

1. **Wire the head into `stage_a_grpo.py`** as an auxiliary head on the `<ACT>` hidden state + pointer logits (`query_dim=2048 → query_proj_dim=16/32`, `hidden_dim=32`; ~2–3k params, <0.05 ms overhead — negligible vs the 14.87 ms budget). Start with **`zero_grad_isolation=True`** and loss weight 0.1–0.3 so the backbone is never shaped by the aux loss; flip to `False` only in a controlled ablation.
2. **Use `p_hit` for GroundCascade-style gating**: skip the expensive pass-2 zoom when `p_hit ≥ 0.5` (measured: 4.8% of queries, 53.9% already hit vs 14.1% base) and escalate low-`p_hit` queries; combine with the existing cross-view agreement gate rather than replacing it. Refit the threshold per checkpoint on a held-out split.
3. **Use `log_expected_err` for compute budgeting / selective prediction** (rank queries by expected error; Spearman 0.53 already, should improve with real hidden-state query input vs the platform one-hot proxy used here).
4. **Keep the temperature-scaling safety net**: refit `T` on a validation split after every checkpoint export and log ECE (15-bin) alongside accuracy; if per-checkpoint ECE drifts above ~0.05, upgrade `TemperatureScaler` to Platt scaling (add a learned bias: `sigmoid(a·logit + b)`) — the module structure already isolates this change.
5. **Training hygiene**: weight decay ≈ 1e-2 on the head and early stopping on val loss (finding 4); keep targets strictly as labels — never feed GT-derived fields (area, ui_type, tiny flag) into head inputs.

## Leakage controls (summary; full text in `metrics.json` → `leakage_check`)

Inputs are exclusively inference-time signals (model's own logits statistics + screenshot-observable platform); GT-derived fields are targets/eval only. Strict 5-fold CV with deterministic seeds: test fold fully held out, temperature fit on val only, metrics on test only; out-of-fold predictions cover all 1,581 rows exactly once. Unit tests use synthetic fixed-seed data and hand-computed values. Zero-gradient isolation verified by direct gradient-norm measurement.
