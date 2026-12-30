# v12_14 — 2D pointer + continuous sub-patch `(dx, dy)` offset head

**Job:** `v12_14_head_subpatch_offset` · **Category:** executioner v12_lab (`v12_heads_and_grpo`, $0 CU, CPU-only) · **Status:** 32/32 tests PASS, exit 0, deterministic, ~2 s runtime.

## 1. Motivating gap (re-verified read-only from `foveafocus_v10_per_sample.jsonl`, n=1,581)

| Metric | Value |
| --- | ---: |
| Pass-1 patch recall@1 (`r1_patch`) | 30.23% (478) |
| Pass-1 unified pointer (`s1_ptr`) | 14.10% (223) |
| **Intra-patch gap** | **+16.13 pp** |
| Pointer hit **conditional on #1 patch being correct** | **46.65%** (223/478) |

Over half of the targets whose #1 attended patch is *correct* are still missed because the
point falls back to the patch center instead of regressing *where inside the patch* the
target lives. This job implements and validates the head that closes that gap.

## 2. Module: `subpatch_offset_head.py`

### Architecture (lightweight)

```
offset head:  [h_query ; v_attended] ∈ R^{2D} → LayerNorm → Linear(2D→h) → SiLU → Linear(h→2 [+2])
              (dx, dy) = m · tanh(raw / m),  m = 0.5   → exactly [-0.5, 0.5]² patch units
              optional: log_σ = LOG_SIGMA_MIN + (LOG_SIGMA_MAX − LOG_SIGMA_MIN) · sigmoid(raw_σ)
```

- **Conditioning:** `h_query` = `<ACT>` query state, `v_attended` = soft attention-weighted
  patch token (differentiable, matches `PointerAttentionHead.forward_rich`) or hard top-1
  gather. `PointerWithSubPatchOffset` wires pointer logits → attn → attended token → head →
  final point end-to-end.
- **Params at real config (D=2048, h=128):** 532,866 (533,124 with uncertainty) =
  **0.028%** of the 1.88B backbone.
- **CPU latency (measured, this machine):** head-only 0.05 ms (B=1) / 0.22 ms (B=32);
  full combiner at P=1008 (24×42), D=2048, B=1: ~2.3–2.8 ms (dominated by the existing
  `k_proj` over 1008 tokens, not by the new head).

### Formulas

- **Bounded offset:** `(dx, dy) = 0.5 · tanh(raw / 0.5)`. Exact bound, unit slope at
  `raw = 0`, symmetric gradients, saturating (bounded) gradients for large `|raw|`.
  Verified: under adversarial inputs (×10⁴) and weights (×100 + perturbation), max
  `|offset| = 0.5` exactly — never exceeds the bound.
- **Coordinate transforms** (normalized `[0,1]²` image coords, `H×W` grid, `p = row·W + col`):
  - GT target: `(dx, dy) = ((x − cx)·W, (y − cy)·H)` clamped to `[-0.5, 0.5]`,
    with `(cx, cy) = ((col+.5)/W, (row+.5)/H)` the patch center.
  - Inference: `(x, y) = ((col + .5 + dx)/W, (row + .5 + dy)/H)` clamped to `[0, 1]`.
  - Round-trip max error measured: **3.7e-9**.
  - This is a centered re-parameterization of the existing `sigmoid → [0,1]²` `subpatch_mlp`
    in `train_executioner.py` (`dx = sub_x − 0.5`), with symmetric gradients and exact
    center parity at zero init.
- **GT-patch-hit gates** (`make_hit_gate`): `hard` = 1{argmax = gt}; `soft` = `softmax(logits)[gt]`;
  `topk` = 1{gt ∈ top-k}.
- **Gated smooth-L1** (β = 0.1 patch units): per-dim `0.5·d²/β` if `|d| < β` else `|d| − 0.5β`;
  matches `F.smooth_l1_loss` exactly (max diff 0.0).
- **Gated Gaussian NLL:** per dim `0.5·log(2π) + log_σ + 0.5·((offset − target)/σ)²`,
  `σ = exp(log_σ)`; matches the manual formula exactly (max diff 0.0).
- **Masked-mean reduction** (same convention as `optim_and_losses.py`):
  `loss = Σᵢ gᵢ·sᵢ / max(Σᵢ gᵢ, 1)` — all-miss batches yield exactly `0.0` loss and
  **exactly 0.0 gradient** (asserted), never NaN; scale-invariant when `Σg ≥ 1`.

### Zero-init parity (and its one caveat)

`fc2` is zero-initialized → fresh head predicts **exactly** `(0, 0)` = patch center
(measured max `|offset| = 0.0`), so warm-starting from `v10_grpo`/`v11` starts at exact
parity with the center-only baseline. Caveat found by test: at exact zero init, gradients
reach only `fc2` (`grad fc1 = 0` because `W_fc2 = 0`); after one optimizer step all
gradients flow (`grad fc1 = 0.037`, input grads > 0). Standard zero-init behavior — the
output layer learns first, then the trunk.

### Sigmoid-bounded log-σ (not a hard clamp)

First implementation hard-clamped `log_σ` to `[log 0.01, log 0.5]`; because zero-init
`raw_σ = 0` lies *outside* that range, the clamp killed the gradient permanently
(σ frozen at 0.5, NLL stuck at 0.226 while offset MAE → 0.0001). The sigmoid bound keeps
gradients alive everywhere: toy NLL training now goes **3.06 → −3.67** with final offset
MAE 0.0014 and σ adapting to 0.010 patch units.

## 3. Test coverage (`test_module.py`, 32 tests, unittest, no pytest)

Shapes/dtypes/error handling · boundedness under adversarial inputs and after diverged
training · zero-init parity · gradient flow (incl. the zero-init caveat) · gate semantics
(hard blocks loss+gradient on miss; soft = p_gt; top-k; masked-mean clamp regime and scale
invariance) · coordinate round-trip and clamping · smooth-L1/Gaussian-NLL vs reference
formulas · NLL decrease under training · bitwise determinism · **no-GT-peeking structural
checks** (forward signatures contain no target params; predictions independent of GT) ·
synthetic tiny-icon gain · param budget · CPU latency. All seeds fixed; two consecutive
runs produce identical `metrics.json` (excluding timing fields).

## 4. Synthetic tiny-icon localization study

Procedural 6×8 grid over a 128×96 px image (16×16 px patches); icons 4–8 px; GT point =
icon center. Shared fixed random "backbone" encoders (seed 300) for train/val; disjoint
annotation seeds (100/200) and feature-noise seeds (301/401). The GT patch token carries a
fixed random linear encoding of the true offset; the query carries a noisy positional
copy. Model: `PointerWithSubPatchOffset` (D=32, pointer_dim=16, h=32), 400 Adam steps,
loss = CE(patch) + gated offset loss. Eval on 256 held-out icons:

| Variant (gate / loss) | Patch hit | Center-only hit, cond. on patch hit | Center+offset hit, cond. | **Gain** | Tiny (≤6 px) gain | Offset MAE (patch units) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| soft gate + smooth-L1 | 94.9% | 16.0% | 97.9% | **+81.9 pp** | **+85.4 pp** | 0.044 |
| hard gate + smooth-L1 | 94.9% | 16.0% | 98.4% | **+82.3 pp** | **+85.9 pp** | 0.042 |
| soft gate + Gaussian-NLL | 93.8% | 15.8% | 96.7% | **+80.8 pp** | **+83.7 pp** | 0.050 |

Overall (unconditional) hit: 15.2% → 93.0% (soft). Oracle (GT point) = 100% sanity check.
NLL variant learns σ = 0.028 patch units (~0.4 px) on patch-hit samples; eval NLL
(conditioned on patch hit) = 0.63.

**Interpretation:** when the attended patch token carries sub-patch position information,
the head recovers nearly all of the intra-patch loss. The center-only conditional baseline
(16%) matches the real forensics structure (46.65% conditional hit on real data — real
features are noisier than the synthetic linear encoding, so expect real gains below the
synthetic +82 pp but the mechanism is validated end-to-end).

## 5. Findings

1. The centered `tanh` parameterization is a drop-in replacement for the existing sigmoid
   sub-patch MLP, adding exact boundedness, symmetric gradients, and zero-init center parity.
2. Gating on the GT patch hit is essential and cheap: hard gate gives exactly zero
   loss/gradient on misses (no wrong-patch pollution); soft gate (`p_gt`) avoids the
   cold-start dead zone and matched hard-gate final accuracy in the study (+81.9 vs +82.3 pp).
3. Gaussian-NLL matches smooth-L1 accuracy (+80.8 pp) *and* yields a calibrated uncertainty
   signal (σ ≈ 0.03 patch units on hits) usable for cascade routing.
4. Hard-clamping log-σ at zero init silently freezes σ (dead gradient) — use the sigmoid bound.
5. Cost is negligible: 0.53M params (0.028% of backbone), <0.1 ms head-only CPU latency.

## 6. Recommendation for v12

1. **Adopt** `SubPatchOffsetHead` as the replacement for `PointerAttentionHead.subpatch_mlp`
   in `train_executioner.py`: same inputs `[h_act ; attended]`, output `0.5·tanh(raw/0.5)`
   instead of `sigmoid`, zero-init `fc2` for warm-start parity.
2. **Wire the gated loss** into `optim_and_losses.py` next to the existing `subpatch_weight`
   (keep 0.5): `gate = soft p_gt` (detached) for the first ~20–30% of SFT steps, then switch
   to the hard hit gate; decode the final point as `offset_to_point(top1_idx, offset)`
   instead of the patch center.
3. **Enable the uncertainty pair** (`predict_uncertainty=True`, +258 params) and train with
   Gaussian-NLL once the offset MAE plateaus; use predicted σ as a pass-2/cascade trigger
   (high σ → rigid 0.35× crop or FoveaFocus warp), complementing `GroundCascade`.
4. **Measure on real data before scaling:** after v12 SFT, report offset MAE (patch units)
   and conditional hit given patch hit on the ScreenSpot-Pro val split; the synthetic
   +82 pp is an upper-bound-style demonstration — real gain is bounded by how linearly the
   backbone tokens encode sub-patch position (the forensics' 46.65% conditional hit is the
   baseline to beat; closing even half of the 53.35% conditional miss ≈ +8 pp overall).
5. Keep the hard gate out of cold start (dead zone when patch hit ≈ random); soft gate or
   top-k gate (`k=3`, matches the r@3 headroom of +11.6 pp) during warmup.

## Files

- `subpatch_offset_head.py` — module (head, combiner, coordinate transforms, gates, losses; type hints + docstrings).
- `test_module.py` — 32 deterministic unittest tests + synthetic study; writes `metrics.json`; exit 0 on PASS.
- `metrics.json` — job schema with all measured metrics.
- `NOTES.md` — this file.
