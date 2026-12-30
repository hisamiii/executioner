# v12_12 — Sparse top-K token-routed InnerZoom head

**Job:** `v12_12_head_innerzoom_sparse` · **Category:** `v12_heads_and_grpo` · **Budget:** `$0 CU`, CPU-only · **Status:** all 12 tests PASS (exit 0)

## What was built

`sparse_innerzoom` — a sparse top-K (**K=64 of P=1008**) token-routed variant of the Stage A v11
`InnerZoomPointerHead` (`training/train_executioner.py:362`). It cuts the InnerZoom mid-layer overhead
by **11.67x FLOPs** (target was >10x) while preserving gradient flow to the tapped mid-layers and to the
router, and it is **exact warm-start parity** with the dense head at zero-init gates.

Files (all inside this directory):
- `module.py` — self-contained implementation: vendored faithful `PointerAttentionHead` +
  `DenseInnerZoomPointerHead` reference, the `SparseInnerZoomPointerHead` deliverable, analytical FLOP
  model, and a seeded synthetic-input builder.
- `test_module.py` — 12 deterministic tests (plain asserts, no pytest) + benchmarks; writes `metrics.json`.
- `metrics.json` — measured results from the actual test run.
- `NOTES.md` — this file.

## Design: two-stage sparse routing

The dense v11 head runs a low-rank (r=128) spatial attention over **all** P=1008 patch tokens at each
tapped layer L10/L14/L18. The dominant cost is the per-token key projection `P·D·r` (~264M MACs/tap at
D=2048). The sparse head replaces this with:

1. **Shared router (once per forward).** A tiny learned bilinear scorer (rank `router_rank=8`) scores all
   P final-layer tokens against the `<ACT>` query and selects the top-K token **indices**:
   `router_logits = (W_rq·h_act) · (W_rk·V)^T / sqrt(rr)` → `topk_idx = topk(router_logits, K)`.
2. **Sparse per-tap refinement.** Each tapped layer gathers **only** the K selected tokens from its own
   mid-layer token tensor and runs the *inherited* `iz_q_projs` / `iz_k_projs` on that K-token subset, so
   per-token cost scales with K, not P (K/P = 64/1008 = 1/15.75).

### Gradient flow (soft routing + straight-through)

- **Soft routing prior:** the gathered router logit of each selected token is added to that tap's sparse
  attention logits (`m_log_sel += w · router_logits.gather(topk_idx)`). `gather` is differentiable w.r.t.
  the gathered values, so the router weights receive gradient and the prior shapes the forward distribution.
- **Straight-through (ST) selection gate:** the hard top-K choice (non-differentiable indices) is augmented
  with `st = soft + (1 − soft).detach()` over the selected set — forward value exactly **1.0** (hard selection
  preserved, verified), backward routes gradient through the soft router distribution.
- **Mid-layer value gradient:** gathering mid-layer tokens at `topk_idx` is differentiable w.r.t. token
  *values*, so selected mid-layer tokens (and the mid-layer `<ACT>` state via `iz_q_projs`) get gradient
  directly. Verified: non-zero grad on `m_act` and `m_pt` at **all** of L10/L14/L18, plus router and all
  `iz_*` projections.

### Warm-start parity

All InnerZoom contributions remain gated by zero-initialized `iz_gamma_h` / `iz_alpha_l`. At gates == 0 the
sparse head reduces **exactly** to the base pointer head, identical to the dense head (verified max abs diff
**0.0** for logits / sub_xy / attn / mid_logits). A dense checkpoint loads into the sparse head with
`strict=False`; the only new keys are `router_q_proj.weight` / `router_k_proj.weight` (+32,768 params).

## FLOP model (per sample, B=1; 1 MAC = 2 FLOPs)

Dense InnerZoom overhead (excludes the shared base pointer head):

```
per tap   = D·r  (q_proj) + P·D·r  (k_proj) + P·r  (score) + P·D  (evidence)
dense     = 3·per_tap + fuse[(3D)·fh + fh·D] + 3·P
          = 3·(2048·128 + 1008·2048·128 + 1008·128 + 1008·2048) + 524,288 + 3,024
          = 800,617,424 MACs  = 1.601 GFLOP
```

Sparse InnerZoom overhead (K=64, router_rank rr=8):

```
router    = D·rr + P·D·rr + P·rr                       = 16,539,520
per tap   = D·r + K·D·r + K·r + K·D                    = 17,178,624
sparse    = router + 3·per_tap + fuse + 3·K + 3·P      = 68,602,896 MACs = 0.137 GFLOP
```

**Reduction = 800,617,424 / 68,602,896 = 11.67x** — confirmed both analytically and empirically with
`torch.utils.flop_counter.FlopCounterMode` (empirical 11.67x, matches analytical to <0.01%).

| Metric (per sample) | Dense InnerZoom | Sparse top-K | Reduction |
| --- | ---: | ---: | ---: |
| InnerZoom overhead MACs | 800.62 M | 68.60 M | **11.67x** |
| InnerZoom overhead FLOPs | 1.601 GFLOP | 0.137 GFLOP | **11.67x** |
| Base pointer head (shared) | 532.64 M MACs | 532.64 M MACs | 1.0x (unchanged) |
| Total head FLOPs | 2.666 GFLOP | 1.202 GFLOP | 2.22x |
| Head parameters | 4,459,463 | 4,492,231 (+32,768 router) | +0.7% |

## Verified results (from `metrics.json`)

- **Cross-validation:** vendored dense reference matches the real `train_executioner.InnerZoomPointerHead`
  exactly (max abs diff **0.0**, at both zero and non-zero gates) — the reference is faithful.
- **Parity:** sparse == dense == base at zero gates, max abs diff **0.0**.
- **Gradient flow:** non-zero grads to all mid-layer states (L10/L14/L18 `m_act`+`m_pt`), router
  (`router_q_proj` 3.14, `router_k_proj` 0.56), and all `iz_*` projections/gates. Router still gets gradient
  via the soft prior alone when `st_router=False`.
- **ST gate:** forward value exactly 1.0 (min=max=1.0); top-K indices unique, in-range, mask-respecting.
- **Shapes:** sparse outputs match the dense contract (`logits/attn [B,P]`, `sub_xy [B,2]`,
  `mid_logits {l:[B,P]}`); mask / no-mask / multi-head (num_heads=4) all pass.

## Latency & the <0.3 ms budget

Measured CPU latency (this host: Ryzen AI MAX+ 395, cgroup-limited to **2 threads**; functional verification
only — CPU is not the target device):

| Stage (B=1, P=1008, D=2048) | CPU median |
| --- | ---: |
| Base pointer head | ~5.7 ms |
| Dense InnerZoom overhead | ~10.0 ms |
| Sparse InnerZoom overhead | ~3.0 ms |
| CPU overhead speedup | ~3.3x (noise-bound on 2 threads; FLOPs ratio is the robust 11.67x) |

The **<0.3 ms budget targets the Loom/HRX accelerator** (the v11 spec budgets dense InnerZoom at <0.35 ms on
that device), not CPU — even the *base* head exceeds 0.3 ms on 2 CPU cores. Addressed via a throughput-based
**latency estimate** from the measured FLOPs:

| Effective throughput | Sparse overhead | Dense overhead |
| --- | ---: | ---: |
| 500 GFLOPS | **0.274 ms** | 3.20 ms |
| 1000 GFLOPS | **0.137 ms** | 1.60 ms |
| 2000 GFLOPS | **0.069 ms** | 0.80 ms |
| Throughput needed for <0.3 ms | **~457 GFLOPS** | ~5,337 GFLOPS |

Sparsity lowers the throughput required to meet <0.3 ms by **11.67x** (~457 GFLOPS vs ~5.3 TFLOPS), moving the
budget from high-end-only into mid-tier accelerator reach.

## Important caveat (scoping of the >10x)

The **>10x applies to the InnerZoom mid-layer overhead** — the part this task sparsifies. The shared **base
pointer head `k_proj` (`P·D·pointer_dim` = 528M MACs) is unchanged** and dominates *total*-head FLOPs, so
total-head reduction is only 2.22x. This is inherent: the base pointer must produce logits over all P tokens
for the argmax/distribution. See the recommendation below.

## Recommendation for v12

**Adopt the sparse head for the InnerZoom overhead** — it is a clean drop-in (subclass, inherited weights,
exact warm-start parity, +0.7% params) that removes ~91% of the InnerZoom FLOPs (1.601 → 0.137 GFLOP) and
brings the overhead within a <0.3 ms accelerator budget at ~457 GFLOPS effective. Recommended default:
`topk=64, router_rank=8, router_prior_weight=1.0, st_router=True`.

Two stackable follow-ups if more headroom is needed (not implemented here, out of scope for this job):

1. **Query-key associativity.** Because there is a single `<ACT>` query vector, the bilinear score can be
   reassociated — `logits = V · (W_k^T · q)` costs `P·D + D·r` instead of `P·D·r + P·r`. Applied to the router
   this hits the `P·D` floor for reading all tokens; applied to the per-tap scoring it removes the `K·D·r`
   term. Combined with sparsity this pushes the overhead toward ~0.03 GFLOP (~50x). Numerics change slightly
   (different summation order) and warm-start needs care, so validate parity before adopting.
2. **Sparsify the base pointer `k_proj`** (the dominant 528M-MAC term) via the same router if *total*-head
   >10x is ever required — but this changes output semantics (logits over all P are needed for argmax), so it
   requires a two-pass or top-K-rerank decode and is a larger architectural change.

Also note for training: the returned sparse `mid_logits` rest on a 0.0 background for valid-but-not-selected
positions (large-negative on padding-invalid, matching dense), so the L14/L18 deep-supervision aux CE
(`stage_a_grpo.py:1218`) supervises only the selected top-K — intended sparse deep supervision, but worth
monitoring; a large-negative background (`mid_bg_value`) is available if a stricter sparse distribution is
preferred.

## Leakage

Zero GT peeking / zero train-test leakage by construction: all tests and benchmarks use only synthetic tensors
from a seeded `torch.Generator`. No ground-truth labels, no ScreenSpot-Pro rows, and no train/eval split are
read or used. The read-only `train_executioner.py` is used only to cross-validate output parity (weights
copied, forward compared); it is never modified.
