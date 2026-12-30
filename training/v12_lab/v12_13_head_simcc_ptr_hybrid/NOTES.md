# v12_13 — SimCC 1D marginal + 2D pointer cross-fusion head

Job: `v12_13_head_simcc_ptr_hybrid` · Category: executioner v12_lab (`v12_heads_and_grpo`) ·
CPU-only, frozen v11 untouched. Status: **13/13 tests pass, exit 0** (`test_module.py`, ~2 s).

## Deliverables

| File | Content |
|---|---|
| `simcc_ptr_hybrid.py` | Head (`SimCCPtrHybridHead`), loss (`SimCCPtrHybridLoss`), coordinate helpers, 3 decoders. Type hints + docstrings throughout. |
| `test_module.py` | Deterministic `unittest` suite (13 tests, no pytest), writes `metrics.json`, exit 0 iff all pass. |
| `metrics.json` | Exact job-spec schema; all quantitative results in `key_metrics`. |
| `NOTES.md` | This file. |

## Architecture (per sample)

1. **Pointer branch** (mirrors `train_executioner.PointerAttentionHead`):
   `ptr_logits = <q_proj(act), k_proj(patches)> / sqrt(d_ptr)` → `[B, P]`, `P = 24·42 = 1008`;
   `sub_xy = sigmoid(MLP([act, attn @ patches]))` → `[B, 2]` in `[0,1]`.
2. **SimCC marginal path (parameter-free)** — exact 2D log-marginals of the pointer distribution,
   upsampled to `n_bins` with geometrically exact linear interpolation (`align_corners=False`):
   `marg_x = logsumexp(ptr_logits.reshape(B, gh, gw), dim=1)` → `[B, gw]` → `[B, 1000]`,
   `marg_y = logsumexp(..., dim=2)` → `[B, gh]` → `[B, 1000]`.
3. **Learned projection path**: `MLP(act) → n_bins_x + n_bins_y` residual logits (last layer zero-init).
4. **Learned cross-attention path**: learned per-bin queries `bin_emb_x/y` attend over patch tokens
   (`simcc_k/v` projections); zero-init output projections `out_x/out_y` (bias=False, see below)
   map context to per-bin residual logits.
5. **Cross-fusion**: `simcc_x = marg_x + proj_x + ca_x`, `simcc_y = marg_y + proj_y + ca_y`.

## Loss (norm1000 space, patch-mask safe, GT-dropped samples get zero weight)

`L = w_ce·CE(ptr_logits, pointer_idx) + w_sub·L1(sub_xy, sub_tgt)
   + w_kl·½(KL(gauss_x‖softmax(simcc_x)) + KL(gauss_y‖softmax(simcc_y)))
   + w_coord·SmoothL1(softargmax(simcc)/1000, gt/1000)
   + w_cons·SmoothL1(ptr center-of-mass, simcc softargmax)`

with 1D Gaussian targets of width `sigma_bins` (bin units) and global soft-argmax
`exp = Σ_n softmax(simcc)_n · (n+½)·1000/N` (dense gradient everywhere on the canvas).

## Decoders (FP32 norm1000 output)

- `decode_pointer_norm1000`: argmax patch + `sub_xy` → `x = (gx+sub_x)/gw·1000` (Stage-A convention).
- `decode_simcc_norm1000`: global (or windowed) soft-argmax of the SimCC marginals.
- `decode_fused_norm1000` (**cross-fusion decode**): pointer argmax + `sub_xy` select the center bin
  per axis; SimCC soft-argmax is computed inside a static `±ceil(N/grid)` bin window around it.
  This anchors bin-level resolution to the pointer's coarse patch choice with zero global
  center-pull — the window is centered on the pointer+sub estimate, not on a marginal knot.

## Verified results (from `metrics.json`)

- **Sub-patch precision, synthetic tiny icons** (tiny head overfit, 400 Adam steps, B=16,
  grid 4×6, bins 120×80, GT sub-offsets `sigmoid(2·act)` — off-center, so patch-center
  decoding cannot solve it): pointer argmax accuracy **1.0**; fused decode mean error
  **3.87 norm1000 = 2.3 % of patch width ≈ 5.2 px** at a 1344-px letterbox
  (pointer-only 0.51, global SimCC 3.89). Oracle decoder math: all three decoders within
  **6.1e-5 norm1000** of GT (FP32 roundtrip; bin size 4.2–6.25).
- **Exact gradient flow**: FP64 central finite differences vs autograd agree to
  **2.5e-7 relative** (at init, 9 scalars) and **8.8e-6 relative** (gates open, 8 scalars).
  A SimCC-only loss (no pointer CE) still trains `q_proj`/`k_proj` through the marginal path
  (grad norms 0.58 / 0.30) — cross-fusion gradient flow confirmed. Patch tokens receive
  gradient (norm 0.32 full loss) — the v11 visual-token invariant holds.
- **Warm-start parity**: at init the zero-init learned paths are bitwise inert —
  `simcc == upsampled pointer marginals` with **max abs diff exactly 0.0**, so a pointer-only
  checkpoint warm-starts this head with zero behavior change. Their output-layer gradients are
  non-zero at step 0 (gates open after one optimizer step); gradients *into* the zero-init
  sub-networks (`proj.0`, `bin_emb_*`, `simcc_k/v`) are exactly zero at init by construction.
- **Marginal geometry**: ramp test reproduces the analytic `align_corners=False` mapping to
  **4.4e-16** (machine precision, FP64); a delta pointer distribution soft-argmaxes to the
  patch center within one bin.
- **Param count** (real config `d_model=2048`): **3,526,738** total
  (pointer_attn 1,048,576 · subpatch_mlp 1,049,346 · simcc_proj 1,038,544 · simcc_cross_attn 390,272).
- **CPU latency** (real config, B=1, 4 threads): forward **22.3 ms** mean, forward+loss 23.1 ms,
  forward+loss+backward 50.2 ms per sample.
- **Mask safety**: finite outputs under arbitrary `patch_mask` (incl. fully-dropped rows),
  exactly zero attention on dropped slots, total loss exactly 0 when every GT patch is dropped.
- **Zero GT peeking**: structural — head signatures accept only `act_hidden/patch_tokens/
  patch_mask/learned_paths` (signature-inspection test); targets exist only in the loss module.
  All test data is synthetic from fixed generator seeds; no real dataset rows or checkpoints read.

## Finding: dead output biases removed

All SimCC-consuming loss terms (Gaussian KL, soft-argmax coordinate loss, consistency) are
invariant to a **constant shift of the bin logits** (softmax shift-invariance: gradients sum to
zero across bins). A scalar per-axis output bias (`out_x.bias`) therefore receives identically
zero gradient forever (measured ~1e-17 at init). `out_x`/`out_y` now use `bias=False`
(2 params removed); `proj.2.bias` is kept because it is per-bin, not a constant shift.

## Recommendation for v12

**Adopt the cross-fusion head as the v12 grounding head, warm-started from the Stage-A pointer
checkpoint.** Rationale:

1. **Free fine resolution**: the marginal path adds 1000-bin SimCC readouts at zero parameter
   cost and zero init behavior change — v11 pointer checkpoints drop in unchanged.
2. **Sub-patch precision is real**: fused decode hits ~2 % of patch width on off-center synthetic
   icons; the windowed decode has zero global center-pull (the failure mode of naive global
   soft-argmax on multi-modal marginals).
3. **Gradient hygiene verified**: exact FD agreement, cross-fusion flow into the pointer branch,
   patch-token gradient invariant — unlike a decoupled SimCC aux head, this design cannot starve
   the visual tokens of gradient.
4. **Cost is modest**: +2.48 M params over the pointer branch alone (~3.53 M total) and ~22 ms
   CPU forward at B=1 — acceptable for Stage-A scale; the cross-attention `[1000, 1008]` matrices
   dominate FLOPs, so keep `simcc_dim=64`.
5. **Watch-items for the v12 integration run**: (a) tune `w_cons` — the consistency tie pulls the
   SimCC expectation toward the pointer center-of-mass and can bias fine decode if over-weighted
   (default 0.25 vs `w_coord` 0.5 worked in the overfit test); (b) the marginal path alone cannot
   represent within-patch position — within-patch refinement comes from `sub_xy` window centering
   plus the learned paths, so keep both `w_sub` and `w_coord` non-zero; (c) decode with
   `decode_fused_norm1000` at eval, not the global SimCC soft-argmax.
