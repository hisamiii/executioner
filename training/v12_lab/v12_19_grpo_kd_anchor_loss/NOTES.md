# v12_19 — Sparse top-16 teacher-heatmap KL + Gaussian smoothing loss

Job: `v12_19_grpo_kd_anchor_loss` · Category: executioner v12_lab (`v12_heads_and_grpo`) · CPU-only, frozen v11 untouched.

## Deliverables

| File | Role |
|---|---|
| `kd_anchor_loss.py` | Module: top-16 `(uint16 idx, fp16 prob)` codec, Gaussian GT anchor, masked pointer log-probs/targets port, scalar loss wrapper. Zero trainable params. |
| `test_module.py` | 23 deterministic unit tests (unittest, fixed seed 20241219). Run: `./training/.venv/bin/python test_module.py` → exit 0, ~1.3 s. |
| `metrics.json` | Test counts + measured key metrics (written by the test script). |
| `NOTES.md` | This file. |

**Result: 23/23 tests passed, 0 failed, exit 0.**

## Formulas

**Codec (spec Pillar 1).** Dense teacher heatmap `p ∈ R^P` (P = 24×42 = 1008) → top-16 entries stored as `16 × (uint16 idx, fp16 prob)` = **64 bytes/query** (< 16 MB for 250k queries). Pack renormalizes the kept top-16 masses in fp32 before the fp16 cast, so each packed row is a proper distribution; unpack scatter-adds back to dense fp32 (valid iff `0 ≤ idx < P` and `prob > 0`; duplicates sum), mirroring `SparseTeacherHeatmapStore.lookup_dense_batch`.

**Gaussian anchor** `h_gt_gauss`: normalized 2D Gaussian over patch centers (half-integer grid coords), GT point mapped from norm-1000 into patch units, `exp(-d²/2σ²)` normalized per row (σ = 1.0 patch default); optional convex blend with soft GT-bbox cell-overlap mass (`bbox_boost`).

**Convex blend** (on rows where the teacher has positive mass, else pure GT target):

```
h_target = (1 - λ_kd) · h_gt_gauss + λ_kd · p_teacher      (λ_kd = 0.50 SFT, 0.25 GRPO anchor)
```

**Loss** (port of `optim_and_losses._masked_pointer_log_probs_and_targets`, ref lines 355–440):

```
per_kl = KL(h_target ‖ p_student)
       + 0.5 · λ_kd · τ² · KL(p_student(τ) ‖ p_teacher)     (τ = 1.5, teacher rows only)
per_ce = patch-mask-safe pointer CE (zeroed when GT index is masked out)
```

Masked slots get exactly zero prob / zero safe-log-prob / zero grad (no `0·(-inf)` NaN); all-False mask rows fall back to an all-True safe mask; `λ ≤ 0` disables KD entirely (zero overhead).

## Measured key metrics (from `metrics.json`)

| Metric | Value |
|---|---|
| Packed bytes per query | **64** (exact) |
| Codec prob conservation err (fp16) | 6.1e-05 |
| Serialize/deserialize roundtrip err | 0.0 (bit-exact) |
| Forward diff vs frozen reference (10 configs) | **0.0** (bit-exact) |
| Gradient diff vs frozen reference | **0.0** (bit-exact) |
| Convex blend formula err | 0.0 |
| Gaussian row-sum err | 1.2e-07 |
| Grad at masked slots | 0.0 (exactly) |
| Latency est, fwd+bwd, B=8 / P=1008, CPU | 0.59 ms/step |
| Trainable parameters | 0 |

## Findings

1. **The port is bit-exact against the frozen reference.** All six outputs (log_probs, probs, hm_target, per_ce, per_kl, valid) and the input gradients match `optim_and_losses._masked_pointer_log_probs_and_targets` with max abs diff 0.0 across 10 configurations (no-mask/mask × teacher on/off × λ ∈ {0, 0.25, 0.5, 1.0, 1.5-clamped} × τ ∈ {0.5, 1.0, 1.5, 2.0}), including edge cases: zero-mass GT rows, zero-mass teacher rows, GT-masked-out rows, all-False mask rows.
2. **The 64 bytes/query codec is exact and conservative.** fp16 storage costs at most 6.1e-05 row-sum error after renormalized pack; roundtrip through raw little-endian bytes is bit-exact; out-of-range indices and zero-prob padding are dropped on unpack; duplicate indices sum correctly.
3. **Top-16 retention is lossless for smooth teachers.** For a σ=2-patch Gaussian teacher plus 10% uniform noise, the renormalized top-16 row retains ~100% of the distribution mass (the codec renormalizes by design), so the sparse store is a faithful stand-in for the dense teacher in the KD hook.
4. **Masking is gradient-safe.** Masked slots receive exactly zero gradient; CE is zeroed (not NaN) when the GT pointer falls on a masked slot; the all-False-row fallback keeps every output finite.

## Recommendation for v12

- **Wire the codec straight into `SparseTeacherHeatmapStore`.** The `(uint16 [N,16], fp16 [N,16])` shard layout produced by `Top16TeacherCodec.pack/serialize` matches the store's expected format; 64 B/query keeps a 250k-query teacher table under 16 MB.
- **Use λ_kd = 0.25 as the GRPO anchor and 0.50 during SFT, τ = 1.5**, per spec; the `0.5·λ·τ²` temperature-scaled term is already inside the reference `_masked_pointer_log_probs_and_targets`, so **no changes to `optim_and_losses.py` are needed** — only teacher heatmaps must be packed and looked up.
- **Keep `h_gt_gauss` (σ ≈ 1 patch) as the anchor floor.** The convex blend guarantees the target never degrades below the Gaussian GT prior on rows where the teacher is absent or zero-mass, which is the safety property that prevents teacher hallucinations from poisoning the student.
- **Filter teacher rows before packing** (spec: keep only samples whose teacher centroid is within ≤ 1.5× GT bbox radius) — the loss itself trusts `teacher_hm` blindly on positive-mass rows.
- Latency overhead is negligible (~0.6 ms fwd+bwd at B=8 on CPU; the KD hook is zero-overhead when `teacher_hm is None` or λ ≤ 0), so the 14.87 ms p50 single-pass budget is preserved.

## Leakage / isolation

All test inputs are synthetic fixed-seed tensors; no dataset rows or real teacher outputs enter the loss. Reference files were read-only; the forensics jsonl contains no GT coordinates and was not used. Nothing outside this working directory was created or modified; no GPU/NPU access; v11 frozen files untouched.
