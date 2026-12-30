# v12_11 — InnerZoomPointerHead (L10/L14/L18, r=128, zero-init parity)

Job: `v12_11_head_innerzoom_gated` · Category: `v12_heads_and_grpo` · CPU-only, frozen v11 untouched.

## Deliverables

| File | Purpose |
| --- | --- |
| `innerzoom_head.py` | Self-contained module: `PointerAttentionHead` (base), `InnerZoomPointerHead` (spec head), mid-layer tap capture hooks, act/patch state extraction, deep-supervision aux loss. Type hints + docstrings throughout; torch + stdlib only. |
| `test_module.py` | Deterministic plain-assert test suite (no pytest). Run: `./training/.venv/bin/python test_module.py` → 10/10 PASS, exit 0, ~0.4 s wall; writes `metrics.json`. |
| `metrics.json` | Exact required keys; all quantitative results from the actual run. |
| `NOTES.md` | This file. |

## Spec implemented (V10_FORENSICS_AND_V11_SPEC.md lines 135–147)

For taps $l \in \{10, 14, 18\}$ (full_attention outputs), $D = 2048$, $r = 128$, $P$ visual patches:

$$a^{(l)} = \mathrm{softmax}\!\left(\frac{(W_q^{(l)} h^{(l)}_{\text{act}})(W_k^{(l)} V^{(l)})^\top}{\sqrt{128}}\right) \in \mathbb{R}^{P}, \qquad e^{(l)} = a^{(l)} V^{(l)} \in \mathbb{R}^{D}$$
$$\tilde{h}_{\text{act}} = h^{(23)}_{\text{act}} + \gamma_h \cdot \mathrm{MLP}_{\text{fuse}}\big([e^{(10)}; e^{(14)}; e^{(18)}]\big)$$
$$\text{logits}_{\text{final}} = \text{logits}^{(23)}(\tilde{h}_{\text{act}}) + \sum_{l} \alpha_l \, \text{logits}^{(l)}, \qquad L_{\text{aux}} = 0.15 \cdot \overline{\mathrm{CE}(\text{logits}^{(l)}, \text{ptr\_idx})}_{l \in \{14, 18\}}$$

`gamma_h` (scalar) and `alpha_l` (per-tap) are learned gates **initialized to exactly 0.0**. The module mirrors the frozen v11 reference (`train_executioner.py::InnerZoomPointerHead`) parameter-for-parameter — identical names (`iz_q_projs`, `iz_k_projs`, `iz_fuse_mlp`, `iz_gamma_h`, `iz_alpha_l`) and shapes — so v11 warm-start bundles load with zero key changes. The aux-loss function matches the frozen `stage_a_grpo.py` wiring exactly (per-layer sample-weighted CE, mean over present aux layers, × 0.15).

## Verified results (from `metrics.json`)

- **Zero-init parity (exact):** with gates at 0, outputs are **bitwise identical** (max abs diff = 0.0) to the base `PointerAttentionHead` — with/without patch mask, with an all-False mask row, and with/without mid-layer taps. Also **bitwise identical to the frozen v11 reference** in `train_executioner.py` with weights copied (small dims × 4 configs incl. nonzero gates, and real dims D=2048/P=1008): max abs diff = 0.0 everywhere.
- **Gradient flow:** at exact step 0 the main loss trains **only the gates** (`gamma_h` grad 0.057, `alpha_l` grad 0.129); the closed gates mathematically block the evidence path (tap-projection and fuse-MLP grads exactly 0.0). Adding the aux loss drives the **L14/L18** tap projections (grads 0.017–0.034) while **L10's projections stay at exactly 0.0** (not aux-supervised, gates closed). With gates open, **every** `iz_*` parameter and **every tapped mid-layer input state** (L10/L14/L18 `h_act` and `V`) receives nonzero gradient.
- **Aux loss:** matches a manual spec computation to 0.0 abs err; L10 correctly excluded; missing-layer, empty-dict, and sample-weight (zero-row) paths verified.
- **Params (real dims):** total head 4,459,463 = base 2,360,195 + InnerZoom-extra **2,099,268** (matches the analytical formula exactly).
- **Latency (CPU, 2 threads, B=1, D=2048, P=1008):** base head 7.5 ms, full InnerZoom 20.9 ms, overhead 13.4 ms — functional verification only. Analytical InnerZoom overhead = 800,624,544 MACs = **1.601 GFLOP/sample**; meeting the spec's **< 0.35 ms** overhead budget needs ≈ **4.58 TFLOPS** effective (0.80 ms @ 2 TFLOPS, 0.32 ms @ 5 TFLOPS) — an accelerator (Loom/HRX) target, not a CPU one.

## Finding 1 — the spec's "~1.2M params" is inconsistent with its own formula

The spec MD states "Lightweight Cross-Layer Evidence State (~1.2M params total)", but its own formula uses **per-layer** $W_q^{(l)}, W_k^{(l)}$ at $D{=}2048, r{=}128$, which costs $3 \times 2 \times 2048 \times 128 = 1{,}572{,}864$ for the projections alone — already over budget before the fuse MLP. Reconciliation (real dims, 3 taps, fuse_hidden=64):

| Variant | InnerZoom-extra params | Notes |
| --- | --- | --- |
| Per-layer $W_q^{(l)}/W_k^{(l)}$ (spec formula; **implemented**, mirrors frozen v11 reference) | **2,099,268** | 1,572,864 projections + 526,400 fuse MLP + 4 gates |
| Layer-**shared** $W_q/W_k$ (superscript read as application site) | 1,050,692 | 524,288 projections + 526,400 fuse + 4 gates |
| Shared $W_q/W_k$ + fuse_hidden=80 | 1,181,780 | ≈ the spec's "~1.2M" |

**Recommendation for v12:** keep the implemented per-layer variant for v11 warm-start checkpoint compatibility (identical `iz_*` keys/shapes). If a hard ~1.2M export budget exists for Loom/HRX, switch to shared $W_q/W_k$ with `fuse_hidden≈80` (1.18M) — the spec formulas are unchanged, but `iz_*` keys must be re-initialized (base head weights still load via `strict=False`).

## Finding 2 — gradient starvation at exact step 0 (by design, with one gap)

Because both gates start at exactly 0, the main loss cannot train the tap projections or the fuse MLP at step 0 — only `gamma_h`/`alpha_l` receive gradient, which is what opens the gates after the first optimizer step. The deep-supervision aux loss (L14/L18) is what immediately trains those two taps' projections. **Gap:** L10 is tapped but *not* aux-supervised, so its projections (and the fuse MLP) receive exactly zero gradient until the gates open. This is harmless after step 1, but if v12 wants all three taps learning from step 0, either add L10 to `aux_layers` or warm the gates with a tiny nonzero init (e.g. 1e-3) at the cost of breaking exact step-0 parity.

## Leakage / isolation

All tests use synthetic tensors from seeded `torch.Generator`s only — no GT labels, no ScreenSpot-Pro/foveafocus rows, no train/eval split is read anywhere, so zero GT peeking and zero train-test leakage hold by construction. `train_executioner.py` / `stage_a_grpo.py` were used read-only (import + formula comparison) and never modified. All writes stayed inside `v12_lab/v12_11_head_innerzoom_gated`; `HIP_VISIBLE_DEVICES=""` and `NPUVK_DISABLE=1` were respected (CPU-only, torch 2.16.0+cpu).

## Recommendation for v12

Adopt `InnerZoomPointerHead` as implemented (bitwise step-0 parity with the base pointer head and with the frozen v11 reference is verified, so warm-starting from `v10_grpo`/`v11` is safe). Wire it with the aux loss at 0.15 on L14/L18 exactly as in `stage_a_grpo.py`; consider adding L10 to the aux layers (Finding 2). Budget the head at 2.10M extra params (or 1.05–1.18M with shared projections if the export budget is hard, Finding 1) and ~1.6 GFLOP/sample overhead, which meets the < 0.35 ms spec budget only on ≥ ~4.6 TFLOPS effective accelerator throughput — validate on Loom/HRX before relying on the latency claim.
