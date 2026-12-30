# v12_06 — Leave-One-Application-Out (LOAO) CV of GroundCascade Gating

**Job:** `v12_06_ff_cv_loao_app` · **Category:** executioner v12_lab (`foveafocus_cv`, $0 CU, CPU-only)
**Data:** `foveafocus_v10_per_sample.jsonl` — 1,581 real ScreenSpot-Pro rows, 26 applications, 48 fields (read-only v10 probe output)
**Artifacts:** `loao_cv.py` (module) · `test_module.py` (20/20 PASS, 0.5 s) · `metrics.json` · `cv_results.json` (full per-fold detail) · `test_report.json`

---

## 1. Protocol (strict, zero-leakage)

**LOAO grouped by `application`:** 26 folds. In each fold the held-out application is
completely excluded from training; gate hyper-parameters are grid-searched on the
remaining 25 apps only, frozen, then evaluated on the unseen app. Every row is tested
exactly once; train/test are disjoint per fold (unit-tested, incl. a spy test proving
tuners never receive held-out rows).

**Zero GT peeking (structural):** policies consume only a `Features` dataclass built
from an explicit allowlist of inference-time signals (pairwise prediction distances
`dist_s1_fovea1/foveac/rigid035`, `dist_rigid035_foveac`, `s1_entropy_norm`,
`s1_peak_conf`, `s1_peak_margin_r1`, cluster metadata). GT-derived fields
(`*_hit_*`, `*_err_*`, proximity/recall flags) live in a separate `Outcome` dataclass
and never enter policy inputs — unit-tested by perturbing outcomes and asserting
decisions are unchanged. The oracle-union baseline and the per-app oracle-tau
diagnostic are GT-dependent by definition and used **only** as evaluation ceilings.

**Tuning objective (per fold, train rows only):** maximize train hits; tie-break by
more saved conditional calls, then ascending parameter values (fully deterministic,
no RNG anywhere — repeated runs are byte-identical, unit-tested).

**Grids:** `tau ∈ {5, 10, 15, 25, 40, 60, 80, 120, 200, 400}` (norm-1000 units);
`min_votes ∈ {1, 2}`; entropy split fixed at `e_split = 0.475` (spec Q3/Q4 boundary,
deliberately not tuned).

## 2. Strategies compared (all training-free, 0 learned params)

| Strategy | Gate rule (accept pass-2 answer, skip rigid035 call) | Tunable params/fold | Cost model (pass calls) |
|---|---|---|---|
| `fixed_tau` | accept `foveac` iff `dist_s1_foveac ≤ tau`, else escalate to `rigid035` | 1 (`tau`) | 2 + escalate (s1 + foveac [+ rigid035]) |
| `entropy_tau` | accept `foveac` iff `dist_s1_foveac ≤ tau(e)`, `tau(e) = tau_low` if `e < 0.475` else `tau_high` | 2 (`tau_low`, `tau_high`) | 2 + escalate |
| `agreement_voting` | votes `v_fc = dist_s1_foveac ≤ tau`, `v_f1 = dist_s1_fovea1 ≤ tau`; if `v_fc + v_f1 ≥ min_votes` accept the agreeing view (`foveac` preferred), else escalate to `rigid035` | 2 (`tau`, `min_votes`) | 3 + escalate (s1 + fovea1 + foveac [+ rigid035]) |

**Formulas.** Cascade accuracy for a fold: `acc = (1/n) Σ_i hit(accepted_i)` where
`accepted_i = foveac` if `d_i ≤ tau_i` else `rigid035` (fixed/entropy), with
`d_i = dist_s1_foveac,i` and `tau_i = tau` or `tau(e_i)`. Calls saved:
`calls_saved_frac = 1 − escalate_frac` (fraction of conditional rigid035 calls
skipped — matches the probe's definition). Latency estimate:
`latency_est_ms_p50 = 14.87 ms/pass × mean_calls` (14.87 ms = spec's Loom/HRX p50
single-pass budget). Error metric: mean center error (norm-1000) of the accepted
variant. Macro metrics weight each of the 26 apps equally; micro metrics pool all
1,581 rows.

**Validation:** all spec anchors reproduce exactly on full data — GroundCascade
tau=15/25/40 → 619/613/606 hits (39.15%/38.77%/38.33%, 24.5%/37.0%/46.2% calls
saved); s1=223, fovea1=563, foveac=557, rigid035=609, oracle union=681 hits.

## 3. Results (26-fold LOAO, macro = equal weight per unseen app)

| Strategy | Macro test acc | Std across apps | Micro test acc | Mean train acc | Calls saved | Mean passes | Latency est | Mean err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **fixed_tau** (tuned) | **0.3795** | 0.1828 | **0.3915** | 0.3915 | 24.2% | 2.76 | ~41.0 ms | 216.6 |
| entropy_tau (tuned) | 0.3778 | 0.1820 | 0.3903 | 0.3915 | 24.8% | 2.75 | ~40.9 ms | 216.6 |
| agreement_voting (tuned) | 0.3789 | 0.1827 | 0.3909 | 0.3909 | 22.5% | 3.77 | ~56.1 ms | 216.6 |
| rigid035 only (baseline) | 0.3729 | 0.1803 | 0.3852 | — | 0% | 2.00 | ~29.7 ms | — |
| fixed tau=15 (spec point) | 0.3795 | 0.1828 | 0.3915 | — | 24.5% | 2.76 | ~41.0 ms | — |
| fixed tau=25 / tau=40 | 0.3744 / 0.3704 | 0.185 / 0.181 | 0.3877 / 0.3833 | — | 37.0% / 46.2% | 2.63 / 2.54 | ~39.2 / ~37.8 ms | — |
| oracle union R∪FC (ceiling) | 0.4182 | 0.1786 | 0.4307 | — | — | 3.00 | ~44.6 ms | — |

### Finding 1 — Fixed tau=15 generalizes perfectly; the gate hyperparameter does not overfit
`tau=15` was the **unique** train-fold optimum in **26/26 folds** (zero ties), and the
LOAO-tuned micro test accuracy is **0.391524 = exactly 619/1581**, identical to the
spec's global tau=15 operating point. Mean train acc (0.391505) ≈ micro test acc →
**zero measurable hyperparameter overfitting**. The +0.012 "macro gap" is a
weighting artifact (equal-app macro vs row-pooled micro), not tuning overfit.

### Finding 2 — Entropy-conditioned tau adds nothing and adds risk
In **25/26 folds** the tuner collapsed to `tau_low = tau_high = 15` (i.e., plain fixed
tau) — entropy does not modulate the optimal agreement threshold. In the one deviating
fold (quartus train set, a 3/26 tie case) it picked `(25, 15)` via the saved-calls
tie-break and **lost −4.45 pp** on the unseen app (0.4444 vs 0.4889) while saving more
calls (60.0% vs 44.4%) — a textbook overfit tradeoff. Net: macro 0.3778 < fixed 0.3795,
largest generalization gap (+0.0137). Low-entropy rows are far more accurate (53% vs
18% at tau=15) but their *optimal tau* is the same.

### Finding 3 — Disagreement-agreement voting is dominated
`(tau=15, min_votes=2)` was the **unique** optimum in 26/26 folds — consensus of both
foveated views is required; single-view agreement is not trustworthy enough to skip
the rigid crop. Accuracy matches fixed tau (macro 0.3789 vs 0.3795) but costs
**3.77 passes (~56.1 ms) vs 2.76 (~41.0 ms)** — +37% latency for −0.06 pp. Dominated
on every axis; e.g. blender fold: 0.3944 vs 0.4085 at 3.65 vs 2.63 passes.

### Finding 4 — Variance across apps dwarfs strategy choice
Per-app test accuracy spans **10.4% (solidworks) → 84.0% (eviews)**: std ≈ 0.183,
spread 0.736, CV ≈ 0.48 — **identical for all three strategies**. Strategy choice moves
macro accuracy by < 0.2 pp; app identity moves it by 73 pp. The gate is not the
bottleneck for unseen-app generalization; the underlying per-app difficulty is.

**Worst-case unseen apps (identical bottom-5 for all three strategies):**

| App | Test acc | n | Profile |
|---|---:|---:|---|
| solidworks | 10.4% | 77 | CAD, dense tiny icons |
| inventor | 12.9% | 70 | CAD |
| illustrator | 12.9% | 31 | vector UI, tiny icons |
| autocad | 17.6% | 34 | CAD |
| android_studio | 18.8% | 80 | IDE, dense toolbars |

Best unseen apps: eviews 84.0%, word 72.6%, matlab 67.7%, powerpoint 62.2%,
photoshop 54.9%. The worst five are all CAD/dense-pro apps — consistent with the
spec's data-starvation diagnosis (v10 saw ~0 true Windows/pro-desktop bboxes).

### Finding 5 — App-adaptive tau has a low ceiling and is unpredictable
GT-dependent oracle diagnostic (each app's best tau picked on its own labels — upper
bound only): macro **0.3925 vs 0.3795 (+1.30 pp)**, micro 0.4054 vs 0.3915 (+1.40 pp).
Yet the oracle taus scatter across the whole grid (5→200; 10 apps prefer tau=5, 2
prefer 120–200) with no pattern learnable from other apps — 24/26 apps "prefer" a
different tau, but LOAO tuning cannot predict which. Per-app tau adaptation is not
worth it; a single global tau=15 captures ~97% of the oracle gain.

### Finding 6 — Remaining headroom is in the views, not the gate
Oracle union (rigid035 ∪ foveac) reaches 43.07% micro / 41.82% macro — the gate leaves
~3.9 pp micro on the table, but closing it requires better pass-2 predictions
(the v11 blueprint's baked-in FoveaFocus/InnerZoom training), not a smarter gate.

## 4. Recommendation for v12

1. **Ship the fixed-tau GroundCascade gate with `tau = 15` (norm-1000).** It is the
   unique LOAO optimum in 26/26 folds, reproduces 39.15% micro / 37.95% macro on
   unseen apps, saves 24.2% of rigid035 calls (~41.0 ms p50-est vs ~44.6 ms for the
   3-pass oracle), and shows zero hyperparameter overfitting. Do not ship
   entropy-conditioned tau (no gain, one observed −4.45 pp fold regression) or
   multi-view voting (+37% latency, no accuracy gain).
2. **Keep tau global, not per-app.** Oracle per-app tau caps at +1.3 pp and is
   unpredictable across apps; per-app adaptation would overfit.
3. **Spend v12 effort on the worst-case apps, not the gate.** solidworks/inventor/
   illustrator/autocad/android_studio (10–19% unseen-app acc) drive the 0.18 std.
   Prioritize CAD/dense-pro desktop data (Windows/Aria-UI/GUI-360 packs per the v11
   blueprint Pillar 0) and tiny-icon readability (baked-in FoveaFocus warp aug,
   `alpha_eff = 8.0·K`) — these attack the 73 pp app spread directly.
4. **If latency budget allows a 3rd pass always (~44.6 ms), prefer running rigid035
   unconditionally on high-entropy rows only if a future view improves them** —
   today high-entropy rows score ~18% regardless of gate, so escalation policy there
   is nearly irrelevant; re-evaluate after v11-style view training lands.
5. **Re-run this LOAO harness** (`python loao_cv.py`) on v11/v12 per-sample probes to
   re-validate tau=15 under the new views; the harness is deterministic and
   leakage-safe by construction (20/20 unit tests).

## 5. Reproduction

```bash
cd ./training/v12_lab/v12_06_ff_cv_loao_app
./training/.venv/bin/python test_module.py   # 20/20 PASS, exit 0
./training/.venv/bin/python loao_cv.py        # ~4 s, writes cv_results.json + metrics.json
```

Pure stdlib (no numpy/torch needed), no GPU/NPU, no network, no writes outside this
directory. Full per-fold parameters, train/test stats, and per-app baseline
accuracies are in `cv_results.json`; condensed quantitative metrics in `metrics.json`.
