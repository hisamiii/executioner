# v12_24_sb_synth_gui_env — NOTES

**Job:** `v12_24_sb_synth_gui_env` · **Category:** executioner v12_lab / stage_b_jury · **CU:** $0 (CPU-only)
**Title:** Lightweight CPU synthetic desktop GUI episode simulator

## What was built

`synth_gui_env.py` (~1,460 lines, type-hinted, docstringed) — a deterministic,
pure-CPU synthetic desktop GUI environment. No X11, no GPU, no external assets:
scenes are rendered with numpy into `uint8 (H, W, 3)` frames using a built-in
3x5 bitmap font (59 glyphs) and 8x8 icon bitmaps (6 patterns, nearest-neighbor
scaled to 8/12/16 px).

Three artifacts per state:

1. **State snapshots** — RGB frames + stable 16-hex SHA-1 `frame_hash`.
2. **Ground-truth element trees** — every UI element with pixel bbox,
   norm-1000 center, role, text, and visibility/focus/checked state
   (`SynthGuiEnv.get_ground_truth`), the synthetic analogue of a CDP/DOM
   accessibility tree.
3. **Scripted oracle episodes** — deterministic action sequences recorded in
   the unified `helix-exec-v1` trajectory schema with provenance
   `procedural_headless_canvas` (on the schema allowlist). Every emitted
   episode passes the frozen `training/schema.py::validate_trajectory`.

Scene contents per seed: 1–3 overlapping windows, each with title bar, menu
bar (File/Edit/View/Help with dropdown items), toolbar with tiny icons, tab
strip (2–4 tabs), per-tab forms (labels + text inputs + checkbox + buttons),
status bar, plus a hidden modal dialog set (`dlg.*`) opened by Submit/About.

Four task types with Jury-checkable conditions and scripted oracles:
`fill_and_submit`, `menu_about`, `tab_button`, `toggle_checkbox`.

## Key formulas (byte-identical to `training/schema.py`, cross-validated)

- **Pixel ↔ norm-1000** (teacher-native `norm_0_1000` space):
  `n = (px / dim) * 1000`; inverse `px = (n / 1000) * dim`, clamped to
  `[0, dim-1]`. Cross-checked against `schema.px_to_norm1000` /
  `schema.norm1000_to_px`.
- **Dirty-bbox alignment** (`align_dirty_bbox`): pad pixel bbox to 32 px
  merged-patch multiples; raw merged tokens `M = gw * gh`; if `M > 128` →
  208-token full keyframe, else pad `M` up to a multiple of 32 (min 32).
  Cross-validated against `schema.align_dirty_bbox` on 204 random bboxes —
  exact dict equality.
- **HID bitmask**: identical 16-bit mapping to `schema.HID_BITS`
  (LMB = 1<<13, ENTER = 1<<9, …).
- **Reward**: `+1.0` per newly satisfied Jury condition, `+1.0` completion
  bonus when all hold, `-0.05` per invalid action.
- **Frame hash**: `sha1(frame.tobytes())[:16]` — regression-gate pinned.

## Measured results (from `metrics.json`, 29/29 tests pass, exit 0, ~3.4 s)

| Metric | Value |
|---|---|
| Oracle success rate (4 task types × 4 eval seeds) | 16/16 = 1.0 |
| Schema `validate_trajectory` pass rate | 16/16 = 1.0 |
| Negative control (do-nothing policy) | correctly fails Jury (score < 1.0) |
| Render latency (640×480) | ~4.5 ms/frame |
| Step latency (state mutation) | ~0.0004 ms |
| Full oracle episode (reset→task→steps→Jury) | ~54–90 ms |
| Elements per scene (20 seeds) | min 50 / mean 93.7 / max 146 |
| Toolbar icons < 25 px (tiny-target regime) | 100 % (sizes 8/12/16 px) |
| Unique frame hashes across 20 seeds | 20/20 (full diversity) |
| Learned parameters | 0 (fully procedural) |

## Determinism & leakage discipline

- All randomness from `random.Random(seed)`; same `(seed, actions)` →
  byte-identical frames and GT (tested). Known-answer frame/episode hashes
  pinned in `test_module.py` as a regression gate.
- **Zero GT peeking**: policies see only `observe()` (pixels, frame hash,
  goal text, checklist statuses, string slots) — a dedicated test asserts no
  `element_id`/`bbox`/`parent_id` anywhere in the observation payload. GT is
  served only via `get_ground_truth()` to the oracle and Jury verifier, which
  run in separate env instances. Oracle clicks resolve GT centers inside
  `env.step()`, never exposed to the policy surface.
- **Zero train/test leakage**: eval seeds (0, 7, 42, 123) are disjoint from
  metric-collection seeds (0–19, 100–107) and the task-RNG seed (107); every
  frame is hashed so divergence is detectable. Provenance is fully synthetic
  (`procedural_headless_canvas`) — no real-user data, no teacher distillation.

## Findings

1. **Tiny targets dominate.** 100 % of toolbar icons are < 25 px — exactly the
   regime where the v10 forensics (`V10_FORENSICS_AND_V11_SPEC.md`) showed
   ScreenSpot-Pro grounding failures concentrate. This env reproduces that
   failure mode synthetically at $0 CU.
2. **Schema conformance is exact, not approximate.** Coordinate conversion and
   dirty-bbox/token-tier logic match `schema.py` bit-for-bit, so episodes
   generated here can be mixed with real CDP trajectories in Stage B training
   without a domain gap in the *record format*.
3. **Modal dialogs create a clean invalid-action signal.** Clicks outside an
   open modal are flagged invalid and penalized (−0.05), giving the Jury a
   sharp, checkable error surface.
4. **Cheap enough for mass generation.** ~54–90 ms per complete verified
   episode on one CPU core → ~40k–65k episodes/hour/core, no GPU.

## Recommendation for v12

1. **Use this env as the Stage B policy/Jury smoke-test and regression gate.**
   Before any expensive real-data run, require: oracle success = 1.0 on all
   task types, schema validation = 1.0, and negative-control policies scoring
   < 1.0. Any drift fails fast in ~3 s.
2. **Mix synthetic episodes into Stage B training at a small ratio** (e.g.
   5–10 %) with provenance `procedural_headless_canvas` to regularize grounding
   on tiny < 25 px targets — the known v10 weakness — without touching frozen
   v11 assets.
3. **Extend task types before scaling seeds.** Highest-value additions:
   menu-navigation chains (multi-level), dialog-cancel recovery paths
   (DAgger-style `simulated_misclick` / `popup_interruption` perturbations,
   both already in the schema's `PERTURBATION_TYPES`), and drag/scroll
   interactions. More seeds of the same 4 tasks add little signal diversity.
4. **Keep the pinned-hash regression gate.** When rendering intentionally
   changes, regenerate pins deliberately; never let them drift silently —
   silent frame drift would invalidate every cached trajectory hash.
