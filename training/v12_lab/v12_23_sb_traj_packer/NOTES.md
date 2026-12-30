# v12_23 — Multi-step trajectory packer & near-duplicate leakage filter

**Job:** `v12_23_sb_traj_packer` · **Category:** executioner v12_lab (`stage_b_jury`, $0 CU, CPU-only) · **Date:** 2026-12-22
**Deliverables:** `traj_packer.py` (module), `test_module.py` (50/50 PASS, exit 0, ~0.5 s), `metrics.json`, `NOTES.md`
**Scope discipline:** all writes confined to this job dir; `schema.py`, the v10 forensics files, and all frozen `v11` files treated as strictly read-only; zero GPU/NPU access.

---

## 1. What was built

`traj_packer.py` — deterministic (no wall-clock, no unseeded randomness, sorted outputs) toolkit for `helix-exec-v1` trajectories (aligned with `training/schema.py`):

| Subsystem | API | Guarantees |
| --- | --- | --- |
| Episode boundary verification | `verify_episode_boundaries`, `check_cursor_transitions`, `find_duplicate_episodes`, `verify_packs` | contiguous `step_idx` 0..N-1; non-decreasing `timestamp_ms`; exactly one terminal transition (`done`/`escalate`) at the final step; keyframe steps carry `padded_tokens=208`; dirty steps carry 32/64/96/128 and may only reference keyframes seen at earlier steps (no forward refs); `dirty_bbox_px` within viewport; `checklist_cursor` in range; soft warnings for cursor-vs-transition mismatches; duplicate `traj_id` / `(task_id, goal)` detection |
| Screenshot dedup | `sha256_bytes/file/array`, `perceptual_hash`, `fingerprint_image`, `deduplicate_images` | exact groups by SHA-256; near-dup clusters (union-find) by 64-bit pHash + mean-luma gate; order-invariant reports |
| Split leakage checking | `SplitRecord`, `check_split_leakage`, `assign_app_folds`, `verify_folds_disjoint` | disjoint apps / task_ids / normalized goals / SHA-256 screenshots / pHash near pairs across train↔val; deterministic app-disjoint strict-CV folds |
| Token-budget packing | `estimate_text/step/trajectory_tokens`, `pack_token_budget`, `verify_packs`, `Pack` | first-fit-decreasing, order-invariant, episodes never fragmented, over-budget episodes returned as overflow, pack integrity re-verifiable |

## 2. Formulas

**Perceptual hash (64-bit pHash, pure NumPy, no PIL):**
1. Grayscale (BT.601): $g = 0.299R + 0.587G + 0.114B$
2. Bilinear resize to $32\times32$ (align_corners=False mapping)
3. Orthonormal 2D DCT-II: $F = C\,G\,C^\top$, with $C[k,n] = \alpha_k \cos\!\big(\tfrac{\pi k (2n+1)}{64}\big)$, $\alpha_0=\sqrt{1/32}$, $\alpha_{k>0}=\sqrt{2/32}$
4. Keep top-left $8\times8$ low-frequency block (64 coeffs); bit $i = \mathbb{1}[F_i > \operatorname{median}(F)]$

**Near-duplicate rule:** images $a,b$ are near-dups iff
$$d_H(h_a, h_b) = \operatorname{popcount}(h_a \oplus h_b) \le \tau = 8 \quad\textbf{and}\quad |\bar{\ell}_a - \bar{\ell}_b| \le 12$$
The mean-luma gate is load-bearing: constant-color images collide under pHash alone (measured: gray 50 vs gray 200 → $d_H = 0$) but differ by 150 luma, so the gate rejects them.

**Token cost model (deterministic heuristic):**
$$\text{cost}_{\text{step}} = \text{padded\_tokens} + \big\lceil \tfrac{\text{chars(note + slots + type\_slot)}}{4} \big\rceil, \qquad \text{cost}_{\text{traj}} = \text{tokens(goal)} + \sum \text{tokens(checklist)} + \sum_{\text{steps}} \text{cost}_{\text{step}}$$
`chars/4` is a placeholder for a real tokenizer — swap in the v12 tokenizer before production packing (see §4).

**Packing:** first-fit decreasing over trajectories sorted by $(-\text{cost}, \text{traj\_id})$; place into the lowest-id pack with remaining capacity, else open a new pack. Utilization $= \text{total\_tokens} / \text{budget\_tokens}$.

**Strict-CV folds:** sort unique apps → shuffle with `random.Random(seed)` → deal round-robin into $k$ folds ⇒ every app in exactly one fold, deterministic per seed.

## 3. Findings (measured, see `metrics.json`)

- **Tests:** 50/50 PASS, exit 0, ~0.5 s wall on CPU (limit was <10 s).
- **pHash separability around $\tau=8$:** Gaussian noise $\sigma \le 5$ (re-encode simulation) → max $d_H = 2$ (mean 0.2); 1-px shift → $d_H = 6$; 10 distinct synthetic scenes → min pairwise $d_H = 22$. Comfortable margin on both sides; zero false positives on distinct images.
- **SHA-256 vs pHash complementarity (demonstrated):** a noised re-encode has a *different* SHA-256 (exact check misses it, `sha_overlap = []`) but $d_H \le 2$ (pHash catches it). Byte-exact dups are caught by SHA-256. Both layers are required.
- **Leakage detection on intentionally leaked synthetic splits:** 5/5 leak types detected — app overlap, exact-SHA screenshot overlap, near-pHash overlap (that SHA misses), normalized-goal overlap, task_id overlap → **TPR = 1.0**; clean split → **0 findings (FPR = 0.0)**.
- **Real-data integration (read-only `foveafocus_v10_per_sample.jsonl`):** 1,581 rows, 26 apps → 5 app-disjoint folds (sizes 352/329/279/315/306), verified pairwise disjoint; train (1,275) vs val (306, apps: illustrator, inventor, vivado, vmware, word) passes `check_split_leakage`; copying one val record (`vivado`) into train is flagged. Split check on 1,581 records: 0.24 ms.
- **Episode boundary verification:** 10/10 synthetic cases classified correctly (1 valid + 9 invalid: non-contiguous idx, early terminal, missing terminal, timestamp decrease, forward keyframe ref, keyframe token rule, dirty-tier token rule, bbox out of viewport, cursor out of range).
- **Packing:** 12 synthetic episodes at budget 600 → 9 packs, mean utilization **0.869**, max **0.983**, min 0.678, 0 overflow; order-invariant under input shuffle; 200 episodes pack in ~1.2 ms; `verify_packs` catches corrupted episodes and double-packing.
- **Latency estimates (this CPU):** fingerprint (SHA-256 + pHash + luma) ≈ **2.8 ms per 384×384 keyframe** → ~28 s per 10k images; packing ≈ 1.2 ms / 200 episodes; split check ≈ 0.24 ms / 1,581 records.

## 4. Limitations

- pHash near-dup scan is $O(n^2)$ pairwise — fine to ~10k images; for 100k+ block candidates by pHash prefix (e.g., top-16 bits) before hamming.
- pHash collides on near-constant-color images; mitigated by the luma gate, but truly adversarial near-dups (e.g., heavy crops) may need a second descriptor (color histogram) in v12.
- `chars/4` text-token estimate is a heuristic; real packing budgets need the actual v12 tokenizer.
- PNG decode is intentionally out of scope (no PIL dependency): callers decode screenshots and pass arrays; `sha256_file` works on raw file bytes for exact file-level dedup.
- Field-level schema validation (slots keys, HID ranges, etc.) stays in `schema.validate_step`/`validate_trajectory`; this module owns *boundary/cross-episode* invariants — run both in CI.

## 5. Recommendation for v12

1. **Wire this in as a pre-pack gate in `pack_v12_datamaxx.py`:** fingerprint every screenshot (SHA-256 + pHash + luma) at ingest; drop exact dups, cluster near-dups (keep one representative per cluster, preferring oracle-verified episodes); abort the pack if `check_split_leakage(train, val)` is not `ok`.
2. **Enforce app-disjoint splits by construction:** build train/val with `assign_app_folds` (seeded, logged) rather than per-sample random splits — the v10 forensics show app mixture is the dominant generalization factor, so leakage here silently inflates eval.
3. **Keep defaults $\tau=8$, luma tol 12** (validated margins: near-dups ≤2–6, distinct ≥22); log the hamming histogram on first real corpus to re-tune if the distribution shifts.
4. **Run `verify_episode_boundaries` + `verify_packs` as CI checks** on every packed shard; episodes must never be fragmented across packs (overflow list instead).
5. **Replace `chars/4` with the real tokenizer** for budget packing, and target mean utilization ≥ 0.90 (FFD already hits 0.87–0.98 on synthetic mixes).
6. **Scale path:** at ~2.8 ms/image fingerprinting, 250k screenshots ≈ 12 min single-core — trivially parallelizable by shard; add pHash-prefix blocking before exceeding ~50k images per dedup pass.
