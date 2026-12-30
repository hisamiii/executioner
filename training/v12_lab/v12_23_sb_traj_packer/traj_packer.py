"""Deterministic trajectory packer & near-duplicate leakage filter (v12_23, stage_b_jury).

Subsystems (all deterministic: no wall-clock, no unseeded randomness, sorted output):

1. **Episode boundary verification** — validates ``helix-exec-v1`` trajectories
   (see ``training/schema.py``): contiguous ``step_idx``, non-decreasing
   timestamps, exactly one terminal transition (``done``/``escalate``) at the
   final step, keyframe reference integrity (a non-keyframe step may only
   reference a keyframe seen at an earlier step), Loom 32-token alignment of
   ``padded_tokens`` (208 for keyframes, 32/64/96/128 for dirty crops), dirty
   bbox bounds, and checklist-cursor range. A softer
   :func:`check_cursor_transitions` reports cursor/state-transition
   inconsistencies as warnings.

2. **Screenshot dedup** — exact dedup via SHA-256 over raw bytes (files) or
   over ``shape + dtype + bytes`` (arrays), plus near-dup dedup via a 64-bit
   perceptual hash (pHash): grayscale -> bilinear 32x32 -> orthonormal 2D
   DCT-II -> top-left 8x8 low-frequency coefficients -> median threshold.
   Two images are near-duplicates when ``hamming(phash_a, phash_b) <= tau``
   **and** ``|mean_luma_a - mean_luma_b| <= luma_tol`` (the luma gate kills
   the classic pHash constant-color collision). Pure NumPy, no PIL required;
   callers decode PNGs with their image library of choice and pass arrays.

3. **Train/val app-disjoint split checking** — :func:`check_split_leakage`
   enforces, across two splits: disjoint ``app_name`` sets, disjoint
   ``task_id``s, disjoint normalized goal texts, zero shared SHA-256
   screenshot hashes, and zero cross-split pHash near-duplicate pairs.
   :func:`assign_app_folds` builds deterministic app-disjoint folds
   (GroupKFold-style strict CV) from a seeded shuffle of the sorted app list.

4. **Token-budget packing** — deterministic token cost model
   (``padded_tokens`` + ``ceil(chars / 4)`` text estimate per step, plus
   goal/checklist text per trajectory) and first-fit-decreasing packing into
   fixed-budget packs. Episodes are never fragmented; over-budget episodes
   are reported as overflow instead of being split.

Zero GT peeking: every function operates only on caller-supplied inputs
(images, app names, goal text, step fields). No eval labels, GT bboxes, or
checkpoint files are read anywhere in this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ---- Constants aligned with training/schema.py (helix-exec-v1) ----
KEYFRAME_TOKENS = 208  # FULL_KEYFRAME_TOKENS: 384x384 global (144) + 256x256 fovea (64)
DIRTY_TIER_TOKENS: tuple[int, ...] = (32, 64, 96, 128)  # Loom 32-token-aligned dirty tiers
TERMINAL_TRANSITIONS: tuple[str, ...] = ("done", "escalate")
CURSOR_DELTA_RULES: Mapping[str, int] = {
    # expected checklist_cursor delta between step i and step i+1, by the
    # state_transition taken at step i ("stay"/"retry" hold, etc.)
    "stay": 0,
    "retry": 0,
    "advance_checklist": 1,
    "backtrack": -1,
}

# ---- Dedup defaults ----
PHASH_GRID = 32  # DCT input grid (32x32)
PHASH_LOWFREQ = 8  # top-left 8x8 low-frequency block -> 64 bits
PHASH_BITS = PHASH_LOWFREQ * PHASH_LOWFREQ
DEFAULT_PHASH_THRESHOLD = 8  # max hamming distance for near-duplicates (of 64 bits)
DEFAULT_LUMA_TOL = 12.0  # max |mean luma| difference (0-255 scale) for near-dups

# ---- Token cost model ----
CHARS_PER_TOKEN = 4.0  # deterministic heuristic; swap for a real tokenizer in v12


# ===========================================================================
# 1. Hashing primitives
# ===========================================================================

def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of raw bytes (exact-duplicate identity)."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Stream-hash a file's raw bytes; identical bytes -> identical digest."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    """Hash an array as ``shape + dtype + C-order bytes`` (well-defined identity)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.shape).encode("utf-8"))
    h.update(a.dtype.str.encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Popcount of XOR — bit distance between two perceptual hashes."""
    return (int(hash_a) ^ int(hash_b)).bit_count()


# ===========================================================================
# 2. Perceptual hash (64-bit pHash, DCT-II, pure NumPy)
# ===========================================================================

@lru_cache(maxsize=8)
def _dct_matrix(n: int) -> np.ndarray:
    """Orthonormal DCT-II matrix C[k, n] = a_k * cos(pi * k * (2n+1) / (2N))."""
    k = np.arange(n)[:, None]
    n_idx = np.arange(n)[None, :]
    c = np.cos(np.pi * k * (2.0 * n_idx + 1.0) / (2.0 * n))
    c *= math.sqrt(2.0 / n)
    c[0, :] = math.sqrt(1.0 / n)
    c.flags.writeable = False
    return c


def _to_grayscale(arr: np.ndarray) -> np.ndarray:
    """Convert (H,W) | (H,W,1) | (H,W,3) | (H,W,4) to float64 grayscale (H,W)."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 2:
        return a
    if a.ndim == 3 and a.shape[2] == 1:
        return a[:, :, 0]
    if a.ndim == 3 and a.shape[2] >= 3:
        # ITU-R BT.601 luma; alpha channel (if any) is ignored.
        return 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    raise ValueError(f"unsupported image shape: {a.shape}")


def _resize_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Deterministic bilinear resize (align_corners=False coordinate mapping)."""
    in_h, in_w = img.shape
    if (in_h, in_w) == (out_h, out_w):
        return img
    ys = np.clip((np.arange(out_h) + 0.5) * (in_h / out_h) - 0.5, 0.0, in_h - 1.0)
    xs = np.clip((np.arange(out_w) + 0.5) * (in_w / out_w) - 0.5, 0.0, in_w - 1.0)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = img[np.ix_(y0, x0)] * (1.0 - wx) + img[np.ix_(y0, x1)] * wx
    bot = img[np.ix_(y1, x0)] * (1.0 - wx) + img[np.ix_(y1, x1)] * wx
    return top * (1.0 - wy) + bot * wy


def perceptual_hash(arr: np.ndarray) -> int:
    """Compute the 64-bit pHash of an image array.

    Pipeline: grayscale -> bilinear resize to 32x32 -> orthonormal 2D DCT-II
    (F = C @ G @ C^T) -> top-left 8x8 low-frequency block -> bit i is 1 iff
    coefficient i exceeds the median of all 64 coefficients. Identical images
    give distance 0; small perturbations give small distances; the DC
    coefficient is included (it is almost always above the median, so bit 63
    is stable and carries little information — exact identity is SHA-256's job).
    """
    gray = _to_grayscale(arr)
    small = _resize_bilinear(gray, PHASH_GRID, PHASH_GRID)
    c = _dct_matrix(PHASH_GRID)
    coeffs = (c @ small @ c.T)[:PHASH_LOWFREQ, :PHASH_LOWFREQ].ravel()
    median = float(np.median(coeffs))
    bits = (coeffs > median).astype(np.uint8)
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def mean_luma(arr: np.ndarray) -> float:
    """Mean grayscale value (0-255 scale) used as the near-dup luma gate."""
    return float(np.mean(_to_grayscale(arr)))


@dataclass(frozen=True)
class ImageFingerprint:
    """Identity + perceptual fingerprint of one screenshot."""

    item_id: str
    sha256: str
    phash: int
    luma: float


def fingerprint_image(item_id: str, arr: np.ndarray) -> ImageFingerprint:
    """Compute the full fingerprint (SHA-256 + pHash + luma) of an image array."""
    return ImageFingerprint(
        item_id=item_id,
        sha256=sha256_array(arr),
        phash=perceptual_hash(arr),
        luma=mean_luma(arr),
    )


# ===========================================================================
# 3. Deduplication (exact SHA-256 groups + near-dup pHash clusters)
# ===========================================================================

@dataclass
class DedupReport:
    """Result of :func:`deduplicate_images`. All groups sorted deterministically."""

    exact_groups: list[list[str]] = field(default_factory=list)  # >1 member, same SHA-256
    near_groups: list[list[str]] = field(default_factory=list)  # union-find pHash clusters >1
    near_pairs: list[tuple[str, str, int]] = field(default_factory=list)  # (id_a, id_b, hamming)
    n_unique_exact: int = 0  # distinct SHA-256 digests
    n_unique_near: int = 0  # distinct near-dup clusters

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact_groups": self.exact_groups,
            "near_groups": self.near_groups,
            "near_pairs": [list(p) for p in self.near_pairs],
            "n_unique_exact": self.n_unique_exact,
            "n_unique_near": self.n_unique_near,
        }


def deduplicate_images(
    fingerprints: Sequence[ImageFingerprint],
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
    luma_tol: float = DEFAULT_LUMA_TOL,
) -> DedupReport:
    """Group screenshots into exact (SHA-256) and near-duplicate (pHash) clusters.

    Near-dup link rule: ``hamming(phash_a, phash_b) <= phash_threshold`` AND
    ``|luma_a - luma_b| <= luma_tol``. Clusters are connected components
    (union-find) over links, so a chain of near-dups collapses into one group.
    Iteration order is sorted by ``(sha256, item_id)`` and all outputs are
    sorted, making the report invariant to input ordering. Pairwise scan is
    O(n^2); for >100k images, block candidates by phash prefix first.
    """
    fps = sorted(fingerprints, key=lambda f: (f.sha256, f.item_id))
    report = DedupReport()

    # Exact groups by SHA-256.
    by_sha: dict[str, list[str]] = {}
    for f in fps:
        by_sha.setdefault(f.sha256, []).append(f.item_id)
    report.n_unique_exact = len(by_sha)
    report.exact_groups = sorted(
        (sorted(members) for members in by_sha.values() if len(members) > 1),
        key=lambda g: g[0],
    )

    # Near-dup union-find over pHash + luma links.
    parent = list(range(len(fps)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    near_pairs: list[tuple[str, str, int]] = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            d = hamming_distance(fps[i].phash, fps[j].phash)
            if d <= phash_threshold and abs(fps[i].luma - fps[j].luma) <= luma_tol:
                union(i, j)
                near_pairs.append((fps[i].item_id, fps[j].item_id, d))
    report.near_pairs = sorted(near_pairs, key=lambda p: (p[2], p[0], p[1]))

    clusters: dict[int, list[str]] = {}
    for i, f in enumerate(fps):
        clusters.setdefault(find(i), []).append(f.item_id)
    multi = [sorted(m) for m in clusters.values() if len(m) > 1]
    report.near_groups = sorted(multi, key=lambda g: g[0])
    report.n_unique_near = len(clusters)
    return report


# ===========================================================================
# 4. Episode boundary verification (helix-exec-v1)
# ===========================================================================

def verify_episode_boundaries(traj: Mapping[str, Any]) -> list[str]:
    """Hard boundary checks for one trajectory dict. Returns error strings ([] = valid).

    Enforced rules:
      * ``steps`` is a non-empty list with contiguous ``step_idx`` 0..N-1.
      * ``timestamp_ms`` is non-decreasing across steps.
      * Exactly one terminal transition (``done``/``escalate``), at the last step.
      * Keyframe steps: ``padded_tokens == 208`` and a non-empty ``keyframe`` path.
      * Non-keyframe steps: ``padded_tokens`` in {32, 64, 96, 128} and their
        ``keyframe`` reference must name a keyframe seen at an earlier step
        (no forward references — this is what keeps packed episodes decodable).
      * ``dirty_bbox_px`` within the ``viewport`` bounds.
      * ``checklist_cursor`` within ``[0, len(checklist)]``.
    """
    errs: list[str] = []
    steps = traj.get("steps")
    if not isinstance(steps, list) or len(steps) == 0:
        return ["steps must be a non-empty list"]
    viewport = traj.get("viewport") or [0, 0]
    vw, vh = int(viewport[0]), int(viewport[1])
    checklist = traj.get("checklist") or []
    n = len(steps)
    seen_keyframes: set[str] = set()
    prev_ts = -math.inf

    for i, step in enumerate(steps):
        tag = f"step {i}"
        if step.get("step_idx") != i:
            errs.append(f"{tag}: non-contiguous step_idx={step.get('step_idx')!r}")
        ts = step.get("timestamp_ms")
        if not isinstance(ts, (int, float)) or ts < prev_ts:
            errs.append(f"{tag}: timestamp_ms not non-decreasing: {ts!r}")
        else:
            prev_ts = ts

        st = step.get("state_transition")
        if st in TERMINAL_TRANSITIONS and i != n - 1:
            errs.append(f"{tag}: terminal transition {st!r} before final step")
        if i == n - 1 and st not in TERMINAL_TRANSITIONS:
            errs.append(f"{tag}: final step must be terminal {TERMINAL_TRANSITIONS}, got {st!r}")

        is_kf = step.get("is_keyframe")
        ptok = step.get("padded_tokens")
        kf = step.get("keyframe")
        if is_kf:
            if ptok != KEYFRAME_TOKENS:
                errs.append(f"{tag}: keyframe padded_tokens must be {KEYFRAME_TOKENS}, got {ptok!r}")
            if not kf:
                errs.append(f"{tag}: keyframe step missing keyframe path")
            else:
                seen_keyframes.add(str(kf))
        else:
            if ptok not in DIRTY_TIER_TOKENS:
                errs.append(f"{tag}: dirty-tier padded_tokens must be in {DIRTY_TIER_TOKENS}, got {ptok!r}")
            if kf and str(kf) not in seen_keyframes:
                errs.append(f"{tag}: keyframe reference {kf!r} not seen at an earlier step")

        bbox = step.get("dirty_bbox_px")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x0, y0, x1, y1 = (int(v) for v in bbox)
            if not (0 <= x0 <= x1 <= vw and 0 <= y0 <= y1 <= vh):
                errs.append(f"{tag}: dirty_bbox_px {bbox} out of viewport {(vw, vh)}")
        else:
            errs.append(f"{tag}: dirty_bbox_px must be 4 ints, got {bbox!r}")

        cur = step.get("checklist_cursor")
        if not isinstance(cur, int) or not (0 <= cur <= len(checklist)):
            errs.append(f"{tag}: checklist_cursor {cur!r} out of [0,{len(checklist)}]")

    return errs


def check_cursor_transitions(traj: Mapping[str, Any]) -> list[str]:
    """Soft warnings: checklist_cursor delta vs the previous step's state_transition.

    ``advance_checklist`` should move the cursor +1 (unless already at the
    end), ``backtrack`` -1 (unless at 0), ``stay``/``retry`` 0. Terminal
    transitions are handled by :func:`verify_episode_boundaries`.
    """
    warns: list[str] = []
    steps = traj.get("steps") or []
    checklist_len = len(traj.get("checklist") or [])
    for i in range(len(steps) - 1):
        st = steps[i].get("state_transition")
        if st not in CURSOR_DELTA_RULES:
            continue
        cur_a = steps[i].get("checklist_cursor")
        cur_b = steps[i + 1].get("checklist_cursor")
        if not isinstance(cur_a, int) or not isinstance(cur_b, int):
            continue
        expected = CURSOR_DELTA_RULES[st]
        delta = cur_b - cur_a
        if st == "advance_checklist" and cur_a >= checklist_len:
            expected = 0  # already at end; holding is legal
        if st == "backtrack" and cur_a == 0:
            expected = 0  # already at start; holding is legal
        if delta != expected:
            warns.append(
                f"step {i}: transition {st!r} implies cursor delta {expected:+d}, got {delta:+d}"
            )
    return warns


def find_duplicate_episodes(
    trajs: Sequence[Mapping[str, Any]],
) -> dict[str, list[list[str]]]:
    """Cross-episode duplicate detection: repeated ``traj_id`` and repeated
    ``(task_id, normalized goal)`` pairs. Returns sorted groups with >1 member."""
    def norm_goal(g: Any) -> str:
        return " ".join(str(g or "").lower().split())

    by_id: dict[str, list[str]] = {}
    by_task_goal: dict[tuple[str, str], list[str]] = {}
    for t in trajs:
        tid = str(t.get("traj_id"))
        by_id.setdefault(tid, []).append(tid)
        key = (str(t.get("task_id") or ""), norm_goal(t.get("goal")))
        by_task_goal.setdefault(key, []).append(tid)
    return {
        "duplicate_traj_ids": sorted(g for g in (sorted(v) for v in by_id.values()) if len(g) > 1),
        "duplicate_task_goals": sorted(
            (sorted(v) for v in by_task_goal.values() if len(v) > 1), key=lambda g: g[0]
        ),
    }


# ===========================================================================
# 5. Train/val app-disjoint split checking & strict-CV folds
# ===========================================================================

def normalize_goal(goal: Any) -> str:
    """Normalize goal text for leak comparison: lowercase, collapse whitespace."""
    return " ".join(str(goal or "").lower().split())


@dataclass
class SplitRecord:
    """One episode/sample as seen by the split checker.

    ``screen_sha256`` / ``screen_phash`` / ``screen_luma`` hold one entry per
    screenshot referenced by the episode (keyframes + dirty crops), aligned by
    index. Empty tuples disable the corresponding leakage check.
    """

    record_id: str
    app_name: str
    task_id: str = ""
    goal: str = ""
    screen_sha256: tuple[str, ...] = ()
    screen_phash: tuple[int, ...] = ()
    screen_luma: tuple[float, ...] = ()

    @classmethod
    def from_trajectory(
        cls,
        traj: Mapping[str, Any],
        image_fps: Mapping[str, ImageFingerprint] | None = None,
    ) -> "SplitRecord":
        """Build a record from a helix-exec-v1 trajectory dict.

        ``image_fps`` maps screenshot relative paths (``keyframe`` /
        ``dirty_bbox_crop`` fields) to their fingerprints; paths missing from
        the mapping are skipped. Pass ``None`` to disable screenshot checks.
        """
        shas: list[str] = []
        phashes: list[int] = []
        lumas: list[float] = []
        if image_fps:
            for step in traj.get("steps") or []:
                for key in ("keyframe", "dirty_bbox_crop"):
                    ref = step.get(key)
                    if ref and str(ref) in image_fps:
                        fp = image_fps[str(ref)]
                        shas.append(fp.sha256)
                        phashes.append(fp.phash)
                        lumas.append(fp.luma)
        return cls(
            record_id=str(traj.get("traj_id")),
            app_name=str(traj.get("app_name") or ""),
            task_id=str(traj.get("task_id") or ""),
            goal=str(traj.get("goal") or ""),
            screen_sha256=tuple(shas),
            screen_phash=tuple(phashes),
            screen_luma=tuple(lumas),
        )


@dataclass
class SplitLeakageReport:
    """Result of :func:`check_split_leakage`. ``ok`` is True iff every list is empty."""

    n_train: int = 0
    n_val: int = 0
    app_overlap: list[str] = field(default_factory=list)
    task_id_overlap: list[str] = field(default_factory=list)
    goal_overlap: list[str] = field(default_factory=list)
    sha_overlap: list[dict[str, Any]] = field(default_factory=list)
    phash_near_pairs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (
            self.app_overlap
            or self.task_id_overlap
            or self.goal_overlap
            or self.sha_overlap
            or self.phash_near_pairs
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "app_overlap": self.app_overlap,
            "task_id_overlap": self.task_id_overlap,
            "goal_overlap": self.goal_overlap,
            "sha_overlap": self.sha_overlap,
            "phash_near_pairs": self.phash_near_pairs,
        }


def check_split_leakage(
    train: Sequence[SplitRecord],
    val: Sequence[SplitRecord],
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD,
    luma_tol: float = DEFAULT_LUMA_TOL,
) -> SplitLeakageReport:
    """Check two splits for train/val leakage. Returns a full report.

    Checks (any hit makes ``ok`` False):
      * app overlap: shared ``app_name`` (breaks app-disjoint evaluation),
      * task_id overlap and normalized-goal overlap (same task in both splits),
      * SHA-256 overlap: byte-identical screenshot in both splits,
      * pHash near pairs: cross-split screenshot pairs with
        ``hamming <= phash_threshold`` and ``|luma diff| <= luma_tol``
        (catches re-encodes / crops / mild noise that SHA-256 misses).

    The pHash scan is O(n_train * n_val * shots); block by phash prefix for
    very large splits. All outputs sorted for determinism.
    """
    rep = SplitLeakageReport(n_train=len(train), n_val=len(val))

    train_apps = {r.app_name for r in train}
    val_apps = {r.app_name for r in val}
    rep.app_overlap = sorted(train_apps & val_apps)

    train_tasks = {r.task_id for r in train if r.task_id}
    val_tasks = {r.task_id for r in val if r.task_id}
    rep.task_id_overlap = sorted(train_tasks & val_tasks)

    train_goals = {normalize_goal(r.goal) for r in train if normalize_goal(r.goal)}
    val_goals = {normalize_goal(r.goal) for r in val if normalize_goal(r.goal)}
    rep.goal_overlap = sorted(train_goals & val_goals)

    # Exact screenshot overlap via SHA-256.
    val_sha: dict[str, list[str]] = {}
    for r in val:
        for s in r.screen_sha256:
            val_sha.setdefault(s, []).append(r.record_id)
    train_sha: dict[str, list[str]] = {}
    for r in train:
        for s in r.screen_sha256:
            train_sha.setdefault(s, []).append(r.record_id)
    for sha in sorted(set(train_sha) & set(val_sha)):
        rep.sha_overlap.append(
            {
                "sha256": sha,
                "train_ids": sorted(set(train_sha[sha])),
                "val_ids": sorted(set(val_sha[sha])),
            }
        )

    # Near-duplicate screenshot pairs via pHash + luma gate.
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for rt in train:
        if not rt.screen_phash:
            continue
        for rv in val:
            if not rv.screen_phash:
                continue
            for pt, lt in zip(rt.screen_phash, rt.screen_luma):
                for pv, lv in zip(rv.screen_phash, rv.screen_luma):
                    d = hamming_distance(pt, pv)
                    if d <= phash_threshold and abs(lt - lv) <= luma_tol:
                        key = (rt.record_id, rv.record_id)
                        cur = best.get(key)
                        if cur is None or d < cur["hamming"]:
                            best[key] = {
                                "train_id": rt.record_id,
                                "val_id": rv.record_id,
                                "hamming": d,
                                "luma_diff": round(abs(lt - lv), 4),
                            }
    rep.phash_near_pairs = [best[k] for k in sorted(best)]
    return rep


def assign_app_folds(
    records: Sequence[SplitRecord],
    n_folds: int,
    seed: int = 0,
) -> list[list[SplitRecord]]:
    """Deterministic app-disjoint folds (GroupKFold-style strict CV).

    Unique apps are sorted, shuffled with ``random.Random(seed)``, and dealt
    round-robin into ``n_folds`` folds, so every app appears in exactly one
    fold. Records within a fold are sorted by ``record_id``. Same input + same
    seed -> identical folds.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    apps = sorted({r.app_name for r in records})
    rng = random.Random(seed)
    rng.shuffle(apps)
    fold_of = {app: i % n_folds for i, app in enumerate(apps)}
    folds: list[list[SplitRecord]] = [[] for _ in range(n_folds)]
    for r in sorted(records, key=lambda r: r.record_id):
        folds[fold_of[r.app_name]].append(r)
    return folds


def verify_folds_disjoint(folds: Sequence[Sequence[SplitRecord]]) -> list[str]:
    """Return errors if any app appears in more than one fold ([] = strict CV ok).

    Multiple records of the same app within a single fold are expected and legal.
    """
    errs: list[str] = []
    seen: dict[str, int] = {}
    for fi, fold in enumerate(folds):
        for r in fold:
            if r.app_name in seen:
                if seen[r.app_name] != fi:
                    errs.append(f"app {r.app_name!r} in folds {seen[r.app_name]} and {fi}")
            else:
                seen[r.app_name] = fi
    return errs


# ===========================================================================
# 6. Token-budget packing (deterministic first-fit decreasing)
# ===========================================================================

def estimate_text_tokens(text: Any) -> int:
    """Deterministic text token estimate: ``ceil(chars / CHARS_PER_TOKEN)`` (min 1)."""
    s = str(text or "")
    if not s:
        return 0
    return max(1, math.ceil(len(s) / CHARS_PER_TOKEN))


def estimate_step_tokens(step: Mapping[str, Any]) -> int:
    """Step cost = visual ``padded_tokens`` + text tokens of note/slots/type_slot.

    Text parts (``note``, non-empty ``string_slots`` values, ``type_slot``) are
    joined with single spaces; empty parts contribute nothing.
    """
    visual = int(step.get("padded_tokens") or 0)
    parts = [str(step.get("note") or "")]
    slots = step.get("string_slots") or {}
    if isinstance(slots, Mapping):
        parts.extend(str(v) for v in slots.values() if str(v))
    if step.get("type_slot"):
        parts.append(str(step["type_slot"]))
    text = " ".join(p for p in parts if p)
    return visual + estimate_text_tokens(text)


def estimate_trajectory_tokens(traj: Mapping[str, Any]) -> int:
    """Trajectory cost = goal + checklist text + sum of per-step costs."""
    total = estimate_text_tokens(traj.get("goal"))
    for item in traj.get("checklist") or []:
        if isinstance(item, Mapping):
            total += estimate_text_tokens(item.get("text"))
    for step in traj.get("steps") or []:
        total += estimate_step_tokens(step)
    return total


@dataclass
class Pack:
    """One token-budget pack of whole episodes."""

    pack_id: int
    traj_ids: list[str] = field(default_factory=list)
    total_tokens: int = 0
    budget_tokens: int = 0

    @property
    def utilization(self) -> float:
        """Fraction of the token budget used (0..1; >1 only if over budget)."""
        return self.total_tokens / self.budget_tokens if self.budget_tokens else 0.0

    @property
    def over_budget(self) -> bool:
        return self.total_tokens > self.budget_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "traj_ids": list(self.traj_ids),
            "total_tokens": self.total_tokens,
            "budget_tokens": self.budget_tokens,
            "utilization": round(self.utilization, 4),
            "over_budget": self.over_budget,
            "n_episodes": len(self.traj_ids),
        }


def pack_token_budget(
    trajs: Sequence[Mapping[str, Any]],
    budget_tokens: int,
) -> tuple[list[Pack], list[str]]:
    """Pack whole trajectories into fixed-budget packs, first-fit decreasing.

    Trajectories are sorted by ``(-cost, traj_id)`` then placed into the first
    pack (lowest ``pack_id``) with enough remaining capacity; otherwise a new
    pack is opened. Episodes are never fragmented. A trajectory whose cost
    exceeds ``budget_tokens`` cannot fit anywhere and is returned in the
    overflow list (second return value) instead of being split. Output is
    invariant to input ordering.
    """
    if budget_tokens <= 0:
        raise ValueError("budget_tokens must be positive")
    costs = {str(t.get("traj_id")): estimate_trajectory_tokens(t) for t in trajs}
    order = sorted(costs, key=lambda tid: (-costs[tid], tid))
    packs: list[Pack] = []
    overflow: list[str] = []
    for tid in order:
        cost = costs[tid]
        if cost > budget_tokens:
            overflow.append(tid)
            continue
        placed = False
        for pack in packs:
            if pack.total_tokens + cost <= budget_tokens:
                pack.traj_ids.append(tid)
                pack.total_tokens += cost
                placed = True
                break
        if not placed:
            packs.append(
                Pack(
                    pack_id=len(packs),
                    traj_ids=[tid],
                    total_tokens=cost,
                    budget_tokens=budget_tokens,
                )
            )
    overflow.sort()
    return packs, overflow


def verify_packs(
    packs: Sequence[Pack],
    trajs_by_id: Mapping[str, Mapping[str, Any]],
    budget_tokens: int,
) -> list[str]:
    """Verify pack integrity: whole valid episodes, no double-packing, budget kept.

    Returns error strings ([] = ok). Checks that no trajectory appears in two
    packs, each pack's ``total_tokens`` equals the recomputed member cost sum,
    no pack exceeds ``budget_tokens``, and every packed episode passes
    :func:`verify_episode_boundaries` (episode boundaries survive packing).
    """
    errs: list[str] = []
    seen: dict[str, int] = {}
    for pack in packs:
        recomputed = 0
        for tid in pack.traj_ids:
            if tid in seen:
                errs.append(f"traj {tid!r} packed twice (packs {seen[tid]} and {pack.pack_id})")
            else:
                seen[tid] = pack.pack_id
            traj = trajs_by_id.get(tid)
            if traj is None:
                errs.append(f"pack {pack.pack_id}: unknown traj_id {tid!r}")
                continue
            recomputed += estimate_trajectory_tokens(traj)
            for e in verify_episode_boundaries(traj):
                errs.append(f"pack {pack.pack_id} traj {tid!r}: {e}")
        if recomputed != pack.total_tokens:
            errs.append(
                f"pack {pack.pack_id}: total_tokens {pack.total_tokens} != recomputed {recomputed}"
            )
        if pack.total_tokens > budget_tokens:
            errs.append(f"pack {pack.pack_id}: over budget {pack.total_tokens} > {budget_tokens}")
    return errs


# ===========================================================================
# 7. Small IO helper (JSONL)
# ===========================================================================

def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dicts (blank lines skipped)."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
