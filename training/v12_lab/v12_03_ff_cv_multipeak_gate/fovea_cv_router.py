#!/usr/bin/env python3
"""Strict 5-fold CV evaluation of cluster-count-aware fovea routing policies.

Job: ``v12_03_ff_cv_multipeak_gate`` (executioner ``v12_lab`` / ``foveafocus_cv``,
$0 CU, CPU-only). Frozen ``v11`` files are never touched; the only data input is
the read-only per-sample probe dump
``results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl`` (n=1,581 real
ScreenSpot-Pro rows produced by ``probes/probe_v10_foveafocus.py``).

Routing problem
---------------
Four candidate "arms" (prediction heads) per sample:

==  ========  ==================================  ===================
arm hit key   meaning                             extra cost
==  ========  ==================================  ===================
s1  s1_hit_unified        pass-1 unified pointer (already computed)   0 calls
rigid035  p2_035_hit_uni  pass-2 rigid 0.35x crop pointer             1 call
fovea1  p2_fovea1_hit_uni pass-2 FoveaFocus top-1 density warp        1 call + warp
foveac  p2_foveac_hit_uni pass-2 FoveaFocus cluster density warp      1 call + warp
==  ========  ==================================  ===================

A routing policy observes only GT-free features derived from model outputs,

* ``fovea_num_clusters`` - number of macro peak clusters (1..3) found by
  ``cluster_peaks_norm01`` on the pass-1 heatmap,
* ``fovea_reused_top1`` - True when the single cluster centroid coincides with
  the pass-1 top-1 prediction (then foveac reuses fovea1's output exactly),
* ``dist_s1_fovea1`` / ``dist_s1_foveac`` - Euclidean distance (norm-1000 px)
  between the pass-1 pointer and the pass-2 fovea pointers,

and chooses one arm per sample. Policy quality is measured by strict 5-fold
cross-validation: every sample is scored exactly once, out-of-fold (OOF), by a
policy fitted on the other four folds only.

Leakage guarantees (enforced by construction and by unit tests)
---------------------------------------------------------------
1. Features never touch ground truth: cluster counts/centroids come from NMS
   peaks of the pass-1 attention heatmap; distances are between model
   predictions. No GT bbox, area, or hit flag is an input feature.
2. Hit flags are used only as (a) training targets inside the training folds
   of each split and (b) final OOF scoring. Fold assignment is a fixed-seed
   shuffle of sample indices, independent of labels and features.
3. Every fitted quantity (per-cell arm win rates, backoff tables, tree split
   thresholds, leaf arm choices, best-single-arm selection) is estimated on
   training folds only.
4. Q1..Q5 quintile boundaries derive from the GT-free ``s1_entropy_norm``
   feature only (same chunking as the v10 probe).
5. ``test_module.py`` proves OOF predictions on a held-out fold are identical
   when that fold's labels are flipped (label-flip invariance).

Determinism: fixed fold seed, fixed policy hyper-parameters, stable sorts with
explicit tie-breakers, no wall-clock or RNG use inside fitting. Stdlib only.
"""

from __future__ import annotations

import json
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Job constants
# ---------------------------------------------------------------------------

JOB_ID = "v12_03_ff_cv_multipeak_gate"
SUBCAT = "foveafocus_cv"
TITLE = "5-fold CV cluster-count-aware routing policy"

DATA_PATH = Path(
    "./training/results/"
    "stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
)
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"

# Routing arms and their per-sample hit keys in the probe dump.
ARMS: tuple[str, ...] = ("s1", "rigid035", "fovea1", "foveac")
ARM_HIT_KEY: dict[str, str] = {
    "s1": "s1_hit_unified",
    "rigid035": "p2_035_hit_uni",
    "fovea1": "p2_fovea1_hit_uni",
    "foveac": "p2_foveac_hit_uni",
}
# Cost model: (extra forward passes, extra image-warp ops) per routed sample.
# s1 is already computed by pass 1; every pass-2 arm costs one extra forward
# pass, and the two fovea arms additionally need a density-warp of the image
# (rigid035 is a plain crop). Used for tie-breaking and latency estimates.
ARM_COST: dict[str, tuple[int, int]] = {
    "s1": (0, 0),
    "rigid035": (1, 0),
    "fovea1": (1, 1),
    "foveac": (1, 1),
}
# Nominal p50 single-pass latency of the LFM3-VL-2B student (ms), taken from
# the v11 blueprint spec; used only for the latency *estimate* column.
NOMINAL_PASS_LATENCY_MS = 14.87

# GT-free conditioning features (the only policy inputs).
FEATURE_KEYS: tuple[str, ...] = (
    "fovea_num_clusters",
    "fovea_reused_top1",
    "dist_s1_fovea1",
    "dist_s1_foveac",
)
ENTROPY_KEY = "s1_entropy_norm"
REQUIRED_KEYS: tuple[str, ...] = (
    ("idx", ENTROPY_KEY) + FEATURE_KEYS + tuple(ARM_HIT_KEY.values())
)

# Strict CV protocol.
N_FOLDS = 5
FOLD_SEED = 20251222

# Binned-router hyper-parameters (fixed a priori, identical across folds).
DIST_EDGES: tuple[float, ...] = (0.0, 25.0, 75.0, 150.0, 300.0, math.inf)
MIN_CELL_COUNT = 20
MAX_CLUSTER_BUCKET = 3

# Greedy policy-tree hyper-parameters (fixed a priori).
TREE_MAX_DEPTH = 3
TREE_MIN_LEAF = 40
TREE_MAX_THRESHOLDS = 24
COST_DELTA_PP = 2.0

# Hand-designed reference gate thresholds (a priori, from the v10 spec's
# published GroundCascade tau sweep; NOT tuned on this data).
HAND_TAU_AGREE = 15.0
HAND_TAU_MULTI = 150.0

LEAKAGE_CHECK = (
    "Routing features (fovea_num_clusters, fovea_reused_top1, dist_s1_fovea1, "
    "dist_s1_foveac) are computed exclusively from model outputs: cluster "
    "counts/centroids come from NMS peaks of the pass-1 heatmap and distances "
    "are between pass-1/pass-2 predictions; no ground-truth bbox, area, or hit "
    "flag is ever an input feature. Hit flags are used only as (a) training "
    "targets inside the 4 training folds of each CV split and (b) final "
    "out-of-fold scoring. Fold assignment is a fixed-seed (20251222) shuffle "
    "of sample indices, independent of all labels and features. Every fitted "
    "quantity (per-cell arm win rates, backoff tables, tree split thresholds, "
    "leaf arm choices, best-single-arm selection) is estimated on training "
    "folds only, and each sample is predicted exactly once by a policy that "
    "never saw its label. Q1..Q5 quintile boundaries derive from the GT-free "
    "s1_entropy_norm feature only (same chunking as the v10 probe). "
    "test_module.py::test_no_leakage_label_flip_invariance proves that OOF "
    "predictions on a held-out fold are bit-identical when that fold's labels "
    "are flipped, and test_no_leakage_train_labels_do_matter confirms the "
    "policies are genuinely label-sensitive on their training folds."
)


# ---------------------------------------------------------------------------
# Data loading and feature extraction
# ---------------------------------------------------------------------------


def load_records(path: Path = DATA_PATH) -> list[dict[str, Any]]:
    """Load the read-only per-sample JSONL dump and validate required keys.

    Args:
        path: JSONL file with one probe record per line.

    Returns:
        List of record dicts in file order (``idx`` ascending in the dump).

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        ValueError: if a line is not valid JSON or misses a required key.
    """
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {path}")
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            missing = [k for k in REQUIRED_KEYS if k not in rec]
            if missing:
                raise ValueError(f"line {lineno}: missing keys {missing}")
            records.append(rec)
    if not records:
        raise ValueError(f"no records loaded from {path}")
    return records


@dataclass(frozen=True)
class Features:
    """GT-free routing features for one sample.

    Attributes:
        clusters: ``fovea_num_clusters`` (>=1).
        reused_top1: ``fovea_reused_top1`` (foveac reuses fovea1 output).
        dist_s1_fovea1: |s1_ptr - fovea1_ptr| in norm-1000 px.
        dist_s1_foveac: |s1_ptr - foveac_ptr| in norm-1000 px.
    """

    clusters: int
    reused_top1: bool
    dist_s1_fovea1: float
    dist_s1_foveac: float

    @classmethod
    def from_record(cls, rec: Mapping[str, Any]) -> "Features":
        """Build features from a probe record, validating types and ranges."""
        clusters = int(rec["fovea_num_clusters"])
        reused = bool(rec["fovea_reused_top1"])
        d_f1 = float(rec["dist_s1_fovea1"])
        d_fc = float(rec["dist_s1_foveac"])
        if clusters < 1:
            raise ValueError(f"fovea_num_clusters must be >= 1, got {clusters}")
        if d_f1 < 0.0 or d_fc < 0.0:
            raise ValueError("distances must be non-negative")
        return cls(clusters=clusters, reused_top1=reused, dist_s1_fovea1=d_f1, dist_s1_foveac=d_fc)

    def vector(self) -> tuple[float, float, float, float]:
        """Numeric feature vector used by the policy tree (fixed order)."""
        return (
            float(self.clusters),
            1.0 if self.reused_top1 else 0.0,
            self.dist_s1_fovea1,
            self.dist_s1_foveac,
        )

    def dist(self, key: str) -> float:
        """Return one of the two distance features by record key name."""
        if key == "dist_s1_fovea1":
            return self.dist_s1_fovea1
        if key == "dist_s1_foveac":
            return self.dist_s1_foveac
        raise ValueError(f"unknown distance feature: {key}")


def hit_of(rec: Mapping[str, Any], arm: str) -> bool:
    """Ground-truth hit flag of ``arm`` on ``rec`` (scoring/training only)."""
    return bool(rec[ARM_HIT_KEY[arm]])


# ---------------------------------------------------------------------------
# Strict CV fold assignment and quintile strata
# ---------------------------------------------------------------------------


def assign_folds(n: int, n_folds: int = N_FOLDS, seed: int = FOLD_SEED) -> list[int]:
    """Deterministic, label-independent, balanced fold assignment.

    A fixed-seed shuffle of the sample indices is dealt round-robin into
    ``n_folds`` folds, so fold sizes differ by at most one and the assignment
    depends only on ``(n, n_folds, seed)`` - never on labels or features.

    Args:
        n: number of samples.
        n_folds: number of folds (>= 2).
        seed: PRNG seed (fixed constant in this job).

    Returns:
        List of length ``n`` with the fold id (0-based) of each sample.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    if n < 0:
        raise ValueError("n must be >= 0")
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    folds = [0] * n
    for rank, idx in enumerate(order):
        folds[idx] = rank % n_folds
    return folds


def entropy_quintiles(records: Sequence[Mapping[str, Any]]) -> list[int]:
    """Q1..Q5 strata by ``s1_entropy_norm`` (Q1 = lowest entropy).

    Replicates the v10 probe exactly: indices are sorted by entropy (stable,
    so ties keep file order) and chunked as ``[(q*n)//5 : ((q+1)*n)//5)``.
    The stratification uses only the GT-free entropy feature, never labels.

    Args:
        records: probe records.

    Returns:
        List of quintile ids 1..5, one per record.
    """
    n = len(records)
    order = sorted(range(n), key=lambda i: float(records[i][ENTROPY_KEY]))
    quintile = [0] * n
    for q in range(5):
        lo = (q * n) // 5
        hi = ((q + 1) * n) // 5
        for i in order[lo:hi]:
            quintile[i] = q + 1
    return quintile


# ---------------------------------------------------------------------------
# Routing policies
# ---------------------------------------------------------------------------


def _arm_sort_key(arm: str) -> tuple[tuple[int, int], str]:
    """Deterministic tie-break: cheaper arm first, then name ascending."""
    return (ARM_COST[arm], arm)


def select_arm(
    hit_counts: Mapping[str, int],
    total: int,
    cost_delta_pp: float = 0.0,
) -> str:
    """Pick the arm with the best train hit rate, with cost-aware tie-break.

    Args:
        hit_counts: per-arm hit counts on the training subset.
        total: number of training samples in the subset.
        cost_delta_pp: if > 0, any arm within this many percentage points of
            the best hit rate is eligible and the cheapest eligible arm wins
            (latency-aware leaf/cell selection).

    Returns:
        The selected arm name. Ties break by (extra calls, warp ops, name).
    """
    if total <= 0:
        raise ValueError("select_arm requires total > 0")
    rates = {a: hit_counts.get(a, 0) / total for a in ARMS}
    best_rate = max(rates.values())
    threshold = best_rate - cost_delta_pp / 100.0
    eligible = [a for a in ARMS if rates[a] >= threshold - 1e-12]
    return min(eligible, key=_arm_sort_key)


class RouterPolicy(ABC):
    """Interface for arm-routing policies.

    A policy is fitted on training-fold records only (``fit``) and then maps
    GT-free ``Features`` to an arm name (``predict``). ``param_count`` reports
    the number of learned values (thresholds, cell assignments, ...).
    """

    name: str = "base"

    @abstractmethod
    def fit(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Fit the policy on training-fold records (labels allowed here)."""

    @abstractmethod
    def predict(self, feats: Features) -> str:
        """Route one sample described by GT-free features to an arm."""

    @abstractmethod
    def param_count(self) -> int:
        """Number of learned parameters (0 for hand-fixed rules)."""


class FixedArmPolicy(RouterPolicy):
    """Always route to one fixed arm (reference baseline, no fitting)."""

    def __init__(self, arm: str) -> None:
        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.arm = arm
        self.name = f"fixed:{arm}"

    def fit(self, records: Sequence[Mapping[str, Any]]) -> None:
        """No-op: fixed policies have nothing to learn."""

    def predict(self, feats: Features) -> str:
        """Return the fixed arm."""
        return self.arm

    def param_count(self) -> int:
        """Fixed policies have zero learned parameters."""
        return 0


class BestSingleArmPolicy(RouterPolicy):
    """Route every sample to the single arm with the best train-fold hit rate."""

    name = "cv:best_single_arm"

    def __init__(self) -> None:
        self.arm: str = "rigid035"

    def fit(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Select the best single arm on the training folds."""
        total = len(records)
        if total == 0:
            raise ValueError("cannot fit on empty training set")
        counts = {a: sum(1 for r in records if hit_of(r, a)) for a in ARMS}
        self.arm = select_arm(counts, total)

    def predict(self, feats: Features) -> str:
        """Return the arm selected during fitting."""
        return self.arm

    def param_count(self) -> int:
        """One learned value: the selected arm index."""
        return 1


class BinnedRouterPolicy(RouterPolicy):
    """Cluster-count-aware cell router with backoff (learned per-cell arm).

    Samples are binned into cells keyed by
    ``(cluster_bucket, reused_top1, dist_bucket)`` where ``dist_bucket``
    discretizes one of the two distance features with fixed a-priori edges.
    Each cell routes to the arm with the best training-fold hit rate in that
    cell. Cells with fewer than ``min_cell`` training samples back off to
    coarser keys ``(cluster_bucket, reused_top1)`` -> ``(cluster_bucket,)`` ->
    global best arm, so unseen or sparse cells never produce undefined
    behaviour.
    """

    def __init__(
        self,
        dist_key: str,
        edges: Sequence[float] = DIST_EDGES,
        min_cell: int = MIN_CELL_COUNT,
    ) -> None:
        if dist_key not in ("dist_s1_fovea1", "dist_s1_foveac"):
            raise ValueError(f"unknown dist_key: {dist_key}")
        self.dist_key = dist_key
        self.edges = tuple(float(e) for e in edges)
        self.min_cell = int(min_cell)
        short = "dfc" if dist_key == "dist_s1_foveac" else "df1"
        self.name = f"cv:binned_{short}"
        # Learned arm per key at each backoff level (level 0 = finest).
        self._tables: list[dict[tuple[Any, ...], str]] = [{}, {}, {}, {}]
        self._global_arm: str = "rigid035"

    def _cluster_bucket(self, feats: Features) -> int:
        return min(feats.clusters, MAX_CLUSTER_BUCKET)

    def _dist_bucket(self, feats: Features) -> int:
        d = feats.dist(self.dist_key)
        for b in range(len(self.edges) - 1):
            if self.edges[b] <= d < self.edges[b + 1]:
                return b
        return len(self.edges) - 2

    def _keys(self, feats: Features) -> list[tuple[Any, ...]]:
        cb = self._cluster_bucket(feats)
        db = self._dist_bucket(feats)
        ru = feats.reused_top1
        return [(cb, ru, db), (cb, ru), (cb,), ()]

    def fit(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Learn per-cell best arms on the training folds, with backoff."""
        total = len(records)
        if total == 0:
            raise ValueError("cannot fit on empty training set")
        feats_list = [Features.from_record(r) for r in records]
        # Global best arm (backoff level 3).
        counts = {a: sum(1 for r in records if hit_of(r, a)) for a in ARMS}
        self._global_arm = select_arm(counts, total)
        self._tables = [{}, {}, {}, {}]
        # Levels 0..2: group training samples by cell key.
        for level in range(3):
            groups: dict[tuple[Any, ...], list[int]] = {}
            for i, f in enumerate(feats_list):
                key = self._keys(f)[level]
                groups.setdefault(key, []).append(i)
            table: dict[tuple[Any, ...], str] = {}
            for key, idxs in groups.items():
                if len(idxs) < self.min_cell:
                    continue
                cell_counts = {
                    a: sum(1 for i in idxs if hit_of(records[i], a)) for a in ARMS
                }
                table[key] = select_arm(cell_counts, len(idxs))
            self._tables[level] = table

    def predict(self, feats: Features) -> str:
        """Route via the finest learned cell, backing off when sparse."""
        keys = self._keys(feats)
        for level in range(3):
            arm = self._tables[level].get(keys[level])
            if arm is not None:
                return arm
        return self._global_arm

    def param_count(self) -> int:
        """Learned cell assignments across all levels plus the global arm."""
        return sum(len(t) for t in self._tables) + 1


@dataclass
class _TreeNode:
    """One node of the greedy policy tree."""

    arm: str  # leaf arm (used when feature/threshold are None)
    feature: int | None = None
    threshold: float | None = None
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None

    @property
    def is_leaf(self) -> bool:
        """True when this node routes directly to an arm."""
        return self.feature is None


class GreedyPolicyTree(RouterPolicy):
    """Greedy CART-style policy tree directly optimizing train hit count.

    Splits are chosen greedily: for every candidate (feature, threshold) the
    two children each route to their best train arm, and the split maximizing
    total train hits wins (ties break by lower feature index, then lower
    threshold). Splitting stops at ``max_depth``, when a child would have
    fewer than ``min_leaf`` samples, or when no split strictly improves the
    train hit count. Leaf arm selection is cost-aware when
    ``cost_delta_pp > 0``: among arms within that many points of the leaf's
    best hit rate, the cheapest arm is chosen (latency-aware routing).
    """

    def __init__(
        self,
        max_depth: int = TREE_MAX_DEPTH,
        min_leaf: int = TREE_MIN_LEAF,
        max_thresholds: int = TREE_MAX_THRESHOLDS,
        cost_delta_pp: float = 0.0,
    ) -> None:
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.max_thresholds = int(max_thresholds)
        self.cost_delta_pp = float(cost_delta_pp)
        suffix = f"_cost{self.cost_delta_pp:g}pp" if self.cost_delta_pp > 0 else ""
        self.name = f"cv:tree_d{self.max_depth}{suffix}"
        self._root: _TreeNode | None = None
        self._params = 0

    # -- fitting helpers ---------------------------------------------------

    @staticmethod
    def _candidate_thresholds(values: list[float], cap: int) -> list[float]:
        """Midpoints between sorted unique values, evenly subsampled to cap."""
        uniq = sorted(set(values))
        if len(uniq) < 2:
            return []
        cands = [(uniq[i] + uniq[i + 1]) / 2.0 for i in range(len(uniq) - 1)]
        if len(cands) <= cap:
            return cands
        step = (len(cands) - 1) / (cap - 1)
        idxs = sorted({int(round(i * step)) for i in range(cap)})
        return [cands[i] for i in idxs]

    def _best_hits(self, idxs: Sequence[int], hits: Mapping[str, Sequence[bool]]) -> int:
        """Max over arms of train hits within ``idxs`` (split scoring)."""
        return max(sum(1 for i in idxs if hits[a][i]) for a in ARMS)

    def _leaf_arm(self, idxs: Sequence[int], hits: Mapping[str, Sequence[bool]]) -> str:
        """Cost-aware arm selection for a leaf."""
        counts = {a: sum(1 for i in idxs if hits[a][i]) for a in ARMS}
        return select_arm(counts, len(idxs), cost_delta_pp=self.cost_delta_pp)

    def _build(
        self,
        idxs: list[int],
        feats: Sequence[tuple[float, float, float, float]],
        hits: Mapping[str, Sequence[bool]],
        depth: int,
    ) -> _TreeNode:
        arm = self._leaf_arm(idxs, hits)
        if depth >= self.max_depth or len(idxs) < 2 * self.min_leaf:
            return _TreeNode(arm=arm)
        parent_score = self._best_hits(idxs, hits)
        best: tuple[int, int, float, list[int], list[int]] | None = None
        for j in range(4):
            values = [feats[i][j] for i in idxs]
            for thr in self._candidate_thresholds(values, self.max_thresholds):
                left = [i for i in idxs if feats[i][j] <= thr]
                right = [i for i in idxs if feats[i][j] > thr]
                if len(left) < self.min_leaf or len(right) < self.min_leaf:
                    continue
                gain = self._best_hits(left, hits) + self._best_hits(right, hits) - parent_score
                cand = (gain, j, thr, left, right)
                if best is None or gain > best[0] or (gain == best[0] and (j, thr) < (best[1], best[2])):
                    best = cand
        if best is None or best[0] <= 0:
            return _TreeNode(arm=arm)
        _, j, thr, left, right = best
        self._params += 2  # (feature index, threshold) at this internal node
        return _TreeNode(
            arm=arm,
            feature=j,
            threshold=thr,
            left=self._build(left, feats, hits, depth + 1),
            right=self._build(right, feats, hits, depth + 1),
        )

    # -- public interface ---------------------------------------------------

    def fit(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Grow the tree on the training folds."""
        total = len(records)
        if total == 0:
            raise ValueError("cannot fit on empty training set")
        feats = [Features.from_record(r).vector() for r in records]
        hits = {a: [hit_of(r, a) for r in records] for a in ARMS}
        self._params = 0
        self._root = self._build(list(range(total)), feats, hits, depth=0)
        self._params += self._count_leaves(self._root)

    @staticmethod
    def _count_leaves(node: _TreeNode) -> int:
        if node.is_leaf:
            return 1
        assert node.left is not None and node.right is not None
        return GreedyPolicyTree._count_leaves(node.left) + GreedyPolicyTree._count_leaves(node.right)

    def predict(self, feats: Features) -> str:
        """Walk the tree to a leaf and return its arm."""
        if self._root is None:
            raise RuntimeError("policy is not fitted")
        node = self._root
        vec = feats.vector()
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            node = node.left if vec[node.feature] <= node.threshold else node.right
            assert node is not None
        return node.arm

    def param_count(self) -> int:
        """2 per internal node (feature, threshold) + 1 per leaf (arm)."""
        return self._params


class HandMultipeakGate(RouterPolicy):
    """Hand-designed cluster-count-aware reference gate (no fitting).

    A-priori rules with thresholds taken from the v10 spec's published
    GroundCascade sweep (NOT tuned on this data):

    * multi-peak (``clusters >= 2``) with far disagreement
      (``dist_s1_foveac > tau_multi``) -> ``foveac`` (multi-focus coverage
      hypothesis for the multi-cluster error mode),
    * multi-peak with near agreement -> ``rigid035`` (alpha-split
      magnification loss makes fovea warps unreliable),
    * single-peak with agreement (``dist_s1_foveac <= tau_agree``) ->
      ``foveac`` (GroundCascade policy A: keep the fovea prediction),
    * single-peak disagreement -> ``rigid035`` (escalate to the rigid crop).
    """

    def __init__(self, tau_agree: float = HAND_TAU_AGREE, tau_multi: float = HAND_TAU_MULTI) -> None:
        self.tau_agree = float(tau_agree)
        self.tau_multi = float(tau_multi)
        self.name = f"hand:multipeak_gate_a{self.tau_agree:g}_m{self.tau_multi:g}"

    def fit(self, records: Sequence[Mapping[str, Any]]) -> None:
        """No-op: hand-designed rule with a-priori thresholds."""

    def predict(self, feats: Features) -> str:
        """Apply the fixed gate rules."""
        d_fc = feats.dist_s1_foveac
        if feats.clusters >= 2:
            return "foveac" if d_fc > self.tau_multi else "rigid035"
        return "foveac" if d_fc <= self.tau_agree else "rigid035"

    def param_count(self) -> int:
        """Two a-priori thresholds (not learned from data)."""
        return 2


def policy_registry() -> list[tuple[str, Callable[[], RouterPolicy], str]]:
    """The pre-registered policy suite: (name, factory, kind).

    ``kind`` is one of ``fixed`` (no fitting), ``cv`` (fitted per fold), or
    ``hand`` (a-priori rule, no fitting). All hyper-parameters are fixed
    constants of this module, identical across folds.
    """
    registry: list[tuple[str, Callable[[], RouterPolicy], str]] = [
        ("fixed:s1", lambda: FixedArmPolicy("s1"), "fixed"),
        ("fixed:rigid035", lambda: FixedArmPolicy("rigid035"), "fixed"),
        ("fixed:fovea1", lambda: FixedArmPolicy("fovea1"), "fixed"),
        ("fixed:foveac", lambda: FixedArmPolicy("foveac"), "fixed"),
        ("cv:best_single_arm", BestSingleArmPolicy, "cv"),
        ("cv:binned_dfc", lambda: BinnedRouterPolicy("dist_s1_foveac"), "cv"),
        ("cv:binned_df1", lambda: BinnedRouterPolicy("dist_s1_fovea1"), "cv"),
        ("cv:tree_d3", lambda: GreedyPolicyTree(max_depth=TREE_MAX_DEPTH), "cv"),
        (
            "cv:tree_d3_cost2pp",
            lambda: GreedyPolicyTree(max_depth=TREE_MAX_DEPTH, cost_delta_pp=COST_DELTA_PP),
            "cv",
        ),
        ("hand:multipeak_gate", HandMultipeakGate, "hand"),
    ]
    return registry


# ---------------------------------------------------------------------------
# Strict cross-validation harness
# ---------------------------------------------------------------------------


@dataclass
class PolicyEval:
    """Out-of-fold evaluation result for one policy."""

    name: str
    kind: str
    oof_arms: list[str]
    oof_hits: int
    oof_acc: float
    fold_accs: list[float]
    fold_acc_std: float
    extra_call_frac: float
    warp_op_frac: float
    est_added_latency_ms: float
    param_count_mean: float
    param_count_max: int
    arm_distribution: dict[str, int]
    oof_acc_by_quintile: dict[str, float]


def evaluate_policy_cv(
    name: str,
    factory: Callable[[], RouterPolicy],
    kind: str,
    records: Sequence[Mapping[str, Any]],
    folds: Sequence[int],
    quintiles: Sequence[int],
    n_folds: int = N_FOLDS,
) -> PolicyEval:
    """Strict K-fold OOF evaluation of one policy.

    For each fold k, a fresh policy is fitted on the records of all other
    folds and predicts fold k. Labels of fold k are touched only afterwards,
    for scoring. Every sample is predicted exactly once.

    Args:
        name: policy name for reporting.
        factory: zero-arg callable returning an unfitted policy.
        kind: ``fixed`` / ``cv`` / ``hand``.
        records: all probe records.
        folds: fold id per record (from :func:`assign_folds`).
        quintiles: quintile id (1..5) per record.
        n_folds: number of folds.

    Returns:
        :class:`PolicyEval` with OOF accuracy, per-fold accuracies, cost
        statistics, parameter counts, and per-quintile OOF accuracy.
    """
    n = len(records)
    if len(folds) != n or len(quintiles) != n:
        raise ValueError("folds/quintiles must align with records")
    oof_arms: list[str | None] = [None] * n
    param_counts: list[int] = []
    for k in range(n_folds):
        train = [r for i, r in enumerate(records) if folds[i] != k]
        test_idx = [i for i in range(n) if folds[i] == k]
        if not test_idx:
            continue
        if not train:
            raise ValueError(f"fold {k}: empty training set")
        policy = factory()
        policy.fit(train)
        param_counts.append(policy.param_count())
        for i in test_idx:
            oof_arms[i] = policy.predict(Features.from_record(records[i]))
    if any(a is None for a in oof_arms):
        raise RuntimeError("OOF prediction missing for some sample")
    arms = [str(a) for a in oof_arms]

    # Scoring (labels touched only here, after all predictions are fixed).
    hits = [hit_of(records[i], arms[i]) for i in range(n)]
    oof_hits = sum(hits)
    fold_accs: list[float] = []
    for k in range(n_folds):
        idxs = [i for i in range(n) if folds[i] == k]
        if idxs:
            fold_accs.append(sum(1 for i in idxs if hits[i]) / len(idxs))
    mean_acc = oof_hits / n
    variance = sum((a - mean_acc) ** 2 for a in fold_accs) / max(1, len(fold_accs))
    extra_calls = sum(ARM_COST[a][0] for a in arms) / n
    warp_ops = sum(ARM_COST[a][1] for a in arms) / n
    arm_dist = {a: arms.count(a) for a in ARMS}
    acc_by_q: dict[str, float] = {}
    for q in range(1, 6):
        idxs = [i for i in range(n) if quintiles[i] == q]
        if idxs:
            acc_by_q[f"Q{q}"] = round(sum(1 for i in idxs if hits[i]) / len(idxs), 6)
    return PolicyEval(
        name=name,
        kind=kind,
        oof_arms=arms,
        oof_hits=oof_hits,
        oof_acc=round(mean_acc, 6),
        fold_accs=[round(a, 6) for a in fold_accs],
        fold_acc_std=round(math.sqrt(variance), 6),
        extra_call_frac=round(extra_calls, 6),
        warp_op_frac=round(warp_ops, 6),
        est_added_latency_ms=round(extra_calls * NOMINAL_PASS_LATENCY_MS, 4),
        param_count_mean=round(sum(param_counts) / max(1, len(param_counts)), 3),
        param_count_max=max(param_counts) if param_counts else 0,
        arm_distribution=arm_dist,
        oof_acc_by_quintile=acc_by_q,
    )


# ---------------------------------------------------------------------------
# Q1..Q5 multi-cluster error-mode analysis (descriptive, full data)
# ---------------------------------------------------------------------------


def error_mode(rec: Mapping[str, Any]) -> str:
    """Mutually exclusive error-mode label of one sample.

    Categories: ``none_hit`` (no arm hits), ``only_<arm>`` (exactly one arm
    hits), ``multi_arm_hit`` (two or more arms hit).
    """
    hitting = [a for a in ARMS if hit_of(rec, a)]
    if not hitting:
        return "none_hit"
    if len(hitting) == 1:
        return f"only_{hitting[0]}"
    return "multi_arm_hit"


def _acc_block(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-arm accuracy block plus the 4-arm oracle union (GT upper bound)."""
    n = len(recs)
    if n == 0:
        return {"n": 0}
    block: dict[str, Any] = {"n": n}
    for a in ARMS:
        block[a] = round(sum(1 for r in recs if hit_of(r, a)) / n, 6)
    block["oracle_union4"] = round(
        sum(1 for r in recs if any(hit_of(r, a) for a in ARMS)) / n, 6
    )
    return block


def _subset_error_modes(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Error-mode fractions and fovea-vs-rigid overlap metrics for a subset."""
    n = len(recs)
    if n == 0:
        return {"n": 0}
    modes = [error_mode(r) for r in recs]
    mode_frac = {
        m: round(modes.count(m) / n, 6)
        for m in ("none_hit", "only_s1", "only_rigid035", "only_fovea1", "only_foveac", "multi_arm_hit")
    }
    fovea_unique = sum(
        1
        for r in recs
        if (hit_of(r, "fovea1") or hit_of(r, "foveac")) and not hit_of(r, "rigid035")
    )
    rigid_unique = sum(
        1
        for r in recs
        if hit_of(r, "rigid035") and not hit_of(r, "fovea1") and not hit_of(r, "foveac")
    )
    acc = _acc_block(recs)
    return {
        "n": n,
        "acc": {a: acc[a] for a in ARMS},
        "oracle_union4": acc["oracle_union4"],
        "error_mode_frac": mode_frac,
        "fovea_unique_vs_rigid_frac": round(fovea_unique / n, 6),
        "rigid_unique_vs_fovea_frac": round(rigid_unique / n, 6),
        "foveac_minus_rigid035_pp": round(100.0 * (acc["foveac"] - acc["rigid035"]), 4),
        "fovea1_minus_rigid035_pp": round(100.0 * (acc["fovea1"] - acc["rigid035"]), 4),
    }


def quintile_error_mode_analysis(
    records: Sequence[Mapping[str, Any]],
    quintiles: Sequence[int],
) -> dict[str, Any]:
    """Q1..Q5 multi-cluster error-mode quantification (descriptive).

    For each entropy quintile this reports the multi-cluster rate, per-arm
    accuracies, the mutually exclusive error-mode partition, and - separately
    for the multi-cluster (K>=2) and single-cluster (K==1) subsets - per-arm
    accuracies plus the two key overlap modes: ``fovea_unique_vs_rigid``
    (a fovea arm hits where rigid035 misses; the periphery/recovery mode) and
    ``rigid_unique_vs_fovea`` (rigid035 hits where both fovea arms miss; the
    alpha-split magnification-loss mode).

    Labels are used here only for descriptive reporting on the full dataset;
    no policy is fitted on these numbers.
    """
    n = len(records)
    out: dict[str, Any] = {"n_total": n, "quintiles": {}}
    for q in range(1, 6):
        idxs = [i for i in range(n) if quintiles[i] == q]
        recs = [records[i] for i in idxs]
        if not recs:
            continue
        ents = [float(r[ENTROPY_KEY]) for r in recs]
        multi = [r for r in recs if int(r["fovea_num_clusters"]) >= 2]
        single = [r for r in recs if int(r["fovea_num_clusters"]) == 1]
        out["quintiles"][f"Q{q}"] = {
            "n": len(recs),
            "entropy_range": [round(min(ents), 6), round(max(ents), 6)],
            "multi_cluster_rate": round(len(multi) / len(recs), 6),
            "mean_num_clusters": round(
                sum(int(r["fovea_num_clusters"]) for r in recs) / len(recs), 4
            ),
            "reused_top1_rate": round(
                sum(1 for r in recs if bool(r["fovea_reused_top1"])) / len(recs), 6
            ),
            "acc_all": _acc_block(recs),
            "multi_cluster_subset": _subset_error_modes(multi),
            "single_cluster_subset": _subset_error_modes(single),
        }
    all_multi = [r for r in records if int(r["fovea_num_clusters"]) >= 2]
    all_single = [r for r in records if int(r["fovea_num_clusters"]) == 1]
    out["multi_cluster_overall"] = _subset_error_modes(all_multi)
    out["single_cluster_overall"] = _subset_error_modes(all_single)
    return out


# ---------------------------------------------------------------------------
# Metrics assembly
# ---------------------------------------------------------------------------


def paired_mcnemar(
    ev_policy: PolicyEval,
    ev_baseline: PolicyEval,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Paired McNemar comparison of two OOF prediction vectors on the same samples.

    Both policies are scored out-of-fold on identical samples, so the paired
    test is the correct significance check for OOF gains (unlike fold-std,
    which ignores pairing). Returns the 2x2 discordant counts, the McNemar
    chi-square statistic (1 df, no continuity correction), and an approximate
    p-value via ``p = erfc(sqrt(chi2/2))``.
    """
    n = len(records)
    hits_a = [hit_of(records[i], ev_policy.oof_arms[i]) for i in range(n)]
    hits_b = [hit_of(records[i], ev_baseline.oof_arms[i]) for i in range(n)]
    both = sum(1 for i in range(n) if hits_a[i] and hits_b[i])
    policy_only = sum(1 for i in range(n) if hits_a[i] and not hits_b[i])
    baseline_only = sum(1 for i in range(n) if hits_b[i] and not hits_a[i])
    neither = n - both - policy_only - baseline_only
    discordant = policy_only + baseline_only
    chi2 = (policy_only - baseline_only) ** 2 / discordant if discordant > 0 else 0.0
    p_value = math.erfc(math.sqrt(chi2 / 2.0)) if chi2 > 0.0 else 1.0
    return {
        "policy": ev_policy.name,
        "baseline": ev_baseline.name,
        "n": n,
        "both_hit": both,
        "policy_only_hit": policy_only,
        "baseline_only_hit": baseline_only,
        "neither_hit": neither,
        "mcnemar_chi2": round(chi2, 4),
        "p_value_approx": round(p_value, 6),
        "note": "paired on identical OOF samples; chi2 with 1 df, no continuity correction",
    }


def _policy_metrics(ev: PolicyEval, best_fixed_acc: float, rigid_acc: float) -> dict[str, Any]:
    """JSON-ready metric block for one evaluated policy."""
    return {
        "kind": ev.kind,
        "oof_acc": ev.oof_acc,
        "oof_hits": ev.oof_hits,
        "delta_pp_vs_rigid035": round(100.0 * (ev.oof_acc - rigid_acc), 4),
        "delta_pp_vs_best_fixed": round(100.0 * (ev.oof_acc - best_fixed_acc), 4),
        "fold_accs": ev.fold_accs,
        "fold_acc_std": ev.fold_acc_std,
        "extra_pass2_call_frac": ev.extra_call_frac,
        "warp_op_frac": ev.warp_op_frac,
        "est_added_latency_ms_p50": ev.est_added_latency_ms,
        "router_param_count_mean": ev.param_count_mean,
        "router_param_count_max": ev.param_count_max,
        "oof_arm_distribution": ev.arm_distribution,
        "oof_acc_by_quintile": ev.oof_acc_by_quintile,
    }


def build_key_metrics(
    records: Sequence[Mapping[str, Any]],
    evals: Sequence[PolicyEval],
    quintile_analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble the quantitative ``key_metrics`` dict from CV results."""
    n = len(records)
    folds = assign_folds(n)
    fold_sizes = [sum(1 for f in folds if f == k) for k in range(N_FOLDS)]
    arm_acc = {
        a: round(sum(1 for r in records if hit_of(r, a)) / n, 6) for a in ARMS
    }
    arm_hits = {a: sum(1 for r in records if hit_of(r, a)) for a in ARMS}
    oracle_hits = sum(1 for r in records if any(hit_of(r, a) for a in ARMS))
    fixed_evals = [ev for ev in evals if ev.kind == "fixed"]
    best_fixed = max(fixed_evals, key=lambda ev: (ev.oof_acc, ev.name))
    rigid_acc = arm_acc["rigid035"]
    learned = [ev for ev in evals if ev.kind == "cv"]
    best_learned = max(learned, key=lambda ev: (ev.oof_acc, ev.name)) if learned else None

    policies = {
        ev.name: _policy_metrics(ev, best_fixed.oof_acc, rigid_acc) for ev in evals
    }
    paired: dict[str, Any] = {}
    if best_learned is not None:
        paired["best_learned_vs_best_fixed"] = paired_mcnemar(best_learned, best_fixed, records)
        rigid_fixed = next((ev for ev in fixed_evals if ev.name == "fixed:rigid035"), None)
        if rigid_fixed is not None and rigid_fixed.name != best_fixed.name:
            paired["best_learned_vs_rigid035"] = paired_mcnemar(best_learned, rigid_fixed, records)
    key_metrics: dict[str, Any] = {
        "n_samples": n,
        "n_folds": N_FOLDS,
        "fold_seed": FOLD_SEED,
        "fold_sizes": fold_sizes,
        "data_source": str(DATA_PATH),
        "feature_keys": list(FEATURE_KEYS),
        "arms": {
            a: {"hit_key": ARM_HIT_KEY[a], "hits": arm_hits[a], "acc": arm_acc[a]}
            for a in ARMS
        },
        "oracle_union4": {
            "hits": oracle_hits,
            "acc": round(oracle_hits / n, 6),
            "note": "GT-based upper bound over the 4 arms; reference only, not a deployable policy",
        },
        "best_fixed_arm": best_fixed.name,
        "best_fixed_acc": best_fixed.oof_acc,
        "policies": policies,
        "best_learned_policy": best_learned.name if best_learned else None,
        "best_learned_oof_acc": best_learned.oof_acc if best_learned else None,
        "best_learned_delta_pp_vs_rigid035": (
            round(100.0 * (best_learned.oof_acc - rigid_acc), 4) if best_learned else None
        ),
        "best_learned_delta_pp_vs_best_fixed": (
            round(100.0 * (best_learned.oof_acc - best_fixed.oof_acc), 4) if best_learned else None
        ),
        "paired_oof_comparison": paired,
        "latency_model": {
            "nominal_pass_ms_p50": NOMINAL_PASS_LATENCY_MS,
            "source": "LFM3-VL-2B p50 single-pass latency from the v11 blueprint spec",
            "formula": "est_added_latency_ms_p50 = extra_pass2_call_frac * nominal_pass_ms_p50",
            "caveat": "image warp/crop overhead of pass-2 arms is not included",
        },
        "cost_model": {a: {"extra_calls": ARM_COST[a][0], "warp_ops": ARM_COST[a][1]} for a in ARMS},
        "cv_protocol": {
            "fold_assignment": "fixed-seed shuffle of sample indices dealt round-robin (label-independent)",
            "fitting_scope": "train folds only (cell stats, backoff tables, tree splits, leaf arms, best-single-arm)",
            "scoring": "each sample scored exactly once out-of-fold",
            "hyperparameters": {
                "dist_edges_norm1000": list(DIST_EDGES[:-1]) + ["inf"],
                "min_cell_count": MIN_CELL_COUNT,
                "tree_max_depth": TREE_MAX_DEPTH,
                "tree_min_leaf": TREE_MIN_LEAF,
                "tree_max_thresholds": TREE_MAX_THRESHOLDS,
                "cost_delta_pp": COST_DELTA_PP,
                "hand_tau_agree": HAND_TAU_AGREE,
                "hand_tau_multi": HAND_TAU_MULTI,
            },
        },
        "quintile_error_modes": quintile_analysis,
    }
    return key_metrics


def build_metrics(
    records: Sequence[Mapping[str, Any]],
    test_exit: int,
    tests_passed: int,
    tests_failed: int,
    notes: str,
) -> dict[str, Any]:
    """Run the full evaluation and assemble the complete metrics.json dict.

    Args:
        records: probe records (real or synthetic).
        test_exit: exit code of the unit-test suite.
        tests_passed: number of passing tests.
        tests_failed: number of failing tests.
        notes: free-text notes string for the metrics file.

    Returns:
        Dict with exactly the required top-level keys.
    """
    n = len(records)
    folds = assign_folds(n)
    quintiles = entropy_quintiles(records)
    evals = [
        evaluate_policy_cv(name, factory, kind, records, folds, quintiles)
        for name, factory, kind in policy_registry()
    ]
    quintile_analysis = quintile_error_mode_analysis(records, quintiles)
    # Attach per-quintile OOF accuracy of every policy to the Q table.
    for qname, qblock in quintile_analysis.get("quintiles", {}).items():
        qblock["oof_acc_by_policy"] = {
            ev.name: ev.oof_acc_by_quintile.get(qname) for ev in evals
        }
    key_metrics = build_key_metrics(records, evals, quintile_analysis)
    return {
        "job_id": JOB_ID,
        "subcat": SUBCAT,
        "title": TITLE,
        "test_exit": int(test_exit),
        "tests_passed": int(tests_passed),
        "tests_failed": int(tests_failed),
        "key_metrics": key_metrics,
        "leakage_check": LEAKAGE_CHECK,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Test-suite integration and entry point
# ---------------------------------------------------------------------------


def run_test_suite() -> tuple[int, int, int]:
    """Run test_module.py's unittest suite in-process.

    Returns:
        ``(test_exit, tests_passed, tests_failed)``. ``test_exit`` is 0 only
        when at least one test ran and none failed or errored.
    """
    import io
    import unittest

    try:
        import test_module  # lazy import: avoids a module cycle at import time
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[metrics] FATAL: could not import test_module: {exc}")
        return (1, 0, 1)
    suite = unittest.TestLoader().loadTestsFromModule(test_module)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=1).run(suite)
    failed = len(result.failures) + len(result.errors)
    skipped = len(result.skipped)
    passed = result.testsRun - failed - skipped
    test_exit = 0 if (result.testsRun > 0 and failed == 0) else 1
    print(
        f"[metrics] in-process test suite: run={result.testsRun} "
        f"passed={passed} failed={failed} skipped={skipped} exit={test_exit}"
    )
    if failed:
        print(stream.getvalue())
    return (test_exit, passed, failed)


def build_notes(key_metrics: Mapping[str, Any]) -> str:
    """Compose the short notes string stored in metrics.json."""
    best_name = key_metrics.get("best_learned_policy")
    best_acc = key_metrics.get("best_learned_oof_acc")
    delta_rigid = key_metrics.get("best_learned_delta_pp_vs_rigid035")
    delta_fixed = key_metrics.get("best_learned_delta_pp_vs_best_fixed")
    rigid = key_metrics["arms"]["rigid035"]["acc"]
    oracle = key_metrics["oracle_union4"]["acc"]
    multi = key_metrics["quintile_error_modes"]["multi_cluster_overall"]
    return (
        f"Strict 5-fold CV (seed {FOLD_SEED}) over n={key_metrics['n_samples']} "
        f"ScreenSpot-Pro probe rows. Fixed arms: s1="
        f"{key_metrics['arms']['s1']['acc']:.4f}, rigid035={rigid:.4f}, "
        f"fovea1={key_metrics['arms']['fovea1']['acc']:.4f}, "
        f"foveac={key_metrics['arms']['foveac']['acc']:.4f}; 4-arm oracle "
        f"union={oracle:.4f} (GT upper bound). Best learned policy "
        f"{best_name} reaches OOF acc={best_acc} "
        f"({delta_rigid:+.2f}pp vs fixed rigid035, {delta_fixed:+.2f}pp vs the "
        f"best fixed arm). Multi-cluster (K>=2) error mode: n="
        f"{multi['n']}, rigid035={multi['acc']['rigid035']:.4f} vs "
        f"fovea1={multi['acc']['fovea1']:.4f} vs foveac={multi['acc']['foveac']:.4f} "
        f"(alpha-split magnification loss), while fovea_unique_vs_rigid="
        f"{multi['fovea_unique_vs_rigid_frac']:.4f} of multi-cluster samples are "
        f"recovered only by a fovea arm. Caveats: policy selection across the "
        f"pre-registered suite on OOF numbers is mild model-selection snooping; "
        f"small cells (min_cell={MIN_CELL_COUNT}) limit per-cell estimates; "
        f"latency numbers are estimates from a nominal {NOMINAL_PASS_LATENCY_MS} ms "
        f"per extra pass and exclude warp overhead. See NOTES.md for details."
    )


def main() -> int:
    """Run tests + the full CV evaluation and write metrics.json."""
    records = load_records(DATA_PATH)
    print(f"[metrics] loaded {len(records)} records from {DATA_PATH}")
    test_exit, tests_passed, tests_failed = run_test_suite()
    # First pass to get key metrics for the notes string, then rebuild with notes.
    provisional = build_metrics(records, test_exit, tests_passed, tests_failed, notes="")
    notes = build_notes(provisional["key_metrics"])
    metrics = build_metrics(records, test_exit, tests_passed, tests_failed, notes=notes)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    km = metrics["key_metrics"]
    print(f"[metrics] wrote {METRICS_PATH}")
    print(f"[metrics] test_exit={test_exit} passed={tests_passed} failed={tests_failed}")
    header = f"{'policy':28s} {'OOF acc':>9s} {'vs rig':>8s} {'vs best':>8s} {'xcall':>6s} {'ms':>7s} {'params':>7s}"
    print(header)
    print("-" * len(header))
    for name, block in km["policies"].items():
        print(
            f"{name:28s} {block['oof_acc']:9.4f} "
            f"{block['delta_pp_vs_rigid035']:+8.2f} "
            f"{block['delta_pp_vs_best_fixed']:+8.2f} "
            f"{block['extra_pass2_call_frac']:6.3f} "
            f"{block['est_added_latency_ms_p50']:7.2f} "
            f"{block['router_param_count_mean']:7.1f}"
        )
    print(f"[metrics] oracle union4 acc={km['oracle_union4']['acc']:.4f} (GT upper bound)")
    return 0 if test_exit == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
