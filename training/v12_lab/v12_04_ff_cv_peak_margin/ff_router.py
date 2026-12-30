#!/usr/bin/env python3
"""2-stage zero-GT confidence router for FoveaFocus / rigid-0.35x cascade (v12_04).

Design
------
A grounding cascade runs Pass-1 (full-screen M=1008 pointer heatmap) and may run
Pass-2 zoom branches.  This module implements a **2-stage router** that decides,
*before* any Pass-2 forward call and using **zero ground truth**, what to do next:

* **Stage 1 — skip gate.**  If the Pass-1 heatmap is *ultra-confident* according to
  three zero-GT signals, keep the Pass-1 prediction and skip Pass-2 entirely
  (1 forward call total):

      skip  iff  s1_peak_conf     >= skip_conf
             AND s1_peak_margin_r1 >= skip_margin
             AND s1_entropy_norm  <= skip_entropy

  * `s1_peak_conf`      — max probability of the Pass-1 pointer heatmap (P=1008 patches).
  * `s1_peak_margin_r1` — p(top-1) - p(top-2) of NMS radius-1 peaks (peak dominance).
  * `s1_entropy_norm`   — H(p) / log(P), normalized heatmap entropy (0 = peaked).

* **Stage 2 — branch router.**  For non-skipped (ambiguous) samples, route to a
  Pass-2 branch using the same zero-GT signals:

      BOTH     iff  s1_peak_conf < both_conf          (3 calls: foveac + rigid035)
      FOVEAC   iff  s1_peak_conf < route_conf
                AND s1_peak_margin_r1 < route_margin  (2 calls: cluster warp)
      RIGID035 otherwise                              (2 calls: rigid 0.35x crop)

  `BOTH` runs both Pass-2 branches and arbitrates **zero-GT** by picking the branch
  whose prediction lies closer to the Pass-1 prediction (ties -> RIGID035):

      arbitrate  ->  RIGID035  if dist_s1_rigid035 <= dist_s1_foveac
                     FOVEAC    otherwise

  All distances are prediction-vs-prediction (norm1000 space); no GT is involved.

Forward-call accounting (expected calls per sample)
---------------------------------------------------
    calls(action) = 1 (SKIP) | 2 (FOVEAC, RIGID035) | 3 (BOTH)
    E[calls]      = 1 + P(not skip) + P(both)

Supervised threshold fitting vs zero-GT inference
-------------------------------------------------
The six thresholds are *hyperparameters* fit on training folds only (grid search
maximizing  accuracy - lambda * E[calls]  on training-fold GT).  At inference the
router reads **only** the three Pass-1 signals (plus prediction distances for the
BOTH arbitrator); GT hit flags are used exclusively for offline scoring.  The
:func:`route_action` signature takes a :class:`PeakSignals` object, which makes
GT-peeking structurally impossible at decision time.

Strict 5-fold CV protocol (:func:`five_fold_cv`)
------------------------------------------------
* Deterministic seeded fold assignment (:func:`make_folds`).
* For every fold k and every lambda: thresholds are fit on the other 4 folds only,
  then applied to fold k.  GT of fold k is touched **only** by the final scorer.
* Out-of-fold (OOF) decisions from all 5 folds are pooled per lambda, giving an
  honest OOF call-count vs accuracy curve (each sample scored exactly once, by a
  router that never saw its label).

Reference data: `results/stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl`
(1,581 real ScreenSpot-Pro rows, v10_grpo checkpoint, read-only).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

JOB_ID = "v12_04_ff_cv_peak_margin"
DEFAULT_SEED = 20261222
DEFAULT_N_FOLDS = 5

#: Default read-only per-sample JSONL (v10_grpo FoveaFocus probe, ScreenSpot-Pro).
DEFAULT_DATA_PATH = Path(
    "./training/results/"
    "stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl"
)

#: Nominal p50 latency of one M=1008 LFM3-VL-2B forward pass (ms), from
#: `V10_FORENSICS_AND_V11_SPEC.md` (14.87 ms Loom/HRX budget).  Used only for
#: latency *estimates*: est_ms_per_sample = E[calls] * MS_PER_FORWARD.
MS_PER_FORWARD = 14.87

#: Signal field names read by the router at decision time (zero-GT).
SIGNAL_FIELDS = ("s1_peak_conf", "s1_peak_margin_r1", "s1_entropy_norm")

#: GT-derived hit flags, used ONLY for offline fitting/scoring (never at inference).
HIT_FIELDS = ("s1_hit_unified", "p2_035_hit_uni", "p2_foveac_hit_uni")

#: Zero-GT prediction-vs-prediction distances used by the BOTH arbitrator.
DIST_FIELDS = ("dist_s1_rigid035", "dist_s1_foveac")

#: All fields required in a per-sample row.
REQUIRED_FIELDS = SIGNAL_FIELDS + HIT_FIELDS + DIST_FIELDS

#: Sentinel threshold values with exact semantics (plain comparisons, no special-casing):
#:   skip_conf = inf   -> never skip        (pc >= inf is always False)
#:   skip_entropy = inf -> entropy test always True
#:   both_conf = 0.0   -> never BOTH        (pc < 0 is always False)
#:   route_conf = 0.0  -> never FOVEAC
#:   route_margin = inf -> margin test always True
INF = float("inf")


# ---------------------------------------------------------------------------
# Router actions and configuration
# ---------------------------------------------------------------------------

class Action(str, Enum):
    """Router decisions.  Value strings are stable serialization tokens."""

    SKIP = "skip"          # keep Pass-1 prediction, no Pass-2 call
    FOVEAC = "foveac"      # Pass-2 FoveaFocus cluster warp
    RIGID035 = "rigid035"  # Pass-2 rigid 0.35x crop-zoom
    BOTH = "both"          # run both Pass-2 branches, arbitrate zero-GT


#: Forward calls consumed by each action (Pass-1 always runs once).
CALLS_PER_ACTION: dict[Action, int] = {
    Action.SKIP: 1,
    Action.FOVEAC: 2,
    Action.RIGID035: 2,
    Action.BOTH: 3,
}


@dataclass(frozen=True)
class PeakSignals:
    """The three zero-GT Pass-1 confidence signals for one sample.

    Attributes:
        peak_conf:      max heatmap probability ``s1_peak_conf`` in [0, 1].
        peak_margin_r1: top-1 minus top-2 NMS(r=1) peak probability
            ``s1_peak_margin_r1`` in [0, 1].
        entropy_norm:   normalized heatmap entropy ``s1_entropy_norm`` in [0, 1]
            (0 = fully peaked, 1 = uniform).
    """

    peak_conf: float
    peak_margin_r1: float
    entropy_norm: float

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "PeakSignals":
        """Build signals from a per-sample row, reading ONLY the 3 signal fields.

        GT/hit fields are never accessed here, which structurally prevents GT
        peeking at decision time.
        """
        return cls(
            peak_conf=float(row["s1_peak_conf"]),
            peak_margin_r1=float(row["s1_peak_margin_r1"]),
            entropy_norm=float(row["s1_entropy_norm"]),
        )


@dataclass(frozen=True)
class RouterConfig:
    """Six thresholds of the 2-stage router (the only learned parameters).

    Stage 1 (skip gate):  skip iff pc >= skip_conf AND pm >= skip_margin
                          AND en <= skip_entropy.
    Stage 2 (branch router, non-skipped only):
                          BOTH   iff pc < both_conf;
                          FOVEAC iff pc < route_conf AND pm < route_margin;
                          RIGID035 otherwise.

    Sentinels: ``skip_conf=inf`` disables skipping; ``both_conf=0.0`` disables
    BOTH; ``route_conf=0.0`` disables FOVEAC; ``skip_entropy=inf`` /
    ``route_margin=inf`` make the corresponding test always true.
    """

    skip_conf: float = INF
    skip_margin: float = 0.0
    skip_entropy: float = INF
    route_conf: float = 0.0
    route_margin: float = 0.0
    both_conf: float = 0.0

    @property
    def param_count(self) -> int:
        """Number of learned thresholds (6)."""
        return 6

    def to_dict(self) -> dict[str, float]:
        """Serialize to a JSON-safe dict (inf -> "inf" string)."""
        def _enc(v: float) -> Any:
            return "inf" if math.isinf(v) else v
        return {
            "skip_conf": _enc(self.skip_conf),
            "skip_margin": _enc(self.skip_margin),
            "skip_entropy": _enc(self.skip_entropy),
            "route_conf": _enc(self.route_conf),
            "route_margin": _enc(self.route_margin),
            "both_conf": _enc(self.both_conf),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RouterConfig":
        """Inverse of :meth:`to_dict`."""
        def _dec(v: Any) -> float:
            return INF if v == "inf" else float(v)
        return cls(
            skip_conf=_dec(d["skip_conf"]),
            skip_margin=_dec(d["skip_margin"]),
            skip_entropy=_dec(d["skip_entropy"]),
            route_conf=_dec(d["route_conf"]),
            route_margin=_dec(d["route_margin"]),
            both_conf=_dec(d["both_conf"]),
        )


# ---------------------------------------------------------------------------
# Zero-GT decision functions (inference path — no GT access possible)
# ---------------------------------------------------------------------------

def route_action(signals: PeakSignals, cfg: RouterConfig) -> Action:
    """Route one sample using ONLY its Pass-1 signals (zero GT).

    Stage 1 skip gate first, then the Stage-2 branch router.  Boundary
    semantics: skip tests are ``>=`` / ``<=``; branch tests are strict ``<``.
    """
    pc, pm, en = signals.peak_conf, signals.peak_margin_r1, signals.entropy_norm
    # Stage 1: ultra-confident -> skip Pass-2, keep Pass-1 prediction.
    if pc >= cfg.skip_conf and pm >= cfg.skip_margin and en <= cfg.skip_entropy:
        return Action.SKIP
    # Stage 2: ambiguous -> route to Pass-2 branch(es).
    if pc < cfg.both_conf:
        return Action.BOTH
    if pc < cfg.route_conf and pm < cfg.route_margin:
        return Action.FOVEAC
    return Action.RIGID035


def arbitrate_both(dist_s1_rigid035: float, dist_s1_foveac: float) -> Action:
    """Zero-GT arbitration for the BOTH action.

    Picks the Pass-2 branch whose prediction is closer to the Pass-1 prediction
    (prediction-vs-prediction distances only).  Ties break to RIGID035, the
    stronger single branch on the reference data.
    """
    return Action.RIGID035 if dist_s1_rigid035 <= dist_s1_foveac else Action.FOVEAC


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_samples(path: str | Path = DEFAULT_DATA_PATH) -> list[dict[str, Any]]:
    """Load per-sample JSONL rows and validate required fields.

    Reads the file read-only.  Raises ``ValueError`` on missing fields or
    out-of-range signal values.
    """
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = [k for k in REQUIRED_FIELDS if k not in row]
            if missing:
                raise ValueError(f"{path}:{lineno}: missing fields {missing}")
            sig = PeakSignals.from_row(row)
            for name, v in (
                ("s1_peak_conf", sig.peak_conf),
                ("s1_peak_margin_r1", sig.peak_margin_r1),
                ("s1_entropy_norm", sig.entropy_norm),
            ):
                if not (0.0 <= v <= 1.0):
                    raise ValueError(f"{path}:{lineno}: {name}={v} outside [0,1]")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no samples loaded")
    return rows


# ---------------------------------------------------------------------------
# Vectorized evaluation core
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Arrays:
    """Columnar view of per-sample fields used by fitting/scoring."""

    pc: np.ndarray        # s1_peak_conf
    pm: np.ndarray        # s1_peak_margin_r1
    en: np.ndarray        # s1_entropy_norm
    s1_hit: np.ndarray    # bool, GT-derived (scoring only)
    r_hit: np.ndarray     # bool, GT-derived p2_035_hit_uni (scoring only)
    f_hit: np.ndarray     # bool, GT-derived p2_foveac_hit_uni (scoring only)
    d_r: np.ndarray       # dist_s1_rigid035 (zero-GT prediction distance)
    d_f: np.ndarray       # dist_s1_foveac   (zero-GT prediction distance)

    @property
    def n(self) -> int:
        return int(self.pc.shape[0])


def _to_arrays(samples: Sequence[Mapping[str, Any]]) -> _Arrays:
    """Columnize samples.  Hit flags are read here for OFFLINE scoring only."""
    n = len(samples)
    if n == 0:
        raise ValueError("empty sample sequence")
    pc = np.empty(n); pm = np.empty(n); en = np.empty(n)
    s1 = np.empty(n, dtype=bool); r = np.empty(n, dtype=bool); fv = np.empty(n, dtype=bool)
    d_r = np.empty(n); d_f = np.empty(n)
    for i, s in enumerate(samples):
        pc[i] = float(s["s1_peak_conf"])
        pm[i] = float(s["s1_peak_margin_r1"])
        en[i] = float(s["s1_entropy_norm"])
        s1[i] = bool(s["s1_hit_unified"])
        r[i] = bool(s["p2_035_hit_uni"])
        fv[i] = bool(s["p2_foveac_hit_uni"])
        d_r[i] = float(s["dist_s1_rigid035"])
        d_f[i] = float(s["dist_s1_foveac"])
    return _Arrays(pc, pm, en, s1, r, fv, d_r, d_f)


@dataclass(frozen=True)
class _Mask:
    """Boolean action masks + correctness/calls vectors for one config."""

    skip: np.ndarray
    both: np.ndarray
    fovea: np.ndarray
    rigid: np.ndarray
    hit: np.ndarray       # bool correctness of the routed output
    calls: np.ndarray     # float forward calls per sample


def _apply_config(a: _Arrays, cfg: RouterConfig) -> _Mask:
    """Apply a router config vectorized; returns action masks and outcomes.

    Correctness uses GT hit flags (offline scoring only).  The BOTH outcome uses
    the zero-GT closer-to-Pass-1 arbitrator.
    """
    skip = (a.pc >= cfg.skip_conf) & (a.pm >= cfg.skip_margin) & (a.en <= cfg.skip_entropy)
    rest = ~skip
    both = rest & (a.pc < cfg.both_conf)
    fovea = rest & ~both & (a.pc < cfg.route_conf) & (a.pm < cfg.route_margin)
    rigid = rest & ~both & ~fovea
    arb_rigid = a.d_r <= a.d_f                      # zero-GT arbitrator
    hit_both = np.where(arb_rigid, a.r_hit, a.f_hit)
    hit = (
        np.where(skip, a.s1_hit, 0)
        | np.where(both, hit_both, 0)
        | np.where(fovea, a.f_hit, 0)
        | np.where(rigid, a.r_hit, 0)
    ).astype(bool)
    calls = 1.0 + rest.astype(np.float64) + both.astype(np.float64)
    return _Mask(skip, both, fovea, rigid, hit, calls)


# ---------------------------------------------------------------------------
# Public evaluation result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalResult:
    """Offline scoring of one router config on a set of samples."""

    n: int
    accuracy: float
    calls_per_sample: float
    action_counts: dict[str, int]
    action_accs: dict[str, float | None]
    skip_fraction: float
    skipped_accuracy: float | None     # Pass-1 accuracy among skipped samples
    nonskipped_accuracy: float | None  # routed-branch accuracy among non-skipped

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "accuracy": round(self.accuracy, 6),
            "calls_per_sample": round(self.calls_per_sample, 6),
            "action_counts": dict(self.action_counts),
            "action_accs": {
                k: (round(v, 6) if v is not None else None)
                for k, v in self.action_accs.items()
            },
            "skip_fraction": round(self.skip_fraction, 6),
            "skipped_accuracy": (
                round(self.skipped_accuracy, 6) if self.skipped_accuracy is not None else None
            ),
            "nonskipped_accuracy": (
                round(self.nonskipped_accuracy, 6) if self.nonskipped_accuracy is not None else None
            ),
        }


def _summarize(a: _Arrays, m: _Mask) -> EvalResult:
    n = a.n
    counts = {
        Action.SKIP.value: int(m.skip.sum()),
        Action.FOVEAC.value: int(m.fovea.sum()),
        Action.RIGID035.value: int(m.rigid.sum()),
        Action.BOTH.value: int(m.both.sum()),
    }
    masks = {
        Action.SKIP.value: m.skip,
        Action.FOVEAC.value: m.fovea,
        Action.RIGID035.value: m.rigid,
        Action.BOTH.value: m.both,
    }
    accs: dict[str, float | None] = {}
    for k, mk in masks.items():
        c = int(mk.sum())
        accs[k] = float(m.hit[mk].mean()) if c > 0 else None
    skip_frac = float(m.skip.mean())
    skipped_acc = float(a.s1_hit[m.skip].mean()) if counts[Action.SKIP.value] > 0 else None
    nonskip = ~m.skip
    nonskipped_acc = float(m.hit[nonskip].mean()) if int(nonskip.sum()) > 0 else None
    return EvalResult(
        n=n,
        accuracy=float(m.hit.mean()),
        calls_per_sample=float(m.calls.mean()),
        action_counts=counts,
        action_accs=accs,
        skip_fraction=skip_frac,
        skipped_accuracy=skipped_acc,
        nonskipped_accuracy=nonskipped_acc,
    )


def evaluate_config(samples: Sequence[Mapping[str, Any]], cfg: RouterConfig) -> EvalResult:
    """Score a router config on samples (offline; uses GT hit flags for scoring).

    Routing decisions themselves depend only on the zero-GT signals/distances.
    """
    a = _to_arrays(samples)
    return _summarize(a, _apply_config(a, cfg))


# ---------------------------------------------------------------------------
# Threshold fitting (supervised, TRAIN folds only)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ThresholdGrid:
    """Candidate values for each of the six thresholds.

    Sentinels included so the grid can express degenerate policies:
    never-skip (skip_conf=inf), skip-all (skip_conf=0.0 with skip_margin=0.0 and
    skip_entropy=inf), never-BOTH (both_conf=0.0), always-BOTH (both_conf=inf),
    never-FOVEAC (route_conf=0.0).
    """

    skip_conf: tuple[float, ...] = (0.0, 0.55, 0.65, 0.75, 0.85, 0.95, INF)
    skip_margin: tuple[float, ...] = (0.0, 0.4, 0.6, 0.8)
    skip_entropy: tuple[float, ...] = (0.15, 0.25, 0.40, INF)
    route_conf: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50)
    route_margin: tuple[float, ...] = (0.0, 0.15, 0.35, INF)
    both_conf: tuple[float, ...] = (0.0, 0.08, 0.15, INF)

    def size(self) -> int:
        return (
            len(self.skip_conf) * len(self.skip_margin) * len(self.skip_entropy)
            * len(self.route_conf) * len(self.route_margin) * len(self.both_conf)
        )


DEFAULT_GRID = ThresholdGrid()

#: Production grid for the real-data 5-fold CV (denser skip thresholds; ~50k
#: configs/fit, ~0.3 s/fit on 1,581 rows).  Unit tests use DEFAULT_GRID to stay
#: fast; both exercise the same fit_config code path.
CV_GRID = ThresholdGrid(
    skip_conf=(0.0, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, INF),
    skip_margin=(0.0, 0.20, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90),
    skip_entropy=(0.15, 0.20, 0.25, 0.30, 0.40, 0.50, INF),
    route_conf=(0.0, 0.15, 0.30, 0.50),
    route_margin=(0.0, 0.15, 0.35, INF),
    both_conf=(0.0, 0.08, 0.15, INF),
)


@dataclass(frozen=True)
class FitResult:
    """Outcome of fitting thresholds on a training set."""

    config: RouterConfig
    lam: float
    objective: float          # train accuracy - lam * train calls_per_sample
    train_accuracy: float
    train_calls_per_sample: float
    n_train: int
    grid_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "lam": self.lam,
            "objective": round(self.objective, 6),
            "train_accuracy": round(self.train_accuracy, 6),
            "train_calls_per_sample": round(self.train_calls_per_sample, 6),
            "n_train": self.n_train,
            "grid_size": self.grid_size,
        }


def fit_config(
    train_samples: Sequence[Mapping[str, Any]],
    lam: float,
    grid: ThresholdGrid = DEFAULT_GRID,
) -> FitResult:
    """Fit the six thresholds on TRAINING samples only (supervised).

    Exhaustive deterministic grid search maximizing

        objective(cfg) = accuracy_train(cfg) - lam * E[calls]_train(cfg)

    over ``grid``.  Ties break toward the FIRST config in the fixed nested-loop
    iteration order (strictly-greater update), so fitting is fully deterministic.
    GT hit flags of the training samples are used here; held-out data is never
    touched (the caller passes only training folds).
    """
    if lam < 0.0:
        raise ValueError("lam must be >= 0")
    a = _to_arrays(train_samples)

    # Precompute per-threshold-value masks once (big speedup for the grid loop).
    pc_ge = {v: a.pc >= v for v in grid.skip_conf}
    pm_ge = {v: a.pm >= v for v in grid.skip_margin}
    en_le = {v: a.en <= v for v in grid.skip_entropy}
    pc_lt = {v: a.pc < v for v in set(grid.both_conf) | set(grid.route_conf)}
    pm_lt = {v: a.pm < v for v in grid.route_margin}
    arb_rigid = a.d_r <= a.d_f
    hit_both = np.where(arb_rigid, a.r_hit, a.f_hit)
    s1f = a.s1_hit.astype(np.float64)
    rf = a.r_hit.astype(np.float64)
    ff = a.f_hit.astype(np.float64)
    hbf = hit_both.astype(np.float64)
    n = float(a.n)

    best_obj = -INF
    best_cfg: RouterConfig | None = None
    best_acc = 0.0
    best_calls = 0.0
    for sc in grid.skip_conf:
        m_pc = pc_ge[sc]
        for sm in grid.skip_margin:
            m_pc_pm = m_pc & pm_ge[sm]
            for se in grid.skip_entropy:
                skip = m_pc_pm & en_le[se]
                rest = ~skip
                n_skip = int(skip.sum())
                hits_skip = float(s1f[skip].sum())
                calls_base = 1.0 + float(rest.sum()) / n  # +1 if any pass-2
                for bc in grid.both_conf:
                    both = rest & pc_lt[bc]
                    n_both = int(both.sum())
                    hits_both = float(hbf[both].sum())
                    calls_both = calls_base + n_both / n
                    rest2 = rest & ~both
                    for rc in grid.route_conf:
                        m_pc_rc = rest2 & pc_lt[rc]
                        for rm in grid.route_margin:
                            fovea = m_pc_rc & pm_lt[rm]
                            rigid = rest2 & ~fovea
                            hits = (
                                hits_skip + hits_both
                                + float(ff[fovea].sum()) + float(rf[rigid].sum())
                            )
                            acc = hits / n
                            calls = calls_both
                            obj = acc - lam * calls
                            if obj > best_obj:
                                best_obj = obj
                                best_acc = acc
                                best_calls = calls
                                best_cfg = RouterConfig(
                                    skip_conf=sc, skip_margin=sm, skip_entropy=se,
                                    route_conf=rc, route_margin=rm, both_conf=bc,
                                )
    assert best_cfg is not None  # grid is non-empty by construction
    return FitResult(
        config=best_cfg,
        lam=float(lam),
        objective=float(best_obj),
        train_accuracy=float(best_acc),
        train_calls_per_sample=float(best_calls),
        n_train=a.n,
        grid_size=grid.size(),
    )


# ---------------------------------------------------------------------------
# Strict K-fold cross-validation
# ---------------------------------------------------------------------------

def make_folds(n: int, n_folds: int = DEFAULT_N_FOLDS, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Deterministic fold assignment: seeded permutation, fold = position % n_folds.

    Returns an int array of length n with values in [0, n_folds).  Every sample
    belongs to exactly one fold; folds are disjoint and cover all samples.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not (2 <= n_folds <= n):
        raise ValueError("need 2 <= n_folds <= n")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.empty(n, dtype=np.int64)
    folds[perm] = np.arange(n) % n_folds
    return folds


@dataclass(frozen=True)
class CVPoint:
    """One out-of-fold operating point (one lambda) of the CV curve."""

    lam: float
    accuracy: float                 # pooled OOF accuracy (each sample scored once)
    calls_per_sample: float         # pooled OOF expected forward calls per sample
    accuracy_fold_std: float        # std of per-fold OOF accuracies
    per_fold_accuracy: list[float]
    per_fold_calls: list[float]
    action_counts: dict[str, int]   # pooled OOF action counts
    configs: list[dict[str, Any]]   # per-fold fitted configs (train-only fits)
    train_accuracy_mean: float      # mean train-fold accuracy of fitted configs

    def to_dict(self) -> dict[str, Any]:
        return {
            "lam": self.lam,
            "accuracy": round(self.accuracy, 6),
            "calls_per_sample": round(self.calls_per_sample, 6),
            "accuracy_fold_std": round(self.accuracy_fold_std, 6),
            "per_fold_accuracy": [round(v, 6) for v in self.per_fold_accuracy],
            "per_fold_calls": [round(v, 6) for v in self.per_fold_calls],
            "action_counts": dict(self.action_counts),
            "configs": self.configs,
            "train_accuracy_mean": round(self.train_accuracy_mean, 6),
        }


@dataclass(frozen=True)
class CVResult:
    """Full 5-fold CV outcome: OOF curve + OOF action codes per lambda."""

    n: int
    n_folds: int
    seed: int
    lambdas: list[float]
    points: list[CVPoint]
    oof_actions: np.ndarray        # [n_lambdas, n] int8 action codes (0..3)
    folds: np.ndarray              # [n] fold ids

    def curve(self) -> list[dict[str, Any]]:
        """OOF call-count vs accuracy curve, sorted by calls_per_sample."""
        pts = sorted(self.points, key=lambda p: (p.calls_per_sample, -p.accuracy))
        return [p.to_dict() for p in pts]


_ACTION_CODE = {Action.SKIP: 0, Action.FOVEAC: 1, Action.RIGID035: 2, Action.BOTH: 3}


def five_fold_cv(
    samples: Sequence[Mapping[str, Any]],
    lambdas: Sequence[float],
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    grid: ThresholdGrid = DEFAULT_GRID,
) -> CVResult:
    """Strict K-fold CV of the router across a lambda grid.

    For each fold k and each lambda: fit thresholds on the other folds only
    (their GT), route fold k with the fitted config (zero-GT decisions), and
    score fold k with its GT exactly once.  Pooling the 5 held-out folds gives
    the OOF curve point for that lambda.  No sample's GT influences its own
    routing thresholds.
    """
    samples = list(samples)
    n = len(samples)
    lambdas = [float(x) for x in lambdas]
    if not lambdas:
        raise ValueError("lambdas must be non-empty")
    folds = make_folds(n, n_folds=n_folds, seed=seed)
    a = _to_arrays(samples)

    oof_actions = np.zeros((len(lambdas), n), dtype=np.int8)
    points: list[CVPoint] = []
    for li, lam in enumerate(lambdas):
        fold_accs: list[float] = []
        fold_calls: list[float] = []
        cfg_dicts: list[dict[str, Any]] = []
        train_accs: list[float] = []
        hit_oof = np.zeros(n, dtype=bool)
        calls_oof = np.zeros(n, dtype=np.float64)
        counts = {Action.SKIP.value: 0, Action.FOVEAC.value: 0,
                  Action.RIGID035.value: 0, Action.BOTH.value: 0}
        for k in range(n_folds):
            test_idx = np.where(folds == k)[0]
            train_idx = np.where(folds != k)[0]
            train_samples = [samples[i] for i in train_idx]
            fit = fit_config(train_samples, lam, grid=grid)
            cfg_dicts.append(fit.config.to_dict())
            train_accs.append(fit.train_accuracy)
            # Route the held-out fold: decisions use zero-GT signals only.
            sub = _Arrays(
                a.pc[test_idx], a.pm[test_idx], a.en[test_idx],
                a.s1_hit[test_idx], a.r_hit[test_idx], a.f_hit[test_idx],
                a.d_r[test_idx], a.d_f[test_idx],
            )
            m = _apply_config(sub, fit.config)
            hit_oof[test_idx] = m.hit
            calls_oof[test_idx] = m.calls
            fold_accs.append(float(m.hit.mean()))
            fold_calls.append(float(m.calls.mean()))
            for act, mk in (
                (Action.SKIP, m.skip), (Action.FOVEAC, m.fovea),
                (Action.RIGID035, m.rigid), (Action.BOTH, m.both),
            ):
                counts[act.value] += int(mk.sum())
                oof_actions[li, test_idx[mk]] = _ACTION_CODE[act]
        points.append(CVPoint(
            lam=lam,
            accuracy=float(hit_oof.mean()),
            calls_per_sample=float(calls_oof.mean()),
            accuracy_fold_std=float(np.std(fold_accs)),
            per_fold_accuracy=fold_accs,
            per_fold_calls=fold_calls,
            action_counts=counts,
            configs=cfg_dicts,
            train_accuracy_mean=float(np.mean(train_accs)),
        ))
    return CVResult(
        n=n, n_folds=n_folds, seed=seed, lambdas=lambdas,
        points=points, oof_actions=oof_actions, folds=folds,
    )


# ---------------------------------------------------------------------------
# Baselines and gate-quality analysis
# ---------------------------------------------------------------------------

def compute_baselines(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Threshold-free reference policies (no fitting -> no leakage possible).

    Includes the GT-oracle union as an explicit NOT-deployable upper bound.
    """
    a = _to_arrays(samples)
    n = a.n
    arb_rigid = a.d_r <= a.d_f
    hit_both = np.where(arb_rigid, a.r_hit, a.f_hit)

    def _row(hit: np.ndarray, calls: float) -> dict[str, Any]:
        return {
            "accuracy": round(float(hit.mean()), 6),
            "calls_per_sample": calls,
            "est_ms_per_sample": round(calls * MS_PER_FORWARD, 3),
        }

    always_both_hit = hit_both
    return {
        "s1_only": _row(a.s1_hit, 1.0),
        "always_rigid035": _row(a.r_hit, 2.0),
        "always_foveac": _row(a.f_hit, 2.0),
        "always_both_closer_to_s1_arbitration": _row(always_both_hit, 3.0),
        "oracle_union_rigid035_or_foveac_NOT_DEPLOYABLE": _row(a.r_hit | a.f_hit, 3.0),
        "mean_center_err_norm1000": {
            "s1_unified": round(float(np.mean([float(s["s1_err_uni"]) for s in samples])), 3)
            if "s1_err_uni" in samples[0] else None,
            "p2_rigid035": round(float(np.mean([float(s["p2_035_err_uni"]) for s in samples])), 3)
            if "p2_035_err_uni" in samples[0] else None,
            "p2_foveac": round(float(np.mean([float(s["p2_foveac_err_uni"]) for s in samples])), 3)
            if "p2_foveac_err_uni" in samples[0] else None,
        },
    }


def random_gate_baseline(
    samples: Sequence[Mapping[str, Any]],
    cfg: RouterConfig,
    skip_fraction: float,
    n_draws: int = 25,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Random-skip counterfactual at a matched skip fraction.

    Draws ``n_draws`` seeded random skip masks with the same overall skip
    fraction as the signal gate; non-skipped samples keep the branch the router
    config would give them.  Quantifies how much of the gate's accuracy is due
    to the signals vs merely skipping fewer/more calls.
    """
    if not (0.0 <= skip_fraction <= 1.0):
        raise ValueError("skip_fraction must be in [0,1]")
    a = _to_arrays(samples)
    n = a.n
    # Branch outcome each sample would get if NOT skipped (zero-GT route rules
    # applied to all samples, independent of the skip gate).
    arb_rigid = a.d_r <= a.d_f
    hit_both = np.where(arb_rigid, a.r_hit, a.f_hit)
    both_any = a.pc < cfg.both_conf
    fovea_any = ~both_any & (a.pc < cfg.route_conf) & (a.pm < cfg.route_margin)
    rigid_any = ~both_any & ~fovea_any
    nonskip_hit_any = (
        np.where(both_any, hit_both, 0)
        | np.where(fovea_any, a.f_hit, 0)
        | np.where(rigid_any, a.r_hit, 0)
    ).astype(bool)

    rng = np.random.default_rng(seed)
    k = int(round(skip_fraction * n))
    accs: list[float] = []
    for _ in range(n_draws):
        skip_mask = np.zeros(n, dtype=bool)
        if k > 0:
            skip_mask[rng.permutation(n)[:k]] = True
        hit = np.where(skip_mask, a.s1_hit, nonskip_hit_any)
        accs.append(float(hit.mean()))
    return {
        "skip_fraction": round(skip_fraction, 6),
        "n_draws": n_draws,
        "mean_accuracy": round(float(np.mean(accs)), 6),
        "std_accuracy": round(float(np.std(accs)), 6),
        "calls_per_sample": round(1.0 + (1.0 - skip_fraction), 6),
    }


# ---------------------------------------------------------------------------
# metrics.json schema validation
# ---------------------------------------------------------------------------

METRICS_REQUIRED_KEYS = (
    "job_id", "subcat", "title", "test_exit", "tests_passed", "tests_failed",
    "key_metrics", "leakage_check", "notes",
)


def validate_metrics_dict(d: Mapping[str, Any]) -> list[str]:
    """Return a list of schema errors for a metrics dict (empty == valid)."""
    errors: list[str] = []
    for k in METRICS_REQUIRED_KEYS:
        if k not in d:
            errors.append(f"missing required key: {k}")
    if "job_id" in d and d["job_id"] != JOB_ID:
        errors.append(f"job_id must be {JOB_ID!r}, got {d['job_id']!r}")
    for k in ("test_exit", "tests_passed", "tests_failed"):
        if k in d and not isinstance(d[k], int):
            errors.append(f"{k} must be an int")
    if "test_exit" in d and isinstance(d["test_exit"], int) and d["test_exit"] != 0:
        errors.append("test_exit must be 0")
    if "tests_failed" in d and isinstance(d["tests_failed"], int) and d["tests_failed"] != 0:
        errors.append("tests_failed must be 0")
    if "key_metrics" in d and not isinstance(d["key_metrics"], dict):
        errors.append("key_metrics must be a dict")
    for k in ("leakage_check", "notes", "subcat", "title"):
        if k in d and not isinstance(d[k], str):
            errors.append(f"{k} must be a str")
    return errors
