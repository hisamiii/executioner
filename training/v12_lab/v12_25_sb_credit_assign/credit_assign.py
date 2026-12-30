"""Stage B multi-step credit assignment for the Helix Desktop Executioner.

Job: ``v12_25_sb_credit_assign`` (category ``executioner v12_lab / stage_b_jury``).

This module combines four mechanisms into one coherent credit-assignment
pipeline for multi-step GUI trajectories (schema ``helix-exec-v1``):

1. **Terminal Jury verdict -> discounted terminal reward.**
   The Jury (fast async watchdog, SPEC.md 3-tier architecture) emits a
   terminal-only verdict at episode end.  It is converted to a scalar
   terminal reward with the SPEC Stage B/C formula
   ``R = w_success*score - alpha*steps - beta*wall_s - gamma_esc*escalations
   - delta*unsafe_clicks`` and discounted back to every step through the
   standard return-to-go recursion.

2. **Potential-based reward shaping (PBRS) with optimal-policy invariance.**
   Per Ng, Harada & Russell (1999), adding
   ``F(s, s') = gamma * Phi(s') - Phi(s)`` to the reward leaves the optimal
   policy unchanged.  For episodic tasks the guarantee is *exact* when
   ``Phi(terminal) = 0``: every trajectory from ``s_0`` then satisfies
   ``G_shaped(tau) = G_orig(tau) - Phi(s_0)``, a constant shift that
   preserves the ordering of all policies.  This module enforces
   ``terminal_potential == 0.0`` (raise on violation) and ships
   :func:`telescoping_identity` so the identity
   ``sum_t gamma^t F_t = gamma^T Phi(s_T) - Phi(s_0)`` is machine-checkable.

3. **Loop penalties expressed INSIDE the potential.**
   Stall counters (consecutive non-progress steps) and visit counters
   (revisits of the same progress signature) are history features, so the
   state is augmented to ``(s, stall, visits)`` to keep the MDP Markov.
   The penalties ``-lambda_stall*min(stall, cap)`` and
   ``-lambda_visit*min(visits, cap)`` live inside ``Phi`` on the augmented
   state, which means the Ng et al. invariance theorem still applies
   verbatim on the augmented MDP -- looping is discouraged *without*
   breaking the optimal-policy invariance guarantee.  Counters are capped
   so ``Phi`` stays bounded (bounded potentials keep the truncated-episode
   boundary error ``<= gamma^T * max|Phi|`` small).

4. **DPO preference pairs from branching rollouts.**
   From a shared prefix state, K branches are rolled out to termination and
   scored by their shaped discounted return-to-go from the divergence
   point.  Ordered branch pairs whose score gap exceeds a margin become
   (chosen, rejected) DPO pairs; near-ties are skipped as ambiguous.
   :func:`dpo_loss_scalar` / :func:`dpo_loss_torch` implement the standard
   DPO objective (Rafailov et al., 2023) with a reference model.

Zero-GT-peeking contract
------------------------
``StepState`` carries **agent-observable features only** (checklist
progress, slot fills, pixel-change ratio, transition tag).  Oracle / GT
fields from ``schema.py`` (``target_bbox_px``, ``target_element_id``,
``oracle_verified``, ...) are deliberately absent: per-step shaping must
never peek at ground truth.  The Jury verdict is terminal-only, which is
legitimate (it *is* the reward).  ``test_module.py`` enforces this with a
source scan.

All functions are pure and deterministic: same input -> same output, no
global state, no I/O.  torch is an optional dependency (only needed for
:func:`dpo_loss_torch`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

# ---------------------------------------------------------------------------
# Constants mirroring schema.py (helix-exec-v1).  Kept local so this module is
# self-contained and importable without the parent directory on sys.path.
# ---------------------------------------------------------------------------

NUM_STRING_SLOTS = 8  # $S0..$S7

STATE_TRANSITIONS: tuple[str, ...] = (
    "stay",
    "advance_checklist",
    "retry",
    "backtrack",
    "done",
    "escalate",
)

# Fields that must NEVER appear in the per-step shaping path (GT peeking).
FORBIDDEN_GT_FIELDS: tuple[str, ...] = (
    "target_bbox_px",
    "target_element_id",
    "oracle_verified",
    "oracle_details",
    "gt_bbox",
    "gt_center",
)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepState:
    """Agent-observable state features after one Executioner motor tick.

    Attributes
    ----------
    checklist_done:
        Number of Jury-checklist items marked ``done`` (agent-observable
        progress; the checklist itself is Jury-authored, not GT).
    checklist_total:
        Total number of checklist items (``>= 1``; guarded downstream).
    slots_filled:
        Number of filled string slots ``$S0..$S7`` (``0..8``).
    px_changed_pct:
        Fraction of viewport pixels changed by this step, ``0..100``.
    state_transition:
        One of :data:`STATE_TRANSITIONS`.
    reversible:
        Whether the action was reversible (irreversible actions feed the
        unsafe-click penalty at the terminal verdict).
    terminal:
        True iff this state ends the episode (Jury verdict applies here).
    """

    checklist_done: int
    checklist_total: int
    slots_filled: int
    px_changed_pct: float
    state_transition: str
    reversible: bool
    terminal: bool = False

    def __post_init__(self) -> None:
        if self.checklist_total < 0:
            raise ValueError(f"checklist_total must be >= 0, got {self.checklist_total}")
        if not 0 <= self.slots_filled <= NUM_STRING_SLOTS:
            raise ValueError(f"slots_filled out of range: {self.slots_filled}")
        if not math.isfinite(self.px_changed_pct) or not 0.0 <= self.px_changed_pct <= 100.0:
            raise ValueError(f"px_changed_pct out of [0,100]: {self.px_changed_pct}")
        if self.state_transition not in STATE_TRANSITIONS:
            raise ValueError(f"invalid state_transition: {self.state_transition!r}")
        if self.checklist_done < 0 or self.checklist_done > self.checklist_total:
            raise ValueError(
                f"checklist_done={self.checklist_done} inconsistent with total={self.checklist_total}"
            )


@dataclass(frozen=True)
class JuryVerdict:
    """Terminal-only reward signal emitted by the Jury watchdog at episode end.

    This is the *only* place oracle-grade information enters the pipeline,
    and only after the episode is over (it is the reward, not a per-step
    feature).
    """

    score: float          # [-1, 1]: +1 pass, 0 partial/abort, -1 fail
    n_steps: int          # total motor ticks in the episode
    wall_seconds: float   # episode wall time
    escalations: int      # frontier (Judge) escalations
    unsafe_clicks: int    # irreversible clicks performed without signoff
    success: bool         # binary task-completion flag

    def __post_init__(self) -> None:
        if not math.isfinite(self.score) or not -1.0 <= self.score <= 1.0:
            raise ValueError(f"verdict score out of [-1,1]: {self.score}")
        if self.n_steps < 0 or self.escalations < 0 or self.unsafe_clicks < 0:
            raise ValueError("verdict counters must be >= 0")
        if not math.isfinite(self.wall_seconds) or self.wall_seconds < 0.0:
            raise ValueError(f"invalid wall_seconds: {self.wall_seconds}")


@dataclass(frozen=True)
class ShapingConfig:
    """All coefficients of the credit-assignment pipeline.

    Potential (on the history-augmented state)::

        Phi(s, stall, visits) = w_progress * (done/total)
                              + w_slots     * (slots_filled/8)
                              - lambda_stall * min(stall, stall_cap)
                              - lambda_visit * min(visits, visit_cap)

    with ``Phi(terminal) = terminal_potential`` (must be ``0.0`` for exact
    episodic invariance; enforced by :func:`shape_trajectory`).

    Terminal reward (SPEC Stage B/C)::

        R = w_success*score - alpha_steps*n_steps - beta_wall*wall_seconds
            - gamma_escalations*escalations - delta_unsafe*unsafe_clicks
    """

    gamma: float = 0.97
    # potential weights
    w_progress: float = 1.0
    w_slots: float = 0.15
    lambda_stall: float = 0.05
    lambda_visit: float = 0.03
    stall_cap: int = 8
    visit_cap: int = 4
    loop_px_epsilon: float = 0.5   # px_changed_pct below this + no progress => stall
    terminal_potential: float = 0.0
    # terminal reward weights (SPEC: success - alpha*steps - beta*wall - gamma*esc)
    w_success: float = 1.0
    alpha_steps: float = 0.02
    beta_wall: float = 0.01
    gamma_escalations: float = 0.3
    delta_unsafe: float = 1.0
    # per-step base cost (speed penalty, SPEC Stage B "alpha*steps" per tick)
    step_cost: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.gamma) or not 0.0 < self.gamma <= 1.0:
            raise ValueError(f"gamma must be in (0,1], got {self.gamma}")
        if self.stall_cap < 0 or self.visit_cap < 0:
            raise ValueError("caps must be >= 0")
        if not 0.0 <= self.loop_px_epsilon <= 100.0:
            raise ValueError(f"loop_px_epsilon out of [0,100]: {self.loop_px_epsilon}")
        for name in (
            "w_progress", "w_slots", "lambda_stall", "lambda_visit",
            "w_success", "alpha_steps", "beta_wall", "gamma_escalations",
            "delta_unsafe", "step_cost", "terminal_potential",
        ):
            v = getattr(self, name)
            if not math.isfinite(v):
                raise ValueError(f"config field {name} must be finite, got {v}")

    @property
    def param_count(self) -> int:
        """Number of scalar coefficients (the module itself is parameter-free)."""
        return len(self.__dataclass_fields__)  # type: ignore[attr-defined]


@dataclass(frozen=True)
class AugmentedState:
    """Markov state augmentation: observable state + loop-history features."""

    state: StepState
    stall: int    # consecutive steps with no checklist progress and tiny px delta
    visits: int   # prior visits to the same progress signature
    index: int    # position in the trajectory


@dataclass(frozen=True)
class ShapedTrajectory:
    """Result of shaping one episode."""

    step_rewards: tuple[float, ...]       # r_t = step_cost + F_t, t = 0..T-1
    shaping_rewards: tuple[float, ...]    # F_t only
    returns_to_go: tuple[float, ...]      # G_t for action t (includes terminal)
    terminal_reward: float                # R from the Jury verdict
    total_return: float                   # G_0
    base_return: float                    # G_0 without shaping (step costs + terminal only)
    telescoping_lhs: float                # sum_t gamma^t F_t
    telescoping_rhs: float                # gamma^T Phi(s_T) - Phi(s_0)
    telescoping_abs_err: float
    potentials: tuple[float, ...]         # Phi(s_t) for t = 0..T
    terminated: bool                      # True iff s_T is terminal


@dataclass(frozen=True)
class Branch:
    """One rollout in a branching group sharing a common prefix.

    ``states`` is the full state sequence ``s_0..s_T`` with ``s_T.terminal``.
    All branches in a group must agree on ``diverge_idx`` and on
    ``states[0..diverge_idx]`` (the shared prefix including the state in
    which the divergent action is taken).
    """

    branch_id: str
    states: tuple[StepState, ...]
    verdict: JuryVerdict
    diverge_idx: int  # action index at which this group of branches diverges


@dataclass(frozen=True)
class PreferencePair:
    """A DPO (chosen, rejected) pair constructed from two branches."""

    chosen_id: str
    rejected_id: str
    chosen_return: float
    rejected_return: float
    margin: float
    diverge_idx: int


# ---------------------------------------------------------------------------
# History augmentation (loop features)
# ---------------------------------------------------------------------------

def _progress_signature(state: StepState) -> tuple[int, int]:
    """Abstract progress signature used for visit counting."""
    return (state.checklist_done, state.slots_filled)


def augment_history(states: Sequence[StepState], cfg: ShapingConfig) -> list[AugmentedState]:
    """Attach stall/visit counters to every state, making the state Markov.

    * ``stall`` increments when the checklist progress signature is unchanged
      AND ``px_changed_pct < cfg.loop_px_epsilon`` (a "spin" step that changed
      almost nothing on screen); otherwise it resets to 0.
    * ``visits`` counts how many earlier states in the episode shared the same
      progress signature (revisit detection).

    The terminal state always gets ``stall = 0`` (it ends the episode).
    """
    if len(states) == 0:
        raise ValueError("states must be non-empty")
    out: list[AugmentedState] = []
    seen: dict[tuple[int, int], int] = {}
    stall = 0
    prev_sig: tuple[int, int] | None = None
    for i, s in enumerate(states):
        sig = _progress_signature(s)
        visits = seen.get(sig, 0)
        if s.terminal:
            stall = 0
        elif prev_sig is not None and sig == prev_sig and s.px_changed_pct < cfg.loop_px_epsilon:
            stall += 1
        else:
            stall = 0
        out.append(AugmentedState(state=s, stall=stall, visits=visits, index=i))
        seen[sig] = visits + 1
        prev_sig = sig
    return out


# ---------------------------------------------------------------------------
# Potential-based shaping (Ng, Harada & Russell 1999)
# ---------------------------------------------------------------------------

def potential(aug: AugmentedState, cfg: ShapingConfig) -> float:
    """Potential Phi on the history-augmented state.

    Terminal states return ``cfg.terminal_potential`` (``0.0`` by default,
    which is what makes the episodic invariance exact).
    """
    s = aug.state
    if s.terminal:
        return cfg.terminal_potential
    total = max(s.checklist_total, 1)
    prog = s.checklist_done / total
    slots = s.slots_filled / float(NUM_STRING_SLOTS)
    phi = cfg.w_progress * prog + cfg.w_slots * slots
    phi -= cfg.lambda_stall * min(aug.stall, cfg.stall_cap)
    phi -= cfg.lambda_visit * min(aug.visits, cfg.visit_cap)
    return phi


def shaping_reward(phi_prev: float, phi_next: float, gamma: float) -> float:
    """PBRS shaping reward F = gamma * Phi(s') - Phi(s)."""
    return gamma * phi_next - phi_prev


def telescoping_identity(states: Sequence[StepState], cfg: ShapingConfig) -> tuple[float, float, float]:
    """Verify sum_t gamma^t F_t == gamma^T Phi(s_T) - Phi(s_0).

    Returns ``(lhs, rhs, abs_err)``.  This identity is exact for ANY
    potential; with ``Phi(s_T) = 0`` (terminal) it reduces to
    ``sum_t gamma^t F_t = -Phi(s_0)``, a constant across all trajectories
    from ``s_0`` -- the core of the optimal-policy invariance guarantee.
    """
    augs = augment_history(states, cfg)
    phis = [potential(a, cfg) for a in augs]
    T = len(states) - 1  # number of transitions
    lhs = 0.0
    for t in range(T):
        f = shaping_reward(phis[t], phis[t + 1], cfg.gamma)
        lhs += (cfg.gamma ** t) * f
    rhs = (cfg.gamma ** T) * phis[T] - phis[0]
    return lhs, rhs, abs(lhs - rhs)


# ---------------------------------------------------------------------------
# Terminal Jury verdict -> discounted terminal reward
# ---------------------------------------------------------------------------

def terminal_reward(verdict: JuryVerdict, cfg: ShapingConfig) -> float:
    """SPEC Stage B/C terminal reward from the Jury verdict.

    ``R = w_success*score - alpha_steps*n_steps - beta_wall*wall_seconds
         - gamma_escalations*escalations - delta_unsafe*unsafe_clicks``
    """
    return (
        cfg.w_success * verdict.score
        - cfg.alpha_steps * verdict.n_steps
        - cfg.beta_wall * verdict.wall_seconds
        - cfg.gamma_escalations * verdict.escalations
        - cfg.delta_unsafe * verdict.unsafe_clicks
    )


def returns_to_go(
    step_rewards: Sequence[float],
    terminal_r: float,
    gamma: float,
) -> list[float]:
    """Discounted return-to-go G_t for each action t.

    ``G_t = sum_{k>=t} gamma^(k-t) r_k + gamma^(T-t) * R`` where ``T`` is the
    number of steps and ``R`` the terminal reward received after the last
    step.  Computed with the exact backward recursion
    ``G_t = r_t + gamma * G_{t+1}``, ``G_{T-1} = r_{T-1} + gamma * R``.
    """
    T = len(step_rewards)
    G = [0.0] * T
    nxt = terminal_r
    for t in range(T - 1, -1, -1):
        nxt = step_rewards[t] + gamma * nxt
        G[t] = nxt
    return G


# ---------------------------------------------------------------------------
# Full trajectory shaping
# ---------------------------------------------------------------------------

def shape_trajectory(
    states: Sequence[StepState],
    verdict: JuryVerdict,
    cfg: ShapingConfig,
    *,
    allow_nonzero_terminal_potential: bool = False,
) -> ShapedTrajectory:
    """Shape one episode: PBRS rewards + step costs + discounted Jury reward.

    Parameters
    ----------
    states:
        Full state sequence ``s_0..s_T`` (``len >= 2``); ``s_T`` should be
        terminal for exact invariance (truncated episodes are handled and
        flagged, with boundary error bounded by ``gamma^T * max|Phi|``).
    verdict:
        Terminal Jury verdict (converted to the terminal reward).
    cfg:
        Shaping configuration.
    allow_nonzero_terminal_potential:
        Escape hatch that permits ``cfg.terminal_potential != 0``.  NOT
        recommended: it voids the exact episodic invariance guarantee (see
        NOTES.md).  Exists so the boundary condition itself can be tested.

    Raises
    ------
    ValueError
        On malformed input, or on ``terminal_potential != 0`` without the
        escape hatch.
    """
    if len(states) < 2:
        raise ValueError("states must have at least 2 entries (s_0..s_T)")
    if not allow_nonzero_terminal_potential and cfg.terminal_potential != 0.0:
        raise ValueError(
            "terminal_potential must be 0.0 for exact episodic invariance "
            "(pass allow_nonzero_terminal_potential=True to override)"
        )
    if any(s.terminal for s in states[:-1]):
        raise ValueError("only the last state may be terminal")

    augs = augment_history(states, cfg)
    phis = [potential(a, cfg) for a in augs]
    T = len(states) - 1
    gamma = cfg.gamma

    shaping: list[float] = []
    step_rewards: list[float] = []
    for t in range(T):
        f = shaping_reward(phis[t], phis[t + 1], gamma)
        shaping.append(f)
        step_rewards.append(cfg.step_cost + f)

    R = terminal_reward(verdict, cfg)
    G = returns_to_go(step_rewards, R, gamma)

    # Base return: same episode WITHOUT shaping (step costs + terminal only).
    base_step = [cfg.step_cost] * T
    G_base = returns_to_go(base_step, R, gamma)

    lhs = 0.0
    for t in range(T):
        lhs += (gamma ** t) * shaping[t]
    rhs = (gamma ** T) * phis[T] - phis[0]

    return ShapedTrajectory(
        step_rewards=tuple(step_rewards),
        shaping_rewards=tuple(shaping),
        returns_to_go=tuple(G),
        terminal_reward=R,
        total_return=G[0],
        base_return=G_base[0],
        telescoping_lhs=lhs,
        telescoping_rhs=rhs,
        telescoping_abs_err=abs(lhs - rhs),
        potentials=tuple(phis),
        terminated=states[-1].terminal,
    )


def shaped_return_shift(st: ShapedTrajectory) -> float:
    """G_shaped - G_base for a shaped trajectory.

    Exactly ``gamma^T * Phi(s_T) - Phi(s_0)``; equals ``-Phi(s_0)`` (a
    constant) when the episode terminates with ``Phi(terminal) = 0``.
    """
    return st.total_return - st.base_return


# ---------------------------------------------------------------------------
# Group-relative advantages (GRPO-style, cf. stage_a_grpo.py)
# ---------------------------------------------------------------------------

def group_relative_advantages(returns: Sequence[float], eps: float = 1e-4) -> list[float]:
    """GRPO-style group normalization: ``A_i = (R_i - mean) / (std + eps)``.

    Zero-variance groups yield all-zero advantages (no NaN, no gradient) --
    matches the zero-variance guard in ``stage_a_grpo.py``.
    """
    n = len(returns)
    if n == 0:
        return []
    mean = sum(returns) / n
    var = sum((r - mean) ** 2 for r in returns) / n
    std = math.sqrt(var)
    if std < 1e-12:
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in returns]


def branch_step_advantages(
    branch_returns: Sequence[Sequence[float]],
    eps: float = 1e-4,
) -> list[list[float]]:
    """Step-level group baseline across branching rollouts.

    For each step index ``t``, the baseline is the mean of ``G_t`` over the
    branches that contain step ``t``; advantages are group-normalized per
    step.  Branches may have different lengths.
    """
    if len(branch_returns) == 0:
        return []
    max_len = max(len(b) for b in branch_returns)
    out: list[list[float]] = [[] for _ in branch_returns]
    for t in range(max_len):
        col = [b[t] for b in branch_returns if t < len(b)]
        adv_col = group_relative_advantages(col, eps=eps)
        k = 0
        for i, b in enumerate(branch_returns):
            if t < len(b):
                out[i].append(adv_col[k])
                k += 1
    return out


# ---------------------------------------------------------------------------
# DPO preference-pair construction from branching rollouts
# ---------------------------------------------------------------------------

def score_branch(branch: Branch, cfg: ShapingConfig) -> float:
    """Shaped discounted return-to-go from the branch's divergence point.

    Because all branches in a group share the prefix ``states[0..diverge_idx]``,
    comparing ``G_{diverge_idx}`` across branches compares exactly the
    continuation quality (the shared prefix contributes an identical constant).
    """
    if not 0 <= branch.diverge_idx < len(branch.states) - 1:
        raise ValueError(
            f"branch {branch.branch_id!r}: diverge_idx={branch.diverge_idx} out of range "
            f"for {len(branch.states)} states"
        )
    st = shape_trajectory(branch.states, branch.verdict, cfg)
    return st.returns_to_go[branch.diverge_idx]


def _validate_branch_group(branches: Sequence[Branch]) -> int:
    """Validate a branching group; return the shared diverge_idx."""
    if len(branches) < 2:
        raise ValueError("need at least 2 branches to build preference pairs")
    d0 = branches[0].diverge_idx
    prefix = branches[0].states[: d0 + 1]
    for b in branches[1:]:
        if b.diverge_idx != d0:
            raise ValueError(
                f"branch {b.branch_id!r}: diverge_idx {b.diverge_idx} != group {d0}"
            )
        if b.states[: d0 + 1] != prefix:
            raise ValueError(
                f"branch {b.branch_id!r}: shared prefix states[0..{d0}] differ from group"
            )
    ids = [b.branch_id for b in branches]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate branch_id(s): {ids}")
    return d0


def build_preference_pairs(
    branches: Sequence[Branch],
    cfg: ShapingConfig,
    margin: float = 0.0,
    tie_eps: float = 1e-12,
) -> list[PreferencePair]:
    """Construct DPO (chosen, rejected) pairs from a branching rollout group.

    Each branch is scored by :func:`score_branch`.  For every unordered pair
    of branches, a preference pair is emitted iff the score gap strictly
    exceeds ``max(margin, tie_eps)``; near-ties are skipped as ambiguous.
    Exact ties never produce a pair.

    ``tie_eps`` guards against floating-point noise turning exact ties into
    phantom pairs: two branches whose scores are equal in real arithmetic
    can differ by ~1 ULP (~1e-16) after shaped summation, which a
    ``margin=0.0`` rule would misread as a strict preference.  Set
    ``tie_eps=0.0`` to disable the guard.  Output ordering is deterministic
    (sorted by branch_id, then pair order).
    """
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(f"margin must be finite and >= 0, got {margin}")
    if not math.isfinite(tie_eps) or tie_eps < 0.0:
        raise ValueError(f"tie_eps must be finite and >= 0, got {tie_eps}")
    threshold = max(margin, tie_eps)
    d0 = _validate_branch_group(branches)
    scores = {b.branch_id: score_branch(b, cfg) for b in branches}
    ids = sorted(scores)
    pairs: list[PreferencePair] = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            diff = scores[a] - scores[b]
            if diff > threshold:
                pairs.append(PreferencePair(a, b, scores[a], scores[b], diff, d0))
            elif -diff > threshold:
                pairs.append(PreferencePair(b, a, scores[b], scores[a], -diff, d0))
            # else: within margin/tie_eps -> ambiguous, skip
    pairs.sort(key=lambda p: (p.chosen_id, p.rejected_id))
    return pairs


# ---------------------------------------------------------------------------
# DPO loss (Rafailov et al., 2023)
# ---------------------------------------------------------------------------

def _softplus(x: float) -> float:
    """Numerically stable log(1 + exp(x))."""
    if x > 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def dpo_loss_scalar(
    logp_chosen: float,
    logp_rejected: float,
    ref_logp_chosen: float,
    ref_logp_rejected: float,
    beta: float,
) -> float:
    """Standard DPO loss for a single preference pair.

    ``L = -log sigmoid(beta * [(logp_c - ref_c) - (logp_r - ref_r)])``

    computed as ``softplus(-logits)`` for numerical stability.  When the
    policy equals the reference (or ``beta == 0``), ``L = log(2)``.
    """
    if not beta >= 0.0 or not math.isfinite(beta):
        raise ValueError(f"beta must be finite and >= 0, got {beta}")
    for name, v in (
        ("logp_chosen", logp_chosen),
        ("logp_rejected", logp_rejected),
        ("ref_logp_chosen", ref_logp_chosen),
        ("ref_logp_rejected", ref_logp_rejected),
    ):
        if not math.isfinite(v):
            raise ValueError(f"{name} must be finite, got {v}")
    logits = beta * ((logp_chosen - ref_logp_chosen) - (logp_rejected - ref_logp_rejected))
    return _softplus(-logits)


def dpo_loss_torch(
    logp_chosen: "object",
    logp_rejected: "object",
    ref_logp_chosen: "object",
    ref_logp_rejected: "object",
    beta: float,
):
    """Batched DPO loss on torch tensors (mean over the batch).

    Tensors may carry gradients; the reference log-probs should be detached
    by the caller.  torch is imported lazily so the rest of the module stays
    torch-free.
    """
    import torch  # lazy, optional dependency
    import torch.nn.functional as F

    logits = beta * ((logp_chosen - ref_logp_chosen) - (logp_rejected - ref_logp_rejected))
    return F.softplus(-logits).mean()


# ---------------------------------------------------------------------------
# Zero-GT-peeking guard
# ---------------------------------------------------------------------------

def scan_source_for_gt_peeking(source: str) -> list[str]:
    """Return forbidden GT/oracle field names found in ``source``.

    Used by the test suite to guarantee the shaping path never references
    ground-truth fields from ``schema.py``.  The Jury verdict fields are
    terminal-only and therefore legitimate; they are not in the forbidden
    list.
    """
    hits = []
    for field in FORBIDDEN_GT_FIELDS:
        if field in source:
            hits.append(field)
    return hits
