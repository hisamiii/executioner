"""AEPO advantage normalizer + asymmetric-clip GRPO surrogate + dynamic KL controller.

Job: ``v12_18_grpo_aepo_adv_norm`` (executioner ``v12_lab`` / ``v12_heads_and_grpo``,
``$0 CU`` CPU-only). Drop-in replacement hardening for the GRPO loss stack in
``training/stage_a_grpo.py`` (:func:`compute_grpo_loss`), implementing:

1. :func:`aepo_normalize_advantages` — group-relative advantage
   ``A_i = (R_i - mean(R)) / (std(R) + eps)`` with
     - degenerate zero-variance group safety: groups with
       ``std(R) <= zero_var_tol * max(1, |mean(R)|)`` get ``A == 0`` *exactly*
       (no NaN, no div0, scale-aware tolerance so constant rewards at any
       magnitude are caught),
     - exact per-group re-centering: after all reweighting, every active group
       is re-centered so ``mean(A) == 0`` up to float32 rounding,
     - AEPO entropy-weighted negative-advantage boost (InfiGUI-G1,
       arXiv:2508.05731): negative advantages are multiplied by
       ``1 + neg_adv_boost * (1 - entropy_norm)`` so overconfident (low-entropy)
       rows push harder away from bad actions,
     - NaN/Inf reward sanitization and row-level validity masking.
2. :func:`asymmetric_clip_surrogate` — PPO/GRPO clipped surrogate with
   *asymmetric* clip ranges: ``eps_pos`` for ``A >= 0`` and ``eps_neg`` for
   ``A < 0``. A wider ``eps_neg`` lets the policy decrease the probability of
   bad actions faster before the gradient is clipped to zero. Clip ranges may
   be per-row tensors (used for entropy-weighted clip widening).
3. :class:`DynamicKLController` — log-space multiplicative proportional
   controller that adapts ``beta_kl`` toward a target KL with a deadband and
   hard ``[min_beta, max_beta]`` bounds. Safe against NaN/Inf observations and
   overflow.
4. :func:`aepo_grpo_loss` — full wiring: normalized advantages -> asymmetric
   clipped surrogate -> adaptive AEPO entropy bonus -> non-negative Schulman
   k3 KL penalized with the current dynamic ``beta_kl``.

All functions are pure PyTorch (CPU/CUDA/XLA), float32, static-shape, and free
of host syncs. The only stateful object is :class:`DynamicKLController`.
Default hyperparameters match ``StageAGrpoConfig`` in ``stage_a_grpo.py`` so
the module integrates without retuning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = [
    "AEPOConfig",
    "DynamicKLController",
    "aepo_grpo_loss",
    "aepo_normalize_advantages",
    "asymmetric_clip_surrogate",
    "k3_kl",
    "policy_entropy_norm",
]

Number = Union[float, torch.Tensor]


@dataclass
class AEPOConfig:
    """Hyperparameters for the AEPO advantage / asymmetric-clip / KL stack.

    Defaults mirror ``StageAGrpoConfig`` (``stage_a_grpo.py``) except the two
    additions this job introduces: ``clip_eps_neg`` (asymmetric downside clip)
    and the dynamic-KL controller fields.
    """

    # --- advantage normalization ---
    adv_eps: float = 1e-4          # denominator guard: A = (R - mean) / (std + adv_eps)
    zero_var_tol: float = 1e-6     # std <= zero_var_tol * max(1, |mean|) -> degenerate group
    sanitize_rewards: bool = True  # map NaN/Inf rewards to 0.0 before statistics
    # --- AEPO entropy weighting (arXiv:2508.05731) ---
    target_entropy_frac: float = 0.20   # target normalized entropy H/log(P)
    entropy_coef: float = 0.02          # base entropy-bonus coefficient
    max_entropy_coef: float = 0.08      # hard cap on the adaptive coefficient
    neg_adv_boost: float = 0.25         # negative-advantage gain at zero entropy
    entropy_weighted_clip: bool = True  # widen eps_neg on low-entropy rows
    # --- asymmetric clipping ---
    clip_eps_pos: float = 0.20     # clip range for A >= 0 (matches legacy clip_eps)
    clip_eps_neg: float = 0.30     # clip range for A < 0 (wider -> faster unlearning)
    ratio_clamp: float = 10.0      # log-ratio clamp before exp (overflow safety)
    # --- dynamic KL controller ---
    target_kl: float = 0.02        # desired mean k3 KL(pi || pi_ref) per step
    init_beta_kl: float = 0.02     # initial beta (matches legacy beta_kl)
    min_beta_kl: float = 0.0
    max_beta_kl: float = 0.5
    kl_lr: float = 0.5             # log-space controller gain
    kl_deadband: float = 0.25      # |relative KL error| <= deadband -> no update


# ---------------------------------------------------------------------------
# Entropy
# ---------------------------------------------------------------------------

def policy_entropy_norm(
    logits: torch.Tensor,
    tau: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row policy entropy, normalized and raw.

    Args:
        logits: ``[B, P]`` pointer logits.
        tau: softmax temperature (clamped to >= 1e-4).

    Returns:
        ``(ent_norm, ent_raw)`` where ``ent_norm`` is ``[B]`` in ``[0, 1]``
        (``H(p) / log(P)``) and ``ent_raw`` is ``[B]`` the unnormalized
        entropy ``H(p)`` in nats. Both carry gradients w.r.t. ``logits``.
    """
    t = max(float(tau), 1e-4)
    log_p = F.log_softmax(logits.float() / t, dim=-1)
    p = log_p.exp()
    ent_raw = -(p * log_p).sum(dim=-1)  # [B]
    max_ent = math.log(max(int(logits.shape[-1]), 2))
    ent_norm = (ent_raw / max_ent).clamp(0.0, 1.0)
    return ent_norm, ent_raw


# ---------------------------------------------------------------------------
# Advantage normalization
# ---------------------------------------------------------------------------

def aepo_normalize_advantages(
    rewards: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    *,
    adv_eps: float = 1e-4,
    zero_var_tol: float = 1e-6,
    entropy_norm: Optional[torch.Tensor] = None,
    neg_adv_boost: float = 0.0,
    sanitize: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Group-relative AEPO advantage with degenerate-group safety.

    Computes ``A_i = (R_i - mean(R)) / (std(R) + adv_eps)`` per rollout group
    (row), then applies, in order:

    1. optional AEPO negative-advantage boost scaled by ``1 - entropy_norm``,
    2. exact per-group re-centering (subtract the group mean of ``A``),
    3. hard masking: degenerate (zero-variance) groups and invalid rows get
       ``A == 0.0`` exactly.

    Degenerate detection is scale-aware: a group is degenerate when
    ``std(R) <= zero_var_tol * max(1, |mean(R)|)``, so constant reward groups
    are caught at any reward magnitude (float32 rounding on large constant
    rewards cannot produce a spurious non-zero advantage).

    Args:
        rewards: ``[B, G]`` per-rollout rewards. Detached internally.
        valid_mask: optional ``[B]`` row-level mask (``> 0`` means valid).
            Matches the ``sample_weight`` convention of ``stage_a_grpo.py``.
        adv_eps: denominator guard epsilon.
        zero_var_tol: relative zero-variance tolerance (see above).
        entropy_norm: optional ``[B]`` normalized entropy in ``[0, 1]`` used
            for the AEPO negative-advantage boost. Detached internally.
        neg_adv_boost: boost gain; ``0`` disables the boost.
        sanitize: if True, NaN/Inf rewards are mapped to ``0.0`` first.

    Returns:
        ``(adv, info)``: ``adv`` is the detached ``[B, G]`` advantage;
        ``info`` contains ``group_mean`` ``[B]``, ``group_std`` ``[B]``,
        ``degenerate_mask`` ``[B]`` (bool), ``active_mask`` ``[B]`` (float,
        ``1`` where the group is valid *and* non-degenerate), and
        ``max_abs_group_adv_mean`` (scalar, max over active groups of
        ``|mean(A)|`` after re-centering — a runtime centering-error probe).
    """
    r = rewards.detach().float()
    if r.ndim != 2:
        raise ValueError(f"rewards must be [B, G], got shape {tuple(r.shape)}")
    b_sz, g_sz = r.shape
    if sanitize:
        r = torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)

    if valid_mask is not None:
        row_valid = (valid_mask.detach().float() > 0.0).to(torch.float32)
        if row_valid.shape != (b_sz,):
            raise ValueError(
                f"valid_mask must be row-level [B]={b_sz}, got {tuple(row_valid.shape)}"
            )
    else:
        row_valid = torch.ones(b_sz, device=r.device, dtype=torch.float32)

    r_mean = r.mean(dim=-1, keepdim=True)                    # [B, 1]
    r_std = (r - r_mean).square().mean(dim=-1, keepdim=True).sqrt()  # [B, 1]

    # Scale-aware degenerate (zero-variance) detection.
    scale = r_mean.abs().clamp_min(1.0)                      # [B, 1]
    degenerate = (r_std <= float(zero_var_tol) * scale).squeeze(-1)  # [B] bool
    active = (~degenerate).to(torch.float32) * row_valid     # [B]

    adv = (r - r_mean) / (r_std + float(adv_eps))            # [B, G]

    # AEPO entropy-weighted negative-advantage boost (detached scale).
    if entropy_norm is not None and float(neg_adv_boost) > 0.0:
        ent = entropy_norm.detach().float().clamp(0.0, 1.0)  # [B]
        if ent.shape != (b_sz,):
            raise ValueError(f"entropy_norm must be [B]={b_sz}, got {tuple(ent.shape)}")
        neg_scale = 1.0 + float(neg_adv_boost) * (1.0 - ent)  # [B] in [1, 1+boost]
        adv = torch.where(adv < 0.0, adv * neg_scale.unsqueeze(-1), adv)

    # Exact per-group re-centering (last differentiable-free op before masking).
    adv = adv - adv.mean(dim=-1, keepdim=True)

    # Hard mask: degenerate groups and invalid rows get exactly 0.0.
    adv = adv * active.unsqueeze(-1)

    with torch.no_grad():
        group_adv_mean = adv.mean(dim=-1)                    # [B]
        max_abs_center = (group_adv_mean.abs() * active).max()

    info: Dict[str, torch.Tensor] = {
        "group_mean": r_mean.squeeze(-1).detach(),
        "group_std": r_std.squeeze(-1).detach(),
        "degenerate_mask": degenerate.detach(),
        "active_mask": active.detach(),
        "max_abs_group_adv_mean": max_abs_center.detach(),
        "rewards_sanitized": r.detach(),
    }
    return adv.detach(), info


# ---------------------------------------------------------------------------
# Asymmetric clipped surrogate
# ---------------------------------------------------------------------------

def asymmetric_clip_surrogate(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    eps_pos: Number = 0.2,
    eps_neg: Number = 0.3,
    ratio_clamp: float = 10.0,
    row_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """PPO/GRPO clipped surrogate with asymmetric clip ranges.

    For each element, with ``ratio = exp(clamp(new_lp - old_lp))``:

    - ``A >= 0``: ratio is clipped to ``[1 - eps_pos, 1 + eps_pos]``
      (only the upper bound can bind for positive advantages),
    - ``A <  0``: ratio is clipped to ``[1 - eps_neg, 1 + eps_neg]``
      (only the lower bound can bind for negative advantages).

    The surrogate is ``-min(ratio * A, clipped_ratio * A)``. A wider
    ``eps_neg`` therefore lets the probability of bad actions decrease further
    before the gradient is zeroed — the asymmetric exploration lever used by
    AEPO-style objectives.

    Args:
        new_log_probs: ``[B, G]`` log-probs under the current policy (grad).
        old_log_probs: ``[B, G]`` log-probs under the rollout policy (detached).
        advantages: ``[B, G]`` detached advantages (e.g. from
            :func:`aepo_normalize_advantages`).
        eps_pos: positive-advantage clip range; float or tensor broadcastable
            to ``advantages.shape`` (e.g. ``[B, 1]``).
        eps_neg: negative-advantage clip range; same broadcasting rules.
        ratio_clamp: log-ratio clamp before ``exp`` (prevents overflow).
        row_mask: optional ``[B]`` row mask; the loss is the masked mean of
            per-row means. Rows with mask ``0`` contribute exactly ``0``.

    Returns:
        ``(loss, info)`` with scalar ``loss`` and detached ``info`` tensors
        ``clip_frac`` (fraction of elements where the clamp bound bit),
        ``mean_ratio`` and ``max_ratio``.
    """
    new_lp = new_log_probs.float()
    old_lp = old_log_probs.detach().float()
    a = advantages.detach().float()
    if new_lp.shape != a.shape:
        raise ValueError(f"new_log_probs {tuple(new_lp.shape)} != advantages {tuple(a.shape)}")

    log_ratio = (new_lp - old_lp).clamp(-float(ratio_clamp), float(ratio_clamp))
    ratio = torch.exp(log_ratio)

    eps_p = torch.as_tensor(eps_pos, dtype=torch.float32, device=a.device).clamp_min(0.0)
    eps_n = torch.as_tensor(eps_neg, dtype=torch.float32, device=a.device).clamp_min(0.0)
    eps = torch.where(a >= 0.0, eps_p, eps_n)               # broadcast [B, G]
    lo = 1.0 - eps
    hi = 1.0 + eps
    clipped = torch.maximum(torch.minimum(ratio, hi), lo)

    per = -torch.minimum(ratio * a, clipped * a)            # [B, G]
    clip_hit = (clipped != ratio).to(torch.float32)         # exact: clamp returns inputs bitwise

    per_row = per.mean(dim=-1)                              # [B]
    clip_row = clip_hit.mean(dim=-1)                        # [B]
    if row_mask is not None:
        m = row_mask.detach().float().clamp_min(0.0)
        if m.shape != (a.shape[0],):
            raise ValueError(f"row_mask must be [B]={a.shape[0]}, got {tuple(m.shape)}")
        denom = m.sum().clamp_min(1.0)
        loss = (per_row * m).sum() / denom
        clip_frac = (clip_row * m).sum() / denom
    else:
        loss = per_row.mean()
        clip_frac = clip_row.mean()

    info: Dict[str, torch.Tensor] = {
        "clip_frac": clip_frac.detach(),
        "mean_ratio": ratio.mean().detach(),
        "max_ratio": ratio.max().detach(),
    }
    return loss, info


# ---------------------------------------------------------------------------
# KL estimator + dynamic beta controller
# ---------------------------------------------------------------------------

def k3_kl(
    new_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    clamp: float = 10.0,
) -> torch.Tensor:
    """Non-negative Schulman k3 KL estimator ``KL(pi || pi_ref)`` per element.

    ``k3 = exp(log_diff) - log_diff - 1`` with
    ``log_diff = clamp(ref_lp - new_lp, -clamp, clamp)``; ``k3 >= 0`` always
    and ``k3 == 0`` exactly when the log-probs match. Gradients flow only to
    ``new_log_probs``.
    """
    new_lp = new_log_probs.float()
    ref_lp = ref_log_probs.detach().float()
    log_diff = (ref_lp - new_lp).clamp(-float(clamp), float(clamp))
    return torch.exp(log_diff) - log_diff - 1.0


class DynamicKLController:
    """Log-space multiplicative proportional controller for ``beta_kl``.

    On each :meth:`update` with the observed mean KL:

    ``err = (observed_kl - target_kl) / max(target_kl, 1e-12)``

    - if ``|err| <= deadband`` or the observation is NaN/Inf: no change,
    - else ``beta *= exp(clamp(lr * err, -50, 50))`` (KL too high -> beta up,
      KL too low -> beta down),
    - ``beta`` is always clamped to ``[min_beta, max_beta]``.

    The exponent clamp makes the update overflow-safe for arbitrarily large
    (finite) KL observations.
    """

    def __init__(
        self,
        target_kl: float = 0.02,
        init_beta: float = 0.02,
        min_beta: float = 0.0,
        max_beta: float = 0.5,
        lr: float = 0.5,
        deadband: float = 0.25,
    ) -> None:
        if not (0.0 <= min_beta <= max_beta):
            raise ValueError("require 0 <= min_beta <= max_beta")
        self.target_kl = float(target_kl)
        self.min_beta = float(min_beta)
        self.max_beta = float(max_beta)
        self.lr = float(lr)
        self.deadband = float(deadband)
        self.beta = min(max(float(init_beta), self.min_beta), self.max_beta)
        self.history: list[float] = [self.beta]

    def update(self, observed_kl: float) -> float:
        """Advance the controller with one observed mean KL; returns new beta."""
        kl = float(observed_kl)
        if not math.isfinite(kl):
            return self.beta  # skip NaN/Inf observations, keep current beta
        err = (kl - self.target_kl) / max(self.target_kl, 1e-12)
        if abs(err) > self.deadband:
            gain = math.exp(max(min(self.lr * err, 50.0), -50.0))
            self.beta *= gain
        self.beta = min(max(self.beta, self.min_beta), self.max_beta)
        self.history.append(self.beta)
        return self.beta

    def state_dict(self) -> Dict[str, float]:
        """Serializable controller state."""
        return {
            "beta": self.beta,
            "target_kl": self.target_kl,
            "min_beta": self.min_beta,
            "max_beta": self.max_beta,
            "lr": self.lr,
            "deadband": self.deadband,
        }

    def load_state_dict(self, state: Dict[str, float]) -> None:
        """Restore controller state from :meth:`state_dict`."""
        self.beta = min(max(float(state["beta"]), self.min_beta), self.max_beta)
        self.history.append(self.beta)


# ---------------------------------------------------------------------------
# Full AEPO GRPO loss
# ---------------------------------------------------------------------------

def aepo_grpo_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    *,
    ref_log_probs: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    policy_logits: Optional[torch.Tensor] = None,
    policy_tau: float = 1.0,
    beta_kl: float = 0.0,
    cfg: Optional[AEPOConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Full AEPO GRPO loss: normalized advantages + asymmetric clip + entropy
    bonus + dynamic-beta k3 KL.

    Wiring (all masks row-level ``[B]``, matching ``stage_a_grpo.py``):

    - advantages: :func:`aepo_normalize_advantages` (degenerate-safe,
      re-centered, AEPO negative boost when ``policy_logits`` is given);
    - policy gradient: :func:`asymmetric_clip_surrogate` over *active* rows
      (valid and non-degenerate) only, with entropy-widened ``eps_neg`` when
      ``cfg.entropy_weighted_clip``;
    - entropy bonus: adaptive coefficient
      ``coef = clip(entropy_coef * (1 + 2 * relu(target - H_norm) / target),
      0, max_entropy_coef)`` applied to ``-H_raw`` over valid rows;
    - KL: non-negative :func:`k3_kl` over valid rows (including degenerate
      groups, so the anchor never switches off), weighted by the current
      ``beta_kl`` (typically produced by :class:`DynamicKLController`).

    Args:
        new_log_probs: ``[B, G]`` current-policy log-probs (carries grad).
        old_log_probs: ``[B, G]`` rollout-policy log-probs.
        rewards: ``[B, G]`` rollout rewards.
        ref_log_probs: optional ``[B, G]`` frozen-reference log-probs;
            required iff ``beta_kl != 0``.
        valid_mask: optional ``[B]`` row validity mask.
        policy_logits: optional ``[B, P]`` pointer logits for the AEPO
            entropy terms; if None, entropy bonus and entropy weighting are
            skipped.
        policy_tau: softmax temperature for the entropy computation.
        beta_kl: current KL penalty coefficient (float).
        cfg: :class:`AEPOConfig`; defaults used when None.

    Returns:
        ``(total, metrics)``: scalar differentiable ``total`` and a dict of
        detached scalar metrics (``pg_loss``, ``kl_loss``, ``entropy_bonus``,
        ``entropy_norm_mean``, ``clip_frac``, ``active_frac``,
        ``degenerate_frac``, ``max_abs_group_adv_mean``, ``mean_reward``).
    """
    c = cfg or AEPOConfig()
    new_lp = new_log_probs.float()
    old_lp = old_log_probs.detach().float()
    if new_lp.ndim != 2:
        raise ValueError(f"new_log_probs must be [B, G], got {tuple(new_lp.shape)}")
    b_sz = int(new_lp.shape[0])

    if valid_mask is not None:
        row_valid = (valid_mask.detach().float() > 0.0).to(torch.float32)
        if row_valid.shape != (b_sz,):
            raise ValueError(f"valid_mask must be [B]={b_sz}, got {tuple(row_valid.shape)}")
    else:
        row_valid = torch.ones(b_sz, device=new_lp.device, dtype=torch.float32)

    # 1) Policy entropy (for AEPO weighting + bonus).
    if policy_logits is not None:
        ent_norm, ent_raw = policy_entropy_norm(policy_logits, policy_tau)
    else:
        ent_norm = None
        ent_raw = None

    # 2) Degenerate-safe, re-centered, entropy-weighted advantages.
    adv, ainfo = aepo_normalize_advantages(
        rewards,
        valid_mask=row_valid,
        adv_eps=c.adv_eps,
        zero_var_tol=c.zero_var_tol,
        entropy_norm=ent_norm,
        neg_adv_boost=c.neg_adv_boost,
        sanitize=c.sanitize_rewards,
    )
    active_rows = ainfo["active_mask"]  # [B]

    # 3) Asymmetric clipped surrogate on active rows only.
    if c.entropy_weighted_clip and ent_norm is not None and float(c.neg_adv_boost) > 0.0:
        eps_neg: Number = (
            float(c.clip_eps_neg)
            * (1.0 + float(c.neg_adv_boost) * (1.0 - ent_norm.detach()))
        ).unsqueeze(-1)  # [B, 1] -> broadcast over G
    else:
        eps_neg = float(c.clip_eps_neg)
    pg_loss, cinfo = asymmetric_clip_surrogate(
        new_lp,
        old_lp,
        adv,
        eps_pos=float(c.clip_eps_pos),
        eps_neg=eps_neg,
        ratio_clamp=c.ratio_clamp,
        row_mask=active_rows,
    )

    # 4) Adaptive AEPO entropy bonus on valid rows.
    if ent_raw is not None and float(c.entropy_coef) > 0.0:
        tgt = max(float(c.target_entropy_frac), 1e-4)
        deficit = F.relu(tgt - ent_norm.detach()) / tgt          # [B]
        eff_coef = (float(c.entropy_coef) * (1.0 + 2.0 * deficit)).clamp(
            0.0, float(c.max_entropy_coef)
        )
        ent_denom = row_valid.sum().clamp_min(1.0)
        ent_loss = (-(eff_coef * ent_raw) * row_valid).sum() / ent_denom
        ent_mean = ((ent_norm * row_valid).sum() / ent_denom).detach()
    else:
        ent_loss = new_lp.new_zeros(())
        ent_mean = new_lp.new_zeros(())

    # 5) k3 KL with dynamic beta on valid rows (degenerate groups included).
    if float(beta_kl) != 0.0:
        if ref_log_probs is None:
            raise ValueError("ref_log_probs must be provided when beta_kl != 0")
        kl_per = k3_kl(new_lp, ref_log_probs, clamp=c.ratio_clamp)  # [B, G]
        kl_denom = row_valid.sum().clamp_min(1.0)
        kl_loss = (kl_per.mean(dim=-1) * row_valid).sum() / kl_denom
    else:
        kl_loss = new_lp.new_zeros(())

    total = pg_loss + float(beta_kl) * kl_loss + ent_loss

    with torch.no_grad():
        valid_denom = row_valid.sum().clamp_min(1.0)
        metrics: Dict[str, torch.Tensor] = {
            "total": total.detach(),
            "pg_loss": pg_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "entropy_bonus": ent_loss.detach(),
            "entropy_norm_mean": ent_mean,
            "clip_frac": cinfo["clip_frac"],
            "mean_ratio": cinfo["mean_ratio"],
            "active_frac": (active_rows.sum() / valid_denom).detach(),
            "degenerate_frac": (
                (ainfo["degenerate_mask"].to(torch.float32) * row_valid).sum() / valid_denom
            ).detach(),
            "max_abs_group_adv_mean": ainfo["max_abs_group_adv_mean"],
            # Masked mean over SANITIZED rewards (finite even when raw rewards
            # contain NaN/Inf and sanitize_rewards=True).
            "mean_reward": (
                (ainfo["rewards_sanitized"].mean(dim=-1) * row_valid).sum()
                / row_valid.sum().clamp_min(1.0)
            ).detach(),
            "beta_kl": new_lp.new_tensor(float(beta_kl)),
        }
    return total, metrics
