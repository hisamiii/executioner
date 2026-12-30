"""Calibrated pointer uncertainty + expected-error head (job ``v12_16_head_uncertainty_cal``).

Auxiliary head for the executioner Stage-A pointer. Per query it predicts:

- ``p_hit``            -- probability that the pass-1 pointer prediction hits the target.
- ``log_expected_err`` -- natural log of ``1 + expected pixel error`` of the pass-1 point.

Inputs are strictly inference-time signals (zero ground-truth peeking):

- pointer logits ``[B, P]`` -> normalized entropy, top-1 probability, top-1/top-2
  probability margin, top-1/top-2 logit margin;
- query state ``[B, D]``    -> e.g. the ``<ACT>`` hidden state (or screenshot-observable
  metadata when raw hidden states are unavailable offline).

Training uses BCE (or Brier) for ``p_hit`` plus Smooth-L1 on ``log1p(err)`` for the
error head, followed by post-hoc binary temperature scaling fit on a validation
split. Calibration is measured with fixed-width-bin Expected Calibration Error (ECE).

Formulas
--------
Normalized entropy (``K`` = number of valid patches)::

    H(p) = -sum_i p_i * log(p_i)          p = softmax(logits)
    entropy_norm = H(p) / log(K)          in [0, 1]

Margins::

    prob_margin  = p_(1) - p_(2)          top-1 minus top-2 probability
    logit_margin = z_(1) - z_(2) = log(p_(1) / p_(2))

Temperature scaling (fit post-hoc on validation logits ``l``)::

    p_hit = sigmoid(l / T),   T = exp(log_t) > 0,  argmin_T BCE(sigmoid(l / T), y)

Expected Calibration Error with ``M`` fixed-width bins ``[0,1/M), ..., [(M-1)/M, 1]``::

    ECE = sum_b (n_b / N) * |acc_b - conf_b|      (empty bins skipped)

Zero-gradient isolation: with ``zero_grad_isolation=True`` every input is detached
inside ``forward``, so the auxiliary loss updates only this head and never shapes
the backbone or pointer head.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "pointer_uncertainty_features",
    "build_feature_vector",
    "features_from_statistics",
    "UncertaintyCalibrationHead",
    "TemperatureScaler",
    "fit_temperature_scaler",
    "expected_calibration_error",
    "brier_score",
    "binary_nll",
    "coverage_risk_curve",
    "rankdata_average",
    "pearson_corr",
    "spearman_corr",
]

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Pointer uncertainty features
# ---------------------------------------------------------------------------


def pointer_uncertainty_features(
    pointer_logits: torch.Tensor,
    patch_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute per-sample uncertainty statistics from pointer logits.

    Args:
        pointer_logits: ``[B, P]`` raw pointer logits (P >= 2 patches).
        patch_mask: optional ``[B, P]`` bool mask of valid patches. Rows with no
            valid patch fall back to "all patches valid" (same convention as
            ``_masked_pointer_log_probs_and_targets`` in ``optim_and_losses.py``).

    Returns:
        Dict of ``[B]`` float tensors:

        - ``entropy_nats``: raw entropy ``H(p)`` in nats.
        - ``entropy_norm``: ``H(p) / log(K)`` in ``[0, 1]``, ``K`` = valid patches (min 2).
        - ``peak_conf``: top-1 softmax probability ``p_(1)``.
        - ``prob_margin``: ``p_(1) - p_(2)``.
        - ``logit_margin``: ``z_(1) - z_(2)`` (masked slots filled with -1e9 so the
          margin stays finite; equals ``log(p_(1)/p_(2))`` when >= 2 patches valid).
    """
    logits = pointer_logits.float()
    if logits.ndim != 2:
        raise ValueError(f"pointer_logits must be [B, P], got shape {tuple(logits.shape)}")
    bsz, num_patches = logits.shape
    if num_patches < 2:
        raise ValueError(f"need at least 2 patches, got {num_patches}")

    if patch_mask is None:
        pm_safe = torch.ones_like(logits, dtype=torch.bool)
    else:
        pm = patch_mask.to(device=logits.device, dtype=torch.bool)
        if pm.shape != logits.shape:
            raise ValueError(f"patch_mask shape {tuple(pm.shape)} != logits shape {tuple(logits.shape)}")
        row_has_any = pm.any(dim=-1, keepdim=True)
        pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))

    masked_logits = logits.masked_fill(~pm_safe, float("-inf"))
    probs = F.softmax(masked_logits, dim=-1)
    probs = torch.where(pm_safe, probs, torch.zeros_like(probs))

    valid_count = pm_safe.sum(dim=-1).clamp_min(2).to(logits.dtype)  # [B]
    log_probs = torch.log(probs.clamp_min(_EPS))
    entropy = -(probs * log_probs).sum(dim=-1)  # 0 * log(eps) == 0 on masked slots
    entropy_norm = entropy / torch.log(valid_count)

    top2_p = probs.topk(k=2, dim=-1).values
    peak_conf = top2_p[:, 0]
    prob_margin = top2_p[:, 0] - top2_p[:, 1]

    finite_logits = torch.where(
        torch.isfinite(masked_logits), masked_logits, torch.full_like(masked_logits, -1e9)
    )
    top2_z = finite_logits.topk(k=2, dim=-1).values
    logit_margin = top2_z[:, 0] - top2_z[:, 1]

    return {
        "entropy_nats": entropy,
        "entropy_norm": entropy_norm,
        "peak_conf": peak_conf,
        "prob_margin": prob_margin,
        "logit_margin": logit_margin,
    }


def build_feature_vector(
    stats: Dict[str, torch.Tensor],
    logit_margin_scale: float = 8.0,
) -> torch.Tensor:
    """Stack uncertainty statistics into the fixed ``[B, 4]`` head input vector.

    Layout: ``[entropy_norm, peak_conf, prob_margin, tanh(logit_margin / scale)]``.
    The ``tanh`` squash keeps the logit margin bounded for optimization stability
    while preserving its sign and ordering.
    """
    return torch.stack(
        [
            stats["entropy_norm"].float(),
            stats["peak_conf"].float(),
            stats["prob_margin"].float(),
            torch.tanh(stats["logit_margin"].float() / float(logit_margin_scale)),
        ],
        dim=-1,
    )


def features_from_statistics(
    entropy_norm: torch.Tensor,
    peak_conf: torch.Tensor,
    prob_margin: torch.Tensor,
    logit_margin_scale: float = 8.0,
) -> torch.Tensor:
    """Rebuild the exact ``[B, 4]`` feature vector from precomputed summary statistics.

    Used when raw pointer logits are unavailable (e.g. offline forensics JSONL rows
    store only normalized entropy, peak confidence, and top-1/top-2 margin).
    ``logit_margin`` is recovered exactly as ``log(p1) - log(p2)`` with
    ``p2 = p1 - prob_margin`` (log-softmax differences equal logit differences).
    """
    p1 = peak_conf.float().clamp_min(_EPS)
    p2 = (peak_conf.float() - prob_margin.float()).clamp_min(_EPS)
    logit_margin = torch.log(p1) - torch.log(p2)
    stats = {
        "entropy_norm": entropy_norm.float(),
        "peak_conf": peak_conf.float(),
        "prob_margin": prob_margin.float(),
        "logit_margin": logit_margin,
    }
    return build_feature_vector(stats, logit_margin_scale=logit_margin_scale)


# ---------------------------------------------------------------------------
# Calibration / correlation metrics
# ---------------------------------------------------------------------------


def expected_calibration_error(
    probs: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15,
) -> Tuple[float, Dict[str, torch.Tensor]]:
    """Fixed-width-bin Expected Calibration Error for binary probabilities.

    Bin ``b`` covers ``[b/M, (b+1)/M)``; ``p = 1.0`` falls in the last bin.
    ``ECE = sum_b (n_b / N) * |acc_b - conf_b|``; empty bins are skipped.

    Args:
        probs: ``[N]`` predicted probabilities in ``[0, 1]``.
        labels: ``[N]`` binary outcomes in ``{0, 1}``.
        n_bins: number of equal-width bins ``M``.

    Returns:
        ``(ece, detail)`` where ``detail`` holds per-bin ``bin_acc``, ``bin_conf``
        (NaN for empty bins) and ``bin_count`` tensors of length ``n_bins``.
    """
    p = probs.detach().float().reshape(-1)
    y = labels.detach().float().reshape(-1)
    if p.numel() != y.numel():
        raise ValueError(f"probs/labels length mismatch: {p.numel()} vs {y.numel()}")
    if p.numel() == 0:
        raise ValueError("expected_calibration_error requires at least one sample")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")

    n = p.numel()
    bin_idx = (p * int(n_bins)).long().clamp(max=int(n_bins) - 1)
    ece = torch.zeros((), dtype=torch.float64)
    bin_acc = torch.full((int(n_bins),), float("nan"), dtype=torch.float64)
    bin_conf = torch.full((int(n_bins),), float("nan"), dtype=torch.float64)
    bin_count = torch.zeros(int(n_bins), dtype=torch.long)
    for b in range(int(n_bins)):
        m = bin_idx == b
        cnt = int(m.sum())
        bin_count[b] = cnt
        if cnt == 0:
            continue
        acc = y[m].mean().double()
        conf = p[m].mean().double()
        bin_acc[b] = acc
        bin_conf[b] = conf
        ece += (cnt / n) * (acc - conf).abs()
    return float(ece), {"bin_acc": bin_acc, "bin_conf": bin_conf, "bin_count": bin_count}


def brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """Mean squared error between probabilities and binary outcomes (lower is better)."""
    p = probs.detach().float().reshape(-1)
    y = labels.detach().float().reshape(-1)
    if p.numel() != y.numel() or p.numel() == 0:
        raise ValueError("brier_score requires equal non-empty probs/labels")
    return float(((p - y) ** 2).mean())


def binary_nll(probs: torch.Tensor, labels: torch.Tensor, eps: float = 1e-7) -> float:
    """Mean binary negative log-likelihood ``-[y log p + (1-y) log(1-p)]``."""
    p = probs.detach().float().reshape(-1).clamp(eps, 1.0 - eps)
    y = labels.detach().float().reshape(-1)
    if p.numel() != y.numel() or p.numel() == 0:
        raise ValueError("binary_nll requires equal non-empty probs/labels")
    return float(-(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p)).mean())


def coverage_risk_curve(
    probs: torch.Tensor,
    labels: torch.Tensor,
    thresholds: Sequence[float],
) -> List[Dict[str, float]]:
    """Selective-prediction curve: for each threshold ``t`` report coverage and accuracy.

    Coverage = fraction of samples with ``p >= t``; accuracy = hit rate among those
    selected (NaN when none selected). Used to size confidence gates (e.g. skip the
    expensive pass-2 zoom when ``p_hit`` is high).
    """
    p = probs.detach().float().reshape(-1)
    y = labels.detach().float().reshape(-1)
    if p.numel() != y.numel() or p.numel() == 0:
        raise ValueError("coverage_risk_curve requires equal non-empty probs/labels")
    out: List[Dict[str, float]] = []
    for t in thresholds:
        m = p >= float(t)
        n_sel = int(m.sum())
        out.append(
            {
                "threshold": float(t),
                "coverage": n_sel / p.numel(),
                "n_selected": float(n_sel),
                "accuracy": float(y[m].mean()) if n_sel > 0 else float("nan"),
            }
        )
    return out


def rankdata_average(x: torch.Tensor) -> torch.Tensor:
    """Average (fractional) ranks, 1-based, ties share the mean rank. Returns float64."""
    v = x.detach().to(torch.float64).reshape(-1)
    n = v.numel()
    if n == 0:
        raise ValueError("rankdata_average requires a non-empty tensor")
    order = torch.argsort(v, stable=True)
    xs = v[order]
    new_group = torch.ones(n, dtype=torch.bool)
    if n > 1:
        new_group[1:] = xs[1:] != xs[:-1]
    group_id = torch.cumsum(new_group, dim=0) - 1  # [n] in [0, G)
    n_groups = int(group_id[-1]) + 1
    pos = torch.arange(1, n + 1, dtype=torch.float64)
    sums = torch.zeros(n_groups, dtype=torch.float64).scatter_add_(0, group_id, pos)
    cnts = torch.zeros(n_groups, dtype=torch.float64).scatter_add_(
        0, group_id, torch.ones(n, dtype=torch.float64)
    )
    avg_rank = sums / cnts.clamp_min(1.0)
    ranks = torch.empty(n, dtype=torch.float64)
    ranks[order] = avg_rank[group_id]
    return ranks


def pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation coefficient between two flat tensors."""
    x = a.detach().to(torch.float64).reshape(-1)
    y = b.detach().to(torch.float64).reshape(-1)
    if x.numel() != y.numel() or x.numel() < 2:
        raise ValueError("pearson_corr requires equal-length tensors with >= 2 elements")
    xc = x - x.mean()
    yc = y - y.mean()
    denom = xc.norm() * yc.norm()
    if float(denom) == 0.0:
        return 0.0
    return float((xc * yc).sum() / denom)


def spearman_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman rank correlation (Pearson on average ranks); robust to monotonic nonlinearity."""
    return pearson_corr(rankdata_average(a), rankdata_average(b))


# ---------------------------------------------------------------------------
# Uncertainty head
# ---------------------------------------------------------------------------


class UncertaintyCalibrationHead(nn.Module):
    """Auxiliary head predicting ``(p_hit, log_expected_err)`` per query.

    Architecture::

        features [B, 4]  = [entropy_norm, peak_conf, prob_margin, tanh(logit_margin/8)]
        query_proj       = Linear(query_dim, query_proj_dim)   (skipped if query_dim == 0)
        mlp              = Linear(4 + query_proj_dim, hidden) -> SiLU
                           -> Linear(hidden, hidden) -> SiLU -> Linear(hidden, 2)
        outputs          = (p_hit_logit, log_expected_err)

    The final layer is zero-initialized with bias ``[0, log1p(100)]`` so a fresh head
    starts at ``p_hit = 0.5`` and ``expected_err = 100 px`` (stable warm start).

    Args:
        query_dim: dimension of the query state input (0 disables the query branch).
        hidden_dim: MLP hidden width.
        query_proj_dim: projection width for the query state.
        zero_grad_isolation: if True, all inputs are detached in ``forward`` so the
            auxiliary loss never backpropagates into the backbone / pointer head.
        logit_margin_scale: fixed scale for the ``tanh`` logit-margin squash.
    """

    NUM_POINTER_FEATURES: int = 4

    def __init__(
        self,
        query_dim: int = 0,
        hidden_dim: int = 32,
        query_proj_dim: int = 16,
        zero_grad_isolation: bool = True,
        logit_margin_scale: float = 8.0,
    ) -> None:
        super().__init__()
        if query_dim < 0:
            raise ValueError(f"query_dim must be >= 0, got {query_dim}")
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
        if query_dim > 0 and query_proj_dim < 1:
            raise ValueError(f"query_proj_dim must be >= 1 when query_dim > 0, got {query_proj_dim}")
        if logit_margin_scale <= 0.0:
            raise ValueError(f"logit_margin_scale must be positive, got {logit_margin_scale}")

        self.query_dim = int(query_dim)
        self.hidden_dim = int(hidden_dim)
        self.query_proj_dim = int(query_proj_dim) if query_dim > 0 else 0
        self.zero_grad_isolation = bool(zero_grad_isolation)
        self.logit_margin_scale = float(logit_margin_scale)

        self.query_proj: Optional[nn.Linear]
        if self.query_dim > 0:
            self.query_proj = nn.Linear(self.query_dim, self.query_proj_dim)
        else:
            self.query_proj = None

        in_dim = self.NUM_POINTER_FEATURES + self.query_proj_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        with torch.no_grad():
            self.mlp[-1].bias.copy_(torch.tensor([0.0, math.log1p(100.0)]))

    def num_parameters(self) -> int:
        """Total trainable parameter count of the head."""
        return sum(p.numel() for p in self.parameters())

    def _encode_query(self, query_state: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.query_proj is None:
            return None
        if query_state is None:
            raise ValueError("query_state is required when query_dim > 0")
        q = query_state.float()
        if q.ndim == 1:
            q = q.unsqueeze(0)
        if q.ndim != 2 or q.shape[-1] != self.query_dim:
            raise ValueError(
                f"query_state must be [B, {self.query_dim}], got shape {tuple(query_state.shape)}"
            )
        return self.query_proj(q)

    def forward_features(
        self,
        feature_vec: torch.Tensor,
        query_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass from a precomputed ``[B, 4]`` pointer feature vector.

        Returns a dict with ``p_hit_logit`` [B], ``p_hit`` [B] (sigmoid at T=1),
        ``log_expected_err`` [B], and the input ``features`` [B, 4].
        """
        fv = feature_vec.float()
        if fv.ndim == 1:
            fv = fv.unsqueeze(0)
        if fv.ndim != 2 or fv.shape[-1] != self.NUM_POINTER_FEATURES:
            raise ValueError(
                f"feature_vec must be [B, {self.NUM_POINTER_FEATURES}], got shape {tuple(feature_vec.shape)}"
            )
        if self.zero_grad_isolation:
            fv = fv.detach()
            if query_state is not None:
                query_state = query_state.detach()

        parts = [fv]
        q = self._encode_query(query_state)
        if q is not None:
            parts.append(q)
        h = torch.cat(parts, dim=-1)
        out = self.mlp(h)
        p_hit_logit = out[:, 0]
        log_expected_err = out[:, 1]
        return {
            "p_hit_logit": p_hit_logit,
            "p_hit": torch.sigmoid(p_hit_logit),
            "log_expected_err": log_expected_err,
            "features": fv,
        }

    def forward(
        self,
        pointer_logits: torch.Tensor,
        query_state: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass from raw pointer logits ``[B, P]`` (+ optional query state / mask).

        Same output dict as :meth:`forward_features`, plus a ``stats`` entry with the
        raw uncertainty statistics.
        """
        if self.zero_grad_isolation:
            pointer_logits = pointer_logits.detach()
            if query_state is not None:
                query_state = query_state.detach()
            if patch_mask is not None:
                patch_mask = patch_mask.detach()
        stats = pointer_uncertainty_features(pointer_logits, patch_mask=patch_mask)
        fv = build_feature_vector(stats, logit_margin_scale=self.logit_margin_scale)
        out = self.forward_features(fv, query_state)
        out["stats"] = stats
        return out

    def compute_loss(
        self,
        out: Dict[str, torch.Tensor],
        hit_target: torch.Tensor,
        err_target: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
        use_brier: bool = False,
        w_hit: float = 1.0,
        w_err: float = 1.0,
        err_beta: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Combined auxiliary loss: hit classification + log-error regression.

        Args:
            out: output dict from ``forward`` / ``forward_features``.
            hit_target: ``[B]`` binary hit labels (1 = pass-1 pointer hit the target).
            err_target: ``[B]`` non-negative pixel errors; target is ``log1p(err)``.
            sample_weight: optional ``[B]`` weights (normalized by their sum).
            use_brier: if True use Brier score ``(p - y)^2`` instead of BCE for the hit term.
            w_hit / w_err: term weights; ``err_beta``: Smooth-L1 beta for the error term.

        Returns:
            ``(total_loss, parts)`` with detached ``loss_hit`` / ``loss_err`` / ``total``.
        """
        p_hit = out["p_hit"].float().reshape(-1)
        hit_t = hit_target.float().reshape(-1)
        err_t = err_target.float().reshape(-1)
        if p_hit.numel() != hit_t.numel() or p_hit.numel() != err_t.numel():
            raise ValueError("hit_target/err_target must match batch size of head output")

        if use_brier:
            per_hit = (p_hit - hit_t).pow(2)
        else:
            per_hit = F.binary_cross_entropy(
                p_hit.clamp(1e-6, 1.0 - 1e-6), hit_t, reduction="none"
            )
        log_err_tgt = torch.log1p(err_t.clamp_min(0.0))
        per_err = F.smooth_l1_loss(
            out["log_expected_err"].float().reshape(-1),
            log_err_tgt,
            beta=float(err_beta),
            reduction="none",
        )

        if sample_weight is not None:
            w = sample_weight.float().reshape(-1)
            denom = w.sum().clamp_min(1.0)
            l_hit = (per_hit * w).sum() / denom
            l_err = (per_err * w).sum() / denom
        else:
            l_hit = per_hit.mean()
            l_err = per_err.mean()

        total = float(w_hit) * l_hit + float(w_err) * l_err
        return total, {
            "loss_hit": l_hit.detach(),
            "loss_err": l_err.detach(),
            "total": total.detach(),
        }


# ---------------------------------------------------------------------------
# Post-hoc temperature scaling
# ---------------------------------------------------------------------------


class TemperatureScaler(nn.Module):
    """Post-hoc binary temperature scaling: ``p = sigmoid(logit / T)``, ``T = exp(log_t)``.

    A single scalar ``T > 0`` is fit on a *validation* split by minimizing BCE
    (full-batch Adam, fixed step count -> deterministic on CPU). ``T > 1`` softens
    overconfident logits, ``T < 1`` sharpens underconfident ones. ``T`` is clamped
    to ``[min_t, max_t]`` for numerical safety.
    """

    def __init__(self, init_temperature: float = 1.0, min_t: float = 0.05, max_t: float = 100.0) -> None:
        super().__init__()
        if init_temperature <= 0.0:
            raise ValueError(f"init_temperature must be positive, got {init_temperature}")
        if not (0.0 < min_t < max_t):
            raise ValueError(f"require 0 < min_t < max_t, got {min_t}, {max_t}")
        self.min_t = float(min_t)
        self.max_t = float(max_t)
        self.log_t = nn.Parameter(torch.tensor(math.log(float(init_temperature))))

    def _clamped_log_t(self) -> torch.Tensor:
        return self.log_t.clamp(math.log(self.min_t), math.log(self.max_t))

    def temperature(self) -> torch.Tensor:
        """Current (detached) temperature scalar."""
        return self._clamped_log_t().detach().exp()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Divide logits by the (clamped) temperature."""
        return logits / self._clamped_log_t().exp()

    def transform_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Calibrated probabilities ``sigmoid(logits / T)``."""
        return torch.sigmoid(self.forward(logits.float()))

    @torch.enable_grad()
    def fit_(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        steps: int = 300,
        lr: float = 0.05,
    ) -> "TemperatureScaler":
        """Fit ``T`` on validation logits by full-batch Adam on BCE (in place, deterministic).

        Args:
            logits: ``[N]`` raw head logits on the validation split.
            labels: ``[N]`` binary outcomes on the validation split.
            steps: fixed number of full-batch Adam steps.
            lr: Adam learning rate.
        """
        z = logits.detach().float().reshape(-1)
        y = labels.detach().float().reshape(-1)
        if z.numel() != y.numel() or z.numel() == 0:
            raise ValueError("fit_ requires equal non-empty logits/labels")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        opt = torch.optim.Adam([self.log_t], lr=float(lr))
        for _ in range(int(steps)):
            opt.zero_grad()
            probs = torch.sigmoid(self.forward(z)).clamp(1e-6, 1.0 - 1e-6)
            loss = F.binary_cross_entropy(probs, y)
            loss.backward()
            opt.step()
        return self


def fit_temperature_scaler(
    logits: torch.Tensor,
    labels: torch.Tensor,
    steps: int = 300,
    lr: float = 0.05,
) -> TemperatureScaler:
    """Convenience wrapper: build and fit a :class:`TemperatureScaler` on validation data."""
    return TemperatureScaler().fit_(logits, labels, steps=steps, lr=lr)
