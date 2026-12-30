#!/usr/bin/env python3
"""Sparse top-K token-routed InnerZoom pointer head (Stage A v12 lab, job v12_12).

This module implements a **sparse top-K token-routed** variant of the Stage A v11
``InnerZoomPointerHead`` (see ``training/train_executioner.py``). The dense v11 head
taps full-attention layers L10/L14/L18 and, at every tapped layer, runs a low-rank
(r=128) spatial attention over **all** P=1008 patch tokens::

    mk   = W_k^(l) @ V^(l)          # [B, P, D] @ [D, r]  -> P*D*r MACs   (dominant)
    logits^(l) = (W_q^(l) h_act) . mk^T                  -> P*r   MACs
    e^(l) = softmax(logits^(l)) @ V^(l)                  -> P*D   MACs

The dominant term is the per-token key projection ``P*D*r`` (~264M MACs/tap at
P=1008, D=2048, r=128). This module replaces the dense per-token work with a
**two-stage sparse router**:

1. **Router (shared, once per forward).** A tiny learned bilinear scorer
   (rank ``router_rank``) scores all P tokens against the <ACT> query and selects
   the top-K (K=64) candidate token *indices*.
2. **Sparse per-tap refinement.** Each tapped layer gathers **only** the K selected
   tokens from its own mid-layer token tensor and runs the *same* low-rank
   projections (``iz_q_projs`` / ``iz_k_projs``) on that K-token subset. Per-token
   cost therefore scales with K instead of P (K/P = 64/1008 = 1/15.75).

Gradient flow to the mid-layers and to the router is preserved with
**soft routing + a straight-through (ST) selection gate**:

* *Soft routing prior* — the gathered router logit of each selected token is added
  to that tap's sparse attention logits. ``Tensor.gather`` is differentiable w.r.t.
  the gathered values, so the router weights receive gradient through this path and
  the prior measurably shapes the forward distribution.
* *Straight-through selection gate* — the hard top-K choice (non-differentiable
  indices) is augmented with ``st = soft + (1 - soft).detach()`` over the selected
  set, whose forward value is exactly 1 (hard selection preserved) while backward
  routes gradient through the soft router distribution.
* *Mid-layer value gradient* — gathering mid-layer tokens at ``topk_idx`` is
  differentiable w.r.t. the token *values*, so selected mid-layer tokens (and the
  mid-layer <ACT> state via ``iz_q_projs``) receive gradient directly.

All InnerZoom contributions remain gated by ``iz_gamma_h`` / ``iz_alpha_l``
(zero-initialized), so at warm-start (gates == 0) the sparse head is **exactly
parity** with the dense head and the base pointer head.

The module is self-contained (only depends on torch). A faithful vendored reference
of the dense head (``DenseInnerZoomPointerHead``) is included so FLOPs/latency can be
benchmarked side-by-side; ``test_module.py`` cross-validates this reference against
the real ``train_executioner.InnerZoomPointerHead`` when that file is importable.

Tensor contract (identical to the dense head):
    act_hidden       [B, D]                 final-layer <ACT> hidden state
    patch_tokens     [B, P, D]              final-layer patch tokens
    patch_mask       [B, P] (bool) or None  valid-patch mask
    mid_layer_states {l: (m_act [B, D], m_pt [B, P, D])}  per-tap mid-layer states
Returns (forward_rich_with_mid):
    logits [B, P], sub_xy [B, 2], attn [B, P], present_logit [B] or None,
    mid_logits {l: [B, P]}
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "PointerAttentionHead",
    "DenseInnerZoomPointerHead",
    "SparseInnerZoomPointerHead",
    "INNERZOOM_TAP_LAYERS",
    "base_pointer_head_macs",
    "dense_innerzoom_overhead_macs",
    "sparse_innerzoom_overhead_macs",
]

INNERZOOM_TAP_LAYERS: tuple[int, ...] = (10, 14, 18)
INNERZOOM_AUX_LAYERS: tuple[int, ...] = (14, 18)


def _neg_for(dtype: torch.dtype) -> float:
    """Large-negative mask fill value matching the reference head (dtype-aware)."""
    return -1e9 if dtype == torch.float32 else -1e4


# ---------------------------------------------------------------------------
# Vendored reference: base pointer head (faithful to train_executioner.py)
# ---------------------------------------------------------------------------
class PointerAttentionHead(nn.Module):
    """Dot-product (1-head or multi-head) <ACT> pointer over patches + sub-patch MLP.

    Faithful re-implementation of ``train_executioner.PointerAttentionHead`` used as
    the shared base for both the dense reference and the sparse variant.
    """

    def __init__(
        self,
        d_model: int,
        pointer_dim: int,
        subpatch_hidden: int,
        present_hidden: int = 0,
        num_heads: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.pointer_dim = int(pointer_dim)
        nh = int(num_heads)
        if nh < 1 or (self.pointer_dim % nh) != 0:
            raise ValueError(f"pointer_dim ({self.pointer_dim}) must be divisible by num_heads ({nh}) >= 1")
        self.num_heads = nh
        self.head_dim = self.pointer_dim // nh
        self.q_proj = nn.Linear(d_model, pointer_dim, bias=False)
        self.k_proj = nn.Linear(d_model, pointer_dim, bias=False)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.head_logits_weight: nn.Parameter | None = (
            nn.Parameter(torch.zeros(nh, dtype=torch.float32)) if nh > 1 else None
        )
        self.subpatch_mlp = nn.Sequential(
            nn.Linear(d_model * 2, subpatch_hidden),
            nn.SiLU(),
            nn.Linear(subpatch_hidden, 2),
        )
        ph = int(present_hidden)
        self.present_head: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(d_model * 2, ph),
                nn.SiLU(),
                nn.Linear(ph, 1),
            )
            if ph > 0
            else None
        )

    def _pointer_logits(self, act: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Query-conditioned pointer logits over all P patches -> [B, P]."""
        if self.num_heads == 1:
            q = self.q_proj(act).unsqueeze(1)  # [B, 1, Pd]
            k = self.k_proj(patch_tokens)  # [B, P, Pd]
            return torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale
        b, p, _ = patch_tokens.shape
        nh, hd = self.num_heads, self.head_dim
        q = self.q_proj(act).view(b, nh, 1, hd)
        k = self.k_proj(patch_tokens).view(b, p, nh, hd).permute(0, 2, 3, 1)  # [B, H, Hd, P]
        logits_h = torch.matmul(q, k).squeeze(2) * self.scale  # [B, H, P]
        assert self.head_logits_weight is not None
        w = F.softmax(self.head_logits_weight.float(), dim=0).to(logits_h.dtype)
        return (logits_h * w.view(1, nh, 1)).sum(dim=1)  # [B, P]

    def forward_rich(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        logits = self._pointer_logits(act_hidden, patch_tokens)
        if patch_mask is not None:
            pm = patch_mask.to(device=logits.device, dtype=torch.bool)
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            logits = logits.masked_fill(~pm_safe, _neg_for(logits.dtype))
            attn = F.softmax(logits.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
            attn = torch.where(pm, attn, torch.zeros_like(attn)).to(patch_tokens.dtype)
        else:
            attn = F.softmax(logits.float(), dim=-1).to(patch_tokens.dtype)
        attended = torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)  # [B, D]
        sub_in = torch.cat([act_hidden, attended], dim=-1)
        sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))  # [B, 2]
        present_logit = self.present_head(sub_in).squeeze(-1) if self.present_head is not None else None
        return logits, sub_xy, attn, present_logit

    def forward(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, sub_xy, attn, _ = self.forward_rich(act_hidden, patch_tokens, patch_mask)
        return logits, sub_xy, attn


# ---------------------------------------------------------------------------
# Vendored reference: dense InnerZoom head (faithful to train_executioner.py)
# ---------------------------------------------------------------------------
class DenseInnerZoomPointerHead(PointerAttentionHead):
    """Dense Stage A v11 InnerZoom mid-layer cross-layer cue bridging pointer head.

    Faithful re-implementation of ``train_executioner.InnerZoomPointerHead``. Taps
    full-attention layers (default L10/L14/L18) with low-rank (r=128) spatial
    attention over ALL P patch tokens plus gated evidence fusion. Gates
    (``iz_gamma_h``, ``iz_alpha_l``) are zero-initialized for exact warm-start parity.
    """

    def __init__(
        self,
        d_model: int,
        pointer_dim: int,
        subpatch_hidden: int,
        present_hidden: int = 0,
        num_heads: int = 1,
        tap_layers: tuple[int, ...] = INNERZOOM_TAP_LAYERS,
        rank: int = 128,
        fuse_hidden: int = 64,
    ) -> None:
        super().__init__(
            d_model=d_model,
            pointer_dim=pointer_dim,
            subpatch_hidden=subpatch_hidden,
            present_hidden=present_hidden,
            num_heads=num_heads,
        )
        self.tap_layers = tuple(int(l) for l in tap_layers)
        self.iz_rank = int(rank)
        self.iz_fuse_hidden = int(fuse_hidden)
        self.iz_scale = 1.0 / math.sqrt(float(self.iz_rank))
        n_taps = len(self.tap_layers)
        self.iz_q_projs = nn.ModuleList([nn.Linear(d_model, self.iz_rank, bias=False) for _ in range(n_taps)])
        self.iz_k_projs = nn.ModuleList([nn.Linear(d_model, self.iz_rank, bias=False) for _ in range(n_taps)])
        self.iz_fuse_mlp = nn.Sequential(
            nn.Linear(d_model * n_taps, self.iz_fuse_hidden),
            nn.SiLU(),
            nn.Linear(self.iz_fuse_hidden, d_model),
        )
        self.iz_gamma_h = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.iz_alpha_l = nn.Parameter(torch.zeros(n_taps, dtype=torch.float32))

    def forward_rich_with_mid(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[int, torch.Tensor]]:
        mid_logits: dict[int, torch.Tensor] = {}
        act_eff = act_hidden
        pm = patch_mask.to(device=patch_tokens.device, dtype=torch.bool) if patch_mask is not None else None
        pm_safe = None
        if pm is not None:
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))

        if mid_layer_states is not None:
            evidences: list[torch.Tensor] = []
            for i, l_idx in enumerate(self.tap_layers):
                m_act, m_pt = mid_layer_states[l_idx]
                mq = self.iz_q_projs[i](m_act).unsqueeze(1)  # [B, 1, r]
                mk = self.iz_k_projs[i](m_pt)  # [B, P, r]
                m_log = torch.bmm(mq, mk.transpose(1, 2)).squeeze(1) * self.iz_scale  # [B, P]
                if pm is not None and pm_safe is not None:
                    m_log_masked = m_log.masked_fill(~pm_safe, _neg_for(m_log.dtype))
                    m_attn = F.softmax(m_log_masked.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
                    m_attn = torch.where(pm, m_attn, torch.zeros_like(m_attn)).to(m_pt.dtype)
                    mid_logits[l_idx] = m_log_masked
                else:
                    m_attn = F.softmax(m_log.float(), dim=-1).to(m_pt.dtype)
                    mid_logits[l_idx] = m_log
                m_ev = torch.bmm(m_attn.unsqueeze(1), m_pt).squeeze(1)  # [B, D]
                evidences.append(m_ev)
            fused_ev = self.iz_fuse_mlp(torch.cat(evidences, dim=-1))  # [B, D]
            act_eff = act_hidden + self.iz_gamma_h.to(dtype=act_hidden.dtype) * fused_ev

        logits = self._pointer_logits(act_eff, patch_tokens)

        if mid_logits:
            for i, l_idx in enumerate(self.tap_layers):
                logits = logits + self.iz_alpha_l[i].to(dtype=logits.dtype) * mid_logits[l_idx]

        if patch_mask is not None:
            logits = logits.masked_fill(~pm_safe, _neg_for(logits.dtype))
            attn = F.softmax(logits.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
            attn = torch.where(pm, attn, torch.zeros_like(attn)).to(patch_tokens.dtype)
        else:
            attn = F.softmax(logits.float(), dim=-1).to(patch_tokens.dtype)

        attended = torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)
        sub_in = torch.cat([act_eff, attended], dim=-1)
        sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))
        present_logit = self.present_head(sub_in).squeeze(-1) if self.present_head is not None else None
        return logits, sub_xy, attn, present_logit, mid_logits

    def forward_rich(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        logits, sub_xy, attn, present_logit, _ = self.forward_rich_with_mid(
            act_hidden, patch_tokens, patch_mask=patch_mask, mid_layer_states=mid_layer_states
        )
        return logits, sub_xy, attn, present_logit


# ---------------------------------------------------------------------------
# Deliverable: sparse top-K token-routed InnerZoom head
# ---------------------------------------------------------------------------
class SparseInnerZoomPointerHead(DenseInnerZoomPointerHead):
    """Sparse top-K (K=64 of P=1008) token-routed InnerZoom pointer head.

    Reduces the InnerZoom mid-layer overhead by >10x vs the dense head by running the
    per-token low-rank projections on only the top-K router-selected tokens instead of
    all P tokens, while preserving gradient flow to mid-layers and to the router via
    soft routing + a straight-through selection gate. See the module docstring for the
    full design and the FLOP model.

    Extra parameters vs the dense head (everything else is inherited unchanged, so a
    dense checkpoint warm-starts with ``strict=False``):
      - ``router_q_proj``: [D -> router_rank] query projection for the router.
      - ``router_k_proj``: [D -> router_rank] key projection for the router.

    Args:
        topk: number of routed tokens K (default 64).
        router_rank: rank of the shared bilinear router (default 8). Sets the router
            cost P*D*router_rank; smaller is cheaper but less expressive.
        router_tau: softmax temperature for the straight-through soft distribution.
        router_prior_weight: weight of the differentiable soft routing prior added to
            each tap's sparse attention logits (forward + backward effect).
        st_router: enable the straight-through selection gate (backward router grad).
        mid_bg_value: background value for non-selected *valid* positions in the
            returned ``mid_logits`` (default 0.0 keeps the dense residual-add code path
            valid; padding-invalid positions are always filled with the large-negative
            mask value, matching the dense head).
    """

    def __init__(
        self,
        d_model: int,
        pointer_dim: int,
        subpatch_hidden: int,
        present_hidden: int = 0,
        num_heads: int = 1,
        tap_layers: tuple[int, ...] = INNERZOOM_TAP_LAYERS,
        rank: int = 128,
        fuse_hidden: int = 64,
        topk: int = 64,
        router_rank: int = 8,
        router_tau: float = 1.0,
        router_prior_weight: float = 1.0,
        st_router: bool = True,
        mid_bg_value: float = 0.0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            pointer_dim=pointer_dim,
            subpatch_hidden=subpatch_hidden,
            present_hidden=present_hidden,
            num_heads=num_heads,
            tap_layers=tap_layers,
            rank=rank,
            fuse_hidden=fuse_hidden,
        )
        self.topk = int(topk)
        self.router_rank = int(router_rank)
        self.router_tau = float(router_tau)
        self.router_prior_weight = float(router_prior_weight)
        self.st_router = bool(st_router)
        self.mid_bg_value = float(mid_bg_value)
        self.router_q_proj = nn.Linear(d_model, self.router_rank, bias=False)
        self.router_k_proj = nn.Linear(d_model, self.router_rank, bias=False)
        self.router_scale = 1.0 / math.sqrt(float(self.router_rank))

    def _route(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        pm_safe: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared top-K router over final-layer tokens.

        Returns:
            topk_idx:        [B, K] selected token indices (hard, non-differentiable).
            router_prior_sel:[B, K] gathered router logits (differentiable soft prior).
            st_sel:          [B, K] straight-through selection gate (forward == 1).
        """
        b, p, _ = patch_tokens.shape
        k = min(self.topk, p)
        r_q = self.router_q_proj(act_hidden)  # [B, r_route]
        r_k = self.router_k_proj(patch_tokens)  # [B, P, r_route]
        router_logits = torch.bmm(r_q.unsqueeze(1), r_k.transpose(1, 2)).squeeze(1) * self.router_scale  # [B, P]
        if pm_safe is not None:
            router_logits = router_logits.masked_fill(~pm_safe, _neg_for(router_logits.dtype))
        topk_idx = router_logits.topk(k, dim=-1).indices  # [B, K]
        router_prior_sel = router_logits.gather(1, topk_idx)  # [B, K] (differentiable)
        if self.st_router:
            soft = F.softmax(router_logits.float() / self.router_tau, dim=-1)  # [B, P]
            soft_sel = soft.gather(1, topk_idx).to(router_prior_sel.dtype)  # [B, K]
            # Straight-through: forward value == 1 (hard selection kept), backward
            # routes gradient through the soft router distribution.
            st_sel = soft_sel + (1.0 - soft_sel).detach()
        else:
            st_sel = torch.ones_like(router_prior_sel)
        return topk_idx, router_prior_sel, st_sel

    def forward_rich_with_mid(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[int, torch.Tensor]]:
        b, p, d = patch_tokens.shape
        device = patch_tokens.device
        mid_logits: dict[int, torch.Tensor] = {}
        act_eff = act_hidden
        pm = patch_mask.to(device=device, dtype=torch.bool) if patch_mask is not None else None
        pm_safe = None
        if pm is not None:
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))

        if mid_layer_states is not None:
            k = min(self.topk, p)
            topk_idx, router_prior_sel, st_sel = self._route(act_hidden, patch_tokens, pm_safe)
            # gather index expanded for token values: [B, K, D]
            gather_idx = topk_idx.unsqueeze(-1).expand(b, k, d)
            evidences: list[torch.Tensor] = []
            for i, l_idx in enumerate(self.tap_layers):
                m_act, m_pt = mid_layer_states[l_idx]
                # Gather ONLY the K selected mid-layer tokens (differentiable w.r.t. values).
                m_pt_sel = m_pt.gather(1, gather_idx)  # [B, K, D]
                mq = self.iz_q_projs[i](m_act).unsqueeze(1)  # [B, 1, r]
                mk_sel = self.iz_k_projs[i](m_pt_sel)  # [B, K, r]  (K*D*r MACs, not P*D*r)
                m_log_sel = torch.bmm(mq, mk_sel.transpose(1, 2)).squeeze(1) * self.iz_scale  # [B, K]
                # Soft routing prior (differentiable -> router gradient, shapes forward).
                m_log_sel = m_log_sel + self.router_prior_weight * router_prior_sel.to(m_log_sel.dtype)
                if pm is not None:
                    pm_sel = pm.gather(1, topk_idx)  # [B, K]
                    m_log_sel = m_log_sel.masked_fill(~pm_sel, _neg_for(m_log_sel.dtype))
                    m_attn_sel = F.softmax(m_log_sel.float().masked_fill(~pm_sel, float("-inf")), dim=-1)
                    m_attn_sel = torch.where(pm_sel, m_attn_sel, torch.zeros_like(m_attn_sel)).to(m_pt.dtype)
                else:
                    m_attn_sel = F.softmax(m_log_sel.float(), dim=-1).to(m_pt.dtype)
                # Straight-through selection gate (forward == 1, backward -> router).
                m_attn_sel = m_attn_sel * st_sel.to(m_attn_sel.dtype)
                m_ev = torch.bmm(m_attn_sel.unsqueeze(1), m_pt_sel).squeeze(1)  # [B, D]
                evidences.append(m_ev)

                # Build [B, P] mid logits for the residual add + aux loss. Background is
                # the large-negative mask value on padding-invalid positions and
                # `mid_bg_value` (default 0.0) on valid-but-not-selected positions, so the
                # dense residual-add code path stays valid and warm-start parity holds.
                if pm_safe is not None:
                    bg = torch.where(
                        pm_safe,
                        torch.full((b, p), self.mid_bg_value, device=device, dtype=m_log_sel.dtype),
                        torch.full((b, p), _neg_for(m_log_sel.dtype), device=device, dtype=m_log_sel.dtype),
                    )
                else:
                    bg = torch.full((b, p), self.mid_bg_value, device=device, dtype=m_log_sel.dtype)
                mid_logits[l_idx] = bg.scatter(1, topk_idx, m_log_sel)

            fused_ev = self.iz_fuse_mlp(torch.cat(evidences, dim=-1))  # [B, D]
            act_eff = act_hidden + self.iz_gamma_h.to(dtype=act_hidden.dtype) * fused_ev

        logits = self._pointer_logits(act_eff, patch_tokens)

        if mid_logits:
            for i, l_idx in enumerate(self.tap_layers):
                logits = logits + self.iz_alpha_l[i].to(dtype=logits.dtype) * mid_logits[l_idx]

        if patch_mask is not None:
            logits = logits.masked_fill(~pm_safe, _neg_for(logits.dtype))
            attn = F.softmax(logits.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
            attn = torch.where(pm, attn, torch.zeros_like(attn)).to(patch_tokens.dtype)
        else:
            attn = F.softmax(logits.float(), dim=-1).to(patch_tokens.dtype)

        attended = torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)
        sub_in = torch.cat([act_eff, attended], dim=-1)
        sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))
        present_logit = self.present_head(sub_in).squeeze(-1) if self.present_head is not None else None
        return logits, sub_xy, attn, present_logit, mid_logits

    def forward_rich(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        logits, sub_xy, attn, present_logit, _ = self.forward_rich_with_mid(
            act_hidden, patch_tokens, patch_mask=patch_mask, mid_layer_states=mid_layer_states
        )
        return logits, sub_xy, attn, present_logit


# ---------------------------------------------------------------------------
# Analytical FLOP model (MACs; 1 MAC = 2 FLOPs). B=1 per-sample counts.
# ---------------------------------------------------------------------------
def base_pointer_head_macs(
    P: int,
    D: int,
    pointer_dim: int,
    subpatch_hidden: int,
    num_heads: int = 1,
    present_hidden: int = 0,
) -> int:
    """MACs for the shared base PointerAttentionHead forward (per sample)."""
    q_proj = D * pointer_dim
    k_proj = P * D * pointer_dim
    score = P * pointer_dim  # single fused query (num_heads collapses to same order)
    attended = P * D
    subpatch = (2 * D) * subpatch_hidden + subpatch_hidden * 2
    present = ((2 * D) * present_hidden + present_hidden * 1) if present_hidden > 0 else 0
    return q_proj + k_proj + score + attended + subpatch + present


def dense_innerzoom_overhead_macs(
    P: int,
    D: int,
    rank: int,
    n_taps: int,
    fuse_hidden: int,
) -> int:
    """MACs of the DENSE InnerZoom mid-layer overhead (per sample), excluding base head.

    Per tap: q_proj D*r + k_proj P*D*r + score P*r + evidence P*D.
    Plus fusion MLP (D*n_taps)*fuse_hidden + fuse_hidden*D and n_taps residual adds (P).
    """
    per_tap = D * rank + P * D * rank + P * rank + P * D
    taps = n_taps * per_tap
    fuse = (D * n_taps) * fuse_hidden + fuse_hidden * D
    resid = n_taps * P
    return taps + fuse + resid


def sparse_innerzoom_overhead_macs(
    P: int,
    D: int,
    rank: int,
    n_taps: int,
    fuse_hidden: int,
    topk: int,
    router_rank: int,
) -> int:
    """MACs of the SPARSE top-K InnerZoom mid-layer overhead (per sample), excl. base head.

    Router (once): q D*rr + k P*D*rr + score P*rr.
    Per tap (on K gathered tokens): q_proj D*r + k_proj K*D*r + score K*r + evidence K*D.
    Plus fusion MLP (unchanged) and n_taps scatter/residual (K) + mid_logits build (P).
    """
    k = min(topk, P)
    router = D * router_rank + P * D * router_rank + P * router_rank
    per_tap = D * rank + k * D * rank + k * rank + k * D
    taps = n_taps * per_tap
    fuse = (D * n_taps) * fuse_hidden + fuse_hidden * D
    resid = n_taps * k
    mid_build = n_taps * P  # scatter writes to build [B, P] mid_logits (memory op)
    return router + taps + fuse + resid + mid_build


# ---------------------------------------------------------------------------
# Synthetic input builder for tests / benchmarks (deterministic under a seed)
# ---------------------------------------------------------------------------
def make_synthetic_inputs(
    B: int,
    P: int,
    D: int,
    tap_layers: tuple[int, ...] = INNERZOOM_TAP_LAYERS,
    with_mask: bool = True,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> dict[str, Any]:
    """Build deterministic synthetic inputs matching the head's tensor contract."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    act_hidden = torch.randn(B, D, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    patch_tokens = torch.randn(B, P, D, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for l in tap_layers:
        m_act = torch.randn(B, D, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
        m_pt = torch.randn(B, P, D, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
        mid_layer_states[l] = (m_act, m_pt)
    patch_mask = None
    if with_mask:
        # Random valid mask with >= topk valid tokens per row (so top-K is well-defined).
        patch_mask = (torch.rand(B, P, generator=g) > 0.15).to(device=device)
        patch_mask[:, : max(64, P // 2)] = True  # guarantee enough valid tokens
    return {
        "act_hidden": act_hidden,
        "patch_tokens": patch_tokens,
        "patch_mask": patch_mask,
        "mid_layer_states": mid_layer_states,
    }
