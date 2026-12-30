"""InnerZoomPointerHead — cross-layer cue-bridging pointer head (Stage A v11/v12).

Standalone, self-contained implementation of the exact ``InnerZoomPointerHead``
specified in ``results/stage_a_v10_forensics/V10_FORENSICS_AND_V11_SPEC.md``
(Pillar 2.A, "Exact InnerZoomPointerHead Spec", lines 135-147). The module mirrors
the frozen v11 reference implementation in ``train_executioner.py`` (class
``InnerZoomPointerHead``) parameter-for-parameter — identical module/parameter
names (``iz_q_projs``, ``iz_k_projs``, ``iz_fuse_mlp``, ``iz_gamma_h``,
``iz_alpha_l``) — so v11 warm-start bundles (``action_heads*.safetensors``) load
into this module with zero key changes and strict=False missing keys limited to
the ``iz_*`` parameters.

Spec formulas (D = d_model = 2048 for LFM3-VL-2B, P = number of visual patch
tokens, taps l in {10, 14, 18} = full_attention layer outputs, low-rank r = 128)::

    a^(l)       = softmax( (W_q^(l) h_act^(l)) (W_k^(l) V^(l))^T / sqrt(r) )  in R^P
    e^(l)       = a^(l) V^(l)                                                  in R^D
    h~_act      = h_act^(23) + gamma_h * MLP_fuse([e^(10); e^(14); e^(18)])
    logits_final = logits^(23)(h~_act) + sum_l alpha_l * logits^(l)
    L_aux       = aux_weight * mean_{l in {14, 18}} CE(logits^(l), ptr_idx)

``gamma_h`` (scalar) and ``alpha_l`` (per-tap vector) are learned gates
initialized to exactly 0.0, so a warm-started head sits at EXACT bitwise parity
with the base ``PointerAttentionHead`` at step 0 (verified in ``test_module.py``).
The deep-supervision auxiliary loss (weight 0.15, layers L14/L18) is what drives
gradient into the mid-layer taps while the gates are still closed.

Parameter accounting at full LFM3-VL-2B scale (D=2048, r=128, fuse_hidden=64,
3 taps), InnerZoom-specific "cross-layer evidence state" parameters:

* ``W_q^(l)``, ``W_k^(l)`` per tap, bias-free: 3 * 2 * 2048 * 128 = 1,572,864
* ``MLP_fuse`` Linear(3D -> 64) + Linear(64 -> D), with biases: 526,400
* gates ``gamma_h`` + ``alpha_l``: 1 + 3 = 4
* **total: 2,099,268**

Note: the spec MD states "~1.2M params total". The per-layer r=128 tap
projections alone cost 1,572,864 > 1.2M, so that figure is only reachable with
layer-SHARED ``W_q``/``W_k`` (2 * 2048 * 128 + 526,400 + 4 = 1,050,692). This
module implements the spec formulas exactly (per-layer projections, matching the
frozen v11 reference); see ``NOTES.md`` for the full reconciliation and the v12
recommendation.

Only torch + stdlib are used; no imports from the training harness, so this file
is safe to drop into any export/Loom pipeline.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Spec constants (V10_FORENSICS_AND_V11_SPEC.md lines 135-147 / v11 reference)
# ---------------------------------------------------------------------------

#: full_attention decoder layers tapped for cross-layer evidence (LFM3-VL-2B).
INNERZOOM_TAP_LAYERS: tuple[int, ...] = (10, 14, 18)
#: layers receiving deep-supervision auxiliary CE (spec: L14 and L18 only).
INNERZOOM_AUX_LAYERS: tuple[int, ...] = (14, 18)
#: deep-supervision auxiliary loss weight (spec: 0.15 * CE at L14/L18).
INNERZOOM_AUX_WEIGHT: float = 0.15
#: low-rank spatial attention projection dim (spec: r = 128).
INNERZOOM_RANK: int = 128
#: bottleneck dim of the gated cross-layer evidence fuse MLP (v11 reference: 64).
INNERZOOM_FUSE_HIDDEN: int = 64

#: masked-fill value used for fp32 logits (matches v11 reference).
_MASK_FP32: float = -1e9
#: masked-fill value used for non-fp32 (bf16/fp16) logits (matches v11 reference).
_MASK_LOWP: float = -1e4


def _mask_value(dtype: torch.dtype) -> float:
    """Return the additive mask value used for logits of the given dtype."""
    return _MASK_FP32 if dtype == torch.float32 else _MASK_LOWP


def count_parameters(module: nn.Module) -> int:
    """Return the total number of trainable parameters of ``module``."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Base pointer head (mirrors train_executioner.py PointerAttentionHead)
# ---------------------------------------------------------------------------


class PointerAttentionHead(nn.Module):
    """Dot-product <ACT> pointer over visual patches + sub-patch MLP.

    This is the baseline head the InnerZoom gates are measured against: with all
    InnerZoom gates at zero, ``InnerZoomPointerHead`` reproduces this head's
    outputs bitwise.

    Args:
        d_model: hidden size D of the backbone (2048 for LFM3-VL-2B).
        pointer_dim: low-rank dim of the pointer q/k projections.
        subpatch_hidden: hidden dim of the sub-patch (dx, dy) MLP.
        present_hidden: if > 0, attach a present_logit head on [act, attended].
        num_heads: number of pointer heads (1 = v3/v5 backward-compat).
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

    def _pointer_logits(self, act_hidden: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Compute raw (pre-mask) pointer logits [B, P] from an act hidden state."""
        if self.num_heads == 1:
            q = self.q_proj(act_hidden).unsqueeze(1)  # [B, 1, Pd]
            k = self.k_proj(patch_tokens)  # [B, P, Pd]
            return torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale  # [B, P]
        b, p, _ = patch_tokens.shape
        nh, hd = self.num_heads, self.head_dim
        q = self.q_proj(act_hidden).view(b, nh, 1, hd)
        k = self.k_proj(patch_tokens).view(b, p, nh, hd).permute(0, 2, 3, 1)  # [B, H, Hd, P]
        logits_h = torch.matmul(q, k).squeeze(2) * self.scale  # [B, H, P]
        assert self.head_logits_weight is not None
        w = F.softmax(self.head_logits_weight.float(), dim=0).to(logits_h.dtype)  # [H]
        return (logits_h * w.view(1, nh, 1)).sum(dim=1)  # [B, P]

    def _masked_softmax(
        self, logits: torch.Tensor, patch_mask: torch.Tensor | None, out_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the patch mask to logits and return (masked_logits, attention).

        Mirrors the v11 reference exactly: masked positions get a large negative
        logit, rows whose mask is entirely False fall back to an all-True mask
        (no NaN), and attention is exactly zero at masked positions.
        """
        if patch_mask is None:
            attn = F.softmax(logits.float(), dim=-1).to(out_dtype)
            return logits, attn
        pm = patch_mask.to(device=logits.device, dtype=torch.bool)
        row_has_any = pm.any(dim=-1, keepdim=True)
        pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
        logits = logits.masked_fill(~pm_safe, _mask_value(logits.dtype))
        attn = F.softmax(logits.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
        attn = torch.where(pm, attn, torch.zeros_like(attn)).to(out_dtype)
        return logits, attn

    def forward_rich(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Full forward pass.

        Args:
            act_hidden: <ACT> query hidden state [B, D] (final layer).
            patch_tokens: visual patch tokens V [B, P, D] (final layer).
            patch_mask: optional boolean valid-patch mask [B, P].

        Returns:
            (logits [B, P], sub_xy [B, 2] in [0, 1], attn [B, P], present_logit [B] or None).
        """
        logits = self._pointer_logits(act_hidden, patch_tokens)
        logits, attn = self._masked_softmax(logits, patch_mask, patch_tokens.dtype)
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
        """Compact forward returning (logits, sub_xy, attn)."""
        logits, sub_xy, attn, _ = self.forward_rich(act_hidden, patch_tokens, patch_mask)
        return logits, sub_xy, attn


# ---------------------------------------------------------------------------
# Mid-layer tap capture (mirrors train_executioner.py _MidLayerCaptureContext)
# ---------------------------------------------------------------------------


class MidLayerTapCapture:
    """Forward-hook context manager capturing decoder layer outputs at tap layers.

    Usage::

        with capture_mid_layer_hidden_states(lm, (10, 14, 18)) as caps:
            out = lm(...)
        # caps[l] is the full hidden-state tensor [B, S, D] produced by layer l

    The caller then extracts the <ACT> position and the visual patch positions
    from each captured tensor (see :func:`extract_act_and_patch_states`) and
    passes them to :meth:`InnerZoomPointerHead.forward_rich_with_mid` as
    ``mid_layer_states={l: (h_act^(l), V^(l))}``.
    """

    def __init__(self, language_model: nn.Module, layer_indices: tuple[int, ...] = INNERZOOM_TAP_LAYERS) -> None:
        self.language_model = language_model
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.captured: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []

    def __enter__(self) -> dict[int, torch.Tensor]:
        base_lm = getattr(self.language_model, "_orig_mod", self.language_model)
        layers = getattr(base_lm, "layers", None)
        if layers is None:
            raise AttributeError(f"capture_mid_layer_hidden_states: {type(base_lm).__name__} has no .layers attribute")
        n_layers = len(layers)
        for idx in self.layer_indices:
            if idx < 0 or idx >= n_layers:
                raise IndexError(f"InnerZoom tap layer {idx} out of range for model with {n_layers} layers")

            def _make_hook(layer_idx: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    self.captured[layer_idx] = h

                return _hook

            self._handles.append(layers[idx].register_forward_hook(_make_hook(idx)))
        return self.captured

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def capture_mid_layer_hidden_states(
    language_model: nn.Module,
    layer_indices: tuple[int, ...] = INNERZOOM_TAP_LAYERS,
) -> MidLayerTapCapture:
    """Capture hidden states from tapped mid-layers (e.g. L10/L14/L18) via lightweight hooks."""
    return MidLayerTapCapture(language_model, layer_indices=layer_indices)


def extract_act_and_patch_states(
    hidden: torch.Tensor,
    act_token_idx: torch.Tensor,
    patch_token_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract (h_act, V) tap states from a captured full-sequence hidden tensor.

    Args:
        hidden: captured layer output [B, S, D].
        act_token_idx: <ACT> token position per row, [B] (or [B, 1]) long.
        patch_token_idx: visual patch token positions per row, [B, P] long.

    Returns:
        (h_act [B, D], V [B, P, D]) ready for ``mid_layer_states``.
    """
    b, _s, d = hidden.shape
    act_idx = act_token_idx.long().view(b, 1, 1).expand(b, 1, d)
    h_act = hidden.gather(1, act_idx).squeeze(1)  # [B, D]
    p = patch_token_idx.shape[1]
    patch_idx = patch_token_idx.long().unsqueeze(-1).expand(b, p, d)
    v = hidden.gather(1, patch_idx)  # [B, P, D]
    return h_act, v


# ---------------------------------------------------------------------------
# Deep-supervision auxiliary loss (mirrors stage_a_grpo.py InnerZoom wiring)
# ---------------------------------------------------------------------------


def innerzoom_deep_supervision_loss(
    mid_logits: dict[int, torch.Tensor],
    pointer_idx: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    aux_layers: tuple[int, ...] = INNERZOOM_AUX_LAYERS,
    aux_weight: float = INNERZOOM_AUX_WEIGHT,
) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
    """Deep-supervision auxiliary CE on mid-layer pointer logits (spec item 3).

    Applies ``aux_weight * CE(logits^(l), ptr_idx)`` at each layer in
    ``aux_layers`` (spec: L14 and L18, weight 0.15), averaged over the layers
    present in ``mid_logits`` and over valid (weighted) samples — exactly the
    wiring used by the v11 GRPO/SFT loops.

    Args:
        mid_logits: mapping layer idx -> mid-layer pointer logits [B, P].
        pointer_idx: ground-truth target patch index [B] (loss-side only; never
            touches the forward path).
        sample_weight: optional per-sample weights [B]; zero-weight rows do not
            contribute. Defaults to uniform weights.
        aux_layers: layers to supervise (default (14, 18)).
        aux_weight: scalar multiplier on the mean aux CE (default 0.15).

    Returns:
        (weighted_loss, raw_aux_ce, per_layer_raw_ce): the scalar to add to the
        total loss, the unweighted mean aux CE (for logging), and the per-layer
        raw CE terms.
    """
    ptr_idx_t = pointer_idx.long()
    if sample_weight is not None:
        w = sample_weight.to(device=ptr_idx_t.device, dtype=torch.float32)
    else:
        w = torch.ones_like(ptr_idx_t, dtype=torch.float32)
    denom = w.sum().clamp_min(1.0)
    terms: list[torch.Tensor] = []
    per_layer: dict[int, torch.Tensor] = {}
    for l_idx in aux_layers:
        if l_idx in mid_logits:
            ce = F.cross_entropy(mid_logits[l_idx].float(), ptr_idx_t, reduction="none")
            term = (ce * w).sum() / denom
            terms.append(term)
            per_layer[l_idx] = term
    if not terms:
        zero = torch.zeros((), dtype=torch.float32, device=ptr_idx_t.device)
        return zero, zero, {}
    raw = sum(terms) / float(len(terms))
    return aux_weight * raw, raw, per_layer


# ---------------------------------------------------------------------------
# InnerZoomPointerHead (the spec head)
# ---------------------------------------------------------------------------


class InnerZoomPointerHead(PointerAttentionHead):
    """InnerZoom mid-layer cross-layer cue-bridging pointer head (spec lines 135-147).

    Taps full_attention layers L10/L14/L18 with low-rank (r=128) spatial pointer
    attention, attends region evidence ``e^(l) = a^(l) V^(l)``, fuses the
    cross-layer evidence through a gated residual MLP into the final <ACT>
    hidden state, and adds gated residual mid-layer logits::

        h~_act       = h_act^(23) + gamma_h * MLP_fuse([e^(10); e^(14); e^(18)])
        logits_final = logits^(23)(h~_act) + sum_l alpha_l * logits^(l)

    All gates (``iz_gamma_h``, ``iz_alpha_l``) are zero-initialized, so
    warm-starting from a base ``PointerAttentionHead`` checkpoint gives EXACT
    bitwise parity at step 0 while the deep-supervision aux loss (L14/L18,
    weight 0.15) immediately trains the mid-layer taps.

    Args:
        d_model: hidden size D (2048 for LFM3-VL-2B).
        pointer_dim: base pointer q/k projection dim.
        subpatch_hidden: sub-patch MLP hidden dim.
        present_hidden: if > 0, attach the present_logit head.
        num_heads: pointer heads (1 = default).
        tap_layers: decoder layers tapped for evidence (default (10, 14, 18)).
        rank: low-rank spatial attention dim r (default 128).
        fuse_hidden: bottleneck dim of the evidence fuse MLP (default 64).
        aux_layers: deep-supervision layers (default (14, 18)).
        aux_weight: deep-supervision loss weight (default 0.15).
    """

    def __init__(
        self,
        d_model: int,
        pointer_dim: int,
        subpatch_hidden: int,
        present_hidden: int = 0,
        num_heads: int = 1,
        tap_layers: tuple[int, ...] = INNERZOOM_TAP_LAYERS,
        rank: int = INNERZOOM_RANK,
        fuse_hidden: int = INNERZOOM_FUSE_HIDDEN,
        aux_layers: tuple[int, ...] = INNERZOOM_AUX_LAYERS,
        aux_weight: float = INNERZOOM_AUX_WEIGHT,
    ) -> None:
        super().__init__(
            d_model=d_model,
            pointer_dim=pointer_dim,
            subpatch_hidden=subpatch_hidden,
            present_hidden=present_hidden,
            num_heads=num_heads,
        )
        self.tap_layers = tuple(int(l) for l in tap_layers)
        self.aux_layers = tuple(int(l) for l in aux_layers)
        self.aux_weight = float(aux_weight)
        self.iz_rank = int(rank)
        self.iz_fuse_hidden = int(fuse_hidden)
        self.iz_scale = 1.0 / math.sqrt(float(self.iz_rank))
        n_taps = len(self.tap_layers)
        # Per-tap low-rank projections W_q^(l), W_k^(l): D -> r, bias-free.
        self.iz_q_projs = nn.ModuleList([nn.Linear(d_model, self.iz_rank, bias=False) for _ in range(n_taps)])
        self.iz_k_projs = nn.ModuleList([nn.Linear(d_model, self.iz_rank, bias=False) for _ in range(n_taps)])
        # Gated residual evidence fuse: [e^(10); e^(14); e^(18)] (n_taps * D) -> D.
        self.iz_fuse_mlp = nn.Sequential(
            nn.Linear(d_model * n_taps, self.iz_fuse_hidden),
            nn.SiLU(),
            nn.Linear(self.iz_fuse_hidden, d_model),
        )
        # Learned gates, zero-initialized for exact step-0 parity.
        self.iz_gamma_h = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.iz_alpha_l = nn.Parameter(torch.zeros(n_taps, dtype=torch.float32))

    def innerzoom_extra_parameters(self) -> int:
        """Number of InnerZoom-specific (cross-layer evidence state) parameters."""
        return sum(p.numel() for n, p in self.named_parameters() if n.startswith("iz_"))

    def forward_rich_with_mid(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, dict[int, torch.Tensor]]:
        """Forward pass with mid-layer evidence taps.

        Args:
            act_hidden: final-layer <ACT> hidden state h_act^(23) [B, D].
            patch_tokens: final-layer visual patch tokens V^(23) [B, P, D].
            patch_mask: optional boolean valid-patch mask [B, P].
            mid_layer_states: optional mapping tap layer idx -> (h_act^(l) [B, D],
                V^(l) [B, P, D]) captured at each tapped layer. All ``tap_layers``
                must be present when the mapping is given. When None, the head
                reduces exactly to the base ``PointerAttentionHead`` path.

        Returns:
            (logits [B, P], sub_xy [B, 2], attn [B, P], present_logit [B] or None,
            mid_logits {layer idx: [B, P]}).
        """
        mid_logits: dict[int, torch.Tensor] = {}
        act_eff = act_hidden
        if mid_layer_states is not None:
            evidences: list[torch.Tensor] = []
            pm = patch_mask.to(device=patch_tokens.device, dtype=torch.bool) if patch_mask is not None else None
            pm_safe: torch.Tensor | None = None
            if pm is not None:
                row_has_any = pm.any(dim=-1, keepdim=True)
                pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            for i, l_idx in enumerate(self.tap_layers):
                m_act, m_pt = mid_layer_states[l_idx]
                # Low-rank (r) spatial pointer attention map at layer l.
                mq = self.iz_q_projs[i](m_act).unsqueeze(1)  # [B, 1, r]
                mk = self.iz_k_projs[i](m_pt)  # [B, P, r]
                m_log = torch.bmm(mq, mk.transpose(1, 2)).squeeze(1) * self.iz_scale  # [B, P]
                if pm is not None and pm_safe is not None:
                    m_log = m_log.masked_fill(~pm_safe, _mask_value(m_log.dtype))
                    m_attn = F.softmax(m_log.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
                    m_attn = torch.where(pm, m_attn, torch.zeros_like(m_attn)).to(m_pt.dtype)
                else:
                    m_attn = F.softmax(m_log.float(), dim=-1).to(m_pt.dtype)
                mid_logits[l_idx] = m_log
                # Attended region evidence e^(l) = a^(l) V^(l) in R^D.
                m_ev = torch.bmm(m_attn.unsqueeze(1), m_pt).squeeze(1)  # [B, D]
                evidences.append(m_ev)
            fused_ev = self.iz_fuse_mlp(torch.cat(evidences, dim=-1))  # [B, D]
            act_eff = act_hidden + self.iz_gamma_h.to(dtype=act_hidden.dtype) * fused_ev

        # Final-layer pointer logits computed from the (gated) fused act state.
        logits = self._pointer_logits(act_eff, patch_tokens)

        # Gated residual mid-layer logits: logits += sum_l alpha_l * logits^(l).
        for i, l_idx in enumerate(self.tap_layers):
            if l_idx in mid_logits:
                logits = logits + self.iz_alpha_l[i].to(dtype=logits.dtype) * mid_logits[l_idx]

        logits, attn = self._masked_softmax(logits, patch_mask, patch_tokens.dtype)
        attended = torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)  # [B, D]
        sub_in = torch.cat([act_eff, attended], dim=-1)
        sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))  # [B, 2]
        present_logit = self.present_head(sub_in).squeeze(-1) if self.present_head is not None else None
        return logits, sub_xy, attn, present_logit, mid_logits

    def forward_rich(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Forward pass returning (logits, sub_xy, attn, present_logit)."""
        logits, sub_xy, attn, present_logit, _ = self.forward_rich_with_mid(
            act_hidden, patch_tokens, patch_mask=patch_mask, mid_layer_states=mid_layer_states
        )
        return logits, sub_xy, attn, present_logit

    def deep_supervision_loss(
        self,
        mid_logits: dict[int, torch.Tensor],
        pointer_idx: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        """Deep-supervision aux CE using this head's ``aux_layers``/``aux_weight``.

        See :func:`innerzoom_deep_supervision_loss`. Returns
        (weighted_loss, raw_aux_ce, per_layer_raw_ce).
        """
        return innerzoom_deep_supervision_loss(
            mid_logits,
            pointer_idx,
            sample_weight=sample_weight,
            aux_layers=self.aux_layers,
            aux_weight=self.aux_weight,
        )
