"""SimCC 1D-marginal + 2D-pointer cross-fusion grounding head (v12_13 lab prototype).

Combines the Stage-A 2D pointer head (``P = grid_h * grid_w = 24 * 42 = 1008`` patch
logits + within-patch ``sub_xy`` offset) with a factorized 1D SimCC head
(``n_bins_x = 1000`` x-bins, ``n_bins_y = 1000`` y-bins) whose marginals are derived
from the pointer distribution and refined by learned projection / cross-attention
residual paths. Trained with a soft-argmax coordinate loss plus a pointer<->SimCC
consistency loss that ties the two representations together ("cross-fusion").

Architecture (per sample)
-------------------------
1. Pointer branch (same math as ``train_executioner.PointerAttentionHead``)::

       ptr_logits = <q_proj(act), k_proj(patches)> / sqrt(pointer_dim)   [B, P]
       attn       = softmax(ptr_logits)  (patch-mask safe)               [B, P]
       sub_xy     = sigmoid(subpatch_mlp([act, attn @ patches]))         [B, 2]

2. SimCC marginal path (parameter-free): exact 2D log-marginals of the pointer
   distribution, upsampled to ``n_bins`` with geometrically consistent linear
   interpolation (``align_corners=False``, see :meth:`marginal_log_probs_1d`)::

       marg_x = logsumexp(ptr_logits.reshape(B, gh, gw), dim=1)  -> [B, gw] -> [B, n_bins_x]
       marg_y = logsumexp(ptr_logits.reshape(B, gh, gw), dim=2)  -> [B, gh] -> [B, n_bins_y]

3. Learned projection path: ``MLP(act_hidden) -> n_bins_x + n_bins_y`` residual logits
   (last layer zero-initialized).
4. Learned cross-attention path: learned per-bin queries ``bin_emb_x/y`` attend over
   patch tokens (keys/values from linear projections); a zero-initialized output
   projection maps the attended context to per-bin residual logits.
5. Cross-fusion::

       simcc_x = marg_x + proj_x + ca_x      simcc_y = marg_y + proj_y + ca_y

Warm-start and gradient-flow guarantees (verified in ``test_module.py``)
------------------------------------------------------------------------
* At init, paths 3/4 output exactly 0, so ``simcc == upsampled pointer marginals``
  bitwise: a pointer-only checkpoint can warm-start this head with zero behavior
  change, and every SimCC loss initially trains the pointer branch through path 2.
* ``dL/d(zero-init output weights) != 0`` at step 0, so the learned gates open
  after one optimizer step; afterwards every parameter receives non-zero gradient.
  (At step 0 the gradients into the zero-init sub-networks — ``proj[0]``,
  ``bin_emb_*``, ``simcc_k/v`` — are exactly zero by construction; this is the
  intended warm-start gating, verified explicitly in the tests.)
* ``dL_simcc / d(pointer params) != 0`` via path 2 (cross-fusion gradient flow),
  and ``dL / d(patch_tokens) != 0`` (the v11 visual-token gradient invariant that
  the decoupled ``SimCCAuxHead`` violated).

Coordinate conventions (shared by head, loss, decoders)
--------------------------------------------------------
* Image space is the letterboxed canvas in norm1000 units: ``x, y in [0, 1000]``.
* Patch ``(gy, gx)`` covers norm-x ``[gx/gw*1000, (gx+1)/gw*1000]`` (analogously y);
  center ``((gx+0.5)/gw*1000, (gy+0.5)/gh*1000)``. Flat index ``p = gy*gw + gx``.
* SimCC bin ``i`` of ``n_bins`` covers ``[i*1000/n_bins, (i+1)*1000/n_bins]`` with
  center ``(i+0.5)*1000/n_bins``. For ``n_bins = 1000`` one bin == one norm1000 unit
  (``~1.34 px`` in x on a 1344-wide letterbox), i.e. ~24x finer than the 42-column
  pointer grid in x and ~42x finer than the 24-row grid in y.
* ``sub_xy in [0, 1]^2`` is the within-patch offset: decoded ``x = (gx+sub_x)/gw*1000``.

Dtype policy
------------
FP16/BF16 inputs are upcast to FP32 inside attention/softmax/marginal compute
(stability over 1000-bin softmaxes); FP32 and FP64 inputs keep their dtype
(FP64 preservation enables exact finite-difference gradient checks). Learned
projections run in their weight dtype. Decoders return FP32 norm1000 coordinates.

Complexity (real config: d_model=2048, pointer_dim=256, simcc_dim=64, proj_hidden=256)
--------------------------------------------------------------------------------------
* ~3.53M parameters (breakdown via :meth:`SimCCPtrHybridHead.count_parameters`).
* ~2.1 GFLOP forward per sample at ``P=1008``, dominated by the patch key/value
  projections and the ``[1000, 1008]`` cross-attention matrices.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NORM1000: float = 1000.0
_LOW_PRECISION = (torch.float16, torch.bfloat16)


def _stable_float(x: torch.Tensor) -> torch.Tensor:
    """Upcast FP16/BF16 to FP32 for stable softmax/logsumexp; preserve FP32/FP64."""
    return x.float() if x.dtype in _LOW_PRECISION else x


# ---------------------------------------------------------------------------
# Shared coordinate helpers
# ---------------------------------------------------------------------------


def patch_centers_norm1000(
    grid_h: int,
    grid_w: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``[P, 2]`` patch-center coordinates in norm1000 (x, y), flat index ``p = gy*gw + gx``."""
    gh, gw = int(grid_h), int(grid_w)
    ys = (torch.arange(gh, device=device, dtype=dtype) + 0.5) / float(gh) * NORM1000
    xs = (torch.arange(gw, device=device, dtype=dtype) + 0.5) / float(gw) * NORM1000
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)


def bin_centers_norm1000(
    n_bins: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``[n_bins]`` bin-center coordinates in norm1000: ``(i + 0.5) * 1000 / n_bins``."""
    return (torch.arange(int(n_bins), device=device, dtype=dtype) + 0.5) * (NORM1000 / float(n_bins))


def gaussian_1d_target_norm1000(
    t_norm1000: torch.Tensor,
    n_bins: int,
    sigma_bins: float,
) -> torch.Tensor:
    """Normalized 1D Gaussian target distribution over SimCC bins, ``[B, n_bins]``.

    ``sigma_bins`` is expressed in bin units; in norm1000 units the standard
    deviation is ``sigma_bins * 1000 / n_bins`` (for ``n_bins=1000``, 1 bin = 1
    norm1000 unit). Bin centers use the ``(i + 0.5) * 1000 / n_bins`` convention,
    so a target at norm1000 coordinate ``t`` places the Gaussian mean at bin-index
    space position ``t * n_bins / 1000 - 0.5``.
    """
    if sigma_bins <= 0.0:
        raise ValueError(f"sigma_bins must be positive, got {sigma_bins!r}")
    n = int(n_bins)
    t = _stable_float(t_norm1000).clamp(0.0, NORM1000)
    centers = bin_centers_norm1000(n, device=t.device, dtype=t.dtype)  # [n]
    sigma_norm = float(sigma_bins) * (NORM1000 / float(n))
    d = (centers.unsqueeze(0) - t.unsqueeze(1)) / sigma_norm
    w = torch.exp(-0.5 * d * d)
    return w / w.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def _windowed_expectation_norm1000(
    logits: torch.Tensor,
    center_idx: torch.Tensor,
    n_bins: int,
    half_window: int,
) -> torch.Tensor:
    """Soft-argmax (norm1000) restricted to a static ``[center-hw, center+hw]`` bin window.

    Uses the gather + mask idiom (no dynamic shapes, XLA-safe): out-of-range window
    slots are clamped for the gather and masked to ``-1e9`` before the softmax, so
    they contribute exactly zero probability mass.
    """
    lf = _stable_float(logits)
    n = int(n_bins)
    hw = max(0, int(half_window))
    offs = torch.arange(-hw, hw + 1, device=lf.device, dtype=torch.long)  # [W]
    raw = center_idx.unsqueeze(1) + offs.unsqueeze(0)  # [B, W]
    valid = (raw >= 0) & (raw < n)
    clamped = raw.clamp(0, n - 1)
    win = lf.gather(dim=1, index=clamped).masked_fill(~valid, -1e9)
    w = F.softmax(win, dim=-1)  # [B, W]
    centers = (clamped.to(dtype=lf.dtype) + 0.5) * (NORM1000 / float(n))
    return (w * centers).sum(dim=-1)


def soft_argmax_1d_norm1000(
    logits: torch.Tensor,
    n_bins: int,
    half_window: int | None = None,
) -> torch.Tensor:
    """Differentiable soft-argmax of 1D bin logits, returned in norm1000 units ``[B]``.

    * ``half_window=None``: global expectation over all bins (dense gradient
      everywhere; used by the coordinate loss).
    * ``half_window=int``: expectation restricted to a static window around the
      argmax bin (zero global center-pull; used at decode time, mirroring
      ``SimCCAuxHead.local_window_xy_norm1000``). Note the windowed expectation is
      pulled toward its window center, so the window should be centered on the
      best available position estimate (see :func:`decode_fused_norm1000`).
    """
    n = int(n_bins)
    lf = _stable_float(logits)
    if half_window is None:
        p = F.softmax(lf, dim=-1)
        centers = bin_centers_norm1000(n, device=lf.device, dtype=lf.dtype)
        return (p * centers.unsqueeze(0)).sum(dim=-1)
    peak = lf.argmax(dim=-1)
    return _windowed_expectation_norm1000(lf, peak, n, half_window)


# ---------------------------------------------------------------------------
# Decoders (inference-time coordinate readouts, FP32 norm1000 output)
# ---------------------------------------------------------------------------


def decode_pointer_norm1000(
    ptr_logits: torch.Tensor,
    sub_xy: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Argmax patch + within-patch ``sub_xy`` offset -> ``[B, 2]`` norm1000.

    Same convention as ``train_executioner.decode_pointer_coords_norm1000``
    (``use_local_3x3=False``): ``x = (gx + sub_x) / gw * 1000``.
    """
    gh, gw = int(grid_h), int(grid_w)
    top = ptr_logits.float().argmax(dim=-1)  # [B]
    gy = top // gw
    gx = top % gw
    sub = sub_xy.float().clamp(0.0, 1.0)
    cx = (gx.float() + sub[:, 0]) / float(gw) * NORM1000
    cy = (gy.float() + sub[:, 1]) / float(gh) * NORM1000
    return torch.stack([cx, cy], dim=-1).clamp(0.0, NORM1000)


def decode_simcc_norm1000(
    simcc_x: torch.Tensor,
    simcc_y: torch.Tensor,
    n_bins_x: int,
    n_bins_y: int,
    half_window: int | None = None,
) -> torch.Tensor:
    """SimCC soft-argmax decode -> ``[B, 2]`` norm1000 (global, or local window around argmax)."""
    cx = soft_argmax_1d_norm1000(simcc_x, n_bins_x, half_window=half_window).float()
    cy = soft_argmax_1d_norm1000(simcc_y, n_bins_y, half_window=half_window).float()
    return torch.stack([cx, cy], dim=-1).clamp(0.0, NORM1000)


def decode_fused_norm1000(
    ptr_logits: torch.Tensor,
    sub_xy: torch.Tensor,
    simcc_x: torch.Tensor,
    simcc_y: torch.Tensor,
    grid_h: int,
    grid_w: int,
    n_bins_x: int,
    n_bins_y: int,
    half_window_x: int | None = None,
    half_window_y: int | None = None,
) -> torch.Tensor:
    """Cross-fusion decode: pointer argmax + ``sub_xy`` select the window, SimCC refines inside it.

    The 2D pointer argmax patch ``(gy, gx)`` and the learned within-patch offset
    ``sub_xy`` define a center bin per axis; the SimCC soft-argmax is then computed
    inside a static ``+/- half_window`` bin window around that center. This anchors
    the fine (bin-level) SimCC resolution to the pointer's coarse patch selection,
    giving sub-patch precision with zero global center-pull. Centering the window
    on the pointer+sub estimate (rather than the marginal argmax knot) avoids the
    window-center pull bias of a knot-centered window.

    Default windows cover ``+/- ceil(n_bins / grid)`` bins, i.e. the argmax patch
    plus one full patch of margin on each side.
    """
    gh, gw = int(grid_h), int(grid_w)
    nx, ny = int(n_bins_x), int(n_bins_y)
    hw_x = int(half_window_x) if half_window_x is not None else max(1, math.ceil(nx / float(gw)))
    hw_y = int(half_window_y) if half_window_y is not None else max(1, math.ceil(ny / float(gh)))
    top = ptr_logits.float().argmax(dim=-1)  # [B]
    gy = top // gw
    gx = top % gw
    sub = sub_xy.float().clamp(0.0, 1.0)
    # Center bin index whose bin-center is nearest to the pointer+sub coordinate:
    # bin i center = (i + 0.5) * 1000 / n  =>  i = coord / 1000 * n - 0.5.
    ccx = ((gx.float() + sub[:, 0]) / float(gw) * float(nx) - 0.5).round().long().clamp(0, nx - 1)
    ccy = ((gy.float() + sub[:, 1]) / float(gh) * float(ny) - 0.5).round().long().clamp(0, ny - 1)
    fx = _windowed_expectation_norm1000(simcc_x, ccx, nx, hw_x).float()
    fy = _windowed_expectation_norm1000(simcc_y, ccy, ny, hw_y).float()
    return torch.stack([fx, fy], dim=-1).clamp(0.0, NORM1000)


# ---------------------------------------------------------------------------
# Hybrid head
# ---------------------------------------------------------------------------


class SimCCPtrHybridHead(nn.Module):
    """Hybrid grounding head: 2D pointer logits cross-fused with factorized 1D SimCC marginals.

    See the module docstring for the full architecture, conventions, and
    warm-start / gradient-flow guarantees.

    Parameters
    ----------
    d_model: backbone hidden size (``act_hidden``/``patch_tokens`` last dim).
    pointer_dim: dot-product pointer attention dim.
    subpatch_hidden: hidden width of the within-patch offset MLP.
    grid_h, grid_w: 2D pointer grid (``P = grid_h * grid_w`` patches; 24x42 = 1008 in Stage A).
    n_bins_x, n_bins_y: SimCC marginal bin counts (1000 x 1000 in Stage A).
    simcc_dim: cross-attention dim for the learned per-bin query path.
    proj_hidden: hidden width of the learned projection MLP path.
    """

    def __init__(
        self,
        d_model: int,
        pointer_dim: int = 256,
        subpatch_hidden: int = 256,
        grid_h: int = 24,
        grid_w: int = 42,
        n_bins_x: int = 1000,
        n_bins_y: int = 1000,
        simcc_dim: int = 64,
        proj_hidden: int = 256,
    ) -> None:
        super().__init__()
        if d_model <= 0 or pointer_dim <= 0 or subpatch_hidden <= 0:
            raise ValueError(f"invalid dims: d_model={d_model}, pointer_dim={pointer_dim}, subpatch_hidden={subpatch_hidden}")
        if grid_h < 1 or grid_w < 1 or n_bins_x < 2 or n_bins_y < 2:
            raise ValueError(f"invalid grid/bins: grid=({grid_h}, {grid_w}), bins=({n_bins_x}, {n_bins_y})")
        if simcc_dim <= 0 or proj_hidden <= 0:
            raise ValueError(f"invalid simcc_dim={simcc_dim} or proj_hidden={proj_hidden}")
        self.d_model = int(d_model)
        self.pointer_dim = int(pointer_dim)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.n_bins_x = int(n_bins_x)
        self.n_bins_y = int(n_bins_y)
        self.simcc_dim = int(simcc_dim)
        self.num_patches = self.grid_h * self.grid_w

        # --- 1. Pointer branch (mirrors train_executioner.PointerAttentionHead) ---
        self.q_proj = nn.Linear(self.d_model, self.pointer_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.pointer_dim, bias=False)
        self.scale = 1.0 / math.sqrt(float(self.pointer_dim))
        self.subpatch_mlp = nn.Sequential(
            nn.Linear(self.d_model * 2, int(subpatch_hidden)),
            nn.SiLU(),
            nn.Linear(int(subpatch_hidden), 2),
        )

        # --- 3. Learned projection path (last layer zero-init: warm-start parity) ---
        self.proj = nn.Sequential(
            nn.Linear(self.d_model, int(proj_hidden)),
            nn.SiLU(),
            nn.Linear(int(proj_hidden), self.n_bins_x + self.n_bins_y),
        )
        nn.init.zeros_(self.proj[2].weight)
        nn.init.zeros_(self.proj[2].bias)

        # --- 4. Learned cross-attention path (output projections zero-init) ---
        self.bin_emb_x = nn.Parameter(torch.empty(self.n_bins_x, self.simcc_dim))
        self.bin_emb_y = nn.Parameter(torch.empty(self.n_bins_y, self.simcc_dim))
        nn.init.normal_(self.bin_emb_x, std=0.02)
        nn.init.normal_(self.bin_emb_y, std=0.02)
        self.simcc_k = nn.Linear(self.d_model, self.simcc_dim, bias=False)
        self.simcc_v = nn.Linear(self.d_model, self.simcc_dim, bias=False)
        self.simcc_scale = 1.0 / math.sqrt(float(self.simcc_dim))
        # bias=False: every loss term that touches simcc (Gaussian KL, soft-argmax
        # coordinate loss, consistency) is invariant to a constant shift of the bin
        # logits (softmax shift-invariance), so a per-bin scalar output bias would
        # receive identically zero gradient forever -- it is removed, not trained.
        self.out_x = nn.Linear(self.simcc_dim, 1, bias=False)
        self.out_y = nn.Linear(self.simcc_dim, 1, bias=False)
        nn.init.zeros_(self.out_x.weight)
        nn.init.zeros_(self.out_y.weight)

        self.register_buffer(
            "_patch_centers",
            patch_centers_norm1000(self.grid_h, self.grid_w),
            persistent=False,
        )

    # -- pointer branch ------------------------------------------------------

    def pointer_branch(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dot-product pointer attention + sub-patch MLP.

        Returns ``(ptr_logits [B, P], sub_xy [B, 2] in [0,1], attn_probs [B, P])``.
        With ``patch_mask``, dropped slots get a large-negative finite logit
        (``-1e9`` FP32/FP64, ``-1e4`` FP16/BF16; same idiom as
        ``PointerAttentionHead``) and exactly zero attention probability. Rows with
        no valid patch fall back to an all-valid mask (finite outputs guaranteed).
        """
        if patch_tokens.shape[1] != self.num_patches:
            raise ValueError(f"expected {self.num_patches} patch tokens, got {patch_tokens.shape[1]}")
        q = self.q_proj(act_hidden).unsqueeze(1)  # [B, 1, Pd]
        k = self.k_proj(patch_tokens)  # [B, P, Pd]
        logits = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale  # [B, P]
        if patch_mask is not None:
            pm = patch_mask.to(device=logits.device, dtype=torch.bool)
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            neg = -1e9 if logits.dtype in (torch.float32, torch.float64) else -1e4
            logits = logits.masked_fill(~pm_safe, neg)
            attn = F.softmax(_stable_float(logits).masked_fill(~pm_safe, float("-inf")), dim=-1)
            attn = torch.where(pm, attn, torch.zeros_like(attn)).to(patch_tokens.dtype)
        else:
            attn = F.softmax(_stable_float(logits), dim=-1).to(patch_tokens.dtype)
        attended = torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)  # [B, D]
        sub_in = torch.cat([act_hidden, attended], dim=-1)
        sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))  # [B, 2]
        return logits, sub_xy, attn

    # -- SimCC marginal path (parameter-free) --------------------------------

    def marginal_log_probs_1d(
        self,
        ptr_logits: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 2D log-marginals of the pointer distribution, upsampled to ``n_bins``.

        ``marg_x = logsumexp(p2d, dim=1)`` over the ``grid_h`` rows -> ``[B, grid_w]``,
        ``marg_y = logsumexp(p2d, dim=2)`` over the ``grid_w`` cols -> ``[B, grid_h]``,
        then linear interpolation to ``[B, n_bins_x]`` / ``[B, n_bins_y]``.

        ``align_corners=False`` is geometrically exact here: input sample ``j`` sits
        at patch center ``(j + 0.5) / G * 1000`` and output bin ``i`` is wanted at bin
        center ``(i + 0.5) / N * 1000``; ``align_corners=False`` samples input index
        space at ``(i + 0.5) * G / N - 0.5``, which maps to exactly
        ``(i + 0.5) / N * 1000`` in norm1000 (verified by a ramp test in
        ``test_module.py``). Bins beyond the outermost patch centers (up to half a
        patch at each edge) clamp to the edge value, i.e. constant extrapolation of
        the edge patch's mass out to the image border.

        Masked slots use the finite ``-1e9`` idiom (never ``-inf``) so logsumexp and
        interpolation stay finite even if a whole grid row/column is dropped.
        """
        b = int(ptr_logits.shape[0])
        p2d = _stable_float(ptr_logits).reshape(b, self.grid_h, self.grid_w)
        if patch_mask is not None:
            pm = patch_mask.to(device=p2d.device, dtype=torch.bool).reshape(b, self.grid_h, self.grid_w)
            row_has_any = pm.reshape(b, -1).any(dim=-1, keepdim=True).reshape(b, 1, 1)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            p2d = p2d.masked_fill(~pm_safe, -1e9)
        marg_x = torch.logsumexp(p2d, dim=1)  # [B, gw]
        marg_y = torch.logsumexp(p2d, dim=2)  # [B, gh]
        up_x = F.interpolate(marg_x.unsqueeze(1), size=self.n_bins_x, mode="linear", align_corners=False).squeeze(1)
        up_y = F.interpolate(marg_y.unsqueeze(1), size=self.n_bins_y, mode="linear", align_corners=False).squeeze(1)
        return up_x, up_y

    # -- learned cross-attention path -----------------------------------------

    def _cross_attn_context(
        self,
        bin_emb: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Per-bin cross-attention context ``[B, n_bins, simcc_dim]`` in weight dtype.

        Attention logits/softmax run in FP32 (FP64 preserved) for stability; the
        context matmul runs in weight dtype.
        """
        b = int(patch_tokens.shape[0])
        dt = patch_tokens.dtype
        k = self.simcc_k(patch_tokens)  # [B, P, Ds]
        v = self.simcc_v(patch_tokens)  # [B, P, Ds]
        q = bin_emb.to(dt).unsqueeze(0).expand(b, -1, -1)  # [B, N, Ds]
        attn_logits = torch.bmm(q, k.transpose(1, 2)) * self.simcc_scale  # [B, N, P]
        attn_logits = _stable_float(attn_logits)
        if patch_mask is not None:
            pm = patch_mask.to(device=attn_logits.device, dtype=torch.bool)
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            attn_logits = attn_logits.masked_fill(~pm_safe.unsqueeze(1), -1e9)
        attn = F.softmax(attn_logits, dim=-1).to(dt)  # [B, N, P]
        return torch.bmm(attn, v)  # [B, N, Ds]

    # -- cross-fusion ----------------------------------------------------------

    def fuse_simcc(
        self,
        ptr_logits: torch.Tensor,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        learned_paths: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse pointer marginals with learned residual paths -> ``(simcc_x, simcc_y)``.

        ``simcc_x = marg_x + proj_x + ca_x`` (analogously y), each ``[B, n_bins]``.
        With ``learned_paths=False`` (or at init, where the zero-initialized output
        layers make the residual paths exactly 0) this returns the pure upsampled
        pointer marginals bitwise. Learned paths run in weight dtype; the marginal
        path runs in FP32 (FP64 preserved), so the fused output promotes to FP32
        for low-precision inputs.
        """
        marg_x, marg_y = self.marginal_log_probs_1d(ptr_logits, patch_mask)
        if not learned_paths:
            return marg_x, marg_y
        dt = self.proj[0].weight.dtype
        act_in = act_hidden.to(dt)
        ptok_in = patch_tokens.to(dt)
        proj_out = self.proj(act_in)  # [B, Nx + Ny]
        proj_x = proj_out[:, : self.n_bins_x]
        proj_y = proj_out[:, self.n_bins_x :]
        ctx_x = self._cross_attn_context(self.bin_emb_x, ptok_in, patch_mask)
        ctx_y = self._cross_attn_context(self.bin_emb_y, ptok_in, patch_mask)
        ca_x = self.out_x(ctx_x).squeeze(-1)  # [B, Nx]
        ca_y = self.out_y(ctx_y).squeeze(-1)  # [B, Ny]
        return marg_x + proj_x + ca_x, marg_y + proj_y + ca_y

    def forward(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
        learned_paths: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Run the full hybrid head.

        Parameters
        ----------
        act_hidden: ``[B, D]`` ``<ACT>`` query hidden state.
        patch_tokens: ``[B, P, D]`` visual patch tokens (``P = grid_h * grid_w``).
        patch_mask: optional ``[B, P]`` bool keep-mask for pruned patches.
        learned_paths: if False, skip the learned SimCC residual paths (marginal
            path only; identical to init behavior because those paths are
            zero-initialized).

        Returns
        -------
        dict with ``ptr_logits [B, P]``, ``sub_xy [B, 2]``, ``attn_probs [B, P]``,
        ``simcc_x [B, n_bins_x]``, ``simcc_y [B, n_bins_y]``. No target information
        is accepted anywhere in this signature (zero GT peeking by construction).
        """
        ptr_logits, sub_xy, attn = self.pointer_branch(act_hidden, patch_tokens, patch_mask)
        simcc_x, simcc_y = self.fuse_simcc(ptr_logits, act_hidden, patch_tokens, patch_mask, learned_paths)
        return {
            "ptr_logits": ptr_logits,
            "sub_xy": sub_xy,
            "attn_probs": attn,
            "simcc_x": simcc_x,
            "simcc_y": simcc_y,
        }

    def count_parameters(self) -> dict[str, int]:
        """Parameter count broken down by branch, plus ``total``."""
        groups = {
            "pointer_attn": ("q_proj", "k_proj"),
            "subpatch_mlp": ("subpatch_mlp",),
            "simcc_proj": ("proj",),
            "simcc_cross_attn": ("bin_emb_x", "bin_emb_y", "simcc_k", "simcc_v", "out_x", "out_y"),
        }
        out: dict[str, int] = {}
        total = 0
        for name, p in self.named_parameters():
            n = int(p.numel())
            total += n
            for group, prefixes in groups.items():
                if any(name.startswith(pre) for pre in prefixes):
                    out[group] = out.get(group, 0) + n
                    break
            else:
                out["other"] = out.get("other", 0) + n
        out["total"] = total
        return out


# ---------------------------------------------------------------------------
# Combined loss
# ---------------------------------------------------------------------------


class SimCCPtrHybridLoss(nn.Module):
    """Combined training loss for :class:`SimCCPtrHybridHead`.

    Per-sample terms (norm1000 space, combined with detached sample weights):

    1. ``ptr_ce``: patch-mask-safe pointer cross-entropy against ``pointer_idx``.
    2. ``sub_l1``: L1 between predicted ``sub_xy`` and the GT within-patch offset
       (derived from ``target_xy_norm1000`` and ``pointer_idx``).
    3. ``simcc_kl``: ``0.5 * (KL(gauss_x || softmax(simcc_x)) + KL(gauss_y || softmax(simcc_y)))``
       with 1D Gaussian targets of width ``sigma_bins`` (bin units).
    4. ``coord_smooth_l1``: soft-argmax coordinate loss — smooth-L1 between the
       global SimCC soft-argmax expectation and the GT point (beta ``coord_beta``,
       on norm1000/1000 scale). Dense gradient everywhere on the canvas.
    5. ``consistency``: cross-fusion tie — smooth-L1 between the pointer
       distribution's center of mass (softmax(ptr_logits) @ patch centers) and the
       SimCC soft-argmax expectation (symmetric; both branches co-adapt). This is a
       soft regularizer, not a hard constraint: pointer CE keeps the 2D
       distribution peaked at the GT patch, so the center of mass stays near the
       patch center and the residual agreement gap is ~the mean sub-patch offset.

    Samples whose GT patch was dropped by ``patch_mask`` get zero weight (same
    idiom as ``HardFocusGroundingLoss``).
    """

    def __init__(
        self,
        grid_h: int = 24,
        grid_w: int = 42,
        n_bins_x: int = 1000,
        n_bins_y: int = 1000,
        sigma_bins: float = 6.0,
        w_ce: float = 1.0,
        w_sub: float = 0.5,
        w_kl: float = 1.0,
        w_coord: float = 0.5,
        w_cons: float = 0.25,
        coord_beta: float = 0.02,
    ) -> None:
        super().__init__()
        if sigma_bins <= 0.0:
            raise ValueError(f"sigma_bins must be positive, got {sigma_bins!r}")
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.n_bins_x = int(n_bins_x)
        self.n_bins_y = int(n_bins_y)
        self.sigma_bins = float(sigma_bins)
        self.w_ce = float(w_ce)
        self.w_sub = float(w_sub)
        self.w_kl = float(w_kl)
        self.w_coord = float(w_coord)
        self.w_cons = float(w_cons)
        self.coord_beta = float(coord_beta)
        self.register_buffer(
            "_patch_centers",
            patch_centers_norm1000(self.grid_h, self.grid_w),
            persistent=False,
        )

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        patch_mask: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the combined loss.

        ``pred``: output dict of :meth:`SimCCPtrHybridHead.forward`.
        ``targets``: dict with ``pointer_idx [B]`` (long, flat ``gy*gw+gx``) and
        ``target_xy_norm1000 [B, 2]`` (float, the GT point). Targets are used only
        here, never inside the head (zero GT peeking).
        """
        ptr_logits = _stable_float(pred["ptr_logits"])  # [B, P]
        simcc_x = _stable_float(pred["simcc_x"])  # [B, Nx]
        simcc_y = _stable_float(pred["simcc_y"])  # [B, Ny]
        sub_xy = _stable_float(pred["sub_xy"])  # [B, 2]
        ptr_idx = targets["pointer_idx"].long()  # [B]
        tgt_xy = _stable_float(targets["target_xy_norm1000"]).clamp(0.0, NORM1000)  # [B, 2]
        b = int(ptr_logits.shape[0])
        dev = ptr_logits.device
        dt = ptr_logits.dtype

        # --- 1. pointer CE (patch-mask safe) ---
        if patch_mask is not None:
            pm = patch_mask.to(device=dev, dtype=torch.bool)
            row_has_any = pm.any(dim=-1, keepdim=True)
            pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
            masked = ptr_logits.masked_fill(~pm_safe, float("-inf"))
            logp = F.log_softmax(masked, dim=-1)
            logp_safe = torch.where(pm, logp, torch.zeros_like(logp))
            gt_kept = pm.gather(dim=1, index=ptr_idx.unsqueeze(1)).squeeze(1)
            ce = -logp_safe.gather(dim=1, index=ptr_idx.unsqueeze(1)).squeeze(1)
            ce = torch.where(gt_kept, ce, torch.zeros_like(ce))
            probs = torch.where(pm, logp.exp(), torch.zeros_like(logp))
        else:
            logp = F.log_softmax(ptr_logits, dim=-1)
            ce = F.nll_loss(logp, ptr_idx, reduction="none")
            probs = logp.exp()
            gt_kept = torch.ones(b, device=dev, dtype=torch.bool)

        # --- 2. sub-patch L1 (GT within-patch offset derived from the GT point) ---
        gx = (ptr_idx % self.grid_w).to(dt)
        gy = (ptr_idx // self.grid_w).to(dt)
        sub_tgt = torch.stack(
            [
                (tgt_xy[:, 0] / NORM1000 * float(self.grid_w) - gx).clamp(0.0, 1.0),
                (tgt_xy[:, 1] / NORM1000 * float(self.grid_h) - gy).clamp(0.0, 1.0),
            ],
            dim=-1,
        )
        l_sub = F.l1_loss(sub_xy, sub_tgt, reduction="none").mean(dim=-1)
        l_sub = torch.where(gt_kept, l_sub, torch.zeros_like(l_sub))

        # --- 3. SimCC marginal KL against 1D Gaussian targets ---
        tgt_x = gaussian_1d_target_norm1000(tgt_xy[:, 0], self.n_bins_x, self.sigma_bins)
        tgt_y = gaussian_1d_target_norm1000(tgt_xy[:, 1], self.n_bins_y, self.sigma_bins)
        log_px = F.log_softmax(simcc_x, dim=-1)
        log_py = F.log_softmax(simcc_y, dim=-1)
        kl_x = F.kl_div(log_px, tgt_x.clamp_min(1e-8), reduction="none").sum(dim=-1)
        kl_y = F.kl_div(log_py, tgt_y.clamp_min(1e-8), reduction="none").sum(dim=-1)
        l_kl = 0.5 * (kl_x + kl_y)

        # --- 4. soft-argmax coordinate loss (global expectation, dense gradient) ---
        exp_x = soft_argmax_1d_norm1000(simcc_x, self.n_bins_x)
        exp_y = soft_argmax_1d_norm1000(simcc_y, self.n_bins_y)
        exp_xy = torch.stack([exp_x, exp_y], dim=-1)  # [B, 2]
        l_coord = F.smooth_l1_loss(
            exp_xy / NORM1000, tgt_xy / NORM1000, beta=self.coord_beta, reduction="none"
        ).mean(dim=-1)

        # --- 5. cross-fusion consistency: pointer center-of-mass vs SimCC expectation ---
        centers = self._patch_centers.to(device=dev, dtype=probs.dtype)  # [P, 2]
        exp_ptr = probs @ centers  # [B, 2]
        l_cons = F.smooth_l1_loss(
            exp_ptr / NORM1000, exp_xy / NORM1000, beta=self.coord_beta, reduction="none"
        ).mean(dim=-1)

        per_sample = (
            self.w_ce * ce
            + self.w_sub * l_sub
            + self.w_kl * l_kl
            + self.w_coord * l_coord
            + self.w_cons * l_cons
        )
        gt_kept_f = gt_kept.to(dtype=torch.float32)
        eff_w = (sample_weight.float() * gt_kept_f) if sample_weight is not None else gt_kept_f
        denom = eff_w.sum().clamp_min(1.0)

        def _wmean(x: torch.Tensor) -> torch.Tensor:
            return (x * eff_w).sum() / denom

        total = _wmean(per_sample)
        metrics = {
            "total": total,
            "ptr_ce": _wmean(ce),
            "sub_l1": _wmean(l_sub),
            "simcc_kl": _wmean(l_kl),
            "coord_smooth_l1": _wmean(l_coord),
            "consistency": _wmean(l_cons),
            "per_sample_raw": per_sample.detach(),
        }
        return total, metrics


if __name__ == "__main__":
    # Minimal smoke check: param breakdown for the real Stage-A config.
    head = SimCCPtrHybridHead(d_model=2048)
    counts = head.count_parameters()
    print("SimCCPtrHybridHead (d_model=2048, grid=24x42, bins=1000x1000)")
    for k, v in counts.items():
        print(f"  {k:>18s}: {v:,}")
