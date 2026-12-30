#!/usr/bin/env python3
"""Integration patch: wire v12_14 SubPatchOffsetHead into train_executioner.py.

This file is a REVIEWABLE PATCH — it does NOT modify train_executioner.py.
It shows exactly what lines to add/change, organized as numbered sections
matching locations in training/train_executioner.py (line numbers refer to
the current file as of 2026-12-23, total 2037 lines) and
training/optim_and_losses.py (total 1258 lines).

Target files:
  - training/train_executioner.py  (head replacement + forward path)
  - training/optim_and_losses.py   (gated loss wiring)
Source module: training/v12_lab/v12_14_head_subpatch_offset/subpatch_offset_head.py

Motivation (ScreenSpot-Pro forensics, n=1,581):
  * r1_patch = 30.23% vs s1_ptr = 14.10% — a +16.13pp intra-patch gap
  * Conditional on correct #1 patch (478 samples), pointer still misses 53.35%
    because the point falls back to patch center instead of regressing where
    inside the patch the target lives
  * SubPatchOffsetHead regresses a bounded (dx, dy) in [-0.5, 0.5]^2 patch
    units via 0.5*tanh(raw/0.5), zero-init fc2 → exact center parity at init
  * +533K params (0.028% of 1.88B backbone) at d_model=2048, hidden_dim=128

Design decisions:
  * Gated behind `use_subpatch_offset=False` (default off, bit-identical legacy)
  * Output converted: sub_xy = offset + 0.5 (maintains [0,1] convention used
    by decode_pointer_coords_norm1000 and all loss functions downstream)
  * Zero-init fc2 → offset=(0,0) → sub_xy=(0.5,0.5) = patch center at init
    (warm-start parity with center-fallback baseline)
  * Gated loss optional via `subpatch_gate_mode` ("none"=legacy L1, "soft"=
    soft p_gt gate, "hard"=argmax hit gate, "topk"=top-k hit gate)
  * Optional uncertainty head via `subpatch_offset_uncertainty=True`
    (+258 params, Gaussian NLL loss, sigma as cascade trigger)

Apply order:
  1. Section A: add import to train_executioner.py (after line 51)
  2. Section B: add config fields to ExecutionerConfig (after line 185)
  3. Section C: head replacement in PointerAttentionHead.__init__ (lines ~249-252)
  4. Section D: forward path in PointerAttentionHead.forward_rich (line ~298)
  5. Section E: forward path in InnerZoomPointerHead.forward_rich_with_mid (line ~470)
  6. Section F: gated loss in optim_and_losses.py HardFocusGroundingLoss (line ~738)
  7. Section G: gated loss in optim_and_losses.py compute_stage_a_grounding_loss (line ~871)
"""

from __future__ import annotations

# ===========================================================================
# SECTION A — import (add to train_executioner.py after line 51)
# ===========================================================================
# Location: training/train_executioner.py, after the existing imports (~line 51)
#
# Add:

SECTION_A_IMPORT = '''
# --- v12_14 sub-patch offset head integration (cat5, 2026-12-23) ---
import sys as _v12_14_sys
from pathlib import Path as _V12_14Path
_V12_14_LAB = _V12_14Path(__file__).resolve().parent / "v12_lab" / "v12_14_head_subpatch_offset"
if str(_V12_14_LAB) not in _v12_14_sys.path:
    _v12_14_sys.path.insert(0, str(_V12_14_LAB))
from subpatch_offset_head import (
    SubPatchOffsetHead,
    make_hit_gate,
    gated_smooth_l1,
    gated_gaussian_nll,
    point_to_offset,
    offset_to_point,
)
'''

# ===========================================================================
# SECTION B — config fields (add to ExecutionerConfig after line 185)
# ===========================================================================
# Location: training/train_executioner.py, ExecutionerConfig dataclass
# Add after the `approx_model_params` line (~line 185):

SECTION_B_CONFIG = '''
    # v12_14 sub-patch offset head (cat5, 2026-12-23)
    # Replaces subpatch_mlp sigmoid with bounded tanh offset regression.
    # Default OFF — enable via use_subpatch_offset=1 in the config.
    use_subpatch_offset: int = 0  # 1=SubPatchOffsetHead, 0=legacy subpatch_mlp
    subpatch_offset_hidden: int = 128  # bottleneck dim (128 -> ~533K params at D=2048)
    subpatch_offset_uncertainty: int = 0  # 1=add log_sigma head for Gaussian NLL
    subpatch_gate_mode: str = "none"  # none|soft|hard|topk — gates subpatch loss on patch hit
    subpatch_gate_topk: int = 3  # k for topk gate mode
'''

# ===========================================================================
# SECTION C — head replacement in PointerAttentionHead.__init__
# ===========================================================================
# Location: training/train_executioner.py, PointerAttentionHead.__init__
# REPLACE lines ~249-252:
#     self.subpatch_mlp = nn.Sequential(
#         nn.Linear(d_model * 2, subpatch_hidden),
#         nn.SiLU(),
#         nn.Linear(subpatch_hidden, 2),
#     )
#
# WITH:

SECTION_C_HEAD_INIT = '''
        # --- v12_14 sub-patch offset head (cat5, 2026-12-23) ---
        self.use_subpatch_offset = bool(int(getattr(cfg, "use_subpatch_offset", 0)) > 0) if hasattr(cfg, "use_subpatch_offset") else False
        if self.use_subpatch_offset:
            self.subpatch_offset_head = SubPatchOffsetHead(
                d_model=d_model,
                hidden_dim=int(getattr(cfg, "subpatch_offset_hidden", 128)),
                predict_uncertainty=bool(int(getattr(cfg, "subpatch_offset_uncertainty", 0)) > 0),
            )
            self.subpatch_mlp = None  # legacy head disabled
        else:
            self.subpatch_offset_head = None
            self.subpatch_mlp = nn.Sequential(
                nn.Linear(d_model * 2, subpatch_hidden),
                nn.SiLU(),
                nn.Linear(subpatch_hidden, 2),
            )
'''

# ===========================================================================
# SECTION D — forward path in PointerAttentionHead.forward_rich
# ===========================================================================
# Location: training/train_executioner.py, PointerAttentionHead.forward_rich
# REPLACE line ~298:
#     sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))  # [B, 2]
#
# WITH:

SECTION_D_FORWARD = '''
        # --- v12_14 sub-patch offset head (cat5, 2026-12-23) ---
        if self.use_subpatch_offset and self.subpatch_offset_head is not None:
            _out = self.subpatch_offset_head(act_hidden, attended)
            # Convert offset [-0.5, 0.5] -> sub_xy [0, 1] for downstream compat
            sub_xy = (_out.offset + 0.5).clamp(0.0, 1.0)  # [B, 2]
            # Store raw offset and log_sigma for gated loss / uncertainty
            self._last_subpatch_offset = _out.offset
            self._last_subpatch_log_sigma = _out.log_sigma
        else:
            sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))  # [B, 2]
'''

# ===========================================================================
# SECTION E — forward path in InnerZoomPointerHead.forward_rich_with_mid
# ===========================================================================
# Location: training/train_executioner.py, InnerZoomPointerHead.forward_rich_with_mid
# REPLACE line ~470:
#     sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))
#
# WITH:

SECTION_E_FORWARD = '''
        # --- v12_14 sub-patch offset head (cat5, 2026-12-23) ---
        if self.use_subpatch_offset and self.subpatch_offset_head is not None:
            _out = self.subpatch_offset_head(act_eff, attended)
            sub_xy = (_out.offset + 0.5).clamp(0.0, 1.0)  # [B, 2]
            self._last_subpatch_offset = _out.offset
            self._last_subpatch_log_sigma = _out.log_sigma
        else:
            sub_xy = torch.sigmoid(self.subpatch_mlp(sub_in))
'''

# ===========================================================================
# SECTION F — gated loss in optim_and_losses.py HardFocusGroundingLoss
# ===========================================================================
# Location: training/optim_and_losses.py, HardFocusGroundingLoss.forward
# REPLACE line ~738:
#     per_sub = F.l1_loss(sub_xy, sub_tgt, reduction="none").mean(dim=-1)
#
# WITH (adds optional gated loss when subpatch_gate_mode != "none"):

SECTION_F_GATED_LOSS = '''
        # --- v12_14 gated subpatch loss (cat5, 2026-12-23) ---
        _gate_mode = getattr(self, "subpatch_gate_mode", "none")
        if _gate_mode != "none" and hasattr(self, "subpatch_gate_topk"):
            _gate = make_hit_gate(
                logits, ptr_idx,
                mode=_gate_mode,
                topk=getattr(self, "subpatch_gate_topk", 3),
            ).detach()  # [B]
            # Convert sub_xy [0,1] back to offset [-0.5, 0.5] for the gated loss
            _pred_offset = sub_xy - 0.5
            _tgt_offset = sub_tgt - 0.5
            _, per_sub = gated_smooth_l1(_pred_offset, _tgt_offset, _gate, beta=0.1)
            per_sub = per_sub.expand(sub_xy.shape[0])  # broadcast scalar to [B]
        else:
            per_sub = F.l1_loss(sub_xy, sub_tgt, reduction="none").mean(dim=-1)
'''

# ===========================================================================
# SECTION G — gated loss in optim_and_losses.py compute_stage_a_grounding_loss
# ===========================================================================
# Location: training/optim_and_losses.py, compute_stage_a_grounding_loss
# REPLACE line ~871:
#     per_sub = F.l1_loss(sub_xy, sub_tgt, reduction="none").mean(dim=-1)
#
# WITH:

SECTION_G_GATED_LOSS = '''
    # --- v12_14 gated subpatch loss (cat5, 2026-12-23) ---
    _gate_mode = targets.get("subpatch_gate_mode", "none")
    if _gate_mode != "none":
        _gate = make_hit_gate(
            logits, ptr_idx,
            mode=_gate_mode,
            topk=int(targets.get("subpatch_gate_topk", 3)),
        ).detach()  # [B]
        _pred_offset = sub_xy - 0.5
        _tgt_offset = sub_tgt - 0.5
        _, per_sub_scalar = gated_smooth_l1(_pred_offset, _tgt_offset, _gate, beta=0.1)
        per_sub = per_sub_scalar.expand(sub_xy.shape[0])
    else:
        per_sub = F.l1_loss(sub_xy, sub_tgt, reduction="none").mean(dim=-1)
'''

# ===========================================================================
# SECTION H — HardFocusGroundingLoss.__init__ config plumbing
# ===========================================================================
# Location: training/optim_and_losses.py, HardFocusGroundingLoss.__init__
# Add after the `self.subpatch_weight = float(subpatch_weight)` line (~line 572):

SECTION_H_LOSS_INIT = '''
        # v12_14 gated subpatch loss config (cat5, 2026-12-23)
        self.subpatch_gate_mode = str(getattr(kwargs, "subpatch_gate_mode", "none")) if hasattr(kwargs, "subpatch_gate_mode") else "none"
        self.subpatch_gate_topk = int(getattr(kwargs, "subpatch_gate_topk", 3)) if hasattr(kwargs, "subpatch_gate_topk") else 3
'''

# ===========================================================================
# Summary of changes
# ===========================================================================

PATCH_SUMMARY = """
Patch summary — v12_14 SubPatchOffsetHead integration
======================================================

Files modified: train_executioner.py, optim_and_losses.py
All changes gated behind `use_subpatch_offset=0` (default off, bit-identical legacy).

Sections:
  A. Import          (train_executioner.py, after line 51)  — path-relative import
  B. Config fields   (train_executioner.py, after line 185) — use_subpatch_offset,
                                                              subpatch_offset_hidden,
                                                              subpatch_offset_uncertainty,
                                                              subpatch_gate_mode,
                                                              subpatch_gate_topk
  C. Head init       (train_executioner.py, replace ~249-252) — conditional
                                                              SubPatchOffsetHead vs subpatch_mlp
  D. Forward (base)  (train_executioner.py, replace ~298)    — conditional forward,
                                                              offset+0.5 -> sub_xy
  E. Forward (IZ)    (train_executioner.py, replace ~470)    — same for InnerZoom head
  F. Gated loss      (optim_and_losses.py, replace ~738)     — HardFocusGroundingLoss
  G. Gated loss      (optim_and_losses.py, replace ~871)     — compute_stage_a_grounding_loss
  H. Loss init       (optim_and_losses.py, after ~572)       — config plumbing

Key design: output conversion offset [-0.5,0.5] -> sub_xy = offset + 0.5 [0,1]
maintains full backward compatibility with decode_pointer_coords_norm1000 and
all existing loss functions. Zero-init fc2 -> sub_xy=(0.5,0.5) at init (center
parity for warm-start).

Behavior when enabled (use_subpatch_offset=1):
  * SubPatchOffsetHead replaces subpatch_mlp: LayerNorm + Linear + SiLU +
    zero-init Linear, output 0.5*tanh(raw/0.5) in [-0.5, 0.5]
  * Converted to sub_xy in [0, 1] for downstream compat
  * Optional uncertainty head (subpatch_offset_uncertainty=1): +258 params,
    log_sigma for Gaussian NLL
  * Optional gated loss (subpatch_gate_mode=soft|hard|topk): gates subpatch
    loss on GT patch hit, preventing gradient pollution from wrong patches

Behavior when disabled (use_subpatch_offset=0, default):
  * Bit-identical to pre-patch code — legacy subpatch_mlp + sigmoid

Expected effect (from v12_14 forensics):
  * Targets the 16.13pp intra-patch gap (r1_patch=30.23% vs s1_ptr=14.10%)
  * 46.65% conditional hit given correct patch — closing half the 53.35%
    conditional miss ≈ +8pp overall
  * +533K params (0.028% of backbone) at D=2048, hidden_dim=128
"""


if __name__ == "__main__":
    print(PATCH_SUMMARY)
    print("\n=== SECTION A: import ===")
    print(SECTION_A_IMPORT)
    print("=== SECTION B: config fields ===")
    print(SECTION_B_CONFIG)
    print("=== SECTION C: head init (REPLACE) ===")
    print(SECTION_C_HEAD_INIT)
    print("=== SECTION D: forward base (REPLACE) ===")
    print(SECTION_D_FORWARD)
    print("=== SECTION E: forward InnerZoom (REPLACE) ===")
    print(SECTION_E_FORWARD)
    print("=== SECTION F: gated loss HardFocus (REPLACE) ===")
    print(SECTION_F_GATED_LOSS)
    print("=== SECTION G: gated loss stage_a (REPLACE) ===")
    print(SECTION_G_GATED_LOSS)
    print("=== SECTION H: loss init plumbing ===")
    print(SECTION_H_LOSS_INIT)
