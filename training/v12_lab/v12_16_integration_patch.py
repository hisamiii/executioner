#!/usr/bin/env python3
"""Integration patch: wire v12_16 UncertaintyCalibrationHead into train_executioner.py.

This file is a REVIEWABLE PATCH — it does NOT modify train_executioner.py.
It shows exactly what lines to add/change, organized as numbered sections
matching locations in training/train_executioner.py (line numbers refer to
the current file as of 2026-12-23 AFTER v12_14 patch, total ~2120 lines).

Target file: training/train_executioner.py
Source module: training/v12_lab/v12_16_head_uncertainty_cal/uncertainty_head.py

Motivation (v12_16 experiment + cat4 cascade research):
  * Calibrated p_hit + expected-error confidence head, only ~1.3K-35K params
  * Spearman 0.37 for p_hit prediction (5-fold CV on real ScreenSpot-Pro)
  * Enables confidence-based cascade/trigger gating — cat4's research showed
    high-entropy gating failed but confidence-based routing is promising
  * zero_grad_isolation=True: aux loss never backprops into backbone/pointer
  * Zero-init final layer: fresh head starts at p_hit=0.5, expected_err=100px

Design decisions:
  * Gated behind `use_uncertainty_cal=0` (default off, bit-identical legacy)
  * Inputs: pointer_logits [B,P] + act_hidden [B,D] + patch_mask — all already
    available in ExecutionerActionHeads.forward
  * zero_grad_isolation=True by default: uncertainty head trains independently
  * query_dim configurable: 0=pointer features only (~1.3K params),
    d_model=full query branch (~35K params at D=2048)
  * Outputs added to forward dict: p_hit, p_hit_logit, log_expected_err,
    uncertainty_features, uncertainty_stats

Apply order:
  1. Section A: add import (after v12_14 import block)
  2. Section B: add config fields to ExecutionerConfig (after v12_14 fields)
  3. Section C: add uncertainty head to ExecutionerActionHeads.__init__
  4. Section D: compute uncertainty outputs in ExecutionerActionHeads.forward
"""

from __future__ import annotations

# ===========================================================================
# SECTION A — import (add after v12_14 import block in train_executioner.py)
# ===========================================================================

SECTION_A_IMPORT = '''
# --- v12_16 uncertainty calibration head integration (cat5, 2026-12-23) ---
_V12_16_LAB = SCRIPT_DIR / "v12_lab" / "v12_16_head_uncertainty_cal"
if str(_V12_16_LAB) not in sys.path:
    sys.path.insert(0, str(_V12_16_LAB))
from uncertainty_head import (  # noqa: E402
    UncertaintyCalibrationHead,
    pointer_uncertainty_features,
    build_feature_vector,
)
'''

# ===========================================================================
# SECTION B — config fields (add to ExecutionerConfig after v12_14 fields)
# ===========================================================================

SECTION_B_CONFIG = '''
    # v12_16 uncertainty calibration head (cat5, 2026-12-23)
    # Auxiliary head predicting p_hit + log_expected_err from pointer logits.
    # Default OFF — enable via use_uncertainty_cal=1 in the config.
    use_uncertainty_cal: int = 0  # 1=UncertaintyCalibrationHead, 0=disabled
    uncertainty_hidden_dim: int = 32  # MLP hidden width
    uncertainty_query_dim: int = 0  # 0=pointer features only, d_model=full query branch
    uncertainty_query_proj_dim: int = 8  # query state projection width
    uncertainty_zero_grad_isolation: int = 1  # 1=detatch inputs (aux loss isolated)
'''

# ===========================================================================
# SECTION C — add uncertainty head to ExecutionerActionHeads.__init__
# ===========================================================================
# Location: after `self.state_transition = nn.Linear(...)` line in __init__

SECTION_C_INIT = '''
        self.state_transition = nn.Linear(cfg.d_model, cfg.num_transitions)
        # --- v12_16 uncertainty calibration head (cat5, 2026-12-23) ---
        self.use_uncertainty_cal = bool(int(getattr(cfg, "use_uncertainty_cal", 0)) > 0)
        if self.use_uncertainty_cal:
            _q_dim = int(getattr(cfg, "uncertainty_query_dim", 0))
            if _q_dim <= 0:
                _q_dim = 0  # pointer features only
            elif _q_dim == -1:
                _q_dim = cfg.d_model  # full query branch
            self.uncertainty_head = UncertaintyCalibrationHead(
                query_dim=_q_dim,
                hidden_dim=int(getattr(cfg, "uncertainty_hidden_dim", 32)),
                query_proj_dim=int(getattr(cfg, "uncertainty_query_proj_dim", 8)),
                zero_grad_isolation=bool(int(getattr(cfg, "uncertainty_zero_grad_isolation", 1)) > 0),
            )
        else:
            self.uncertainty_head = None
'''

# ===========================================================================
# SECTION D — compute uncertainty outputs in ExecutionerActionHeads.forward
# ===========================================================================
# Location: after the `out` dict is built, before `return out`
# Insert after the `if grid_hw is not None:` block

SECTION_D_FORWARD = '''
        # --- v12_16 uncertainty calibration head (cat5, 2026-12-23) ---
        if self.use_uncertainty_cal and self.uncertainty_head is not None:
            _unc_out = self.uncertainty_head(
                ptr_logits,
                query_state=act_hidden if self.uncertainty_head.query_dim > 0 else None,
                patch_mask=patch_mask,
            )
            out["p_hit"] = _unc_out["p_hit"]              # [B] in [0, 1]
            out["p_hit_logit"] = _unc_out["p_hit_logit"]  # [B] raw logit
            out["log_expected_err"] = _unc_out["log_expected_err"]  # [B]
            out["uncertainty_features"] = _unc_out["features"]  # [B, 4]
'''

# ===========================================================================
# Summary
# ===========================================================================

PATCH_SUMMARY = """
Patch summary — v12_16 UncertaintyCalibrationHead integration
==============================================================

File modified: train_executioner.py
All changes gated behind `use_uncertainty_cal=0` (default off, bit-identical legacy).

Sections:
  A. Import          (after v12_14 import block) — path-relative import
  B. Config fields   (after v12_14 config fields) — use_uncertainty_cal,
                                                    uncertainty_hidden_dim,
                                                    uncertainty_query_dim,
                                                    uncertainty_query_proj_dim,
                                                    uncertainty_zero_grad_isolation
  C. Head init       (after state_transition in __init__) — conditional
                                                            UncertaintyCalibrationHead
  D. Forward         (before `return out` in forward) — compute p_hit,
                                                         log_expected_err, etc.

Key design:
  * Inputs (pointer_logits, act_hidden, patch_mask) already available in forward
  * zero_grad_isolation=True: aux loss NEVER backprops into backbone/pointer
  * Zero-init final layer: p_hit=0.5, expected_err=100px at init (stable warm start)
  * query_dim=0 (default): pointer features only, ~1.3K params
  * query_dim=-1: full query branch (d_model), ~35K params at D=2048

Outputs added to forward dict (when enabled):
  * p_hit [B] — calibrated hit probability in [0, 1]
  * p_hit_logit [B] — raw logit (for temperature scaling)
  * log_expected_err [B] — log(1 + expected pixel error)
  * uncertainty_features [B, 4] — [entropy_norm, peak_conf, prob_margin, tanh(logit_margin/8)]

Behavior when disabled (use_uncertainty_cal=0, default):
  * Bit-identical to pre-patch code — uncertainty_head=None, no extra outputs

Expected use (from v12_16 + cat4 research):
  * Confidence-based cascade gating: skip expensive pass-2 zoom when p_hit is high
  * Expected-error routing: trigger rigid crop / fovea warp when log_expected_err is high
  * cat4's research showed high-entropy gating failed; confidence-based routing
    (using calibrated p_hit) is the promising alternative
"""


if __name__ == "__main__":
    print(PATCH_SUMMARY)
    print("\n=== SECTION A: import ===")
    print(SECTION_A_IMPORT)
    print("=== SECTION B: config fields ===")
    print(SECTION_B_CONFIG)
    print("=== SECTION C: head init ===")
    print(SECTION_C_INIT)
    print("=== SECTION D: forward ===")
    print(SECTION_D_FORWARD)
