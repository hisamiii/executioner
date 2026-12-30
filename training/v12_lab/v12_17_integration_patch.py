#!/usr/bin/env python3
"""Integration patch: wire v12_17 TinyIconRewardShaper into stage_a_grpo.py.

This file is a REVIEWABLE PATCH — it does NOT modify stage_a_grpo.py.
It shows exactly what lines to add/change, organized as numbered sections
matching locations in training/stage_a_grpo.py (line numbers refer to the
current file as of 2026-12-23, total 1391 lines).

Target file: training/stage_a_grpo.py
Source module: training/v12_lab/v12_17_grpo_tiny_iou_dist/tiny_iou_reward.py

Motivation (ScreenSpot-Pro forensics, n=1,581):
  * 55.7% of targets are tiny icons (min side < 25px), hit rate 12.27%
  * ~88% of tiny-icon GRPO groups are all-miss -> binary reward std = 0
    -> advantage = 0 -> zero gradient (hard-zero collapse)
  * Legacy dense term 0.25*exp(-d/25px) decays to 0.009 at median tiny
    miss distance (83px) and ~3e-5 at mean (227px) — numerically irrelevant
  * TinyIconRewardShaper provides scale-invariant continuous shaping with
    an always-on lifeline term guaranteeing non-zero group variance

Design decisions (from v12_17 NOTES.md section 4):
  * Gated behind `use_tiny_iou_shaper: bool = False` (default off, safe)
  * Global application (not tiny-gated) — scale invariance verified
    (SNR ratio 1.003 across 20x scale); optional tiny-gate blend available
    via `tiny_iou_gate_to_tiny: bool = False`
  * Stage-2/3 path only (stage-1 has its own cap-based reward structure)
  * Advantage computation unchanged — the lifeline term makes zero-variance
    group masking rarely trigger
  * Reward scale shifts (max ~1.49 vs 1.25 legacy) — absorbed by group-
    relative normalization; warm-start is fine

Apply order:
  1. Section A: add import (after line 46, with other imports)
  2. Section B: add config fields to StageAGrpoConfig (after line 86)
  3. Section C: add kwargs to compute_grpo_rewards signature (after line 628)
  4. Section D: wire shaper into stage-2/3 reward block (replace lines 702-714)
  5. Section E: pass flag at call site (after line 1141)
"""

from __future__ import annotations

# ===========================================================================
# SECTION A — import (add after line 46, after the train_executioner import)
# ===========================================================================
# Location: training/stage_a_grpo.py, after line 46:
#     from train_executioner import STRICT_MFU_FLOOR, enforce_mfu_gate
#
# Add:
#
# from v12_lab.v12_17_grpo_tiny_iou_dist.tiny_iou_reward import (
#     TinyIconRewardShaper,
#     TinyRewardConfig,
# )
#
# NOTE: if the v12_lab directory is not on the Python path at training time,
# use a path-relative import instead:
#     import sys
#     from pathlib import Path
#     _V12_LAB = Path(__file__).resolve().parent / "v12_lab" / "v12_17_grpo_tiny_iou_dist"
#     if str(_V12_LAB) not in sys.path:
#         sys.path.insert(0, str(_V12_LAB))
#     from tiny_iou_reward import TinyIconRewardShaper, TinyRewardConfig

SECTION_A_IMPORT = '''
# --- v12_17 tiny-iou reward shaper integration (cat5, 2026-12-23) ---
from v12_lab.v12_17_grpo_tiny_iou_dist.tiny_iou_reward import (
    TinyIconRewardShaper,
    TinyRewardConfig,
)
'''

# ===========================================================================
# SECTION B — config fields (add to StageAGrpoConfig after line 86)
# ===========================================================================
# Location: training/stage_a_grpo.py, StageAGrpoConfig dataclass (~line 49-96)
# Add after the `tiny_icon_mult: float = 3.0` line (~line 86):

SECTION_B_CONFIG = '''
    # v12_17 tiny-icon IoU reward shaper (cat5, 2026-12-23)
    # Replaces stage-2/3 r_hit + r_dist with scale-invariant continuous shaping.
    # Default OFF — enable via use_tiny_iou_shaper=True in the GRPO config.
    use_tiny_iou_shaper: bool = False
    tiny_iou_gate_to_tiny: bool = False  # if True, blend: R = R_legacy*(1-tiny) + R_shaper*tiny
    tiny_iou_config: TinyRewardConfig | None = None  # None = use shaper defaults
'''

# ===========================================================================
# SECTION C — compute_grpo_rewards signature (add kwargs after line 628)
# ===========================================================================
# Location: training/stage_a_grpo.py, compute_grpo_rewards signature (~line 615-629)
# Add after the `gui_g2_min_sigma_norm_s2: float = 15.0,` parameter line (~line 628):

SECTION_C_SIGNATURE = '''
    use_tiny_iou_shaper: bool = False,
    tiny_iou_gate_to_tiny: bool = False,
    tiny_iou_config: TinyRewardConfig | None = None,
'''

# ===========================================================================
# SECTION D — stage-2/3 reward block (REPLACE lines 702-714)
# ===========================================================================
# Location: training/stage_a_grpo.py, compute_grpo_rewards, stage-2/3 path
# (the `r_hit = r_hit_raw` block after the `if is_s1:` early-return)
#
# REPLACE the existing block (lines 702-714):
#     r_hit = r_hit_raw
#     if use_gui_g2_reward:
#         hb = float(min(max(gui_g2_hit_bonus, 0.0), 1.0))
#         reward = hb * r_hit + (1.0 - hb) * r_gauss + r_dist
#     else:
#         reward = r_hit + r_dist
#     return {
#         "reward": reward,
#         "r_hit": r_hit,
#         "r_dist": r_dist,
#         "r_gauss": r_gauss,
#         "d_box_px": d_box_px,
#     }
#
# WITH:

SECTION_D_REWARD_BLOCK = '''
    r_hit = r_hit_raw
    if use_gui_g2_reward:
        hb = float(min(max(gui_g2_hit_bonus, 0.0), 1.0))
        reward = hb * r_hit + (1.0 - hb) * r_gauss + r_dist
    else:
        reward = r_hit + r_dist

    # --- v12_17 tiny-iou reward shaper (cat5, 2026-12-23) ---
    # When enabled, replace the stage-2/3 reward with scale-invariant
    # continuous shaping. The always-on lifeline term guarantees non-zero
    # group variance on all-miss groups (hard-zero-collapse protection).
    r_tiny_shaper: torch.Tensor | None = None
    if use_tiny_iou_shaper:
        _shaper = TinyIconRewardShaper(config=tiny_iou_config)
        _shaped = _shaper.reward(
            pred_xy=coords_norm1000,
            gt_box=target_bbox_norm1000,
            orig_wh=orig_wh,
        )
        r_tiny_shaper = _shaped["reward"]
        if tiny_iou_gate_to_tiny and orig_wh is not None:
            # Blend: legacy for large boxes, shaper for tiny icons only.
            _is_tiny = _shaped["is_tiny"].float()  # [B] or [B, 1]
            while _is_tiny.dim() < reward.dim():
                _is_tiny = _is_tiny.unsqueeze(-1)
            reward = reward * (1.0 - _is_tiny) + r_tiny_shaper * _is_tiny
        else:
            # Global application (safe: scale invariance verified, SNR 1.003).
            reward = r_tiny_shaper

    return {
        "reward": reward,
        "r_hit": r_hit,
        "r_dist": r_dist,
        "r_gauss": r_gauss,
        "d_box_px": d_box_px,
        "r_tiny_shaper": r_tiny_shaper,
    }
'''

# ===========================================================================
# SECTION E — call site (add kwargs after line 1141)
# ===========================================================================
# Location: training/stage_a_grpo.py, the main training-loop call to
# compute_grpo_rewards (~line 1131-1142)
# Add after the `gui_g2_min_sigma_norm_s2=gcfg.gui_g2_min_sigma_norm_s2,` line (~line 1141):

SECTION_E_CALLSITE = '''
            use_tiny_iou_shaper=gcfg.use_tiny_iou_shaper,
            tiny_iou_gate_to_tiny=gcfg.tiny_iou_gate_to_tiny,
            tiny_iou_config=gcfg.tiny_iou_config,
'''

# ===========================================================================
# Summary of changes
# ===========================================================================

PATCH_SUMMARY = """
Patch summary — v12_17 TinyIconRewardShaper integration into stage_a_grpo.py
=============================================================================

5 sections, all gated behind `use_tiny_iou_shaper=False` (default off):

  A. Import          (after line 46)   — import TinyIconRewardShaper, TinyRewardConfig
  B. Config fields   (after line 86)   — use_tiny_iou_shaper, tiny_iou_gate_to_tiny, tiny_iou_config
  C. Fn signature    (after line 628)  — 3 new kwargs on compute_grpo_rewards
  D. Reward block    (replace 702-714) — wire shaper into stage-2/3 reward path
  E. Call site       (after line 1141) — pass config flags through from gcfg

Behavior when enabled (use_tiny_iou_shaper=True):
  * Stage-2/3 reward becomes the TinyIconRewardShaper total (scale-invariant
    continuous shaping: smooth inside bonus + Gaussian kernel + normalized-L2
    + point-DIoU + always-on lifeline)
  * Stage-1 path (is_s1) is unchanged — it has its own cap-based structure
  * Advantage computation in compute_grpo_loss is unchanged
  * With tiny_iou_gate_to_tiny=True, blends legacy/shaper by is_tiny mask
  * Return dict gains an "r_tiny_shaper" key (None when disabled)

Expected effect (from v12_17 forensics):
  * Converts ~88% all-miss tiny-icon groups from zero-signal to dense,
    center-directed signal (100% toward-center gradient consistency vs 50%
    legacy, 0% binary)
  * Gradient at real mean miss distance is ~105x stronger than legacy
  * Primary eval targets: tiny_lt500 s1_ptr (v10 baseline 4.86%) and
    ScreenSpot-Pro tiny <25px (12.27%)

Caveats (from v12_17 NOTES.md):
  * Reward scale changes (max ~1.49 vs 1.25 legacy) — absorbed by group-
    relative normalization, but advantage magnitudes shift slightly
  * The shaper prefers box centers — aligned with point-in-box eval metric
  * The 1.5-norm-unit Gaussian floor trades exact scale invariance for
    collapse protection (max deviation 0.038 across 20x scale)
"""


if __name__ == "__main__":
    print(PATCH_SUMMARY)
    print("\n=== SECTION A: import ===")
    print(SECTION_A_IMPORT)
    print("=== SECTION B: config fields ===")
    print(SECTION_B_CONFIG)
    print("=== SECTION C: function signature kwargs ===")
    print(SECTION_C_SIGNATURE)
    print("=== SECTION D: stage-2/3 reward block (REPLACE lines 702-714) ===")
    print(SECTION_D_REWARD_BLOCK)
    print("=== SECTION E: call site kwargs ===")
    print(SECTION_E_CALLSITE)
