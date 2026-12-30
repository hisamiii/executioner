#!/usr/bin/env python3
"""Integration patch: wire v12_18 AEPO advantage normalizer into stage_a_grpo.py.

This file is a REVIEWABLE PATCH — it does NOT modify stage_a_grpo.py.
It shows exactly what lines to add/change, organized as numbered sections
matching locations in training/stage_a_grpo.py (line numbers refer to the
current file as of 2026-12-23 AFTER the v12_17 patch was applied, total 1436 lines).

Target file: training/stage_a_grpo.py
Source module: training/v12_lab/v12_18_grpo_aepo_adv_norm/aepo_adv_norm.py

Revision 2 (2026-12-23) — addresses nekomata review findings:
  * FIX 1 (double neg-adv boost): new Section D2 gates the legacy AEPO
    entropy block's `adv` modification behind `not use_aepo_adv_norm`.
    When both flags are on, the boost is applied exactly once (by
    aepo_normalize_advantages in Section D). The entropy bonus loss is
    still computed by the legacy block.
  * FIX 2 (dynamic KL recompute): Section F restructured. The effective
    beta is computed BEFORE the KL block (new Section F1), and the KL
    block itself is gated on the effective beta (Section F2 replaces the
    original `if float(beta_kl) == 0.0:` gate). This ensures KL is
    computed whenever the controller wants a non-zero beta, even if the
    original beta_kl parameter is 0.

Motivation (ScreenSpot-Pro forensics + v12_18 experiments):
  * ~29% of binary-reward GRPO groups are degenerate (zero advantage by masking)
  * 19.3% of rows are low-entropy overconfident — Q1-quintile failure mode
    (42.09% s1_ptr at high confidence vs 2.84% at Q5)
  * Fixed beta_kl=0.02 is a guess — v10 forensics show GRPO gains plateauing
    (best_opt_236 of 352 steps), suggesting policy drift from frozen ref
  * Symmetric clip (eps=0.2 both directions) limits how fast bad actions
    can be unlearned

What this patch adds (all gated behind use_aepo_adv_norm=False, default off):
  1. aepo_normalize_advantages — scale-aware degenerate detection, exact
     re-centering, NaN/Inf sanitization, AEPO entropy-weighted neg-adv boost
  2. asymmetric_clip_surrogate — eps_pos=0.2 (A>=0), eps_neg=0.3 (A<0),
     optional entropy-widened eps_neg on low-entropy rows
  3. DynamicKLController — log-space multiplicative proportional controller
     adapting beta_kl toward target_kl=0.02 with deadband and [0, 0.5] bounds

Compatibility with existing use_aepo=True path:
  * The existing `use_aepo` flag controls the InfiGUI-G1 entropy bonus.
  * The new `use_aepo_adv_norm` flag controls the v12_18 hardened replacements.
  * When both are on: aepo_normalize_advantages handles the neg-adv boost
    (Section D), the legacy AEPO block's adv modification is SKIPPED
    (Section D2), but the entropy bonus loss is still computed.
  * When use_aepo_adv_norm=False, behavior is bit-identical to current code.

Apply order:
  1. Section A:  add import (after line 51, after v12_17 import block)
  2. Section H:  add module-level KL controller singleton (after line 53)
  3. Section B:  add config fields to StageAGrpoConfig (after line 99)
  4. Section C:  add kwargs to compute_grpo_loss signature (after line 855)
  5. Section D:  replace advantage normalization block (lines ~866-884)
  6. Section D2: gate legacy AEPO adv modification (lines ~905-907) [FIX 1]
  7. Section E:  replace symmetric clip block (lines ~909-920)
  8. Section F1: compute effective beta before KL block (after Section E) [FIX 2]
  9. Section F2: replace KL block gate + total computation (lines ~922-940) [FIX 2]
 10. Section G:  pass flags at call site (after line ~1253)
"""

from __future__ import annotations

# ===========================================================================
# SECTION A — import (add after line 51, after the v12_17 import block)
# ===========================================================================
# Location: training/stage_a_grpo.py, after line 51:
#     from tiny_iou_reward import TinyIconRewardShaper, TinyRewardConfig
#
# Add:

SECTION_A_IMPORT = '''
# --- v12_18 AEPO advantage normalizer integration (cat5, 2026-12-23) ---
_V12_18_LAB = _V12Path(__file__).resolve().parent / "v12_lab" / "v12_18_grpo_aepo_adv_norm"
if str(_V12_18_LAB) not in _v12_sys.path:
    _v12_sys.path.insert(0, str(_V12_18_LAB))
from aepo_adv_norm import (
    AEPOConfig,
    DynamicKLController,
    aepo_normalize_advantages,
    asymmetric_clip_surrogate,
)
'''

# ===========================================================================
# SECTION H — module-level KL controller singleton (add after line 53)
# ===========================================================================
# Location: training/stage_a_grpo.py, after the import blocks (~line 53),
# before `_LOG_SQRT_2PI`.
#
# The DynamicKLController is stateful and must live at module level so it
# persists across training steps. The training loop calls
# _v12_18_init_kl_controller(gcfg) once at startup and then
# _v12_18_kl_controller.update(observed_kl) after each optimization step.

SECTION_H_CONTROLLER_INIT = '''
# --- v12_18 dynamic KL controller instance (cat5, 2026-12-23) ---
# Module-level singleton; the training loop calls .update(observed_kl) after
# each optimization step when gcfg.aepo_dynamic_kl=True.
_v12_18_kl_controller: DynamicKLController | None = None


def _v12_18_init_kl_controller(gcfg: StageAGrpoConfig) -> DynamicKLController | None:
    """Initialize the dynamic KL controller from config (call once at training start)."""
    global _v12_18_kl_controller
    if gcfg.aepo_dynamic_kl:
        _v12_18_kl_controller = DynamicKLController(
            target_kl=gcfg.aepo_target_kl,
            init_beta=gcfg.beta_kl,
            min_beta=gcfg.aepo_kl_min_beta,
            max_beta=gcfg.aepo_kl_max_beta,
            lr=gcfg.aepo_kl_lr,
            deadband=gcfg.aepo_kl_deadband,
        )
    else:
        _v12_18_kl_controller = None
    return _v12_18_kl_controller
'''

# ===========================================================================
# SECTION B — config fields (add to StageAGrpoConfig after line 99)
# ===========================================================================
# Location: training/stage_a_grpo.py, StageAGrpoConfig dataclass
# Add after the v12_17 config fields (after line 99:
#     tiny_iou_config: TinyRewardConfig | None = None  # None = use shaper defaults
# ):

SECTION_B_CONFIG = '''
    # v12_18 AEPO advantage normalizer + asymmetric clip + dynamic KL (cat5, 2026-12-23)
    # Hardens the GRPO loss stack: scale-aware degenerate detection, exact
    # re-centering, asymmetric clip (wider eps_neg for faster unlearning of
    # bad actions), and a dynamic KL controller replacing fixed beta_kl.
    # Default OFF — enable via use_aepo_adv_norm=True in the GRPO config.
    use_aepo_adv_norm: bool = False
    aepo_eps_pos: float = 0.20       # clip range for A >= 0 (matches legacy clip_eps)
    aepo_eps_neg: float = 0.30       # clip range for A < 0 (wider -> faster unlearning)
    aepo_dynamic_kl: bool = False    # if True, use DynamicKLController instead of fixed beta_kl
    aepo_target_kl: float = 0.02     # dynamic KL controller target
    aepo_kl_min_beta: float = 0.0    # dynamic KL controller lower bound
    aepo_kl_max_beta: float = 0.5    # dynamic KL controller upper bound
    aepo_kl_lr: float = 0.5          # dynamic KL controller log-space gain
    aepo_kl_deadband: float = 0.25   # dynamic KL controller deadband (relative error)
    aepo_zero_var_tol: float = 1e-6  # scale-aware degenerate group tolerance
    aepo_config: AEPOConfig | None = None  # None = build from fields above
'''

# ===========================================================================
# SECTION C — compute_grpo_loss signature (add kwargs after line 855)
# ===========================================================================
# Location: training/stage_a_grpo.py, compute_grpo_loss signature (~line 841-856)
# Add after the `aepo_neg_adv_boost: float = 0.25,` parameter line (~line 855):

SECTION_C_SIGNATURE = '''
    use_aepo_adv_norm: bool = False,
    aepo_eps_pos: float = 0.20,
    aepo_eps_neg: float = 0.30,
    aepo_dynamic_kl: bool = False,
    aepo_target_kl: float = 0.02,
    aepo_kl_min_beta: float = 0.0,
    aepo_kl_max_beta: float = 0.5,
    aepo_kl_lr: float = 0.5,
    aepo_kl_deadband: float = 0.25,
    aepo_zero_var_tol: float = 1e-6,
    aepo_config: AEPOConfig | None = None,
    aepo_kl_controller: DynamicKLController | None = None,
'''

# ===========================================================================
# SECTION D — advantage normalization block (REPLACE lines ~866-884)
# ===========================================================================
# Location: training/stage_a_grpo.py, compute_grpo_loss, after the finite checks
# and before the AEPO entropy block.
#
# REPLACE the existing block (lines ~866-884):
#     rew_finite_row = torch.isfinite(rew).all(dim=-1)  # [B]
#     rew_safe = torch.where(torch.isfinite(rew), rew, torch.zeros_like(rew))
#     r_mean = rew_safe.mean(dim=-1, keepdim=True)
#     r_std = rew_safe.std(dim=-1, unbiased=False, keepdim=True)
#     non_zero_var = ((r_std.squeeze(-1) > 0.0) & rew_finite_row).to(torch.float32)  # [B]
#     if valid_mask is not None:
#         valid_bool = (valid_mask.float() > 0.0) & rew_finite_row
#         active_g = non_zero_var * valid_bool.to(torch.float32)
#     else:
#         valid_bool = rew_finite_row
#         active_g = non_zero_var
#
#     adv = ((rew_safe - r_mean) / (r_std + 1e-4)).detach()  # [B, G]
#
# WITH the following (which keeps the legacy path when use_aepo_adv_norm=False
# and uses the hardened normalizer when True):

SECTION_D_ADV_BLOCK = '''
    rew_finite_row = torch.isfinite(rew).all(dim=-1)  # [B]
    rew_safe = torch.where(torch.isfinite(rew), rew, torch.zeros_like(rew))

    # --- v12_18 AEPO advantage normalizer (cat5, 2026-12-23) ---
    _aepo_adv_info: dict[str, torch.Tensor] | None = None
    _aepo_cfg: AEPOConfig | None = None
    if use_aepo_adv_norm:
        # Build config from individual fields if not provided.
        _aepo_cfg = aepo_config or AEPOConfig(
            clip_eps_pos=float(aepo_eps_pos),
            clip_eps_neg=float(aepo_eps_neg),
            zero_var_tol=float(aepo_zero_var_tol),
            target_kl=float(aepo_target_kl),
            init_beta_kl=float(beta_kl),
            min_beta_kl=float(aepo_kl_min_beta),
            max_beta_kl=float(aepo_kl_max_beta),
            kl_lr=float(aepo_kl_lr),
            kl_deadband=float(aepo_kl_deadband),
            neg_adv_boost=float(aepo_neg_adv_boost) if use_aepo else 0.0,
            target_entropy_frac=float(aepo_target_entropy_frac),
            entropy_coef=float(aepo_entropy_coef),
            max_entropy_coef=float(aepo_max_entropy_coef),
        )
        # Compute policy entropy for AEPO weighting (if policy_logits available).
        _ent_norm_for_adv: torch.Tensor | None = None
        if use_aepo and policy_logits is not None:
            _t_pol = max(float(policy_tau), 1e-4)
            _log_p = F.log_softmax(policy_logits.float() / _t_pol, dim=-1)
            _p_pol = _log_p.exp()
            _ent_per = -(_p_pol * _log_p).sum(dim=-1)  # [B]
            _max_ent = math.log(max(int(policy_logits.shape[-1]), 2))
            _ent_norm_for_adv = (_ent_per / _max_ent).clamp(0.0, 1.0)  # [B]
        adv, _aepo_adv_info = aepo_normalize_advantages(
            rew_safe,
            valid_mask=valid_mask,
            adv_eps=_aepo_cfg.adv_eps,
            zero_var_tol=_aepo_cfg.zero_var_tol,
            entropy_norm=_ent_norm_for_adv,
            neg_adv_boost=_aepo_cfg.neg_adv_boost,
            sanitize=_aepo_cfg.sanitize_rewards,
        )
        active_g = _aepo_adv_info["active_mask"]  # [B] float
        valid_bool = (valid_mask.float() > 0.0) & rew_finite_row if valid_mask is not None else rew_finite_row
        r_mean = _aepo_adv_info["group_mean"].unsqueeze(-1)  # [B, 1]
        r_std = _aepo_adv_info["group_std"].unsqueeze(-1)    # [B, 1]
    else:
        # Legacy path (bit-identical to pre-patch behavior).
        r_mean = rew_safe.mean(dim=-1, keepdim=True)
        r_std = rew_safe.std(dim=-1, unbiased=False, keepdim=True)
        non_zero_var = ((r_std.squeeze(-1) > 0.0) & rew_finite_row).to(torch.float32)  # [B]
        if valid_mask is not None:
            valid_bool = (valid_mask.float() > 0.0) & rew_finite_row
            active_g = non_zero_var * valid_bool.to(torch.float32)
        else:
            valid_bool = rew_finite_row
            active_g = non_zero_var
        adv = ((rew_safe - r_mean) / (r_std + 1e-4)).detach()  # [B, G]
'''

# ===========================================================================
# SECTION D2 — gate legacy AEPO adv modification [FIX 1: double boost]
# ===========================================================================
# Location: training/stage_a_grpo.py, compute_grpo_loss, the legacy AEPO
# entropy block (~lines 885-907).
#
# The existing block ends with:
#     if float(aepo_neg_adv_boost) > 0.0:
#         neg_scale = 1.0 + float(aepo_neg_adv_boost) * (1.0 - ent_norm.detach()).unsqueeze(-1)
#         adv = torch.where(adv < 0.0, adv * neg_scale, adv)
#
# REPLACE those last 3 lines (~905-907) WITH:

SECTION_D2_GATE_LEGACY_ADV = '''
        # FIX 1 (cat5, 2026-12-23): when use_aepo_adv_norm=True, the neg-adv
        # boost was already applied by aepo_normalize_advantages in Section D.
        # Skip the legacy adv modification to avoid double-applying the boost.
        # The entropy bonus loss above is still computed normally.
        if float(aepo_neg_adv_boost) > 0.0 and not use_aepo_adv_norm:
            neg_scale = 1.0 + float(aepo_neg_adv_boost) * (1.0 - ent_norm.detach()).unsqueeze(-1)
            adv = torch.where(adv < 0.0, adv * neg_scale, adv)
'''

# ===========================================================================
# SECTION E — symmetric clip block (REPLACE lines ~909-920)
# ===========================================================================
# Location: training/stage_a_grpo.py, compute_grpo_loss, the surrogate computation
#
# REPLACE the existing block (lines ~909-920):
#     log_ratio_raw = new_lp - old_lp
#     log_ratio = log_ratio_raw + (log_ratio_raw.clamp(-10.0, 10.0) - log_ratio_raw).detach()
#     ratio = torch.exp(log_ratio)
#     surr1 = ratio * adv
#     surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
#     pg_loss_per = -torch.minimum(surr1, surr2)
#     clipped_per = ((ratio - 1.0).abs() > float(clip_eps)).to(torch.float32)
#
#     pg_denom = active_g.sum().clamp_min(1.0)
#     active_b = active_g > 0.0
#     pg_loss = torch.where(active_b, pg_loss_per.mean(dim=-1), torch.zeros_like(active_g)).sum() / pg_denom
#     clip_frac = torch.where(active_b, clipped_per.mean(dim=-1), torch.zeros_like(active_g)).sum() / pg_denom
#
# WITH:

SECTION_E_CLIP_BLOCK = '''
    # --- v12_18 asymmetric clip surrogate (cat5, 2026-12-23) ---
    if use_aepo_adv_norm and _aepo_cfg is not None:
        # Entropy-widened eps_neg on low-entropy rows (AEPO-style).
        if _aepo_cfg.entropy_weighted_clip and use_aepo and policy_logits is not None:
            _t_pol = max(float(policy_tau), 1e-4)
            _log_p = F.log_softmax(policy_logits.float() / _t_pol, dim=-1)
            _p_pol = _log_p.exp()
            _ent_per = -(_p_pol * _log_p).sum(dim=-1)
            _max_ent = math.log(max(int(policy_logits.shape[-1]), 2))
            _ent_norm = (_ent_per / _max_ent).clamp(0.0, 1.0).detach()  # [B]
            _eps_neg = (
                float(_aepo_cfg.clip_eps_neg)
                * (1.0 + float(_aepo_cfg.neg_adv_boost) * (1.0 - _ent_norm))
            ).unsqueeze(-1)  # [B, 1]
        else:
            _eps_neg = float(_aepo_cfg.clip_eps_neg)
        pg_loss, _aepo_clip_info = asymmetric_clip_surrogate(
            new_lp,
            old_lp,
            adv,
            eps_pos=float(_aepo_cfg.clip_eps_pos),
            eps_neg=_eps_neg,
            ratio_clamp=_aepo_cfg.ratio_clamp,
            row_mask=active_g,
        )
        clip_frac = _aepo_clip_info["clip_frac"]
    else:
        # Legacy symmetric clip path (bit-identical to pre-patch behavior).
        log_ratio_raw = new_lp - old_lp
        log_ratio = log_ratio_raw + (log_ratio_raw.clamp(-10.0, 10.0) - log_ratio_raw).detach()
        ratio = torch.exp(log_ratio)
        surr1 = ratio * adv
        surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
        pg_loss_per = -torch.minimum(surr1, surr2)
        clipped_per = ((ratio - 1.0).abs() > float(clip_eps)).to(torch.float32)

        pg_denom = active_g.sum().clamp_min(1.0)
        active_b = active_g > 0.0
        pg_loss = torch.where(active_b, pg_loss_per.mean(dim=-1), torch.zeros_like(active_g)).sum() / pg_denom
        clip_frac = torch.where(active_b, clipped_per.mean(dim=-1), torch.zeros_like(active_g)).sum() / pg_denom
'''

# ===========================================================================
# SECTION F1 — compute effective beta BEFORE the KL block [FIX 2]
# ===========================================================================
# Location: training/stage_a_grpo.py, compute_grpo_loss, immediately AFTER
# Section E (the clip block) and BEFORE the KL block (which starts with
# `if float(beta_kl) == 0.0:` at ~line 922).
#
# INSERT:

SECTION_F1_EFFECTIVE_BETA = '''
    # --- v12_18 dynamic KL controller: effective beta (cat5, 2026-12-23) ---
    # FIX 2: compute the effective beta BEFORE the KL block so the KL
    # computation gate below uses the controller's beta, not the raw
    # beta_kl parameter. This ensures KL is computed whenever the
    # controller wants a non-zero beta, even if beta_kl=0 was passed.
    _effective_beta_kl = float(beta_kl)
    if aepo_dynamic_kl and aepo_kl_controller is not None:
        _effective_beta_kl = aepo_kl_controller.beta
'''

# ===========================================================================
# SECTION F2 — replace KL block gate + total computation [FIX 2]
# ===========================================================================
# Location: training/stage_a_grpo.py, compute_grpo_loss, the KL block
# (~lines 922-940).
#
# REPLACE the existing block:
#     if float(beta_kl) == 0.0:
#         kl_loss = new_lp.new_zeros(())
#         total = pg_loss + aepo_ent_loss
#     else:
#         if ref_log_probs is None:
#             raise ValueError("ref_log_probs must be provided when beta_kl > 0.0")
#         ref_lp = ref_log_probs.detach().float()
#         if not torch.isfinite(ref_lp).all():
#             raise ValueError("compute_grpo_loss received non-finite ref_log_probs")
#         # Non-negative Schulman k3 KL estimator: KL(pi || pi_ref) >= 0, zero grad on ref_lp.
#         # Straight-through clamp bounds value while preserving corrective pull-back gradient beyond 10 nats.
#         log_diff_raw = ref_lp - new_lp
#         log_diff = log_diff_raw + (log_diff_raw.clamp(-10.0, 10.0) - log_diff_raw).detach()
#         kl_per = torch.exp(log_diff) - log_diff - 1.0
#         # Keep KL active on valid samples even when reward variance is 0, PG only on active_g.
#         valid_f = valid_bool.to(torch.float32)
#         kl_denom = valid_f.sum().clamp_min(1.0)
#         kl_loss = torch.where(valid_bool, kl_per.mean(dim=-1), torch.zeros_like(valid_f)).sum() / kl_denom
#         total = pg_loss + float(beta_kl) * kl_loss + aepo_ent_loss
#
# WITH (note: gated on _effective_beta_kl, not beta_kl):

SECTION_F2_KL_BLOCK = '''
    # FIX 2 (cat5, 2026-12-23): gate on _effective_beta_kl (computed in
    # Section F1 above), not the raw beta_kl parameter. When the dynamic
    # KL controller is active, _effective_beta_kl comes from the controller
    # and may be non-zero even when beta_kl=0 was passed.
    if _effective_beta_kl == 0.0:
        kl_loss = new_lp.new_zeros(())
        total = pg_loss + aepo_ent_loss
    else:
        if ref_log_probs is None:
            raise ValueError("ref_log_probs must be provided when beta_kl > 0.0")
        ref_lp = ref_log_probs.detach().float()
        if not torch.isfinite(ref_lp).all():
            raise ValueError("compute_grpo_loss received non-finite ref_log_probs")
        # Non-negative Schulman k3 KL estimator: KL(pi || pi_ref) >= 0, zero grad on ref_lp.
        # Straight-through clamp bounds value while preserving corrective pull-back gradient beyond 10 nats.
        log_diff_raw = ref_lp - new_lp
        log_diff = log_diff_raw + (log_diff_raw.clamp(-10.0, 10.0) - log_diff_raw).detach()
        kl_per = torch.exp(log_diff) - log_diff - 1.0
        # Keep KL active on valid samples even when reward variance is 0, PG only on active_g.
        valid_f = valid_bool.to(torch.float32)
        kl_denom = valid_f.sum().clamp_min(1.0)
        kl_loss = torch.where(valid_bool, kl_per.mean(dim=-1), torch.zeros_like(valid_f)).sum() / kl_denom
        total = pg_loss + _effective_beta_kl * kl_loss + aepo_ent_loss
'''

# ===========================================================================
# SECTION G — call site (add kwargs after line ~1253)
# ===========================================================================
# Location: training/stage_a_grpo.py, the training-loop call to
# compute_grpo_loss (~line 1240-1254)
# Add after the `aepo_neg_adv_boost=gcfg.aepo_neg_adv_boost,` line (~line 1253):

SECTION_G_CALLSITE = '''
        use_aepo_adv_norm=gcfg.use_aepo_adv_norm,
        aepo_eps_pos=gcfg.aepo_eps_pos,
        aepo_eps_neg=gcfg.aepo_eps_neg,
        aepo_dynamic_kl=gcfg.aepo_dynamic_kl,
        aepo_target_kl=gcfg.aepo_target_kl,
        aepo_kl_min_beta=gcfg.aepo_kl_min_beta,
        aepo_kl_max_beta=gcfg.aepo_kl_max_beta,
        aepo_kl_lr=gcfg.aepo_kl_lr,
        aepo_kl_deadband=gcfg.aepo_kl_deadband,
        aepo_zero_var_tol=gcfg.aepo_zero_var_tol,
        aepo_config=gcfg.aepo_config,
        aepo_kl_controller=_v12_18_kl_controller,
'''

# ===========================================================================
# Summary of changes
# ===========================================================================

PATCH_SUMMARY = """
Patch summary — v12_18 AEPO advantage normalizer integration into stage_a_grpo.py
====================================================================================
Revision 2 — addresses nekomata review findings (double boost + KL recompute)

10 sections, all gated behind `use_aepo_adv_norm=False` (default off):

  A.  Import          (after line 51)    — import AEPOConfig, DynamicKLController,
                                           aepo_normalize_advantages, asymmetric_clip_surrogate
  H.  Controller init (after line 53)    — module-level singleton + init function
  B.  Config fields   (after line 99)    — use_aepo_adv_norm, aepo_eps_pos, aepo_eps_neg,
                                           aepo_dynamic_kl, aepo_target_kl, aepo_kl_min_beta,
                                           aepo_kl_max_beta, aepo_kl_lr, aepo_kl_deadband,
                                           aepo_zero_var_tol, aepo_config
  C.  Fn signature    (after line 855)   — 12 new kwargs on compute_grpo_loss
  D.  Adv block       (replace ~866-884) — aepo_normalize_advantages when flag on,
                                           legacy path when off (bit-identical)
  D2. Legacy AEPO gate (replace ~905-907) [FIX 1] — skip legacy adv modification
                                           when use_aepo_adv_norm=True (prevents
                                           double neg-adv boost); entropy bonus
                                           loss still computed
  E.  Clip block      (replace ~909-920) — asymmetric_clip_surrogate when flag on,
                                           legacy symmetric clip when off (bit-identical)
  F1. Effective beta  (insert after E)   [FIX 2] — compute _effective_beta_kl from
                                           controller BEFORE the KL block
  F2. KL block        (replace ~922-940) [FIX 2] — gate on _effective_beta_kl
                                           instead of raw beta_kl; use it in total
  G.  Call site       (after line ~1253) — pass all config flags + controller from gcfg

FIX 1 — double neg-adv boost:
  When both use_aepo_adv_norm=True and use_aepo=True, the negative-advantage
  boost was being applied twice: once by aepo_normalize_advantages (Section D)
  and once by the legacy AEPO entropy block. Section D2 adds `and not
  use_aepo_adv_norm` to the legacy block's adv modification condition. The
  entropy bonus loss is unaffected (still computed by the legacy block).

FIX 2 — dynamic KL recompute:
  The original Section F computed _effective_beta_kl AFTER the KL block, but
  the KL block was gated behind `float(beta_kl) == 0.0` (the raw parameter).
  If beta_kl=0 but the controller wanted non-zero beta, KL was never computed.
  Sections F1+F2 restructure this: F1 computes _effective_beta_kl BEFORE the
  KL block, and F2 gates the KL computation and total loss on
  _effective_beta_kl instead of beta_kl.

Behavior when enabled (use_aepo_adv_norm=True):
  * Advantage normalization: scale-aware degenerate detection, exact
    re-centering, NaN/Inf sanitization, AEPO entropy-weighted neg-adv boost
    (applied exactly once, via Section D)
  * Clipping: asymmetric — eps_pos=0.20 for A>=0, eps_neg=0.30 for A<0,
    optional entropy-widened eps_neg on low-entropy rows
  * Dynamic KL (when aepo_dynamic_kl=True): beta adapted per-step toward
    target_kl=0.02 via log-space proportional controller

Behavior when disabled (use_aepo_adv_norm=False, default):
  * Bit-identical to pre-patch code — all legacy paths preserved

Stacking with v12_17:
  * v12_17 (tiny_iou_shaper) changes the REWARD computation
  * v12_18 (aepo_adv_norm) changes the ADVANTAGE/LOSS computation
  * They are fully orthogonal — both can be enabled simultaneously
"""


if __name__ == "__main__":
    print(PATCH_SUMMARY)
    print("\n=== SECTION A: import ===")
    print(SECTION_A_IMPORT)
    print("=== SECTION H: controller init ===")
    print(SECTION_H_CONTROLLER_INIT)
    print("=== SECTION B: config fields ===")
    print(SECTION_B_CONFIG)
    print("=== SECTION C: function signature kwargs ===")
    print(SECTION_C_SIGNATURE)
    print("=== SECTION D: advantage normalization block (REPLACE) ===")
    print(SECTION_D_ADV_BLOCK)
    print("=== SECTION D2: gate legacy AEPO adv modification [FIX 1] ===")
    print(SECTION_D2_GATE_LEGACY_ADV)
    print("=== SECTION E: asymmetric clip block (REPLACE) ===")
    print(SECTION_E_CLIP_BLOCK)
    print("=== SECTION F1: effective beta before KL block [FIX 2] ===")
    print(SECTION_F1_EFFECTIVE_BETA)
    print("=== SECTION F2: KL block gate + total [FIX 2] ===")
    print(SECTION_F2_KL_BLOCK)
    print("=== SECTION G: call site kwargs ===")
    print(SECTION_G_CALLSITE)
