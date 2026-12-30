"""Regression tests for the v12 cross-integration fixes F1-F5 (cat2, 2026-12-23).

Covers the fixes wired in branch fix/v12-cross-integration-f1-f5; see
v12_lab/V12_CROSS_INTEGRATION_REVIEW.md for the full findings.
CPU-only, fast, no data files required. Run from anywhere:
    python -m pytest training/tests/test_v12_cross_integration_f1f5.py -q
"""
import inspect
import pathlib
import sys

import pytest
import torch

_TRAINING = pathlib.Path(__file__).resolve().parents[1]
if str(_TRAINING) not in sys.path:
    sys.path.insert(0, str(_TRAINING))

import stage_a_grpo as grpo  # noqa: E402
import train_executioner as te  # noqa: E402


def _tiny_cfg(**overrides):
    base = dict(d_model=32, n_heads=4, n_kv_heads=2, n_layers=2, ffn_dim=64,
                vocab_size=100, num_patches_total=16)
    base.update(overrides)
    return te.ExecutionerConfig(**base)


def test_f4_new_heads_never_classified_muon() -> None:
    """F4: v12_14/v12_16 head params must route to head_adam/no_decay, never muon."""
    heads = te.ExecutionerActionHeads(_tiny_cfg(use_subpatch_offset=1, use_uncertainty_cal=1))
    seen = 0
    for name, p in heads.named_parameters():
        if "subpatch_offset_head" in name or "uncertainty_head" in name:
            seen += 1
            kind = te._classify_v2_param_kind("head_step1." + name, p)
            assert kind != "muon", f"{name} classified {kind}"
    assert seen > 0, "expected new-head params to exist"
    # legacy heads keep their routing
    leg = te._classify_v2_param_kind("head_step1.pointer.subpatch_mlp.0.weight",
                                     torch.nn.Parameter(torch.zeros(64, 32)))
    assert leg == "head_adam"


def test_f2_effective_beta_helper() -> None:
    """F2: effective beta is the raw config beta when dynamic KL is off, controller beta when on."""
    gcfg_off = grpo.StageAGrpoConfig(beta_kl=0.02)
    assert grpo._v12_18_effective_beta_kl(gcfg_off) == 0.02
    ctrl = grpo.DynamicKLController(target_kl=0.02, init_beta=0.1)
    grpo._v12_18_kl_controller = ctrl
    try:
        gcfg_on = grpo.StageAGrpoConfig(beta_kl=0.0, aepo_dynamic_kl=True)
        assert grpo._v12_18_effective_beta_kl(gcfg_on) == 0.1
    finally:
        grpo._v12_18_kl_controller = None


def test_f2_dynamic_kl_without_controller_fails_closed() -> None:
    """F2: aepo_dynamic_kl=True with no controller must raise, not silently fall back."""
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="no KL controller"):
        grpo.compute_grpo_loss(
            new_log_probs=torch.randn(2, 4), old_log_probs=torch.randn(2, 4),
            ref_log_probs=torch.randn(2, 4), rewards=torch.rand(2, 4),
            valid_mask=None, clip_eps=0.2, beta_kl=0.0,
            policy_logits=torch.randn(2, 8), policy_tau=1.4, use_aepo=True,
            use_aepo_adv_norm=True, aepo_dynamic_kl=True, aepo_kl_controller=None,
        )


def test_f2_controller_beta_path_with_zero_config_beta() -> None:
    """F2: controller present + config beta_kl=0 + ref provided must run (the old crash)."""
    torch.manual_seed(0)
    ctrl = grpo.DynamicKLController(target_kl=0.02, init_beta=0.1)
    loss, parts = grpo.compute_grpo_loss(
        new_log_probs=torch.randn(2, 4), old_log_probs=torch.randn(2, 4),
        ref_log_probs=torch.randn(2, 4), rewards=torch.rand(2, 4),
        valid_mask=None, clip_eps=0.2, beta_kl=0.0,
        policy_logits=torch.randn(2, 8), policy_tau=1.4, use_aepo=True,
        use_aepo_adv_norm=True, aepo_dynamic_kl=True, aepo_kl_controller=ctrl,
    )
    assert torch.isfinite(loss)
    assert float(parts["grpo_kl"]) >= 0.0


def test_f3_uncertainty_aux_loss_forward_and_fail_closed() -> None:
    """F3: aux loss produces finite output with unc_-prefixed parts; missing keys raise."""
    torch.manual_seed(0)
    heads = te.ExecutionerActionHeads(_tiny_cfg(use_uncertainty_cal=1))
    unc_head = heads.uncertainty_head
    assert unc_head is not None
    B, P = 3, 16
    pred = {
        "pointer_logits": torch.randn(B, P),
        "subpatch_xy": torch.rand(B, 2),
        "p_hit": torch.full((B,), 0.5),
        "p_hit_logit": torch.zeros(B),
        "log_expected_err": torch.full((B,), 4.6),
    }
    batch = {
        "pointer_idx": torch.randint(0, P, (B,)),
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 300.0, 300.0]] * B),
        "orig_wh": torch.tensor([[4000, 3000]] * B, dtype=torch.float32),
        "sample_weight": torch.ones(B),
    }
    loss, parts = te.compute_uncertainty_aux_loss(
        pred, batch, grid_hw=(4, 4), image_hw=(3000, 4000), unc_head=unc_head, weight=0.1
    )
    assert torch.isfinite(loss)
    assert any(k.startswith("unc_") for k in parts)
    with pytest.raises(ValueError):
        te.compute_uncertainty_aux_loss(
            {"pointer_logits": torch.randn(B, P)}, batch,
            grid_hw=(4, 4), image_hw=(3000, 4000), unc_head=unc_head, weight=0.1,
        )


def test_f1_f5_driver_wiring_present_in_source() -> None:
    """F1/F5: the live driver must construct configs with the v12 keys (regression guard)."""
    import stage_a.train_loop as tl

    src_run = inspect.getsource(tl._train_run)
    for key in ("grpo_use_tiny_iou_shaper", "grpo_use_aepo_adv_norm", "grpo_aepo_dynamic_kl",
                "_v12_18_init_kl_controller", "_kl_ctrl.update", "compute_uncertainty_aux_loss",
                "subpatch_gate_mode", "unc_total", "grpo_kl_beta"):
        assert key in src_run, f"train_loop._train_run missing wiring: {key}"
    src_bundle = inspect.getsource(tl._make_fresh_v2_bundle)
    for key in ("use_subpatch_offset", "use_uncertainty_cal", "uncertainty_loss_weight"):
        assert key in src_bundle, f"_make_fresh_v2_bundle missing wiring: {key}"


def test_followup_flags_off_parts_dict_unchanged() -> None:
    """Follow-up: flags-off parts dict keeps exactly the original 8 keys (bit-identical off-path)."""
    torch.manual_seed(0)
    _, parts = grpo.compute_grpo_loss(
        new_log_probs=torch.randn(2, 4), old_log_probs=torch.randn(2, 4),
        ref_log_probs=torch.randn(2, 4), rewards=torch.rand(2, 4),
        valid_mask=None, clip_eps=0.2, beta_kl=0.02,
        policy_logits=torch.randn(2, 8), policy_tau=1.4, use_aepo=True,
        use_aepo_adv_norm=False,
    )
    assert set(parts.keys()) == {
        "grpo_total", "grpo_pg", "grpo_kl", "grpo_aepo_ent",
        "grpo_entropy_norm", "grpo_clip_frac", "grpo_mean_reward", "grpo_active_frac",
    }


def test_followup_kl_beta_exposed_only_when_controller_active() -> None:
    """Follow-up: grpo_kl_beta appears in parts only when the dynamic controller is active."""
    torch.manual_seed(0)
    ctrl = grpo.DynamicKLController(target_kl=0.02, init_beta=0.1)
    _, parts = grpo.compute_grpo_loss(
        new_log_probs=torch.randn(2, 4), old_log_probs=torch.randn(2, 4),
        ref_log_probs=torch.randn(2, 4), rewards=torch.rand(2, 4),
        valid_mask=None, clip_eps=0.2, beta_kl=0.0,
        policy_logits=torch.randn(2, 8), policy_tau=1.4, use_aepo=True,
        use_aepo_adv_norm=True, aepo_dynamic_kl=True, aepo_kl_controller=ctrl,
    )
    assert "grpo_kl_beta" in parts
    assert abs(float(parts["grpo_kl_beta"]) - 0.1) < 1e-6  # float32 rounding


def test_flags_off_defaults_preserved() -> None:
    """Off-path defaults: new config fields default to disabled, matching pre-fix behavior."""
    cfg = _tiny_cfg()
    assert int(cfg.use_subpatch_offset) == 0
    assert int(cfg.use_uncertainty_cal) == 0
    assert cfg.subpatch_gate_mode == "none"
    assert float(cfg.uncertainty_loss_weight) == 0.1
    gcfg = grpo.StageAGrpoConfig()
    assert gcfg.use_tiny_iou_shaper is False
    assert gcfg.use_aepo_adv_norm is False
    assert gcfg.aepo_dynamic_kl is False
