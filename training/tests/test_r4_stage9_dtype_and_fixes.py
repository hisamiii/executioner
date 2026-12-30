"""Stage 9/10 strict CPU regression suite for R4-P0-1, R4-P1-1, R4-P2-1, and ALL-v12/ActionHeads no-autocast dtype parity.

Verifies:
  1. ZERO-autocast (`not torch.is_autocast_enabled()`) forward + backward + eval parity across
     `torch.bfloat16`, `torch.float16`, and `torch.float32` for:
       - `v12.uncertainty_head.UncertaintyCalibrationHead` (`query_dim=0` and `query_dim=D`,
         `zero_grad_isolation=True` and `False`, `forward`, `forward_features`, `compute_loss`)
         and `TemperatureScaler`
       - `v12.subpatch_head.SubPatchOffsetHead` (`predict_uncertainty=False/True`),
         `PointerWithSubPatchOffset` (`condition=soft/hard`, `patch_mask=None/bool`),
         `decode_local_3x3_subpatch`, `gated_smooth_l1_loss`, `gated_gaussian_nll_loss`
       - `v12.aepo_reward` (`TinyIconRewardShaper`, `gui_g2_combined_reward`,
         `compute_v12_blended_reward`, `aepo_grpo_loss`, `DynamicKLController`)
       - `v12.top2_zoom` (`SelectiveTop2ZoomRouter.plan`, `compute_normalized_entropy`)
       - `ExecutionerActionHeads` across full cartesian matrix:
         `innerzoom=(0,1)` x `pointer_num_heads=(1,2)` x `use_subpatch_offset=(0,1)` x
         `subpatch_offset_uncertainty=(0,1)` x `use_uncertainty_cal=(0,1)` x
         `uncertainty_query_dim=(0,-1)` with `HardFocusGroundingLoss` +
         `compute_uncertainty_aux_loss` + `eval_batched._decode_batch_rich_preds`
       - `SimCCAuxHead`, `CoupledMarginalSimCCHead`, `MotorHistoryEncoder`,
         `HelixExecutionerModel(use_uncertainty_cal=1)`
       - Full production BF16 SFT + `MuonAdamWHybrid(use_bfloat16_moments=True)` + FP32 `ModelEMA`
         + `stage_a_grpo` step WITH `use_uncertainty_cal=1` (no `torch.autocast`)!
  2. `R4-P1-1`: `[G4-2]` GRPO launch command in `docs/EXEC_70PLUS_SEARCH_R2.md`, `--v12-preset grpo`
     completeness, and fail-closed `validate_v12_config` guards on `lr_llm`, `vision_lr`, and
     `max_pack_weight_ratio`.
  3. `R4-P2-1`: All 3 code P2 fixes (`data_ingest.py` corrupt cached query dict tolerance on reload
     + post-filter `unique_imgs` in `LeakageGuardReport.note`; `prefetch.py` tile-routing batch
     `pin_memory` path).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from stage_a import (
    data_ingest,
    eval_batched,
    geometry,
    leakage,
    prefetch,
)
from v12 import (
    aepo_reward,
    subpatch_head,
    top2_zoom,
    uncertainty_head,
    v12_config as v12_cfg,
)
import optim_and_losses
import run_v6e_stage_a_v2
import run_v6e_stage_a_v2_pipeline as pipeline_cli
import stage_a_grpo
import train_executioner

from tests.audit_6plane_r3_final import _extract_r2_bash_commands, _make_pack, _make_textured_pil
from tests.audit_6plane_r4_go import _MiniLfm3VL

ALL_DTYPES = (
    pytest.param(torch.bfloat16, id="bfloat16"),
    pytest.param(torch.float16, id="float16"),
    pytest.param(torch.float32, id="float32"),
)


@pytest.mark.parametrize("dt", ALL_DTYPES)
@pytest.mark.parametrize("query_dim", (0, 32))
@pytest.mark.parametrize("zero_grad_isolation", (True, False))
def test_r4_p0_1_uncertainty_head_all_dtypes_no_autocast(
    dt: torch.dtype,
    query_dim: int,
    zero_grad_isolation: bool,
) -> None:
    """R4-P0-1: UncertaintyCalibrationHead forward+backward+eval works in BF16/FP16/FP32 without autocast."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(901)
    b, p, d = 4, 16, 32

    head = uncertainty_head.UncertaintyCalibrationHead(
        query_dim=query_dim,
        hidden_dim=16,
        query_proj_dim=8,
        zero_grad_isolation=zero_grad_isolation,
    ).to(dtype=dt)
    logits = torch.randn(b, p, dtype=dt, requires_grad=True)
    q = torch.randn(b, d, dtype=dt, requires_grad=True) if query_dim > 0 else None
    pm = torch.ones(b, p, dtype=torch.bool)
    pm[:, -2:] = False

    out = head(logits, query_state=q, patch_mask=pm)
    assert out["p_hit_logit"].dtype == torch.float32
    assert out["p_hit"].dtype == torch.float32
    assert out["log_expected_err"].dtype == torch.float32
    assert out["features"].dtype == torch.float32
    assert torch.isfinite(out["p_hit"]).all() and torch.isfinite(out["log_expected_err"]).all()
    assert ((out["p_hit"] >= 0.0) & (out["p_hit"] <= 1.0)).all()

    hit_t = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=dt)
    err_t = torch.tensor([0.0, 18.0, 2.5, 95.0], dtype=dt)
    loss, parts = head.compute_loss(out, hit_t, err_t)
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in parts.values())
    loss.backward()

    # Head weights receive finite grads in native parameter dtype (final layer is zero-init so its
    # weight/bias always get non-zero grad on step 0!).
    for name, param in head.named_parameters():
        assert param.grad is not None, f"missing grad on {name} ({dt})"
        assert param.grad.dtype == dt and torch.isfinite(param.grad).all()
    assert float(head.mlp[-1].weight.grad.abs().max()) > 0.0

    # Check isolation semantics cleanly
    if zero_grad_isolation:
        assert logits.grad is None
        if q is not None:
            assert q.grad is None
    else:
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        if q is not None:
            assert q.grad is not None and torch.isfinite(q.grad).all()

    # Eval mode + TemperatureScaler in matching dtype
    head.eval()
    with torch.no_grad():
        out_eval = head(logits.detach(), query_state=(q.detach() if q is not None else None), patch_mask=pm)
        assert torch.isfinite(out_eval["p_hit"]).all() and torch.isfinite(out_eval["log_expected_err"]).all()
        ts = uncertainty_head.TemperatureScaler().to(dtype=dt)
        scaled = ts(out_eval["p_hit_logit"].to(dtype=dt))
        probs = ts.transform_probs(out_eval["p_hit_logit"].to(dtype=dt))
        assert torch.isfinite(scaled).all() and torch.isfinite(probs).all()


@pytest.mark.parametrize("dt", ALL_DTYPES)
def test_all_v12_modules_and_auxiliary_heads_no_autocast(dt: torch.dtype) -> None:
    """Sweep all v12 modules + SimCC + CoupledSimCC + MotorHistory + Helix in BF16/FP16/FP32 without autocast."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(902)
    b, p, d, gh, gw = 4, 16, 32, 4, 4

    # 1) v12.subpatch_head: SubPatchOffsetHead & PointerWithSubPatchOffset (soft/hard, unc=False/True, masked)
    for unc in (False, True):
        sp = subpatch_head.SubPatchOffsetHead(d, hidden_dim=16, predict_uncertainty=unc).to(dtype=dt)
        q = torch.randn(b, d, dtype=dt, requires_grad=True)
        a = torch.randn(b, d, dtype=dt, requires_grad=True)
        so = sp(q, a)
        assert so.offset.dtype == dt and torch.isfinite(so.offset).all()
        loss = so.offset.float().square().mean()
        if unc:
            assert so.log_sigma is not None and so.log_sigma.dtype == dt and torch.isfinite(so.log_sigma).all()
            loss = loss + so.log_sigma.float().square().mean()
        loss.backward()
        assert torch.isfinite(q.grad).all() and torch.isfinite(a.grad).all()
        sp.eval()
        with torch.no_grad():
            assert torch.isfinite(sp(q.detach(), a.detach()).offset).all()

    for cond in ("soft", "hard"):
        for unc in (False, True):
            pw = subpatch_head.PointerWithSubPatchOffset(
                d, pointer_dim=16, hidden_dim=16, predict_uncertainty=unc, condition=cond
            ).to(dtype=dt)
            q = torch.randn(b, d, dtype=dt, requires_grad=True)
            pt = torch.randn(b, p, d, dtype=dt, requires_grad=True)
            pm = torch.ones(b, p, dtype=torch.bool)
            pm[:, -1] = False
            out = pw(q, pt, patch_mask=pm, grid_h=gh, grid_w=gw)
            assert torch.isfinite(out["logits"]).all() and torch.isfinite(out["offset"]).all()
            assert torch.isfinite(out["point_norm"]).all()
            gate = subpatch_head.make_hit_gate(out["logits"], torch.zeros(b, dtype=torch.long), mode="soft")
            _, sl1 = subpatch_head.gated_smooth_l1_loss(out["offset"], torch.zeros(b, 2, dtype=dt), gate)
            tot = out["logits"].float().square().mean() + sl1
            if unc:
                _, nll = subpatch_head.gated_gaussian_nll_loss(
                    out["offset"], torch.zeros(b, 2, dtype=dt), out["log_sigma"], gate
                )
                tot = tot + nll
            assert torch.isfinite(tot)
            tot.backward()
            pts_3x3 = subpatch_head.decode_local_3x3_subpatch(
                out["logits"].detach(), gh, gw, offset=out["offset"].detach()
            )
            assert torch.isfinite(pts_3x3).all()

    # 2) v12.aepo_reward: TinyIconRewardShaper, gui_g2_combined_reward, compute_v12_blended_reward, aepo_grpo_loss
    shaper = aepo_reward.TinyIconRewardShaper()
    xy = torch.rand(b, 4, 2, dtype=dt) * 1000.0
    bx = torch.tensor([[100.0, 100.0, 120.0, 120.0]] * b, dtype=dt)
    owh = torch.tensor([[1920.0, 1080.0]] * b, dtype=dt)
    r_tiny = shaper.reward(xy, bx, orig_wh=owh)
    assert torch.isfinite(r_tiny["reward"]).all()
    r_g2 = aepo_reward.gui_g2_combined_reward(xy, bx)
    assert torch.isfinite(r_g2["reward"]).all()
    r_blend = aepo_reward.compute_v12_blended_reward(xy, bx, owh, stage="stage1_m1008")
    assert torch.isfinite(r_blend["reward"]).all()
    lp = torch.randn(b, 4, dtype=dt, requires_grad=True)
    kl_ctrl = aepo_reward.DynamicKLController()
    aepo_l, aepo_metrics = aepo_reward.aepo_grpo_loss(
        lp,
        lp.detach() + 0.05,
        r_blend["reward"].to(dtype=dt),
        ref_log_probs=lp.detach() - 0.05,
        policy_logits=torch.randn(b, p, dtype=dt),
        beta_kl=kl_ctrl.beta,
    )
    assert torch.isfinite(aepo_l)
    kl_ctrl.update(float(aepo_metrics["kl_loss"].item()))
    aepo_l.backward()
    assert lp.grad is not None and torch.isfinite(lp.grad).all()

    # 3) v12.top2_zoom: SelectiveTop2ZoomRouter.plan & entropy under dtype logits (production 24x42 grid!)
    router = top2_zoom.SelectiveTop2ZoomRouter()
    pl_2d = torch.randn(24, 42, dtype=dt)
    ent = float(top2_zoom.compute_normalized_entropy(pl_2d.reshape(-1)).item())
    dec = router.plan(pl_2d, 3840, 2160, p_hit=0.30)
    assert 0.0 <= ent <= 1.0 and isinstance(dec.num_crops, int)

    # 4) SimCCAuxHead, CoupledMarginalSimCCHead, MotorHistoryEncoder, HelixExecutionerModel (uc=1!)
    for sim_cls in (optim_and_losses.SimCCAuxHead, optim_and_losses.CoupledMarginalSimCCHead):
        sim = sim_cls(d_model=d, n_bins_x=32, n_bins_y=32).to(dtype=dt)
        h = torch.randn(b, d, dtype=dt, requires_grad=True)
        pl = torch.randn(b, p, dtype=dt, requires_grad=True)
        if getattr(sim, "accepts_pointer_logits", False):
            lx, ly = sim(h, pointer_logits=pl, grid_hw=(gh, gw))
        else:
            lx, ly = sim(h)
        assert lx.dtype == dt and ly.dtype == dt
        sl, _ = sim.compute_loss(lx, ly, torch.rand(b, 2, dtype=dt) * 1000.0)
        assert torch.isfinite(sl)
        sl.backward()
        assert torch.isfinite(sim.expected_xy_norm1000(lx.detach(), ly.detach())).all()
        assert torch.isfinite(sim.local_window_xy_norm1000(lx.detach(), ly.detach())).all()

    mh = train_executioner.MotorHistoryEncoder(train_executioner.MOTOR_HIST_DIM, d).to(dtype=dt)
    mx = torch.randn(b, train_executioner.MOTOR_HIST_DIM, dtype=dt, requires_grad=True)
    mo = mh(mx)
    assert mo.dtype == dt and torch.isfinite(mo).all()
    mo.float().square().mean().backward()

    hcfg = train_executioner.ExecutionerConfig(
        d_model=d, n_heads=4, n_kv_heads=2, n_layers=2, ffn_dim=64, vocab_size=64,
        num_patches_total=p, pointer_dim=16, subpatch_hidden=16, chunk_k=2,
        present_hidden=16, innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=-1, uncertainty_query_proj_dim=8,
    )
    helix = train_executioner.HelixExecutionerModel(hcfg).to(dtype=dt)
    hout = helix(
        torch.randn(b, p, d, dtype=dt, requires_grad=True),
        torch.randint(0, 64, (b, 8)),
        torch.randn(b, train_executioner.MOTOR_HIST_DIM, dtype=dt),
    )
    hl = (
        hout["step1"]["pointer_logits"].float().square().mean()
        + hout["step1"]["p_hit"].square().mean()
        + hout["step2"]["pointer_logits"].float().square().mean()
        + hout["step2"]["p_hit"].square().mean()
    )
    assert torch.isfinite(hl)
    hl.backward()


@pytest.mark.parametrize("dt", ALL_DTYPES)
def test_executioner_action_heads_full_matrix_all_dtypes_no_autocast(dt: torch.dtype) -> None:
    """Exhaustive ExecutionerActionHeads forward+backward+eval sweep across BF16/FP16/FP32 without autocast."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(903)
    b, p, d, gh, gw = 4, 16, 32, 4, 4
    geom = {"grid_h": gh, "grid_w": gw}

    configs_tested = 0
    for iz in (0, 1):
        for nh in (1, 2):
            for sp_off in (0, 1):
                for sp_unc in ((0, 1) if sp_off else (0,)):
                    for uc in (0, 1):
                        for uqd in ((0, -1) if uc else (0,)):
                            cfg = train_executioner.ExecutionerConfig(
                                d_model=d, pointer_dim=16, pointer_num_heads=nh, subpatch_hidden=16,
                                num_patches_total=p, chunk_k=1, present_hidden=16,
                                innerzoom_enabled=iz, innerzoom_rank=8, innerzoom_fuse_hidden=16,
                                use_subpatch_offset=sp_off, subpatch_offset_hidden=16,
                                subpatch_offset_uncertainty=sp_unc,
                                use_uncertainty_cal=uc, uncertainty_hidden_dim=16,
                                uncertainty_query_dim=uqd, uncertainty_query_proj_dim=8,
                            )
                            head = train_executioner.ExecutionerActionHeads(cfg).to(dtype=dt)
                            act = torch.randn(b, d, dtype=dt, requires_grad=True)
                            pt = torch.randn(b, p, d, dtype=dt, requires_grad=True)
                            pm = torch.ones(b, p, dtype=torch.bool)
                            pm[:, -1] = False
                            mids = (
                                {
                                    l: (
                                        torch.randn(b, d, dtype=dt, requires_grad=True),
                                        torch.randn(b, p, d, dtype=dt, requires_grad=True),
                                    )
                                    for l in train_executioner.INNERZOOM_TAP_LAYERS
                                }
                                if iz
                                else None
                            )

                            out = head(act, pt, patch_mask=pm, grid_hw=(gh, gw), mid_layer_states=mids)
                            assert torch.isfinite(out["pointer_logits"]).all()
                            assert torch.isfinite(out["subpatch_xy"]).all()
                            if sp_unc:
                                assert "subpatch_log_sigma" in out and torch.isfinite(out["subpatch_log_sigma"]).all()
                            if uc:
                                assert out["p_hit"].dtype == torch.float32 and torch.isfinite(out["p_hit"]).all()
                                assert out["log_expected_err"].dtype == torch.float32

                            pidx = torch.randint(0, p - 1, (b,))
                            batch = {
                                "pointer_idx": pidx,
                                "gaussian_heatmap": F.one_hot(pidx, p).to(dtype=dt),
                                "subpatch_xy": torch.rand(b, 2, dtype=dt),
                                "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 220.0, 220.0]] * b, dtype=dt),
                                "target_point_norm1000": torch.tensor([[160.0, 160.0]] * b, dtype=dt),
                                "orig_wh": torch.tensor([[1920.0, 1080.0]] * b, dtype=dt),
                                "present_target": torch.ones(b, dtype=dt),
                                "sample_weight": torch.ones(b, dtype=dt),
                            }
                            loss_fn = optim_and_losses.HardFocusGroundingLoss(
                                grid_h=gh, grid_w=gw, img_h=768, img_w=1344,
                                rho1_mode="robust_trim",
                                subpatch_gate_mode="topk" if sp_off else "none",
                            )
                            loss, _ = loss_fn(out, batch, sample_weight=batch["sample_weight"], patch_mask=pm)
                            if uc:
                                ul, _ = train_executioner.compute_uncertainty_aux_loss(
                                    out, batch, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
                                )
                                loss = loss + ul
                            assert torch.isfinite(loss)
                            loss.backward()
                            assert act.grad is not None and torch.isfinite(act.grad).all()
                            assert pt.grad is not None and torch.isfinite(pt.grad).all()

                            # Eval mode + eval_batched decode parity
                            head.eval()
                            with torch.no_grad():
                                mids_det = (
                                    {k: (v[0].detach(), v[1].detach()) for k, v in mids.items()}
                                    if mids is not None
                                    else None
                                )
                                out_ev = head(act.detach(), pt.detach(), patch_mask=pm, grid_hw=(gh, gw), mid_layer_states=mids_det)
                                dec = eval_batched._decode_batch_rich_preds(
                                    out_ev, None, None, geom, coord_mode="unified", use_local_3x3=True
                                )
                                assert len(dec) == b
                                for row in dec:
                                    assert all(0.0 <= c <= 1000.0 for c in row["xy_norm1000"])
                            configs_tested += 1

    assert configs_tested == 36


def test_production_bf16_sft_ema_grpo_e2e_with_uncertainty_head_no_autocast() -> None:
    """Exact production BF16 SFT + MuonAdamWHybrid + FP32 ModelEMA + GRPO with use_uncertainty_cal=1 & ZERO autocast."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(904)
    b_img, pack_k, gh, gw = 2, 2, 4, 4
    num_patches, raw_h, raw_w, t_q = gh * gw, 8, 8, 8
    seq_len = 2 + num_patches + 1 + t_q

    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, subpatch_hidden=16, num_patches_total=num_patches,
        chunk_k=1, present_hidden=16, innerzoom_enabled=1, innerzoom_rank=8,
        innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=-1, uncertainty_query_proj_dim=8,
    )
    vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
    head = train_executioner.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
    simcc = optim_and_losses.CoupledMarginalSimCCHead(d_model=32, n_bins_x=32, n_bins_y=32).to(dtype=torch.bfloat16)
    vis_kw = train_executioner.precompute_static_vision_kwargs(b_img, raw_h, raw_w, 2, device="cpu")

    pgs = train_executioner.build_stage_a_v2_param_groups(
        vl.model, head, simcc_head=simcc, lm_head=vl.lm_head,
        lr_llm=5e-5, lr_vision_mult=0.5, lr_head_mult=4.0, freeze_stage_b_heads=True,
    )
    opt = optim_and_losses.MuonAdamWHybrid(pgs, use_bfloat16_moments=True)
    ema = run_v6e_stage_a_v2.ModelEMA({"base": vl, "head": head, "simcc_head": simcc}, decay=0.995, store_device="cpu", store_dtype=torch.float32)

    n_q = b_img * pack_k
    pidx = torch.randint(0, num_patches, (n_q,))
    batch = {
        "pixel_values": torch.randn(b_img * raw_h * raw_w, 16, dtype=torch.bfloat16),
        "image_grid_thw": torch.tensor([[1, raw_h, raw_w]] * b_img, dtype=torch.long),
        "input_ids": torch.randint(4, 60, (n_q, seq_len)),
        "attention_mask": torch.ones((n_q, seq_len), dtype=torch.long),
        "last_token_idx": torch.full((n_q,), seq_len - 1, dtype=torch.long),
        "pointer_idx": pidx,
        "gaussian_heatmap": F.one_hot(pidx, num_patches).float(),
        "subpatch_xy": torch.rand((n_q, 2)),
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 220.0, 220.0]] * n_q),
        "target_point_norm1000": torch.tensor([[160.0, 160.0]] * n_q),
        "patch_mask": torch.ones((n_q, num_patches), dtype=torch.bool),
        "sample_weight": torch.ones(n_q),
        "present_target": torch.ones(n_q),
        "is_point_only": torch.zeros(n_q, dtype=torch.bool),
        "orig_wh": torch.tensor([[3840.0, 2160.0]] * n_q),
    }

    # SFT step in BF16
    loss_fn = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, img_h=768, img_w=1344, rho1_mode="robust_trim", subpatch_gate_mode="topk",
    )
    opt.zero_grad(set_to_none=True)
    pred, slog, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
        vl.model, head, simcc, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
        num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
    )
    l_sft, _ = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
        pred=pred, batch=batch, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
        action_head=head, simcc_head=simcc, simcc_logits=slog, innerzoom_aux_weight=0.0,
    )
    l_unc, _ = train_executioner.compute_uncertainty_aux_loss(
        pred, batch, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
    )
    assert torch.isfinite(l_sft) and torch.isfinite(l_unc)
    (l_sft + l_unc).backward()
    run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
    opt.step()
    ema.update({"base": vl, "head": head, "simcc_head": simcc})

    # GRPO step in BF16 with use_uncertainty_cal=1
    # First verify compute_uncertainty_aux_loss still keeps zero gradient leak into subpatch/backbone
    # even AFTER opt.step() made subpatch_offset_head.fc2.weight non-zero!
    opt.zero_grad(set_to_none=True)
    act_iso = torch.randn(n_q, 32, dtype=torch.bfloat16, requires_grad=True)
    pt_iso = torch.randn(n_q, num_patches, 32, dtype=torch.bfloat16, requires_grad=True)
    out_iso = head(act_iso, pt_iso)
    ul_iso, _ = train_executioner.compute_uncertainty_aux_loss(
        out_iso, batch, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
    )
    ul_iso.backward()
    assert act_iso.grad is None and pt_iso.grad is None
    assert head.pointer.subpatch_offset_head is not None
    assert all(p.grad is None for p in head.pointer.subpatch_offset_head.parameters())

    opt.zero_grad(set_to_none=True)
    pred_g, _, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
        vl.model, head, None, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
        num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
    )
    gcfg = stage_a_grpo.StageAGrpoConfig(
        group_size=4, ppo_epochs=2, beta_kl=0.02, chained_batch_frac=0.0,
        use_gui_g2_reward=True, use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True,
        use_aepo=True, use_aepo_adv_norm=True, aepo_eps_pos=0.20, aepo_eps_neg=0.28,
        innerzoom_aux_weight=0.0,
    )
    l_grpo, _ = stage_a_grpo.run_stage_a_grpo_step(
        pred=pred_g, batch=batch,
        ref_pointer_logits=pred["pointer_logits"].detach(),
        ref_subpatch_xy=pred["subpatch_xy"].detach(),
        grid_h=gh, grid_w=gw, stage="stage1_m1008", cfg=gcfg,
    )
    assert torch.isfinite(l_grpo)
    l_grpo.backward()
    run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
    opt.step()


def test_r4_p1_1_grpo_cli_doc_preset_and_fail_closed_guards() -> None:
    """R4-P1-1: [G4-2] GRPO launch cmd & --v12-preset grpo match V12GRPOConfig; unsafe LR/caps fail closed."""
    train_cmds, _ = _extract_r2_bash_commands()
    grpo_cmds = [c for c in train_cmds if "/content/stage_a_v12_grpo_g4" in c]
    assert len(grpo_cmds) == 1
    ns = pipeline_cli.parse_pipeline_args(grpo_cmds[0][2:])
    ov = pipeline_cli._v4_cfg_overrides(ns)
    preset = v12_cfg.v12_grpo_preset()

    assert ov["lr_llm"] == pytest.approx(preset.lr_llm)
    assert ov["vision_lr_mult"] == pytest.approx(preset.vision_lr_mult)
    assert ov["lr_head_mult"] == pytest.approx(preset.lr_head_mult)
    assert ov["lr_schedule"] == "wsd" and ov["wsd_cooldown_frac"] == pytest.approx(0.15)
    assert ov["max_pack_weight_ratio"] == 3.0
    assert ov["synth_max_frac"] == 0.25
    assert ov["stage1_m1008_zoom_prob"] == 0.25
    assert ov["stage1_multiscale_prob"] == 0.25
    assert ov["grpo_chained_frac"] == 0.0
    assert ns.v12_data_filter is True

    # --v12-preset grpo populates multi-scale & zoom probs too
    ns_preset = pipeline_cli.parse_pipeline_args(["--v12-preset", "grpo"])
    assert ns_preset.lr_llm == pytest.approx(preset.lr_llm)
    assert ns_preset.stage1_m1008_zoom_prob == pytest.approx(preset.stage1_m1008_zoom_prob)
    assert ns_preset.stage1_multiscale_prob == pytest.approx(preset.stage1_multiscale_prob)
    assert ns_preset.hard_neg_prob == pytest.approx(preset.hard_neg_prob)

    # Fail-closed validation checks
    with pytest.raises(ValueError, match="lr_llm"):
        v12_cfg.v12_grpo_preset(lr_llm=1e-3)
    with pytest.raises(ValueError, match="vision_lr"):
        v12_cfg.v12_grpo_preset(lr_llm=2e-4, vision_lr_mult=0.8)
    with pytest.raises(ValueError, match="lr_llm"):
        pipeline_cli.parse_pipeline_args([
            "--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm",
            "--max-pack-weight-ratio", "3.0", "--grpo-ppo-epochs", "2",
        ])
    with pytest.raises(ValueError, match="max_pack_weight_ratio"):
        pipeline_cli.parse_pipeline_args([
            "--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm",
            "--lr-llm", "2e-5", "--vision-lr-mult", "0.25", "--grpo-ppo-epochs", "2",
        ])


def test_r4_p2_1_corrupt_cache_reload_report_note_and_tile_pin_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """R4-P2-1: Corrupt cached queries drop cleanly on reload, report.note uses post-filter count, tile batch pins."""
    # 1) Corrupt query entries inside a reloaded cache do not crash with KeyError/TypeError!
    zli = leakage.ZeroLeakageIndex()
    zli.add_eval_item(image=_make_textured_pil(128, 128, seed=909), filename="eval_sentinel.png")
    sig = data_ingest._leakage_index_signature(zli)
    p_ok = _make_pack(w=1920, h=1080, n_queries=1, source="os_atlas_windows", sha="a" * 64)
    p_ok.queries[0]["instruction"] = "Click Save Project"
    p_corrupt = _make_pack(w=1920, h=1080, n_queries=1, source="gui360", sha="b" * 64)
    p_corrupt.queries = [
        {"instruction": "Missing bbox"},  # missing bbox_norm1000 & point_norm1000
        {"instruction": "Null bbox", "bbox_norm1000": None, "point_norm1000": None},
        "not_a_dict",  # type: ignore[list-item]
    ]
    rep_ok = leakage.LeakageGuardReport(verified=True, overlap_count=0, split_id="r4p2", group_key="image_sha256", note="ok")
    with tempfile.TemporaryDirectory() as td:
        cache_p = Path(td) / "corrupt_q_r4.pt"
        torch.save(
            {
                "packs": [p_ok, p_corrupt],
                "report": rep_ok.__dict__,
                "stats": {"unique_images": 2, "total_annotations": 4, "total_packs": 2, "v12_filter_report": None},
                "leakage_index_sig": sig,
            },
            cache_p,
        )
        packs_rel, _, stats_rel = data_ingest.build_time_budgeted_v2_cache(
            leakage_idx=zli, processor=None, cache_path=cache_p, osatlas_dir=Path(td),
            pack_size_k=4, apply_v12_data_filter=True,
        )
        assert len(packs_rel) == 1 and stats_rel["unique_images"] == 1 and stats_rel["total_annotations"] == 1

    # 2) Post-filter unique_imgs used in LeakageGuardReport.note (verify source & live consistency)
    di_src = (TRAINING_DIR / "stage_a" / "data_ingest.py").read_text(encoding="utf-8")
    assert "unique_imgs={stats['unique_images']}" in di_src
    assert "unique_imgs={len(img_bytes_by_sha)}" not in di_src

    # 3) Prefetcher want_tile_batch runs pin_memory loop when pin_memory=True and CUDA is available
    pinned_keys: list[str] = []
    orig_pin = torch.Tensor.pin_memory

    def _fake_pin(self: torch.Tensor) -> torch.Tensor:
        pinned_keys.append(str(tuple(self.shape)))
        return self

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", _fake_pin)
    pack = _make_pack(w=1920, h=1080, n_queries=4, source="os_atlas_windows")
    pf = prefetch.ThreadedMultiqueryPrefetcher(
        packs=[pack] * 4, stage="stage1_m1008", batch_images=4, pack_k=4,
        tile_routing_prob=1.0, max_text_tokens=32, num_workers=1, queue_size=1,
        seed=42, pin_memory=True,
    )
    try:
        batch = pf.next_batch()
        assert "tile_boxes_px" in batch
        assert len(pinned_keys) >= 10
    finally:
        pf.close()
        monkeypatch.setattr(torch.Tensor, "pin_memory", orig_pin)
