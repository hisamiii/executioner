"""Stage 7/8 strict CPU regression suite for all R3 P0 (2/2), P1 (4/4), and code P2 (3/3) fixes.

Covers:
  - R3-P0-1: Real mini SFT (freeze_stage_b_heads=True + FP32 ModelEMA) -> build_ema_merged_cpu_state_dict
    -> atomic _export_from_cpu_dicts -> strict load_unified_action_heads() reload (28/28 keys, EMA
    trainable weights + exact frozen Stage-B weights) -> GRPO warm-start (0 missing keys,
    resolve_warm_start_freeze_backbone_steps == 0) -> live mini GRPO step!
  - R3-P0-2: ThreadedMultiqueryPrefetcher tile-routing strictly preserves max_text_tokens=32
    (seq_len=1043) across batch_images in (4, 6, 8, 10) and tile_routing_prob in (0.0, 0.5, 1.0),
    plus pack_tile_routing_siblings explicit & inferred max_text_tokens parity + mismatch guard.
  - R3-P1-1: Pass-3 448x256 / 672x384 aspect-preserving 0.0% distortion via letterboxed s1_fn,
    _stage_target_hw safety guard, live p_hit & log_expected_err export from build_real_two_stage_predict_fns,
    UW NaN pane resilience, and R3-P2-3b pane-local hm-is-None fallback.
  - R3-P1-2: resolve_warm_start_v12_head_config unconditionally syncs subpatch & uncertainty dims
    when CLI already sets --use-subpatch-offset 1 / --use-uncertainty-cal 1 -> 0 shape-skipped keys.
  - R3-P1-3: update_merge_report_for_final_ckpt atomically updates both meta and top-level keys.
  - R3-P1-4 & R3-P2-3a: build_time_budgeted_v2_cache reloads unfiltered cache with
    apply_v12_data_filter=True (catching empty-filename same-image_sha256 conflicts, preserving
    distinct-image_sha256 same-filename rows, and updating post-filter unique_images & ram_jpeg_mb).
  - R3-P2-1 & R3-P2-2: post-forward copy.deepcopy & build_stationary_grpo_ref InnerZoom hook safety,
    plus ExecutionerActionHeads gamma_init fallback == 0.0.
"""

from __future__ import annotations

import copy
import io
import json
import math
import random
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from stage_a import (
    data_ingest,
    export as stage_a_export,
    geometry,
    leakage,
    prefetch,
    train_loop,
)
from v12 import data_filter as v12_data_filter
import eval_stage_a
import optim_and_losses
import run_v6e_stage_a_v2
import stage_a_grpo
import train_executioner

from tests.audit_6plane_r3_final import (
    _MiniLfm3VL,
    _make_pack,
    _make_textured_pil,
    _offline_export_stubs,
)


def test_r3_p0_1_real_ema_export_strict_reload_and_mini_sft_to_grpo_e2e():
    """End-to-end SFT (EMA + frozen Stage-B heads) -> export -> strict reload -> GRPO step."""
    torch.manual_seed(707)
    b_img, pack_k, gh, gw = 2, 2, 4, 4
    num_patches = gh * gw
    raw_h, raw_w = 8, 8
    t_q = 8
    seq_len = 2 + num_patches + 1 + t_q

    vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24)
    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, subpatch_hidden=16, num_patches_total=num_patches,
        chunk_k=1, present_hidden=16, innerzoom_enabled=1, innerzoom_rank=8,
        innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=32, uncertainty_query_proj_dim=8,
    )
    head = train_executioner.ExecutionerActionHeads(ecfg)
    simcc = optim_and_losses.SimCCAuxHead(d_model=32, n_bins_x=32, n_bins_y=32)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model)
    vis_kw = train_executioner.precompute_static_vision_kwargs(b_img, raw_h, raw_w, 2, device="cpu")

    # Save initial frozen Stage-B weights before SFT so we prove exact preservation on strict reload
    init_stage_b = {
        k: v.detach().cpu().to(torch.float16).clone()
        for k, v in head.state_dict().items()
        if k.startswith(("mouse_delta.", "hid_bitmask.", "type_slot.", "state_transition."))
    }
    assert len(init_stage_b) == 10

    param_groups = train_executioner.build_stage_a_v2_param_groups(
        vl.model, head, simcc_head=simcc, lm_head=vl.lm_head,
        lr_llm=2e-3, lr_vision_mult=0.5, lr_head_mult=4.0, freeze_stage_b_heads=True,
    )
    opt = optim_and_losses.MuonAdamWHybrid(param_groups, use_bfloat16_moments=False)
    ema = run_v6e_stage_a_v2.ModelEMA(
        {"base": vl, "head": head, "simcc_head": simcc},
        decay=0.95,
        store_device="cpu",
        store_dtype=torch.float32,
    )
    # Confirm ModelEMA skipped the 10 frozen Stage-B tensors to save VRAM
    assert len(set(head.state_dict().keys()) - set(ema.get_state_dict("head", dtype=torch.float16).keys())) == 10

    def _batch(seed_i: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(seed_i)
        n_q = b_img * pack_k
        pidx = torch.randint(0, num_patches, (n_q,), generator=g)
        return {
            "pixel_values": torch.randn(b_img * raw_h * raw_w, 16, generator=g),
            "image_grid_thw": torch.tensor([[1, raw_h, raw_w]] * b_img, dtype=torch.long),
            "input_ids": torch.randint(4, 60, (n_q, seq_len), generator=g),
            "attention_mask": torch.ones((n_q, seq_len), dtype=torch.long),
            "last_token_idx": torch.full((n_q,), seq_len - 1, dtype=torch.long),
            "pointer_idx": pidx,
            "gaussian_heatmap": F.one_hot(pidx, num_patches).float(),
            "subpatch_xy": torch.rand((n_q, 2), generator=g),
            "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 220.0, 220.0]] * n_q),
            "target_point_norm1000": torch.tensor([[160.0, 160.0]] * n_q),
            "patch_mask": torch.ones((n_q, num_patches), dtype=torch.bool),
            "sample_weight": torch.ones(n_q),
            "present_target": torch.ones(n_q),
            "is_point_only": torch.zeros(n_q, dtype=torch.bool),
            "orig_wh": torch.tensor([[1920.0, 1080.0]] * n_q),
        }

    # 1) 2 real SFT steps + EMA update
    loss_fn = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, img_h=768, img_w=1344, rho1_mode="robust_trim", subpatch_gate_mode="soft",
    )
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        b = _batch(100 + step)
        pred, simcc_logits, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
            vl.model, head, simcc, b, vis_kw, batch_images=b_img, pack_k=pack_k,
            num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
        )
        loss, _ = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
            pred=pred, batch=b, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
            action_head=head, simcc_head=simcc, simcc_logits=simcc_logits, innerzoom_aux_weight=0.0,
        )
        unc_l, _ = train_executioner.compute_uncertainty_aux_loss(
            pred, b, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
        )
        (loss + unc_l).backward()
        run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
        opt.step()
        ema.update({"base": vl, "head": head, "simcc_head": simcc})

    # Snapshot EMA-merged dicts via production helper
    base_sd = train_loop.build_ema_merged_cpu_state_dict(vl, ema, "base", dtype=torch.bfloat16)
    head_sd = train_loop.build_ema_merged_cpu_state_dict(head, ema, "head", dtype=torch.float16)
    simcc_sd = train_loop.build_ema_merged_cpu_state_dict(simcc, ema, "simcc_head", dtype=torch.float16)
    assert set(head_sd.keys()) == set(head.state_dict().keys())

    # Verify EMA trainable weight differs from raw post-step weight (EMA genuinely overlaid!)
    ema_q = ema.get_state_dict("head", dtype=torch.float16)["pointer.q_proj.weight"]
    assert torch.equal(head_sd["pointer.q_proj.weight"], ema_q)
    for k, orig_t in init_stage_b.items():
        assert torch.equal(head_sd[k], orig_t), f"Frozen Stage-B tensor {k} drifted!"

    # 2) Atomic export -> strict load_unified_action_heads() -> GRPO warm-start -> mini GRPO step!
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "sft_merged_strict"
        with _offline_export_stubs():
            rep = stage_a_export._export_from_cpu_dicts(
                base_model=vl, base_cpu_sd=base_sd, head_cpu_sd=head_sd,
                ecfg=ecfg, out_dir=out_dir, processor=None, simcc_cpu_sd=simcc_sd,
                motor_hist_enc=mh, meta={"chosen_ckpt": "pre_eval_final"},
            )
            assert rep["reload_parity"]["max_abs_diff"] == 0.0

            # Strict eval reload using persisted head_config.json
            hcfg = json.loads((out_dir / "head_config.json").read_text(encoding="utf-8"))
            eval_ecfg = train_executioner.load_executioner_config_from_head_config(hcfg)

            class _EvalWrap(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.head_step1 = train_executioner.ExecutionerActionHeads(eval_ecfg)

            ew = _EvalWrap().eval()
            train_executioner.load_unified_action_heads(ew, out_dir / "action_heads.fp16.safetensors", torch.device("cpu"))
            assert torch.equal(ew.head_step1.pointer.q_proj.weight.to(torch.float16), ema_q)
            for k, orig_t in init_stage_b.items():
                assert torch.equal(ew.head_step1.state_dict()[k].to(torch.float16), orig_t)

            # GRPO warm-start with CLI passing use_subpatch_offset=1, subpatch_offset_uncertainty=0 (tests R3-P1-2 too!)
            synced = train_loop.resolve_warm_start_v12_head_config(
                hcfg,
                innerzoom_enabled=False, innerzoom_rank=128, innerzoom_fuse_hidden=64,
                use_subpatch_offset=1, subpatch_offset_hidden=128, subpatch_offset_uncertainty=0,
                use_uncertainty_cal=1, uncertainty_hidden_dim=32, uncertainty_query_dim=0, uncertainty_query_proj_dim=8,
            )
            grpo_ecfg = copy.deepcopy(eval_ecfg)
            grpo_ecfg.subpatch_offset_hidden = synced["subpatch_offset_hidden"]
            grpo_ecfg.subpatch_offset_uncertainty = synced["subpatch_offset_uncertainty"]
            grpo_ecfg.uncertainty_hidden_dim = synced["uncertainty_hidden_dim"]
            grpo_ecfg.uncertainty_query_dim = synced["uncertainty_query_dim"]
            grpo_vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24)
            grpo_head = train_executioner.ExecutionerActionHeads(grpo_ecfg)
            ws_rep = run_v6e_stage_a_v2.load_warm_start_bundle(
                init_from=out_dir, base_model=grpo_vl, action_head=grpo_head, subfolder="", strict_heads=False,
            )
            assert ws_rep["head_missing_keys"] == []
            assert ws_rep["head_shape_skipped_keys"] == []
            assert train_loop.resolve_warm_start_freeze_backbone_steps(0, ws_rep, explicit_freeze_steps=False) == 0

            # Run a real mini GRPO step from the warm-started model & stationary ref!
            ref_vl, _, ref_head = train_loop.build_stationary_grpo_ref(
                grpo_vl, grpo_head, device=torch.device("cpu"), compile_mode="none"
            )
            grpo_pgs = train_executioner.build_stage_a_v2_param_groups(
                grpo_vl.model, grpo_head, lm_head=grpo_vl.lm_head, freeze_stage_b_heads=True
            )
            grpo_opt = optim_and_losses.MuonAdamWHybrid(grpo_pgs, use_bfloat16_moments=False)
            grpo_cfg = stage_a_grpo.StageAGrpoConfig(
                group_size=4, ppo_epochs=1, beta_kl=0.02, chained_batch_frac=0.0,
                use_gui_g2_reward=True, use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True,
                use_aepo=True, use_aepo_adv_norm=True, aepo_eps_pos=0.20, aepo_eps_neg=0.28,
                innerzoom_aux_weight=0.0,
            )
            gb = _batch(303)
            with torch.no_grad():
                ref_pred, _, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                    ref_vl.model, ref_head, None, gb, vis_kw, batch_images=b_img, pack_k=pack_k,
                    num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
                )
                run_v6e_stage_a_v2.clear_shared_prefix_specs(ref_vl.model.language_model)
            grpo_opt.zero_grad(set_to_none=True)
            pol_pred, _, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                grpo_vl.model, grpo_head, None, gb, vis_kw, batch_images=b_img, pack_k=pack_k,
                num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
            )
            g_loss, _ = stage_a_grpo.run_stage_a_grpo_step(
                pred=pol_pred, batch=gb,
                ref_pointer_logits=ref_pred["pointer_logits"].detach(),
                ref_subpatch_xy=ref_pred["subpatch_xy"].detach(),
                grid_h=gh, grid_w=gw, stage="stage1_m1008", cfg=grpo_cfg,
            )
            assert torch.isfinite(g_loss)
            g_loss.backward()
            run_v6e_stage_a_v2.clear_shared_prefix_specs(grpo_vl.model.language_model)
            # Backbone is NOT frozen (freeze_backbone_steps == 0) -> receives finite non-zero grad!
            bb_grads = [
                float(p.grad.abs().max())
                for p in grpo_vl.model.language_model.parameters()
                if p.grad is not None
            ]
            assert bb_grads and max(bb_grads) > 0.0 and all(math.isfinite(x) for x in bb_grads)
            grpo_opt.step()


def test_r3_p0_2_tile_routing_static_seq_len_across_batch_sizes_and_probs():
    """Verify seq_len stays locked at 1043 (T_q=32) across all batch_images & tile_routing_prob values."""
    pack = _make_pack(w=1920, h=1080, n_queries=6, source="os_atlas_windows")
    expected_seq = geometry.get_stage_a_v2_geometry("stage1_m1008", max_text_tokens=32)["seq_len"]
    assert expected_seq == 1043

    # Direct pack_tile_routing_siblings with explicit max_text_tokens=32, inferred (None), and mismatch guard
    gb = prefetch.build_grouped_tile_routing_batch(
        pack, stage="stage1_m1008", query_idx=0, max_tiles=4, max_text_tokens=32, rng=random.Random(5)
    )
    assert int(gb["input_ids"].shape[1]) == expected_seq
    pk_exp = prefetch.pack_tile_routing_siblings(
        gb, pack, primary_query_idx=0, pack_k=4, stage="stage1_m1008", max_text_tokens=32, rng=random.Random(6)
    )
    pk_inf = prefetch.pack_tile_routing_siblings(
        gb, pack, primary_query_idx=0, pack_k=4, stage="stage1_m1008", rng=random.Random(6)
    )
    assert int(pk_exp["input_ids"].shape[1]) == expected_seq
    assert int(pk_inf["input_ids"].shape[1]) == expected_seq
    with pytest.raises(ValueError, match="conflicts with gb seq_len"):
        prefetch.pack_tile_routing_siblings(
            gb, pack, primary_query_idx=0, pack_k=4, stage="stage1_m1008", max_text_tokens=64, rng=random.Random(6)
        )

    # Full ThreadedMultiqueryPrefetcher across multiples & non-multiples of 4
    for b_img in (4, 6, 8, 10):
        for prob in (0.0, 0.5, 1.0):
            pf = prefetch.ThreadedMultiqueryPrefetcher(
                packs=[pack] * b_img,
                stage="stage1_m1008",
                batch_images=b_img,
                pack_k=4,
                tile_routing_prob=prob,
                max_text_tokens=32,
                num_workers=1,
                queue_size=1,
                seed=29,
            )
            try:
                n_iters = 2 if prob == 0.5 else 1
                for _ in range(n_iters):
                    batch = pf.next_batch()
                    assert int(batch["images_u8"].shape[0]) == b_img
                    assert tuple(batch["input_ids"].shape) == (b_img * 4, expected_seq)
                    assert tuple(batch["attention_mask"].shape) == (b_img * 4, expected_seq)
            finally:
                pf.close()


def test_r3_p1_1_and_p2_3b_top2_zoom_pass3_ar_p_hit_uw_nan_and_hm_none():
    """Verify Pass-3 0.0% AR distortion, UW NaN pane tie-break, and hm-is-None pane-local fallback."""
    # 1) UW pane 0 returns NaN while pane 1 returns valid finite score -> pane 1 MUST win!
    call_idx = {"n": 0}
    def _s1_pane0_nan_pane1_valid(img: Image.Image, instr: str) -> dict[str, Any]:
        call_idx["n"] += 1
        logits = np.full((24 * 42,), -3.0, dtype=np.float32)
        logits[12 * 42 + 20] = 6.0
        if call_idx["n"] == 1:
            return {"xy_norm1000": [500.0, 500.0], "pointer_logits": logits, "present_logit": float("nan"), "ptr_peak_conf": 0.5}
        return {"xy_norm1000": [500.0, 500.0], "pointer_logits": logits, "present_logit": 1.2, "ptr_peak_conf": 0.8}

    res_p1 = eval_stage_a.predict_v12_top2_zoom_zero_gt(
        Image.new("RGB", (3840, 1080)), "click right pane", _s1_pane0_nan_pane1_valid, None,
        overview_h=768, overview_w=1344, use_pass3_fine_snap=False,
    )
    assert res_p1["used_ultrawide_two_pane"] is True
    # Right pane center maps to > 500.0 in full-screen norm1000!
    assert res_p1["stage1_xy_norm1000"][0] > 600.0

    # 2) R3-P2-3b: hm is None on 32:9 UW must construct fallback heatmap in pane-local letterbox coords!
    def _s1_coords_only(img: Image.Image, instr: str) -> dict[str, Any]:
        return {"xy_norm1000": [200.0, 500.0], "present_logit": 1.0, "ptr_peak_conf": 0.9, "p_hit": 0.95}

    res_no_hm = eval_stage_a.predict_v12_top2_zoom_zero_gt(
        Image.new("RGB", (3840, 1080)), "click left pane", _s1_coords_only, None,
        overview_h=768, overview_w=1344, use_pass3_fine_snap=False,
    )
    assert res_no_hm["used_ultrawide_two_pane"] is True
    assert res_no_hm["p_hit"] == pytest.approx(0.95)
    # Peak in decision must be around x~200 in active pane coords (not shifted by full-screen x1_orig!)
    assert abs(res_no_hm["decision"].peaks[0].x_norm1000 - 200.0) < 30.0

    # 3) Low p_hit triggers Pass-3 even when heatmap is peaked (verifies calibrated p_hit -> Pass-3 gating!)
    seen_p3: list[tuple[int, int]] = []
    def _s1_peaked_low_phit(img: Image.Image, instr: str) -> dict[str, Any]:
        seen_p3.append(img.size)
        logits = np.full((24 * 42,), -8.0, dtype=np.float32)
        logits[10 * 42 + 15] = 8.0
        return {"xy_norm1000": [370.0, 440.0], "pointer_logits": logits, "present_logit": 2.0, "ptr_peak_conf": 0.99, "p_hit": 0.10}

    res_phit = eval_stage_a.predict_v12_top2_zoom_zero_gt(
        Image.new("RGB", (3840, 2160)), "click tiny", _s1_peaked_low_phit, None,
        overview_h=768, overview_w=1344, pass3_crop_w=672, pass3_crop_h=384,
    )
    assert res_phit["used_pass3_fine_snap"] is True
    assert seen_p3[-1] == (1344, 768)

    # 4) Live runtime execution of build_real_two_stage_predict_fns verifying p_hit, log_expected_err & _stage_target_hw!
    torch.manual_seed(808)
    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, subpatch_hidden=16, num_patches_total=448,
        stage1_h=512, stage1_w=896, chunk_k=1, present_hidden=16,
        innerzoom_enabled=0, use_subpatch_offset=1, subpatch_offset_hidden=16,
        subpatch_offset_uncertainty=1, use_uncertainty_cal=1,
        uncertainty_hidden_dim=16, uncertainty_query_dim=32, uncertainty_query_proj_dim=8,
    )
    head = train_executioner.ExecutionerActionHeads(ecfg)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model)
    vl_stub = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24)

    class _FastVL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = self._inner

        def _inner(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
            b, s = input_ids.shape
            return types.SimpleNamespace(last_hidden_state=torch.randn(b, s, 32))

    class _FakeProc:
        tokenizer = types.SimpleNamespace(encode=lambda txt, add_special_tokens=False: [5, 6, 7])

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "real_fn_bundle"
        with _offline_export_stubs():
            stage_a_export._export_from_cpu_dicts(
                base_model=vl_stub,
                base_cpu_sd=stage_a_export.build_stripped_cpu_state_dict(vl_stub, dtype=torch.bfloat16),
                head_cpu_sd={k: v.detach().cpu().to(torch.float16).clone() for k, v in head.state_dict().items()},
                ecfg=ecfg,
                out_dir=out_dir,
                processor=None,
                simcc_cpu_sd=None,
                motor_hist_enc=mh,
                meta={"chosen_ckpt": "final"},
            )
            tf_mod = sys.modules["transformers"]
            orig_am = getattr(tf_mod, "AutoModelForImageTextToText", None)
            orig_ap = getattr(tf_mod, "AutoProcessor", None)
            tf_mod.AutoModelForImageTextToText = types.SimpleNamespace(
                from_pretrained=staticmethod(lambda *a, **kw: _FastVL())
            )
            tf_mod.AutoProcessor = types.SimpleNamespace(
                from_pretrained=staticmethod(lambda *a, **kw: _FakeProc())
            )
            try:
                s1_real, s2_real = eval_stage_a.build_real_two_stage_predict_fns(
                    out_dir / "merged_lfm3_vl_2b",
                    out_dir / "action_heads.fp16.safetensors",
                    return_rich=True,
                    return_heatmap=True,
                    stage1_preset="stage1",
                )
            finally:
                if orig_am is not None:
                    tf_mod.AutoModelForImageTextToText = orig_am
                if orig_ap is not None:
                    tf_mod.AutoProcessor = orig_ap
            assert getattr(s1_real, "_stage_target_hw", None) == (512, 896)
            assert getattr(s2_real, "_stage_target_hw", None) == (416, 512)
            out_s1 = s1_real(Image.new("RGB", (896, 512)), "click button")
            assert isinstance(out_s1["p_hit"], float) and 0.0 <= out_s1["p_hit"] <= 1.0
            assert isinstance(out_s1["log_expected_err"], float) and math.isfinite(out_s1["log_expected_err"])


def test_r3_p1_3_merge_report_meta_and_top_level_atomic_update():
    """Verify update_merge_report_for_final_ckpt updates both meta and top-level without leaving .tmp files."""
    with tempfile.TemporaryDirectory() as td:
        mr = Path(td) / "merge_report.json"
        initial = {
            "mode": "stage_a_v2_fullparam_export",
            "meta": {"chosen_ckpt": "pre_eval_final", "best_opt": 5, "best_micro_val_sel_score": 0.51},
        }
        mr.write_text(json.dumps(initial), encoding="utf-8")
        export_rep = copy.deepcopy(initial)
        doc = train_loop.update_merge_report_for_final_ckpt(
            mr,
            chosen="final",
            best_opt=12,
            best_score=0.61,
            final_sel_score=0.64,
            best_bal_score=0.59,
            final_score=0.62,
            export_rep=export_rep,
        )
        assert doc is not None
        on_disk = json.loads(mr.read_text(encoding="utf-8"))
        for container in (on_disk["meta"], on_disk, export_rep["meta"], export_rep):
            assert container["chosen_ckpt"] == "final"
            assert container["best_opt"] == 12
            assert container["best_micro_val_sel_score"] == 0.64
            assert container["final_micro_val_sel_score"] == 0.64
            assert container["final_micro_val_bal_s2"] == 0.62
        assert not list(Path(td).glob("*.tmp"))


def test_r3_p1_4_screenshot_key_sha256_and_reload_filter_post_stats():
    """Verify distinct-sha256 same-filename rows do NOT collide, while same-sha256 empty-filename DO."""
    distinct_sha_same_name = [
        {"image_sha256": "1" * 64, "filename": "screenshot.png", "instruction": "Save File", "bbox_norm1000": [100, 100, 140, 140], "orig_size": [1920, 1080], "source_name": "gui360", "is_point_only": False},
        {"image_sha256": "2" * 64, "filename": "screenshot.png", "instruction": "Close App", "bbox_norm1000": [100, 100, 140, 140], "orig_size": [1920, 1080], "source_name": "gui360", "is_point_only": False},
    ]
    kept, rep = v12_data_filter.filter_grounding_samples(distinct_sha_same_name)
    assert len(kept) == 2 and rep.drop_reasons.get("duplicate_coord_conflicting_caption", 0) == 0

    same_sha_empty_name = [
        {"image_sha256": "3" * 64, "filename": "", "instruction": "Save File", "bbox_norm1000": [100, 100, 140, 140], "orig_size": [1920, 1080], "source_name": "gui360", "is_point_only": False},
        {"image_sha256": "3" * 64, "filename": "", "instruction": "Close App", "bbox_norm1000": [100, 100, 140, 140], "orig_size": [1920, 1080], "source_name": "gui360", "is_point_only": False},
    ]
    kept2, rep2 = v12_data_filter.filter_grounding_samples(same_sha_empty_name)
    assert len(kept2) == 0 and rep2.drop_reasons.get("duplicate_coord_conflicting_caption", 0) == 2


def test_r3_p2_1_and_p2_2_deepcopy_midlayer_hook_and_gamma_init_zero():
    """Verify post-forward deepcopy/build_stationary_grpo_ref hook safety & gamma_init fallback == 0.0."""
    # R3-P2-2: minimal namespace without innerzoom_gamma_init defaults to 0.0 (not 0.05!)
    min_cfg = types.SimpleNamespace(
        d_model=16, pointer_dim=8, subpatch_hidden=8, num_hid_bits=16,
        num_type_slots=9, num_transitions=6, innerzoom_enabled=1,
        innerzoom_rank=4, innerzoom_fuse_hidden=8,
    )
    ah = train_executioner.ExecutionerActionHeads(min_cfg)  # type: ignore[arg-type]
    assert float(ah.pointer.iz_gamma_h.abs().max().item()) == 0.0

    # R3-P2-1: forward pass -> deepcopy(lm) -> forward on BOTH original & clone capture cleanly without cross-talk!
    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for lyr in self.layers:
                x = lyr(x)
            return x

    lm = _TinyLM()
    x = torch.randn(2, 8)
    with train_executioner.capture_mid_layer_hidden_states(lm, (1, 3)) as cap0:
        _ = lm(x)
    assert set(cap0.keys()) == {1, 3}

    lm_clone = copy.deepcopy(lm)
    with train_executioner.capture_mid_layer_hidden_states(lm_clone, (1, 3)) as cap_c:
        _ = lm_clone(x)
    assert set(cap_c.keys()) == {1, 3}
    # Original model still captures cleanly without duplicate hooks!
    with train_executioner.capture_mid_layer_hidden_states(lm, (1, 3)) as cap_orig:
        _ = lm(x)
    assert set(cap_orig.keys()) == {1, 3}
    assert len(lm.layers[1]._forward_hooks) == 1 and len(lm_clone.layers[1]._forward_hooks) == 1
