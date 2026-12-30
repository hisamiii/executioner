"""Unit + adversarial tests for Stage A v6 + RLVR v2 blueprint (CPU-only, zero GPU)."""

from __future__ import annotations

import io
import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_stage_a import (
    compute_adaptive_tiles,
    letterbox_image,
    predict_adaptive_tiled_three_stage_zero_gt,
    should_use_adaptive_tiling,
)
from optim_and_losses import HardFocusGroundingLoss
from run_v6e_stage_a_v2 import (
    ThreadedMultiqueryPrefetcher,
    compute_grounding_step_loss_v4,
    load_warm_start_bundle,
)
from run_v6e_stage_a_v2_pipeline import (
    build_eval_pool_raw,
    build_time_budgeted_v2_cache,
    check_stage_a_hbm_budget,
    eval_three_stage_zero_gt_batched,
    eval_tiled_2x2_three_stage_zero_gt_batched,
    eval_two_stage_zero_gt_batched,
    main as pipeline_main,
    parse_pipeline_args,
    run_final_untouched_eval,
    run_post_export_hook,
)
from stage_a_data import (
    ACTION_MAX_PATCHES_CAP,
    EXCLUDED_CLOSED_MODEL_SPLIT_SUBSTRINGS,
    JEDI_CLEAN_RULE_BASED_SPLITS,
    STAGE1_M720_IMAGE_H,
    STAGE1_M720_IMAGE_W,
    STAGE1_M720_NUM_PATCHES,
    MultiQueryPack,
    ZeroLeakageIndex,
    assert_clean_dataset_split,
    build_grouped_tile_routing_batch,
    build_multiquery_pack_sample,
    compute_dhash64,
    compute_image_sha256,
    encode_image_to_jpeg_bytes,
    get_stage_a_v2_geometry,
    normalize_gui_actor_bbox_entry,
    parse_jedi_rule_based_row,
)
from stage_a_grpo import (
    StageAGrpoConfig,
    compute_chained_rollout_rewards,
    compute_chained_rollout_rewards_tensor,
    compute_grpo_rewards,
    compute_tile_routing_loss,
    run_stage_a_grpo_step,
)
from train_executioner import (
    ExecutionerActionHeads,
    ExecutionerConfig,
    PointerAttentionHead,
    build_c_compatible_head_config,
)


def _make_pack(w: int = 1920, h: int = 1080, bbox=(100.0, 100.0, 160.0, 150.0)) -> MultiQueryPack:
    im = Image.new("RGB", (w, h), color=(40, 60, 80))
    jpeg = encode_image_to_jpeg_bytes(im, quality=85)
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    return MultiQueryPack(
        image_sha256="a" * 64,
        jpeg_bytes=jpeg,
        orig_w=w,
        orig_h=h,
        source_name="osatlas_windows",
        queries=[
            {
                "instruction": "click toolbar icon",
                "bbox_norm1000": list(bbox),
                "point_norm1000": [cx, cy],
                "is_point_only": False,
                "source_name": "osatlas_windows",
            }
        ],
    )


def test_lever1_area_aspect_trigger_and_ultrawide_padding_lt_15pct() -> None:
    # Skips 1080x2400 portrait mobile & 1920x1080 desktop!
    assert should_use_adaptive_tiling(1080, 2400) is False
    assert should_use_adaptive_tiling(1920, 1080) is False
    assert should_use_adaptive_tiling(1280, 720) is False
    assert compute_adaptive_tiles(1080, 2400) == []
    assert compute_adaptive_tiles(1920, 1080) == []

    # Triggers on QHD, 4K, 5K, 21:9, and 32:9 ultrawide.
    assert should_use_adaptive_tiling(2560, 1440) is True
    assert should_use_adaptive_tiling(3840, 2160) is True
    assert should_use_adaptive_tiling(5120, 2880) is True
    assert should_use_adaptive_tiling(3840, 1080) is True
    assert should_use_adaptive_tiling(5120, 1440) is True
    assert should_use_adaptive_tiling(2560, 1080) is True

    # QHD -> 2x2
    qhd = compute_adaptive_tiles(2560, 1440)
    assert len(qhd) == 4 and all(t["grid"] == "2x2" for t in qhd)

    # 4K / 5K -> 3x3
    k4 = compute_adaptive_tiles(3840, 2160)
    assert len(k4) == 9 and all(t["grid"] == "3x3" for t in k4)

    # 32:9 ultrawide -> 1x3 (3840x1080) and 1x4 (5120x1440), letterbox padding < 15%!
    for (uw, uh, expected_n) in ((3840, 1080, 3), (5120, 1440, 4)):
        tiles = compute_adaptive_tiles(uw, uh, stage1_w=896, stage1_h=512)
        assert len(tiles) == expected_n
        assert all(t["grid"] == f"1x{expected_n}" for t in tiles)
        # Full horizontal coverage check
        assert tiles[0]["x0"] == 0 and tiles[-1]["x1"] == uw
        dummy = Image.new("RGB", (uw, uh))
        for t in tiles:
            crop = dummy.crop((t["x0"], t["y0"], t["x1"], t["y1"]))
            _, tf = letterbox_image(crop, target_h=512, target_w=896)
            pad_area_frac = 1.0 - (tf.resized_w * tf.resized_h) / float(896 * 512)
            assert pad_area_frac < 0.15, f"{uw}x{uh} tile {t} pad={pad_area_frac:.3f} >= 0.15"


def test_lever1_top2_beam_keeps_full_and_picks_by_native_1to1_score() -> None:
    img = Image.new("RGB", (3840, 2160), color=(10, 20, 30))
    # Stage-1 ranks "full" #1 (score 4.0) and tile r0c0 #2 (score 3.5); others low (-2.0).
    s1_idx = {"n": 0}

    def fake_s1(_im: Image.Image, _inst: str) -> dict[str, object]:
        i = s1_idx["n"]
        s1_idx["n"] += 1
        pres = 4.0 if i == 0 else (3.5 if i == 1 else -2.0)
        return {
            "unified_xy_norm1000": [500.0, 500.0],
            "simcc_local_xy_norm1000": [520.0, 520.0],
            "fused_local_xy_norm1000": [510.0, 510.0],
            "present_logit": pres,
            "ptr_peak_conf": 0.9 if i in (0, 1) else 0.1,
        }

    def fake_mid(_im: Image.Image, _inst: str) -> dict[str, object]:
        return {"fused_local_xy_norm1000": [500.0, 500.0], "present_logit": 1.0, "ptr_peak_conf": 0.5}

    # Native 1:1 stage-3 prefers the SECOND beam candidate (r0c0), reversing stage-1 order!
    f_idx = {"n": 0}

    def fake_fine(_im: Image.Image, _inst: str) -> dict[str, object]:
        i = f_idx["n"]
        f_idx["n"] += 1
        pres = -1.0 if i == 0 else 6.0  # r0c0 wins at native 1:1!
        return {
            "unified_xy_norm1000": [500.0, 500.0],
            "simcc_local_xy_norm1000": [500.0, 500.0],
            "fused_local_xy_norm1000": [500.0, 500.0],
            "present_logit": pres,
            "ptr_peak_conf": 0.95 if i == 1 else 0.2,
        }

    res = predict_adaptive_tiled_three_stage_zero_gt(
        img, "find icon", fake_s1, fake_mid, fake_fine, tile_beam_k=2, keep_full_candidate=True
    )
    assert res["adaptive"] is True
    assert res["tile_grid"] == "3x3"
    assert res["tile_beam_k"] == 2
    assert res["coord_mode"] == "fused_local"
    assert f_idx["n"] == 2
    assert [b["name"] for b in res["beam_candidates"]] == ["full", "r0c0"]
    assert res["winning_tile"] == "r0c0"


def test_lever2_grouped_sibling_tiles_and_live_sft_router_gradients() -> None:
    pack = _make_pack(w=3840, h=2160, bbox=(80.0, 90.0, 140.0, 140.0))
    gb = build_grouped_tile_routing_batch(pack, stage="stage1", max_tiles=4, rng=random.Random(7))
    assert gb["images_u8"].shape == (4, 3, 512, 896)
    assert gb["tile_grid"] == "3x3"
    assert gb["has_contrastive_pair"] is True
    assert (gb["tile_contains_gt"] > 0.5).any() and (gb["tile_contains_gt"] < 0.5).any()

    # Live gradients through compute_grounding_step_loss_v4 -> compute_tile_routing_loss!
    loss_fn = HardFocusGroundingLoss(grid_h=16, grid_w=28, img_h=512, img_w=896, rho1_mode="robust_trim")
    ptr_logits = torch.zeros((4, 448), requires_grad=True)
    sub_xy = torch.full((4, 2), 0.5, requires_grad=True)
    pres_logits = torch.tensor([0.1, -0.1, 0.2, -0.2], requires_grad=True)
    pred = {"pointer_logits": ptr_logits, "subpatch_xy": sub_xy, "present_logit": pres_logits}
    loss, parts = compute_grounding_step_loss_v4(
        pred=pred,
        batch=gb,
        loss_fn=loss_fn,
        grid_h=16,
        grid_w=28,
        present_bce_weight=0.5,
        tile_routing_weight=0.5,
        tile_contains_gt=gb["tile_contains_gt"],
    )
    loss.backward()
    assert "tile_rl_loss" in parts and "tile_pair_margin" in parts
    assert pres_logits.grad is not None and float(pres_logits.grad.abs().sum().item()) > 0.0
    # Positive GT tiles must receive negative gradient (push logit UP)!
    pos_idx = torch.where(gb["tile_contains_gt"] > 0.5)[0]
    neg_idx = torch.where(gb["tile_contains_gt"] < 0.5)[0]
    assert (pres_logits.grad[pos_idx] < 0.0).all()
    assert (pres_logits.grad[neg_idx] > 0.0).all()

    # Stage-1 hard-negative rate fires on BOTH multiscale & full path (~35% when prob=0.35)!
    rng = random.Random(123)
    hn_hits = sum(
        1
        for _ in range(200)
        if build_multiquery_pack_sample(
            pack, stage="stage1", pack_size_k=1, rng=rng, multiscale_prob=0.5, hard_negative_crop_prob=0.35
        )["is_hard_negative"]
    )
    rate = hn_hits / 200.0
    assert 0.25 <= rate <= 0.65, f"expected boosted stage-1 hard-neg rate >=25%, got {rate:.3f}"


def test_lever3_dataset_policy_guard_and_clean_parsers() -> None:
    # Closed-model ScaleCUA & Jedi closed splits MUST fail closed!
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        assert_clean_dataset_split("OpenGVLab/ScaleCUA-Data", "annotations/data_20250508_ubuntu_action_grounding.jsonl")
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        assert_clean_dataset_split("xlangai/Jedi", "datasets/layout/layout400k_claude_grounding/foo.jsonl")
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        assert_clean_dataset_split("xlangai/Jedi", "datasets/icon_grounding/icon_v0222_grounding/bar.jsonl")
    for _name, jp, ip in JEDI_CLEAN_RULE_BASED_SPLITS:
        assert_clean_dataset_split("xlangai/Jedi", jp)
        assert_clean_dataset_split("xlangai/Jedi", ip)
    assert "claude" in EXCLUDED_CLOSED_MODEL_SPLIT_SUBSTRINGS

    # Clean Jedi rule-based row parser + ZeroLeakageIndex canonical RGB sha256 filter
    im = Image.new("RGB", (1280, 720), color=(12, 34, 56))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw_png = buf.getvalue()
    row = {
        "image": "cell_K1.png",
        "conversations": [
            {"from": "system", "value": "The screen's resolution is 1280x720."},
            {"from": "human", "value": "<image>\nClick cell K1."},
            {"from": "gpt", "value": '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [640, 360]}}\n</tool_call>'},
        ],
    }
    s_ok = parse_jedi_rule_based_row(row, source_name="jedi_ethercalc_v1", image_bytes=raw_png)
    assert s_ok is not None and s_ok.is_point_only is True
    assert math.isclose(s_ok.point_norm1000[0], 500.0, abs_tol=1e-2)
    assert math.isclose(s_ok.point_norm1000[1], 500.0, abs_tol=1e-2)

    leak = ZeroLeakageIndex()
    leak.sha256_set.add(compute_image_sha256(im))
    assert parse_jedi_rule_based_row(row, source_name="jedi_ethercalc_v1", image_bytes=raw_png, leakage_idx=leak) is None

    # P0.4: parse_jedi_rule_based_row MUST fail closed when image_bytes is missing (never bypass leakage check!)
    assert parse_jedi_rule_based_row(row, source_name="jedi_ethercalc_v1", image_bytes=None, image_size=(1280, 720), leakage_idx=leak) is None
    assert parse_jedi_rule_based_row(row, source_name="jedi_ethercalc_v1", image_bytes=None, image_size=(1280, 720)) is None

    # P0.4: dHash match blocks near-duplicate image even with a different sha256
    leak_dh = ZeroLeakageIndex(dhash_threshold=0)
    leak_dh.add_eval_item(sha256="0" * 64, dhash=compute_dhash64(im))
    assert parse_jedi_rule_based_row(row, source_name="jedi_ethercalc_v1", image_bytes=raw_png, leakage_idx=leak_dh) is None

    # P0.4: GUI-Actor-Data wave_ui_bbox.json AND uground_bbox.json MUST fail closed!
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        assert_clean_dataset_split("cckevinn/GUI-Actor-Data", "wave_ui_bbox.json")
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        assert_clean_dataset_split("cckevinn/GUI-Actor-Data", "uground_bbox.json")
    ga_entry = {
        "image": "uground_sample.png",
        "conversations": [
            {"from": "human", "value": "<image> Add to cart"},
            {"from": "gpt", "value": "pyautogui.click(x=0.5, y=0.5)", "bbox_gt": [0.4, 0.2, 0.6, 0.8]},
        ],
    }
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        normalize_gui_actor_bbox_entry(ga_entry, source_name="gui_actor_uground_bbox", image_bytes=raw_png)
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        normalize_gui_actor_bbox_entry(ga_entry, source_name="wave_ui_bbox", image_bytes=raw_png)
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        pipeline_main(["--include-gui-actor-uground-bbox"])


def test_lever4_rlvr_v2_4k_miss_active_frac_and_live_chained_tile_grads() -> None:
    # Adversarial 4K miss: ALL G=8 rollouts miss the tiny target box, yet dense shaping
    # produces strictly positive variance -> grpo_active_frac == 1.0!
    bbox_4k = torch.tensor([[100.0, 100.0, 106.0, 110.0]])  # ~23x22 px on 3840x2160
    owh_4k = torch.tensor([[3840.0, 2160.0]])
    miss_coords = torch.tensor([[
        [200.0, 200.0], [350.0, 250.0], [500.0, 500.0], [600.0, 400.0],
        [700.0, 700.0], [800.0, 300.0], [900.0, 900.0], [250.0, 800.0],
    ]])
    rew = compute_grpo_rewards(miss_coords, bbox_4k, stage="stage1", orig_wh=owh_4k)
    assert float(rew["r_hit"].sum().item()) == 0.0
    assert float(rew["reward"].std().item()) > 1e-3

    # End-to-end run_stage_a_grpo_step with live chained rewards + tile router + SFT anchor!
    ptr = torch.randn((4, 448), requires_grad=True)
    sub = torch.full((4, 2), 0.5, requires_grad=True)
    pres = torch.tensor([0.2, -0.3, 0.1, -0.2], requires_grad=True)
    hm = torch.zeros((4, 448))
    hm[:, 5] = 1.0
    batch = {
        "target_bbox_norm1000": bbox_4k.repeat(4, 1),
        "orig_wh": owh_4k.repeat(4, 1),
        "present_target": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "tile_contains_gt": torch.tensor([1.0, 0.0, 1.0, 0.0]),
        "gaussian_heatmap": hm,
        "sample_weight": torch.ones(4),
    }
    s3_xy = torch.tensor([[103.0, 105.0], [900.0, 900.0], [104.0, 106.0], [800.0, 800.0]])
    loss, parts = run_stage_a_grpo_step(
        pred={"pointer_logits": ptr, "subpatch_xy": sub, "present_logit": pres},
        batch=batch,
        ref_pointer_logits=ptr.detach() - 0.1,
        ref_subpatch_xy=sub.detach(),
        grid_h=16,
        grid_w=28,
        stage="stage1",
        cfg=StageAGrpoConfig(tau=1.4, sub_sigma=0.15, tile_loss_weight=0.5, sft_anchor_weight=0.15, chained_batch_frac=0.25),
        generator=torch.Generator().manual_seed(42),
        chained_tile_boxes_px=[[0, 0, 1536, 864], [2000, 1000, 3840, 2160], [0, 0, 1536, 864], [2000, 1000, 3840, 2160]],
        chained_s3_xy_norm1000=s3_xy,
    )
    loss.backward()
    assert float(parts["grpo_active_frac"].item()) > 0.0
    assert float(parts["grpo_chained_frac"].item()) == 0.25
    assert "tile_top1_acc" in parts and "grpo_mean_hit" in parts and "grpo_sft_anchor" in parts
    assert ptr.grad is not None and float(ptr.grad.abs().sum().item()) > 0.0
    assert pres.grad is not None and float(pres.grad.abs().sum().item()) > 0.0


def test_lever5_multihead_pointer_m720_hbm_and_v3_v5_backward_compat(tmp_path: Path) -> None:
    # 1. Stage-1 M=720 geometry + HBM pre-check for V6E1 (32 GiB) and A100 (40 GiB)
    g720 = get_stage_a_v2_geometry("stage1_m720")
    assert g720["image_h"] == STAGE1_M720_IMAGE_H == 640
    assert g720["image_w"] == STAGE1_M720_IMAGE_W == 1152
    assert g720["num_patches"] == STAGE1_M720_NUM_PATCHES == 720
    assert g720["seq_len"] % 128 == 0

    ok_v6e, hbm_v6e, lim_v6e = check_stage_a_hbm_budget("tpu_v6e", "stage1_m720", 8, 16, 2, use_ac=True)
    ok_a100, hbm_a100, lim_a100 = check_stage_a_hbm_budget("a100", "stage1_m720", 8, 16, 2, use_ac=True)
    assert lim_v6e == 30.0 and lim_a100 == 36.0
    assert ok_v6e and hbm_v6e["stage1_m720"]["num_patches"] == 720
    assert ok_a100 and hbm_a100["stage1_m720"]["total_gib"] < 36.0

    # 2. Backward-compat v3/v5 1-head pointer checkpoint -> BOTH 1-head reload AND 4-head d=256 warm-start!
    from test_stage_a_v4 import _cleanup_mock_safetensors, _install_mock_safetensors

    installed_mock = _install_mock_safetensors()
    try:
        from safetensors.torch import save_file

        cfg_v5 = ExecutionerConfig.tiny_mock_lfm3(chunk_k=1)
        cfg_v5.pointer_dim = 128
        cfg_v5.pointer_num_heads = 1
        cfg_v5.present_hidden = 64
        h_v5 = ExecutionerActionHeads(cfg_v5)
        bdir = tmp_path / "merged_strict"
        bdir.mkdir()
        save_file({f"head_step1.{k}": v.detach().to(torch.float16) for k, v in h_v5.state_dict().items()}, str(bdir / "action_heads.fp16.safetensors"))

        # Exact v5 1-head strict reload
        h_v5_reload = ExecutionerActionHeads(cfg_v5)
        rep_v5 = load_warm_start_bundle(bdir, None, h_v5_reload, subfolder="", strict_heads=True)
        assert rep_v5["head_missing_keys"] == [] and rep_v5["head_shape_skipped_keys"] == []

        # Warm-start into v6 4-head d=256 (skips shape-mismatched q_proj/k_proj cleanly, loads rest!)
        cfg_v6 = ExecutionerConfig.tiny_mock_lfm3(chunk_k=1)
        cfg_v6.pointer_dim = 256
        cfg_v6.pointer_num_heads = 4
        cfg_v6.present_hidden = 64
        h_v6 = ExecutionerActionHeads(cfg_v6)
        rep_v6 = load_warm_start_bundle(bdir, None, h_v6, subfolder="", strict_heads=False)
        assert "pointer.q_proj.weight" in rep_v6["head_shape_skipped_keys"]
        assert "pointer.k_proj.weight" in rep_v6["head_shape_skipped_keys"]
        assert "pointer.present_head.0.weight" in rep_v6["head_loaded_keys"]
    finally:
        _cleanup_mock_safetensors(installed_mock)

    # Forward pass on 4-head pointer produces finite logits & grads
    act_h = torch.randn((2, cfg_v6.d_model), requires_grad=True)
    ptoks = torch.randn((2, 64, cfg_v6.d_model), requires_grad=True)
    out = h_v6(act_h, ptoks)
    assert out["pointer_logits"].shape == (2, 64)
    assert out["present_logit"].shape == (2,)
    out["pointer_logits"].sum().backward()
    assert h_v6.pointer.q_proj.weight.grad is not None and float(h_v6.pointer.q_proj.weight.grad.abs().sum().item()) > 0.0
    assert h_v6.pointer.head_logits_weight is not None and h_v6.pointer.head_logits_weight.grad is not None

    # CLI defaults reflect Stage A v6 blueprint
    dargs = parse_pipeline_args([])
    assert dargs.coord_mode == "fused_local"
    assert dargs.default_rho1_mode == "robust_trim"
    assert dargs.vision_lr_mult == 0.35
    assert dargs.adaptive_tiling is True
    assert dargs.tile_beam_k == 2
    assert dargs.keep_full_candidate is True
    assert dargs.grpo_patch_temp == 1.4
    assert dargs.grpo_sft_anchor_weight == 0.15
    assert dargs.grpo_chained_frac == 0.25
    assert dargs.tile_routing_weight == 0.5
    assert dargs.stage2_hard_neg_prob == 0.15


def test_neon_gate_p0_1_static_t4_tile_routing_and_prefetcher() -> None:
    # Static T=4 across ALL aspect ratios: 3840x1080 (1x3 padded to 4), 5120x1440 (1x4),
    # 2560x1440 (2x2), and 3840x2160 (3x3 sampled to 4).
    for (w, h, exp_grid, exp_valid) in (
        (3840, 1080, "1x3", 3),
        (5120, 1440, "1x4", 4),
        (2560, 1440, "2x2", 4),
        (3840, 2160, "3x3", 4),
    ):
        pack = _make_pack(w=w, h=h, bbox=(80.0, 90.0, 140.0, 140.0))
        gb = build_grouped_tile_routing_batch(pack, stage="stage1", max_tiles=4, rng=random.Random(11))
        assert gb["images_u8"].shape == (4, 3, 512, 896)
        assert gb["tile_contains_gt"].shape == (4,)
        assert gb["tile_valid_mask"].shape == (4,)
        assert gb["tile_boxes_px"].shape == (4, 4)
        assert gb["tile_grid"] == exp_grid
        assert int(gb["tile_valid_mask"].sum().item()) == exp_valid
        assert gb["has_contrastive_pair"] is True

    # Padded tile slot masked via -1e4: huge +999 logit on pad slot gets ZERO grad & cannot win top-1!
    logits = torch.tensor([[2.0, 0.0, -1.0, 999.0]], requires_grad=True)
    gt = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    vmask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    loss, parts = compute_tile_routing_loss(logits, gt, tile_valid_mask=vmask)
    loss.backward()
    assert float(parts["tile_top1_acc"].item()) == 1.0
    assert float(logits.grad[0, 3].abs().item()) == 0.0
    assert float(logits.grad[0, 0].item()) < 0.0

    # ThreadedMultiqueryPrefetcher emits live static-shape tile_contains_gt + tile_valid_mask
    # on BOTH tile and non-tile batches, including non-multiple-of-4 batch_images=6 & pack_k=2.
    packs = [_make_pack(w=3840, h=1080), _make_pack(w=3840, h=2160), _make_pack(w=2560, h=1440)]
    pf = ThreadedMultiqueryPrefetcher(
        packs=packs,
        stage="stage1",
        batch_images=6,
        pack_k=2,
        num_workers=2,
        queue_size=4,
        seed=5,
        tile_routing_prob=1.0,
        tile_routing_max_tiles=4,
    )
    try:
        tb = pf.next_batch(timeout_s=15.0)
    finally:
        pf.close()
    assert tb["images_u8"].shape == (6, 3, 512, 896)
    assert tb["input_ids"].shape[0] == 12
    assert tb["tile_contains_gt"].shape == (1, 4)
    assert tb["tile_valid_mask"].shape == (1, 4)
    assert tb["tile_boxes_px"].shape == (6, 4)
    assert float(tb["tile_valid_mask"].sum().item()) >= 3.0


def test_neon_gate_p0_2_vectorized_chained_rlvr_no_host_sync() -> None:
    import inspect

    for fn in (run_stage_a_grpo_step, compute_chained_rollout_rewards_tensor, compute_tile_routing_loss):
        src = inspect.getsource(fn)
        assert ".cpu(" not in src, f"{fn.__name__} must not call .cpu()"
        assert ".tolist(" not in src, f"{fn.__name__} must not call .tolist()"
        assert ".item(" not in src, f"{fn.__name__} must not call .item()"

    gt = torch.tensor([[100.0, 200.0, 200.0, 300.0], [500.0, 500.0, 550.0, 550.0]])
    s1 = torch.tensor([[[150.0, 250.0], [800.0, 800.0]], [[520.0, 520.0], [100.0, 100.0]]])
    s3 = torch.tensor([[[150.0, 250.0], [210.0, 250.0]], [[900.0, 900.0], [525.0, 525.0]]])
    owh = torch.tensor([[3840.0, 2160.0], [2560.0, 1440.0]])
    tb = torch.tensor([[0.0, 0.0, 1500.0, 1000.0], [0.0, 0.0, 500.0, 500.0]])
    vec = compute_chained_rollout_rewards_tensor(gt, s1, s3, orig_wh=owh, stage1_tile_boxes_px=tb)
    for bi in range(2):
        for gi in range(2):
            sc = compute_chained_rollout_rewards(
                gt[bi].tolist(),
                tb[bi].int().tolist(),
                s1[bi, gi].tolist(),
                s1[bi, gi].tolist(),
                s3[bi, gi].tolist(),
                int(owh[bi, 0].item()),
                int(owh[bi, 1].item()),
            )
            assert math.isclose(float(vec["stage1_reward"][bi, gi].item()), sc["stage1_reward"], abs_tol=1e-4)
            assert math.isclose(float(vec["e2e_dist_px"][bi, gi].item()), sc["e2e_dist_px"], abs_tol=1e-3)


def test_neon_gate_p0_3_pointer_num_heads_4_strict_reload_roundtrip(tmp_path: Path) -> None:
    from test_stage_a_v4 import _cleanup_mock_safetensors, _install_mock_safetensors

    installed_mock = _install_mock_safetensors()
    try:
        from safetensors.torch import save_file

        cfg4 = ExecutionerConfig.tiny_mock_lfm3(chunk_k=1)
        cfg4.pointer_dim = 256
        cfg4.pointer_num_heads = 4
        cfg4.present_hidden = 64
        c_json = build_c_compatible_head_config(cfg4)
        assert c_json["pointer_num_heads"] == 4
        assert all(type(v) is int for v in c_json.values())

        bdir = tmp_path / "merged_strict"
        bdir.mkdir()
        (bdir / "head_config.json").write_text(json.dumps(c_json, indent=2), encoding="utf-8")
        h4 = ExecutionerActionHeads(cfg4)
        save_file({f"head_step1.{k}": v.detach().to(torch.float16) for k, v in h4.state_dict().items()}, str(bdir / "action_heads.fp16.safetensors"))

        # Strict reload using persisted head_config.json
        loaded_json = json.loads((bdir / "head_config.json").read_text(encoding="utf-8"))
        loaded_json["pointer_num_heads"] = int(loaded_json.get("pointer_num_heads", 1))
        cfg_reload = ExecutionerConfig(**loaded_json)
        assert cfg_reload.pointer_num_heads == 4
        h4_reload = ExecutionerActionHeads(cfg_reload)
        rep = load_warm_start_bundle(bdir, None, h4_reload, subfolder="", strict_heads=True)
        assert rep["head_missing_keys"] == [] and rep["head_shape_skipped_keys"] == []
        for k, v in h4.state_dict().items():
            assert float((v.to(torch.float16) - h4_reload.state_dict()[k].to(torch.float16)).abs().max().item()) == 0.0

        # Legacy head_config.json missing pointer_num_heads defaults cleanly to 1
        legacy = {k: v for k, v in c_json.items() if k != "pointer_num_heads"}
        legacy["pointer_num_heads"] = int(legacy.get("pointer_num_heads", 1))
        assert ExecutionerConfig(**legacy).pointer_num_heads == 1
    finally:
        _cleanup_mock_safetensors(installed_mock)


def test_neon_gate_p0_4_pipeline_wires_jedi_rule_based_with_leakage_drop(tmp_path: Path) -> None:
    import numpy as np

    imgs_dir = tmp_path / "jedi_ethercalc_v1"
    imgs_dir.mkdir()
    rng_a = np.random.default_rng(101)
    rng_b = np.random.default_rng(202)
    clean_im = Image.fromarray(rng_a.integers(0, 255, size=(480, 640, 3), dtype=np.uint8))
    leaked_im = Image.fromarray(rng_b.integers(0, 255, size=(480, 640, 3), dtype=np.uint8))
    clean_im.save(imgs_dir / "clean.png", format="PNG")
    leaked_im.save(imgs_dir / "leaked.png", format="PNG")

    jsonl_p = tmp_path / "ethercalc_v1.jsonl"
    rows = [
        {
            "image": "clean.png",
            "conversations": [
                {"from": "system", "value": "The screen's resolution is 640x480."},
                {"from": "human", "value": "<image>\nClick cell A1."},
                {"from": "gpt", "value": '<tool_call>{"arguments": {"action": "left_click", "coordinate": [100, 100]}}</tool_call>'},
            ],
        },
        {
            "image": "leaked.png",
            "conversations": [
                {"from": "system", "value": "The screen's resolution is 640x480."},
                {"from": "human", "value": "<image>\nClick cell B2."},
                {"from": "gpt", "value": '<tool_call>{"arguments": {"action": "left_click", "coordinate": [200, 200]}}</tool_call>'},
            ],
        },
    ]
    jsonl_p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    leak = ZeroLeakageIndex()
    leak.add_eval_item(sha256=compute_image_sha256(leaked_im), dhash=compute_dhash64(leaked_im), filename="leaked.png")

    class _FakeTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [1, 2, 3]

    class _FakeProc:
        tokenizer = _FakeTok()

    packs, _rep, stats = build_time_budgeted_v2_cache(
        leakage_idx=leak,
        processor=_FakeProc(),
        cache_path=tmp_path / "cache.pt",
        osatlas_dir=tmp_path / "osatlas",
        target_total_rows=100,
        pack_size_k=2,
        include_osatlas_windows=False,
        include_aria_ui_desktop=False,
        include_aguvis_omniact=False,
        include_showui_desktop=False,
        include_jedi_rule_based=True,
        skip_streaming_sources=True,
        range_source_overrides={
            "jedi_rule_based": {
                "splits": [
                    ("jedi_ethercalc_v1", jsonl_p, imgs_dir, JEDI_CLEAN_RULE_BASED_SPLITS[2][1]),
                ]
            }
        },
    )
    assert len(packs) == 1
    assert stats["kept_by_source"]["jedi_rule_based"] == 1
    assert packs[0].image_sha256 == compute_image_sha256(clean_im)


def test_neon_gate_p1_m720_prefetcher_eval_sigs_hard_neg_and_post_export(tmp_path: Path) -> None:
    import inspect

    # P1.1: ACTION_MAX_PATCHES_CAP raised to 1024 + stage1_m720 honors multiscale_prob
    assert ACTION_MAX_PATCHES_CAP == 1024
    pack = _make_pack(w=2560, h=1440)
    pf = ThreadedMultiqueryPrefetcher(
        packs=[pack],
        stage="stage1_m720",
        batch_images=1,
        pack_k=1,
        num_workers=1,
        queue_size=2,
        seed=3,
        multiscale_prob=0.5,
    )
    try:
        assert pf.multiscale_prob == 0.5
        b = pf.next_batch(timeout_s=15.0)
        assert b["images_u8"].shape == (1, 3, STAGE1_M720_IMAGE_H, STAGE1_M720_IMAGE_W)
    finally:
        pf.close()

    for fn in (
        build_eval_pool_raw,
        eval_two_stage_zero_gt_batched,
        eval_three_stage_zero_gt_batched,
        eval_tiled_2x2_three_stage_zero_gt_batched,
        run_final_untouched_eval,
    ):
        assert "stage1_preset" in inspect.signature(fn).parameters, f"{fn.__name__} missing stage1_preset"

    # P1.2: verify _train_run guards hard_neg_prob by use_present_head and keeps stage1/stage2 distinct
    import run_v6e_stage_a_v2_pipeline as _pl

    pl_src = inspect.getsource(_pl._train_run)
    assert "eff_hn_prob = (raw_s1_hn if is_s1 else raw_s2_hn) if has_present_head else 0.0" in pl_src
    assert 'cfg.get("stage2_hard_neg_prob", 0.15)' in pl_src

    # P1.3: post-export hook runs with EXECUTIONER_MERGED_DIR and fails closed on non-zero rc
    marker = tmp_path / "uploaded.txt"
    mdir = tmp_path / "merged_strict"
    mdir.mkdir()
    rc = run_post_export_hook(f'echo "$EXECUTIONER_MERGED_DIR" > "{marker}"', mdir)
    assert rc == 0
    assert marker.read_text(encoding="utf-8").strip() == str(mdir)
    with pytest.raises(RuntimeError, match="post-export hook failed"):
        run_post_export_hook("exit 7", mdir)
    # Also verify best_opt overwrite re-invokes run_post_export_hook
    assert pl_src.count('run_post_export_hook(cfg.get("post_export_cmd"), merged_out)') == 2
    assert "eff_tile_w = float(grpo_cfg.tile_loss_weight) if use_rlvr_grpo else float(tile_routing_weight)" in pl_src


def test_neon_regate_p0_2_chained_per_rollout_grad_mutant_gt_1e3() -> None:
    """Adversarial mutant: per-rollout [B, G, 2] chained RLVR MUST change pointer_logits.grad > 1e-3."""
    bbox_4k = torch.tensor([[200.0, 200.0, 260.0, 260.0]])
    owh_4k = torch.tensor([[3840.0, 2160.0]])
    # Policy concentrated around the target patch neighborhood so rollouts span inside/near/far.
    ptr_base = torch.full((4, 448), -3.0)
    for r in range(3, 6):
        for c in range(5, 9):
            ptr_base[:, r * 28 + c] = 2.0
    sub_base = torch.full((4, 2), 0.5)
    batch = {
        "target_bbox_norm1000": bbox_4k.repeat(4, 1),
        "orig_wh": owh_4k.repeat(4, 1),
        "present_target": torch.ones(4),
        "sample_weight": torch.ones(4),
        "tile_boxes_px": torch.tensor([[0.0, 0.0, 1500.0, 1000.0]] * 4),
    }

    def _run_grad(chained_frac: float, s3: torch.Tensor | None = None) -> tuple[torch.Tensor, float]:
        p = ptr_base.clone().detach().requires_grad_(True)
        s = sub_base.clone().detach().requires_grad_(True)
        loss, parts = run_stage_a_grpo_step(
            pred={"pointer_logits": p, "subpatch_xy": s},
            batch=batch,
            ref_pointer_logits=ptr_base.detach() - 0.1,
            ref_subpatch_xy=sub_base.detach(),
            grid_h=16,
            grid_w=28,
            stage="stage1",
            cfg=StageAGrpoConfig(
                group_size=8,
                tau=1.4,
                sub_sigma=0.15,
                tile_loss_weight=0.0,
                sft_anchor_weight=0.0,
                chained_batch_frac=chained_frac,
            ),
            generator=torch.Generator().manual_seed(99),
            chained_s3_xy_norm1000=s3,  # None -> per-rollout [B, G, 2]!
        )
        loss.backward()
        return p.grad.detach().clone(), float(parts["grpo_chained_frac"].item())

    g_off, frac_off = _run_grad(0.0)
    g_2d_bcast, _ = _run_grad(0.25, s3=torch.full((4, 2), 500.0))
    g_on, frac_on = _run_grad(0.25, s3=None)
    diff_2d = float((g_2d_bcast - g_off).abs().max().item())
    diff_3d = float((g_on - g_off).abs().max().item())
    assert frac_off == 0.0
    assert frac_on == 0.25
    assert diff_2d < 1e-4, f"old [B, 2] broadcast mutant expected to nearly cancel, got {diff_2d:.3e}"
    assert diff_3d > 1e-3, f"expected chained RLVR grad diff > 1e-3 (no broadcast cancel!), got {diff_3d:.3e}"


def test_neon_regate_p1_1_stale_eval_pool_rebuilds_for_m720(tmp_path: Path) -> None:
    import inspect
    from eval_stage_a import build_real_two_stage_predict_fns
    from run_v6e_stage_a_v2_pipeline import RawEvalItem
    from stage_a_data import STAGE1_SEQ_LEN, STAGE1_M720_SEQ_LEN, STAGE2_SEQ_LEN, NormalizedGroundingSample, build_static_lfm3_input_ids

    assert "stage1_preset" in inspect.signature(build_real_two_stage_predict_fns).parameters

    class _FakeTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [10, 20, 30, 40]

    class _FakeProc:
        tokenizer = _FakeTok()

    g1_old = get_stage_a_v2_geometry("stage1")
    g2 = get_stage_a_v2_geometry("stage2")
    b1 = build_static_lfm3_input_ids([10, 20], num_image_tokens=g1_old["num_patches"], max_text_tokens=g1_old["max_text_tokens"])
    b2 = build_static_lfm3_input_ids([10, 20], num_image_tokens=g2["num_patches"], max_text_tokens=g2["max_text_tokens"])
    sample = NormalizedGroundingSample(
        instruction="click save",
        bbox_norm1000=[100.0, 100.0, 200.0, 200.0],
        point_norm1000=[150.0, 150.0],
        orig_size=[1920, 1080],
        source_name="screenspot_pro",
        image=None,
    )
    stale_item = RawEvalItem(
        sample=sample,
        image_key="pro:dummy.png",
        benchmark="screenspot_pro",
        input_ids_s1=b1["input_ids"],
        attention_mask_s1=b1["attention_mask"],
        last_token_idx_s1=b1["last_token_idx"],
        input_ids_s2=b2["input_ids"],
        attention_mask_s2=b2["attention_mask"],
        last_token_idx_s2=b2["last_token_idx"],
    )
    assert stale_item.input_ids_s1.shape[-1] == STAGE1_SEQ_LEN == 512
    cache_p = tmp_path / "eval_pool_v2_lossless.pt"
    # Legacy cache WITHOUT stage1_preset metadata key MUST still detect seq mismatch and rebuild!
    torch.save({"items": [stale_item], "img_store": {"pro:dummy.png": b"fake"}}, cache_p)

    rebuilt, store = build_eval_pool_raw(_FakeProc(), cache_p, stage1_preset="stage1_m720")
    assert len(rebuilt) == 1 and store["pro:dummy.png"] == b"fake"
    assert rebuilt[0].input_ids_s1.shape[-1] == STAGE1_M720_SEQ_LEN == 768
    assert rebuilt[0].attention_mask_s1.shape[-1] == STAGE1_M720_SEQ_LEN == 768
    assert int(rebuilt[0].last_token_idx_s1.item()) < STAGE1_M720_SEQ_LEN
    assert rebuilt[0].input_ids_s2.shape[-1] == STAGE2_SEQ_LEN == 256
