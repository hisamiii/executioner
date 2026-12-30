#!/usr/bin/env python3
"""Adversarial local gfx1151 ($0 CU, eager ROCm ONLY) verification suite for Stage A v11.

Checks:
  (a) Step-0 warm-start from `training/results/stage_a_v10/grpo_merged_strict` with
      `--enable-innerzoom` gives exact `max_abs_diff == 0.0` vs baseline on real M=1008 image.
  (b) 2-step real-image SFT + 2-step GRPO with `--enable-innerzoom --fovea-warp-prob 0.15
      --stage1-m1008-zoom-prob 0.25 --progressive-res-switch-frac 0.0` runs cleanly with
      0 NaNs, non-zero grads on L10/L14/L18 projections + iz_gamma_h + iz_alpha_l, active
      teacher-KD hook, and peak VRAM <= 18 GiB.
  (c) FoveaFocus bbox remap round-trip error < 1e-6 + GroundCascade agreement gate (2-pass vs 3-pass).
  (d) Checkpoint save -> reload -> merge parity == 0.0 (action_heads.fp16.safetensors + integer-only head_config.json).
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Enforce eager ROCm safety env vars (NO torch.compile, NO expandable_segments).
os.environ.setdefault("ROCFFT_RTC_PROCESS", "0")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.pop("PYTORCH_HIP_ALLOC_CONF", None)

import numpy as np
import pytest
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_stage_a import predict_ground_cascade_zero_gt  # noqa: E402
from optim_and_losses import (  # noqa: E402
    HardFocusGroundingLoss,
    SparseTeacherHeatmapStore,
    _masked_pointer_log_probs_and_targets,
)
from run_v6e_stage_a_v2 import (  # noqa: E402
    _maybe_enable_activation_checkpointing,
    compute_grounding_step_loss_v4,
    forward_k_packed_bundle,
    load_warm_start_bundle,
)
from run_v6e_stage_a_v2_pipeline import _v4_cfg_overrides, parse_pipeline_args  # noqa: E402
from stage_a.data_types import LFM3_MERGE_SIZE, LFM3_PATCH_DIM  # noqa: E402
from stage_a.encoding import lfm3_patchify_tensor  # noqa: E402
from stage_a.export import verify_exact_reload_parity  # noqa: E402
from stage_a.foveafocus import FoveatedWarp2D, sample_training_fovea_warp  # noqa: E402
from stage_a.geometry import get_stage_a_v2_geometry  # noqa: E402
from stage_a.prefetch import MultiQueryPack, build_multiquery_pack_sample, make_canonical_ref_key  # noqa: E402
from stage_a_grpo import StageAGrpoConfig, run_stage_a_grpo_step  # noqa: E402
from train_executioner import (  # noqa: E402
    ExecutionerActionHeads,
    ExecutionerConfig,
    InnerZoomPointerHead,
    MotorHistoryEncoder,
    build_c_compatible_head_config,
    load_executioner_config_from_head_config,
    load_unified_action_heads,
    precompute_static_vision_kwargs,
    save_unified_action_heads,
)

V10_BUNDLE = SCRIPT_DIR / "results" / "stage_a_v10" / "grpo_merged_strict"


def _make_real_desktop_jpeg(seed: int, w: int = 1920, h: int = 1080) -> tuple[bytes, str, Image.Image]:
    rng = np.random.default_rng(seed)
    arr = np.full((h, w, 3), 36, dtype=np.uint8)
    # Taskbar, sidebar, buttons, icons
    arr[0:48, :] = (28, 32, 42)
    arr[48:h, 0:240] = (44, 48, 58)
    for idx in range(12):
        x0 = 280 + (idx % 4) * 380
        y0 = 100 + (idx // 4) * 280
        arr[y0 : y0 + 180, x0 : x0 + 300] = rng.integers(60, 230, size=(1, 1, 3), dtype=np.uint8)
    arr[h - 44 : h, :] = (20, 24, 30)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    jb = buf.getvalue()
    sha = hashlib.sha256(jb).hexdigest()
    return jb, sha, img


def _make_pack(seed: int, tok_fn: Any) -> MultiQueryPack:
    jb, sha, _ = _make_real_desktop_jpeg(seed)
    queries = [
        {
            "instruction": "Click the Save icon in the top toolbar",
            "token_ids": tok_fn("Locate UI element: Click the Save icon in the top toolbar"),
            "bbox_norm1000": [160.0, 120.0, 210.0, 165.0],
            "point_norm1000": [185.0, 142.5],
            "source_name": "os_atlas_windows",
            "is_point_only": False,
        },
        {
            "instruction": "Open the Settings gear button",
            "token_ids": tok_fn("Locate UI element: Open the Settings gear button"),
            "bbox_norm1000": [640.0, 380.0, 695.0, 430.0],
            "point_norm1000": [667.5, 405.0],
            "source_name": "aria_ui_desktop",
            "is_point_only": False,
        },
    ]
    return MultiQueryPack(
        image_sha256=sha,
        jpeg_bytes=jb,
        orig_w=1920,
        orig_h=1080,
        source_name="os_atlas_windows",
        queries=queries,
    )


def test_foveafocus_roundtrip_and_ground_cascade() -> dict[str, Any]:
    max_err = 0.0
    rng = random.Random(2026)
    for ow, oh in ((1920, 1080), (2560, 1440), (3840, 2160)):
        for _ in range(20):
            ax = rng.uniform(50.0, 950.0)
            ay = rng.uniform(50.0, 950.0)
            fw = sample_training_fovea_warp(ow, oh, [ax, ay], target_w=1344, target_h=768, rng=rng)
            bx = [max(0.0, ax - 35.0), max(0.0, ay - 22.0), min(1000.0, ax + 35.0), min(1000.0, ay + 22.0)]
            wbx = fw.orig_bbox_norm1000_to_warped_lb_norm1000(bx)
            rbx = fw.warped_lb_bbox_norm1000_to_orig_norm1000(wbx)
            for a, b in zip(bx, rbx):
                max_err = max(max_err, abs(a - b))
    assert max_err < 1e-6, f"FoveaFocus bbox round-trip err too high: {max_err}"

    # Verify GroundCascade agreement gate (2-pass on agree, 3-pass on disagree)
    _, _, pil = _make_real_desktop_jpeg(77)
    hm = np.zeros((24, 42), dtype=np.float32)
    hm[12, 21] = 0.9

    def _pred_agree(_img: Any, _inst: str) -> dict[str, Any]:
        return {"xy_norm1000": [500.0, 500.0], "pointer_heatmap": hm}

    r_agree = predict_ground_cascade_zero_gt(
        pil, "center button", _pred_agree, overview_h=768, overview_w=1344, agreement_tau_norm1000=25.0
    )
    assert r_agree["escalated"] is False and r_agree["num_passes"] == 2

    calls = {"n": 0}

    def _pred_disagree(_img: Any, _inst: str) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"xy_norm1000": [200.0, 200.0], "pointer_heatmap": hm}
        return {"xy_norm1000": [800.0, 800.0], "pointer_heatmap": hm}

    r_disagree = predict_ground_cascade_zero_gt(
        pil, "corner button", _pred_disagree, overview_h=768, overview_w=1344, agreement_tau_norm1000=25.0
    )
    assert r_disagree["escalated"] is True and r_disagree["num_passes"] == 3 and r_disagree["rigid_zoom_xy_norm1000"] is not None
    return {"fovea_bbox_roundtrip_max_err": max_err, "ground_cascade_agree_passes": 2, "ground_cascade_disagree_passes": 3}


def test_cli_flags_and_direct_m1008() -> dict[str, Any]:
    ns = parse_pipeline_args(
        [
            "--stage1-preset", "stage1_m1008",
            "--progressive-res-switch-frac", "0.0",
            "--enable-innerzoom",
            "--fovea-warp-prob", "0.15",
            "--stage1-m1008-zoom-prob", "0.25",
            "--teacher-kd-lambda", "0.5",
            "--teacher-kd-temp", "1.5",
        ]
    )
    ov = _v4_cfg_overrides(ns)
    assert ov["progressive_res_switch_frac"] == 0.0
    assert ov["stage1_preset"] == "stage1_m1008"
    assert ov["enable_innerzoom"] is True
    assert ov["fovea_warp_prob"] == 0.15
    assert ov["stage1_m1008_zoom_prob"] == 0.25
    assert ov["teacher_kd_lambda"] == 0.5
    assert ov["teacher_kd_temp"] == 1.5
    # Verify direct M=1008 start logic (use_prog_res == False)
    use_prog_res = float(ov["progressive_res_switch_frac"]) > 0.0 and ov["stage1_preset"] != "stage1"
    assert use_prog_res is False
    return {"direct_m1008_from_step0": True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires ROCm/CUDA GPU on Flow Z13 gfx1151")
def test_real_lfm3_gfx1151_adversarial() -> dict[str, Any]:
    assert V10_BUNDLE.is_dir(), f"v10_grpo bundle not found: {V10_BUNDLE}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Expected ROCm CUDA device on Flow Z13 gfx1151"
    torch.cuda.reset_peak_memory_stats(device)

    from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

    merged_dir = V10_BUNDLE / "merged_lfm3_vl_2b"
    processor = AutoProcessor.from_pretrained(str(merged_dir), trust_remote_code=True)
    base = AutoModelForImageTextToText.from_pretrained(
        str(merged_dir), trust_remote_code=True, dtype=torch.bfloat16
    ).to(device).eval()
    inner = base.model
    # Enable activation checkpointing on LM layers for <= 18 GiB VRAM budget on gfx1151
    _maybe_enable_activation_checkpointing(inner, enabled=True)

    head_cfg_json = json.loads((V10_BUNDLE / "head_config.json").read_text(encoding="utf-8"))
    cfg_base = load_executioner_config_from_head_config(head_cfg_json)
    cfg_iz = load_executioner_config_from_head_config(
        dict(head_cfg_json, innerzoom_enabled=1, innerzoom_rank=128, innerzoom_fuse_hidden=64)
    )

    head_base = ExecutionerActionHeads(cfg_base).to(device=device, dtype=torch.bfloat16).eval()
    load_warm_start_bundle(V10_BUNDLE, base_model=None, action_head=head_base, subfolder="", strict_heads=True)

    head_iz = ExecutionerActionHeads(cfg_iz).to(device=device, dtype=torch.bfloat16).eval()
    ws_rep = load_warm_start_bundle(V10_BUNDLE, base_model=None, action_head=head_iz, subfolder="", strict_heads=False)
    assert isinstance(head_iz.pointer, InnerZoomPointerHead)
    assert len(ws_rep["head_loaded_keys"]) > 0
    assert all(k.startswith("pointer.iz_") for k in ws_rep["head_missing_keys"])

    g = get_stage_a_v2_geometry("stage1_m1008")
    vis_kw = precompute_static_vision_kwargs(1, g["raw_grid_h"], g["raw_grid_w"], LFM3_MERGE_SIZE, device=device)
    grid_cpu = torch.tensor([[1, g["raw_grid_h"], g["raw_grid_w"]]], dtype=torch.long)
    pmask = torch.ones((2, g["num_patches"]), dtype=torch.bool, device=device)

    def _tok_fn(txt: str) -> list[int]:
        return processor.tokenizer.encode(txt, add_special_tokens=False)

    pack0 = _make_pack(101, _tok_fn)
    enc = build_multiquery_pack_sample(
        pack0,
        stage="stage1_m1008",
        pack_size_k=2,
        tokenizer_fn=_tok_fn,
        rng=random.Random(0),
        m1008_zoom_crop_prob=0.0,
        fovea_warp_prob=0.0,
    )

    def _enc_to_batch(item: dict[str, Any]) -> dict[str, torch.Tensor]:
        u8 = item["image_u8"].unsqueeze(0).to(device)
        imgs_bf16 = u8.to(torch.bfloat16) * (1.0 / 127.5) - 1.0
        pv_3d, _, _ = lfm3_patchify_tensor(imgs_bf16)
        return {
            "pixel_values": pv_3d.reshape(-1, LFM3_PATCH_DIM),
            "image_grid_thw": grid_cpu,
            "input_ids": item["input_ids"].to(device),
            "attention_mask": item["attention_mask"].to(device),
            "last_token_idx": item["last_token_idx"].to(device),
            "pointer_idx": item["pointer_idx"].to(device),
            "gaussian_heatmap": item["gaussian_heatmap"].to(device),
            "subpatch_xy": item["subpatch_xy"].to(device),
            "target_bbox_norm1000": item["target_bbox_norm1000"].to(device),
            "target_point_norm1000": item["target_point_norm1000"].to(device),
            "patch_mask": pmask,
            "sample_weight": item.get("sample_weight", item["query_mask"]).to(device),
            "present_target": item["present_target"].to(device),
            "is_point_only": item["is_point_only"].to(device),
            "orig_wh": item["orig_wh"].to(device),
        }

    b0 = _enc_to_batch(enc)

    # (a) Exact step-0 parity check: baseline vs InnerZoom warm-start
    with torch.no_grad():
        pred_base, _, _, _ = forward_k_packed_bundle(
            inner, head_base, None, b0, vis_kw, batch_images=1, pack_k=2, num_patches=g["num_patches"],
            grid_hw=(g["grid_h"], g["grid_w"]),
        )
        pred_iz, _, _, _ = forward_k_packed_bundle(
            inner, head_iz, None, b0, vis_kw, batch_images=1, pack_k=2, num_patches=g["num_patches"],
            grid_hw=(g["grid_h"], g["grid_w"]),
        )
    diff_logits = float((pred_base["pointer_logits"].float() - pred_iz["pointer_logits"].float()).abs().max().item())
    diff_sub = float((pred_base["subpatch_xy"].float() - pred_iz["subpatch_xy"].float()).abs().max().item())
    diff_pres = float((pred_base["present_logit"].float() - pred_iz["present_logit"].float()).abs().max().item())
    assert diff_logits == 0.0, f"Step-0 pointer_logits diff != 0.0: {diff_logits}"
    assert diff_sub == 0.0, f"Step-0 subpatch_xy diff != 0.0: {diff_sub}"
    assert diff_pres == 0.0, f"Step-0 present_logit diff != 0.0: {diff_pres}"
    assert set(pred_iz["innerzoom_mid_logits"].keys()) == {10, 14, 18}

    # Verify aug sampling (fovea_warp_prob=0.15 + m1008_zoom_crop_prob=0.25) hits all 3 views
    aug_types: set[str] = set()
    rng_aug = random.Random(1234)
    for _ in range(40):
        it_a = build_multiquery_pack_sample(
            pack0, stage="stage1_m1008", pack_size_k=2, tokenizer_fn=_tok_fn, rng=rng_aug,
            m1008_zoom_crop_prob=0.25, fovea_warp_prob=0.15,
        )
        aug_types.add(type(it_a["transform"]).__name__)
    assert "FoveatedWarp2D" in aug_types and "MidZoomTransform" in aug_types and "LetterboxTransform" in aug_types, (
        f"Expected all 3 aug types, got {aug_types}"
    )

    # Build synthetic sparse top-16 teacher KD file & verify store + loss hook
    with tempfile.TemporaryDirectory() as td:
        kd_path = Path(td) / "teacher_kd_synth.pt"
        kd_keys = [make_canonical_ref_key(pack0.image_sha256, "stage1_m1008", q["instruction"]) for q in pack0.queries]
        idx_t = torch.arange(16, dtype=torch.int32).unsqueeze(0).repeat(len(kd_keys), 1)
        idx_t[0] = (int(enc["pointer_idx"][0].item()) + torch.arange(16, dtype=torch.int32)) % g["num_patches"]
        idx_t[1] = (int(enc["pointer_idx"][1].item()) + torch.arange(16, dtype=torch.int32)) % g["num_patches"]
        probs_t = torch.softmax(-0.3 * torch.arange(16, dtype=torch.float32), dim=0).unsqueeze(0).repeat(len(kd_keys), 1).to(torch.float16)
        torch.save({"keys": kd_keys, "indices": idx_t, "probs": probs_t, "num_patches": g["num_patches"]}, kd_path)

        kd_store = SparseTeacherHeatmapStore(kd_path)
        t_hm = kd_store.lookup_dense_batch(kd_keys, g["num_patches"], device)
        assert t_hm is not None and tuple(t_hm.shape) == (2, g["num_patches"])

        # Verify zero-overhead parity when teacher_kd_lambda=0.0 vs active when > 0.0
        _, _, _, _, kl_off, _ = _masked_pointer_log_probs_and_targets(
            pred_iz["pointer_logits"].float(), b0["pointer_idx"], b0["gaussian_heatmap"].float(), patch_mask=pmask
        )
        _, _, _, _, kl_zero, _ = _masked_pointer_log_probs_and_targets(
            pred_iz["pointer_logits"].float(), b0["pointer_idx"], b0["gaussian_heatmap"].float(),
            patch_mask=pmask, teacher_hm=t_hm, teacher_kd_lambda=0.0, teacher_kd_temp=1.5,
        )
        _, _, _, _, kl_on, _ = _masked_pointer_log_probs_and_targets(
            pred_iz["pointer_logits"].float(), b0["pointer_idx"], b0["gaussian_heatmap"].float(),
            patch_mask=pmask, teacher_hm=t_hm, teacher_kd_lambda=0.5, teacher_kd_temp=1.5,
        )
        assert float((kl_off - kl_zero).abs().max().item()) == 0.0
        assert float((kl_on - kl_off).abs().max().item()) > 1e-4

        # (b) 2-step real-image SFT + 2-step GRPO with InnerZoom + FoveaFocus + M=1008 zoom + Teacher KD
        del head_base
        base.train()
        head_iz.train()
        # Train head + last 2 LM layers for fast local gfx1151 2-step check (keeps VRAM well <= 18 GiB)
        for p in base.parameters():
            p.requires_grad_(False)
        for p in inner.language_model.layers[-2:].parameters():
            p.requires_grad_(True)
        for p in head_iz.parameters():
            p.requires_grad_(True)

        opt = torch.optim.AdamW(
            [p for p in list(head_iz.parameters()) + list(inner.language_model.layers[-2:].parameters()) if p.requires_grad],
            lr=1e-3,
        )
        hloss = HardFocusGroundingLoss(
            grid_h=g["grid_h"], grid_w=g["grid_w"], img_h=g["image_h"], img_w=g["image_w"],
            rho1_mode="off", teacher_kd_lambda=0.5, teacher_kd_temp=1.5,
        )

        sft_losses: list[float] = []
        sft_aux_losses: list[float] = []
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            # Step 0: full screen with Teacher KD; Step 1: FoveaFocus warped image!
            it_s = build_multiquery_pack_sample(
                pack0, stage="stage1_m1008", pack_size_k=2, tokenizer_fn=_tok_fn, rng=random.Random(10 + step),
                m1008_zoom_crop_prob=0.0, fovea_warp_prob=1.0 if step == 1 else 0.0,
            )
            bs = _enc_to_batch(it_s)
            if step == 0:
                bs["teacher_heatmap"] = t_hm
            pred_s, _, _, _ = forward_k_packed_bundle(
                inner, head_iz, None, bs, vis_kw, batch_images=1, pack_k=2, num_patches=g["num_patches"],
                grid_hw=(g["grid_h"], g["grid_w"]),
            )
            loss_s, parts_s = compute_grounding_step_loss_v4(
                pred=pred_s, batch=bs, loss_fn=hloss, grid_h=g["grid_h"], grid_w=g["grid_w"],
                action_head=head_iz, innerzoom_aux_weight=0.15,
            )
            assert torch.isfinite(loss_s), f"SFT step {step} non-finite loss: {loss_s}"
            assert "innerzoom_aux_ce" in parts_s and torch.isfinite(parts_s["innerzoom_aux_ce"])
            loss_s.backward()
            if step == 1:
                # By step 1 (after step 0 updated gamma_h and alpha_l from 0), ALL L10/L14/L18 projs + gates must have non-zero grads!
                ptr = head_iz.pointer
                assert isinstance(ptr, InnerZoomPointerHead)
                for idx_l in range(3):
                    gq = float(ptr.iz_q_projs[idx_l].weight.grad.abs().sum().item())
                    gk = float(ptr.iz_k_projs[idx_l].weight.grad.abs().sum().item())
                    assert gq > 0.0 and gk > 0.0, f"Zero grad on InnerZoom tap idx={idx_l}: gq={gq}, gk={gk}"
                assert float(ptr.iz_gamma_h.grad.abs().sum().item()) > 0.0
                assert float(ptr.iz_alpha_l.grad.abs().sum().item()) > 0.0
            opt.step()
            sft_losses.append(float(loss_s.item()))
            sft_aux_losses.append(float(parts_s["innerzoom_aux_ce"].item()))

        # 2-step GRPO with InnerZoom + FoveaFocus + M=1008 zoom + Teacher KD
        grpo_cfg = StageAGrpoConfig(
            group_size=4, beta_kl=0.0, innerzoom_aux_weight=0.15, teacher_kd_lambda=0.25, teacher_kd_temp=1.5
        )
        grpo_losses: list[float] = []
        grpo_kd_losses: list[float] = []
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            it_g = build_multiquery_pack_sample(
                pack0, stage="stage1_m1008", pack_size_k=2, tokenizer_fn=_tok_fn, rng=random.Random(20 + step),
                m1008_zoom_crop_prob=1.0 if step == 1 else 0.0,
                fovea_warp_prob=0.0,
            )
            bg = _enc_to_batch(it_g)
            if step == 0:
                bg["teacher_heatmap"] = t_hm
            pred_g, _, _, _ = forward_k_packed_bundle(
                inner, head_iz, None, bg, vis_kw, batch_images=1, pack_k=2, num_patches=g["num_patches"],
                grid_hw=(g["grid_h"], g["grid_w"]),
            )
            loss_g, parts_g = run_stage_a_grpo_step(
                pred=pred_g, batch=bg, ref_pointer_logits=None, ref_subpatch_xy=None,
                grid_h=g["grid_h"], grid_w=g["grid_w"], stage="stage1_m1008", cfg=grpo_cfg, skip_kl=True,
            )
            assert torch.isfinite(loss_g), f"GRPO step {step} non-finite loss: {loss_g}"
            assert "grpo_innerzoom_aux_ce" in parts_g
            if step == 0:
                assert "grpo_teacher_kd_kl" in parts_g and float(parts_g["grpo_teacher_kd_kl"].item()) > 0.0
                grpo_kd_losses.append(float(parts_g["grpo_teacher_kd_kl"].item()))
            loss_g.backward()
            ptr = head_iz.pointer
            assert isinstance(ptr, InnerZoomPointerHead)
            for idx_l in range(3):
                assert float(ptr.iz_q_projs[idx_l].weight.grad.abs().sum().item()) > 0.0
                assert float(ptr.iz_k_projs[idx_l].weight.grad.abs().sum().item()) > 0.0
            assert float(ptr.iz_gamma_h.grad.abs().sum().item()) > 0.0
            assert float(ptr.iz_alpha_l.grad.abs().sum().item()) > 0.0
            opt.step()
            grpo_losses.append(float(loss_g.item()))

        # (d) Checkpoint save -> reload -> merge parity == 0.0
        head_iz.eval()
        save_dir = Path(td) / "ckpt_v11"

        class _Bundle(torch.nn.Module):
            def __init__(self, h: ExecutionerActionHeads) -> None:
                super().__init__()
                self.motor_hist_enc = MotorHistoryEncoder(cfg_iz.motor_hist_dim, cfg_iz.d_model).to(dtype=torch.float16)
                self.head_step1 = h

        b_save = _Bundle(head_iz)
        save_unified_action_heads(b_save, save_dir, cfg_iz, save_safetensors=True)
        saved_cfg = json.loads((save_dir / "head_config.json").read_text(encoding="utf-8"))
        assert all(isinstance(v, int) for v in saved_cfg.values()), f"head_config.json not integer-only: {saved_cfg}"
        assert saved_cfg["innerzoom_enabled"] == 1 and saved_cfg["innerzoom_rank"] == 128

        reloaded_cfg = load_executioner_config_from_head_config(saved_cfg)
        head_reloaded = ExecutionerActionHeads(reloaded_cfg).to(device=device, dtype=torch.float16).eval()
        b_load = _Bundle(head_reloaded)
        load_unified_action_heads(b_load, save_dir / "action_heads.fp16.safetensors", device)

        # Compare fp16-quantized state dicts for exact 0.0 reload parity
        orig_fp16_sd = {k: v.detach().cpu().to(torch.float16) for k, v in head_iz.state_dict().items()}
        reload_fp16_sd = {k: v.detach().cpu().to(torch.float16) for k, v in head_reloaded.state_dict().items()}
        parity = verify_exact_reload_parity(orig_fp16_sd, reload_fp16_sd, max_tol=0.0)
        assert parity["passed"] and parity["max_abs_diff"] == 0.0

        # Also check exact 0.0 forward logit parity on fp16 heads
        head_iz_fp16 = ExecutionerActionHeads(cfg_iz).to(device=device, dtype=torch.float16).eval()
        head_iz_fp16.load_state_dict(orig_fp16_sd)
        with torch.no_grad():
            inner_h_fp16_act = torch.randn(2, cfg_iz.d_model, device=device, dtype=torch.float16)
            inner_h_fp16_pt = torch.randn(2, g["num_patches"], cfg_iz.d_model, device=device, dtype=torch.float16)
            mid_syn = {
                l_idx: (
                    torch.randn(2, cfg_iz.d_model, device=device, dtype=torch.float16),
                    torch.randn(2, g["num_patches"], cfg_iz.d_model, device=device, dtype=torch.float16),
                )
                for l_idx in (10, 14, 18)
            }
            p_orig = head_iz_fp16(inner_h_fp16_act, inner_h_fp16_pt, pmask, mid_layer_states=mid_syn)
            p_rel = head_reloaded(inner_h_fp16_act, inner_h_fp16_pt, pmask, mid_layer_states=mid_syn)
            fwd_diff = float((p_orig["pointer_logits"] - p_rel["pointer_logits"]).abs().max().item())
            assert fwd_diff == 0.0, f"Reload forward logit diff != 0.0: {fwd_diff}"

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    assert peak_gib <= 18.0, f"Peak VRAM exceeded 18 GiB: {peak_gib:.2f} GiB"

    # Cleanup
    del base, inner, head_iz, head_reloaded
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "step0_max_abs_diff_logits": diff_logits,
        "step0_max_abs_diff_subpatch": diff_sub,
        "step0_max_abs_diff_present": diff_pres,
        "sft_losses": [round(x, 4) for x in sft_losses],
        "sft_innerzoom_aux_ce": [round(x, 4) for x in sft_aux_losses],
        "grpo_losses": [round(x, 4) for x in grpo_losses],
        "grpo_teacher_kd_kl": [round(x, 4) for x in grpo_kd_losses],
        "reload_weight_max_abs_diff": parity["max_abs_diff"],
        "reload_fwd_logit_max_abs_diff": fwd_diff,
        "peak_vram_gib": round(peak_gib, 3),
    }


def main() -> int:
    t0 = time.perf_counter()
    rep = {
        "fovea_and_cascade": test_foveafocus_roundtrip_and_ground_cascade(),
        "cli_and_m1008": test_cli_flags_and_direct_m1008(),
        "gfx1151_real_lfm3": test_real_lfm3_gfx1151_adversarial(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(rep, indent=2))
    print("ALL v11 ADVERSARIAL GFX1151 CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
