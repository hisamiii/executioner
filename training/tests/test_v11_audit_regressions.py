#!/usr/bin/env python3
"""Deterministic regression tests for all Stage A v11 audit #749 fixes."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_stage_a import main as eval_main, predict_ground_cascade_zero_gt  # noqa: E402
from run_v6e_stage_a_v2_pipeline import _v4_cfg_overrides, parse_pipeline_args  # noqa: E402
from stage_a.foveafocus import FoveatedWarp2D  # noqa: E402
from stage_a.prefetch import MultiQueryPack, ThreadedMultiqueryPrefetcher, build_multiquery_pack_sample  # noqa: E402


def _make_pack(seed: int, w: int = 1920, h: int = 1080) -> MultiQueryPack:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    jb = buf.getvalue()
    sha = hashlib.sha256(jb).hexdigest()
    return MultiQueryPack(
        image_sha256=sha,
        jpeg_bytes=jb,
        orig_w=w,
        orig_h=h,
        source_name="os_atlas_windows",
        queries=[
            {
                "instruction": f"Click icon {seed}",
                "token_ids": [10, 11, 12, 13],
                "bbox_norm1000": [150.0, 150.0, 220.0, 210.0],
                "point_norm1000": [185.0, 180.0],
                "source_name": "os_atlas_windows",
                "is_point_only": False,
            },
            {
                "instruction": f"Open menu {seed}",
                "token_ids": [20, 21, 22, 23],
                "bbox_norm1000": [600.0, 400.0, 680.0, 460.0],
                "point_norm1000": [640.0, 430.0],
                "source_name": "os_atlas_windows",
                "is_point_only": False,
            },
        ],
    )


def test_p3_fullscreen_mix_60_25_15() -> None:
    # v12 P0-5 fix: fovea_warp_prob > 0 no longer silently zeros multiscale_prob or hard_neg_prob;
    # passing explicit 0.0 yields the clean 60/25/15 full/zoom/fovea mix.
    ns = parse_pipeline_args(
        [
            "--stage1-preset", "stage1_m1008",
            "--fovea-warp-prob", "0.15",
            "--stage1-m1008-zoom-prob", "0.25",
            "--stage1-multiscale-prob", "0.0",
            "--hard-neg-prob", "0.0",
        ]
    )
    ov = _v4_cfg_overrides(ns)
    assert ov["stage1_multiscale_prob"] == 0.0, f"Expected ms=0.0, got {ov['stage1_multiscale_prob']}"
    assert ov["hard_neg_prob"] == 0.0, f"Expected hn=0.0, got {ov['hard_neg_prob']}"

    pack = _make_pack(1)
    rng = random.Random(42)
    counts = {"LetterboxTransform": 0, "MidZoomTransform": 0, "FoveatedWarp2D": 0}
    n_trials = 400
    for _ in range(n_trials):
        it = build_multiquery_pack_sample(
            pack,
            stage="stage1_m1008",
            pack_size_k=2,
            rng=rng,
            multiscale_prob=0.0,
            hard_negative_crop_prob=0.0,
            m1008_zoom_crop_prob=0.25,
            fovea_warp_prob=0.15,
        )
        tname = type(it["transform"]).__name__
        counts[tname] = counts.get(tname, 0) + 1
    full_frac = counts["LetterboxTransform"] / n_trials
    zoom_frac = counts["MidZoomTransform"] / n_trials
    fov_frac = counts["FoveatedWarp2D"] / n_trials
    assert 0.52 <= full_frac <= 0.68, f"full_frac={full_frac:.3f} out of ~0.60 range ({counts})"
    assert 0.18 <= zoom_frac <= 0.32, f"zoom_frac={zoom_frac:.3f} out of ~0.25 range ({counts})"
    assert 0.09 <= fov_frac <= 0.21, f"fov_frac={fov_frac:.3f} out of ~0.15 range ({counts})"


def test_p3_grpo_group_full_view_offline_ref_keys() -> None:
    packs = [_make_pack(i) for i in range(8)]
    pf = ThreadedMultiqueryPrefetcher(
        packs=packs,
        stage="stage1_m1008",
        batch_images=4,
        pack_k=2,
        num_workers=2,
        queue_size=4,
        seed=7,
        multiscale_prob=0.0,
        m1008_zoom_crop_prob=0.25,
        fovea_warp_prob=0.15,
        hard_negative_crop_prob=0.0,
        emit_ref_cache_keys=True,
        group_full_view_batches=True,
    )
    try:
        n_batches = 25
        n_offline_ref = 0
        for _ in range(n_batches):
            b = pf.next_batch()
            if "_offline_ref_keys" in b and len(b["_offline_ref_keys"]) == 8:
                n_offline_ref += 1
        assert n_offline_ref >= 8, f"Expected ~60% pure full-view batches with _offline_ref_keys, got {n_offline_ref}/{n_batches}"
    finally:
        pf.close()


def test_p4_ground_cascade_multi_cluster_nms_and_cli_wired() -> None:
    # Verify CLI main() has --ground-cascade branch wired before fallback
    src = inspect.getsource(eval_main)
    assert "elif args.ground_cascade:" in src
    assert "predict_ground_cascade_zero_gt(" in src

    # Multi-cluster r=2 NMS test using pointer_attn + grid_hw (no pointer_heatmap key)
    pil = Image.fromarray(np.full((1080, 1920, 3), 64, dtype=np.uint8), mode="RGB")
    attn = torch.zeros((24, 42), dtype=torch.float32)
    # Two well-separated peaks + adjacent shoulder pixels that r=2 NMS must suppress
    attn[4, 6] = 0.45
    attn[4, 7] = 0.44
    attn[5, 6] = 0.43
    attn[18, 34] = 0.40
    attn[18, 35] = 0.39
    attn_flat = attn.reshape(-1)

    def _pred_multi(_img: Any, _inst: str) -> dict[str, Any]:
        return {
            "xy_norm1000": [155.0, 187.0],
            "pointer_attn": attn_flat,
            "grid_hw": (24, 42),
        }

    res = predict_ground_cascade_zero_gt(
        pil, "two peaks", _pred_multi, overview_h=768, overview_w=1344, agreement_tau_norm1000=5.0
    )
    assert res["num_clusters"] == 2, f"Expected 2 clusters after r=2 NMS, got {res['num_clusters']}"


def test_p2_foveafocus_pad_128() -> None:
    # Square 500x500 image letterboxed into 1344x768 has horizontal letterbox padding on left/right
    pil = Image.fromarray(np.full((500, 500, 3), 250, dtype=np.uint8), mode="RGB")
    fw = FoveatedWarp2D.build(500, 500, [(0.5, 0.5, 1.0)], target_w=1344, target_h=768, alpha=6.0, sigma=0.10)
    u8 = fw.apply_to_u8(pil)
    assert fw.pad_left > 0
    assert int(u8[0, 0, 0].item()) == 128 and int(u8[1, 0, 0].item()) == 128 and int(u8[2, 0, 0].item()) == 128


def test_p4_single_stage_eval_and_grpo_iz_autodetect_code() -> None:
    import eval_stage_a as esa
    import stage_a.train_loop as tl

    src_single = inspect.getsource(esa.build_real_predict_fn)
    assert "capture_mid_layer_hidden_states" in src_single
    assert "mid_layer_states=mid_states" in src_single

    src_bundle = inspect.getsource(tl._make_fresh_v2_bundle)
    assert "innerzoom_enabled" in src_bundle
    assert "warm-start refused to silently drop" in src_bundle

    src_loop = inspect.getsource(tl._train_run)
    assert "best_score = -1.0" in src_loop


def test_w2_swarm_critical_regressions() -> None:
    import pytest
    import torch
    from optim_and_losses import compute_per_sample_grounding_loss
    from stage_a.normalizers import parse_uground_conversations, normalize_uground_row
    from stage_a.leakage import split_micro_val_and_final_test
    from stage_a.data_types import _make_sample
    from pack_v11_datamaxx import _normalize_gui360_key_v11

    # 1. CRITICAL ex_10: compute_per_sample_grounding_loss accepts pipeline keys gaussian_heatmap / subpatch_xy
    B, gh, gw = 2, 4, 4
    P = gh * gw
    pred = {
        "pointer_logits": torch.randn(B, P),
        "subpatch_xy": torch.full((B, 2), 0.5),
    }
    targets = {
        "pointer_idx": torch.tensor([0, 5]),
        "gaussian_heatmap": torch.full((B, P), 1.0 / P),
        "subpatch_xy": torch.full((B, 2), 0.5),
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 200.0, 200.0], [300.0, 300.0, 400.0, 400.0]]),
    }
    losses = compute_per_sample_grounding_loss(pred, targets, grid_h=gh, grid_w=gw)
    assert losses.shape == (B,) and torch.isfinite(losses).all()

    # 2. CRITICAL ex_12: parse_uground_conversations returns None on non-dict elements; normalize_uground_row on bad dims
    assert parse_uground_conversations("[1, 2]") is None
    assert parse_uground_conversations([1, 2]) is None
    assert normalize_uground_row({"conversations": [{"value": "Description: ok"}, {"value": "(10, 20)"}], "width": "abc", "height": 100}) is None

    # 3. CRITICAL ex_13: split_micro_val_and_final_test fails closed when duplicate items straddle split (group_fn=None)
    dup_items = [{"id": 1, "s": "a"}, {"id": 1, "s": "a"}]
    with pytest.raises(ValueError, match="leakage guard not verified"):
        split_micro_val_and_final_test(dup_items, strata_fn=lambda x: x["s"], group_fn=None, micro_val_fraction=0.5, seed=0)

    # 4. HIGH ex_12 & ex_14: dotfile prefix preserved + NaN bbox rejected before clamp
    assert _normalize_gui360_key_v11("./.config/app.png") == ".config/app.png"
    assert _make_sample("click", [float("nan"), 100.0, 200.0, 300.0], 1920, 1080, "test") is None


def test_w4_swarm_critical_high_regressions() -> None:
    import struct
    import zipfile
    import zlib
    import pytest
    from stage_a.data_ingest import ingest_aguvis_omniact_via_range_zip, ingest_gui360_uia_screen_parsing
    from stage_a.export import verify_exact_reload_parity
    from stage_a.hbm_preflight import check_stage_a_hbm_budget
    from stage_a.leakage import ZeroLeakageIndex
    from stage_a.normalizers import (
        normalize_mind2web_row,
        normalize_osatlas_element,
        normalize_screenspot_pro_row,
        normalize_screenspot_v2_row,
        normalize_showui_desktop_row,
        normalize_uground_row,
        normalize_waveui_row,
        parse_jedi_rule_based_row,
    )
    from stage_a.wds_and_zip import VirtualConcatZipReader

    # 1. CRITICAL ex4_72 F1: ingest_aguvis_omniact_via_range_zip runs ZeroLeakageIndex on RAW RGB before JPEG encode
    # Build a deterministic high-frequency image whose raw pixels match the leakage index directly.
    rng = np.random.default_rng(12345)
    raw_arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    raw_im = Image.fromarray(raw_arr, mode="RGB")
    png_buf = io.BytesIO()
    raw_im.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        zpath = tdp / "aguvis.zip"
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("img_001.png", png_bytes)
        zr = VirtualConcatZipReader.from_local_file(zpath)
        zr.load_central_directory()

        # Leakage index that ONLY blocks when passed the exact RAW RGB (not a lossy JPEG re-encode)
        leak_idx = ZeroLeakageIndex()
        leak_idx.add_eval_item(image=raw_im, filename="eval_heldout.png")
        orig_check = leak_idx.check_sample
        saw_raw_exact = {"ok": False}

        def _strict_raw_check(image=None, **kw):
            if image is not None:
                arr = np.asarray(image.convert("RGB"))
                if arr.shape == raw_arr.shape and np.array_equal(arr, raw_arr):
                    saw_raw_exact["ok"] = True
                    return True, "raw_exact_match"
                # Simulate q85 JPEG drift escaping perceptual check
                return False, ""
            return orig_check(image=None, **kw)

        leak_idx.check_sample = _strict_raw_check  # type: ignore[method-assign]
        records: list[dict[str, Any]] = []
        img_map: dict[str, tuple[bytes, int, int]] = {}
        res = ingest_aguvis_omniact_via_range_zip(
            leakage_idx=leak_idx,
            tokenize_fn=lambda s: [1, 2],
            img_bytes_by_sha=img_map,
            records=records,
            cache_dir=tdp,
            budget_s=10.0,
            max_images=10,
            target_rows=10,
            max_workers=1,
            zip_reader=zr,
            annotations_data=[{"image": "img_001.png", "conversations": [{"from": "human", "value": "click"}, {"from": "gpt", "value": "pyautogui.click(x=0.5, y=0.5)"}]}],
        )
        assert saw_raw_exact["ok"], "Aguvis ingest did not check RAW RGB before JPEG encode"
        assert res["leaks"] >= 1 and res["kept"] == 0 and len(records) == 0

        # 2. HIGH ex4_72 F5: gui360 disk-image resolver blocks path traversal outside images_dir
        secret_im = Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8), mode="RGB")
        secret_path = tdp / "secret.png"
        secret_im.save(secret_path, format="PNG")
        img_dir = tdp / "sub" / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        g_records: list[dict[str, Any]] = []
        g_imgs: dict[str, tuple[bytes, int, int]] = {}
        g_res = ingest_gui360_uia_screen_parsing(
            leakage_idx=ZeroLeakageIndex(),
            tokenize_fn=lambda s: [1, 2],
            img_bytes_by_sha=g_imgs,
            records=g_records,
            cache_dir=tdp,
            images_dir=img_dir,
            annotations_data=[
                {
                    "image": "images/../../secret.png",
                    "controls": [{"control_text": "secret", "control_rect": [10, 10, 40, 40]}],
                }
            ],
            max_images=10,
            target_rows=10,
        )
        assert g_res["kept"] == 0 and len(g_records) == 0

    # 3. HIGH ex4_71 F1/F2/F3/F6: normalizers fail closed (return None) on malformed bbox, resolution, corrupt bytes, bad Jedi turns
    im64 = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8), mode="RGB")
    assert normalize_waveui_row({"bbox": ["a", "b", "c", "d"], "resolution": [64, 64], "instruction": "x"}) is None
    assert normalize_waveui_row({"bbox": [0, 0, 10, 10], "resolution": [None, None], "instruction": "x"}) is None
    assert normalize_waveui_row({"bbox": [0, 0, 10, 10], "resolution": {"w": 64, "h": 64}, "instruction": "x"}) is None
    assert normalize_waveui_row({"bbox": [0, 0, 10, 10], "resolution": [64, 64], "image": b"corrupt", "instruction": "x"}) is None
    assert normalize_osatlas_element("a.png", {"bbox": ["a", "b", "c", "d"], "instruction": "x"}, orig_size=(64, 64)) is None
    assert normalize_showui_desktop_row({"bbox": ["a", "b", "c", "d"], "img_size": [64, 64], "instruction": "x"}) is None
    assert normalize_showui_desktop_row({"bbox": [0.9, 0.9, 0.1, 0.1], "img_size": [64, 64], "instruction": "x"}) is None
    assert normalize_showui_desktop_row({"bbox": [0.1, 0.1, 0.5, 0.5], "img_size": [64, 64], "image": b"corrupt", "instruction": "x"}) is None
    assert normalize_screenspot_pro_row({"bbox": ["a", "b", "c", "d"], "img_size": [64, 64], "instruction": "x"}) is None
    assert normalize_screenspot_v2_row({"bbox": [0.1, 0.1, 0.5, 0.5], "img_size": ["abc", "def"], "instruction": "x"}) is None
    assert normalize_screenspot_v2_row({"bbox": [0.1, 0.1, 0.5, 0.5], "image": b"corrupt", "instruction": "x"}) is None
    assert normalize_uground_row({"conversations": [{"value": "Description: ok"}, {"value": "(10, 20)"}], "width": 64, "height": 64, "image": b"corrupt"}) is None
    assert normalize_mind2web_row({"pos_candidates": ['{"attributes": "{\\"bounding_box_rect\\": \\"0,0,10,10\\"}"}'], "screenshot": b"corrupt"}) is None
    assert parse_jedi_rule_based_row({"conversations": ["not-a-dict", 123]}, source_name="jedi_doc_data_new", image_bytes=png_bytes) is None
    assert parse_jedi_rule_based_row(
        {
            "conversations": [
                {"from": "human", "value": "click"},
                {"from": "gpt", "value": '<tool_call>{"arguments": [1, 2]}</tool_call>'},
            ]
        },
        source_name="jedi_doc_data_new",
        image_bytes=png_bytes,
    ) is None
    # Valid control still works
    ok_ss = normalize_screenspot_pro_row({"bbox": [10, 10, 30, 30], "img_size": [64, 64], "instruction": "ok"}, image=im64)
    assert ok_ss is not None

    # 4. HIGH ex4_70 F-A: verify_exact_reload_parity rejects NaN / Inf instead of passing with diff=0.0
    with pytest.raises(AssertionError, match="non-finite"):
        verify_exact_reload_parity({"w": torch.tensor([1.0, float("nan")])}, {"w": torch.tensor([1.0, 999.0])})
    with pytest.raises(AssertionError, match="non-finite"):
        verify_exact_reload_parity({"w": torch.tensor([1.0, 2.0])}, {"w": torch.tensor([1.0, float("nan")])})
    with pytest.raises(AssertionError, match="non-finite"):
        verify_exact_reload_parity({"w": torch.tensor([float("inf"), 1.0])}, {"w": torch.tensor([float("inf"), 5.0])})
    assert verify_exact_reload_parity({"w": torch.tensor([1.0, 2.0])}, {"w": torch.tensor([1.0, 2.0])})["passed"] is True

    # 5. HIGH ex4_74 EX74-01: VirtualConcatZipReader.read_member blocks zip bombs and CD uncompressed_size lies
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        bomb_data = b"\x00" * (32 * 1024 * 1024)
        bomb_zip = tdp / "bomb.zip"
        with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            zf.writestr("bomb.bin", bomb_data)
        br = VirtualConcatZipReader.from_local_file(bomb_zip)
        br.load_central_directory()
        with pytest.raises(zipfile.BadZipFile):
            br.read_member("bomb.bin")

        # CD uncompressed_size lie (claims 16 bytes for a 4 KiB deflated payload with matching CRC)
        lie_data = b"A" * 4096
        lie_zip = tdp / "lie.zip"
        with zipfile.ZipFile(lie_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("lie.bin", lie_data)
        raw_z = bytearray(lie_zip.read_bytes())
        cd_pos = raw_z.index(b"PK\x01\x02")
        # Patch CD uncompressed_size (offset +24 from PK\x01\x02) to 16
        struct.pack_into("<I", raw_z, cd_pos + 24, 16)
        lie_zip.write_bytes(bytes(raw_z))
        lr = VirtualConcatZipReader.from_local_file(lie_zip)
        lr.load_central_directory()
        with pytest.raises(zipfile.BadZipFile):
            lr.read_member("lie.bin")

    # 6. HIGH ex4_80 B1: explicit hw_label table, L4 21.6 GiB limit, H100/B200/G4 limits + fp32_master_weights, unknown raises
    ok_l4, est_l4, lim_l4 = check_stage_a_hbm_budget("l4", "stage1", 4, 4, 2, use_ac=True, opt_name="tpu_muon")
    assert lim_l4 == 21.6
    ok_h100, est_h100, lim_h100 = check_stage_a_hbm_budget("h100", "stage1", 4, 4, 2, use_ac=True, opt_name="tpu_muon")
    assert lim_h100 == 72.0 and est_h100["stage1"]["opt_gib"] > 8.0  # includes FP32 master weights on non-TPU
    _, _, lim_b200 = check_stage_a_hbm_budget("b200", "stage1", 4, 4, 2, use_ac=True, opt_name="tpu_muon")
    assert lim_b200 == 172.8
    _, _, lim_g4 = check_stage_a_hbm_budget("rtx_pro_6000", "stage1", 4, 4, 2, use_ac=True, opt_name="tpu_muon")
    assert lim_g4 == 86.4
    with pytest.raises(ValueError, match="unsupported hw_label"):
        check_stage_a_hbm_budget("tpu_v7x", "stage1", 4, 4, 2, use_ac=True)


if __name__ == "__main__":
    test_p3_fullscreen_mix_60_25_15()
    test_p3_grpo_group_full_view_offline_ref_keys()
    test_p4_ground_cascade_multi_cluster_nms_and_cli_wired()
    test_p2_foveafocus_pad_128()
    test_p4_single_stage_eval_and_grpo_iz_autodetect_code()
    test_w2_swarm_critical_regressions()
    test_w4_swarm_critical_high_regressions()
    print("ALL test_v11_audit_regressions TESTS PASSED")
