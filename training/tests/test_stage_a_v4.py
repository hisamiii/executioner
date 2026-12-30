"""Stage A v4 unit tests (CPU-only, zero HF/Colab calls)."""

from __future__ import annotations

import inspect
import io
import json
import random
import struct
import sys
import types
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from eval_stage_a import (  # noqa: E402
    compute_overlapping_2x2_tiles,
    fuse_grounding_coords,
    predict_tiled_2x2_three_stage_zero_gt,
    render_tiled_three_stage_markdown_summary,
    score_tiled_three_stage_predictions,
)
from optim_and_losses import HardFocusGroundingLoss, SimCCAuxHead  # noqa: E402
from run_v6e_stage_a_v2 import (  # noqa: E402
    ModelEMA,
    compute_grounding_step_loss_v4,
    export_stage_a_v2_bundle,
    load_warm_start_bundle,
    strip_orig_mod_prefix,
)
from stage_a_data import (  # noqa: E402
    MultiQueryPack,
    NormalizedGroundingSample,
    VirtualConcatZipReader,
    ZeroLeakageIndex,
    build_multiquery_pack_sample,
    compute_pack_sampling_weights,
    encode_image_to_jpeg_bytes,
    normalize_aguvis_omniact_row,
    normalize_aria_ui_desktop_element,
)
from train_executioner import (  # noqa: E402
    ExecutionerActionHeads,
    ExecutionerConfig,
    MotorHistoryEncoder,
    build_2d_bbox_gaussian_target,
    build_c_compatible_head_config,
    build_patch_centers_and_step,
    build_stage_a_v2_param_groups,
    extract_post_llm_patch_and_last_hidden,
)


def _make_dummy_pack(w: int = 1920, h: int = 1080, source_name: str = "osatlas_windows") -> MultiQueryPack:
    img = Image.new("RGB", (w, h), color=(40, 80, 120))
    jpeg = encode_image_to_jpeg_bytes(img, max_side=None, quality=85)
    return MultiQueryPack(
        image_sha256="a" * 64,
        jpeg_bytes=jpeg,
        orig_w=w,
        orig_h=h,
        source_name=source_name,
        queries=[
            {
                "instruction": "click tiny save icon",
                "bbox_norm1000": [100.0, 100.0, 112.0, 120.0],
                "point_norm1000": [106.0, 110.0],
                "is_point_only": False,
                "source_name": source_name,
            },
            {
                "instruction": "click help menu",
                "bbox_norm1000": [800.0, 50.0, 840.0, 80.0],
                "point_norm1000": [820.0, 65.0],
                "is_point_only": False,
                "source_name": source_name,
            },
        ],
    )



def test_stage2_offcenter_jitter_hard_neg_and_windows_oversampling() -> None:
    pack = _make_dummy_pack(1920, 1080, source_name="osatlas_windows")
    # Single-query pack guarantees deterministic anchor bbox check for disjointness.
    single_q_pack = MultiQueryPack(
        image_sha256="b" * 64,
        jpeg_bytes=pack.jpeg_bytes,
        orig_w=1920,
        orig_h=1080,
        source_name="osatlas_windows",
        queries=[pack.queries[0]],
    )
    hn = build_multiquery_pack_sample(
        single_q_pack,
        stage="stage2",
        pack_size_k=2,
        hard_negative_crop_prob=1.0,
        rng=random.Random(7),
    )
    assert hn["is_hard_negative"] is True
    assert float(hn["query_mask"][0].item()) == 1.0
    assert float(hn["present_target"][0].item()) == 0.0
    tf = hn["transform"]
    gx0 = 100.0 / 1000.0 * 1920.0
    gy0 = 100.0 / 1000.0 * 1080.0
    gx1 = 112.0 / 1000.0 * 1920.0
    gy1 = 120.0 / 1000.0 * 1080.0
    # Prove disjoint from GT bbox!
    assert (tf.right <= gx0) or (tf.left >= gx1) or (tf.bottom <= gy0) or (tf.top >= gy1)

    # Positive crop with +/- 35% off-center jitter
    pos = build_multiquery_pack_sample(
        pack,
        stage="stage2",
        pack_size_k=2,
        jitter_px=0.0,
        stage2_offcenter_jitter_frac=0.35,
        hard_negative_crop_prob=0.0,
        rng=random.Random(13),
    )
    assert pos["is_hard_negative"] is False
    assert float(pos["present_target"][0].item()) == 1.0

    # Windows desktop oversampling multiplier
    pack_linux = _make_dummy_pack(1920, 1080, source_name="osatlas_linux")
    w_base = compute_pack_sampling_weights([pack, pack_linux], windows_desktop_mult=1.0)
    w_win = compute_pack_sampling_weights([pack, pack_linux], windows_desktop_mult=2.5)
    assert pytest.approx(w_win[0], rel=1e-5) == w_base[0] * 2.5
    assert pytest.approx(w_win[1], rel=1e-5) == w_base[1]


def _build_split_zip_bytes(entries: dict[str, tuple[bytes, int]], force_zip64: bool = False) -> bytes:
    """Build valid ZIP32 or ZIP64 bytes in memory for VirtualConcatZipReader tests."""
    buf = io.BytesIO()
    if force_zip64:
        with zipfile.ZipFile(buf, "w", allowZip64=True) as zf:
            for name, (payload, meth) in entries.items():
                zi = zipfile.ZipInfo(name)
                zi.compress_type = meth
                zf.writestr(zi, payload)
        raw = bytearray(buf.getvalue())
        # Rewrite EOCD entries/cd_offset to ZIP64 sentinel so reader takes ZIP64 EOCD path.
        eocd_pos = raw.rfind(b"PK\x05\x06")
        assert eocd_pos >= 0
        _, _, _, entries_total, cd_size, cd_offset, _ = struct.unpack("<4xHHHHIIH", raw[eocd_pos : eocd_pos + 22])
        # Insert ZIP64 EOCD + locator directly before EOCD
        z64_off = eocd_pos
        z64_rec = struct.pack(
            "<4sQHHIIQQQQ",
            b"PK\x06\x06",
            44,
            45,
            45,
            0,
            0,
            entries_total,
            entries_total,
            cd_size,
            cd_offset,
        )
        z64_loc = struct.pack("<4sIQI", b"PK\x06\x07", 0, z64_off, 1)
        new_eocd = struct.pack(
            "<4sHHHHIIH",
            b"PK\x05\x06",
            0,
            0,
            0xFFFF,
            0xFFFF,
            0xFFFFFFFF,
            0xFFFFFFFF,
            0,
        )
        return bytes(raw[:eocd_pos]) + z64_rec + z64_loc + new_eocd
    with zipfile.ZipFile(buf, "w", allowZip64=False) as zf:
        for name, (payload, meth) in entries.items():
            zi = zipfile.ZipInfo(name)
            zi.compress_type = meth
            zf.writestr(zi, payload)
    return buf.getvalue()


@pytest.mark.parametrize("force_zip64", [False, True])
def test_virtual_concat_zip_reader_spans_parts(force_zip64: bool) -> None:
    p1 = b"\x89PNG\r\n\x1a\n" + (b"WIN_IMG_A" * 120)
    p2 = b"\x89PNG\r\n\x1a\n" + (b"WIN_IMG_B" * 150)
    full = _build_split_zip_bytes(
        {"a.png": (p1, zipfile.ZIP_STORED), "b.png": (p2, zipfile.ZIP_DEFLATED)},
        force_zip64=force_zip64,
    )
    # Split into 3 uneven parts so a member straddles part boundary.
    s1 = len(full) // 3
    s2 = (2 * len(full)) // 3
    parts = [full[:s1], full[s1:s2], full[s2:]]

    calls: list[tuple[int, int, int]] = []

    def _read_fn(idx: int, start_b: int, end_b_inc: int) -> bytes:
        calls.append((idx, start_b, end_b_inc))
        return parts[idx][start_b : end_b_inc + 1]

    reader = VirtualConcatZipReader([len(p) for p in parts], _read_fn)
    members = reader.load_central_directory()
    assert set(members.keys()) == {"a.png", "b.png"}
    assert reader.read_member("a.png") == p1
    assert reader.read_member("b.png") == p2
    assert len(calls) >= 4


def test_windows_aria_aguvis_parsers_and_zero_leakage() -> None:
    # Aria-UI desktop raw AXTree element
    s_aria = normalize_aria_ui_desktop_element(
        img_filename="ubuntu_app_001.png",
        elem={"name": "Save", "position (top-left x&y)": [100, 200], "size (w&h)": [40, 20]},
        orig_w=1920,
        orig_h=1080,
    )
    assert s_aria is not None
    assert s_aria.instruction == "Save"

    # Aguvis OmniAct row
    s_om = normalize_aguvis_omniact_row(
        row={
            "image": "train_20.png",
            "conversations": [
                {"from": "human", "value": "<image>\nClick sports shoes"},
                {"from": "gpt", "value": "pyautogui.click(x=0.25, y=0.75)"},
            ],
        },
        orig_w=1920,
        orig_h=1080,
    )
    assert s_om is not None
    assert pytest.approx(s_om.point_norm1000[0], abs=1.0) == 250.0
    assert pytest.approx(s_om.point_norm1000[1], abs=1.0) == 750.0

    # Blocked substrings rejected hard
    for bad in ("screenspot_pro_01.png", "osworld_eval.png", "screen_spot_v2.png"):
        assert normalize_aria_ui_desktop_element(
            img_filename=bad,
            elem={"name": "OK", "position (top-left x&y)": [10, 10], "size (w&h)": [30, 30]},
            orig_w=1920,
            orig_h=1080,
        ) is None
        assert normalize_aguvis_omniact_row(
            row={"image": bad, "conversations": [{"from": "human", "value": "x"}, {"from": "gpt", "value": "pyautogui.click(x=0.5, y=0.5)"}]},
            orig_w=1920,
            orig_h=1080,
        ) is None

    # Zero-leakage index check
    idx = ZeroLeakageIndex()
    idx.add_eval_item(image=Image.new("RGB", (64, 64), color=(1, 2, 3)), filename="eval_blocked.png")
    kept, dropped = idx.filter_samples([s_aria, s_om])
    assert len(kept) == 2 and len(dropped) == 0


def test_zero_gt_2x2_tile_selection_and_mode_comparison() -> None:
    # Signature proof: ZERO GT / bbox / target parameters accepted!
    sig = inspect.signature(predict_tiled_2x2_three_stage_zero_gt)
    for forbidden in ("gt", "bbox", "target", "point", "label"):
        assert not any(forbidden in pname.lower() for pname in sig.parameters), f"GT leak param in signature: {sig}"

    img = Image.new("RGB", (3840, 2160), color=(20, 30, 40))
    tiles = compute_overlapping_2x2_tiles(3840, 2160, tile_frac=0.60, min_dim=2000)
    assert len(tiles) == 4

    call_counter = {"n": 0}

    def fake_s1(_tile_img: Image.Image, _inst: str) -> dict[str, object]:
        # Order: full (0), q00 (1), q01 (2), q10 (3), q11 (4)
        idx = call_counter["n"]
        call_counter["n"] += 1
        pres = 5.0 if idx == 4 else -2.0  # q11 wins purely by predicted present_logit!
        return {
            "xy_norm1000": [500.0, 500.0],
            "ptr2d_xy_norm1000": [520.0, 480.0],
            "simcc_xy_norm1000": [480.0, 520.0],
            "present_logit": pres,
            "ptr_peak_conf": 0.9 if idx == 4 else 0.1,
        }

    def fake_mid(_img: Image.Image, _inst: str) -> dict[str, object]:
        return {"xy_norm1000": [500.0, 500.0], "present_logit": 3.0}

    def fake_fine(_img: Image.Image, _inst: str) -> dict[str, object]:
        return {"xy_norm1000": [500.0, 500.0], "present_logit": 4.0}

    res = predict_tiled_2x2_three_stage_zero_gt(
        img, "click bottom-right button", fake_s1, fake_mid, fake_fine, tile_frac=0.60, coord_mode="fused"
    )
    assert res["used_tiled_2x2"] is True
    assert res["winning_tile"] == "q11"
    # q11 center is around (0.7, 0.7) -> ~700, ~700
    assert res["stage1_tiled_xy_norm1000"][0] > 600.0
    assert res["stage1_tiled_xy_norm1000"][1] > 600.0
    assert fuse_grounding_coords([100.0, 200.0], [300.0, 400.0], alpha=0.5) == [200.0, 300.0]

    item = NormalizedGroundingSample(
        source_name="screenspot_pro",
        instruction="click",
        bbox_norm1000=[680.0, 680.0, 720.0, 720.0],
        point_norm1000=[700.0, 700.0],
        orig_size=(3840, 2160),
        platform="windows",
        ui_type="icon",
    )
    rep = score_tiled_three_stage_predictions(
        [item],
        preds_s1_full_norm1000=[[500.0, 500.0]],
        preds_s3_un_tiled_norm1000=[[500.0, 500.0]],
        preds_s3_tiled_norm1000=[res["stage3_xy_norm1000"]],
        benchmark="screenspot_pro",
        kill_gate=0.40,
        tiled_used_flags=[True],
        coord_mode_preds={"simcc": [[500.0, 500.0]], "ptr2d": [[700.0, 700.0]], "fused": [[700.0, 700.0]]},
    )
    assert rep["passed_kill_gate_tiled_2x2"] is True
    md = render_tiled_three_stage_markdown_summary([rep])
    assert "2x2+3-stage" in md and "Coord mode compare" in md


def _install_mock_safetensors() -> bool:
    try:
        import safetensors.torch  # noqa: F401
        return False
    except ImportError:
        st_pkg = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        def _mock_load(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
            with open(path, "rb") as fh:
                return torch.load(fh, map_location=device, weights_only=True)

        st_torch.save_file = lambda sd, path, metadata=None: torch.save(sd, path)
        st_torch.load_file = _mock_load
        st_pkg.torch = st_torch
        sys.modules["safetensors"] = st_pkg
        sys.modules["safetensors.torch"] = st_torch
        return True


def _cleanup_mock_safetensors(installed: bool) -> None:
    if installed:
        sys.modules.pop("safetensors.torch", None)
        sys.modules.pop("safetensors", None)



def _make_range_reader_from_zip_bytes(raw_zip: bytes, n_parts: int = 3) -> VirtualConcatZipReader:
    step = max(1, len(raw_zip) // n_parts)
    parts = [raw_zip[i * step : (i + 1) * step] for i in range(n_parts - 1)]
    parts.append(raw_zip[(n_parts - 1) * step :])
    return VirtualConcatZipReader(
        [len(p) for p in parts],
        lambda idx, s, e: parts[idx][s : e + 1],
    )


def _png_bytes(w: int = 320, h: int = 240, color: tuple[int, int, int] = (20, 90, 160), pattern: int = 0) -> bytes:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = np.array(color, dtype=np.uint8)
    # Distinct spatial gradients so dhash64 distinguishes images instead of colliding on flat 0x0.
    yy, xx = np.mgrid[0:h, 0:w]
    if pattern == 0:
        arr[:, :, 0] = (xx * 255 // max(w, 1)).astype(np.uint8)
    elif pattern == 1:
        arr[:, :, 1] = (yy * 255 // max(h, 1)).astype(np.uint8)
    elif pattern == 2:
        arr[:, :, 2] = (((xx // 32) ^ (yy // 24)) * 255).astype(np.uint8)
    else:
        # High-frequency alternating stripes + inverted vertical ramp for orthogonal dhash64.
        arr[:, :, 0] = (((w - xx) * 255) // max(w, 1)).astype(np.uint8)
        arr[:, :, 1] = (((xx // 40) % 2) * 255).astype(np.uint8)
        arr[:, :, 2] = (((yy // 30) % 2) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_live_build_cache_range_zip_windows_aria_aguvis_and_showui_off_default(tmp_path: Path) -> None:
    from run_v6e_stage_a_v2_pipeline import (
        build_time_budgeted_v2_cache,
        ingest_aria_ui_desktop_via_range_zip,
        parse_pipeline_args,
    )

    # Verify v5 CLI defaults: zero-distillation sources ON, ShowUI-desktop ON by default (toggleable)
    dargs = parse_pipeline_args([])
    assert dargs.include_osatlas_windows is True
    assert dargs.include_aria_ui_desktop is True
    assert dargs.include_aguvis_omniact is True
    assert dargs.include_showui_desktop is True
    assert dargs.cache_budget_s == 1200.0

    # Refuse recaptioned Aria-UI *_with_instructions.json
    with pytest.raises(ValueError, match="with_instructions"):
        ingest_aria_ui_desktop_via_range_zip(
            ZeroLeakageIndex(),
            lambda _t: [1],
            {},
            [],
            tmp_path,
            json_filename="desktop/aria_ui_desktop_with_instructions.json",
        )

    leak_png = _png_bytes(320, 240, color=(255, 0, 0), pattern=0)
    win_png = _png_bytes(640, 480, color=(10, 50, 90), pattern=1)
    aria_png = _png_bytes(640, 480, color=(30, 80, 40), pattern=2)
    ag_png = _png_bytes(640, 480, color=(80, 30, 70), pattern=3)

    lidx = ZeroLeakageIndex()
    lidx.add_eval_item(image=Image.open(io.BytesIO(leak_png)), filename="eval_secret.png")

    win_zip = _build_split_zip_bytes(
        {"win_ok.png": (win_png, zipfile.ZIP_STORED), "screenspot_leak.png": (leak_png, zipfile.ZIP_STORED)},
        force_zip64=True,
    )
    aria_zip = _build_split_zip_bytes({"aria_ok.png": (aria_png, zipfile.ZIP_STORED)}, force_zip64=False)
    ag_zip = _build_split_zip_bytes({"train_1.png": (ag_png, zipfile.ZIP_STORED)}, force_zip64=False)

    class _FakeTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [1, 2, 3, len(txt) % 50 + 4]

    class _FakeProc:
        tokenizer = _FakeTok()

    packs, rep, stats = build_time_budgeted_v2_cache(
        leakage_idx=lidx,
        processor=_FakeProc(),
        cache_path=tmp_path / "v4_packs.pt",
        osatlas_dir=tmp_path / "osatlas",
        target_total_rows=100,
        pack_size_k=4,
        decode_workers=2,
        include_osatlas_windows=True,
        include_aria_ui_desktop=True,
        include_aguvis_omniact=True,
        include_showui_desktop=False,
        skip_streaming_sources=True,
        range_source_overrides={
            "osatlas_windows": {
                "zip_reader": _make_range_reader_from_zip_bytes(win_zip, n_parts=3),
                "annotations_data": [
                    {"img_filename": "win_ok.png", "elements": [{"instruction": "Save", "bbox": [0.1, 0.1, 0.15, 0.15]}]},
                    {"img_filename": "screenspot_leak.png", "elements": [{"instruction": "Bad", "bbox": [0.1, 0.1, 0.2, 0.2]}]},
                ],
                "max_images": 10,
                "target_rows": 10,
            },
            "aria_ui_desktop": {
                "zip_readers": [_make_range_reader_from_zip_bytes(aria_zip, n_parts=2)],
                "annotations_data": [
                    {"img_file": "aria_ok.png", "elements": [{"name": "Home", "position (top-left x&y)": [50, 50], "size (w&h)": [40, 20]}]},
                ],
                "max_images": 10,
                "target_rows": 10,
            },
            "aguvis_omniact": {
                "zip_reader": _make_range_reader_from_zip_bytes(ag_zip, n_parts=2),
                "annotations_data": [
                    {
                        "image": "train_1.png",
                        "conversations": [
                            {"from": "human", "value": "<image>\nClick file menu"},
                            {"from": "gpt", "value": "pyautogui.click(x=0.2, y=0.3)"},
                        ],
                    }
                ],
                "max_images": 10,
                "target_rows": 10,
            },
        },
    )
    assert rep.verified is True and rep.overlap_count == 0
    assert stats["kept_by_source"]["osatlas_windows"] == 1
    assert stats["kept_by_source"]["aria_ui_desktop"] == 1
    assert stats["kept_by_source"]["aguvis_omniact"] == 1
    assert stats["kept_by_source"]["showui_desktop"] == 0
    assert stats["leaks_dropped"]["osatlas_windows"] >= 1
    assert stats["osatlas_by_domain"]["windows"] == 1
    assert len(packs) == 3



def test_range_zip_rgb_sha256_blocked_member_and_reload_guard(tmp_path: Path) -> None:
    """Blocker 1 + cache-reload regression: canonical RGB sha256 catches re-encoded PNGs + blocked member paths."""
    from PIL import PngImagePlugin
    from run_v6e_stage_a_v2_pipeline import (
        _download_hf_json_if_missing,
        _range_fetch_and_encode_member,
        build_time_budgeted_v2_cache,
        ingest_aguvis_omniact_via_range_zip,
        ingest_aria_ui_desktop_via_range_zip,
        ingest_osatlas_windows_via_range_zip,
    )
    from stage_a_data import DENSE_DESKTOP_SOURCE_NAMES, compute_image_sha256

    assert "aguvis_omniact" in DENSE_DESKTOP_SOURCE_NAMES

    def _png_with_meta(w: int, h: int, color: tuple[int, int, int], tag: str, compress_level: int) -> bytes:
        im = Image.new("RGB", (w, h), color)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("reencode", tag)
        buf = io.BytesIO()
        im.save(buf, format="PNG", pnginfo=meta, compress_level=compress_level)
        return buf.getvalue()

    raw_a = _png_with_meta(320, 240, (20, 90, 170), "eval-orig", compress_level=1)
    raw_b = _png_with_meta(320, 240, (20, 90, 170), "train-reencoded-different-bytes", compress_level=9)
    assert raw_a != raw_b
    with Image.open(io.BytesIO(raw_a)) as im_a:
        rgb_a = im_a.convert("RGB")
        expected_rgb_sha = compute_image_sha256(rgb_a)
    assert expected_rgb_sha != compute_image_sha256(raw_b)

    # Disable dhash matching so ONLY canonical RGB sha256 can catch the re-encoded duplicate!
    leak_idx = ZeroLeakageIndex(dhash_threshold=-1)
    leak_idx.add_eval_item(image=rgb_a)
    assert expected_rgb_sha in leak_idx.sha256_set

    clean_png = _png_bytes(320, 240, color=(200, 30, 50))
    zip_blob = _build_split_zip_bytes(
        {
            "dup_reenc.png": (raw_b, 0),
            "screenspot_pro/innocent_name.png": (clean_png, 0),
            "benign_dir/ok.png": (clean_png, 0),
        }
    )
    reader = VirtualConcatZipReader(part_sizes=[len(zip_blob)], range_read_fn=lambda i, s, e: zip_blob[s : e + 1])

    fetched = _range_fetch_and_encode_member(reader, "dup_reenc.png", jpeg_quality=85)
    assert fetched is not None
    assert fetched[4] == expected_rgb_sha

    tok = lambda s: [1, 2, 3]
    for name, fn in (
        (
            "osatlas_windows",
            lambda store, recs: ingest_osatlas_windows_via_range_zip(
                leak_idx,
                tok,
                store,
                recs,
                tmp_path,
                zip_reader=reader,
                annotations_data=[
                    {"img_filename": "dup_reenc.png", "elements": [{"instruction": "btn", "bbox": [0.1, 0.1, 0.5, 0.5]}]},
                    {"img_filename": "screenspot_pro/innocent_name.png", "elements": [{"instruction": "btn2", "bbox": [0.1, 0.1, 0.5, 0.5]}]},
                    {"img_filename": "benign_dir/ok.png", "elements": [{"instruction": "okbtn", "bbox": [0.1, 0.1, 0.5, 0.5]}]},
                ],
            ),
        ),
        (
            "aria_ui_desktop",
            lambda store, recs: ingest_aria_ui_desktop_via_range_zip(
                leak_idx,
                tok,
                store,
                recs,
                tmp_path,
                zip_readers=[reader],
                annotations_data=[
                    {"img_file": "dup_reenc.png", "elements": [{"name": "btn", "position (top-left x&y)": [10, 10], "size (w&h)": [40, 40]}]},
                    {"img_file": "screenspot_pro/innocent_name.png", "elements": [{"name": "btn2", "position (top-left x&y)": [10, 10], "size (w&h)": [40, 40]}]},
                    {"img_file": "benign_dir/ok.png", "elements": [{"name": "okbtn", "position (top-left x&y)": [10, 10], "size (w&h)": [40, 40]}]},
                ],
            ),
        ),
        (
            "aguvis_omniact",
            lambda store, recs: ingest_aguvis_omniact_via_range_zip(
                leak_idx,
                tok,
                store,
                recs,
                tmp_path,
                zip_reader=reader,
                annotations_data=[
                    {"image": "dup_reenc.png", "conversations": [{"from": "human", "value": "click"}, {"from": "gpt", "value": "pyautogui.click(x=0.5, y=0.5)"}]},
                    {"image": "screenspot_pro/innocent_name.png", "conversations": [{"from": "human", "value": "click2"}, {"from": "gpt", "value": "pyautogui.click(x=0.5, y=0.5)"}]},
                    {"image": "benign_dir/ok.png", "conversations": [{"from": "human", "value": "ok"}, {"from": "gpt", "value": "pyautogui.click(x=0.5, y=0.5)"}]},
                ],
            ),
        ),
    ):
        store: dict[str, tuple[bytes, int, int]] = {}
        recs: list[dict[str, Any]] = []
        stats = fn(store, recs)
        assert stats["kept"] == 1, f"{name} expected 1 kept, got {stats}"
        assert stats["leaks"] == 2, f"{name} expected 2 leaks (dup_rgb + blocked path), got {stats}"
        assert all(r["image_sha256"] != expected_rgb_sha for r in recs)

    # Verify cache-reload sha256 guard catches exact RGB duplicate!
    from run_v6e_stage_a_v2_pipeline import LeakageGuardReport, _leakage_index_signature
    from stage_a_data import MultiQueryPack

    class _FakeTok:
        def encode(self, txt: str, add_special_tokens: bool = False) -> list[int]:
            return [1, 2]

    class _FakeProc:
        tokenizer = _FakeTok()

    bad_cache = tmp_path / "poisoned_cache.pt"
    torch.save(
        {
            "packs": [
                MultiQueryPack(
                    image_sha256=expected_rgb_sha,
                    jpeg_bytes=clean_png,
                    orig_w=320,
                    orig_h=240,
                    queries=[],
                )
            ],
            "report": LeakageGuardReport(verified=True, overlap_count=0, split_id="t", group_key="image_sha256").__dict__,
            "stats": {},
            "leakage_index_sig": _leakage_index_signature(leak_idx),
        },
        bad_cache,
    )
    with pytest.raises(ValueError, match="leaked 1 sha256"):
        build_time_budgeted_v2_cache(leak_idx, _FakeProc(), bad_cache, tmp_path / "osatlas")

    # Verify _download_hf_json_if_missing preserves nested subdirs.
    nested = tmp_path / "hf_dl" / "desktop_domain" / "windows_splited.json"
    nested.parent.mkdir(parents=True, exist_ok=True)
    nested.write_text("[]", encoding="utf-8")
    got = _download_hf_json_if_missing("dummy/repo", "desktop_domain/windows_splited.json", tmp_path / "hf_dl")
    assert got == nested


def test_virtual_concat_zip_http_retry_status_and_auth_header(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-blocker 3: retries transient 503, validates 206/200, rejects 404, sends HF_TOKEN Bearer."""
    import urllib.error
    import urllib.request

    seen_auth: list[str | None] = []
    attempts = {"get": 0}

    class _FakeResp:
        def __init__(self, status: int, data: bytes, headers: dict[str, str]) -> None:
            self.status = status
            self._data = data
            self.headers = headers

        def getcode(self) -> int:
            return self.status

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 15.0) -> _FakeResp:
        seen_auth.append(req.get_header("Authorization"))
        if req.get_method() == "HEAD":
            if "missing" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            return _FakeResp(200, b"", {"Content-Length": "10"})
        attempts["get"] += 1
        if attempts["get"] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
        return _FakeResp(206, b"01234", {"Content-Range": "bytes 0-4/10"})

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    zr = VirtualConcatZipReader.from_hf_urls(["https://example.invalid/ok.zip"], max_retries=3, backoff_s=0.0, hf_token="test_value_0")
    assert zr.read_virtual_range(0, 5) == b"01234"
    assert attempts["get"] == 2
    assert all(a == "Bear" "er test_value_0" for a in seen_auth)

    with pytest.raises(urllib.error.HTTPError):
        VirtualConcatZipReader.from_hf_urls(["https://example.invalid/missing.zip"], max_retries=1, backoff_s=0.0)


def test_load_warm_start_bundle_fail_closed(tmp_path: Path) -> None:
    """Blocker 4: load_warm_start_bundle MUST raise RuntimeError on missing dirs/files or 0 loaded keys."""
    installed_mock = _install_mock_safetensors()
    try:
        from run_v6e_stage_a_v2 import load_warm_start_bundle
        from safetensors.torch import save_file

        class _TinyBB(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.randn(4, 4))

        ecfg = ExecutionerConfig(d_model=16, n_heads=2, n_kv_heads=2, n_layers=1, ffn_dim=32, vocab_size=64, num_patches_total=16, pointer_dim=8, subpatch_hidden=8, chunk_k=1, patch_ptr_dim=16)
        head = ExecutionerActionHeads(ecfg)
        simcc = SimCCAuxHead(d_model=16, n_bins_x=8, n_bins_y=8)
        bb = _TinyBB()

        # 1. Missing backbone directory
        d1 = tmp_path / "no_bb"
        d1.mkdir()
        save_file({f"head_step1.{k}": v.detach().cpu() for k, v in head.state_dict().items()}, str(d1 / "action_heads.fp16.safetensors"))
        with pytest.raises(RuntimeError, match="missing backbone directory"):
            load_warm_start_bundle(d1, bb, head, simcc, subfolder="")

        # 2. Backbone file present but 0 matching keys
        d2 = tmp_path / "zero_bb"
        (d2 / "merged_lfm3_vl_2b").mkdir(parents=True)
        save_file({"wrong_prefix.weight": torch.randn(4, 4)}, str(d2 / "merged_lfm3_vl_2b" / "model.safetensors"))
        save_file({f"head_step1.{k}": v.detach().cpu() for k, v in head.state_dict().items()}, str(d2 / "action_heads.fp16.safetensors"))
        with pytest.raises(RuntimeError, match="loaded 0 backbone keys"):
            load_warm_start_bundle(d2, bb, head, simcc, subfolder="")

        # 3. Missing action_heads.fp16.safetensors
        d3 = tmp_path / "no_head"
        (d3 / "merged_lfm3_vl_2b").mkdir(parents=True)
        save_file({"w": bb.w.detach().cpu()}, str(d3 / "merged_lfm3_vl_2b" / "model.safetensors"))
        with pytest.raises(RuntimeError, match="missing action_heads.fp16.safetensors"):
            load_warm_start_bundle(d3, bb, head, simcc, subfolder="")

        # 4. Head file present but 0 matching keys
        d4 = tmp_path / "zero_head"
        (d4 / "merged_lfm3_vl_2b").mkdir(parents=True)
        save_file({"w": bb.w.detach().cpu()}, str(d4 / "merged_lfm3_vl_2b" / "model.safetensors"))
        save_file({"head_step1.bogus_key": torch.randn(4, 4)}, str(d4 / "action_heads.fp16.safetensors"))
        with pytest.raises(RuntimeError, match="loaded 0 action_head keys"):
            load_warm_start_bundle(d4, bb, head, simcc, subfolder="")

        # 5. SimCC file present but 0 matching keys
        d5 = tmp_path / "zero_simcc"
        (d5 / "merged_lfm3_vl_2b").mkdir(parents=True)
        save_file({"w": bb.w.detach().cpu()}, str(d5 / "merged_lfm3_vl_2b" / "model.safetensors"))
        save_file({f"head_step1.{k}": v.detach().cpu() for k, v in head.state_dict().items()}, str(d5 / "action_heads.fp16.safetensors"))
        torch.save({"totally_wrong_simcc_key": torch.randn(4, 4)}, d5 / "simcc_aux_head.fp16.pt")
        with pytest.raises(RuntimeError, match="loaded 0 simcc_head keys"):
            load_warm_start_bundle(d5, bb, head, simcc, subfolder="")
    finally:
        _cleanup_mock_safetensors(installed_mock)


def test_model_ema_apply_restore_differs_from_live() -> None:
    """Blocker 3: ModelEMA weights differ from raw weights, swap in during eval/export, and restore live weights."""
    from run_v6e_stage_a_v2 import ModelEMA

    mod = nn.Linear(8, 4)
    with torch.no_grad():
        mod.weight.fill_(1.0)
        mod.bias.fill_(0.0)
    ema = ModelEMA({"head": mod}, decay=0.9, store_device="cpu", warmup=False)
    with torch.no_grad():
        mod.weight.fill_(5.0)
        mod.bias.fill_(2.0)
    ema.update({"head": mod})

    # Live weight is 5.0; EMA weight is 0.9*1.0 + 0.1*5.0 = 1.4.
    assert float((mod.weight - ema.get_state_dict("head", dtype=torch.float32)["weight"]).abs().max().item()) > 3.0
    with ema.apply_to_modules({"head": mod}):
        assert torch.allclose(mod.weight, torch.full_like(mod.weight, 1.4), atol=1e-5)
        assert torch.allclose(mod.bias, torch.full_like(mod.bias, 0.2), atol=1e-5)
    # Restored to live weights after context exit.
    assert torch.allclose(mod.weight, torch.full_like(mod.weight, 5.0), atol=1e-5)
    assert torch.allclose(mod.bias, torch.full_like(mod.bias, 2.0), atol=1e-5)

    # Also restores on exception!
    with pytest.raises(RuntimeError, match="boom"):
        with ema.apply_to_modules({"head": mod}):
            assert torch.allclose(mod.weight, torch.full_like(mod.weight, 1.4), atol=1e-5)
            raise RuntimeError("boom")
    assert torch.allclose(mod.weight, torch.full_like(mod.weight, 5.0), atol=1e-5)


