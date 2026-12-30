#!/usr/bin/env python3
"""CPU-only unit tests for Phase 1 open high-res desktop data ingestion, leakage index v2,
#698 gate-2 defensive notes, and honest shared-prefix FLOP/HBM accounting."""

from __future__ import annotations

import io
import json
import math
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parent.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import run_v6e_stage_a_v2 as v2  # noqa: E402
import run_v6e_stage_a_v2_pipeline as pl  # noqa: E402
import stage_a_data as sad  # noqa: E402
import train_executioner as te  # noqa: E402


def _rich_image(w: int = 512, h: int = 512, seed: int = 7) -> Image.Image:
    """Create a structured multi-quadrant image with unique seed-dependent patterns per quadrant."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    # Stamp distinct seed-dependent colored rectangles/blocks inside each quadrant so
    # both full-image and quadrant perceptual hashes are unique across seeds & quadrants.
    for qy in (0, h // 2):
        for qx in (0, w // 2):
            for _ in range(18):
                bw = int(rng.integers(max(4, w // 24), max(8, w // 6)))
                bh = int(rng.integers(max(4, h // 24), max(8, h // 6)))
                bx = int(rng.integers(qx, max(qx + 1, qx + w // 2 - bw)))
                by = int(rng.integers(qy, max(qy + 1, qy + h // 2 - bh)))
                col = rng.integers(0, 256, size=3, dtype=np.uint8)
                arr[by : min(qy + h // 2, by + bh), bx : min(qx + w // 2, bx + bw)] = col
    return Image.fromarray(arr, mode="RGB")


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_zip_reader(entries: dict[str, bytes]) -> sad.VirtualConcatZipReader:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for k, v in entries.items():
            zf.writestr(k, v)
    blob = buf.getvalue()
    return sad.VirtualConcatZipReader(part_sizes=[len(blob)], range_read_fn=lambda _i, s, e: blob[s : e + 1])


# ---------------------------------------------------------------------------
# 1. Aria-UI raw AT-SPI parsing & deprecated file rejection
# ---------------------------------------------------------------------------


def test_aria_ui_rejects_deprecated_and_strips_llm_fields(tmp_path: Path) -> None:
    tok = lambda s: [1, 2, len(s) % 10 + 3]

    # Deprecated broken mapping JSON MUST be rejected
    with pytest.raises(ValueError, match="deprecated"):
        pl.ingest_aria_ui_desktop_via_range_zip(
            sad.ZeroLeakageIndex(),
            tok,
            {},
            [],
            tmp_path,
            json_filename="desktop/aria_ui_desktop.json",
        )

    # Deprecated recaptioned JSON MUST be rejected (matching 'with_instructions')
    with pytest.raises(ValueError, match="with_instructions"):
        pl.ingest_aria_ui_desktop_via_range_zip(
            sad.ZeroLeakageIndex(),
            tok,
            {},
            [],
            tmp_path,
            json_filename="desktop/aria_ui_desktop_with_instructions.json",
        )

    # Raw element sanitizer keeps ONLY raw AT-SPI fields & strips LLM fields
    dirty_elem = {
        "tag": "push-button",
        "name": "Export PDF",
        "text": "",
        "class": "GtkButton",
        "description": "Export document as PDF",
        "position": [100, 200],
        "size": [80, 24],
        "element_caption": "LLM hallucinated caption",
        "instructions": ["LLM generated instruction 1", "LLM generated instruction 2"],
        "thought": "LLM thought trace",
    }
    clean = sad.strip_aria_ui_llm_fields(dirty_elem)
    assert "element_caption" not in clean
    assert "instructions" not in clean
    assert "thought" not in clean
    assert clean["name"] == "Export PDF"
    assert clean["position"] == [100, 200]
    assert clean["size"] == [80, 24]

    # Element with ONLY LLM fields and NO raw AT-SPI name/text/description MUST be dropped
    llm_only = {
        "tag": "push-button",
        "name": "",
        "text": "",
        "description": "",
        "position": [10, 10],
        "size": [40, 20],
        "element_caption": "Click the save button",
        "instructions": ["Save the file"],
    }
    assert sad.normalize_aria_ui_desktop_element("ubuntu_1.png", llm_only, 1920, 1080) is None

    # Approved fix_batch_2 filename accepted, and LLM fields stripped end-to-end
    im = _rich_image(640, 480, seed=11)
    zr = _make_zip_reader({"fix_ok.png": _png_bytes(im)})
    recs: list[dict] = []
    res = pl.ingest_aria_ui_desktop_via_range_zip(
        sad.ZeroLeakageIndex(),
        tok,
        {},
        recs,
        tmp_path,
        zip_readers=[zr],
        json_filename="desktop/aria_ui_desktop_fix_batch_2_with_instructions.json",
        annotations_data=[{"img_file": "fix_ok.png", "elements": [dirty_elem, llm_only]}],
    )
    assert res["kept"] == 1
    assert recs[0]["instruction"] == "Export PDF"
    assert recs[0]["source_name"] == "aria_ui_desktop"


# ---------------------------------------------------------------------------
# 2. GUI-360 deterministic UIA parser & ingestor
# ---------------------------------------------------------------------------


def test_gui360_uia_parser_and_ingestor(tmp_path: Path) -> None:
    # Policy guard: reject LLM grounding_resize / thought / non-screen_parsing splits
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        sad.assert_clean_dataset_split("vyokky/GUI-360", "processed_data/grounding_resize/training_data.json")
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        sad.assert_clean_dataset_split("vyokky/GUI-360", "train/trajectory_data.json")
    sad.assert_clean_dataset_split("vyokky/GUI-360", "processed_data/screen_parsing_train_resize/training_data.json")

    im = _rich_image(1920, 1080, seed=3)
    # Valid tiny icon control (dict rect) + LLM thought ignored
    c_ok_dict = {
        "control_text": "Insert PivotTable",
        "control_rect": {"left": 120, "top": 64, "right": 144, "bottom": 88},
        "control_type": "Button",
        "thought": "Should NEVER be used as instruction",
    }
    s1 = sad.normalize_gui360_uia_element("excel_01.png", c_ok_dict, 1920, 1080, image=im, min_crop_rgb_std=1.0)
    assert s1 is not None
    assert s1.instruction == "Insert PivotTable"
    assert s1.platform == "windows"
    assert s1.is_point_only is False
    assert math.isclose(s1.bbox_norm1000[0], 120.0 / 1920.0 * 1000.0, abs_tol=1e-3)

    # Valid control (list [l,t,r,b] rect)
    c_ok_list = {"control_text": "Wrap Text", "control_rect": [200, 60, 260, 84], "control_type": "CheckBox"}
    assert sad.normalize_gui360_uia_element("excel_01.png", c_ok_list, 1920, 1080) is not None

    # Rejected: too small (<4px), too large (>0.35 area), no deterministic label (thought only)
    assert sad.normalize_gui360_uia_element("x.png", {"control_text": "dot", "control_rect": [10, 10, 12, 12]}, 1920, 1080) is None
    assert sad.normalize_gui360_uia_element("x.png", {"control_text": "pane", "control_rect": [0, 0, 1900, 1000]}, 1920, 1080) is None
    assert sad.normalize_gui360_uia_element("x.png", {"thought": "only llm thought", "control_rect": [10, 10, 50, 30]}, 1920, 1080) is None

    # Rejected: blank crop (rgb_std == 0 < 3.0)
    blank = Image.new("RGB", (640, 480), color=(255, 255, 255))
    assert (
        sad.normalize_gui360_uia_element(
            "b.png",
            {"control_text": "ghost", "control_rect": [10, 10, 50, 30]},
            640,
            480,
            image=blank,
            min_crop_rgb_std=3.0,
        )
        is None
    )

    # End-to-end ingestor drops leaked image and respects min_res_max_dim
    img_dir = tmp_path / "gui360_imgs"
    img_dir.mkdir()
    ok_im = _rich_image(1440, 900, seed=5)
    leak_im = _rich_image(1440, 900, seed=9)
    small_im = _rich_image(800, 600, seed=13)
    ok_im.save(img_dir / "word_ok.png")
    leak_im.save(img_dir / "word_leak.png")
    small_im.save(img_dir / "word_small.png")

    lidx = sad.ZeroLeakageIndex()
    lidx.add_eval_item(image=leak_im, filename="eval_word.png")
    recs: list[dict] = []
    res = pl.ingest_gui360_uia_screen_parsing(
        lidx,
        lambda s: [1, len(s)],
        {},
        recs,
        tmp_path,
        images_dir=img_dir,
        annotations_data=[
            {"image": "word_ok.png", "uia_controls_info": [c_ok_dict, c_ok_list]},
            {"image": "word_leak.png", "uia_controls_info": [c_ok_dict]},
            {"image": "word_small.png", "uia_controls_info": [c_ok_dict]},
        ],
        min_res_max_dim=1280,
        min_crop_rgb_std=1.0,
    )
    assert res["kept"] == 2
    assert res["leaks"] == 1
    assert res["images_added"] == 1
    assert all(r["source_name"] == "gui360" for r in recs)


# ---------------------------------------------------------------------------
# 3. Jedi allowlist + hard blocklist + 1288x728 coord alignment + Writer/omniact
# ---------------------------------------------------------------------------


def test_blocklist_jedi_alignment_and_writer_omniact(tmp_path: Path) -> None:
    # Strictly excluded benchmark & closed-API repos MUST fail closed
    for repo, split in (
        ("ServiceNow/ui-vision", "annotations/all.json"),
        ("agent-studio/GroundUI-18K", "train.json"),
        ("MMInstruction/OSWorld-G", "test-00000-of-00001.parquet"),
        ("OpenGVLab/ScaleCUA-Data", "annotations/ubuntu.jsonl"),
        ("xlangai/Jedi", "datasets/os_layout/layout400k_claude.jsonl"),
        ("cckevinn/GUI-Actor-Data", "uground_bbox.json"),
        ("Writer/omniact", "test.json"),
        ("Writer/omniact", "val.json"),
    ):
        with pytest.raises(ValueError, match="POLICY VIOLATION"):
            sad.assert_clean_dataset_split(repo, split)

    # All 4 verified clean rule-based Jedi splits MUST pass
    assert len(sad.JEDI_CLEAN_RULE_BASED_SPLITS) == 4
    for _name, jp, ip in sad.JEDI_CLEAN_RULE_BASED_SPLITS:
        sad.assert_clean_dataset_split("xlangai/Jedi", jp)
        sad.assert_clean_dataset_split("xlangai/Jedi", ip)

    # Verify Qwen2.5-VL 1288x728 prompt-res coordinate alignment onto 1280x720 image
    im_1280 = _rich_image(1280, 720, seed=19)
    raw_png = _png_bytes(im_1280)
    row_ok = {
        "image": "slide_1.png",
        "conversations": [
            {"from": "system", "value": "The screen's resolution is 1288x728."},
            {"from": "human", "value": "<image>\nClick the title box."},
            {"from": "gpt", "value": '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [644, 364]}}\n</tool_call>'},
        ],
    }
    s_jedi = sad.parse_jedi_rule_based_row(row_ok, source_name="jedi_slide_v1_17k", image_bytes=raw_png)
    assert s_jedi is not None and s_jedi.is_point_only is True
    assert math.isclose(s_jedi.point_norm1000[0], 500.0, abs_tol=1e-2)
    assert math.isclose(s_jedi.point_norm1000[1], 500.0, abs_tol=1e-2)

    # Out-of-bounds prompt coordinate rejected
    row_oob = {
        "image": "slide_2.png",
        "conversations": [
            {"from": "system", "value": "The screen's resolution is 1288x728."},
            {"from": "human", "value": "<image>\nClick offscreen."},
            {"from": "gpt", "value": '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [2000, 364]}}\n</tool_call>'},
        ],
    }
    assert sad.parse_jedi_rule_based_row(row_oob, source_name="jedi_slide_v1_17k", image_bytes=raw_png) is None

    # Writer/omniact train.json loader rejects test split and normalizes train bboxes
    with pytest.raises(ValueError, match="POLICY VIOLATION"):
        sad.normalize_omniact_train_entry("om.png", {"elements": []}, 1920, 1080, split_name="test")

    om_dir = tmp_path / "omniact"
    om_dir.mkdir()
    _rich_image(1280, 720, seed=21).save(om_dir / "om_1.png")
    recs: list[dict] = []
    om_res = pl.ingest_writer_omniact_train(
        sad.ZeroLeakageIndex(),
        lambda s: [1, len(s)],
        {},
        recs,
        tmp_path,
        images_dir=om_dir,
        annotations_data=[
            {
                "image": "om_1.png",
                "platform": "macos",
                "elements": [{"instruction": "Close tab", "bbox": [100, 80, 124, 104]}],
            }
        ],
    )
    assert om_res["kept"] == 1
    assert recs[0]["source_name"] == "omniact_train"
    assert recs[0]["is_point_only"] is False


# ---------------------------------------------------------------------------
# 4. eval_leakage_index_v2: 3-hash + aHash + quadrant + pre-crop + generic names
# ---------------------------------------------------------------------------


def test_eval_leakage_index_v2_quadrant_dedup_and_roundtrip(tmp_path: Path) -> None:
    eval_im = _rich_image(512, 512, seed=42)
    idx = sad.ZeroLeakageIndex()
    idx.add_eval_item(image=eval_im, filename="screenspot_pro/blender/1.png")
    # Adding duplicate image MUST NOT duplicate stored uint64 hash entries
    idx.add_eval_item(image=eval_im, filename="screenspot_pro/blender/1.png")
    assert len(idx.dhashes) == 1
    assert len(idx.vdhashes) == 1
    assert len(idx.phashes) == 1
    assert len(idx.ahashes) == 1
    assert len(idx.quadrant_dhashes) == 4
    assert len(idx.quadrant_phashes) == 4
    assert len(idx.quadrant_ahashes) == 4

    # Generic basename `1.png` in a different parent folder MUST NOT false-positive
    unrelated_im = _rich_image(512, 512, seed=99)
    leaked_gen, _ = idx.check_sample(image=unrelated_im, filename="other_app/1.png")
    assert leaked_gen is False
    # Exact same parent/basename MUST match
    leaked_pfn, reason_pfn = idx.check_sample(image=unrelated_im, filename="blender/1.png")
    assert leaked_pfn is True and "parent_filename_match" in reason_pfn

    # Cropping ANY single quadrant from eval_im (resized/re-encoded!) MUST be caught
    for box in sad.compute_quadrant_boxes(eval_im.width, eval_im.height):
        q_crop = eval_im.crop(box).resize((384, 384), Image.Resampling.BICUBIC)
        leaked_q, reason_q = idx.check_sample(image=q_crop, filename="train_sub.png")
        assert leaked_q is True, f"missed cropped eval quadrant {box}"
        assert "quadrant" in reason_q or "match" in reason_q

    # Reverse direction: eval image is a cropped quadrant of a larger train image
    q_only_idx = sad.ZeroLeakageIndex()
    tl_crop = eval_im.crop((0, 0, 256, 256))
    q_only_idx.add_eval_item(image=tl_crop, filename="small_eval.png")
    leaked_rev, reason_rev = q_only_idx.check_sample(image=eval_im, filename="full_train.png")
    assert leaked_rev is True and "match" in reason_rev

    # Pre-crop leakage check inside normalize_mind2web_row catches leak BEFORE viewport crop
    tall_im = _rich_image(1280, 2400, seed=77)
    tall_buf = io.BytesIO()
    tall_im.save(tall_buf, format="PNG")
    m2w_idx = sad.ZeroLeakageIndex()
    m2w_idx.add_eval_item(image=tall_im, filename="eval_tall.png")
    m2w_row = {
        "action_uid": "uid_abc",
        "website": "example.com",
        "confirmed_task": "click button",
        "target_action_reprs": "CLICK",
        "screenshot": tall_buf.getvalue(),
        "pos_candidates": [{"tag": "button", "attributes": json.dumps({"bounding_box_rect": "100,2000,80,40"})}],
    }
    assert sad.normalize_mind2web_row(m2w_row, crop_tall_viewport=True, pre_crop_leakage_idx=m2w_idx) is None

    # Save/load v2 round-trip AND legacy v1 JSON compatibility
    v2_path = tmp_path / "eval_leakage_index_v2.json"
    idx.save(v2_path)
    idx_rt = sad.ZeroLeakageIndex.load(v2_path)
    assert idx_rt.version == 2
    assert len(idx_rt.quadrant_dhashes) == 4
    assert len(idx_rt.phashes) == 1
    assert idx_rt.check_sample(image=eval_im.crop((256, 256, 512, 512)), filename="x.png")[0] is True

    # Signature changes when v2 hashes differ
    sig1 = v2._leakage_index_signature(idx_rt)
    sig2 = v2._leakage_index_signature(q_only_idx)
    assert sig1["digest_sha256"] != sig2["digest_sha256"]

    # dhash_threshold=-1 cleanly disables ALL perceptual matching
    exact_only = sad.ZeroLeakageIndex(dhash_threshold=-1)
    exact_only.add_eval_item(image=eval_im, filename="e.png")
    shifted = Image.fromarray(np.clip(np.asarray(eval_im, dtype=np.int16) + 2, 0, 255).astype(np.uint8))
    assert exact_only.check_sample(image=shifted, filename="t.png")[0] is False
    assert exact_only.check_sample(image=eval_im, filename="t.png")[0] is True


# ---------------------------------------------------------------------------
# 5. Capped sampling weights + stage_a_v7_pro_desktop preset + --extra-wds-dir
# ---------------------------------------------------------------------------


def test_capped_sampling_weights_and_v7_preset_and_wds_loader(tmp_path: Path) -> None:
    jpeg = sad.encode_image_to_jpeg_bytes(_rich_image(128, 128, seed=1))
    big_web = sad.MultiQueryPack(
        image_sha256="a" * 64,
        jpeg_bytes=jpeg,
        orig_w=1920,
        orig_h=1080,
        source_name="uground",
        queries=[{"instruction": "big", "bbox_norm1000": [100.0, 100.0, 600.0, 600.0], "point_norm1000": [350.0, 350.0], "is_point_only": False}],
    )
    tiny_win = sad.MultiQueryPack(
        image_sha256="b" * 64,
        jpeg_bytes=jpeg,
        orig_w=3840,
        orig_h=2160,
        source_name="osatlas_windows",
        queries=[
            {"instruction": f"icon_{i}", "bbox_norm1000": [10.0, 10.0, 14.0, 14.0], "point_norm1000": [12.0, 12.0], "is_point_only": False}
            for i in range(8)
        ],
    )
    w_uncapped = sad.compute_pack_sampling_weights(
        [big_web, tiny_win],
        small_weight_mult=3.0,
        dense_desktop_mult=2.0,
        windows_desktop_mult=2.0,
    )
    assert w_uncapped[1] / w_uncapped[0] > 10.0  # legacy compounding would be 14x!

    w_capped = sad.compute_pack_sampling_weights(
        [big_web, tiny_win],
        small_weight_mult=3.0,
        dense_desktop_mult=2.0,
        windows_desktop_mult=2.0,
        max_weight_ratio=3.0,
    )
    assert math.isclose(max(w_capped) / min(w_capped), 3.0, rel_tol=1e-6)

    # Preset CLI parsing (backward-compatible legacy vs opt-in stage_a_v7_pro_desktop)
    p_v7 = pl.parse_pipeline_args(["--data-preset", "stage_a_v7_pro_desktop"])
    assert p_v7.include_gui360_uia is True
    assert p_v7.include_writer_omniact is True
    assert p_v7.include_jedi_rule_based is True
    assert p_v7.include_showui_desktop is False
    assert p_v7.include_aguvis_omniact is False
    assert p_v7.max_pack_weight_ratio == 3.0
    assert p_v7.pack_k == 8
    assert p_v7.spatial_pack is True
    assert p_v7.osatlas_windows_target_rows == 250_000

    # Explicit CLI override wins over preset
    p_ov = pl.parse_pipeline_args(["--data-preset", "stage_a_v7_pro_desktop", "--pack-k", "6"])
    assert p_ov.pack_k == 6

    # WebDataset .tar shard loader (with leak drop + blocked source check)
    wds_dir = tmp_path / "pro_ui_wds"
    wds_dir.mkdir()
    ok_im = _rich_image(1280, 720, seed=31)
    leak_im = _rich_image(1280, 720, seed=32)
    tar_path = wds_dir / "img_00000.tar"
    with tarfile.open(tar_path, "w") as tf:
        for key, im, meta in (
            (
                "00001",
                ok_im,
                {
                    "source": "pro_ui_wds",
                    "platform": "linux",
                    "queries": [{"instruction": "extrude icon", "bbox_px": [10, 10, 28, 28], "ui_type": "icon"}],
                },
            ),
            (
                "00002",
                leak_im,
                {
                    "source": "pro_ui_wds",
                    "queries": [{"instruction": "leaked icon", "bbox_px": [10, 10, 28, 28]}],
                },
            ),
        ):
            img_b = _png_bytes(im)
            ti = tarfile.TarInfo(name=f"{key}.png")
            ti.size = len(img_b)
            tf.addfile(ti, io.BytesIO(img_b))
            jb = json.dumps(meta).encode("utf-8")
            tj = tarfile.TarInfo(name=f"{key}.json")
            tj.size = len(jb)
            tf.addfile(tj, io.BytesIO(jb))

    lidx = sad.ZeroLeakageIndex()
    lidx.add_eval_item(image=leak_im, filename="eval_secret.png")
    recs: list[dict] = []
    wds_res = pl.ingest_extra_wds_dir(wds_dir, lidx, lambda s: [1, len(s)], {}, recs, min_crop_rgb_std=1.0)
    assert wds_res["kept"] == 1
    assert wds_res["leaks"] == 1
    assert wds_res["images_added"] == 1
    assert recs[0]["source_name"] == "pro_ui_wds"


def test_track_c_pilot_200_wds_parquet_and_v1_leakage_fp() -> None:
    pilot_dir = TRAINING_DIR / "data_factory" / "out" / "pilot_200"
    v1_idx_path = TRAINING_DIR / "data" / "eval_leakage_index.json"
    if not pilot_dir.is_dir() or not v1_idx_path.is_file():
        pytest.skip("pilot_200 or eval_leakage_index.json not present")

    assert "pro_ui_synth_track_c" in sad.DENSE_DESKTOP_SOURCE_NAMES
    assert "pro_ui_real_linux_track_a" in sad.DENSE_DESKTOP_SOURCE_NAMES
    assert "pro_ui_real_linux_track_b" in sad.DENSE_DESKTOP_SOURCE_NAMES

    idx_v1 = sad.ZeroLeakageIndex.load(v1_idx_path)
    recs: list[dict] = []
    store: dict[str, tuple[bytes, int, int]] = {}
    res = pl.ingest_extra_wds_dir(pilot_dir, idx_v1, lambda s: [1, len(s)], store, recs)
    assert res["images_added"] == 200
    assert len(store) == 200
    assert res["kept"] > 3000
    assert res["leaks"] == 0
    assert all(r["source_name"] == "pro_ui_synth_track_c" for r in recs)

    # Verify elem_type -> ui_type propagation via iter_extra_wds_shard_samples
    first_item = next(sad.iter_extra_wds_shard_samples(pilot_dir, leakage_idx=None, max_images=1))
    ui_types = {s.ui_type for s in first_item[4]}
    assert ui_types.intersection({"icon", "text"})


def test_screenspot_pro_hf_builder_populates_v2_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    im = _rich_image(512, 512, seed=101)
    img_path = tmp_path / "shot.png"
    im.save(img_path)
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(json.dumps([{"img_filename": "blender/shot.png", "bbox": [10, 10, 30, 30], "instruction": "x"}]), encoding="utf-8")

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.list_repo_files = lambda repo_id, repo_type="dataset": ["annotations/blender.json"]
    fake_ds = types.ModuleType("datasets")
    fake_ds.load_dataset = lambda *a, **kw: []
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)
    import stage_a.wds_and_zip as _wds
    monkeypatch.setattr(
        _wds,
        "_hf_download_with_retry",
        lambda repo_id, filename, **kw: ann_path if filename.endswith(".json") else img_path,
    )

    idx = sad.build_eval_leakage_index_from_hf(include_screenspot_v2=False, include_screenspot_pro=True, max_workers=1)
    assert len(idx.sha256_set) == 1
    assert len(idx.dhashes) == 1
    assert len(idx.vdhashes) == 1
    assert len(idx.phashes) == 1
    assert len(idx.ahashes) == 1
    assert len(idx.full_tuples) == 1
    assert len(idx.quad_tuples) >= 1


def test_p1_strict_allowlists_and_parser_fixes(tmp_path: Path) -> None:
    # Strict allowlists for GUI-360, Writer/omniact, and Aria-UI JSONs
    for repo, bad_split in (
        ("vyokky/GUI-360", "processed_data/screen_parsing_test_resize/test_data.json"),
        ("vyokky/GUI-360", "processed_data/screen_parsing_val/val_data.json"),
        ("Writer/omniact", "validation.json"),
        ("Writer/omniact", "eval.json"),
        ("Writer/omniact", "test_desktop.json"),
        ("Writer/omniact", "test/data.json"),
        ("Writer/omniact", "random_split.json"),
    ):
        with pytest.raises(ValueError, match="POLICY VIOLATION"):
            sad.assert_clean_dataset_split(repo, bad_split)
    sad.assert_clean_dataset_split("vyokky/GUI-360", "processed_data/screen_parsing_train_resize/training_data.json")
    sad.assert_clean_dataset_split("Writer/omniact", "train.json")

    with pytest.raises(ValueError, match="non-allowlisted"):
        pl._validate_aria_ui_json_filenames("desktop/arbitrary_unapproved.json", None)

    # strip_aria_ui_llm_fields normalizes mixed-case keys to lowercase
    mixed_elem = {
        "Tag": "push-button",
        "Name": "Apply Filter",
        "Position": [40, 60],
        "Size": [80, 24],
        "Element_Caption": "LLM bad",
        "Instructions": ["LLM bad"],
    }
    stripped = sad.strip_aria_ui_llm_fields(mixed_elem)
    assert set(stripped.keys()) == {"tag", "name", "position", "size"}
    s_aria = sad.normalize_aria_ui_desktop_element("u.png", mixed_elem, 1920, 1080)
    assert s_aria is not None and s_aria.instruction == "Apply Filter"

    # ingest_aria_ui_desktop_via_range_zip scopes member lookup per archive & honors min_crop_rgb_std
    im_a = _rich_image(320, 240, seed=61)
    im_b = Image.new("RGB", (320, 240), color=(128, 128, 128))  # blank -> rejected by min_crop_rgb_std
    zr_a = _make_zip_reader({"sub_a/dup.png": _png_bytes(im_a)})
    zr_b = _make_zip_reader({"sub_b/dup.png": _png_bytes(im_b)})
    recs: list[dict] = []
    res_aria = pl.ingest_aria_ui_desktop_via_range_zip(
        sad.ZeroLeakageIndex(),
        lambda s: [1],
        {},
        recs,
        tmp_path,
        zip_readers=[zr_a, zr_b],
        min_crop_rgb_std=3.0,
        annotations_data=[
            {"img_file": "dup.png", "elements": [mixed_elem]},  # ambiguous basename across archives -> skipped!
            {"img_file": "sub_a/dup.png", "elements": [mixed_elem]},  # exact archive path -> kept!
            {"img_file": "sub_b/dup.png", "elements": [mixed_elem]},  # blank crop -> dropped by min_crop_rgb_std!
        ],
    )
    assert res_aria["kept"] == 1

    # normalize_omniact_train_entry handles dict-valued boxes
    om_dict = {
        "platform": "windows",
        "boxes": {
            "b0": {"instruction": "File menu", "bbox": [10, 10, 60, 32]},
            "b1": {"instruction": "Edit menu", "bbox": [70, 10, 120, 32]},
        },
    }
    om_samples = sad.normalize_omniact_train_entry("om.png", om_dict, 1280, 720)
    assert len(om_samples) == 2
    assert {s.instruction for s in om_samples} == {"File menu", "Edit menu"}

    # normalize_gui360_uia_element detects normalized [0,1] bboxes and scales by (orig_w, orig_h)
    g_norm = {"control_text": "Save", "control_rect": [0.10, 0.20, 0.12, 0.22], "control_type": "Button"}
    s_gn = sad.normalize_gui360_uia_element("word.png", g_norm, 2560, 1440, min_side_px=4.0)
    assert s_gn is not None
    assert math.isclose(s_gn.bbox_norm1000[0], 100.0, abs_tol=1e-3)
    assert math.isclose(s_gn.bbox_norm1000[2], 120.0, abs_tol=1e-3)


def test_p2_hbm_num_heads_and_ref_clear_and_tree_token_count() -> None:
    # P2.7: uncheckpointed scores_4d_bytes scales with num_heads
    h_1 = v2.estimate_v6e_hbm_gib(
        batch_images=2,
        pack_k=8,
        seq_len=512,
        raw_patches=1792,
        use_activation_checkpointing=False,
        shared_visual_prefix=True,
        merged_patches=448,
        num_heads=1,
    )
    h_16 = v2.estimate_v6e_hbm_gib(
        batch_images=2,
        pack_k=8,
        seq_len=512,
        raw_patches=1792,
        use_activation_checkpointing=False,
        shared_visual_prefix=True,
        merged_patches=448,
        num_heads=16,
    )
    assert h_16["act_attn_4d_gib"] > h_1["act_attn_4d_gib"] * 5.0

    # P2.6 + P2.8 source contracts verified directly in both scripts
    v2_src = (TRAINING_DIR / "run_v6e_stage_a_v2.py").read_text(encoding="utf-8")
    pl_src = (TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8")
    assert "gross_tokens_per_micro" in (TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8")
    assert "proc_tokens = float(bs_st[\"batch_images\"] * s_tree) * (eff_q / b_seq)" in pl_src
    assert "clear_shared_prefix_specs(ref_inner_eval.language_model)" in pl_src
    assert pl_src.count("clear_shared_prefix_specs(ref_inner_eval.language_model)") >= 2


def test_leakage_v2_single_thumbnail_speed_1080p() -> None:
    import time

    im1080 = Image.fromarray(np.random.default_rng(42).integers(0, 256, (1080, 1920, 3), dtype=np.uint8))
    sad.compute_image_hashes_fast(im1080)
    t0 = time.perf_counter()
    n = 20
    for _ in range(n):
        sad.compute_image_hashes_fast(im1080)
    ms_per_img = (time.perf_counter() - t0) / n * 1000.0
    assert ms_per_img < 20.0, f"expected fast single-thumbnail hashing <20ms/img on 1080p RGB, got {ms_per_img:.2f}ms/img"


# ---------------------------------------------------------------------------
# 6. #698 gate-2 notes: clear_shared_prefix_specs & all_cacheable ref-key guard
# ---------------------------------------------------------------------------


def test_clear_shared_prefix_specs_and_all_cacheable_ref_keys() -> None:
    class _ToyShortConv(nn.Module):
        def __init__(self, d: int = 8, k: int = 5) -> None:
            super().__init__()
            self.conv_kernel_size = k
            self.in_proj = nn.Linear(d, d * 3, bias=False)
            self.conv = nn.Conv1d(d, d, kernel_size=k, padding=k - 1, groups=d, bias=False)
            self.out_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            bcx = self.in_proj(x).transpose(-1, -2)
            b_g, c_g, v = bcx.chunk(3, dim=-2)
            out = self.conv(b_g * v)[..., : x.shape[1]]
            return self.out_proj((c_g * out).transpose(-1, -2))

    torch.manual_seed(0)
    conv = _ToyShortConv(d=8, k=5)
    x = torch.randn(1, 14, 8)  # length 14 == prefix 6 + 2 * 4
    y_plain = conv(x).detach()

    spec = v2.SharedPrefixTreeSpec(prefix_len=6, query_len=4, pack_k=2, conv_kernel_size=5)
    v2.install_shared_prefix_short_conv(conv, spec)
    y_tree = conv(x).detach()
    assert not torch.allclose(y_plain, y_tree, atol=1e-5)

    # After clear_shared_prefix_specs, a same-length plain forward MUST match y_plain exactly!
    v2.clear_shared_prefix_specs(conv)
    y_after_clear = conv(x).detach()
    assert torch.allclose(y_plain, y_after_clear, atol=1e-6)

    # ThreadedMultiqueryPrefetcher: mixed cacheable + hard-negative batch MUST NOT emit _offline_ref_keys
    jpeg = sad.encode_image_to_jpeg_bytes(_rich_image(128, 128, seed=17))
    pack = sad.MultiQueryPack(
        image_sha256="c" * 64,
        jpeg_bytes=jpeg,
        orig_w=640,
        orig_h=480,
        source_name="osatlas_windows",
        queries=[
            {"instruction": "save button", "bbox_norm1000": [100.0, 100.0, 140.0, 140.0], "point_norm1000": [120.0, 120.0], "is_point_only": False}
        ],
    )
    pf_mixed = v2.ThreadedMultiqueryPrefetcher(
        packs=[pack],
        stage="stage1",
        batch_images=2,
        pack_k=2,
        num_workers=1,
        queue_size=4,
        seed=0,
        hard_negative_crop_prob=0.5,
        emit_ref_cache_keys=True,
        group_full_view_batches=True,
    )
    try:
        saw_mixed = False
        for _ in range(12):
            b = pf_mixed.next_batch(timeout_s=5.0)
            has_hn = bool((b["present_target"] == 0.0).any().item())
            if has_hn:
                assert "_offline_ref_keys" not in b
                assert "_ref_cache_keys" not in b
                saw_mixed = True
                break
        assert saw_mixed, "expected at least one batch containing a hard-negative sample"
    finally:
        pf_mixed.close()


# ---------------------------------------------------------------------------
# 7. Honest shared-prefix FLOP & HBM accounting
# ---------------------------------------------------------------------------


def test_shared_prefix_flop_and_hbm_accounting() -> None:
    # Exact Table 4.3 S_tree values
    for st, exp_s_tree, exp_s128 in (
        ("stage1", 939, 1024),
        ("stage1_m720", 1083, 1152),
        ("stage2", 571, 640),
    ):
        g = sad.get_stage_a_v2_geometry(st)
        f_ns = te.estimate_lfm3_stage_a_v2_flops(
            batch_images=4,
            pack_k=8,
            seq_len=g["seq_len"],
            raw_patches_per_img=g["raw_patches"],
            merged_patches_per_img=g["num_patches"],
            shared_visual_prefix=False,
        )
        f_sp = te.estimate_lfm3_stage_a_v2_flops(
            batch_images=4,
            pack_k=8,
            seq_len=g["seq_len"],
            raw_patches_per_img=g["raw_patches"],
            merged_patches_per_img=g["num_patches"],
            shared_visual_prefix=True,
        )
        assert f_sp["s_tree"] == float(exp_s_tree)
        assert f_sp["s_tree_aligned_128"] == float(exp_s128)
        assert f_sp["lm_attn_flops"] > 0.0
        assert f_sp["llm_token_reduction"] > 3.5
        assert f_sp["llm_flops"] < f_ns["llm_flops"] / 3.0

        # HBM comparison: shared-prefix uses B * S_tree (+ 4D attn term), NOT B * K * seq_len
        h_ns = v2.estimate_v6e_hbm_gib(
            batch_images=8,
            pack_k=8,
            seq_len=g["seq_len"],
            raw_patches=g["raw_patches"],
            use_activation_checkpointing=True,
            optimizer_name="tpu_muon",
            shared_visual_prefix=False,
            merged_patches=g["num_patches"],
        )
        h_sp = v2.estimate_v6e_hbm_gib(
            batch_images=8,
            pack_k=8,
            seq_len=g["seq_len"],
            raw_patches=g["raw_patches"],
            use_activation_checkpointing=True,
            optimizer_name="tpu_muon",
            shared_visual_prefix=True,
            merged_patches=g["num_patches"],
        )
        assert h_sp["s_tree"] == float(exp_s_tree)
        assert h_sp["act_attn_4d_gib"] > 0.0
        assert h_sp["act_llm_gib"] < h_ns["act_llm_gib"] / 3.0
        assert h_sp["total_gib"] < h_ns["total_gib"]

    # check_stage_a_hbm_budget propagates shared_visual_prefix
    ok_ns, est_ns, _ = pl.check_stage_a_hbm_budget("tpu_v5e", "stage1", 8, 8, 8, shared_visual_prefix=False)
    ok_sp, est_sp, _ = pl.check_stage_a_hbm_budget("tpu_v5e", "stage1", 8, 8, 8, shared_visual_prefix=True)
    assert est_sp["stage1"]["total_gib"] < est_ns["stage1"]["total_gib"]
    assert est_sp["stage1"]["s_tree"] == 939.0
    assert isinstance(ok_ns, bool) and isinstance(ok_sp, bool)
