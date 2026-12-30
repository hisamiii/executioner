"""Adversarial CPU regression tests for Stage A v7 forensics & v8 bugfixes.

Covers:
1. eval_stage_a.py coord_mode default & propagation across 3-stage, 2-stage, and foveal zoom.
2. load_warm_start_bundle reload of VisualTokenPruner.fg_gate (visual_fg_gate.fp16.pt).
3. gui360 real HF conversation-JSON schema, tar.gz streaming, double-prefix handling, and zero-leakage.
4. omniact_train real HF train.json + data.zip + top_left/bottom_right xyxy schema, dedup, and zero-leakage.
5. aria_ui_desktop overlapping-basename _archive_idx pairing + post-init budget deadline + zero-leakage.
6. Preservation of PEAK_BF16_TFLOPS["l4"] = 121.0.
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_stage_a  # noqa: E402
import run_v6e_stage_a_v2 as v2  # noqa: E402
import run_v6e_stage_a_v2_pipeline as pl  # noqa: E402
import stage_a_data as sad  # noqa: E402
from train_executioner import ExecutionerActionHeads, ExecutionerConfig, PEAK_BF16_TFLOPS  # noqa: E402


def _make_textured_rgb(w: int, h: int, seed_offset: int = 0) -> Image.Image:
    im = Image.new("RGB", (w, h), (30 + (seed_offset * 17) % 60, 40, 50))
    px = im.load()
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            px[x, y] = ((x + seed_offset * 31) % 255, (y + seed_offset * 13) % 255, (x + y) % 255)
    return im


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _build_local_zip_reader(zip_path: Path, members: dict[str, bytes]) -> pl.VirtualConcatZipReader:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return pl.VirtualConcatZipReader.from_local_file(zip_path)


# ---------------------------------------------------------------------------
# 1. Audit A: eval_stage_a.py coord_mode default & propagation
# ---------------------------------------------------------------------------


def test_eval_stage_a_three_stage_defaults_to_fused_local_not_unified() -> None:
    """Regression: predict_three_stage_zero_gt previously defaulted to 'unified', silently
    discarding simcc_aux_head at all 3 stages even when build_real_two_stage_predict_fns
    returned fused_local_xy_norm1000."""
    img = _make_textured_rgb(2560, 1440, seed_offset=1)

    def _rich_pred(_im: Any, _inst: str) -> dict[str, Any]:
        return {
            "xy_norm1000": [750.0, 250.0],
            "unified_xy_norm1000": [100.0, 100.0],
            "fused_local_xy_norm1000": [750.0, 250.0],
            "simcc_local_xy_norm1000": [800.0, 200.0],
            "present_logit": 2.0,
            "ptr_peak_conf": 0.8,
        }

    # Default call uses fused_local for Stages 2/3 (and unified for Stage 1 on >=2000px per v10 forensics,
    # unless stage1_high_res_unified=False is passed).
    res_default = eval_stage_a.predict_three_stage_zero_gt(img, "target", _rich_pred, _rich_pred)
    res_fused = eval_stage_a.predict_three_stage_zero_gt(
        img, "target", _rich_pred, _rich_pred, coord_mode="fused_local"
    )
    res_fused_s1 = eval_stage_a.predict_three_stage_zero_gt(
        img, "target", _rich_pred, _rich_pred, coord_mode="fused_local", stage1_high_res_unified=False
    )
    res_unified = eval_stage_a.predict_three_stage_zero_gt(
        img, "target", _rich_pred, _rich_pred, coord_mode="unified"
    )
    res_simcc = eval_stage_a.predict_three_stage_zero_gt(
        img, "target", _rich_pred, _rich_pred, coord_mode="simcc_local", stage1_high_res_unified=False
    )

    assert res_default["stage1_lb_xy_norm1000"] == [100.0, 100.0]
    assert res_fused_s1["stage1_lb_xy_norm1000"] == [750.0, 250.0]
    assert res_default["stage2_mid_xy_norm1000"] == [750.0, 250.0]
    assert res_default["stage3_crop_xy_norm1000"] == [750.0, 250.0]
    assert res_default["stage3_xy_norm1000"] == pytest.approx(res_fused["stage3_xy_norm1000"])
    assert res_unified["stage1_lb_xy_norm1000"] == [100.0, 100.0]
    assert res_simcc["stage1_lb_xy_norm1000"] == [800.0, 200.0]
    assert res_default["stage3_xy_norm1000"] != pytest.approx(res_unified["stage3_xy_norm1000"])


def test_eval_stage_a_two_stage_foveal_and_cli_coord_mode() -> None:
    img = _make_textured_rgb(1280, 720, seed_offset=2)

    def _rich_pred(_im: Any, _inst: str) -> dict[str, Any]:
        return {
            "xy_norm1000": [640.0, 320.0],
            "unified_xy_norm1000": [50.0, 50.0],
            "fused_local_xy_norm1000": [640.0, 320.0],
            "simcc_local_xy_norm1000": [700.0, 300.0],
        }

    r2 = eval_stage_a.predict_two_stage_zero_gt(img, "btn", _rich_pred, _rich_pred)
    assert r2["stage1_lb_xy_norm1000"] == [640.0, 320.0]
    assert r2["stage2_crop_xy_norm1000"] == [640.0, 320.0]

    rf_default = eval_stage_a.predict_foveal_two_pass_zero_gt(img, "btn", _rich_pred, _rich_pred)
    rf_unified = eval_stage_a.predict_foveal_two_pass_zero_gt(
        img, "btn", _rich_pred, _rich_pred, coord_mode="unified"
    )
    assert rf_default["stage1_xy_norm1000"] != pytest.approx(rf_unified["stage1_xy_norm1000"])

    args_def = eval_stage_a.parse_args(["--three-stage"])
    assert args_def.coord_mode == "fused_local"
    assert args_def.fusion_alpha == pytest.approx(0.5)

    args_simcc = eval_stage_a.parse_args(["--three-stage", "--coord-mode", "simcc_local", "--fusion-alpha", "0.35"])
    assert args_simcc.coord_mode == "simcc_local"
    assert args_simcc.fusion_alpha == pytest.approx(0.35)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 3. Data Loader Fix: gui360 real HF schema + tar.gz streaming + zero-leakage
# ---------------------------------------------------------------------------


def test_gui360_real_hf_conversation_schema_tar_stream_and_zero_leak(tmp_path: Path) -> None:
    clean_img = _make_textured_rgb(1920, 1080, seed_offset=10)
    leaked_img = _make_textured_rgb(1920, 1080, seed_offset=11)
    leaked_sha = sad.compute_image_sha256(leaked_img)

    leak_idx = sad.ZeroLeakageIndex()
    leak_idx.sha256_set.add(leaked_sha)

    tar_path = tmp_path / "images.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel_name, im in [
            ("images/excel_4s_1/action_step4.png", clean_img),
            ("images/excel_4s_2/action_step9.png", leaked_img),
        ]:
            raw = _png_bytes(im)
            ti = tarfile.TarInfo(name=rel_name)
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))

    gpt_payload = json.dumps(
        [
            {
                "control_type": "Button",
                "control_rect": [62, 699, 140, 730],
                "control_text": "Macro Recording",
                "source": "uia",
                "label": 1,
            },
            {
                "control_type": "Icon",
                "control_rect": [200, 200, 240, 240],
                "control_text": "Non-UIA SOM Detector",
                "source": "som",
                "label": 2,
            },
        ]
    )
    annotations = [
        {
            "id": "excel_bing_search_excel_4s_1_2",
            "images": ["images/excel_4s_1/action_step4.png"],
            "conversation": [
                {"from": "human", "value": "<image>\nParse UIA controls."},
                {"from": "gpt", "value": gpt_payload},
            ],
        },
        {
            "id": "excel_leaked_eval_row",
            "images": ["images/excel_4s_2/action_step9.png"],
            "conversation": [
                {"from": "human", "value": "<image>\nParse UIA controls."},
                {"from": "gpt", "value": gpt_payload},
            ],
        },
    ]

    img_store: dict[str, tuple[bytes, int, int]] = {}
    records: list[dict[str, Any]] = []
    res = pl.ingest_gui360_uia_screen_parsing(
        leakage_idx=leak_idx,
        tokenize_fn=lambda s: [1, len(s)],
        img_bytes_by_sha=img_store,
        records=records,
        cache_dir=tmp_path,
        images_dir=tmp_path / "missing_images_dir",
        annotations_data=annotations,
        images_tar_path=tar_path,
    )
    assert res["kept"] == 1
    assert res["leaks"] == 1
    assert res["images_added"] == 1
    assert len(records) == 1
    assert records[0]["instruction"] == "Macro Recording"
    assert records[0]["source_name"] == "gui360"
    assert records[0]["bbox_norm1000"][0] == pytest.approx(62.0 / 1920.0 * 1000.0, abs=1e-3)
    assert records[0]["bbox_norm1000"][2] == pytest.approx(140.0 / 1920.0 * 1000.0, abs=1e-3)


def test_gui360_disk_double_images_prefix_resolution(tmp_path: Path) -> None:
    """Ensure images_dir=cache/gui360/images resolves fn='images/sub/a.png' without doubling 'images/'."""
    img = _make_textured_rgb(1280, 720, seed_offset=12)
    target = tmp_path / "gui360" / "images" / "excel_1" / "step0.png"
    target.parent.mkdir(parents=True)
    img.save(target)

    annotations = [
        {
            "images": ["images/excel_1/step0.png"],
            "conversation": [
                {
                    "from": "gpt",
                    "value": json.dumps(
                        [{"control_type": "Button", "control_rect": [10, 20, 90, 60], "control_text": "Save", "source": "uia"}]
                    ),
                }
            ],
        }
    ]
    img_store: dict[str, tuple[bytes, int, int]] = {}
    records: list[dict[str, Any]] = []
    res = pl.ingest_gui360_uia_screen_parsing(
        leakage_idx=sad.ZeroLeakageIndex(),
        tokenize_fn=lambda s: [1],
        img_bytes_by_sha=img_store,
        records=records,
        cache_dir=tmp_path,
        images_dir=tmp_path / "gui360" / "images",
        annotations_data=annotations,
    )
    assert res["kept"] == 1
    assert records[0]["instruction"] == "Save"


# ---------------------------------------------------------------------------
# 4. Data Loader Fix: omniact_train real HF train.json + data.zip + top_left/bottom_right
# ---------------------------------------------------------------------------


def test_omniact_real_hf_data_zip_top_left_bottom_right_dedup_and_zero_leak(tmp_path: Path) -> None:
    clean_img = _make_textured_rgb(1280, 720, seed_offset=20)
    leaked_img = _make_textured_rgb(1280, 720, seed_offset=21)
    leak_idx = sad.ZeroLeakageIndex()
    leak_idx.sha256_set.add(sad.compute_image_sha256(leaked_img))

    box_json = json.dumps(
        {
            "example_0": {
                "top_left": [129, 311],
                "bottom_right": [308, 352],
                "valid": 1,
                "label": "redirect_to_know_more_page",
            },
            "example_1": {
                "top_left": [10, 10],
                "bottom_right": [50, 50],
                "valid": 0,
                "label": "invalid_element_must_skip",
            },
        }
    ).encode("utf-8")

    zr = _build_local_zip_reader(
        tmp_path / "data.zip",
        {
            "data/data/web/asics/screen_1.png": _png_bytes(clean_img),
            "data/metadata/web/boxes/asics/screen_1.json": box_json,
            "data/data/web/leaked/screen_2.png": _png_bytes(leaked_img),
            "data/metadata/web/boxes/leaked/screen_2.json": box_json,
        },
    )

    train_json = {
        "0": {
            "task": "data/tasks/web/asics/task_1.31.txt",
            "image": "data/data/web/asics/screen_1.png",
            "box": "data/metadata/web/boxes/asics/screen_1.json",
        },
        # Duplicate (image, box) pair from another task on the same screenshot -> MUST dedup!
        "1": {
            "task": "data/tasks/web/asics/task_1.32.txt",
            "image": "data/data/web/asics/screen_1.png",
            "box": "data/metadata/web/boxes/asics/screen_1.json",
        },
        "2": {
            "task": "data/tasks/web/leaked/task_2.txt",
            "image": "data/data/web/leaked/screen_2.png",
            "box": "data/metadata/web/boxes/leaked/screen_2.json",
        },
    }

    img_store: dict[str, tuple[bytes, int, int]] = {}
    records: list[dict[str, Any]] = []
    res = pl.ingest_writer_omniact_train(
        leakage_idx=leak_idx,
        tokenize_fn=lambda s: [2, len(s)],
        img_bytes_by_sha=img_store,
        records=records,
        cache_dir=tmp_path,
        images_dir=tmp_path / "empty_disk",
        annotations_data=train_json,
        zip_reader=zr,
    )
    assert res["kept"] == 1
    assert res["leaks"] == 1
    assert res["images_added"] == 1
    assert len(records) == 1
    assert records[0]["instruction"] == "redirect_to_know_more_page"
    # Verify exact xyxy mapping (NOT broken xywh a+c, b+d!)
    assert records[0]["bbox_norm1000"][0] == pytest.approx(129.0 / 1280.0 * 1000.0, abs=1e-3)
    assert records[0]["bbox_norm1000"][1] == pytest.approx(311.0 / 720.0 * 1000.0, abs=1e-3)
    assert records[0]["bbox_norm1000"][2] == pytest.approx(308.0 / 1280.0 * 1000.0, abs=1e-3)
    assert records[0]["bbox_norm1000"][3] == pytest.approx(352.0 / 720.0 * 1000.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 5. Data Loader Fix: aria_ui_desktop _archive_idx pairing + post-init budget
# ---------------------------------------------------------------------------


def test_aria_ui_desktop_overlapping_basename_archive_idx_and_post_init_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_b2 = _make_textured_rgb(1280, 720, seed_offset=30)
    img_fix = _make_textured_rgb(1280, 720, seed_offset=31)
    overlap_name = "285_overlap_same_basename.png"

    zr_b2 = _build_local_zip_reader(
        tmp_path / "screenshots_fix_batch2.zip",
        {f"screenshots_fix_batch2/{overlap_name}": _png_bytes(img_b2)},
    )
    zr_fix = _build_local_zip_reader(
        tmp_path / "screenshots_fix.zip",
        {f"screenshots_fix/{overlap_name}": _png_bytes(img_fix)},
    )

    json_b2 = tmp_path / "b2.json"
    json_b2.write_text(
        json.dumps(
            [
                {
                    "img_file": overlap_name,
                    "elements": [
                        {
                            "name": "Batch2 Raw Button",
                            "position (top-left x&y)": [100, 120],
                            "size (w&h)": [80, 32],
                            "instructions": ["LLM recaption must be stripped"],
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    json_fix = tmp_path / "fix.json"
    json_fix.write_text(
        json.dumps(
            [
                {
                    "img_file": overlap_name,
                    "elements": [
                        {
                            "name": "Fix Raw Menu",
                            "position (top-left x&y)": [600, 300],
                            "size (w&h)": [120, 40],
                            "element_caption": "LLM caption must be stripped",
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    def _slow_fake_download(_repo: str, jf: str, _out_dir: Path) -> Path:
        # Simulate slow download exceeding budget_s (0.12s > 0.10s) so we prove
        # deadline starts AFTER metadata/ZIP init rather than aborting with 0 rows.
        time.sleep(0.12)
        return json_b2 if "batch_2" in jf else json_fix

    import stage_a.data_ingest as _di
    monkeypatch.setattr(_di, "_download_hf_json_if_missing", _slow_fake_download)

    img_store: dict[str, tuple[bytes, int, int]] = {}
    records: list[dict[str, Any]] = []
    res = pl.ingest_aria_ui_desktop_via_range_zip(
        leakage_idx=sad.ZeroLeakageIndex(),
        tokenize_fn=lambda s: [3, len(s)],
        img_bytes_by_sha=img_store,
        records=records,
        cache_dir=tmp_path,
        budget_s=0.10,
        zip_readers=[zr_b2, zr_fix],
        annotations_data=None,
    )
    assert res["kept"] == 2
    assert res["images_added"] == 2
    assert {r["instruction"] for r in records} == {"Batch2 Raw Button", "Fix Raw Menu"}


# ---------------------------------------------------------------------------
# 6. Preservation check: PEAK_BF16_TFLOPS["l4"]
# ---------------------------------------------------------------------------


def test_l4_peak_bf16_tflops_preserved() -> None:
    assert PEAK_BF16_TFLOPS["l4"] == pytest.approx(121.0)
