#!/usr/bin/env python3
"""Deterministic unit tests for Stage A v11 data packer (`training/pack_v11_datamaxx.py`).

Proves:
  1. `aria_ui_desktop.tar` with real `"img_file"` schema + deprecated files parses >0 valid bbox records,
     strictly skips deprecated files, and strips all LLM fields.
  2. `gui360_train_image.tar.gz` (`image/excel/in_app/success/excel_1_105/action_step1.png` +
     `action_step1_annotated.png`) joined against `processed_data/screen_parsing_train_resize/training_data.json`
     (`images/excel_1_105/action_step1.png`) parses >0 valid bbox records and skips `*_annotated.png`
     and strictly blocks `gui360_test_image.tar.gz`.
  3. `os_atlas_desktop_windows.tar` (multi-part split ZIP64 `windows_image_aa`+`windows_image_ab` +
     `windows_splited.json`) packs BEFORE point-only sources and parses >0 valid bbox records.
  4. Point-only mix cap (`--max-point-only-frac 0.40`) caps `aguvis` + `uground` to <= 40% so true
     desktop bboxes are >= 60%.
  5. Strict v2 4-hash leakage filter blocks exact/near-duplicate eval images (`overlap_count == 0`).
  6. Work-dir temp files/subdirs are cleaned immediately after each archive.
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pack_v11_datamaxx import (  # noqa: E402
    build_arg_parser,
    compute_point_only_ann_budget,
    parse_aria_ui_json_v11,
    resolve_gui360_anns_for_member,
    run_packer_v11,
    sort_archives_v11,
)
from pack_v10_datamaxx import RawAnnotation  # noqa: E402
from stage_a.leakage import ZeroLeakageIndex, compute_image_hashes_fast, compute_image_sha256  # noqa: E402


def _make_png_bytes(seed: int, w: int = 1280, h: int = 720) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    # Add structured UI-like rectangles so hashes are informative (non-degenerate)
    arr[40:120, 60:300] = (seed * 37) % 255
    arr[200:360, 400:900] = (seed * 73 + 91) % 255
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _add_tar_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for k, v in entries.items():
            zf.writestr(k, v)
    return buf.getvalue()


def test_archive_priority_and_budget() -> None:
    names = [
        "uground_v1_coord_shard_00_p00000_00029.tar",
        "aguvis_stage1_desktop.tar",
        "os_atlas_desktop_windows.tar",
        "aria_ui_desktop.tar",
        "gui360_train_image.tar.gz",
        "showui_desktop.tar",
    ]
    sizes = {
        "showui_desktop.tar": 327_000_000,
        "aguvis_stage1_desktop.tar": 12_785_000_000,
        "aria_ui_desktop.tar": 14_478_000_000,
        "uground_v1_coord_shard_00_p00000_00029.tar": 19_521_000_000,
        "gui360_train_image.tar.gz": 26_395_000_000,
        "os_atlas_desktop_windows.tar": 71_729_000_000,
    }
    ordered = sort_archives_v11(names, sizes)
    assert ordered.index("os_atlas_desktop_windows.tar") < ordered.index("aguvis_stage1_desktop.tar")
    assert ordered.index("aria_ui_desktop.tar") < ordered.index("aguvis_stage1_desktop.tar")
    assert ordered.index("gui360_train_image.tar.gz") < ordered.index("uground_v1_coord_shard_00_p00000_00029.tar")
    assert compute_point_only_ann_budget(600, 0.40) == 400
    assert compute_point_only_ann_budget(100, 0.0) == 0
    assert compute_point_only_ann_budget(100, 1.0) is None


def test_parse_aria_ui_img_file_and_strip_llm() -> None:
    sample = [
        {
            "img_file": "285_2b845c47.png",
            "elements": [
                {
                    "id": "0",
                    "tag": "label",
                    "name": "Home",
                    "text": "Home",
                    "position (top-left x&y)": [100, 200],
                    "size (w&h)": [40, 20],
                    "element_caption": "LLM caption should be stripped",
                    "instructions": ["LLM instruction should be stripped"],
                }
            ],
        }
    ]
    parsed = parse_aria_ui_json_v11(sample)
    assert len(parsed) == 1
    fn, anns = parsed[0]
    assert fn == "285_2b845c47.png"
    assert len(anns) == 1
    assert anns[0].instruction == "Home"
    assert anns[0].bbox_raw == [100, 200, 40, 20]
    assert anns[0].has_bbox is True


def test_end_to_end_v11_packer_all_three_fixed_and_mix_cap() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src_dir = root / "raw"
        out_dir = root / "wds_out"
        work_dir = root / "work"
        src_dir.mkdir()
        work_dir.mkdir()
        # Drop a stale temp subdir in work_dir to verify cleanup
        stale_dir = work_dir / "stale_extract"
        stale_dir.mkdir()
        (stale_dir / "junk.bin").write_bytes(b"1234")

        # Build eval leakage index with one leaked image
        leaked_png = _make_png_bytes(999)
        leaked_img = Image.open(io.BytesIO(leaked_png)).convert("RGB")
        idx = ZeroLeakageIndex()
        idx.add_eval_item(image=leaked_img, filename="leaked_eval.png")
        eval_idx_path = root / "eval_idx.json"
        idx.save(eval_idx_path)

        # 1. os_atlas_desktop_windows.tar (split ZIP64 aa + ab + windows_splited.json, incl. 1 leaked img)
        win_zip = _make_zip_bytes(
            {
                "win_ok.png": _make_png_bytes(11),
                "win_leaked.png": leaked_png,
            }
        )
        mid = len(win_zip) // 2
        win_json = [
            {
                "img_filename": "win_ok.png",
                "elements": [
                    {"instruction": "Help and feedback", "bbox": [0.10, 0.10, 0.25, 0.18]},
                    {"instruction": "Find on page", "bbox": [0.40, 0.20, 0.55, 0.28]},
                ],
            },
            {
                "img_filename": "win_leaked.png",
                "elements": [
                    {"instruction": "Should be leak blocked", "bbox": [0.10, 0.10, 0.25, 0.18]},
                ],
            },
        ]
        with tarfile.open(src_dir / "os_atlas_desktop_windows.tar", "w") as tf:
            _add_tar_bytes(tf, "desktop_domain/windows_splited.json", json.dumps(win_json).encode("utf-8"))
            _add_tar_bytes(tf, "desktop_domain/windows_image_aa", win_zip[:mid])
            _add_tar_bytes(tf, "desktop_domain/windows_image_ab", win_zip[mid:])

        # 2. aria_ui_desktop.tar (exact real schema with "img_file" + deprecated files that MUST be skipped)
        aria_zip = _make_zip_bytes({"285_aria.png": _make_png_bytes(22)})
        aria_fix_json = [
            {
                "img_file": "285_aria.png",
                "elements": [
                    {
                        "id": "0",
                        "tag": "push-button",
                        "name": "Save Document",
                        "text": "Save",
                        "position (top-left x&y)": [120, 80],
                        "size (w&h)": [80, 30],
                        "element_caption": "LLM caption ignored",
                    },
                    {
                        "id": "1",
                        "tag": "label",
                        "name": "Export PDF",
                        "text": "Export PDF",
                        "position (top-left x&y)": [300, 140],
                        "size (w&h)": [90, 28],
                    },
                ],
            }
        ]
        with tarfile.open(src_dir / "aria_ui_desktop.tar", "w") as tf:
            _add_tar_bytes(tf, "desktop/aria_ui_desktop.json", b"[]")
            _add_tar_bytes(tf, "desktop/screenshots.zip", b"not-used")
            _add_tar_bytes(
                tf,
                "desktop/aria_ui_desktop_fix_with_instructions.json",
                json.dumps(aria_fix_json).encode("utf-8"),
            )
            _add_tar_bytes(tf, "desktop/screenshots_fix.zip", aria_zip)

        # 3. gui360_annotations_and_processed.tar + gui360_train_image.tar.gz + forbidden gui360_test_image.tar.gz
        gui360_json = [
            {
                "id": "excel_1_105_1",
                "images": ["images/excel_1_105/action_step1.png"],
                "conversation": [
                    {"from": "human", "value": "<image> parse"},
                    {
                        "from": "gpt",
                        "value": json.dumps(
                            [
                                {"control_text": "Page Layout", "control_rect": [200, 50, 320, 80], "source": "uia"},
                                {"control_text": "Insert Chart", "control_rect": [420, 50, 540, 80], "source": "uia"},
                            ]
                        ),
                    },
                ],
            }
        ]
        with tarfile.open(src_dir / "gui360_annotations_and_processed.tar", "w") as tf:
            _add_tar_bytes(
                tf,
                "processed_data/screen_parsing_train_resize/training_data.json",
                json.dumps(gui360_json).encode("utf-8"),
            )
        with tarfile.open(src_dir / "gui360_train_image.tar.gz", "w:gz") as tf:
            _add_tar_bytes(tf, "image/excel/in_app/success/excel_1_105/action_step1.png", _make_png_bytes(33))
            _add_tar_bytes(tf, "image/excel/in_app/success/excel_1_105/action_step1_annotated.png", _make_png_bytes(34))
        with tarfile.open(src_dir / "gui360_test_image.tar.gz", "w:gz") as tf:
            _add_tar_bytes(tf, "image/excel/in_app/success/excel_test_1/action_step1.png", _make_png_bytes(35))

        # 4. aguvis_stage1_desktop.tar (10 point-only rows; MUST be capped to <= 40% of total = floor(6 * 0.4/0.6) = 4!)
        aguvis_zip_entries = {}
        aguvis_rows = []
        for i in range(10):
            fn = f"aguvis_{i}.png"
            aguvis_zip_entries[fn] = _make_png_bytes(100 + i)
            aguvis_rows.append(
                {
                    "image": fn,
                    "conversations": [
                        {"from": "human", "value": f"Click item {i}"},
                        {"from": "gpt", "value": f"pyautogui.click(x={0.1 + 0.05 * i:.2f}, y=0.50)"},
                    ],
                }
            )
        aguvis_zip = _make_zip_bytes(aguvis_zip_entries)
        with tarfile.open(src_dir / "aguvis_stage1_desktop.tar", "w") as tf:
            _add_tar_bytes(tf, "guienv.json", json.dumps(aguvis_rows).encode("utf-8"))
            _add_tar_bytes(tf, "guienvs.zip", aguvis_zip)

        args = build_arg_parser().parse_args(
            [
                "--source-dir",
                str(src_dir),
                "--out-wds-dir",
                str(out_dir),
                "--work-dir",
                str(work_dir),
                "--eval-hash-index",
                str(eval_idx_path),
                "--max-point-only-frac",
                "0.40",
                "--workers",
                "2",
            ]
        )
        manifest = run_packer_v11(args)

        arch = manifest["archives"]
        assert arch["os_atlas_desktop_windows.tar"]["status"] == "done"
        assert arch["os_atlas_desktop_windows.tar"]["kept_with_bbox"] == 2
        assert arch["os_atlas_desktop_windows.tar"]["images_leak_blocked"] == 1

        assert arch["aria_ui_desktop.tar"]["status"] == "done"
        assert arch["aria_ui_desktop.tar"]["kept_with_bbox"] == 2
        assert any("skipped_deprecated" in n for n in arch["aria_ui_desktop.tar"]["notes"])

        assert arch["gui360_train_image.tar.gz"]["status"] == "done"
        assert arch["gui360_train_image.tar.gz"]["kept_with_bbox"] == 2
        assert arch["gui360_train_image.tar.gz"]["images_kept"] == 1  # *_annotated.png skipped!

        assert arch["gui360_test_image.tar.gz"]["status"] == "skipped_policy_test_split"

        # Total bbox = 6 -> point-only budget at 40% = floor(6 * 0.4/0.6) = 4
        assert arch["aguvis_stage1_desktop.tar"]["kept_point_only"] == 4
        mix = manifest["mix_summary"]
        assert mix["kept_with_bbox"] == 6
        assert mix["kept_point_only"] == 4
        assert mix["bbox_frac"] >= 0.60
        assert mix["point_only_frac"] <= 0.40
        assert mix["overlap_count"] == 0
        # Verify stale work_dir temp files were cleaned up
        assert list(work_dir.iterdir()) == []


def test_argparse_help_and_gui360_tail2_collision() -> None:
    # P0 p1-argparse-percent: format_help must not raise ValueError on unescaped '%'
    help_txt = build_arg_parser().format_help()
    assert ">=60%" in help_txt

    # P1 p1-gui360-tail2-collision: ambiguous cross-app tail-2 collision must return None
    by_rel = {
        "images/word_app/exec_01/action_step1.png": [
            RawAnnotation(
                instruction="Word Button",
                source_name="gui360",
                os_name="windows",
                filename="images/word_app/exec_01/action_step1.png",
                bbox_raw=[10, 10, 50, 50],
                has_bbox=True,
            )
        ],
        "images/excel_app/exec_01/action_step1.png": [
            RawAnnotation(
                instruction="Excel Button",
                source_name="gui360",
                os_name="windows",
                filename="images/excel_app/exec_01/action_step1.png",
                bbox_raw=[200, 200, 260, 260],
                has_bbox=True,
            )
        ],
    }
    by_tail2 = {"exec_01/action_step1.png": list(by_rel.keys())}
    by_base = {"action_step1.png": list(by_rel.keys())}
    res_coll = resolve_gui360_anns_for_member(
        "image/ppt_app/in_app/success/exec_01/action_step1.png", by_rel, by_tail2, by_base
    )
    assert res_coll is None, f"Expected None on ambiguous tail-2 collision, got {res_coll}"


if __name__ == "__main__":
    test_archive_priority_and_budget()
    test_parse_aria_ui_img_file_and_strip_llm()
    test_argparse_help_and_gui360_tail2_collision()
    test_end_to_end_v11_packer_all_three_fixed_and_mix_cap()
    print("ALL test_pack_v11_datamaxx TESTS PASSED")
