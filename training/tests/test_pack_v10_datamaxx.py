"""CPU-only unit, mutant-leak, hygiene, and WDS round-trip tests for pack_v10_datamaxx.py."""

from __future__ import annotations

import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image, ImageDraw

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import pack_v10_datamaxx as packer  # noqa: E402
from stage_a.leakage import ZeroLeakageIndex  # noqa: E402
from stage_a.prefetch import (  # noqa: E402
    MultiQueryPack,
    TwoBucketPackPrefetcher,
    group_annotations_into_multiquery_packs,
)
from stage_a.wds_and_zip import iter_extra_wds_shard_samples  # noqa: E402


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _make_rich_ui_image(seed: int, w: int = 320, h: int = 240) -> Image.Image:
    """Create a deterministic high-entropy synthetic desktop screenshot."""
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 210, size=(h // 8, w // 8, 3), dtype=np.uint8)
    img = Image.fromarray(base, mode="RGB").resize((w, h), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)
    # Distinct structured UI widgets (toolbar, sidebar, buttons)
    draw.rectangle([0, 0, w, 28], fill=(int(rng.integers(10, 80)), int(rng.integers(10, 80)), int(rng.integers(100, 220))))
    draw.rectangle([0, 28, 64, h], fill=(int(rng.integers(20, 70)), int(rng.integers(20, 70)), int(rng.integers(20, 70))))
    for i in range(4):
        x0 = 80 + i * 55
        y0 = 50 + int(rng.integers(0, 120))
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        draw.rectangle([x0, y0, x0 + 44, y0 + 26], fill=color, outline=(255, 255, 255))
    return img


def _img_bytes(img: Image.Image, fmt: str = "PNG", **save_kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kw)
    return buf.getvalue()


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _add_tar_bytes(tf: tarfile.TarFile, arcname: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def _write_showui_tar(path: Path, clean_img: Image.Image, leak_img: Image.Image) -> None:
    rows = [
        {
            "image": {"bytes": _img_bytes(clean_img, "PNG")},
            "image_url": "windows/vscode_toolbar.png",
            "bbox": [0.10, 0.20, 0.16, 0.28],  # tiny on 320x240 -> 19.2 x 19.2 px
            "point": [0.13, 0.24],
            "instruction": "Click Explorer icon",
            "type": "icon",
        },
        {
            "image": {"bytes": _img_bytes(clean_img, "PNG")},
            "image_url": "windows/vscode_toolbar.png",
            "bbox": [0.30, 0.40, 0.60, 0.65],  # non-tiny on 320x240 -> 96 x 60 px
            "point": [0.45, 0.525],
            "instruction": "Open Settings panel",
            "type": "button",
        },
        {
            # Duplicate of first annotation (different case & whitespace)
            "image": {"bytes": _img_bytes(clean_img, "PNG")},
            "image_url": "windows/vscode_toolbar.png",
            "bbox": [0.10, 0.20, 0.16, 0.28],
            "point": [0.13, 0.24],
            "instruction": "  click   explorer ICON ",
            "type": "icon",
        },
        {
            # Whole-screen [root] area > 0.35 -> must drop
            "image": {"bytes": _img_bytes(clean_img, "PNG")},
            "image_url": "windows/vscode_toolbar.png",
            "bbox": [0.0, 0.0, 0.9, 0.9],
            "point": [0.45, 0.45],
            "instruction": "Desktop container",
            "type": "window",
        },
        {
            # [root] instruction -> must drop
            "image": {"bytes": _img_bytes(clean_img, "PNG")},
            "image_url": "windows/vscode_toolbar.png",
            "bbox": [0.10, 0.50, 0.20, 0.60],
            "point": [0.15, 0.55],
            "instruction": "[root] window",
            "type": "window",
        },
        {
            # Degenerate zero-width box -> must drop
            "image": {"bytes": _img_bytes(clean_img, "PNG")},
            "image_url": "windows/vscode_toolbar.png",
            "bbox": [0.20, 0.20, 0.20, 0.30],
            "point": None,
            "instruction": "Broken button",
            "type": "button",
        },
        {
            # Out-of-bounds box -> must drop
            "image": {"bytes": _img_bytes(clean_img, "PNG")},
            "image_url": "windows/vscode_toolbar.png",
            "bbox": [1.5, 1.5, 1.8, 1.8],
            "point": None,
            "instruction": "Offscreen button",
            "type": "button",
        },
        {
            # Empty instruction -> must drop
            "image": {"bytes": _img_bytes(clean_img, "PNG")},
            "image_url": "windows/vscode_toolbar.png",
            "bbox": [0.2, 0.2, 0.3, 0.3],
            "point": None,
            "instruction": "   ",
            "type": "button",
        },
        {
            # Leaked eval image -> must be 100% blocked!
            "image": {"bytes": _img_bytes(leak_img, "PNG")},
            "image_url": "windows/secret_eval.png",
            "bbox": [0.2, 0.2, 0.4, 0.4],
            "point": [0.3, 0.3],
            "instruction": "Leaked target",
            "type": "button",
        },
    ]
    pq_buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), pq_buf)
    with tarfile.open(path, "w:") as tf:
        _add_tar_bytes(tf, "data/train-00000-of-00001.parquet", pq_buf.getvalue())
        _add_tar_bytes(tf, "README.md", b"# ShowUI-desktop test fixture\n")


def _write_osatlas_tar(path: Path, domain: str, img: Image.Image, split_parts: int = 1, leak_img: Image.Image | None = None) -> None:
    entries = {f"{domain}_shot_1.png": _img_bytes(img, "PNG")}
    ann = [
        {
            "img_filename": f"{domain}_shot_1.png",
            "elements": [
                {"instruction": f"{domain} File menu", "bbox": [0.05, 0.05, 0.20, 0.14], "data_type": "text"},
                {"instruction": f"{domain} Save icon", "bbox": [0.25, 0.05, 0.30, 0.12], "data_type": "icon"},
                # Tiny <4px side -> must drop
                {"instruction": f"{domain} Micro sliver", "bbox": [0.50, 0.50, 0.505, 0.55], "data_type": "icon"},
                # Ambiguous same instruction with divergent boxes -> BOTH must drop
                {"instruction": "Duplicate Menu", "bbox": [0.10, 0.30, 0.20, 0.40], "data_type": "text"},
                {"instruction": "Duplicate Menu", "bbox": [0.60, 0.30, 0.70, 0.40], "data_type": "text"},
            ],
        }
    ]
    if leak_img is not None:
        entries["mutant_eval_copy.png"] = _img_bytes(leak_img, "JPEG", quality=45)
        ann.append(
            {
                "img_filename": "mutant_eval_copy.png",
                "elements": [{"instruction": "Should be blocked", "bbox": [0.2, 0.2, 0.4, 0.4], "data_type": "button"}],
            }
        )
    zbytes = _zip_bytes(entries)
    with tarfile.open(path, "w:") as tf:
        _add_tar_bytes(tf, f"desktop_domain/{domain}_splited.json", json.dumps(ann).encode("utf-8"))
        if split_parts == 1:
            _add_tar_bytes(tf, f"desktop_domain/{domain}_images.zip", zbytes)
        else:
            chunk = (len(zbytes) + split_parts - 1) // split_parts
            suffixes = ["aa", "ab", "ac", "ad"]
            for i in range(split_parts):
                part = zbytes[i * chunk : (i + 1) * chunk]
                _add_tar_bytes(tf, f"desktop_domain/{domain}_image_{suffixes[i]}", part)


def _write_aria_ui_tar(path: Path, clean_img: Image.Image, bad_img: Image.Image) -> None:
    clean_ann = [
        {
            "img_filename": "ubuntu_app_01.png",
            "elements": [
                {
                    "tag": "push button",
                    "name": "Apply Changes",
                    "position (top-left x&y)": [20, 30],
                    "size (w&h)": [80, 28],
                    # LLM field MUST be stripped (so if name were absent, it wouldn't leak in!)
                    "instruction": "LLM HALLUCINATED LABEL",
                    "element_caption": "LLM CAPTION",
                },
                {
                    "tag": "menu item",
                    "name": "",
                    "text": "",
                    "description": "",
                    "position (top-left x&y)": [120, 30],
                    "size (w&h)": [60, 24],
                    # ONLY LLM instruction present -> after stripping LLM fields, MUST be dropped!
                    "instruction": "LLM ONLY LABEL",
                },
            ],
        }
    ]
    deprecated_ann = [
        {
            "img_filename": "deprecated_bad.png",
            "elements": [
                {
                    "tag": "button",
                    "name": "Must Never Appear",
                    "position (top-left x&y)": [10, 10],
                    "size (w&h)": [50, 30],
                }
            ],
        }
    ]
    with tarfile.open(path, "w:") as tf:
        _add_tar_bytes(
            tf,
            "desktop/aria_ui_desktop_fix_batch_2_with_instructions.json",
            json.dumps(clean_ann).encode("utf-8"),
        )
        _add_tar_bytes(
            tf,
            "desktop/screenshots_fix_batch2.zip",
            _zip_bytes({"ubuntu_app_01.png": _img_bytes(clean_img, "PNG")}),
        )
        # Deprecated files MUST be skipped cleanly
        _add_tar_bytes(tf, "desktop/aria_ui_desktop.json", json.dumps(deprecated_ann).encode("utf-8"))
        _add_tar_bytes(
            tf,
            "desktop/screenshots.zip",
            _zip_bytes({"deprecated_bad.png": _img_bytes(bad_img, "PNG")}),
        )


def _write_aguvis_tar(path: Path, omni_img: Image.Image, guienv_img: Image.Image) -> None:
    omniact = [
        {
            "image": "omni_win_01.png",
            "conversations": [
                {"from": "human", "value": "<image>\nClick the submit button"},
                {"from": "gpt", "value": "pyautogui.click(x=0.45, y=0.60)"},
            ],
        }
    ]
    guienv = [
        {
            "image": "guienv_mac_01.png",
            "conversations": [
                {"from": "human", "value": "<image>\nSelect the search bar"},
                {"from": "gpt", "value": "bbox=[0.20, 0.10, 0.70, 0.18]"},
                {"from": "human", "value": "<image>\nTap refresh icon"},
                {"from": "gpt", "value": "click(0.80, 0.14)"},
            ],
        }
    ]
    with tarfile.open(path, "w:") as tf:
        _add_tar_bytes(tf, "omniact_fix.json", json.dumps(omniact).encode("utf-8"))
        _add_tar_bytes(tf, "omniact.zip", _zip_bytes({"omni_win_01.png": _img_bytes(omni_img, "PNG")}))
        _add_tar_bytes(tf, "guienv.json", json.dumps(guienv).encode("utf-8"))
        _add_tar_bytes(tf, "guienvs.zip", _zip_bytes({"guienv_mac_01.png": _img_bytes(guienv_img, "PNG")}))


def _write_gui360_archives(img_tar_gz: Path, ann_tar: Path, test_tar_gz: Path, img: Image.Image) -> None:
    clean_train_ann = [
        {
            "images": ["images/train/excel_001.png"],
            "conversation": [
                {"from": "human", "value": "<image>\nParse UIA controls"},
                {
                    "from": "gpt",
                    "value": json.dumps(
                        [
                            {
                                "source": "uia",
                                "control_text": "Bold",
                                "control_type": "Button",
                                "control_rect": {"left": 10, "top": 12, "right": 32, "bottom": 34},
                            },
                            {
                                "source": "llm_synthetic",
                                "control_text": "Should Be Ignored",
                                "control_type": "Button",
                                "control_rect": {"left": 50, "top": 50, "right": 90, "bottom": 90},
                            },
                        ]
                    ),
                },
            ],
        }
    ]
    forbidden_thought_ann = [
        {
            "images": ["train/excel_001.png"],
            "uia_controls_info": [
                {"control_text": "Forbidden Thought", "control_rect": [100, 100, 150, 130]},
            ],
        }
    ]
    with tarfile.open(ann_tar, "w:") as tf:
        _add_tar_bytes(
            tf,
            "processed_data/screen_parsing_train/training_data.json",
            json.dumps(clean_train_ann).encode("utf-8"),
        )
        _add_tar_bytes(
            tf,
            "processed_data/thought_train/bad.json",
            json.dumps(forbidden_thought_ann).encode("utf-8"),
        )
    with tarfile.open(img_tar_gz, "w:gz") as tf:
        _add_tar_bytes(tf, "images/images/train/excel_001.png", _img_bytes(img, "PNG"))
    with tarfile.open(test_tar_gz, "w:gz") as tf:
        _add_tar_bytes(tf, "test/forbidden_test.png", _img_bytes(img, "PNG"))


def _write_uground_tar(path: Path, img: Image.Image) -> None:
    rows = [
        {
            "image": {"bytes": _img_bytes(img, "PNG")},
            "width": img.width,
            "height": img.height,
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nDescription: Sign in link\nAnswer:"},
                    {"from": "gpt", "value": "(160, 120)"},
                ]
            ),
        },
        {
            # Out-of-bounds pixel point -> must drop
            "image": {"bytes": _img_bytes(img, "PNG")},
            "width": img.width,
            "height": img.height,
            "conversations": json.dumps(
                [
                    {"from": "human", "value": "<image>\nDescription: OOB point\nAnswer:"},
                    {"from": "gpt", "value": "(999, 999)"},
                ]
            ),
        },
    ]
    pq_buf = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), pq_buf)
    with tarfile.open(path, "w:") as tf:
        _add_tar_bytes(tf, "data/train-00000-of-00908.parquet", pq_buf.getvalue())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_fail_closed_on_empty_eval_index(tmp_path: Path) -> None:
    src_dir = tmp_path / "raw"
    src_dir.mkdir()
    out_dir = tmp_path / "out"
    with pytest.raises(RuntimeError, match="FAIL-CLOSED"):
        packer.main(
            [
                "--source-dir",
                str(src_dir),
                "--out-wds-dir",
                str(out_dir),
            ]
        )


def test_no_rclone_invocation_in_source() -> None:
    src = (TRAINING_DIR / "pack_v10_datamaxx.py").read_text(encoding="utf-8")
    assert "import subprocess" not in src
    assert "subprocess." not in src
    assert "os.system(" not in src


def test_mutant_leak_rejection_exact_resized_jpeg_quadrant(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_sspro"
    eval_dir.mkdir()
    eval_img = _make_rich_ui_image(seed=1001, w=400, h=300)
    eval_img.save(eval_dir / "sspro_fake_001.png", format="PNG")

    idx, counts = packer.build_eval_index_from_local_dirs([f"screenspot_pro={eval_dir}"])
    assert counts == {"screenspot_pro": 1}
    gate = packer.FourHashLeakageGate(idx)

    # 1. Exact copy
    leaked, reason = gate.check_image(eval_img, packer.compute_image_sha256(eval_img), filename="unrelated.png")
    assert leaked, "exact eval copy escaped"
    assert "sha256_match" in reason or "dhash_match" in reason

    # 2. Slightly resized (0.85x) copy
    resized = eval_img.resize((340, 255), Image.Resampling.BICUBIC)
    leaked_r, _ = gate.check_image(resized, packer.compute_image_sha256(resized), filename="renamed_resize.png")
    assert leaked_r, "resized eval mutant escaped"

    # 3. Resized + JPEG-recompressed (q=45) mutant
    jpeg_buf = _img_bytes(resized, fmt="JPEG", quality=45)
    jpeg_mutant = Image.open(io.BytesIO(jpeg_buf)).convert("RGB")
    leaked_j, _ = gate.check_image(jpeg_mutant, packer.compute_image_sha256(jpeg_mutant), filename="recompressed.jpg")
    assert leaked_j, "resized+JPEG eval mutant escaped"

    # 4. Quadrant crop leak (top-left quadrant of eval image)
    tl_quad = eval_img.crop((0, 0, eval_img.width // 2, eval_img.height // 2))
    leaked_q, _ = gate.check_image(tl_quad, packer.compute_image_sha256(tl_quad), filename="quad_crop.png")
    assert leaked_q, "quadrant crop eval mutant escaped"

    # 5. Blocked source tag
    unrelated = _make_rich_ui_image(seed=2026, w=400, h=300)
    leaked_t, reason_t = gate.check_image(
        unrelated, packer.compute_image_sha256(unrelated), filename="ok.png", raw_source_tag="osworld_g"
    )
    assert leaked_t and "blocked_source_tag" in reason_t

    # 6. Completely unrelated screenshot must PASS
    leaked_clean, reason_clean = gate.check_image(
        unrelated, packer.compute_image_sha256(unrelated), filename="clean_desktop.png", raw_source_tag="osatlas_linux"
    )
    assert not leaked_clean, f"false positive on unrelated image: {reason_clean}"


def test_all_six_sources_pack_hygiene_resume_and_wds_roundtrip(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval_osworld"
    eval_dir.mkdir()
    eval_img = _make_rich_ui_image(seed=9001, w=320, h=240)
    eval_img.save(eval_dir / "fake_eval_screen.png")

    src_dir = tmp_path / "raw_desktop"
    src_dir.mkdir()

    # Build 6 distinct source archives (+ split Windows ZIP64 + forbidden GUI-360 test archive)
    _write_showui_tar(src_dir / "showui_desktop.tar", _make_rich_ui_image(1), eval_img)
    _write_osatlas_tar(src_dir / "os_atlas_desktop_linux.tar", "linux", _make_rich_ui_image(2), split_parts=1)
    _write_osatlas_tar(src_dir / "os_atlas_desktop_macos.tar", "macos", _make_rich_ui_image(3), split_parts=1)
    _write_osatlas_tar(
        src_dir / "os_atlas_desktop_windows.tar",
        "windows",
        _make_rich_ui_image(4),
        split_parts=3,
        leak_img=eval_img.resize((288, 216), Image.Resampling.BICUBIC),
    )
    _write_aria_ui_tar(src_dir / "aria_ui_desktop.tar", _make_rich_ui_image(5), _make_rich_ui_image(55))
    _write_aguvis_tar(src_dir / "aguvis_stage1_desktop.tar", _make_rich_ui_image(6), _make_rich_ui_image(7))
    _write_gui360_archives(
        src_dir / "gui360_train_image.tar.gz",
        src_dir / "gui360_annotations_and_processed.tar",
        src_dir / "gui360_test_image.tar.gz",
        _make_rich_ui_image(8),
    )
    _write_uground_tar(src_dir / "uground_v1_coord_shard_00_p00000_00029.tar", _make_rich_ui_image(9))

    out_dir = tmp_path / "v10_wds"
    idx_out = tmp_path / "v10_eval_idx.json"
    argv = [
        "--source-dir",
        str(src_dir),
        "--out-wds-dir",
        str(out_dir),
        "--work-dir",
        str(tmp_path / "work"),
        "--eval-image-dirs",
        f"osworld_g={eval_dir}",
        "--build-eval-index-out",
        str(idx_out),
        "--shard-size-images",
        "10",
        "--workers",
        "2",
    ]
    assert packer.main(argv) == 0
    assert idx_out.is_file()

    manifest = json.loads((out_dir / "v10_manifest.json").read_text(encoding="utf-8"))
    by_arch = manifest["archives"]

    # Every source packed cleanly; GUI-360 test archive strictly skipped by policy
    assert by_arch["gui360_test_image.tar.gz"]["status"] == "skipped_policy_test_split"
    assert by_arch["showui_desktop.tar"]["status"] == "done"
    assert by_arch["showui_desktop.tar"]["images_leak_blocked"] == 1
    assert by_arch["showui_desktop.tar"]["kept_annotations"] == 2
    assert by_arch["showui_desktop.tar"]["dropped_duplicate"] == 1
    assert by_arch["showui_desktop.tar"]["dropped_area_root"] == 1
    assert by_arch["showui_desktop.tar"]["dropped_empty_or_root_inst"] == 2
    assert by_arch["showui_desktop.tar"]["dropped_invalid_box"] == 2

    # OS-Atlas split ZIP64 windows caught resized+JPEG mutant leak & dropped sliver + ambiguous dup
    assert by_arch["os_atlas_desktop_windows.tar"]["images_leak_blocked"] == 1
    assert by_arch["os_atlas_desktop_windows.tar"]["kept_annotations"] == 2
    assert by_arch["os_atlas_desktop_windows.tar"]["dropped_min_side"] == 1
    assert by_arch["os_atlas_desktop_windows.tar"]["dropped_duplicate"] == 2

    assert by_arch["os_atlas_desktop_linux.tar"]["kept_annotations"] == 2
    assert by_arch["os_atlas_desktop_macos.tar"]["kept_annotations"] == 2

    # Aria-UI stripped LLM fields and skipped deprecated archive
    assert by_arch["aria_ui_desktop.tar"]["kept_annotations"] == 1
    assert by_arch["aria_ui_desktop.tar"]["dropped_empty_or_root_inst"] == 1
    assert any("skipped_deprecated" in n for n in by_arch["aria_ui_desktop.tar"]["notes"])

    # Aguvis kept 1 omniact point-only + 1 guienv bbox + 1 guienv point-only
    assert by_arch["aguvis_stage1_desktop.tar"]["kept_annotations"] == 3
    assert by_arch["aguvis_stage1_desktop.tar"]["kept_with_bbox"] == 1
    assert by_arch["aguvis_stage1_desktop.tar"]["kept_point_only"] == 2

    # GUI-360 kept only deterministic UIA control (ignored llm_synthetic & thought_train)
    assert by_arch["gui360_train_image.tar.gz"]["kept_annotations"] == 1

    # UGround kept 1 point-only, dropped 1 OOB
    assert by_arch["uground_v1_coord_shard_00_p00000_00029.tar"]["kept_annotations"] == 1
    assert by_arch["uground_v1_coord_shard_00_p00000_00029.tar"]["kept_point_only"] == 1
    assert by_arch["uground_v1_coord_shard_00_p00000_00029.tar"]["dropped_invalid_box"] == 1

    # Verify exact record metadata schema inside shards
    all_instructions: list[str] = []
    seen_sources: set[str] = set()
    for tp in sorted(out_dir.glob("*.tar")):
        with tarfile.open(tp, "r:") as tf:
            for m in tf.getmembers():
                if not m.name.endswith(".json"):
                    continue
                meta = json.loads(tf.extractfile(m).read().decode("utf-8"))  # type: ignore[union-attr]
                for field_name in ("source", "os", "width", "height", "queries"):
                    assert field_name in meta
                for q in meta["queries"]:
                    for qf in ("source", "os", "width", "height", "box_area_px", "is_tiny", "has_bbox", "bbox", "bbox_norm1000"):
                        assert qf in q
                    x1, y1, x2, y2 = q["bbox"]
                    assert 0.0 <= x1 < x2 <= 1.0
                    assert 0.0 <= y1 < y2 <= 1.0
                    seen_sources.add(q["source"])
                    all_instructions.append(q["instruction"])

    assert seen_sources == {
        "showui_desktop",
        "osatlas_linux",
        "osatlas_macos",
        "osatlas_windows",
        "aria_ui_desktop",
        "aguvis_omniact",
        "aguvis_guienv",
        "gui360",
        "uground",
    }
    assert "Must Never Appear" not in all_instructions
    assert "LLM ONLY LABEL" not in all_instructions
    assert "LLM HALLUCINATED LABEL" not in all_instructions
    assert "Should Be Ignored" not in all_instructions
    assert "Forbidden Thought" not in all_instructions
    assert "Leaked target" not in all_instructions
    assert "Should be blocked" not in all_instructions

    # Resume must be a clean no-op with identical shard list & totals
    shards_before = sorted(p.name for p in out_dir.glob("*.tar"))
    assert packer.main(argv + ["--resume"]) == 0
    assert sorted(p.name for p in out_dir.glob("*.tar")) == shards_before

    # REAL round-trip load through training/stage_a/wds_and_zip.py -> MultiQueryPack -> TwoBucketPackPrefetcher
    loaded_idx = ZeroLeakageIndex.load(idx_out)
    wds_stats: dict[str, int] = {}
    records: list[dict] = []
    loaded_sources: set[str] = set()
    point_only_count = 0
    for sha, raw_img, ow, oh, samples in iter_extra_wds_shard_samples(
        wds_dir=out_dir,
        leakage_idx=loaded_idx,
        stats_out=wds_stats,
    ):
        for s in samples:
            loaded_sources.add(s.source_name)
            if s.is_point_only:
                point_only_count += 1
            records.append(
                {
                    "image_sha256": sha,
                    "jpeg_bytes": raw_img,
                    "orig_w": ow,
                    "orig_h": oh,
                    "instruction": s.instruction,
                    "bbox_norm1000": s.bbox_norm1000,
                    "point_norm1000": s.point_norm1000,
                    "source_name": s.source_name,
                    "filename": s.filename,
                    "is_point_only": s.is_point_only,
                }
            )

    assert wds_stats["leaks"] == 0, f"leaked record escaped into WDS shards: {wds_stats}"
    assert loaded_sources == seen_sources
    assert point_only_count == 3  # 1 omniact + 1 guienv click + 1 uground
    assert len(records) == 14

    packs: list[MultiQueryPack] = group_annotations_into_multiquery_packs(
        records, pack_size_k=8, spatial_pack=True, seed=42
    )
    assert len(packs) > 0
    pf = TwoBucketPackPrefetcher(
        packs=packs,
        stage="stage1",
        batch_images_sparse=2,
        batch_images_dense=1,
        sparse_k=2,
        dense_k=8,
        max_text_tokens=32,
        num_workers=2,
        queue_size=2,
        seed=42,
    )
    try:
        bucket_name, pack_k, batch = pf.next_bucket_batch(timeout_s=30.0)
        assert bucket_name in ("sparse", "dense")
        assert pack_k in (2, 8)
        assert "images_u8" in batch
        assert "target_bbox_norm1000" in batch
        assert "target_point_norm1000" in batch
        assert "last_token_idx" in batch
        assert batch["images_u8"].ndim == 4
        assert batch["target_bbox_norm1000"].shape[-1] == 4
        assert batch["target_point_norm1000"].shape[-1] == 2
    finally:
        pf.close()


def test_disk_budget_guard_and_metadata_precision(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    out_dir.mkdir()
    work_dir.mkdir()
    (out_dir / "existing.bin").write_bytes(b"x" * 1024)
    ok, reason = packer._check_disk_budget(out_dir, work_dir, incoming_bytes=2_000_000, max_gb_disk=0.001)
    assert not ok and "disk cap exceeded" in reason

    # Exact tiny & area calculations on 320x240 image
    eval_dir = tmp_path / "ev"
    eval_dir.mkdir()
    _make_rich_ui_image(777, 320, 240).save(eval_dir / "ev.png")
    idx, _ = packer.build_eval_index_from_local_dirs([str(eval_dir)])
    proc = packer.PackProcessor(gate=packer.FourHashLeakageGate(idx))
    st = packer.SourceStats(source="showui_desktop")
    img = _make_rich_ui_image(888, 320, 240)
    anns = [
        packer.RawAnnotation(
            instruction="Small icon",
            source_name="showui_desktop",
            os_name="windows",
            bbox_raw=[0.10, 0.20, 0.16, 0.28],  # 19.2 x 19.2 px -> area 368.64, tiny=True
            coord_space="norm01",
            has_bbox=True,
        ),
        packer.RawAnnotation(
            instruction="Large button",
            source_name="showui_desktop",
            os_name="windows",
            bbox_raw=[0.30, 0.40, 0.60, 0.65],  # 96 x 60 px -> area 5760.0, tiny=False
            coord_space="norm01",
            has_bbox=True,
        ),
    ]
    res = proc.process_image_bundle(img, anns, "showui_desktop", "shot.png", "windows", st)
    assert res is not None
    _key, _jpg, meta = res
    by_i = {q["instruction"]: q for q in meta["queries"]}
    assert by_i["Small icon"]["is_tiny"] is True
    assert by_i["Small icon"]["has_bbox"] is True
    assert abs(by_i["Small icon"]["box_area_px"] - 368.64) < 0.1
    assert by_i["Large button"]["is_tiny"] is False
    assert abs(by_i["Large button"]["box_area_px"] - 5760.0) < 0.1


def test_gdrive_client_token_file_auth(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tok_file = tmp_path / "tok.txt"
    tok_file.write_text("dummy_test_value_1en_never_print\n", encoding="utf-8")
    gd = packer.GDriveV3Client(conf_path=None, token_file=tok_file)
    assert gd.access_token == "dummy_test_value_1en_never_print"
    captured = capsys.readouterr()
    assert "dummy_test_value_1en_never_print" not in captured.out
    assert "dummy_test_value_1en_never_print" not in captured.err

