#!/usr/bin/env python3
"""CPU unit + integration verification suite for Phase 2 Tracks A/B real Linux harvester."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import sys
import tarfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

FACTORY_DIR = Path(__file__).resolve().parent
TRAINING_DIR = FACTORY_DIR.parent
for p in (str(FACTORY_DIR), str(TRAINING_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pro_ui_synth import PARQUET_SCHEMA  # noqa: E402
from real_linux_harvester import (  # noqa: E402
    SOURCE_TAG,
    build_pilot_jobs,
    count_harvester_orphans,
    probe_available_apps,
    verify_and_select_real_annotations,
)
from stage_a_data import iter_extra_wds_shard_samples  # noqa: E402

PILOT_DIR = Path(os.environ.get("REAL_LINUX_PILOT_DIR", str(FACTORY_DIR / "out" / "pilot_real_linux")))


def _load_pilot() -> tuple[dict, pq.Table, list[dict], dict[str, bytes]]:
    manifest_path = PILOT_DIR / "manifest.json"
    parquet_path = PILOT_DIR / "queries.parquet"
    if not manifest_path.is_file() or not parquet_path.is_file():
        pytest.skip(f"real linux pilot not found at {PILOT_DIR}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    images: dict[str, bytes] = {}
    for rel in manifest["shards"]:
        with tarfile.open(PILOT_DIR / rel, "r") as tf:
            for member in tf.getmembers():
                if member.name.endswith(".jpg"):
                    f = tf.extractfile(member)
                    assert f is not None
                    images[member.name] = f.read()
    return manifest, table, rows, images


def test_probe_finds_isolated_xvfb_and_pro_apps() -> None:
    info = probe_available_apps(Path("<home>/.local/opt/xvfb-rootfs"))
    assert info["mode"] in ("bwrap_rootfs", "host_xvfb")
    assert "inkscape" in info["apps"]
    assert len(info["apps"]) >= 5


def test_verify_filters_blank_ghosts_oob_and_duplicates() -> None:
    # Build synthetic 640x480 canvas with one crisp icon and blank regions elsewhere
    rgb = np.full((480, 640, 3), 230, dtype=np.uint8)
    # Crisp 20x20 red icon with internal border/cross at (40, 40, 60, 60)
    rgb[40:60, 40:60] = [220, 40, 40]
    rgb[48:52, 42:58] = [255, 255, 255]
    rgb[42:58, 48:52] = [255, 255, 255]
    # Second crisp text-like control at (120, 40, 200, 62)
    rgb[42:58, 125:195:4] = [20, 20, 20]

    raw_elems = [
        # Valid icon
        {
            "bbox_px": [40, 40, 60, 60],
            "role": "push button",
            "region": "top_toolbar",
            "group_id": "tb1",
            "label": "Save",
            "name": "Save",
            "elem_type": "icon",
        },
        # Duplicate overlapping icon (should be dropped)
        {
            "bbox_px": [41, 41, 61, 61],
            "role": "push button",
            "region": "top_toolbar",
            "group_id": "tb1",
            "label": "Save Duplicate",
            "name": "Save Duplicate",
            "elem_type": "icon",
        },
        # Blank ghost AT-SPI box over flat gray (should be dropped)
        {
            "bbox_px": [300, 300, 330, 330],
            "role": "push button",
            "region": "workspace",
            "group_id": "ws1",
            "label": "Ghost",
            "name": "Ghost",
            "elem_type": "icon",
        },
        # Out-of-bounds box (should be dropped)
        {
            "bbox_px": [630, 470, 660, 500],
            "role": "push button",
            "region": "status_bar",
            "group_id": "sb1",
            "label": "OOB",
            "name": "OOB",
            "elem_type": "icon",
        },
        # Oversized container (should be dropped)
        {
            "bbox_px": [0, 0, 600, 400],
            "role": "panel",
            "region": "workspace",
            "group_id": "ws2",
            "label": "Big Panel",
            "name": "Big Panel",
            "elem_type": "text",
        },
        # Valid text control
        {
            "bbox_px": [120, 40, 200, 62],
            "role": "menu item",
            "region": "top_toolbar",
            "group_id": "tb1",
            "label": "Export",
            "name": "Export",
            "elem_type": "text",
        },
    ]

    anns = verify_and_select_real_annotations(raw_elems, rgb, random.Random(7), min_count=1, max_count=10)
    assert len(anns) == 2
    boxes = [a.bbox_xyxy for a in anns]
    assert [40.0, 40.0, 60.0, 60.0] in boxes
    assert [120.0, 40.0, 200.0, 62.0] in boxes
    assert all(a.instruction.strip() != "" for a in anns)


def test_build_pilot_jobs_uses_screenspot_pro_resolutions() -> None:
    jobs = build_pilot_jobs(["inkscape", "gimp", "blender"], seed=11, states_per_app=3)
    assert len(jobs) >= 4
    allowed_res = {(1920, 1080), (2560, 1440), (2560, 1600), (3840, 2160), (3840, 1080)}
    for j in jobs:
        assert (j.width, j.height) in allowed_res
        assert len(j.states) >= 2


def test_pilot_exact_schema_parity_with_track_c() -> None:
    manifest, table, rows, images = _load_pilot()
    assert table.schema.equals(PARQUET_SCHEMA), f"schema mismatch:\n{table.schema}\nvs\n{PARQUET_SCHEMA}"
    assert manifest["num_images"] == len(images)
    assert manifest["num_annotations"] == len(rows)
    assert manifest["num_images"] >= 20
    assert len(manifest["apps_harvested"]) >= 5
    assert manifest["source"] == SOURCE_TAG
    assert manifest["gpu_disabled_env"] is True
    assert manifest["nice_level"] == 10
    assert manifest["orphan_processes_after"] == 0

    seen_sha: dict[str, str] = {}
    for r in rows:
        mname = r["member_name"]
        assert mname in images
        if mname not in seen_sha:
            seen_sha[mname] = hashlib.sha256(images[mname]).hexdigest()
        assert r["image_sha256"] == seen_sha[mname]
        assert r["elem_type"] in ("icon", "text")
        assert isinstance(r["archetype"], str) and r["archetype"] != ""
        assert r["platform"] == "linux"
        assert r["is_point_only"] is False
        assert r["is_present"] is True
        assert r["instruction"].strip() != ""


def test_pilot_iter_extra_wds_shard_samples_compat() -> None:
    manifest, _, rows, _ = _load_pilot()
    streamed_imgs = 0
    streamed_anns = 0
    for sha, raw_img, ow, oh, samples in iter_extra_wds_shard_samples(
        PILOT_DIR,
        leakage_idx=None,
        min_side_px=4.0,
        max_area_frac=0.35,
        min_crop_rgb_std=3.0,
    ):
        assert len(sha) == 64
        assert len(raw_img) > 1000
        assert ow >= 1280 and oh >= 720
        assert len(samples) >= 1
        for s in samples:
            assert s.instruction.strip() != ""
            assert s.is_point_only is False
            assert 0.0 <= s.bbox_norm1000[0] < s.bbox_norm1000[2] <= 1000.0
            assert 0.0 <= s.bbox_norm1000[1] < s.bbox_norm1000[3] <= 1000.0
            streamed_anns += 1
        streamed_imgs += 1

    assert streamed_imgs == manifest["num_images"]
    assert streamed_anns >= int(len(rows) * 0.98)


def test_pilot_bbox_bounds_and_pixel_alignment() -> None:
    _, _, rows, images = _load_pilot()
    img_cache: dict[str, np.ndarray] = {}
    non_blank = 0
    checked = 0

    for r in rows:
        w, h = int(r["width"]), int(r["height"])
        x0, y0, x1, y1 = [float(v) for v in r["bbox_xyxy"]]
        assert 0.0 <= x0 < x1 <= float(w)
        assert 0.0 <= y0 < y1 <= float(h)
        bw, bh = x1 - x0, y1 - y0
        assert bw >= 6.0 and bh >= 6.0
        assert (bw * bh) / float(w * h) <= 0.15

        nx0, ny0, nx1, ny1 = [float(v) for v in r["bbox_norm1000"]]
        assert abs(nx0 - (x0 / w) * 1000.0) < 0.05
        assert abs(ny0 - (y0 / h) * 1000.0) < 0.05
        assert abs(nx1 - (x1 / w) * 1000.0) < 0.05
        assert abs(ny1 - (y1 / h) * 1000.0) < 0.05

        px, py = [float(v) for v in r["point_norm1000"]]
        assert abs(px - 0.5 * (nx0 + nx1)) < 0.05
        assert abs(py - 0.5 * (ny0 + ny1)) < 0.05

        mname = r["member_name"]
        arr = img_cache.get(mname)
        if arr is None:
            im = Image.open(io.BytesIO(images[mname])).convert("RGB")
            assert im.size == (w, h)
            arr = np.asarray(im)
            img_cache[mname] = arr
        ix0, iy0 = int(round(x0)), int(round(y0))
        ix1, iy1 = max(ix0 + 1, int(round(x1))), max(iy0 + 1, int(round(y1)))
        crop = arr[iy0:iy1, ix0:ix1]
        checked += 1
        if float(crop.std()) >= 4.0:
            non_blank += 1

    assert checked >= 200
    assert (non_blank / checked) >= 0.99


def test_zero_orphan_processes_remain() -> None:
    orphans = count_harvester_orphans()
    assert orphans == [], f"found orphan harvester processes: {orphans}"
