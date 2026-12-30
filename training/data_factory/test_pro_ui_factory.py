#!/usr/bin/env python3
"""Pytest verification suite for Phase 2 Track C Pro-UI synthetic data factory."""

from __future__ import annotations

import asyncio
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
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

from archetypes import _extractor_script, render_archetype_html  # noqa: E402
from icon_bank import get_icon_bank  # noqa: E402
from pro_ui_synth import (  # noqa: E402
    FirefoxBiDiCPUWorker,
    InMemoryHTMLServer,
    build_sample_specs,
    generate_dataset,
)
from themes import ARCHETYPES, sample_theme  # noqa: E402

PILOT_DIR = Path(os.environ.get("PRO_UI_PILOT_DIR", str(FACTORY_DIR / "out" / "pilot_200")))

REQUIRED_PARQUET_COLS = {
    "img_id",
    "shard_id",
    "member_name",
    "image_sha256",
    "width",
    "height",
    "bbox_xyxy",
    "bbox_norm1000",
    "point_norm1000",
    "instruction",
    "elem_type",
    "query_family",
    "archetype",
    "application",
    "platform",
    "theme",
    "icon_name",
    "min_px",
    "max_px",
    "area_frac",
    "is_present",
    "is_point_only",
    "source",
}


def _load_pilot() -> tuple[dict, list[dict], dict[str, bytes]]:
    manifest_path = PILOT_DIR / "manifest.json"
    parquet_path = PILOT_DIR / "queries.parquet"
    if not manifest_path.is_file() or not parquet_path.is_file():
        pytest.skip(f"pilot shard not found at {PILOT_DIR}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    table = pq.read_table(parquet_path)
    assert REQUIRED_PARQUET_COLS.issubset(set(table.column_names))
    rows = table.to_pylist()
    images: dict[str, bytes] = {}
    for rel in manifest["shards"]:
        with tarfile.open(PILOT_DIR / rel, "r") as tf:
            for member in tf.getmembers():
                if member.name.endswith(".jpg"):
                    f = tf.extractfile(member)
                    assert f is not None
                    images[member.name] = f.read()
    return manifest, rows, images


def test_icon_bank_has_multi_lib_svgs() -> None:
    bank = get_icon_bank()
    assert len(bank.concepts) >= 150
    libs_seen = {lib for c in bank.concepts.values() for lib, _ in c.candidates}
    assert {"lucide", "codicon", "bootstrap"}.issubset(libs_seen)
    for cid in ("cut", "magnet", "play", "save", "settings", "zoom_fit", "close"):
        ic = bank.resolve(cid, random.Random(123))
        assert "<svg" in ic.svg and "viewBox" in ic.svg


def test_pilot_schema_integrity_and_sha256() -> None:
    manifest, rows, images = _load_pilot()
    assert manifest["num_images"] == len(images)
    assert manifest["num_annotations"] == len(rows)
    assert manifest["num_images"] >= 200
    assert manifest["num_annotations"] >= 2400

    # Check mean annotations per image supports K=8 shared-prefix packing
    assert manifest["mean_anns_per_image"] >= 10.0

    seen_sha: dict[str, str] = {}
    per_img_count: dict[str, int] = {}
    for r in rows:
        mname = r["member_name"]
        assert mname in images
        if mname not in seen_sha:
            seen_sha[mname] = hashlib.sha256(images[mname]).hexdigest()
        assert r["image_sha256"] == seen_sha[mname]
        assert r["instruction"].strip() != ""
        assert r["elem_type"] in ("icon", "text")
        assert r["archetype"] in ARCHETYPES
        assert r["is_point_only"] is False
        per_img_count[r["img_id"]] = per_img_count.get(r["img_id"], 0) + 1

    assert min(per_img_count.values()) >= 8
    assert max(per_img_count.values()) <= 20


def test_pilot_bbox_exact_bounds_and_visual_content() -> None:
    manifest, rows, images = _load_pilot()
    img_cache: dict[str, Image.Image] = {}
    rng = random.Random(0)
    sampled_members = set(rng.sample(sorted(images.keys()), k=min(40, len(images))))
    non_blank_checked = 0
    non_blank_passed = 0

    for r in rows:
        w, h = int(r["width"]), int(r["height"])
        x0, y0, x1, y1 = [float(v) for v in r["bbox_xyxy"]]
        assert 0.0 <= x0 < x1 <= float(w)
        assert 0.0 <= y0 < y1 <= float(h)
        bw, bh = x1 - x0, y1 - y0
        assert bw >= 6.0 and bh >= 6.0
        assert (bw * bh) / float(w * h) <= 0.25

        nx0, ny0, nx1, ny1 = [float(v) for v in r["bbox_norm1000"]]
        assert abs(nx0 - (x0 / w) * 1000.0) < 0.05
        assert abs(ny0 - (y0 / h) * 1000.0) < 0.05
        assert abs(nx1 - (x1 / w) * 1000.0) < 0.05
        assert abs(ny1 - (y1 / h) * 1000.0) < 0.05

        px, py = [float(v) for v in r["point_norm1000"]]
        assert abs(px - 0.5 * (nx0 + nx1)) < 0.05
        assert abs(py - 0.5 * (ny0 + ny1)) < 0.05

        mname = r["member_name"]
        if mname in sampled_members:
            im = img_cache.get(mname)
            if im is None:
                im = Image.open(io.BytesIO(images[mname])).convert("RGB")
                assert im.size == (w, h)
                img_cache[mname] = im
            crop = np.asarray(im.crop((int(x0), int(y0), max(int(x0) + 1, int(x1)), max(int(y0) + 1, int(y1)))))
            non_blank_checked += 1
            if float(crop.std()) > 4.0:
                non_blank_passed += 1

    assert non_blank_checked >= 200
    assert (non_blank_passed / non_blank_checked) >= 0.99


def test_pilot_tiny_icon_and_resolution_distributions() -> None:
    manifest, rows, _ = _load_pilot()
    assert manifest["icon_share"] >= 0.50
    tiny_either = sum(1 for r in rows if r["max_px"] < 25.0 or r["area_frac"] < 0.0005)
    assert (tiny_either / len(rows)) >= 0.50
    assert manifest["tiny_lt25px_share"] >= 0.50
    assert manifest["gt_1080p_share"] >= 0.78
    assert 0.08 <= manifest["ultrawide_32_9_share"] <= 0.25
    assert set(manifest["archetype_histogram"].keys()) == set(ARCHETYPES)
    assert manifest["imgs_per_sec"] > 0.0
    assert manifest["gpu_disabled_env"] is True


def test_deterministic_seed_reproducibility() -> None:
    specs_a = build_sample_specs(count=24, seed=99)
    specs_b = build_sample_specs(count=24, seed=99)
    assert specs_a == specs_b

    bank = get_icon_bank()
    rng_a = random.Random(specs_a[0].seed)
    rng_b = random.Random(specs_b[0].seed)
    th_a = sample_theme(rng_a, specs_a[0].archetype)
    th_b = sample_theme(rng_b, specs_b[0].archetype)
    html_a, app_a = render_archetype_html(
        specs_a[0].archetype, bank, rng_a, th_a, specs_a[0].width, specs_a[0].height, specs_a[0].platform, specs_a[0].font_scale
    )
    html_b, app_b = render_archetype_html(
        specs_b[0].archetype, bank, rng_b, th_b, specs_b[0].width, specs_b[0].height, specs_b[0].platform, specs_b[0].font_scale
    )
    assert app_a == app_b
    assert html_a == html_b


def test_browser_occlusion_filter_and_pixel_determinism(tmp_path: Path) -> None:
    """Verify headless Firefox drops occluded DOM elements and reproduces exact bboxes."""

    async def _check() -> None:
        srv = InMemoryHTMLServer()
        try:
            doc = (
                "<!DOCTYPE html><html><body style='margin:0;background:#111'>"
                "<button id='vis' style='position:fixed;left:40px;top:40px;width:20px;height:20px;background:#e11d48;border:0' "
                "data-gt='{\"tool_id\":\"vis\",\"elem_type\":\"icon\",\"region\":\"tb\"}'></button>"
                "<button id='occ' style='position:fixed;left:200px;top:200px;width:20px;height:20px;background:#3b82f6;border:0' "
                "data-gt='{\"tool_id\":\"occ\",\"elem_type\":\"icon\",\"region\":\"tb\"}'></button>"
                "<div style='position:fixed;left:180px;top:180px;width:120px;height:120px;background:#222;z-index:900'></div>"
                + _extractor_script("")
                + "</body></html>"
            )
            url = srv.put("occ.html", doc)
            async with FirefoxBiDiCPUWorker(640, 480) as ff:
                await ff.navigate(url)
                gt = await ff.extract_gt()
                ids = [e["tool_id"] for e in gt["elements"]]
                assert ids == ["vis"]
                assert gt["elements"][0]["bbox_px"] == [40, 40, 60, 60]
        finally:
            srv.close()

    asyncio.run(_check())

    # End-to-end mini determinism check across two fresh runs
    d1 = tmp_path / "r1"
    d2 = tmp_path / "r2"
    asyncio.run(generate_dataset(out_dir=d1, count=4, seed=123, num_workers=1, preview_dir=None))
    asyncio.run(generate_dataset(out_dir=d2, count=4, seed=123, num_workers=1, preview_dir=None))
    t1 = pq.read_table(d1 / "queries.parquet").to_pylist()
    t2 = pq.read_table(d2 / "queries.parquet").to_pylist()
    assert len(t1) == len(t2) and len(t1) >= 40
    for a, b in zip(t1, t2):
        assert a["img_id"] == b["img_id"]
        assert a["bbox_xyxy"] == b["bbox_xyxy"]
        assert a["instruction"] == b["instruction"]
        assert a["elem_type"] == b["elem_type"]
