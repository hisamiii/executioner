#!/usr/bin/env python3
"""Standalone $0 CU, CPU-only real native Linux pro-app harvester (Phase 2 Tracks A/B).

Captures real GTK/VCL/Blender Linux desktop screenshots + pixel-exact grounding bboxes
inside isolated private Xvfb + dbus + AT-SPI2 sessions (via unprivileged bubblewrap
when host is Wayland-only, with zero /dev/dri, zero host X11/Wayland sockets, and
--unshare-pid so zero windows pop up and zero orphan processes survive).

Outputs the exact same WebDataset `.tar` + Zstd `queries.parquet` + `manifest.json`
schema as Track C (`training/data_factory/pro_ui_synth.py`), and embeds `queries` inside
each shard's `<key>.json` so `iter_extra_wds_shard_samples` streams them natively.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

FACTORY_DIR = Path(__file__).resolve().parent
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

from pro_ui_synth import PARQUET_SCHEMA  # noqa: E402
from query_gen import SelectedAnnotation, _compute_sibling_relations, _iou, _ordinal, _screen_quadrant  # noqa: E402

SOURCE_TAG = "real_linux_harvester_track_ab"
DEFAULT_ROOTFS = Path("<home>/.local/opt/xvfb-rootfs")
DEFAULT_SHARD_SIZE = 500
DEFAULT_JPEG_QUALITY = 82

# ScreenSpot-Pro matched resolution pool (heavy >1080p + 32:9 ultrawide)
PRO_RESOLUTIONS: list[tuple[int, int, float]] = [
    (2560, 1440, 0.34),
    (3840, 2160, 0.18),
    (2560, 1600, 0.18),
    (1920, 1080, 0.14),
    (3840, 1080, 0.16),
]

APP_STATES: dict[str, list[str]] = {
    "inkscape": ["default", "layers_dock", "fill_stroke_dock", "doc_props_dialog", "file_menu", "edit_menu", "path_menu"],
    "gimp": ["default", "layers_tab", "brushes_dock", "file_menu", "image_menu", "filters_menu"],
    "libreoffice_calc": ["default", "styles_panel", "find_bar", "file_menu", "format_menu", "data_menu"],
    "libreoffice_writer": ["default", "navigator_panel", "find_bar", "insert_menu", "tools_menu"],
    "libreoffice_impress": ["default", "styles_panel", "slide_menu", "view_menu"],
    "geany": ["default", "find_dialog", "replace_dialog", "build_menu", "prefs_dialog"],
    "thunar": ["default", "view_list", "view_icons", "go_menu", "edit_menu"],
    "blender": [
        "Layout",
        "Modeling",
        "Sculpting",
        "UV Editing",
        "Shading",
        "Animation",
        "Compositing",
        "Geometry Nodes",
    ],
}

# Verified functional phrasing enrichment for common pro-app controls (zero LLM)
_ICON_FUNC_TEMPLATES = (
    "{label}",
    "click {label}",
    "click the {label} icon",
    "{label} in the {region}",
    "use {label} in the {region}",
)

_ICON_VISUAL_TEMPLATES = (
    "the {label} icon in the {region}",
    "the button for {label} at the {quad}",
    "the small {label} toolbar button",
)


def _cpu_only_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["GALLIUM_DRIVER"] = "llvmpipe"
    return env


def _nice_preexec() -> None:
    try:
        os.nice(10)
    except OSError:
        pass


def probe_available_apps(rootfs: Path | None = None) -> dict[str, Any]:
    """Probe which real Linux pro apps and isolation tools are available."""
    has_host_xvfb = shutil.which("Xvfb") is not None
    has_bwrap = shutil.which("bwrap") is not None
    use_rootfs = rootfs is not None and (rootfs / "usr" / "bin" / "Xvfb").is_file() and has_bwrap

    apps_found: dict[str, str] = {}
    check_cmds = {
        "inkscape": "inkscape",
        "gimp": "gimp",
        "libreoffice_calc": "libreoffice",
        "libreoffice_writer": "libreoffice",
        "libreoffice_impress": "libreoffice",
        "geany": "geany",
        "thunar": "thunar",
        "blender": "blender",
    }
    if use_rootfs:
        assert rootfs is not None
        for key, bin_name in check_cmds.items():
            for cand in (rootfs / "usr" / "bin" / bin_name, rootfs / "bin" / bin_name):
                if cand.exists():
                    apps_found[key] = f"bwrap:{cand}"
                    break
    else:
        for key, bin_name in check_cmds.items():
            p = shutil.which(bin_name)
            if p:
                apps_found[key] = p
        # Also report extra host tools
        for extra in ("code", "kicad", "krita", "darktable", "audacity", "xfce4-terminal", "firefox"):
            p = shutil.which(extra)
            if p:
                apps_found[extra] = p

    return {
        "mode": "bwrap_rootfs" if use_rootfs else ("host_xvfb" if has_host_xvfb else "unavailable"),
        "rootfs": str(rootfs) if use_rootfs else None,
        "has_bwrap": has_bwrap,
        "has_host_xvfb": has_host_xvfb,
        "apps": apps_found,
    }


def sample_pro_resolution(rng: random.Random) -> tuple[int, int]:
    res = [(w, h) for w, h, _ in PRO_RESOLUTIONS]
    weights = [wt for _, _, wt in PRO_RESOLUTIONS]
    return rng.choices(res, weights=weights, k=1)[0]


def _normalize_label(s: str) -> str:
    out = re.sub(r"\s+", " ", (s or "").strip())
    out = out.replace("...", "").strip(" :.")
    return out


def _build_real_query(
    el: dict[str, Any],
    width: int,
    height: int,
    rng: random.Random,
    used_lower: set[str],
) -> tuple[str, str]:
    label = _normalize_label(str(el.get("label") or el.get("name") or el.get("desc") or ""))
    role = str(el.get("role") or "button").lower()
    region = str(el.get("region_label") or el.get("region") or "toolbar").replace("_", " ")
    elem_type = str(el.get("elem_type") or "text")
    cx = 0.5 * (el["box"][0] + el["box"][2])
    cy = 0.5 * (el["box"][1] + el["box"][3])
    quad = _screen_quadrant(cx, cy, width, height)

    candidates: list[tuple[str, str]] = []
    if elem_type == "icon":
        if label:
            for tpl in _ICON_FUNC_TEMPLATES:
                candidates.append(("functional", tpl.format(label=label, region=region)))
            for tpl in _ICON_VISUAL_TEMPLATES:
                candidates.append(("visual_icon", tpl.format(label=label, region=region, quad=quad)))
        axis = el.get("_axis")
        idx = el.get("_idx")
        idx_rev = el.get("_idx_rev")
        total = int(el.get("_total", 0))
        if axis == "h" and idx and total >= 3:
            if idx <= 6:
                candidates.append(("spatial", f"the {_ordinal(idx)} icon from the left in the {region}"))
            if idx_rev and idx_rev <= 4:
                candidates.append(("spatial", f"the {_ordinal(idx_rev)} icon from the right in the {region}"))
        elif axis == "v" and idx and total >= 3:
            if idx <= 7:
                candidates.append(("spatial", f"the {_ordinal(idx)} icon from the top in the {region}"))
            if idx_rev and idx_rev <= 4:
                candidates.append(("spatial", f"the {_ordinal(idx_rev)} icon from the bottom in the {region}"))
        prev_el = el.get("_prev")
        next_el = el.get("_next")
        if prev_el is not None:
            anc = _normalize_label(str(prev_el.get("label") or prev_el.get("name") or ""))
            if anc and anc.lower() != label.lower():
                rel = "to the right of" if axis == "h" else "directly below"
                candidates.append(("spatial", f'the icon {rel} "{anc}" in the {region}'))
        if next_el is not None:
            anc = _normalize_label(str(next_el.get("label") or next_el.get("name") or ""))
            if anc and anc.lower() != label.lower():
                rel = "to the left of" if axis == "h" else "directly above"
                candidates.append(("spatial", f'the icon {rel} "{anc}" in the {region}'))
    else:
        if label:
            candidates.append(("label", label))
            candidates.append(("label", f"click {label} in the {region}"))
            if role == "page tab":
                candidates.append(("label", f"switch to the {label} tab"))
            elif "menu" in role and "popup" in region:
                candidates.append(("label", f"select {label} from the open menu"))
            elif "menu" in role:
                candidates.append(("label", f"open the {label} menu"))
            elif role == "check box":
                candidates.append(("functional", f"toggle {label}"))
            elif role == "combo box":
                candidates.append(("functional", f"open the {label} dropdown"))
            elif role == "tree item":
                candidates.append(("label", f"select {label} in the {region}"))
            candidates.append(("spatial", f"{label} at the {quad}"))

    if not candidates:
        return f"click the {role} in the {region}", "functional"

    if elem_type == "icon":
        fam_weights = {"functional": 0.45, "visual_icon": 0.25, "spatial": 0.30}
        avail_fams = sorted({f for f, _ in candidates})
        chosen_fam = rng.choices(avail_fams, weights=[fam_weights.get(f, 0.2) for f in avail_fams], k=1)[0]
        fam_cands = [c for c in candidates if c[0] == chosen_fam]
        rng.shuffle(fam_cands)
        for fam, txt in fam_cands:
            if txt.lower() not in used_lower:
                return txt, fam

    rng.shuffle(candidates)
    for fam, txt in candidates:
        if txt.lower() not in used_lower:
            return txt, fam
    return candidates[0][1], candidates[0][0]


def verify_and_select_real_annotations(
    raw_elements: list[dict[str, Any]],
    rgb: np.ndarray,
    rng: random.Random,
    min_count: int = 8,
    max_count: int = 24,
    min_rgb_std: float = 4.5,
    min_edge_grad: float = 6.0,
) -> list[SelectedAnnotation]:
    """Validate pixel alignment/variance, compute sibling spatial graphs, and emit Track C annotations."""
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    valid: list[dict[str, Any]] = []

    for raw in raw_elements:
        bbox = raw.get("bbox_px") or raw.get("bbox_xyxy") or []
        if len(bbox) != 4:
            continue
        x0, y0, x1, y1 = [float(v) for v in bbox]
        if x0 < -1.0 or y0 < -1.0 or x1 > width + 1.0 or y1 > height + 1.0:
            continue
        x0 = max(0.0, min(float(width), x0))
        y0 = max(0.0, min(float(height), y0))
        x1 = max(0.0, min(float(width), x1))
        y1 = max(0.0, min(float(height), y1))
        bw, bh = x1 - x0, y1 - y0
        if bw < 6.0 or bh < 6.0:
            continue
        area_frac = (bw * bh) / max(1.0, float(width * height))
        if area_frac > 0.15:
            continue
        box = [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]
        if any(_iou(box, prev["box"]) > 0.72 for prev in valid):
            continue

        # Pixel variance + edge contrast verification (rejects blank/offscreen AT-SPI ghosts!)
        ix0, iy0 = int(round(x0)), int(round(y0))
        ix1, iy1 = max(ix0 + 1, int(round(x1))), max(iy0 + 1, int(round(y1)))
        crop = rgb[iy0:iy1, ix0:ix1]
        if crop.size == 0 or float(crop.std()) < min_rgb_std:
            continue
        gray = crop.mean(axis=2)
        gx = float(np.abs(np.diff(gray, axis=1)).max()) if gray.shape[1] > 1 else 0.0
        gy = float(np.abs(np.diff(gray, axis=0)).max()) if gray.shape[0] > 1 else 0.0
        if max(gx, gy) < min_edge_grad:
            continue

        rec = dict(raw)
        rec["box"] = box
        rec["elem_type"] = "icon" if raw.get("elem_type") == "icon" else "text"
        rec["min_px"] = min(bw, bh)
        rec["max_px"] = max(bw, bh)
        rec["area_frac"] = area_frac
        valid.append(rec)

    if not valid:
        return []

    _compute_sibling_relations(valid)

    # Bias selection toward tiny icons (<25px) and compact icons, while keeping popup/menu/text variety
    icons_tiny = [e for e in valid if e["elem_type"] == "icon" and e["max_px"] < 25.0]
    icons_other = [e for e in valid if e["elem_type"] == "icon" and e["max_px"] >= 25.0]
    texts_popup = [e for e in valid if e["elem_type"] == "text" and ("popup" in str(e.get("region", "")) or "dialog" in str(e.get("region", "")))]
    texts_other = [e for e in valid if e["elem_type"] == "text" and e not in texts_popup]

    for pool in (icons_tiny, icons_other, texts_popup, texts_other):
        rng.shuffle(pool)

    target_k = min(len(valid), max(min_count, min(max_count, len(valid))))
    chosen: list[dict[str, Any]] = []
    seen_concepts: Counter[str] = Counter()

    def _pick(pool: list[dict[str, Any]], cap: int, max_per_concept: int = 2) -> None:
        for el in pool:
            if len(chosen) >= cap:
                return
            cid = str(el.get("concept_id") or "")
            if cid and seen_concepts[cid] >= max_per_concept:
                continue
            chosen.append(el)
            if cid:
                seen_concepts[cid] += 1

    want_icons = min(len(icons_tiny) + len(icons_other), int(round(target_k * 0.65)))
    _pick(icons_tiny, want_icons, max_per_concept=1)
    _pick(icons_other, want_icons, max_per_concept=2)
    _pick(texts_popup, min(target_k, len(chosen) + 4), max_per_concept=2)
    _pick(texts_other, target_k, max_per_concept=2)
    if len(chosen) < target_k:
        for pool in (icons_tiny, icons_other, texts_popup, texts_other):
            for el in pool:
                if len(chosen) >= target_k:
                    break
                if el not in chosen:
                    chosen.append(el)

    rng.shuffle(chosen)
    used_lower: set[str] = set()
    out: list[SelectedAnnotation] = []
    for el in chosen:
        inst, qfam = _build_real_query(el, width, height, rng, used_lower)
        used_lower.add(inst.lower())
        x0, y0, x1, y1 = el["box"]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        out.append(
            SelectedAnnotation(
                bbox_xyxy=el["box"],
                bbox_norm1000=[
                    round((x0 / width) * 1000.0, 2),
                    round((y0 / height) * 1000.0, 2),
                    round((x1 / width) * 1000.0, 2),
                    round((y1 / height) * 1000.0, 2),
                ],
                point_norm1000=[
                    round((cx / width) * 1000.0, 2),
                    round((cy / height) * 1000.0, 2),
                ],
                instruction=inst,
                elem_type=el["elem_type"],
                query_family=qfam,
                icon_name=str(el.get("icon_name") or ""),
                concept_id=str(el.get("concept_id") or ""),
                region=str(el.get("region") or ""),
                tool_id=str(el.get("tool_id") or ""),
                min_px=round(float(el["min_px"]), 2),
                max_px=round(float(el["max_px"]), 2),
                area_frac=round(float(el["area_frac"]), 6),
                is_present=True,
            )
        )
    return out


def _bwrap_cmd(rootfs: Path, exchange_dir: Path, inner_cmd: list[str], tmp_mount: Path) -> list[str]:
    """Build strict unprivileged bwrap invocation with zero GPU, zero network, zero host X11/Wayland, isolated PID ns."""
    return [
        "bwrap",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-net",
        "--uid",
        "0",
        "--gid",
        "0",
        "--die-with-parent",
        "--ro-bind",
        str(rootfs),
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--bind",
        str(tmp_mount),
        "/tmp",
        "--bind",
        str(exchange_dir),
        "/exchange",
        "--ro-bind",
        str(FACTORY_DIR),
        "/factory",
        "--clearenv",
        "--setenv",
        "PATH",
        "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "TMPDIR",
        "/tmp",
        "--setenv",
        "LANG",
        "C.UTF-8",
        "--setenv",
        "LC_ALL",
        "C.UTF-8",
        "--setenv",
        "CUDA_VISIBLE_DEVICES",
        "",
        "--setenv",
        "HIP_VISIBLE_DEVICES",
        "",
        "--setenv",
        "ROCR_VISIBLE_DEVICES",
        "",
        "--setenv",
        "LIBGL_ALWAYS_SOFTWARE",
        "1",
        "--setenv",
        "GALLIUM_DRIVER",
        "llvmpipe",
        "--setenv",
        "WAYLAND_DISPLAY",
        "",
        "--setenv",
        "XDG_SESSION_TYPE",
        "x11",
        "--setenv",
        "GTK_MODULES",
        "gail:atk-bridge",
        "--setenv",
        "NO_AT_BRIDGE",
        "0",
        "--setenv",
        "QT_LINUX_ACCESSIBILITY_ALWAYS_ON",
        "1",
        "--setenv",
        "QT_ACCESSIBILITY",
        "1",
        "--setenv",
        "ACCESSIBILITY_ENABLED",
        "1",
        "--",
        *inner_cmd,
    ]


@dataclass(frozen=True)
class HarvesterJob:
    job_id: str
    app: str
    width: int
    height: int
    dpi: int
    theme: str
    is_dark: bool
    font_pt: int
    states: tuple[str, ...]
    seed: int


def build_pilot_jobs(
    available_apps: list[str],
    seed: int = 42,
    states_per_app: int = 5,
    include_second_theme: bool = True,
) -> list[HarvesterJob]:
    rng = random.Random(seed)
    jobs: list[HarvesterJob] = []
    idx = 0
    # Keep Blender resolution <= 2560x1600 on software llvmpipe so frames stay crisp & fast (<15s/ws)
    for app in available_apps:
        all_states = APP_STATES.get(app, ["default"])
        if app == "blender":
            s1 = tuple(all_states[: max(2, min(4, states_per_app))])
            w, h = rng.choice([(1920, 1080), (2560, 1440), (2560, 1600)])
            jobs.append(
                HarvesterJob(
                    job_id=f"job_{idx:03d}_{app}",
                    app=app,
                    width=w,
                    height=h,
                    dpi=rng.choice([96, 108]),
                    theme="Blender Dark",
                    is_dark=True,
                    font_pt=10,
                    states=s1,
                    seed=seed * 1009 + idx * 31,
                )
            )
            idx += 1
            if include_second_theme and len(all_states) > 4:
                s2 = tuple(all_states[4 : 4 + max(2, min(3, states_per_app))])
                w2, h2 = rng.choice([(1920, 1080), (2560, 1440)])
                jobs.append(
                    HarvesterJob(
                        job_id=f"job_{idx:03d}_{app}",
                        app=app,
                        width=w2,
                        height=h2,
                        dpi=rng.choice([96, 120]),
                        theme="Blender Light",
                        is_dark=False,
                        font_pt=10,
                        states=s2,
                        seed=seed * 1009 + idx * 31,
                    )
                )
                idx += 1
        else:
            picked = tuple(all_states[: min(len(all_states), states_per_app)])
            w, h = sample_pro_resolution(rng)
            is_dark = (idx % 2 == 1)
            jobs.append(
                HarvesterJob(
                    job_id=f"job_{idx:03d}_{app}",
                    app=app,
                    width=w,
                    height=h,
                    dpi=rng.choice([96, 108, 120]),
                    theme="Adwaita-dark" if is_dark else "Adwaita",
                    is_dark=is_dark,
                    font_pt=rng.choice([9, 10, 11]),
                    states=picked,
                    seed=seed * 1009 + idx * 31,
                )
            )
            idx += 1
            if include_second_theme and app in ("inkscape", "gimp", "libreoffice_calc"):
                w2, h2 = sample_pro_resolution(rng)
                is_dark2 = not is_dark
                jobs.append(
                    HarvesterJob(
                        job_id=f"job_{idx:03d}_{app}",
                        app=app,
                        width=w2,
                        height=h2,
                        dpi=rng.choice([96, 108]),
                        theme="Adwaita-dark" if is_dark2 else "Adwaita",
                        is_dark=is_dark2,
                        font_pt=rng.choice([9, 10]),
                        states=tuple(all_states[: min(len(all_states), 3)]),
                        seed=seed * 1009 + idx * 31,
                    )
                )
                idx += 1
    return jobs


def _run_single_job(job: HarvesterJob, rootfs: Path, exchange_dir: Path, jpeg_quality: int, timeout_s: int = 180) -> list[dict[str, Any]]:
    job_ex = exchange_dir / job.job_id
    job_ex.mkdir(parents=True, exist_ok=True)
    tmp_mount = Path(tempfile.mkdtemp(prefix=f"rlh_tmp_{job.job_id}_"))
    (tmp_mount / ".X11-unix").mkdir(parents=True, exist_ok=True)
    os.chmod(tmp_mount, 0o1777)
    os.chmod(tmp_mount / ".X11-unix", 0o1777)

    try:
        if job.app == "blender":
            payload = {
                "job_id": job.job_id,
                "exchange_dir": f"/exchange/{job.job_id}",
                "workspaces": list(job.states),
                "is_light": not job.is_dark,
                "seed": job.seed,
            }
            inner_sh = (
                f"Xvfb :99 -screen 0 {job.width}x{job.height}x24 -dpi {job.dpi} -ac +extension RANDR -nolisten tcp >/dev/null 2>&1 & "
                "XPID=$!; sleep 0.7; "
                f"DISPLAY=:99 blender --factory-startup --window-geometry 0 0 {job.width} {job.height} "
                f"--python /factory/blender_bpy_extractor.py -- '{json.dumps(payload)}'; "
                "RC=$?; kill $XPID 2>/dev/null || true; wait $XPID 2>/dev/null || true; exit $RC"
            )
            cmd = _bwrap_cmd(rootfs, exchange_dir, ["/bin/sh", "-c", inner_sh], tmp_mount)
        else:
            spec_path = job_ex / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "job_id": job.job_id,
                        "app": job.app,
                        "width": job.width,
                        "height": job.height,
                        "dpi": job.dpi,
                        "theme": job.theme,
                        "is_dark": job.is_dark,
                        "font_pt": job.font_pt,
                        "states": list(job.states),
                    }
                ),
                encoding="utf-8",
            )
            cmd = _bwrap_cmd(
                rootfs,
                exchange_dir,
                [
                    "python3",
                    "/factory/atspi_guest_worker.py",
                    "--spec-json",
                    f"/exchange/{job.job_id}/spec.json",
                    "--exchange-dir",
                    f"/exchange/{job.job_id}",
                    "--jpeg-quality",
                    str(jpeg_quality),
                ],
                tmp_mount,
            )

        proc = subprocess.run(
            cmd,
            env=_cpu_only_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            preexec_fn=_nice_preexec,
        )
        for ln in proc.stdout.splitlines():
            if ln.startswith("[guest]") or ln.startswith("[bpy]") or "Traceback" in ln or "Error" in ln:
                print(ln, flush=True)
        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-12:])
            print(f"[harvester] job {job.job_id} exited rc={proc.returncode}:\n{tail}", file=sys.stderr, flush=True)

        records: list[dict[str, Any]] = []
        for meta_file in sorted(job_ex.glob("*.json")):
            if meta_file.name == "spec.json" or meta_file.name.endswith("_summary.json"):
                continue
            rec = json.loads(meta_file.read_text(encoding="utf-8"))
            rec["_dir"] = str(job_ex)
            records.append(rec)
        return records
    except subprocess.TimeoutExpired:
        print(f"[harvester] job {job.job_id} timed out after {timeout_s}s", file=sys.stderr, flush=True)
        return []
    finally:
        shutil.rmtree(tmp_mount, ignore_errors=True)


def _draw_overlay(jpg_bytes: bytes, anns: list[SelectedAnnotation], title: str) -> Image.Image:
    im = Image.open(io.BytesIO(jpg_bytes)).convert("RGBA")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans.ttf", 14)
        font_hdr = ImageFont.truetype("/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
        font_hdr = font

    for idx, ann in enumerate(anns):
        x0, y0, x1, y1 = ann.bbox_xyxy
        color = (255, 45, 45, 255) if ann.elem_type == "icon" else (30, 144, 255, 255)
        fill = (255, 45, 45, 45) if ann.elem_type == "icon" else (30, 144, 255, 35)
        draw.rectangle([x0, y0, x1, y1], fill=fill, outline=color, width=2)
        tx = x0 if x0 + 26 < im.width else max(0, x0 - 22)
        ty = y1 + 2 if y1 + 20 < im.height else max(0, y0 - 18)
        draw.rectangle([tx, ty, tx + 22, ty + 16], fill=color)
        draw.text((tx + 3, ty + 1), str(idx + 1), fill=(255, 255, 255, 255), font=font)

    draw.rectangle([0, 0, min(im.width, 1280), 32], fill=(0, 0, 0, 200))
    draw.text((10, 5), f"{title}  [red=icon, blue=text, n={len(anns)}]", fill=(255, 255, 255, 255), font=font_hdr)
    return Image.alpha_composite(im, overlay).convert("RGB")


def save_contact_sheet(
    previews: list[tuple[str, bytes, list[SelectedAnnotation]]],
    preview_dir: Path,
    sheet_name: str = "real_linux_contact_sheet.jpg",
) -> list[str]:
    preview_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    thumbs: list[Image.Image] = []
    for name, jpg_bytes, anns in previews:
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
        ov = _draw_overlay(jpg_bytes, anns, name)
        p = preview_dir / f"real_{safe}.jpg"
        ov.save(p, format="JPEG", quality=88)
        saved.append(str(p))
        (preview_dir / f"real_{safe}.json").write_text(
            json.dumps(
                [
                    {
                        "id": i + 1,
                        "elem_type": a.elem_type,
                        "query_family": a.query_family,
                        "instruction": a.instruction,
                        "bbox_xyxy": a.bbox_xyxy,
                        "max_px": a.max_px,
                    }
                    for i, a in enumerate(anns)
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        tw, th = 960, 540
        canvas = Image.new("RGB", (tw, th), (18, 20, 24))
        scale = min(tw / ov.width, th / ov.height)
        nw, nh = max(1, int(ov.width * scale)), max(1, int(ov.height * scale))
        resized = ov.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
        thumbs.append(canvas)

    if thumbs:
        cols = 2 if len(thumbs) <= 4 else 3
        rows = (len(thumbs) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 960, rows * 540), (12, 14, 18))
        for i, th_im in enumerate(thumbs):
            r, c = divmod(i, cols)
            sheet.paste(th_im, (c * 960, r * 540))
        sp = preview_dir / sheet_name
        sheet.save(sp, format="JPEG", quality=88)
        saved.append(str(sp))
    return saved


def count_harvester_orphans() -> list[str]:
    """Check host ps table for any surviving Xvfb/at-spi-bus-launcher/openbox/sandbox processes."""
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,ppid,args"], text=True, timeout=5.0)
    except Exception:
        return []
    hits: list[str] = []
    markers = ("Xvfb :99", "atspi_guest_worker.py", "blender_bpy_extractor.py", "xvfb-rootfs")
    for ln in out.splitlines()[1:]:
        if any(m in ln for m in markers) and "ps -eo" not in ln and "real_linux_harvester.py" not in ln:
            hits.append(ln.strip())
    return hits


def harvest_dataset(
    out_dir: Path,
    rootfs: Path = DEFAULT_ROOTFS,
    apps: list[str] | None = None,
    workers: int = 3,
    states_per_app: int = 5,
    seed: int = 42,
    shard_size: int = DEFAULT_SHARD_SIZE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    preview_dir: Path | None = None,
    min_anns: int = 8,
    max_anns: int = 24,
    include_second_theme: bool = True,
) -> dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    probe = probe_available_apps(rootfs)
    if probe["mode"] != "bwrap_rootfs":
        raise RuntimeError(f"isolated bwrap Xvfb rootfs not available at {rootfs}: {probe}")

    avail_keys = [k for k in APP_STATES if k in probe["apps"]]
    if apps:
        chosen_apps = [a for a in apps if a in avail_keys]
    else:
        chosen_apps = avail_keys
    if not chosen_apps:
        raise RuntimeError(f"no requested apps found; available={avail_keys}")

    jobs = build_pilot_jobs(
        chosen_apps,
        seed=seed,
        states_per_app=states_per_app,
        include_second_theme=include_second_theme,
    )
    print(f"[harvester] launching {len(jobs)} isolated jobs across {len(chosen_apps)} apps: {chosen_apps}", flush=True)

    exchange_dir = Path(tempfile.mkdtemp(prefix="rlh_exchange_"))
    raw_frames: list[dict[str, Any]] = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as ex:
            futs = [ex.submit(_run_single_job, j, rootfs, exchange_dir, jpeg_quality) for j in jobs]
            for fut in as_completed(futs):
                raw_frames.extend(fut.result())

        # Deterministic sort before encoding shards + Parquet
        raw_frames.sort(key=lambda r: r["frame_id"])

        items: list[tuple[int, bytes, str, dict[str, Any], list[SelectedAnnotation]]] = []
        idx = 0
        for rec in raw_frames:
            fdir = Path(rec["_dir"])
            if "jpg_file" in rec:
                jpg_bytes = (fdir / rec["jpg_file"]).read_bytes()
                rgb = np.asarray(Image.open(io.BytesIO(jpg_bytes)).convert("RGB"))
            elif "png_file" in rec:
                im = Image.open(fdir / rec["png_file"]).convert("RGB")
                rgb = np.asarray(im)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=jpeg_quality, subsampling=2, optimize=False)
                jpg_bytes = buf.getvalue()
            else:
                continue

            qrng = random.Random(seed * 9973 + idx * 131)
            anns = verify_and_select_real_annotations(
                rec.get("elements", []),
                rgb,
                qrng,
                min_count=min_anns,
                max_count=max_anns,
            )
            if not anns:
                continue
            sha = hashlib.sha256(jpg_bytes).hexdigest()
            items.append((idx, jpg_bytes, sha, rec, anns))
            idx += 1
    finally:
        shutil.rmtree(exchange_dir, ignore_errors=True)

    elapsed_s = max(1e-6, time.time() - t_start)

    rows: list[dict[str, Any]] = []
    res_counter: Counter[str] = Counter()
    arch_counter: Counter[str] = Counter()
    app_counter: Counter[str] = Counter()
    theme_fam_counter: Counter[str] = Counter()
    elem_counter: Counter[str] = Counter()
    fam_counter: Counter[str] = Counter()
    total_jpg_bytes = 0
    tiny_px_count = 0
    tiny_area_count = 0
    previews_by_app: dict[str, tuple[str, bytes, list[SelectedAnnotation]]] = {}

    for pos, (img_idx, jpg_bytes, sha, rec, anns) in enumerate(items):
        shard_id = pos // shard_size
        member_name = f"img_{img_idx:07d}.jpg"
        img_id = f"{SOURCE_TAG}_{img_idx:07d}"
        w, h = int(rec["width"]), int(rec["height"])
        res_counter[f"{w}x{h}"] += 1
        arch_counter[str(rec["archetype"])] += 1
        app_counter[str(rec["application"])] += 1
        theme_fam_counter[str(rec["theme_family"])] += 1
        total_jpg_bytes += len(jpg_bytes)

        app_key = str(rec["app_key"])
        if app_key not in previews_by_app:
            previews_by_app[app_key] = (
                f"{app_key}_{rec['state']}_{w}x{h}_{rec['theme_family']}",
                jpg_bytes,
                anns,
            )

        for a in anns:
            elem_counter[a.elem_type] += 1
            fam_counter[a.query_family] += 1
            if a.max_px < 25.0:
                tiny_px_count += 1
            if a.area_frac < 0.0005:
                tiny_area_count += 1
            rows.append(
                {
                    "img_id": img_id,
                    "shard_id": shard_id,
                    "member_name": member_name,
                    "image_sha256": sha,
                    "width": w,
                    "height": h,
                    "bbox_xyxy": a.bbox_xyxy,
                    "bbox_norm1000": a.bbox_norm1000,
                    "point_norm1000": a.point_norm1000,
                    "instruction": a.instruction,
                    "elem_type": a.elem_type,
                    "query_family": a.query_family,
                    "archetype": str(rec["archetype"]),
                    "application": str(rec["application"]),
                    "platform": "linux",
                    "theme": str(rec["theme"]),
                    "theme_family": str(rec["theme_family"]),
                    "font_scale": float(rec.get("font_scale", 1.0)),
                    "icon_name": a.icon_name,
                    "concept_id": a.concept_id,
                    "region": a.region,
                    "tool_id": a.tool_id,
                    "min_px": a.min_px,
                    "max_px": a.max_px,
                    "area_frac": a.area_frac,
                    "is_present": a.is_present,
                    "is_point_only": False,
                    "source": SOURCE_TAG,
                }
            )

    # Write WebDataset tar shards (with embedded queries JSON for iter_extra_wds_shard_samples!)
    shard_files: list[str] = []
    n_shards = (len(items) + shard_size - 1) // shard_size if items else 0
    for sid in range(n_shards):
        chunk = items[sid * shard_size : (sid + 1) * shard_size]
        tar_path = shards_dir / f"img_{sid:05d}.tar"
        with tarfile.open(tar_path, "w") as tf:
            for img_idx, jpg_bytes, sha, rec, anns in chunk:
                member_name = f"img_{img_idx:07d}.jpg"
                ti = tarfile.TarInfo(name=member_name)
                ti.size = len(jpg_bytes)
                ti.mtime = 0
                tf.addfile(ti, io.BytesIO(jpg_bytes))

                meta_bytes = json.dumps(
                    {
                        "img_id": f"{SOURCE_TAG}_{img_idx:07d}",
                        "filename": member_name,
                        "sha256": sha,
                        "width": int(rec["width"]),
                        "height": int(rec["height"]),
                        "archetype": str(rec["archetype"]),
                        "application": str(rec["application"]),
                        "platform": "linux",
                        "theme": str(rec["theme"]),
                        "source": SOURCE_TAG,
                        "raw_source_tag": SOURCE_TAG,
                        "num_annotations": len(anns),
                        "queries": [
                            {
                                "instruction": a.instruction,
                                "bbox_px": a.bbox_xyxy,
                                "bbox_norm1000": a.bbox_norm1000,
                                "ui_type": a.elem_type,
                                "elem_type": a.elem_type,
                                "query_family": a.query_family,
                                "is_point_only": False,
                                "is_present": True,
                            }
                            for a in anns
                        ],
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                mj = tarfile.TarInfo(name=f"img_{img_idx:07d}.json")
                mj.size = len(meta_bytes)
                mj.mtime = 0
                tf.addfile(mj, io.BytesIO(meta_bytes))
        shard_files.append(f"shards/{tar_path.name}")

    pq_path = out_dir / "queries.parquet"
    table = pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)
    pq.write_table(table, pq_path, compression="zstd", compression_level=6)

    preview_paths: list[str] = []
    if preview_dir is not None and previews_by_app:
        ordered = [previews_by_app[k] for k in sorted(previews_by_app)]
        preview_paths = save_contact_sheet(ordered, preview_dir)

    orphans = count_harvester_orphans()
    n_imgs = len(items)
    n_anns = len(rows)
    disk_bytes = sum(
        p.stat().st_size
        for p in out_dir.rglob("*")
        if p.is_file() and (preview_dir is None or preview_dir not in p.parents)
    )
    ultrawide_n = res_counter["3840x1080"] + res_counter["5120x1440"]
    gt_1080_n = n_imgs - res_counter["1920x1080"]

    manifest = {
        "source": SOURCE_TAG,
        "seed": seed,
        "num_images": n_imgs,
        "num_annotations": n_anns,
        "mean_anns_per_image": round(n_anns / max(1, n_imgs), 3),
        "num_shards": n_shards,
        "shards": shard_files,
        "parquet": "queries.parquet",
        "jpeg_quality": jpeg_quality,
        "num_workers": workers,
        "elapsed_s": round(elapsed_s, 3),
        "imgs_per_sec": round(n_imgs / elapsed_s, 3),
        "imgs_per_min": round((n_imgs / elapsed_s) * 60.0, 2),
        "total_jpeg_bytes": total_jpg_bytes,
        "avg_jpeg_kb": round((total_jpg_bytes / max(1, n_imgs)) / 1024.0, 2),
        "disk_bytes": disk_bytes,
        "disk_mb": round(disk_bytes / (1024.0 * 1024.0), 2),
        "icon_share": round(elem_counter["icon"] / max(1, n_anns), 4),
        "tiny_lt25px_share": round(tiny_px_count / max(1, n_anns), 4),
        "tiny_lt005pct_area_share": round(tiny_area_count / max(1, n_anns), 4),
        "ultrawide_32_9_share": round(ultrawide_n / max(1, n_imgs), 4),
        "gt_1080p_share": round(gt_1080_n / max(1, n_imgs), 4),
        "apps_harvested": dict(app_counter),
        "archetype_histogram": dict(arch_counter),
        "resolution_histogram": dict(res_counter.most_common()),
        "theme_family_histogram": dict(theme_fam_counter),
        "elem_type_histogram": dict(elem_counter),
        "query_family_histogram": dict(fam_counter),
        "preview_files": preview_paths,
        "orphan_processes_after": len(orphans),
        "orphan_details": orphans,
        "gpu_disabled_env": True,
        "nice_level": 10,
        "isolation": "bwrap_unshare_user_pid_no_gpu_no_wayland",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Real native Linux pro-app harvester (Phase 2 Tracks A/B)")
    ap.add_argument("--probe", action="store_true", help="Probe available apps and exit")
    ap.add_argument("--rootfs", type=Path, default=DEFAULT_ROOTFS)
    ap.add_argument("--out-dir", type=Path, default=FACTORY_DIR / "out" / "pilot_real_linux")
    ap.add_argument("--preview-dir", type=Path, default=FACTORY_DIR / "out" / "preview_verify")
    ap.add_argument("--apps", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--states-per-app", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    ap.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY)
    ap.add_argument("--min-anns", type=int, default=8)
    ap.add_argument("--max-anns", type=int, default=24)
    ap.add_argument("--no-second-theme", action="store_true")
    return ap.parse_args()


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    _nice_preexec()
    args = parse_args()
    if args.probe:
        print(json.dumps(probe_available_apps(args.rootfs), indent=2))
        return 0
    manifest = harvest_dataset(
        out_dir=args.out_dir,
        rootfs=args.rootfs,
        apps=args.apps,
        workers=args.workers,
        states_per_app=args.states_per_app,
        seed=args.seed,
        shard_size=args.shard_size,
        jpeg_quality=args.jpeg_quality,
        preview_dir=args.preview_dir,
        min_anns=args.min_anns,
        max_anns=args.max_anns,
        include_second_theme=not args.no_second_theme,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
