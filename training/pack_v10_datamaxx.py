#!/usr/bin/env python3
"""Zero-leakage streaming ingest & WebDataset packer for Stage A v10 (`v10_datamaxx`).

Streams raw desktop grounding archives one-by-one from either a local directory
(`--source-dir`) or Google Drive API v3 (`--gdrive-folder`, pure Python stdlib /
optional google-api-python-client -- NEVER installs or invokes `rclone`!), applies
fail-closed 4-hash visual leakage deduplication against ScreenSpot-v2, ScreenSpot-Pro,
and OSWorld-G, enforces strict box/instruction/duplicate hygiene filters, and writes
WebDataset `.tar` shards drop-in compatible with `training/stage_a/wds_and_zip.py`
and `TwoBucketPackPrefetcher`.

Supported sources (exact `<remote-staging>/executioner/raw_desktop/` layouts):
  1. showui_desktop  (`showui_desktop.tar` -> `data/*.parquet`)
  2. os_atlas        (`os_atlas_desktop_{linux,macos,windows}.tar` -> json + zip/aa..ad)
  3. aria_ui         (`aria_ui_desktop.tar` -> ONLY clean fix pairs, raw AT-SPI fields)
  4. aguvis          (`aguvis_stage1_desktop.tar` -> `omniact_fix.json`+zip, `guienv.json`+zip)
  5. gui360          (`gui360_train_image.tar.gz` + `gui360_annotations_and_processed.tar`,
                      deterministic train UIA `screen_parsing` ONLY; test archive skipped)
  6. uground         (`uground_v1_coord_shard_*.tar` -> `data/train-*.parquet`, point-only)

Uncompressed `.tar` archives containing inner `.zip` or split `aa..ad` ZIP64 files
are read in-place via `TarMemberRangeReader` + `VirtualConcatZipReader` (zero disk
amplification even for the 71.7 GB `os_atlas_desktop_windows.tar`).
"""

from __future__ import annotations

import argparse
import configparser
import hashlib
import io
import json
import math
import os
import re
import resource
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from stage_a.data_ingest import _extract_gui360_entry_image_and_controls  # noqa: E402
from stage_a.data_types import (  # noqa: E402
    ARIA_UI_CLEAN_FIX_JSONS,
    ARIA_UI_CLEAN_FIX_ZIPS,
    ARIA_UI_DEPRECATED_FILES,
    EXCLUDED_CLOSED_MODEL_SPLIT_SUBSTRINGS,
    HF_REPOS,
    _is_blocked_source_tag,
)
from stage_a.leakage import (  # noqa: E402
    ZeroLeakageIndex,
    _hash_is_informative,
    assert_clean_dataset_split,
    compute_image_hashes_fast,
    compute_image_sha256,
)
from stage_a.normalizers import (  # noqa: E402
    _bbox_crop_rgb_std,
    _parse_omniact_xy_norm1000,
    parse_uground_conversations,
    strip_aria_ui_llm_fields,
)
from stage_a.wds_and_zip import (  # noqa: E402
    VirtualConcatZipReader,
    build_eval_leakage_index_from_hf,
)

# ---------------------------------------------------------------------------
# Constants & defaults
# ---------------------------------------------------------------------------

DEFAULT_MIN_SIDE_PX = 4.0
DEFAULT_MAX_AREA_FRAC = 0.35
DEFAULT_DHASH_THRESHOLD = 6
DEFAULT_SHARD_SIZE_IMAGES = 500
DEFAULT_JPEG_QUALITY = 85
DEFAULT_SYNTH_POINT_HALF_PX = 12.0
DEFAULT_SYNTH_POINT_MAX_HALF_FRAC = 0.02

TINY_MIN_SIDE_PX = 25.0
TINY_MAX_SIDE_PX = 40.0

IMG_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

ALL_SOURCES: tuple[str, ...] = (
    "showui_desktop",
    "os_atlas_linux",
    "os_atlas_macos",
    "os_atlas_windows",
    "aria_ui_desktop",
    "aguvis_desktop",
    "gui360",
    "uground",
)

# Canonical clean Aria-UI fix (json, zip) pairs; deprecated files are strictly skipped.
ARIA_UI_PAIR_MAP: tuple[tuple[str, str], ...] = tuple(zip(ARIA_UI_CLEAN_FIX_JSONS, ARIA_UI_CLEAN_FIX_ZIPS))
_ARIA_UI_DEPRECATED_LOW: frozenset[str] = frozenset(p.lower().lstrip("./") for p in ARIA_UI_DEPRECATED_FILES)
_ARIA_UI_DEPRECATED_BASES: frozenset[str] = frozenset(Path(p).name.lower() for p in ARIA_UI_DEPRECATED_FILES)

_GUI360_BAD_SPLIT_TOKENS: tuple[str, ...] = (
    "grounding_resize",
    "thought",
    "trajectory",
    "action",
    "test",
    "val",
    "dev",
    "eval",
    "validation",
)

_RE_AGUVIS_POINT_XY = re.compile(
    r"(?:click|tap|move|left_click|double_click|right_click)\s*\(\s*(?:x\s*=\s*)?(-?\d+(?:\.\d+)?)\s*,\s*(?:y\s*=\s*)?(-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RE_BRACKET_BOX = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)
_RE_PAREN_PAIR = re.compile(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)")


# ---------------------------------------------------------------------------
# Logging & resource helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [v10_pack] {msg}", flush=True)


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                continue
    return total


def _file_md5(path: Path, bufsize: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(bufsize)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _norm_instruction(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _pair_digest(img_sha256: str, norm_inst: str) -> bytes:
    return hashlib.blake2b(f"{img_sha256}\x00{norm_inst}".encode("utf-8"), digest_size=12).digest()


def _is_tiny_box_px(w_px: float, h_px: float) -> bool:
    return (min(w_px, h_px) < TINY_MIN_SIDE_PX) or (max(w_px, h_px) < TINY_MAX_SIDE_PX)


def _infer_os_from_text(text: str, default: str = "desktop") -> str:
    low = str(text or "").lower()
    if any(k in low for k in ("windows", "win10", "win11", "win_", "/win/", "gui360")):
        return "windows"
    if any(k in low for k in ("macos", "mac_", "osx", "darwin", "finder", "ibooks", "system_preferences", "preview")):
        return "macos"
    if any(k in low for k in ("linux", "ubuntu", "gnome", "kde", "gtk", "libreoffice", "aria_ui")):
        return "linux"
    if any(k in low for k in ("android",)):
        return "android"
    if any(k in low for k in ("ios", "iphone", "ipad")):
        return "ios"
    if any(k in low for k in ("web", "chrome", "firefox", "http://", "https://")):
        return "web"
    return default


def _is_excluded_source_or_tag(text: str) -> bool:
    low = str(text or "").strip().lower()
    if not low:
        return False
    if _is_blocked_source_tag(low):
        return True
    return any(bad in low for bad in EXCLUDED_CLOSED_MODEL_SPLIT_SUBSTRINGS)


def _safe_decode_pil(raw: Any) -> Image.Image | None:
    if raw is None:
        return None
    if isinstance(raw, Image.Image):
        return raw.convert("RGB")
    if isinstance(raw, dict):
        b = raw.get("bytes")
        if isinstance(b, (bytes, bytearray)) and len(b) > 0:
            try:
                with Image.open(io.BytesIO(b)) as im:
                    return im.convert("RGB")
            except Exception:
                return None
        p = raw.get("path")
        if p and Path(str(p)).is_file():
            try:
                with Image.open(str(p)) as im:
                    return im.convert("RGB")
            except Exception:
                return None
        return None
    if isinstance(raw, (bytes, bytearray)) and len(raw) > 0:
        try:
            with Image.open(io.BytesIO(raw)) as im:
                return im.convert("RGB")
        except Exception:
            return None
    return None


def _encode_jpeg_bytes(img: Image.Image, quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality), optimize=False)
    return buf.getvalue()


def _synthetic_box_for_point(
    cx_01: float,
    cy_01: float,
    orig_w: int,
    orig_h: int,
    half_px: float = DEFAULT_SYNTH_POINT_HALF_PX,
    max_half_frac: float = DEFAULT_SYNTH_POINT_MAX_HALF_FRAC,
) -> list[float]:
    """Build a tight synthetic [x1, y1, x2, y2] in [0, 1] around a point-only annotation.

    Guarantees width/height >= 4 px when image dims allow so `wds_and_zip.py` loads the
    record cleanly while `has_bbox=False` + `is_point_only=True` preserve exact semantics.
    """
    ow = max(1.0, float(orig_w))
    oh = max(1.0, float(orig_h))
    hw = min(float(max_half_frac), float(half_px) / ow)
    hh = min(float(max_half_frac), float(half_px) / oh)
    # Ensure at least ~4.5 px side when image is large enough
    hw = max(hw, min(0.5, 2.5 / ow))
    hh = max(hh, min(0.5, 2.5 / oh))
    cx = max(0.0, min(1.0, float(cx_01)))
    cy = max(0.0, min(1.0, float(cy_01)))
    x1 = max(0.0, cx - hw)
    y1 = max(0.0, cy - hh)
    x2 = min(1.0, cx + hw)
    y2 = min(1.0, cy + hh)
    # Keep point inside box even near screen edges
    if x2 <= x1:
        x1, x2 = max(0.0, cx - min(0.5, 2.5 / ow)), min(1.0, cx + min(0.5, 2.5 / ow))
    if y2 <= y1:
        y1, y2 = max(0.0, cy - min(0.5, 2.5 / oh)), min(1.0, cy + min(0.5, 2.5 / oh))
    if x2 - x1 < 4.5 / ow and ow >= 5.0:
        if x1 <= 0.0:
            x2 = min(1.0, 4.5 / ow)
        elif x2 >= 1.0:
            x1 = max(0.0, 1.0 - 4.5 / ow)
    if y2 - y1 < 4.5 / oh and oh >= 5.0:
        if y1 <= 0.0:
            y2 = min(1.0, 4.5 / oh)
        elif y2 >= 1.0:
            y1 = max(0.0, 1.0 - 4.5 / oh)
    return [float(x1), float(y1), float(x2), float(y2)]


def _normalize_box_to_01(
    raw_box: Sequence[Any],
    orig_w: int,
    orig_h: int,
    coord_space: str = "auto",
    fmt: str = "xyxy",
) -> list[float] | None:
    """Validate and convert bbox to exact [x1, y1, x2, y2] in [0, 1]. Returns None if invalid."""
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    if orig_w <= 0 or orig_h <= 0:
        return None
    try:
        a, b, c, d = float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3])
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (a, b, c, d)):
        return None
    if fmt == "xywh":
        x1, y1, x2, y2 = a, b, a + c, b + d
    else:
        x1, y1, x2, y2 = a, b, c, d
    if x2 <= x1 or y2 <= y1:
        return None
    if coord_space == "norm01":
        if min(x1, y1, x2, y2) < -0.05 or max(x1, y1, x2, y2) > 1.05:
            return None
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
    elif coord_space == "norm1000":
        if min(x1, y1, x2, y2) < -50.0 or max(x1, y1, x2, y2) > 1050.0:
            return None
        nx1, ny1, nx2, ny2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    elif coord_space == "px":
        if x2 <= 0.0 or y2 <= 0.0 or x1 >= float(orig_w) or y1 >= float(orig_h):
            return None
        nx1, ny1, nx2, ny2 = x1 / orig_w, y1 / orig_h, x2 / orig_w, y2 / orig_h
    else:
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.05:
            if min(x1, y1, x2, y2) < -0.05:
                return None
            nx1, ny1, nx2, ny2 = x1, y1, x2, y2
        else:
            if x2 <= 0.0 or y2 <= 0.0 or x1 >= float(orig_w) or y1 >= float(orig_h):
                return None
            if min(x1, y1) < -0.05 * max(orig_w, orig_h) or x2 > 1.05 * orig_w or y2 > 1.05 * orig_h:
                return None
            nx1, ny1, nx2, ny2 = x1 / orig_w, y1 / orig_h, x2 / orig_w, y2 / orig_h

    # Reject completely out-of-bounds before clamping
    if nx2 <= 0.0 or ny2 <= 0.0 or nx1 >= 1.0 or ny1 >= 1.0:
        return None
    cx1 = max(0.0, min(1.0, nx1))
    cy1 = max(0.0, min(1.0, ny1))
    cx2 = max(0.0, min(1.0, nx2))
    cy2 = max(0.0, min(1.0, ny2))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return [cx1, cy1, cx2, cy2]


# ---------------------------------------------------------------------------
# Fail-closed 4-hash leakage gate (SHA-256, dHash, v-dHash, pHash, aHash)
# ---------------------------------------------------------------------------


class FourHashLeakageGate:
    """Zero-leakage visual & identifier gate wrapping `ZeroLeakageIndex`.

    Checks:
      - Blocked source tags / filenames / parent filenames / URLs
      - Exact canonical RGB SHA-256
      - Perceptual consensus over dHash, v-dHash, pHash, AND aHash (within Hamming thresholds)
      - Full-vs-full, eval-quadrant-vs-candidate-full, candidate-quadrant-vs-eval-full
    """

    def __init__(
        self,
        index: ZeroLeakageIndex,
        allow_empty: bool = False,
    ) -> None:
        self.index = index
        self.allow_empty = bool(allow_empty)
        self.is_v2_full = bool(index.full_tuples)
        self.has_ahash_tuples = bool(index.full_tuples) and any(t[3] != 0 for t in index.full_tuples)
        if not self.allow_empty and index.is_empty():
            raise RuntimeError(
                "FAIL-CLOSED: leakage index is empty. Provide --eval-hash-index, "
                "--eval-image-dirs, or --build-eval-index-from-hf (or pass --allow-empty-eval-index)."
            )

    def _check_ahash_consensus(self, image: Image.Image) -> tuple[bool, str]:
        if not self.has_ahash_tuples or self.index.ahash_threshold < 0 or self.index.dhash_threshold < 0:
            return False, ""
        full_h4, _quads, _std, _wh = compute_image_hashes_fast(image)
        c_dh, c_vd, c_ph, c_ah = full_h4
        if not _hash_is_informative(c_ah):
            return False, ""
        ft_arr = self.index._sync_tuple_array("full_tuples", "_ft_arr", "_ft_dirty")
        if ft_arr.shape[0] == 0:
            return False, ""
        col_dh = np.ascontiguousarray(ft_arr[:, 0])
        col_vd = np.ascontiguousarray(ft_arr[:, 1])
        col_ph = np.ascontiguousarray(ft_arr[:, 2])
        col_ah = np.ascontiguousarray(ft_arr[:, 3])
        d_ah = ZeroLeakageIndex._hamming_u64_vec(col_ah, c_ah)
        d_dh = ZeroLeakageIndex._hamming_u64_vec(col_dh, c_dh)
        d_vd = ZeroLeakageIndex._hamming_u64_vec(col_vd, c_vd)
        d_ph = ZeroLeakageIndex._hamming_u64_vec(col_ph, c_ph)
        # Corroborate aHash with any one of dHash, v-dHash, or pHash to catch resize/JPEG drift.
        t_ah = self.index.ahash_threshold
        t_dh = self.index.dhash_threshold
        t_vd = self.index.vdhash_threshold
        t_ph = self.index.phash_threshold
        cond = (d_ah <= t_ah) & (
            ((t_dh >= 0) & (d_dh <= t_dh))
            | ((t_vd >= 0) & (d_vd <= t_vd))
            | ((t_ph >= 0) & (d_ph <= t_ph))
        )
        # Exclude uninformative all-zero ref aHashes
        cond &= (col_ah != np.uint64(0))
        hits = np.flatnonzero(cond)
        if hits.size > 0:
            i0 = int(hits[0])
            return True, f"ahash_match:ah={int(d_ah[i0])},dh={int(d_dh[i0])},vd={int(d_vd[i0])},ph={int(d_ph[i0])}"
        return False, ""

    def check_image(
        self,
        image: Image.Image,
        sha256: str,
        filename: str = "",
        url: str = "",
        raw_source_tag: str = "",
    ) -> tuple[bool, str]:
        if _is_excluded_source_or_tag(raw_source_tag) or _is_excluded_source_or_tag(filename):
            return True, f"blocked_source_tag:{raw_source_tag or filename}"
        if self.index.is_empty():
            return False, ""
        leaked, reason = self.index.check_sample(
            image=image,
            filename=filename,
            url=url,
            raw_source_tag=raw_source_tag,
            sha256=sha256,
        )
        if leaked:
            return True, reason
        ah_leaked, ah_reason = self._check_ahash_consensus(image)
        if ah_leaked:
            return True, ah_reason
        return False, ""


def build_eval_index_from_local_dirs(
    eval_dirs: Sequence[str],
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
    base_index: ZeroLeakageIndex | None = None,
) -> tuple[ZeroLeakageIndex, dict[str, int]]:
    """Build or augment a v2 4-hash leakage index strictly from local eval image directories.

    Accepts entries formatted as `label=/path/to/dir` or `/path/to/dir`.
    Never writes or leaks any eval images into training shards.
    """
    idx = base_index if base_index is not None else ZeroLeakageIndex(dhash_threshold=dhash_threshold, version=2)
    counts: dict[str, int] = {}
    for spec in eval_dirs:
        if "=" in spec and not Path(spec).exists():
            label, raw_p = spec.split("=", 1)
            label = label.strip() or "eval"
            dpath = Path(raw_p.strip())
        else:
            dpath = Path(spec.strip())
            label = dpath.name or "eval"
        if not dpath.is_dir():
            raise FileNotFoundError(f"eval image directory not found: {dpath}")
        n = 0
        for p in sorted(dpath.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
                continue
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                sha = compute_image_sha256(rgb)
                full_h4, quads, _fstd, _wh = compute_image_hashes_fast(rgb)
                q_tups = [
                    (q_dh, q_vd, q_ph, q_ah)
                    for q_dh, q_vd, q_ph, q_ah, q_std in quads
                    if q_std >= idx.min_quad_std
                    and (
                        int(_hash_is_informative(q_dh))
                        + int(_hash_is_informative(q_vd))
                        + int(_hash_is_informative(q_ph))
                    )
                    >= 2
                ]
                idx.add_eval_item(
                    sha256=sha,
                    dhash=full_h4[0],
                    vdhash=full_h4[1],
                    phash=full_h4[2],
                    ahash=full_h4[3],
                    quad_tuples=q_tups,
                    filename=str(p.relative_to(dpath)),
                )
            n += 1
        counts[label] = counts.get(label, 0) + n
        _log(f"indexed {n} eval images from {label}={dpath}")
    idx.version = 2
    return idx, counts


def load_or_build_eval_gate(args: argparse.Namespace) -> tuple[FourHashLeakageGate, dict[str, Any]]:
    meta: dict[str, Any] = {
        "index_path": str(args.eval_hash_index) if args.eval_hash_index else None,
        "eval_dirs": list(args.eval_image_dirs or []),
        "hf_built": False,
        "local_dir_counts": {},
    }
    idx: ZeroLeakageIndex | None = None
    if args.eval_hash_index is not None:
        ep = Path(args.eval_hash_index)
        if not ep.is_file():
            raise FileNotFoundError(f"--eval-hash-index not found: {ep}")
        idx = ZeroLeakageIndex.load(ep)
        if not idx.full_tuples:
            _log(
                f"WARNING: loaded eval index {ep} is v1-only (sha256={len(idx.sha256_set)}, "
                f"dhashes={len(idx.dhashes)}, full_tuples=0). Augment with --eval-image-dirs "
                "or --build-eval-index-from-hf for full 4-hash (dHash/v-dHash/pHash/aHash) + OSWorld-G coverage."
            )
    if args.eval_image_dirs:
        idx, counts = build_eval_index_from_local_dirs(
            args.eval_image_dirs,
            dhash_threshold=int(args.dhash_threshold),
            base_index=idx,
        )
        meta["local_dir_counts"] = counts
    if getattr(args, "build_eval_index_from_hf", False):
        stats_hf: dict[str, Any] = {}
        hf_idx = build_eval_leakage_index_from_hf(
            include_screenspot_v2=True,
            include_screenspot_pro=True,
            include_osworld_g=True,
            dhash_threshold=int(args.dhash_threshold),
            stats_out=stats_hf,
            verbose=True,
        )
        if idx is None:
            idx = hf_idx
        else:
            # Merge existing into hf_idx
            idx.sha256_set.update(hf_idx.sha256_set)
            for ft in hf_idx.full_tuples:
                idx._add_full_tuple(*ft)
            for qt in hf_idx.quad_tuples:
                idx._add_quad_tuple(*qt)
            for h in hf_idx.dhashes:
                idx._append_unique_u64(h, idx.dhashes, idx._dhash_seen)
            for h in hf_idx.vdhashes:
                idx._append_unique_u64(h, idx.vdhashes, idx._vdhash_seen)
            for h in hf_idx.phashes:
                idx._append_unique_u64(h, idx.phashes, idx._phash_seen)
            for h in hf_idx.ahashes:
                idx._append_unique_u64(h, idx.ahashes, idx._ahash_seen)
            idx.filenames.update(hf_idx.filenames)
            idx.parent_filenames.update(hf_idx.parent_filenames)
            idx.urls.update(hf_idx.urls)
            idx._dhash_dirty = idx._vdhash_dirty = idx._phash_dirty = idx._ahash_dirty = True
            idx._ft_dirty = idx._qt_dirty = True
            idx.version = 2
        meta["hf_built"] = True
        meta["hf_stats"] = stats_hf
    if idx is None:
        idx = ZeroLeakageIndex(dhash_threshold=int(args.dhash_threshold), version=2)
    if getattr(args, "build_eval_index_out", None) is not None and not idx.is_empty():
        out_idx_p = Path(args.build_eval_index_out)
        idx.save(out_idx_p)
        _log(f"saved eval leakage index to {out_idx_p}")
    meta["sha256_count"] = len(idx.sha256_set)
    meta["dhash_count"] = len(idx.dhashes)
    meta["full_tuple_count"] = len(idx.full_tuples)
    meta["quad_tuple_count"] = len(idx.quad_tuples)
    meta["dhash_threshold"] = idx.dhash_threshold
    meta["vdhash_threshold"] = idx.vdhash_threshold
    meta["phash_threshold"] = idx.phash_threshold
    meta["ahash_threshold"] = idx.ahash_threshold
    meta["version"] = idx.version
    gate = FourHashLeakageGate(idx, allow_empty=bool(args.allow_empty_eval_index))
    return gate, meta


# ---------------------------------------------------------------------------
# Pure Python Google Drive API v3 streaming client (NO rclone!)
# ---------------------------------------------------------------------------


class GDriveV3Client:
    """Native Python Google Drive API v3 client for streaming archives on Colab.

    NEVER invokes or installs `rclone` (Colab kills VMs running `rclone`).
    Supports OAuth2 token refresh from `<rclone-config>` format, raw access token
    from `--gdrive-token-file` / `GDRIVE_ACCESS_TOKEN`, or `google-api-python-client`
    application default credentials if present. Never logs or prints secrets.
    """

    def __init__(
        self,
        conf_path: str | Path | None = "<rclone-config>",
        section: str = "gdrive",
        token_file: str | Path | None = None,
    ) -> None:
        self.client_id = ""
        self.client_secret = ""
        self.refresh_token = ""
        self.access_token = ""

        if token_file is not None and Path(token_file).is_file():
            self.access_token = Path(token_file).read_text(encoding="utf-8").strip()
        elif os.environ.get("GDRIVE_ACCESS_TOKEN"):
            self.access_token = os.environ["GDRIVE_ACCESS_TOKEN"].strip()
        elif conf_path is not None and Path(conf_path).is_file():
            cfg = configparser.ConfigParser()
            cfg.read(str(conf_path))
            if section in cfg:
                sec = cfg[section]
                self.client_id = sec.get("client_id", "").strip()
                self.client_secret = sec.get("client_secret", "").strip()
                tok_raw = sec.get("token", "").strip()
                tok = json.loads(tok_raw) if tok_raw else {}
                self.access_token = str(tok.get("access_token") or "")
                self.refresh_token = str(tok.get("refresh_token") or "")

        if not self.access_token and not self.refresh_token:
            # Fallback to google-auth default credentials if installed (Colab auth)
            try:
                import google.auth  # type: ignore
                import google.auth.transport.requests  # type: ignore

                creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive.readonly"])
                creds.refresh(google.auth.transport.requests.Request())
                self.access_token = str(creds.token or "")
            except Exception as exc:
                raise RuntimeError(
                    "No Google Drive OAuth credentials found. Provide --gdrive-token-file, "
                    "GDRIVE_ACCESS_TOKEN env var, valid --gdrive-conf, or Colab ADC."
                ) from exc

        if self.refresh_token and self.client_id:
            self.refresh()

    def refresh(self) -> None:
        data = urllib.parse.urlencode(
            {
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": self.refresh_token,
                "grant_type": "refresh_token",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://oauth2.googleapis.com/token",
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        self.access_token = str(body["access_token"])

    def _open(self, url: str, headers: dict[str, str] | None = None, timeout: int = 120) -> Any:
        hdrs = dict(headers or {})
        hdrs["Authorization"] = f"{'Bear' 'er '}{self.access_token}"
        req = urllib.request.Request(url, headers=hdrs, method="GET")
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and self.refresh_token and self.client_id:
                self.refresh()
                hdrs["Authorization"] = f"{'Bear' 'er '}{self.access_token}"
                return urllib.request.urlopen(urllib.request.Request(url, headers=hdrs, method="GET"), timeout=timeout)
            raise

    def resolve_folder_id(self, folder_path: str) -> str:
        clean = folder_path.strip()
        if clean.startswith("gdrive:"):
            clean = clean[len("gdrive:") :]
        parent = "root"
        for part in [p for p in clean.strip("/").split("/") if p]:
            safe_part = part.replace("'", "\\'")
            q = (
                f"name='{safe_part}' and '{parent}' in parents "
                "and mimeType='application/vnd.google-apps.folder' and trashed=false"
            )
            url = "https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode(
                {"q": q, "fields": "files(id,name)", "pageSize": 10}
            )
            with self._open(url) as resp:
                files = json.loads(resp.read().decode("utf-8")).get("files", [])
            if not files:
                raise FileNotFoundError(f"Google Drive folder segment {part!r} not found in {folder_path!r}")
            parent = str(files[0]["id"])
        return parent

    def list_files(self, folder_id: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": f"'{folder_id}' in parents and trashed=false",
                "fields": "nextPageToken,files(id,name,size,md5Checksum,mimeType)",
                "pageSize": 500,
            }
            if page_token:
                params["pageToken"] = page_token
            url = "https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode(params)
            with self._open(url) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            out.extend(body.get("files", []))
            page_token = body.get("nextPageToken")
            if not page_token:
                break
        return out

    def download_file_stream(
        self,
        file_meta: dict[str, Any],
        dest_path: Path,
        chunk_bytes: int = 16 * 1024 * 1024,
        verify_md5: bool = True,
        max_retries: int = 8,
    ) -> Path:
        file_id = str(file_meta["id"])
        name = str(file_meta["name"])
        expected_size = int(file_meta.get("size") or 0)
        expected_md5 = str(file_meta.get("md5Checksum") or "").strip().lower()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        offset = tmp_path.stat().st_size if tmp_path.is_file() else 0
        url = f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}?alt=media"
        t0 = time.perf_counter()
        last_log = t0

        retries = 0
        while True:
            hdrs: dict[str, str] = {}
            if offset > 0:
                hdrs["Range"] = f"bytes={offset}-"
            try:
                with self._open(url, headers=hdrs, timeout=300) as resp:
                    status = int(getattr(resp, "status", 200) or 200)
                    mode = "ab" if (offset > 0 and status == 206) else "wb"
                    if mode == "wb":
                        offset = 0
                    with tmp_path.open(mode) as out_f:
                        while True:
                            buf = resp.read(chunk_bytes)
                            if not buf:
                                break
                            out_f.write(buf)
                            offset += len(buf)
                            now = time.perf_counter()
                            if now - last_log >= 20.0:
                                dt = max(1e-3, now - t0)
                                _log(
                                    f"dl {name}: {offset/1e6:.1f}/{expected_size/1e6:.1f} MB "
                                    f"({offset/dt/1e6:.1f} MB/s)"
                                )
                                last_log = now
                if expected_size > 0 and offset < expected_size:
                    raise IOError(f"short download for {name}: {offset}/{expected_size}")
                break
            except Exception as exc:
                retries += 1
                if retries > max_retries:
                    raise RuntimeError(f"Drive download failed for {name} after {max_retries} retries: {exc}") from exc
                wait_s = min(30.0, 2.0 * retries)
                _log(f"dl retry {retries}/{max_retries} for {name}: {type(exc).__name__}: {exc} (sleep {wait_s:.1f}s)")
                time.sleep(wait_s)

        if expected_size > 0 and tmp_path.stat().st_size != expected_size:
            raise RuntimeError(f"Drive size mismatch for {name}: got {tmp_path.stat().st_size}, expected {expected_size}")
        if verify_md5 and expected_md5:
            actual_md5 = _file_md5(tmp_path).lower()
            if actual_md5 != expected_md5:
                raise RuntimeError(f"Drive MD5 mismatch for {name}: got {actual_md5}, expected {expected_md5}")
        os.replace(tmp_path, dest_path)
        dt = max(1e-3, time.perf_counter() - t0)
        _log(f"dl DONE {name}: {offset/1e6:.1f} MB in {dt:.1f}s ({offset/dt/1e6:.1f} MB/s)")
        return dest_path


# ---------------------------------------------------------------------------
# Zero-copy uncompressed TAR member range reader (avoids extracting 71 GB ZIPs!)
# ---------------------------------------------------------------------------


class TarMemberRangeReader:
    """Index members of an uncompressed `.tar` and expose thread-safe `os.pread` range reads."""

    def __init__(self, tar_path: Path) -> None:
        self.tar_path = Path(tar_path)
        self._fd = os.open(str(self.tar_path), os.O_RDONLY)
        self.members: dict[str, tuple[int, int]] = {}  # normalized_name -> (offset_data, size)
        try:
            with tarfile.open(self.tar_path, "r:") as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        norm = m.name.lstrip("./")
                        self.members[norm] = (int(m.offset_data), int(m.size))
        except Exception:
            os.close(self._fd)
            raise

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __enter__(self) -> "TarMemberRangeReader":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def list_names(self) -> list[str]:
        return sorted(self.members.keys())

    def find_member(self, target: str) -> str | None:
        t = target.lstrip("./")
        if t in self.members:
            return t
        t_base = Path(t).name
        matches = [k for k in self.members if Path(k).name == t_base]
        return matches[0] if len(matches) == 1 else None

    def read_member_bytes(self, name: str) -> bytes:
        off, sz = self.members[name.lstrip("./")]
        if sz == 0:
            return b""
        buf = bytearray(sz)
        view = memoryview(buf)
        pos = 0
        while pos < sz:
            chunk = os.pread(self._fd, sz - pos, off + pos)
            if not chunk:
                raise IOError(f"short pread on tar member {name!r}: {pos}/{sz}")
            view[pos : pos + len(chunk)] = chunk
            pos += len(chunk)
        return bytes(buf)

    def make_zip_reader(self, member_names: Sequence[str]) -> VirtualConcatZipReader:
        resolved: list[tuple[int, int]] = []
        for mn in member_names:
            key = mn.lstrip("./")
            if key not in self.members:
                raise KeyError(f"tar member not found: {mn!r} in {self.tar_path}")
            resolved.append(self.members[key])
        part_sizes = [sz for _off, sz in resolved]

        def _range_read(part_idx: int, start_b: int, end_b_inc: int) -> bytes:
            base_off, part_sz = resolved[part_idx]
            length = int(end_b_inc) - int(start_b) + 1
            if start_b < 0 or start_b + length > part_sz:
                raise IndexError(f"range [{start_b}, {end_b_inc}] out of bounds [0, {part_sz})")
            out = bytearray(length)
            view = memoryview(out)
            pos = 0
            while pos < length:
                chunk = os.pread(self._fd, length - pos, base_off + start_b + pos)
                if not chunk:
                    raise IOError(f"short pread in {self.tar_path} part={part_idx} {pos}/{length}")
                view[pos : pos + len(chunk)] = chunk
                pos += len(chunk)
            return bytes(out)

        reader = VirtualConcatZipReader(part_sizes=part_sizes, range_read_fn=_range_read)
        reader.load_central_directory()
        return reader


# ---------------------------------------------------------------------------
# Per-source counters & WDS shard writer
# ---------------------------------------------------------------------------


@dataclass
class SourceStats:
    source: str
    archive: str = ""
    status: str = "pending"
    images_seen: int = 0
    images_kept: int = 0
    images_leak_blocked: int = 0
    images_decode_failed: int = 0
    raw_annotations: int = 0
    kept_annotations: int = 0
    kept_with_bbox: int = 0
    kept_point_only: int = 0
    kept_tiny: int = 0
    dropped_invalid_box: int = 0
    dropped_area_root: int = 0
    dropped_min_side: int = 0
    dropped_empty_or_root_inst: int = 0
    dropped_low_std: int = 0
    dropped_duplicate: int = 0
    dropped_blocked_tag: int = 0
    shards_written: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "archive": self.archive,
            "status": self.status,
            "images_seen": self.images_seen,
            "images_kept": self.images_kept,
            "images_leak_blocked": self.images_leak_blocked,
            "images_decode_failed": self.images_decode_failed,
            "raw_annotations": self.raw_annotations,
            "kept_annotations": self.kept_annotations,
            "kept_with_bbox": self.kept_with_bbox,
            "kept_point_only": self.kept_point_only,
            "kept_tiny": self.kept_tiny,
            "dropped_invalid_box": self.dropped_invalid_box,
            "dropped_area_root": self.dropped_area_root,
            "dropped_min_side": self.dropped_min_side,
            "dropped_empty_or_root_inst": self.dropped_empty_or_root_inst,
            "dropped_low_std": self.dropped_low_std,
            "dropped_duplicate": self.dropped_duplicate,
            "dropped_blocked_tag": self.dropped_blocked_tag,
            "shards_written": list(self.shards_written),
            "notes": list(self.notes),
            "elapsed_s": round(self.elapsed_s, 3),
        }


@dataclass
class RawAnnotation:
    """Intermediate source-parsed annotation before hygiene filtering."""

    instruction: str
    source_name: str
    os_name: str
    filename: str = ""
    url: str = ""
    raw_source_tag: str = ""
    ui_type: str = ""
    bbox_raw: Sequence[Any] | None = None
    coord_space: str = "auto"  # "norm01" | "norm1000" | "px" | "auto"
    bbox_fmt: str = "xyxy"  # "xyxy" | "xywh"
    point_raw: Sequence[Any] | None = None
    point_coord_space: str = "auto"  # "norm01" | "norm1000" | "px" | "auto"
    has_bbox: bool = True


class WdsShardWriter:
    """Atomic WebDataset `.tar` shard writer compatible with `stage_a.wds_and_zip`."""

    def __init__(
        self,
        out_dir: Path,
        prefix: str,
        shard_size_images: int = DEFAULT_SHARD_SIZE_IMAGES,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = re.sub(r"[^a-zA-Z0-9_.-]+", "_", prefix).strip("_") or "shard"
        self.shard_size_images = max(1, int(shard_size_images))
        self.jpeg_quality = int(jpeg_quality)
        self._shard_idx = 0
        self._count_in_shard = 0
        self._tf: tarfile.TarFile | None = None
        self._tmp_path: Path | None = None
        self._final_path: Path | None = None
        self.shards_written: list[str] = []

    def _open_next(self) -> None:
        while True:
            fname = f"{self.prefix}_{self._shard_idx:05d}.tar"
            cand = self.out_dir / fname
            self._shard_idx += 1
            if not cand.exists():
                break
        self._final_path = cand
        self._tmp_path = cand.with_suffix(".tar.part")
        self._tf = tarfile.open(self._tmp_path, "w:")
        self._count_in_shard = 0

    def _close_current(self) -> None:
        if self._tf is None or self._tmp_path is None or self._final_path is None:
            return
        self._tf.close()
        os.replace(self._tmp_path, self._final_path)
        self.shards_written.append(self._final_path.name)
        self._tf = None
        self._tmp_path = None
        self._final_path = None
        self._count_in_shard = 0

    def write_record(
        self,
        key: str,
        jpeg_bytes: bytes,
        meta: dict[str, Any],
    ) -> None:
        if self._tf is None:
            self._open_next()
        assert self._tf is not None
        safe_key = re.sub(r"[^a-zA-Z0-9_.-]+", "_", key).strip("_") or f"img_{self._count_in_shard:06d}"
        jpg_info = tarfile.TarInfo(name=f"{safe_key}.jpg")
        jpg_info.size = len(jpeg_bytes)
        self._tf.addfile(jpg_info, io.BytesIO(jpeg_bytes))

        meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        json_info = tarfile.TarInfo(name=f"{safe_key}.json")
        json_info.size = len(meta_bytes)
        self._tf.addfile(json_info, io.BytesIO(meta_bytes))

        self._count_in_shard += 1
        if self._count_in_shard >= self.shard_size_images:
            self._close_current()

    def _abort_current(self) -> None:
        if self._tf is not None:
            try:
                self._tf.close()
            except Exception:
                pass
        if self._tmp_path is not None and self._tmp_path.exists():
            try:
                self._tmp_path.unlink()
            except OSError:
                pass
        self._tf = None
        self._tmp_path = None
        self._final_path = None
        self._count_in_shard = 0

    def close(self) -> None:
        self._close_current()

    def __enter__(self) -> "WdsShardWriter":
        return self

    def __exit__(self, exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        if exc_type is not None:
            self._abort_current()
        else:
            self.close()


# ---------------------------------------------------------------------------
# Hygiene gate & record packer
# ---------------------------------------------------------------------------


class PackProcessor:
    """Applies zero-leakage gate, box/text/dup hygiene, and emits WDS records."""

    def __init__(
        self,
        gate: FourHashLeakageGate,
        min_side_px: float = DEFAULT_MIN_SIDE_PX,
        max_area_frac: float = DEFAULT_MAX_AREA_FRAC,
        min_crop_rgb_std: float = 0.0,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        workers: int = 1,
    ) -> None:
        self.gate = gate
        self.min_side_px = float(min_side_px)
        self.max_area_frac = float(max_area_frac)
        self.min_crop_rgb_std = float(min_crop_rgb_std)
        self.jpeg_quality = int(jpeg_quality)
        self.workers = max(1, int(workers))
        self._lock = threading.Lock()
        self._seen_pairs: set[bytes] = set()

    def _clean_point_01(
        self,
        pt_raw: Sequence[Any],
        ow: int,
        oh: int,
        coord_space: str,
    ) -> tuple[float, float] | None:
        if not isinstance(pt_raw, (list, tuple)) or len(pt_raw) != 2:
            return None
        try:
            px, py = float(pt_raw[0]), float(pt_raw[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        if coord_space == "norm01":
            nx, ny = px, py
        elif coord_space == "norm1000":
            nx, ny = px / 1000.0, py / 1000.0
        elif coord_space == "px":
            nx, ny = px / max(1.0, float(ow)), py / max(1.0, float(oh))
        else:
            if max(abs(px), abs(py)) <= 1.01 and min(px, py) >= 0.0:
                nx, ny = px, py
            elif 0.0 <= px <= float(ow) and 0.0 <= py <= float(oh):
                nx, ny = px / float(ow), py / float(oh)
            else:
                return None
        if nx < 0.0 or ny < 0.0 or nx > 1.0 or ny > 1.0:
            return None
        return float(nx), float(ny)

    def process_image_bundle(
        self,
        image: Image.Image,
        anns: Sequence[RawAnnotation],
        source_label: str,
        filename: str,
        os_name: str,
        stats: SourceStats,
        url: str = "",
        raw_source_tag: str = "",
        pre_jpeg_bytes: bytes | None = None,
    ) -> tuple[str, bytes, dict[str, Any]] | None:
        rgb = image.convert("RGB")
        ow, oh = rgb.size
        if ow <= 0 or oh <= 0:
            stats.images_decode_failed += 1
            return None
        stats.images_seen += 1
        stats.raw_annotations += len(anns)

        sha = compute_image_sha256(rgb)
        leaked, _reason = self.gate.check_image(
            image=rgb,
            sha256=sha,
            filename=filename,
            url=url,
            raw_source_tag=raw_source_tag or source_label,
        )
        if leaked:
            stats.images_leak_blocked += 1
            return None

        # Step 1: filter individual annotations
        candidates: list[dict[str, Any]] = []
        for ann in anns:
            if _is_excluded_source_or_tag(ann.raw_source_tag or ann.source_name) or _is_excluded_source_or_tag(ann.filename):
                stats.dropped_blocked_tag += 1
                continue
            inst = str(ann.instruction or "").strip()
            if not inst or "[root]" in inst.lower():
                stats.dropped_empty_or_root_inst += 1
                continue

            has_bbox = bool(ann.has_bbox)
            box01: list[float] | None = None
            pt01: tuple[float, float] | None = None

            if ann.point_raw is not None:
                pt01 = self._clean_point_01(ann.point_raw, ow, oh, ann.point_coord_space)

            if has_bbox and ann.bbox_raw is not None:
                box01 = _normalize_box_to_01(
                    ann.bbox_raw,
                    ow,
                    oh,
                    coord_space=ann.coord_space,
                    fmt=ann.bbox_fmt,
                )
                if box01 is None:
                    stats.dropped_invalid_box += 1
                    continue
                if pt01 is not None:
                    # Keep point clamped inside validated bbox
                    pt01 = (
                        max(box01[0], min(box01[2], pt01[0])),
                        max(box01[1], min(box01[3], pt01[1])),
                    )
                else:
                    pt01 = (0.5 * (box01[0] + box01[2]), 0.5 * (box01[1] + box01[3]))
            else:
                has_bbox = False
                if pt01 is None:
                    stats.dropped_invalid_box += 1
                    continue
                box01 = _synthetic_box_for_point(pt01[0], pt01[1], ow, oh)

            bw_px = (box01[2] - box01[0]) * ow
            bh_px = (box01[3] - box01[1]) * oh
            if bw_px <= 0.0 or bh_px <= 0.0:
                stats.dropped_invalid_box += 1
                continue
            if has_bbox:
                if bw_px < self.min_side_px or bh_px < self.min_side_px:
                    stats.dropped_min_side += 1
                    continue
                area_frac = (bw_px * bh_px) / float(max(ow * oh, 1))
                if area_frac > self.max_area_frac:
                    stats.dropped_area_root += 1
                    continue
            else:
                if bw_px < self.min_side_px or bh_px < self.min_side_px:
                    stats.dropped_min_side += 1
                    continue

            bn1000 = [v * 1000.0 for v in box01]
            if self.min_crop_rgb_std > 0.0 and _bbox_crop_rgb_std(rgb, bn1000) < self.min_crop_rgb_std:
                stats.dropped_low_std += 1
                continue

            box_area_px = float(bw_px * bh_px)
            is_tiny = _is_tiny_box_px(bw_px, bh_px)
            candidates.append(
                {
                    "instruction": inst,
                    "norm_inst": _norm_instruction(inst),
                    "bbox": [round(v, 6) for v in box01],
                    "bbox_norm1000": [round(v, 4) for v in bn1000],
                    "point_xy": [round(pt01[0], 6), round(pt01[1], 6)],
                    "source": ann.source_name,
                    "source_name": ann.source_name,
                    "os": ann.os_name,
                    "platform": ann.os_name,
                    "elem_type": ann.ui_type,
                    "ui_type": ann.ui_type,
                    "width": int(ow),
                    "height": int(oh),
                    "box_area_px": round(box_area_px, 2),
                    "is_tiny": bool(is_tiny),
                    "has_bbox": bool(has_bbox),
                    "is_point_only": bool(not has_bbox),
                }
            )

        if not candidates:
            return None

        # Step 2: per-image ambiguous multi-box check + global (img_sha256, norm_inst) dedup
        by_inst: dict[str, list[dict[str, Any]]] = {}
        for q in candidates:
            by_inst.setdefault(q["norm_inst"], []).append(q)

        kept_queries: list[dict[str, Any]] = []
        with self._lock:
            for ni, grp in by_inst.items():
                if len(grp) > 1:
                    b0 = grp[0]["bbox_norm1000"]
                    same_box = all(
                        max(abs(g["bbox_norm1000"][j] - b0[j]) for j in range(4)) <= 5.0
                        for g in grp[1:]
                    )
                    if not same_box:
                        stats.dropped_duplicate += len(grp)
                        continue
                    stats.dropped_duplicate += len(grp) - 1
                q = grp[0]
                dig = _pair_digest(sha, ni)
                if dig in self._seen_pairs:
                    stats.dropped_duplicate += 1
                    continue
                self._seen_pairs.add(dig)
                q.pop("norm_inst", None)
                kept_queries.append(q)

        if not kept_queries:
            return None

        jpeg_bytes = pre_jpeg_bytes if pre_jpeg_bytes is not None else _encode_jpeg_bytes(rgb, self.jpeg_quality)
        stats.images_kept += 1
        stats.kept_annotations += len(kept_queries)
        for q in kept_queries:
            if q["has_bbox"]:
                stats.kept_with_bbox += 1
            else:
                stats.kept_point_only += 1
            if q["is_tiny"]:
                stats.kept_tiny += 1

        meta = {
            "img_id": f"{source_label}_{sha[:16]}",
            "image_sha256": sha,
            "filename": str(filename),
            "source": str(source_label),
            "source_name": str(source_label),
            "os": str(os_name),
            "platform": str(os_name),
            "width": int(ow),
            "height": int(oh),
            "queries": kept_queries,
        }
        return f"{source_label}_{sha[:20]}", jpeg_bytes, meta


# ---------------------------------------------------------------------------
# Source parsers (all 6 datasets)
# ---------------------------------------------------------------------------


def parse_showui_row(row: dict[str, Any]) -> tuple[Image.Image | None, str, str, list[RawAnnotation]]:
    img_url = str(row.get("image_url") or row.get("img_url") or row.get("filename") or "").strip()
    img = _safe_decode_pil(row.get("image"))
    os_name = _infer_os_from_text(img_url, default="desktop")
    inst = str(row.get("instruction") or "").strip()
    bbox = row.get("bbox")
    pt = row.get("point")
    has_bbox = isinstance(bbox, (list, tuple)) and len(bbox) == 4
    anns = [
        RawAnnotation(
            instruction=inst,
            source_name="showui_desktop",
            os_name=os_name,
            filename=img_url,
            url=img_url,
            raw_source_tag=str(row.get("type") or "showui_desktop"),
            ui_type=str(row.get("type") or ""),
            bbox_raw=bbox if has_bbox else None,
            coord_space="norm01",
            point_raw=pt if isinstance(pt, (list, tuple)) and len(pt) == 2 else None,
            point_coord_space="norm01",
            has_bbox=has_bbox,
        )
    ]
    return img, img_url, os_name, anns


def _pack_showui_tar(
    tar_path: Path,
    processor: PackProcessor,
    writer: WdsShardWriter,
    stats: SourceStats,
    max_images: int | None,
    max_rows: int | None,
    flush_images: int = DEFAULT_SHARD_SIZE_IMAGES,
) -> None:
    import pyarrow.parquet as pq  # type: ignore

    # Group rows by canonical SHA within bounded memory window (`flush_images` unique images).
    pending: dict[str, tuple[Image.Image, str, str, list[RawAnnotation]]] = {}

    def _flush(all_items: bool = False) -> None:
        nonlocal pending
        if not pending:
            return
        keys = list(pending.keys()) if all_items else list(pending.keys())[: len(pending) // 2 or 1]
        for k in keys:
            if (max_images is not None and stats.images_kept >= max_images) or (
                max_rows is not None and stats.kept_annotations >= max_rows
            ):
                pending.clear()
                return
            img, fn, os_n, anns = pending.pop(k)
            res = processor.process_image_bundle(
                image=img,
                anns=anns,
                source_label="showui_desktop",
                filename=fn,
                os_name=os_n,
                stats=stats,
            )
            if res is not None:
                writer.write_record(*res)

    with tarfile.open(tar_path, "r:") as tf:
        parquet_members = sorted(
            [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".parquet")],
            key=lambda m: m.name,
        )
        if not parquet_members:
            raise ValueError(f"no .parquet files found inside {tar_path}")
        for m in parquet_members:
            if (max_images is not None and stats.images_kept >= max_images) or (
                max_rows is not None and stats.kept_annotations >= max_rows
            ):
                break
            fh = tf.extractfile(m)
            if fh is None:
                continue
            with tempfile.NamedTemporaryFile(suffix=".parquet", delete=True) as tmp_pq:
                shutil.copyfileobj(fh, tmp_pq, length=4 * 1024 * 1024)
                tmp_pq.flush()
                pf = pq.ParquetFile(tmp_pq.name)
                for batch in pf.iter_batches(batch_size=128):
                    for row in batch.to_pylist():
                        img, fn, os_n, anns = parse_showui_row(row)
                        if img is None:
                            stats.images_decode_failed += 1
                            continue
                        key = compute_image_sha256(img)
                        if key in pending:
                            pending[key][3].extend(anns)
                        else:
                            pending[key] = (img, fn, os_n, anns)
                        if len(pending) >= flush_images:
                            _flush(all_items=False)
                        if (max_images is not None and stats.images_kept >= max_images) or (
                            max_rows is not None and stats.kept_annotations >= max_rows
                        ):
                            break
                    if (max_images is not None and stats.images_kept >= max_images) or (
                        max_rows is not None and stats.kept_annotations >= max_rows
                    ):
                        break
    _flush(all_items=True)


def parse_osatlas_json(raw_data: Any, domain: str) -> dict[str, list[RawAnnotation]]:
    """Parse OS-Atlas desktop JSON (`list` of image dicts, flat rows, or `dict` map)."""
    source_name = f"osatlas_{domain}"
    by_img: dict[str, list[RawAnnotation]] = {}

    def _add_elem(fn: str, el: dict[str, Any]) -> None:
        if not fn or not isinstance(el, dict):
            return
        by_img.setdefault(fn, []).append(
            RawAnnotation(
                instruction=str(el.get("instruction") or el.get("name") or ""),
                source_name=source_name,
                os_name=domain,
                filename=fn,
                raw_source_tag=source_name,
                ui_type=str(el.get("data_type") or el.get("type") or ""),
                bbox_raw=el.get("bbox"),
                coord_space="norm01",
                has_bbox=True,
            )
        )

    if isinstance(raw_data, dict):
        for fn, val in raw_data.items():
            if isinstance(val, dict) and isinstance(val.get("elements"), list):
                for el in val["elements"]:
                    _add_elem(str(fn), el)
            elif isinstance(val, list):
                for el in val:
                    _add_elem(str(fn), el)
    elif isinstance(raw_data, list):
        for entry in raw_data:
            if not isinstance(entry, dict):
                continue
            fn = str(entry.get("img_filename") or entry.get("image") or entry.get("filename") or "").strip()
            elems = entry.get("elements")
            if isinstance(elems, list):
                for el in elems:
                    _add_elem(fn, el)
            elif "bbox" in entry:
                _add_elem(fn, entry)
    return by_img


def _build_zip_basename_map(members: dict[str, Any]) -> dict[str, list[str]]:
    by_base: dict[str, list[str]] = {}
    for k in members:
        if k.endswith("/"):
            continue
        by_base.setdefault(Path(k).name, []).append(k)
    return by_base


def _resolve_zip_member(fn: str, members: dict[str, Any], by_base: dict[str, list[str]]) -> str | None:
    clean = fn.lstrip("./")
    if clean in members:
        return clean
    alt = f"images/{clean}" if not clean.startswith("images/") else clean[len("images/") :]
    if alt in members:
        return alt
    cands = by_base.get(Path(clean).name, [])
    if len(cands) == 1:
        return cands[0]
    for c in cands:
        if c.endswith(clean):
            return c
    return None


def _pack_osatlas_tar(
    tar_path: Path,
    domain: str,
    processor: PackProcessor,
    writer: WdsShardWriter,
    stats: SourceStats,
    max_images: int | None,
    max_rows: int | None,
) -> None:
    source_name = f"osatlas_{domain}"
    with TarMemberRangeReader(tar_path) as tr:
        names = tr.list_names()
        json_cands = [n for n in names if n.lower().endswith(".json") and domain in Path(n).name.lower()]
        if not json_cands:
            json_cands = [n for n in names if n.lower().endswith(".json")]
        if not json_cands:
            raise ValueError(f"no annotation JSON found in {tar_path}")
        raw_json = json.loads(tr.read_member_bytes(json_cands[0]).decode("utf-8"))
        by_img = parse_osatlas_json(raw_json, domain=domain)
        del raw_json

        # Single zip or multi-part concatenated ZIP64 (windows_image_aa..ad)
        zip_cands = sorted(n for n in names if n.lower().endswith(".zip"))
        part_cands = sorted(n for n in names if re.search(r"_image_[a-z]{2}$", n.lower()))
        zip_parts = zip_cands if zip_cands else part_cands
        if not zip_parts:
            raise ValueError(f"no image zip/split-zip members found in {tar_path} (members={names})")
        zreader = tr.make_zip_reader(zip_parts)
        by_base = _build_zip_basename_map(zreader.members)

        def _fetch_one(item: tuple[str, list[RawAnnotation]]) -> tuple[str, list[RawAnnotation], bytes] | None:
            fn, anns = item
            mname = _resolve_zip_member(fn, zreader.members, by_base)
            if mname is None:
                return None
            return fn, anns, zreader.read_member(mname)

        items = list(by_img.items())
        with ThreadPoolExecutor(max_workers=processor.workers) as ex:
            for start in range(0, len(items), max(8, processor.workers * 8)):
                if (max_images is not None and stats.images_kept >= max_images) or (
                    max_rows is not None and stats.kept_annotations >= max_rows
                ):
                    break
                chunk = items[start : start + max(8, processor.workers * 8)]
                for fetched in ex.map(_fetch_one, chunk):
                    if fetched is None:
                        stats.images_decode_failed += 1
                        continue
                    fn, anns, raw_bytes = fetched
                    img = _safe_decode_pil(raw_bytes)
                    if img is None:
                        stats.images_decode_failed += 1
                        continue
                    res = processor.process_image_bundle(
                        image=img,
                        anns=anns,
                        source_label=source_name,
                        filename=fn,
                        os_name=domain,
                        stats=stats,
                    )
                    if res is not None:
                        writer.write_record(*res)
                    if (max_images is not None and stats.images_kept >= max_images) or (
                        max_rows is not None and stats.kept_annotations >= max_rows
                    ):
                        break


def parse_aria_ui_json(raw_data: Any) -> list[tuple[str, list[RawAnnotation]]]:
    """Parse clean Aria-UI fix JSON strictly keeping raw AT-SPI fields (LLM fields stripped)."""
    entries: list[tuple[str, list[RawAnnotation]]] = []

    def _convert_entry(fn: str, elems: list[Any]) -> None:
        if not fn or not isinstance(elems, list):
            return
        anns: list[RawAnnotation] = []
        for elem in elems:
            if not isinstance(elem, dict):
                continue
            clean = strip_aria_ui_llm_fields(elem)
            raw_name = str(clean.get("name") or "").strip()
            raw_text = str(clean.get("text") or "").strip().strip('"').strip()
            raw_desc = str(clean.get("description") or "").strip()
            inst = raw_name or raw_text or raw_desc
            pos = clean.get("position (top-left x&y)")
            if pos is None:
                pos = clean.get("position")
            size = clean.get("size (w&h)")
            if size is None:
                size = clean.get("size")
            if not isinstance(pos, (list, tuple)) or len(pos) != 2:
                anns.append(
                    RawAnnotation(
                        instruction=inst,
                        source_name="aria_ui_desktop",
                        os_name="linux",
                        filename=fn,
                        raw_source_tag="aria_ui_desktop",
                        ui_type=str(clean.get("tag") or ""),
                        bbox_raw=None,
                        has_bbox=True,
                    )
                )
                continue
            if not isinstance(size, (list, tuple)) or len(size) != 2:
                continue
            anns.append(
                RawAnnotation(
                    instruction=inst,
                    source_name="aria_ui_desktop",
                    os_name="linux",
                    filename=fn,
                    raw_source_tag="aria_ui_desktop",
                    ui_type=str(clean.get("tag") or ""),
                    bbox_raw=[pos[0], pos[1], size[0], size[1]],
                    coord_space="px",
                    bbox_fmt="xywh",
                    has_bbox=True,
                )
            )
        if anns:
            entries.append((fn, anns))

    if isinstance(raw_data, list):
        for entry in raw_data:
            if isinstance(entry, dict):
                fn = str(entry.get("img_filename") or entry.get("image") or entry.get("filename") or "").strip()
                _convert_entry(fn, entry.get("elements") or [])
    elif isinstance(raw_data, dict):
        for fn, val in raw_data.items():
            if isinstance(val, dict):
                _convert_entry(str(fn), val.get("elements") or [])
            elif isinstance(val, list):
                _convert_entry(str(fn), val)
    return entries


def _pack_aria_ui_tar(
    tar_path: Path,
    processor: PackProcessor,
    writer: WdsShardWriter,
    stats: SourceStats,
    max_images: int | None,
    max_rows: int | None,
) -> None:
    with TarMemberRangeReader(tar_path) as tr:
        names = tr.list_names()
        # Explicitly verify deprecated corrupted files are NEVER ingested
        skipped_dep = [
            n
            for n in names
            if n.lower() in _ARIA_UI_DEPRECATED_LOW or Path(n).name.lower() in _ARIA_UI_DEPRECATED_BASES
        ]
        if skipped_dep:
            stats.notes.append(f"skipped_deprecated={skipped_dep}")

        found_pairs = 0
        for json_rel, zip_base in ARIA_UI_PAIR_MAP:
            jm = tr.find_member(json_rel)
            zm = tr.find_member(f"desktop/{zip_base}") or tr.find_member(zip_base)
            if jm is None or zm is None:
                continue
            found_pairs += 1
            raw_json = json.loads(tr.read_member_bytes(jm).decode("utf-8"))
            entries = parse_aria_ui_json(raw_json)
            del raw_json
            zreader = tr.make_zip_reader([zm])
            by_base = _build_zip_basename_map(zreader.members)
            for fn, anns in entries:
                if (max_images is not None and stats.images_kept >= max_images) or (
                    max_rows is not None and stats.kept_annotations >= max_rows
                ):
                    return
                mname = _resolve_zip_member(fn, zreader.members, by_base)
                if mname is None:
                    stats.images_decode_failed += 1
                    continue
                img = _safe_decode_pil(zreader.read_member(mname))
                if img is None:
                    stats.images_decode_failed += 1
                    continue
                res = processor.process_image_bundle(
                    image=img,
                    anns=anns,
                    source_label="aria_ui_desktop",
                    filename=fn,
                    os_name="linux",
                    stats=stats,
                )
                if res is not None:
                    writer.write_record(*res)
        if found_pairs == 0:
            raise ValueError(
                f"no clean Aria-UI fix (json, zip) pairs found in {tar_path}; "
                f"expected one of {ARIA_UI_PAIR_MAP}, saw {names}"
            )


def _parse_aguvis_guienv_rows(row: dict[str, Any]) -> tuple[str, list[RawAnnotation]]:
    img_ref = str(row.get("image") or row.get("img_filename") or "").strip()
    os_name = _infer_os_from_text(img_ref, default="desktop")
    anns: list[RawAnnotation] = []
    # Schema A: explicit elements list
    elems = row.get("elements")
    if isinstance(elems, list):
        for el in elems:
            if not isinstance(el, dict):
                continue
            inst = str(el.get("instruction") or el.get("text") or el.get("name") or "").strip()
            bx = el.get("bbox")
            if isinstance(bx, (list, tuple)) and len(bx) == 4:
                anns.append(
                    RawAnnotation(
                        instruction=inst,
                        source_name="aguvis_guienv",
                        os_name=os_name,
                        filename=img_ref,
                        raw_source_tag="aguvis_guienv",
                        ui_type=str(el.get("type") or el.get("data_type") or ""),
                        bbox_raw=bx,
                        coord_space="auto",
                        has_bbox=True,
                    )
                )
        return img_ref, anns

    # Schema B: direct bbox + instruction
    if isinstance(row.get("bbox"), (list, tuple)) and len(row["bbox"]) == 4:
        anns.append(
            RawAnnotation(
                instruction=str(row.get("instruction") or "").strip(),
                source_name="aguvis_guienv",
                os_name=os_name,
                filename=img_ref,
                raw_source_tag="aguvis_guienv",
                bbox_raw=row["bbox"],
                coord_space="auto",
                has_bbox=True,
            )
        )
        return img_ref, anns

    # Schema C: ShareGPT conversations (`human` + `gpt` with box or point)
    convs = row.get("conversations") or []
    pending_h = ""
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from") or turn.get("role") or "").strip().lower()
        val = str(turn.get("value") or turn.get("content") or "")
        if role in ("human", "user"):
            pending_h = val.replace("<image>", "").strip()
        elif role in ("gpt", "assistant") and pending_h:
            inst = pending_h
            pending_h = ""
            m_box = _RE_BRACKET_BOX.search(val)
            if m_box is not None:
                bx = [float(m_box.group(i)) for i in range(1, 5)]
                anns.append(
                    RawAnnotation(
                        instruction=inst,
                        source_name="aguvis_guienv",
                        os_name=os_name,
                        filename=img_ref,
                        raw_source_tag="aguvis_guienv",
                        bbox_raw=bx,
                        coord_space="auto",
                        has_bbox=True,
                    )
                )
                continue
            m_xy = _RE_AGUVIS_POINT_XY.search(val) or _RE_PAREN_PAIR.search(val)
            if m_xy is not None:
                px, py = float(m_xy.group(1)), float(m_xy.group(2))
                anns.append(
                    RawAnnotation(
                        instruction=inst,
                        source_name="aguvis_guienv",
                        os_name=os_name,
                        filename=img_ref,
                        raw_source_tag="aguvis_guienv",
                        point_raw=(px, py),
                        point_coord_space="auto",
                        has_bbox=False,
                    )
                )
    return img_ref, anns


def parse_aguvis_omniact_entry(row: dict[str, Any], orig_w: int, orig_h: int) -> tuple[str, list[RawAnnotation]]:
    img_ref = str(row.get("image") or row.get("img_filename") or "").strip()
    os_name = _infer_os_from_text(img_ref, default="desktop")
    convs = row.get("conversations") or []
    anns: list[RawAnnotation] = []
    pending_h = ""
    for turn in convs:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from") or turn.get("role") or "").strip().lower()
        val = str(turn.get("value") or turn.get("content") or "")
        if role in ("human", "user"):
            pending_h = val.replace("<image>", "").strip()
        elif role in ("gpt", "assistant") and pending_h:
            inst = pending_h
            pending_h = ""
            parsed = _parse_omniact_xy_norm1000(val.strip(), orig_w, orig_h)
            if parsed is None:
                continue
            anns.append(
                RawAnnotation(
                    instruction=inst,
                    source_name="aguvis_omniact",
                    os_name=os_name,
                    filename=img_ref,
                    raw_source_tag="aguvis_omniact",
                    point_raw=(parsed[0], parsed[1]),
                    point_coord_space="norm1000",
                    has_bbox=False,
                )
            )
    return img_ref, anns


def _pack_aguvis_tar(
    tar_path: Path,
    processor: PackProcessor,
    writer: WdsShardWriter,
    stats: SourceStats,
    max_images: int | None,
    max_rows: int | None,
) -> None:
    with TarMemberRangeReader(tar_path) as tr:
        names = tr.list_names()
        sub_specs = [
            ("omniact_fix.json", "omniact.zip", "omniact"),
            ("guienv.json", "guienvs.zip", "guienv"),
        ]
        found = 0
        for json_name, zip_name, kind in sub_specs:
            jm = tr.find_member(json_name)
            zm = tr.find_member(zip_name)
            if jm is None or zm is None:
                continue
            found += 1
            raw_json = json.loads(tr.read_member_bytes(jm).decode("utf-8"))
            if not isinstance(raw_json, list):
                continue
            zreader = tr.make_zip_reader([zm])
            by_base = _build_zip_basename_map(zreader.members)
            for row in raw_json:
                if (max_images is not None and stats.images_kept >= max_images) or (
                    max_rows is not None and stats.kept_annotations >= max_rows
                ):
                    return
                if not isinstance(row, dict):
                    continue
                img_ref = str(row.get("image") or row.get("img_filename") or "").strip()
                if not img_ref:
                    continue
                mname = _resolve_zip_member(img_ref, zreader.members, by_base)
                if mname is None:
                    stats.images_decode_failed += 1
                    continue
                img = _safe_decode_pil(zreader.read_member(mname))
                if img is None:
                    stats.images_decode_failed += 1
                    continue
                ow, oh = img.size
                if kind == "omniact":
                    fn, anns = parse_aguvis_omniact_entry(row, ow, oh)
                    src_label = "aguvis_omniact"
                else:
                    fn, anns = _parse_aguvis_guienv_rows(row)
                    src_label = "aguvis_guienv"
                if not anns:
                    continue
                res = processor.process_image_bundle(
                    image=img,
                    anns=anns,
                    source_label=src_label,
                    filename=fn,
                    os_name=_infer_os_from_text(fn, default="desktop"),
                    stats=stats,
                )
                if res is not None:
                    writer.write_record(*res)
        if found == 0:
            raise ValueError(f"no Aguvis (omniact/guienv) json+zip pairs found in {tar_path} (members={names})")


def parse_gui360_entry(entry: dict[str, Any]) -> tuple[str, list[RawAnnotation]]:
    """Extract deterministic Windows UIA controls from a GUI-360 screen_parsing entry."""
    fn, controls = _extract_gui360_entry_image_and_controls(entry)
    anns: list[RawAnnotation] = []
    for ctrl in controls:
        raw_label = str(ctrl.get("control_text") or ctrl.get("name") or ctrl.get("title") or "").strip()
        rect = ctrl.get("control_rect")
        if rect is None:
            rect = ctrl.get("bbox")
        bbox_raw: Sequence[Any] | None = None
        fmt = "xyxy"
        if isinstance(rect, dict):
            x0 = rect.get("left", rect.get("x0", 0.0))
            y0 = rect.get("top", rect.get("y0", 0.0))
            if "right" in rect or "x1" in rect:
                x1 = rect.get("right", rect.get("x1", 0.0))
                y1 = rect.get("bottom", rect.get("y1", 0.0))
                bbox_raw = [x0, y0, x1, y1]
                fmt = "xyxy"
            else:
                w = rect.get("width", rect.get("w", 0.0))
                h = rect.get("height", rect.get("h", 0.0))
                bbox_raw = [x0, y0, w, h]
                fmt = "xywh"
        elif isinstance(rect, (list, tuple)) and len(rect) == 4:
            bbox_raw = rect
            fmt = "xyxy"
        anns.append(
            RawAnnotation(
                instruction=raw_label,
                source_name="gui360",
                os_name="windows",
                filename=fn,
                raw_source_tag="gui360",
                ui_type=str(ctrl.get("control_type") or ctrl.get("type") or ""),
                bbox_raw=bbox_raw,
                coord_space="auto",
                bbox_fmt=fmt,
                has_bbox=True,
            )
        )
    return fn, anns


def _normalize_gui360_key(path_str: str) -> str:
    p = str(path_str or "").strip().replace("\\", "/").lstrip("./")
    while p.startswith("images/images/"):
        p = p[len("images/") :]
    return p


def _load_gui360_annotations(ann_path: Path, stats: SourceStats) -> tuple[dict[str, list[RawAnnotation]], dict[str, list[str]]]:
    """Load clean deterministic train UIA screen_parsing annotations from tar or json."""
    by_rel: dict[str, list[RawAnnotation]] = {}
    by_base: dict[str, list[str]] = {}

    def _ingest_json_obj(obj: Any) -> int:
        added = 0
        rows = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
        for entry in rows:
            if not isinstance(entry, dict):
                continue
            fn, anns = parse_gui360_entry(entry)
            if not fn or not anns:
                continue
            rk = _normalize_gui360_key(fn)
            if rk in by_rel:
                by_rel[rk].extend(anns)
            else:
                by_rel[rk] = list(anns)
                by_base.setdefault(Path(rk).name, []).append(rk)
            added += len(anns)
        return added

    if ann_path.suffix.lower() == ".json":
        assert_clean_dataset_split(HF_REPOS["gui360"], f"processed_data/screen_parsing_train/{ann_path.name}")
        _ingest_json_obj(json.loads(ann_path.read_text(encoding="utf-8")))
    elif tarfile.is_tarfile(ann_path):
        with tarfile.open(ann_path, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.lower().endswith(".json"):
                    continue
                low = m.name.lower().lstrip("./")
                if any(bad in low for bad in _GUI360_BAD_SPLIT_TOKENS):
                    continue
                if "screen_parsing" not in low and "uia_controls" not in low:
                    continue
                if "train" not in low:
                    continue
                assert_clean_dataset_split(HF_REPOS["gui360"], m.name.lstrip("./"))
                fh = tf.extractfile(m)
                if fh is None:
                    continue
                try:
                    obj = json.loads(fh.read().decode("utf-8"))
                except Exception:
                    continue
                n = _ingest_json_obj(obj)
                if n > 0:
                    stats.notes.append(f"ann_member={m.name}:{n}")
    else:
        raise ValueError(f"unsupported GUI-360 annotations file: {ann_path}")
    return by_rel, by_base


def _pack_gui360_tar_gz(
    image_tar_path: Path,
    ann_path: Path,
    processor: PackProcessor,
    writer: WdsShardWriter,
    stats: SourceStats,
    max_images: int | None,
    max_rows: int | None,
) -> None:
    if "test" in image_tar_path.name.lower():
        raise ValueError(f"POLICY VIOLATION: refusing to pack GUI-360 test archive {image_tar_path.name!r}")
    by_rel, by_base = _load_gui360_annotations(ann_path, stats)
    if not by_rel:
        stats.status = "no_clean_annotations"
        stats.notes.append("no clean train UIA screen_parsing annotations matched allowlist")
        return

    mode = "r|gz" if image_tar_path.name.lower().endswith((".tar.gz", ".tgz")) else "r|"
    with tarfile.open(image_tar_path, mode) as tf:
        for member in tf:
            if (max_images is not None and stats.images_kept >= max_images) or (
                max_rows is not None and stats.kept_annotations >= max_rows
            ):
                break
            if not member.isfile():
                continue
            rk = _normalize_gui360_key(member.name)
            ext = Path(rk).suffix.lower()
            if ext not in IMG_EXTS:
                continue
            anns = by_rel.get(rk)
            if anns is None and rk.startswith("images/"):
                anns = by_rel.get(rk[len("images/") :])
            if anns is None and not rk.startswith("images/"):
                anns = by_rel.get(f"images/{rk}")
            if anns is None:
                cands = by_base.get(Path(rk).name, [])
                if len(cands) == 1:
                    anns = by_rel[cands[0]]
            if not anns:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            img = _safe_decode_pil(fh.read())
            if img is None:
                stats.images_decode_failed += 1
                continue
            res = processor.process_image_bundle(
                image=img,
                anns=anns,
                source_label="gui360",
                filename=rk,
                os_name="windows",
                stats=stats,
            )
            if res is not None:
                writer.write_record(*res)


def parse_uground_row(row: dict[str, Any]) -> tuple[Image.Image | None, int, int, list[RawAnnotation]]:
    img = _safe_decode_pil(row.get("image"))
    def _safe_dim(v: Any) -> int:
        if v is None:
            return 0
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return 0
        if not math.isfinite(fv) or fv <= 0.0:
            return 0
        return int(fv)
    ow = _safe_dim(row.get("width"))
    oh = _safe_dim(row.get("height"))
    if (ow <= 0 or oh <= 0) and img is not None:
        ow, oh = img.size
    parsed = parse_uground_conversations(row.get("conversations", ""))
    if parsed is None:
        return img, ow, oh, []
    desc, (px, py) = parsed
    anns = [
        RawAnnotation(
            instruction=desc,
            source_name="uground",
            os_name="web",
            filename=str(row.get("image_path") or row.get("filename") or ""),
            raw_source_tag="uground",
            point_raw=(px, py),
            point_coord_space="px",
            has_bbox=False,
        )
    ]
    return img, ow, oh, anns


def _pack_uground_tar(
    tar_path: Path,
    processor: PackProcessor,
    writer: WdsShardWriter,
    stats: SourceStats,
    max_images: int | None,
    max_rows: int | None,
    flush_images: int = DEFAULT_SHARD_SIZE_IMAGES,
) -> None:
    import pyarrow.parquet as pq  # type: ignore

    pending: dict[str, tuple[Image.Image, str, list[RawAnnotation]]] = {}

    def _flush(all_items: bool = False) -> None:
        nonlocal pending
        if not pending:
            return
        keys = list(pending.keys()) if all_items else list(pending.keys())[: len(pending) // 2 or 1]
        for k in keys:
            if (max_images is not None and stats.images_kept >= max_images) or (
                max_rows is not None and stats.kept_annotations >= max_rows
            ):
                pending.clear()
                return
            img, fn, anns = pending.pop(k)
            res = processor.process_image_bundle(
                image=img,
                anns=anns,
                source_label="uground",
                filename=fn,
                os_name="web",
                stats=stats,
            )
            if res is not None:
                writer.write_record(*res)

    with tarfile.open(tar_path, "r:") as tf:
        parquet_members = sorted(
            [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".parquet")],
            key=lambda m: m.name,
        )
        if not parquet_members:
            raise ValueError(f"no .parquet files found inside {tar_path}")
        for m in parquet_members:
            if (max_images is not None and stats.images_kept >= max_images) or (
                max_rows is not None and stats.kept_annotations >= max_rows
            ):
                break
            fh = tf.extractfile(m)
            if fh is None:
                continue
            with tempfile.NamedTemporaryFile(suffix=".parquet", delete=True) as tmp_pq:
                shutil.copyfileobj(fh, tmp_pq, length=4 * 1024 * 1024)
                tmp_pq.flush()
                pf = pq.ParquetFile(tmp_pq.name)
                for batch in pf.iter_batches(batch_size=128):
                    for row in batch.to_pylist():
                        img, _ow, _oh, anns = parse_uground_row(row)
                        if img is None:
                            stats.images_decode_failed += 1
                            continue
                        if not anns:
                            stats.dropped_invalid_box += 1
                            continue
                        sha = compute_image_sha256(img)
                        fn = anns[0].filename or f"uground_{sha[:12]}.png"
                        if sha in pending:
                            pending[sha][2].extend(anns)
                        else:
                            pending[sha] = (img, fn, anns)
                        if len(pending) >= flush_images:
                            _flush(all_items=False)
                        if (max_images is not None and stats.images_kept >= max_images) or (
                            max_rows is not None and stats.kept_annotations >= max_rows
                        ):
                            break
                    if (max_images is not None and stats.images_kept >= max_images) or (
                        max_rows is not None and stats.kept_annotations >= max_rows
                    ):
                        break
    _flush(all_items=True)


# ---------------------------------------------------------------------------
# Archive classification & manifest management
# ---------------------------------------------------------------------------


def classify_archive(name: str) -> str | None:
    low = Path(name).name.lower()
    if low == "showui_desktop.tar":
        return "showui_desktop"
    if low == "os_atlas_desktop_linux.tar":
        return "os_atlas_linux"
    if low == "os_atlas_desktop_macos.tar":
        return "os_atlas_macos"
    if low == "os_atlas_desktop_windows.tar":
        return "os_atlas_windows"
    if low == "aria_ui_desktop.tar":
        return "aria_ui_desktop"
    if low == "aguvis_stage1_desktop.tar":
        return "aguvis_desktop"
    if low == "gui360_train_image.tar.gz":
        return "gui360"
    if low == "gui360_test_image.tar.gz":
        return "gui360_test_forbidden"
    if low == "gui360_annotations_and_processed.tar":
        return "gui360_annotations"
    if low.startswith("uground_v1_coord_shard_") and low.endswith(".tar"):
        return "uground"
    return None


def _load_manifest(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "schema": "v10_datamaxx_manifest_v1",
        "created_utc": _utc_now_iso(),
        "updated_utc": _utc_now_iso(),
        "eval_leakage_index": {},
        "archives": {},
        "totals": {},
        "peak_rss_mb": 0.0,
    }


def _save_manifest_atomic(path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_utc"] = _utc_now_iso()
    manifest["peak_rss_mb"] = round(_peak_rss_mb(), 2)
    totals = {
        "images_seen": 0,
        "images_kept": 0,
        "images_leak_blocked": 0,
        "raw_annotations": 0,
        "kept_annotations": 0,
        "kept_with_bbox": 0,
        "kept_point_only": 0,
        "kept_tiny": 0,
        "dropped_invalid_box": 0,
        "dropped_area_root": 0,
        "dropped_min_side": 0,
        "dropped_empty_or_root_inst": 0,
        "dropped_low_std": 0,
        "dropped_duplicate": 0,
        "dropped_blocked_tag": 0,
        "total_shards": 0,
    }
    by_source: dict[str, dict[str, int]] = {}
    for entry in manifest.get("archives", {}).values():
        src = str(entry.get("source") or "unknown")
        s_acc = by_source.setdefault(src, {k: 0 for k in totals})
        for k in totals:
            if k == "total_shards":
                v = len(entry.get("shards_written") or [])
            else:
                v = int(entry.get(k) or 0)
            totals[k] += v
            s_acc[k] += v
    manifest["totals"] = totals
    manifest["by_source"] = by_source
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _check_disk_budget(out_dir: Path, work_dir: Path, incoming_bytes: int, max_gb_disk: float) -> tuple[bool, str]:
    cap_bytes = int(float(max_gb_disk) * 1e9)
    used_bytes = _dir_size_bytes(out_dir) + _dir_size_bytes(work_dir)
    if cap_bytes > 0 and used_bytes + incoming_bytes > cap_bytes:
        return (
            False,
            f"disk cap exceeded: used={used_bytes/1e9:.2f}GB + incoming={incoming_bytes/1e9:.2f}GB > max={max_gb_disk:.2f}GB",
        )
    check_path = work_dir if work_dir.exists() else out_dir
    check_path.mkdir(parents=True, exist_ok=True)
    free_b = shutil.disk_usage(check_path).free
    if incoming_bytes > 0 and free_b < incoming_bytes + 2_000_000_000:
        return False, f"insufficient free disk: free={free_b/1e9:.2f}GB < need={(incoming_bytes+2e9)/1e9:.2f}GB"
    return True, ""


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-leakage v10_datamaxx streaming ingest & WebDataset packer (NO rclone!)."
    )
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--source-dir", type=Path, help="Local directory containing raw archives.")
    src_grp.add_argument(
        "--gdrive-folder",
        type=str,
        help="Google Drive folder path via native Python Drive API v3 (e.g. seimei-staging/executioner/raw_desktop).",
    )
    ap.add_argument("--gdrive-conf", type=Path, default=Path("<rclone-config>"), help="OAuth2 config file (never printed).")
    ap.add_argument("--gdrive-token-file", type=Path, default=None, help="Optional file containing raw OAuth2 access token.")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/v10_pack_work"), help="Temp dir for one-archive-at-a-time streaming.")
    ap.add_argument("--out-wds-dir", type=Path, required=True, help="Output WebDataset .tar shard directory.")
    ap.add_argument("--eval-hash-index", type=Path, default=None, help="Path to ZeroLeakageIndex JSON.")
    ap.add_argument(
        "--eval-image-dirs",
        nargs="*",
        default=[],
        help="Local eval image directories (NAME=PATH or PATH) for 4-hash index build (never emitted to WDS).",
    )
    ap.add_argument(
        "--build-eval-index-from-hf",
        action="store_true",
        default=False,
        help="Build v2 4-hash index live from HF ScreenSpot-v2 + ScreenSpot-Pro + OSWorld-G.",
    )
    ap.add_argument("--build-eval-index-out", type=Path, default=None, help="Optional path to save built v2 eval index JSON.")
    ap.add_argument("--allow-empty-eval-index", action="store_true", default=False, help="Testing only; disable fail-closed empty index guard.")
    ap.add_argument("--dhash-threshold", type=int, default=DEFAULT_DHASH_THRESHOLD)
    ap.add_argument("--min-side-px", type=float, default=DEFAULT_MIN_SIDE_PX)
    ap.add_argument("--max-area-frac", type=float, default=DEFAULT_MAX_AREA_FRAC)
    ap.add_argument("--min-crop-rgb-std", type=float, default=0.0)
    ap.add_argument("--max-gb-disk", type=float, default=120.0, help="Hard disk usage cap in GB across out+work dirs.")
    ap.add_argument("--workers", type=int, default=4, help="CPU worker threads for ZIP range reads.")
    ap.add_argument("--shard-size-images", type=int, default=DEFAULT_SHARD_SIZE_IMAGES)
    ap.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY)
    ap.add_argument("--max-images-per-source", type=int, default=None)
    ap.add_argument("--max-rows-per-source", type=int, default=None)
    ap.add_argument("--sources", type=str, default=None, help="Optional comma-separated source filter.")
    ap.add_argument("--gui360-annotations", type=Path, default=None, help="Optional local GUI-360 annotations tar or json.")
    ap.add_argument("--resume", action="store_true", default=False, help="Skip archives already marked done in v10_manifest.json.")
    ap.add_argument("--keep-raw", action="store_true", default=False, help="Do not delete local raw archives after packing.")
    ap.add_argument("--no-verify-md5", action="store_true", default=False, help="Skip Drive MD5 verification after download.")
    return ap


def run_packer(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_wds_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "v10_manifest.json"
    manifest = _load_manifest(manifest_path)

    gate, eval_meta = load_or_build_eval_gate(args)
    manifest["eval_leakage_index"] = eval_meta
    _save_manifest_atomic(manifest_path, manifest)

    processor = PackProcessor(
        gate=gate,
        min_side_px=args.min_side_px,
        max_area_frac=args.max_area_frac,
        min_crop_rgb_std=args.min_crop_rgb_std,
        jpeg_quality=args.jpeg_quality,
        workers=args.workers,
    )

    allowed_sources: set[str] | None = None
    if args.sources:
        allowed_sources = {s.strip().lower() for s in args.sources.split(",") if s.strip()}

    gd_client: GDriveV3Client | None = None
    remote_files: dict[str, dict[str, Any]] = {}
    local_files: dict[str, Path] = {}

    if args.gdrive_folder:
        gd_client = GDriveV3Client(
            conf_path=args.gdrive_conf,
            token_file=args.gdrive_token_file,
        )
        folder_id = gd_client.resolve_folder_id(args.gdrive_folder)
        for f in gd_client.list_files(folder_id):
            nm = str(f.get("name") or "")
            if nm:
                remote_files[nm] = f
        archive_names = sorted(remote_files.keys())
        _log(f"Drive folder {args.gdrive_folder}: {len(archive_names)} files")
    else:
        src_dir = Path(args.source_dir)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"--source-dir not found: {src_dir}")
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                local_files[p.name] = p
        archive_names = sorted(local_files.keys())
        _log(f"Local source dir {src_dir}: {len(archive_names)} files")

    # Fetch or locate GUI-360 annotations upfront (small relative to image tar.gz) if needed
    gui360_ann_local: Path | None = Path(args.gui360_annotations) if args.gui360_annotations else None
    gui360_ann_downloaded = False
    if gui360_ann_local is None:
        if "gui360_annotations_and_processed.tar" in local_files:
            gui360_ann_local = local_files["gui360_annotations_and_processed.tar"]
        elif gd_client is not None and "gui360_annotations_and_processed.tar" in remote_files:
            if allowed_sources is None or "gui360" in allowed_sources:
                fmeta = remote_files["gui360_annotations_and_processed.tar"]
                ok, reason = _check_disk_budget(out_dir, work_dir, int(fmeta.get("size") or 0), args.max_gb_disk)
                if ok:
                    gui360_ann_local = gd_client.download_file_stream(
                        fmeta,
                        work_dir / "gui360_annotations_and_processed.tar",
                        verify_md5=not args.no_verify_md5,
                    )
                    gui360_ann_downloaded = True
                else:
                    _log(f"skip GUI-360 annotations download: {reason}")

    # Deterministic small-to-large archive order so quick sources verify immediately
    def _archive_sort_key(nm: str) -> tuple[int, str]:
        if nm in remote_files:
            return (int(remote_files[nm].get("size") or 0), nm)
        return (int(local_files[nm].stat().st_size), nm)

    archive_names.sort(key=_archive_sort_key)

    for nm in archive_names:
        src_kind = classify_archive(nm)
        if src_kind is None or src_kind == "gui360_annotations":
            continue
        if src_kind == "gui360_test_forbidden":
            st = SourceStats(source="gui360", archive=nm, status="skipped_policy_test_split")
            st.notes.append("GUI-360 test archive strictly excluded by zero-leakage policy")
            manifest["archives"][nm] = st.to_dict()
            _save_manifest_atomic(manifest_path, manifest)
            _log(f"SKIP policy-blocked archive: {nm}")
            continue
        if allowed_sources is not None and src_kind.lower() not in allowed_sources:
            continue

        prev = manifest.get("archives", {}).get(nm)
        if args.resume and isinstance(prev, dict) and prev.get("status") == "done":
            prev_shards = prev.get("shards_written") or []
            shards_ok = all((out_dir / sf).is_file() for sf in prev_shards) and (
                len(prev_shards) > 0 or int(prev.get("kept_annotations") or 0) == 0
            )
            if shards_ok:
                _log(f"RESUME skip already-packed archive: {nm}")
                continue
            _log(f"RESUME re-packing {nm}: missing shards on disk")

        t0 = time.perf_counter()
        stats = SourceStats(source=src_kind, archive=nm)
        downloaded_path: Path | None = None

        try:
            if src_kind == "gui360" and (gui360_ann_local is None or not gui360_ann_local.is_file()):
                stats.status = "awaiting_annotations"
                stats.notes.append("gui360_annotations_and_processed.tar (or --gui360-annotations) not present")
                manifest["archives"][nm] = stats.to_dict()
                _save_manifest_atomic(manifest_path, manifest)
                _log(f"SKIP {nm}: awaiting gui360 annotations archive")
                continue

            if gd_client is not None:
                fmeta = remote_files[nm]
                fsize = int(fmeta.get("size") or 0)
                ok, reason = _check_disk_budget(out_dir, work_dir, fsize, args.max_gb_disk)
                if not ok:
                    stats.status = "skipped_disk_budget"
                    stats.notes.append(reason)
                    manifest["archives"][nm] = stats.to_dict()
                    _save_manifest_atomic(manifest_path, manifest)
                    _log(f"SKIP {nm}: {reason}")
                    continue
                local_path = gd_client.download_file_stream(
                    fmeta,
                    work_dir / nm,
                    verify_md5=not args.no_verify_md5,
                )
                downloaded_path = local_path
            else:
                local_path = local_files[nm]

            _log(f"PACK start {nm} -> source={src_kind} (rss={_peak_rss_mb():.0f} MiB)")
            shard_prefix = Path(nm).stem
            if shard_prefix.endswith(".tar"):
                shard_prefix = shard_prefix[:-4]
            # Clean any stale shards from prior failed/unresumed runs for this archive prefix.
            for stale in list(out_dir.glob(f"{shard_prefix}_*.tar")) + list(out_dir.glob(f"{shard_prefix}_*.tar.part")):
                stale.unlink(missing_ok=True)

            writer = WdsShardWriter(
                out_dir=out_dir,
                prefix=shard_prefix,
                shard_size_images=args.shard_size_images,
                jpeg_quality=args.jpeg_quality,
            )
            with writer:
                if src_kind == "showui_desktop":
                    _pack_showui_tar(
                        local_path,
                        processor,
                        writer,
                        stats,
                        args.max_images_per_source,
                        args.max_rows_per_source,
                        flush_images=args.shard_size_images,
                    )
                elif src_kind in ("os_atlas_linux", "os_atlas_macos", "os_atlas_windows"):
                    domain = src_kind.split("_")[-1]
                    _pack_osatlas_tar(
                        local_path,
                        domain,
                        processor,
                        writer,
                        stats,
                        args.max_images_per_source,
                        args.max_rows_per_source,
                    )
                elif src_kind == "aria_ui_desktop":
                    _pack_aria_ui_tar(
                        local_path,
                        processor,
                        writer,
                        stats,
                        args.max_images_per_source,
                        args.max_rows_per_source,
                    )
                elif src_kind == "aguvis_desktop":
                    _pack_aguvis_tar(
                        local_path,
                        processor,
                        writer,
                        stats,
                        args.max_images_per_source,
                        args.max_rows_per_source,
                    )
                elif src_kind == "gui360":
                    assert gui360_ann_local is not None
                    _pack_gui360_tar_gz(
                        local_path,
                        gui360_ann_local,
                        processor,
                        writer,
                        stats,
                        args.max_images_per_source,
                        args.max_rows_per_source,
                    )
                elif src_kind == "uground":
                    _pack_uground_tar(
                        local_path,
                        processor,
                        writer,
                        stats,
                        args.max_images_per_source,
                        args.max_rows_per_source,
                        flush_images=args.shard_size_images,
                    )
            stats.shards_written = list(writer.shards_written)
            if stats.status == "pending":
                stats.status = "done"
        except Exception as exc:
            # Remove any finalized shards from the failed archive attempt so disk matches manifest.
            for sf in list(locals().get("writer").shards_written) if locals().get("writer") is not None else []:
                (out_dir / sf).unlink(missing_ok=True)
            stats.shards_written = []
            stats.status = "error"
            stats.notes.append(f"{type(exc).__name__}: {exc}")
            _log(f"ERROR packing {nm}: {type(exc).__name__}: {exc}")
        finally:
            stats.elapsed_s = time.perf_counter() - t0
            if downloaded_path is not None and not args.keep_raw and downloaded_path.exists():
                try:
                    downloaded_path.unlink()
                    _log(f"deleted raw archive {downloaded_path.name}")
                except OSError:
                    pass
            elif gd_client is None and not args.keep_raw and args.source_dir is None:
                pass
            manifest["archives"][nm] = stats.to_dict()
            _save_manifest_atomic(manifest_path, manifest)
            _log(
                f"PACK {stats.status.upper()} {nm}: kept_imgs={stats.images_kept} "
                f"kept_anns={stats.kept_annotations} (bbox={stats.kept_with_bbox}, pt={stats.kept_point_only}, "
                f"tiny={stats.kept_tiny}) leaks={stats.images_leak_blocked} dup={stats.dropped_duplicate} "
                f"shards={len(stats.shards_written)} dt={stats.elapsed_s:.1f}s rss={_peak_rss_mb():.0f}MiB"
            )

    if gui360_ann_downloaded and gui360_ann_local is not None and not args.keep_raw and gui360_ann_local.exists():
        try:
            gui360_ann_local.unlink()
        except OSError:
            pass

    _log(
        f"ALL DONE: kept_imgs={manifest['totals']['images_kept']} "
        f"kept_anns={manifest['totals']['kept_annotations']} "
        f"leaks={manifest['totals']['images_leak_blocked']} "
        f"shards={manifest['totals']['total_shards']} "
        f"peak_rss={manifest['peak_rss_mb']:.1f}MiB"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_packer(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
