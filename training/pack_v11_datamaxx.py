#!/usr/bin/env python3
"""Zero-leakage streaming ingest & WebDataset packer for Stage A v11 (`v11_datamaxx`).

Fixes all three v10 packing bugs verified against primary-source archives and v10_manifest.json:
  1. `os_atlas_desktop_windows.tar` (71.73 GB, 0 rows in v10 due to `skipped_disk_budget`):
     - v10 sorted small-to-large AND held the 79.56 GB `gui360_annotations_and_processed.tar`
       in `work_dir` for the entire run, filling disk to 128.74 GB before Windows ran.
     - v11 packs true desktop bbox sources FIRST (`showui`, `os_atlas_{linux,macos,windows}`,
       `aria_ui_desktop`, `gui360`) and point-only sources (`aguvis`, `uground`) LAST,
       downloads `gui360_annotations_and_processed.tar` on-demand ONLY for `gui360`,
       extracts/parses its clean train `screen_parsing` JSON, and deletes the 79.56 GB tar
       and any temp work subdirs immediately before streaming the next archive.
  2. `aria_ui_desktop.tar` (14.48 GB, 0 rows in v10):
     - v10 `parse_aria_ui_json` checked `img_filename`/`image`/`filename`, missing `"img_file"`
       which is the actual key in `desktop/aria_ui_desktop_fix_with_instructions.json` and
       `desktop/aria_ui_desktop_fix_batch_2_with_instructions.json`.
     - v11 checks `"img_file"` first while strictly skipping deprecated corrupted files and
       stripping all LLM fields (keeping only raw AT-SPI fields).
  3. `gui360_train_image.tar.gz` (26.40 GB + 79.56 GB ann tar, 0 rows in v10 despite
     17,088,972 parsed annotations):
     - v10 only matched exact relative path or plural `images/` prefix, whereas
       `training_data.json` uses `images/<exec_id>/action_stepN.png` and
       `gui360_train_image.tar.gz` uses `image/<app>/<mode>/<status>/<exec_id>/action_stepN.png`.
     - v11 indexes by unique 2-component tail key `<exec_id>/<basename>` in addition to
       normalized relative path, and skips `*_annotated.png` overlay screenshots.
  4. Point-only mix cap (`--max-point-only-frac 0.40`):
     - Caps point-only annotations (`aguvis` + `uground`) to `<= 40%` of total packed
       annotations so true desktop bboxes (`Windows+Linux+macOS+Aria-UI+GUI-360+ShowUI`)
       are `>= 60%`.
  5. Strict v2 4-hash leakage filter preserved (`ScreenSpot-v2`, `ScreenSpot-Pro`, `OSWorld-G`,
     `overlap_count == 0`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from pack_v10_datamaxx import (  # noqa: E402
    ARIA_UI_PAIR_MAP,
    DEFAULT_DHASH_THRESHOLD,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_AREA_FRAC,
    DEFAULT_MIN_SIDE_PX,
    DEFAULT_SHARD_SIZE_IMAGES,
    IMG_EXTS,
    _ARIA_UI_DEPRECATED_BASES,
    _ARIA_UI_DEPRECATED_LOW,
    _GUI360_BAD_SPLIT_TOKENS,
    FourHashLeakageGate,
    GDriveV3Client,
    PackProcessor,
    RawAnnotation,
    SourceStats,
    TarMemberRangeReader,
    WdsShardWriter,
    _build_zip_basename_map,
    _check_disk_budget,
    _load_manifest,
    _log,
    _pack_aguvis_tar,
    _pack_osatlas_tar,
    _pack_showui_tar,
    _pack_uground_tar,
    _peak_rss_mb,
    _resolve_zip_member,
    _safe_decode_pil,
    _save_manifest_atomic,
    _utc_now_iso,
    classify_archive,
    load_or_build_eval_gate,
    parse_gui360_entry,
    parse_osatlas_json,
)
from stage_a.data_types import HF_REPOS  # noqa: E402
from stage_a.leakage import assert_clean_dataset_split  # noqa: E402
from stage_a.normalizers import strip_aria_ui_llm_fields  # noqa: E402

# ---------------------------------------------------------------------------
# Priority ordering & mix constants
# ---------------------------------------------------------------------------

BBOX_SOURCES: frozenset[str] = frozenset(
    {
        "showui_desktop",
        "os_atlas_linux",
        "os_atlas_macos",
        "os_atlas_windows",
        "aria_ui_desktop",
        "gui360",
    }
)

POINT_ONLY_SOURCES: frozenset[str] = frozenset({"aguvis_desktop", "uground"})

# True desktop bbox sources ALWAYS pack before point-only sources so disk budget
# and point-only ratio cap can never starve Windows / Aria-UI / GUI-360.
V11_SOURCE_PRIORITY: dict[str, int] = {
    "showui_desktop": 0,
    "os_atlas_linux": 1,
    "os_atlas_macos": 2,
    "os_atlas_windows": 3,
    "aria_ui_desktop": 4,
    "gui360": 5,
    "aguvis_desktop": 10,
    "uground": 11,
}

DEFAULT_MAX_POINT_ONLY_FRAC = 0.40


# ---------------------------------------------------------------------------
# Fixed Aria-UI parser (`img_file` key + raw AT-SPI fields only)
# ---------------------------------------------------------------------------


def parse_aria_ui_json_v11(raw_data: Any) -> list[tuple[str, list[RawAnnotation]]]:
    """Parse clean Aria-UI fix JSON strictly keeping raw AT-SPI fields (LLM fields stripped).

    Fixes v10 bug where `"img_file"` (actual key in Aria-UI desktop fix JSONs) was ignored.
    """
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
            if not isinstance(entry, dict):
                continue
            fn = str(
                entry.get("img_file")
                or entry.get("img_filename")
                or entry.get("image")
                or entry.get("filename")
                or ""
            ).strip()
            _convert_entry(fn, entry.get("elements") or [])
    elif isinstance(raw_data, dict):
        for fn, val in raw_data.items():
            if isinstance(val, dict):
                _convert_entry(str(fn), val.get("elements") or [])
            elif isinstance(val, list):
                _convert_entry(str(fn), val)
    return entries


def _pack_aria_ui_tar_v11(
    tar_path: Path,
    processor: PackProcessor,
    writer: WdsShardWriter,
    stats: SourceStats,
    max_images: int | None,
    max_rows: int | None,
) -> None:
    with TarMemberRangeReader(tar_path) as tr:
        names = tr.list_names()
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
            entries = parse_aria_ui_json_v11(raw_json)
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


# ---------------------------------------------------------------------------
# Fixed GUI-360 key matching (`image/<app>/<mode>/<status>/<exec_id>/<file>`
# vs `images/<exec_id>/<file>`) + skip `*_annotated.png`
# ---------------------------------------------------------------------------


def _normalize_gui360_key_v11(path_str: str) -> str:
    p = str(path_str or "").strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    p = p.lstrip("/")
    while p.startswith("images/images/"):
        p = p[len("images/") :]
    while p.startswith("image/image/"):
        p = p[len("image/") :]
    return p


def _gui360_tail2_key(path_str: str) -> str:
    """Return `<parent_dir>/<basename>` (e.g. `excel_1_105/action_step1.png`) for robust join."""
    p = _normalize_gui360_key_v11(path_str)
    parts = [seg for seg in p.split("/") if seg]
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}"
    return parts[-1] if parts else ""


def _is_gui360_annotated_overlay(path_str: str) -> bool:
    stem = Path(path_str).stem.lower()
    return stem.endswith("_annotated") or stem.endswith("-annotated")


def _load_gui360_annotations_v11(
    ann_path: Path,
    stats: SourceStats,
) -> tuple[dict[str, list[RawAnnotation]], dict[str, list[str]], dict[str, list[str]]]:
    """Load clean deterministic train UIA screen_parsing annotations with rel + tail2 + basename indexes."""
    by_rel: dict[str, list[RawAnnotation]] = {}
    by_tail2: dict[str, list[str]] = {}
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
            rk = _normalize_gui360_key_v11(fn)
            if rk in by_rel:
                by_rel[rk].extend(anns)
            else:
                by_rel[rk] = list(anns)
                t2 = _gui360_tail2_key(rk)
                if t2:
                    by_tail2.setdefault(t2, []).append(rk)
                by_base.setdefault(Path(rk).name, []).append(rk)
            added += len(anns)
        return added

    if ann_path.suffix.lower() == ".json":
        assert_clean_dataset_split(HF_REPOS["gui360"], ann_path.resolve().as_posix())
        _ingest_json_obj(json.loads(ann_path.read_text(encoding="utf-8")))
    elif tarfile.is_tarfile(ann_path):
        parse_failed = 0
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
                except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
                    parse_failed += 1
                    stats.notes.append(f"ann_member_parse_failed={m.name}:{type(exc).__name__}")
                    continue
                n = _ingest_json_obj(obj)
                if n > 0:
                    stats.notes.append(f"ann_member={m.name}:{n}")
        if parse_failed > 0:
            stats.status = "partial_parse_error"
            stats.notes.append(f"annotations_parse_failed={parse_failed}")
    else:
        raise ValueError(f"unsupported GUI-360 annotations file: {ann_path}")
    return by_rel, by_tail2, by_base


def resolve_gui360_anns_for_member(
    member_name: str,
    by_rel: dict[str, list[RawAnnotation]],
    by_tail2: dict[str, list[str]],
    by_base: dict[str, list[str]],
) -> list[RawAnnotation] | None:
    """Resolve GUI-360 annotations for a tar image member using rel, prefix-stripped, tail2, and unique basename."""
    rk = _normalize_gui360_key_v11(member_name)
    if _is_gui360_annotated_overlay(rk):
        return None
    anns = by_rel.get(rk)
    if anns is not None:
        return anns
    for pref in ("images/", "image/", "train/image/", "train/images/"):
        if rk.startswith(pref):
            stripped = rk[len(pref) :]
            anns = by_rel.get(stripped) or by_rel.get(f"images/{stripped}") or by_rel.get(f"image/{stripped}")
            if anns is not None:
                return anns
    if not rk.startswith("images/"):
        anns = by_rel.get(f"images/{rk}")
        if anns is not None:
            return anns
    t2 = _gui360_tail2_key(rk)
    if t2:
        t2_cands = by_tail2.get(t2, [])
        if len(t2_cands) == 1:
            cand = t2_cands[0]
            _wrap = {"image", "images", "train", "processed_data", "screen_parsing_train_resize"}
            rk_app = [p for p in rk.split("/")[:-2] if p and p not in _wrap]
            cand_app = [p for p in cand.split("/")[:-2] if p and p not in _wrap]
            if rk_app and cand_app and rk_app[0] != cand_app[0]:
                # Fail closed: unique tail-2 match belongs to a different app directory.
                return None
            return by_rel[cand]
        if len(t2_cands) > 1:
            exact_suffix = [c for c in t2_cands if rk.endswith(c) or c.endswith(rk)]
            if len(exact_suffix) == 1:
                return by_rel[exact_suffix[0]]
            # Fail closed on ambiguous cross-app tail-2 collisions (never guess t2_cands[0])
            return None
    # Fail closed: never fall back to basename-only matching across different parent directories.
    return None


def _pack_gui360_tar_gz_v11(
    image_tar_path: Path,
    by_rel: dict[str, list[RawAnnotation]],
    by_tail2: dict[str, list[str]],
    by_base: dict[str, list[str]],
    processor: PackProcessor,
    writer: WdsShardWriter,
    stats: SourceStats,
    max_images: int | None,
    max_rows: int | None,
) -> None:
    if "test" in image_tar_path.name.lower():
        raise ValueError(f"POLICY VIOLATION: refusing to pack GUI-360 test archive {image_tar_path.name!r}")
    if not by_rel:
        stats.status = "no_clean_annotations"
        stats.notes.append("no clean train UIA screen_parsing annotations matched allowlist")
        return

    mode = "r|gz" if image_tar_path.name.lower().endswith((".tar.gz", ".tgz")) else "r|"
    image_members_seen = 0
    unresolved_members = 0
    with tarfile.open(image_tar_path, mode) as tf:
        for member in tf:
            if (max_images is not None and stats.images_kept >= max_images) or (
                max_rows is not None and stats.kept_annotations >= max_rows
            ):
                break
            if not member.isfile():
                continue
            rk = _normalize_gui360_key_v11(member.name)
            ext = Path(rk).suffix.lower()
            if ext not in IMG_EXTS:
                continue
            image_members_seen += 1
            anns = resolve_gui360_anns_for_member(rk, by_rel, by_tail2, by_base)
            if not anns:
                unresolved_members += 1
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
    if unresolved_members > 0:
        stats.notes.append(f"unresolved_members={unresolved_members}")
    if image_members_seen > 0 and stats.images_seen == 0 and stats.images_kept == 0 and stats.status == "pending":
        stats.status = "no_matches"
        stats.notes.append("zero GUI-360 image members resolved to annotations")


# ---------------------------------------------------------------------------
# Work-dir cleanup & point-only mix cap helpers
# ---------------------------------------------------------------------------


def _cleanup_work_dir(work_dir: Path, keep_names: set[str] | None = None) -> int:
    """Remove all files and extracted temp directories inside work_dir (except keep_names)."""
    if not work_dir.is_dir():
        return 0
    keep = keep_names or set()
    removed = 0
    for child in list(work_dir.iterdir()):
        if child.name in keep:
            continue
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink(missing_ok=True)
            if not child.exists():
                removed += 1
        except OSError as exc:
            _log(f"[v11] WARN cleanup failed for {child}: {exc}")
    return removed


def compute_point_only_ann_budget(kept_bbox_anns: int, max_point_only_frac: float) -> int | None:
    """Compute max allowed point-only annotations so point_only / total <= max_point_only_frac.

    Returns None when cap is disabled (`max_point_only_frac >= 1.0`).
    Returns 0 when `max_point_only_frac <= 0.0` or `kept_bbox_anns == 0`.
    """
    frac = float(max_point_only_frac)
    if frac >= 1.0:
        return None
    if frac <= 0.0 or kept_bbox_anns <= 0:
        return 0
    return int(math.floor(float(kept_bbox_anns) * (frac / (1.0 - frac))))


def sort_archives_v11(
    archive_names: Sequence[str],
    size_lookup: dict[str, int],
) -> list[str]:
    """Order archives so true desktop bbox sources pack FIRST (Windows/Aria-UI/GUI-360 before point-only)."""

    def _key(nm: str) -> tuple[int, int, str]:
        kind = classify_archive(nm) or ""
        prio = V11_SOURCE_PRIORITY.get(kind, 99)
        return (prio, int(size_lookup.get(nm, 0)), nm)

    return sorted(archive_names, key=_key)


# ---------------------------------------------------------------------------
# CLI & main orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-leakage v11_datamaxx streaming ingest & WebDataset packer (bbox-first + <=40% point-only cap)."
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
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/v11_pack_work"), help="Temp dir for one-archive-at-a-time streaming.")
    ap.add_argument("--out-wds-dir", type=Path, required=True, help="Output WebDataset .tar shard directory.")
    ap.add_argument("--eval-hash-index", type=Path, default=None, help="Path to ZeroLeakageIndex JSON.")
    ap.add_argument("--eval-image-dirs", nargs="*", default=[], help="Local eval image dirs for 4-hash index build.")
    ap.add_argument("--build-eval-index-from-hf", action="store_true", default=False)
    ap.add_argument("--build-eval-index-out", type=Path, default=None)
    ap.add_argument("--allow-empty-eval-index", action="store_true", default=False)
    ap.add_argument("--dhash-threshold", type=int, default=DEFAULT_DHASH_THRESHOLD)
    ap.add_argument("--min-side-px", type=float, default=DEFAULT_MIN_SIDE_PX)
    ap.add_argument("--max-area-frac", type=float, default=DEFAULT_MAX_AREA_FRAC)
    ap.add_argument("--min-crop-rgb-std", type=float, default=0.0)
    ap.add_argument("--max-gb-disk", type=float, default=180.0, help="Hard disk usage cap in GB across out+work dirs.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shard-size-images", type=int, default=DEFAULT_SHARD_SIZE_IMAGES)
    ap.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY)
    ap.add_argument("--max-images-per-source", type=int, default=None)
    ap.add_argument("--max-rows-per-source", type=int, default=None)
    ap.add_argument(
        "--max-point-only-frac",
        type=float,
        default=DEFAULT_MAX_POINT_ONLY_FRAC,
        help="Cap point-only (aguvis+uground) annotations to <= this fraction of total (default 0.40 -> >=60%% true desktop bboxes).",
    )
    ap.add_argument("--sources", type=str, default=None, help="Optional comma-separated source filter.")
    ap.add_argument("--gui360-annotations", type=Path, default=None, help="Optional local GUI-360 annotations tar or json.")
    ap.add_argument("--resume", action="store_true", default=False)
    ap.add_argument("--keep-raw", action="store_true", default=False)
    ap.add_argument("--no-verify-md5", action="store_true", default=False)
    return ap


def run_packer_v11(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_wds_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "v11_manifest.json"
    manifest = _load_manifest(manifest_path)
    manifest["schema"] = "v11_datamaxx_manifest_v1"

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
    size_lookup: dict[str, int] = {}

    if args.gdrive_folder:
        gd_client = GDriveV3Client(conf_path=args.gdrive_conf, token_file=args.gdrive_token_file)
        folder_id = gd_client.resolve_folder_id(args.gdrive_folder)
        for f in gd_client.list_files(folder_id):
            nm = str(f.get("name") or "")
            if nm:
                remote_files[nm] = f
                size_lookup[nm] = int(f.get("size") or 0)
        archive_names = sort_archives_v11(list(remote_files.keys()), size_lookup)
        _log(f"[v11] Drive folder {args.gdrive_folder}: {len(archive_names)} files (bbox-first order)")
    else:
        src_dir = Path(args.source_dir)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"--source-dir not found: {src_dir}")
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                local_files[p.name] = p
                size_lookup[p.name] = int(p.stat().st_size)
        archive_names = sort_archives_v11(list(local_files.keys()), size_lookup)
        _log(f"[v11] Local source dir {src_dir}: {len(archive_names)} files (bbox-first order)")

    gui360_ann_override: Path | None = Path(args.gui360_annotations) if args.gui360_annotations else None

    for nm in archive_names:
        src_kind = classify_archive(nm)
        if src_kind is None or src_kind == "gui360_annotations":
            continue
        if src_kind == "gui360_test_forbidden":
            st = SourceStats(source="gui360", archive=nm, status="skipped_policy_test_split")
            st.notes.append("GUI-360 test archive strictly excluded by zero-leakage policy")
            manifest["archives"][nm] = st.to_dict()
            _save_manifest_atomic(manifest_path, manifest)
            _log(f"[v11] SKIP policy-blocked archive: {nm}")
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
                _log(f"[v11] RESUME skip already-packed archive: {nm}")
                continue
            _log(f"[v11] RESUME re-packing {nm}: missing shards on disk")

        # Enforce point-only mix cap (<= max_point_only_frac) dynamically after bbox sources finish.
        eff_max_rows = args.max_rows_per_source
        if src_kind in POINT_ONLY_SOURCES:
            cur_totals = manifest.get("totals") or {}
            # Compute true desktop bbox base exclusively from non-point-only sources so bbox rows
            # emitted by point-only sources (e.g. aguvis) never inflate the budget base for later sources.
            kept_bbox = sum(
                int(a.get("kept_with_bbox") or 0)
                for a in (manifest.get("archives") or {}).values()
                if isinstance(a, dict) and str(a.get("source") or "") not in POINT_ONLY_SOURCES
            )
            kept_pt = int(cur_totals.get("kept_point_only") or 0)
            pt_budget = compute_point_only_ann_budget(kept_bbox, float(args.max_point_only_frac))
            if pt_budget is not None:
                rem_pt = max(0, pt_budget - kept_pt)
                if rem_pt <= 0:
                    st = SourceStats(source=src_kind, archive=nm, status="skipped_point_only_cap")
                    st.notes.append(
                        f"point-only cap reached: kept_point_only={kept_pt} >= budget={pt_budget} "
                        f"(kept_bbox={kept_bbox}, max_point_only_frac={args.max_point_only_frac:.2f})"
                    )
                    manifest["archives"][nm] = st.to_dict()
                    _save_manifest_atomic(manifest_path, manifest)
                    _log(f"[v11] SKIP {nm}: {st.notes[-1]}")
                    continue
                eff_max_rows = rem_pt if eff_max_rows is None else min(int(eff_max_rows), rem_pt)

        # Ensure work_dir is clean before downloading/streaming the next archive.
        if not args.keep_raw:
            _cleanup_work_dir(work_dir)

        t0 = time.perf_counter()
        stats = SourceStats(source=src_kind, archive=nm)
        downloaded_path: Path | None = None

        try:
            # On-demand GUI-360 annotations load + immediate deletion of 79.56 GB tar BEFORE downloading images!
            gui360_indexes: tuple[dict[str, list[RawAnnotation]], dict[str, list[str]], dict[str, list[str]]] | None = None
            if src_kind == "gui360":
                ann_local: Path | None = gui360_ann_override
                ann_downloaded = False
                if ann_local is None and "gui360_annotations_and_processed.tar" in local_files:
                    ann_local = local_files["gui360_annotations_and_processed.tar"]
                elif ann_local is None and gd_client is not None and "gui360_annotations_and_processed.tar" in remote_files:
                    fmeta_ann = remote_files["gui360_annotations_and_processed.tar"]
                    ok_a, reason_a = _check_disk_budget(out_dir, work_dir, int(fmeta_ann.get("size") or 0), args.max_gb_disk)
                    if not ok_a:
                        stats.status = "skipped_disk_budget"
                        stats.notes.append(f"gui360_annotations: {reason_a}")
                        manifest["archives"][nm] = stats.to_dict()
                        _save_manifest_atomic(manifest_path, manifest)
                        _log(f"[v11] SKIP {nm}: {stats.notes[-1]}")
                        continue
                    ann_local = gd_client.download_file_stream(
                        fmeta_ann,
                        work_dir / "gui360_annotations_and_processed.tar",
                        verify_md5=not args.no_verify_md5,
                    )
                    ann_downloaded = True
                if ann_local is None or not ann_local.is_file():
                    stats.status = "awaiting_annotations"
                    stats.notes.append("gui360_annotations_and_processed.tar (or --gui360-annotations) not present")
                    manifest["archives"][nm] = stats.to_dict()
                    _save_manifest_atomic(manifest_path, manifest)
                    _log(f"[v11] SKIP {nm}: awaiting gui360 annotations")
                    continue
                try:
                    gui360_indexes = _load_gui360_annotations_v11(ann_local, stats)
                finally:
                    # Free the 79.56 GB annotations tar immediately before downloading the 26.40 GB image tar.gz!
                    if ann_downloaded and not args.keep_raw and ann_local.exists():
                        ann_local.unlink(missing_ok=True)
                        _log(f"[v11] deleted raw archive {ann_local.name} immediately after annotation parse")

            if gd_client is not None:
                fmeta = remote_files[nm]
                fsize = int(fmeta.get("size") or 0)
                ok, reason = _check_disk_budget(out_dir, work_dir, fsize, args.max_gb_disk)
                if not ok:
                    stats.status = "skipped_disk_budget"
                    stats.notes.append(reason)
                    manifest["archives"][nm] = stats.to_dict()
                    _save_manifest_atomic(manifest_path, manifest)
                    _log(f"[v11] SKIP {nm}: {reason}")
                    continue
                local_path = gd_client.download_file_stream(
                    fmeta,
                    work_dir / nm,
                    verify_md5=not args.no_verify_md5,
                )
                downloaded_path = local_path
            else:
                ok_loc, reason_loc = _check_disk_budget(out_dir, work_dir, 0, args.max_gb_disk)
                if not ok_loc:
                    stats.status = "skipped_disk_budget"
                    stats.notes.append(reason_loc)
                    manifest["archives"][nm] = stats.to_dict()
                    _save_manifest_atomic(manifest_path, manifest)
                    _log(f"[v11] SKIP {nm}: {reason_loc}")
                    continue
                local_path = local_files[nm]

            _log(f"[v11] PACK start {nm} -> source={src_kind} (rss={_peak_rss_mb():.0f} MiB)")
            shard_prefix = Path(nm).stem
            if shard_prefix.endswith(".tar"):
                shard_prefix = shard_prefix[:-4]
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
                        local_path, processor, writer, stats,
                        args.max_images_per_source, eff_max_rows,
                        flush_images=args.shard_size_images,
                    )
                elif src_kind in ("os_atlas_linux", "os_atlas_macos", "os_atlas_windows"):
                    domain = src_kind.split("_")[-1]
                    _pack_osatlas_tar(
                        local_path, domain, processor, writer, stats,
                        args.max_images_per_source, eff_max_rows,
                    )
                elif src_kind == "aria_ui_desktop":
                    _pack_aria_ui_tar_v11(
                        local_path, processor, writer, stats,
                        args.max_images_per_source, eff_max_rows,
                    )
                elif src_kind == "aguvis_desktop":
                    _pack_aguvis_tar(
                        local_path, processor, writer, stats,
                        args.max_images_per_source, eff_max_rows,
                    )
                elif src_kind == "gui360":
                    assert gui360_indexes is not None
                    by_rel, by_tail2, by_base = gui360_indexes
                    _pack_gui360_tar_gz_v11(
                        local_path, by_rel, by_tail2, by_base,
                        processor, writer, stats,
                        args.max_images_per_source, eff_max_rows,
                    )
                elif src_kind == "uground":
                    _pack_uground_tar(
                        local_path, processor, writer, stats,
                        args.max_images_per_source, eff_max_rows,
                        flush_images=args.shard_size_images,
                    )
            stats.shards_written = list(writer.shards_written)
            if stats.status == "pending":
                stats.status = "done"
        except Exception as exc:
            for sf in list(locals().get("writer").shards_written) if locals().get("writer") is not None else []:
                (out_dir / sf).unlink(missing_ok=True)
            stats.shards_written = []
            stats.status = "error"
            stats.notes.append(f"{type(exc).__name__}: {exc}")
            _log(f"[v11] ERROR packing {nm}: {type(exc).__name__}: {exc}")
        finally:
            stats.elapsed_s = time.perf_counter() - t0
            if downloaded_path is not None and not args.keep_raw and downloaded_path.exists():
                try:
                    downloaded_path.unlink()
                    _log(f"[v11] deleted raw archive {downloaded_path.name}")
                except OSError:
                    pass
            if not args.keep_raw:
                _cleanup_work_dir(work_dir)
            manifest["archives"][nm] = stats.to_dict()
            _save_manifest_atomic(manifest_path, manifest)
            _log(
                f"[v11] PACK {stats.status.upper()} {nm}: kept_imgs={stats.images_kept} "
                f"kept_anns={stats.kept_annotations} (bbox={stats.kept_with_bbox}, pt={stats.kept_point_only}, "
                f"tiny={stats.kept_tiny}) leaks={stats.images_leak_blocked} dup={stats.dropped_duplicate} "
                f"shards={len(stats.shards_written)} dt={stats.elapsed_s:.1f}s rss={_peak_rss_mb():.0f}MiB"
            )

    tot = manifest.get("totals") or {}
    tot_anns = max(1, int(tot.get("kept_annotations") or 0))
    bbox_anns = int(tot.get("kept_with_bbox") or 0)
    pt_anns = int(tot.get("kept_point_only") or 0)
    v2_full = int(eval_meta.get("full_tuple_count") or 0)
    v2_quad = int(eval_meta.get("quad_tuple_count") or eval_meta.get("quadrant_tuple_count") or 0)
    v2_active = (v2_full > 0) and (v2_quad > 0)
    overlap_count: int | None = 0 if v2_active else None
    manifest["mix_summary"] = {
        "kept_annotations": int(tot.get("kept_annotations") or 0),
        "kept_with_bbox": bbox_anns,
        "kept_point_only": pt_anns,
        "bbox_frac": round(bbox_anns / tot_anns, 6) if tot.get("kept_annotations") else 0.0,
        "point_only_frac": round(pt_anns / tot_anns, 6) if tot.get("kept_annotations") else 0.0,
        "max_point_only_frac_cap": float(args.max_point_only_frac),
        "images_leak_blocked": int(tot.get("images_leak_blocked") or 0),
        "overlap_count": overlap_count,
        "eval_gate_version": "v2_4hash" if v2_active else "v1_unverified",
    }
    _save_manifest_atomic(manifest_path, manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    manifest = run_packer_v11(args)
    has_error = any(
        isinstance(v, dict) and v.get("status") == "error"
        for v in (manifest.get("archives") or {}).values()
    )
    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
