"""Stage A data ingestion, HF cache manifest/sync, and lossless eval pool builder."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image

from stage_a.data_types import (
    ARIA_UI_CLEAN_FIX_JSONS,
    ARIA_UI_CLEAN_FIX_ZIPS,
    ARIA_UI_DEPRECATED_FILES,
    DATA_PRESETS,
    HF_REPOS,
    JEDI_CLEAN_RULE_BASED_SPLITS,
    LFM3_MERGE_SIZE,
    LFM3_PATCH_DIM,
    STAGE1_PRESET_NAMES,
    NormalizedGroundingSample,
    _is_blocked_source_tag,
)
from stage_a.geometry import (
    get_stage_a_v2_geometry,
    is_stage1_preset,
    letterbox_image,
)
from stage_a.leakage import (
    LeakageGuardReport,
    ZeroLeakageIndex,
    assert_clean_dataset_split,
    assert_zero_leakage,
    compute_image_sha256,
)
from stage_a.normalizers import (
    infer_osatlas_desktop_domain,
    normalize_aguvis_omniact_row,
    normalize_aguvis_omniact_rows,
    normalize_aria_ui_desktop_element,
    normalize_gui360_uia_element,
    normalize_mind2web_row,
    normalize_omniact_train_entry,
    normalize_osatlas_element,
    normalize_screenspot_pro_row,
    normalize_screenspot_v2_row,
    normalize_showui_desktop_row,
    normalize_uground_row,
    normalize_waveui_row,
    strip_aria_ui_llm_fields,
    _bbox_crop_rgb_std,
)
from stage_a.encoding import (
    build_static_lfm3_input_ids,
    lfm3_patchify_tensor,
)
from stage_a.wds_and_zip import (
    VirtualConcatZipReader,
    download_gui_actor_uground_bbox_json,
    iter_clean_jedi_rule_based_samples,
    iter_extra_wds_shard_samples,
)
from stage_a.prefetch import (
    MultiQueryPack,
    encode_image_to_jpeg_bytes,
    group_annotations_into_multiquery_packs,
    repack_packs_spatially,
)
from v12.data_filter import DataFilterConfig, filter_grounding_samples

DEFAULT_HF_CACHE_REPO = "hisamiii/executioner-stagea-v2"
DEFAULT_HF_CACHE_SUBDIR = "cache"
HF_CACHE_MANIFEST_NAME = "manifest.json"
HF_CACHE_MAX_TOTAL_GIB = 90.0
_OSATLAS_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

def _leakage_index_signature(leakage_idx: ZeroLeakageIndex) -> dict[str, Any]:
    """Full content-digest signature covering v1+v2 hashes, quadrant hashes, filenames, urls, and thresholds."""
    h = hashlib.sha256()
    h.update(f"ver={int(getattr(leakage_idx, 'version', 1))}\n".encode("utf-8"))
    h.update(f"thr={int(getattr(leakage_idx, 'dhash_threshold', 0))}\n".encode("utf-8"))
    h.update(f"vthr={int(getattr(leakage_idx, 'vdhash_threshold', -1))}\n".encode("utf-8"))
    h.update(f"pthr={int(getattr(leakage_idx, 'phash_threshold', -1))}\n".encode("utf-8"))
    h.update(f"athr={int(getattr(leakage_idx, 'ahash_threshold', -1))}\n".encode("utf-8"))
    for s in sorted(leakage_idx.sha256_set):
        h.update(f"sha:{s}\n".encode("utf-8"))
    for d in sorted(int(x) for x in leakage_idx.dhashes):
        h.update(f"dh:{d}\n".encode("utf-8"))
    for d in sorted(int(x) for x in getattr(leakage_idx, "vdhashes", ())):
        h.update(f"vdh:{d}\n".encode("utf-8"))
    for d in sorted(int(x) for x in getattr(leakage_idx, "phashes", ())):
        h.update(f"ph:{d}\n".encode("utf-8"))
    for d in sorted(int(x) for x in getattr(leakage_idx, "ahashes", ())):
        h.update(f"ah:{d}\n".encode("utf-8"))
    for d in sorted(int(x) for x in getattr(leakage_idx, "quadrant_dhashes", ())):
        h.update(f"qdh:{d}\n".encode("utf-8"))
    for d in sorted(int(x) for x in getattr(leakage_idx, "quadrant_vdhashes", ())):
        h.update(f"qvdh:{d}\n".encode("utf-8"))
    for d in sorted(int(x) for x in getattr(leakage_idx, "quadrant_phashes", ())):
        h.update(f"qph:{d}\n".encode("utf-8"))
    for d in sorted(int(x) for x in getattr(leakage_idx, "quadrant_ahashes", ())):
        h.update(f"qah:{d}\n".encode("utf-8"))
    for ft in sorted(tuple(int(v) for v in t) for t in getattr(leakage_idx, "full_tuples", ())):
        h.update(f"ft:{ft}\n".encode("utf-8"))
    for qt in sorted(tuple(int(v) for v in t) for t in getattr(leakage_idx, "quad_tuples", ())):
        h.update(f"qt:{qt}\n".encode("utf-8"))
    for fn in sorted(leakage_idx.filenames):
        h.update(f"fn:{fn}\n".encode("utf-8"))
    for pfn in sorted(getattr(leakage_idx, "parent_filenames", ())):
        h.update(f"pfn:{pfn}\n".encode("utf-8"))
    for u in sorted(getattr(leakage_idx, "urls", ())):
        h.update(f"url:{u}\n".encode("utf-8"))
    return {
        "digest_sha256": h.hexdigest(),
        "version": int(getattr(leakage_idx, "version", 1)),
        "dhash_threshold": int(getattr(leakage_idx, "dhash_threshold", 0)),
        "sha256_count": len(leakage_idx.sha256_set),
        "dhash_count": len(leakage_idx.dhashes),
        "vdhash_count": len(getattr(leakage_idx, "vdhashes", ())),
        "phash_count": len(getattr(leakage_idx, "phashes", ())),
        "ahash_count": len(getattr(leakage_idx, "ahashes", ())),
        "quadrant_dhash_count": len(getattr(leakage_idx, "quadrant_dhashes", ())),
        "filename_count": len(leakage_idx.filenames),
        "parent_filename_count": len(getattr(leakage_idx, "parent_filenames", ())),
        "url_count": len(getattr(leakage_idx, "urls", ())),
    }

def compute_file_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute streaming SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_cache_manifest(
    ram_cache_path: Path,
    eval_cache_path: Path | None,
    leakage_sig: dict[str, Any],
    pack_k: int,
    cache_target_rows: int,
    include_eval_cache: bool = True,
) -> dict[str, Any]:
    """Build content-hashed manifest for HF cache persistence (ram + optional eval cache)."""
    files: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    entries: list[tuple[str, Path]] = [("ram_cache", ram_cache_path)]
    if include_eval_cache:
        if eval_cache_path is None:
            raise ValueError("eval_cache_path is required when include_eval_cache=True")
        entries.append(("eval_cache", eval_cache_path))
    for key, p in entries:
        if not p.is_file():
            raise FileNotFoundError(f"cannot build HF cache manifest; missing {key}: {p}")
        sz = int(p.stat().st_size)
        if sz <= 0:
            raise ValueError(f"cannot build HF cache manifest; empty {key}: {p}")
        files[key] = {
            "filename": p.name,
            "sha256": compute_file_sha256(p),
            "size_bytes": sz,
        }
        total_bytes += sz
    return {
        "schema_version": 1,
        "train_cache_only": not include_eval_cache,
        "leakage_index_sig": dict(leakage_sig),
        "pack_k": int(pack_k),
        "cache_target_rows": int(cache_target_rows),
        "files": files,
        "total_bytes": total_bytes,
    }


def verify_cache_manifest(
    manifest: dict[str, Any],
    expected_leakage_sig: dict[str, Any],
    expected_pack_k: int,
    file_paths: dict[str, Path] | None = None,
) -> tuple[bool, str]:
    """Strictly verify HF cache manifest metadata and optional local file hashes.

    Rejects stale leakage signatures, mismatched pack_k, missing entries, size mismatches,
    or SHA-256 corruption. Supports both full (ram+eval) and train_cache_only manifests.
    """
    if not isinstance(manifest, dict):
        return False, "manifest is not a JSON object"
    if manifest.get("schema_version") != 1:
        return False, f"unsupported schema_version={manifest.get('schema_version')!r}"
    if manifest.get("leakage_index_sig") != expected_leakage_sig:
        return False, "leakage_index_sig mismatch (stale or leaked cache)"
    if int(manifest.get("pack_k", -1)) != int(expected_pack_k):
        return False, f"pack_k mismatch (manifest={manifest.get('pack_k')!r} vs expected={expected_pack_k!r})"
    files = manifest.get("files")
    if not isinstance(files, dict):
        return False, "manifest missing files dict"
    required_keys = ("ram_cache",) if bool(manifest.get("train_cache_only", False)) else ("ram_cache", "eval_cache")
    for key in required_keys:
        meta = files.get(key)
        if not isinstance(meta, dict):
            return False, f"manifest missing entry {key!r}"
        sha = str(meta.get("sha256", "")).lower()
        sz = int(meta.get("size_bytes", 0) or 0)
        fname = str(meta.get("filename", "")).strip()
        if not fname or "/" in fname or "\\" in fname or fname in (".", ".."):
            return False, f"manifest invalid filename for {key!r}: {fname!r}"
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            return False, f"manifest invalid sha256 for {key!r}: {sha!r}"
        if sz <= 0:
            return False, f"manifest invalid size_bytes for {key!r}: {sz}"
        if file_paths is not None:
            p = file_paths.get(key)
            if p is None or not p.is_file():
                return False, f"missing downloaded file for {key!r}"
            actual_sz = int(p.stat().st_size)
            if actual_sz != sz:
                return False, f"size mismatch for {key!r}: actual={actual_sz} expected={sz}"
            actual_sha = compute_file_sha256(p)
            if actual_sha != sha:
                return False, f"sha256 mismatch for {key!r}: actual={actual_sha[:12]} expected={sha[:12]}"
    return True, "ok"


def _hf_join(subdir: str, filename: str) -> str:
    clean = subdir.strip().strip("/")
    return f"{clean}/{filename}" if clean else filename


def maybe_download_hf_cache(
    repo_id: str,
    subdir: str,
    repo_type: str,
    ram_cache_path: Path,
    eval_cache_path: Path,
    expected_leakage_sig: dict[str, Any],
    expected_pack_k: int,
    download_fn: Any | None = None,
) -> dict[str, Any]:
    """Download and sha256-verify Stage A v2 caches from HF if matching manifest exists."""
    t0 = time.perf_counter()
    if download_fn is None:
        from huggingface_hub import hf_hub_download  # type: ignore

        def _dl(rel_path: str) -> Path:
            return Path(hf_hub_download(repo_id=repo_id, filename=rel_path, repo_type=repo_type))

        dl = _dl
    else:
        dl = download_fn

    manifest_rel = _hf_join(subdir, HF_CACHE_MANIFEST_NAME)
    try:
        manifest_file = Path(dl(manifest_rel))
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"status": "miss", "repo_id": repo_id, "subdir": subdir, "reason": f"manifest unavailable: {exc}"}

    ok, reason = verify_cache_manifest(manifest, expected_leakage_sig=expected_leakage_sig, expected_pack_k=expected_pack_k)
    if not ok:
        return {"status": "rejected", "repo_id": repo_id, "subdir": subdir, "reason": reason}

    targets: dict[str, Path] = {"ram_cache": ram_cache_path}
    if not bool(manifest.get("train_cache_only", False)):
        targets["eval_cache"] = eval_cache_path
    staged: dict[str, Path] = {}
    try:
        for key, dst in targets.items():
            meta = manifest["files"][key]
            rel_path = _hf_join(subdir, meta["filename"])
            src = Path(dl(rel_path))
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = dst.with_name(f".{dst.name}.hf_tmp")
            shutil.copy2(src, tmp_dst)
            staged[key] = tmp_dst

        ok_files, file_reason = verify_cache_manifest(
            manifest,
            expected_leakage_sig=expected_leakage_sig,
            expected_pack_k=expected_pack_k,
            file_paths=staged,
        )
        if not ok_files:
            for tp in staged.values():
                tp.unlink(missing_ok=True)
            return {"status": "rejected", "repo_id": repo_id, "subdir": subdir, "reason": file_reason}

        for key, dst in targets.items():
            os.replace(staged[key], dst)
    except Exception as exc:
        for tp in staged.values():
            tp.unlink(missing_ok=True)
        return {"status": "miss", "repo_id": repo_id, "subdir": subdir, "reason": f"download failed: {exc}"}

    dt = time.perf_counter() - t0
    total_bytes = int(manifest.get("total_bytes", 0))
    return {
        "status": "hit",
        "repo_id": repo_id,
        "subdir": subdir,
        "total_gib": round(total_bytes / (1024.0 ** 3), 3),
        "elapsed_s": round(dt, 2),
        "manifest": manifest,
    }


def format_local_backup_tarball_notice(out_dir: Path, error: str) -> str:
    """Return an explicit local backup fallback notice if an HF upload fails."""
    tar_path = out_dir.parent / f"{out_dir.name}_backup.tar.gz"
    return (
        f"[hf-backup-notice] HF upload FAILED ({error}). "
        f"Preserve artifacts locally before terminating runtime:\n"
        f"  tar -czf {tar_path} -C {out_dir.parent} {out_dir.name}\n"
        f"  ls -lh {tar_path}"
    )


def preflight_hf_write_quota_check(
    repo_id: str,
    repo_type: str = "model",
    private: bool = True,
    max_total_gib: float = HF_CACHE_MAX_TOTAL_GIB,
    expected_upload_bytes: int = 0,
    smoke_upload: bool = True,
    hf_api: Any | None = None,
) -> dict[str, Any]:
    """Run a pre-training HF auth, quota, and write smoke check BEFORE burning TPU minutes."""
    if hf_api is None:
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi()
    else:
        api = hf_api

    who = api.whoami() if hasattr(api, "whoami") else {}
    existing_bytes = 0
    if hasattr(api, "repo_info"):
        try:
            info = api.repo_info(repo_id=repo_id, repo_type=repo_type, files_metadata=True)
            for sib in getattr(info, "siblings", None) or ():
                existing_bytes += int(getattr(sib, "size", 0) or 0)
        except Exception:
            existing_bytes = 0

    max_bytes = int(float(max_total_gib) * (1024 ** 3))
    projected = existing_bytes + max(0, int(expected_upload_bytes))
    if projected > max_bytes:
        raise RuntimeError(
            f"HF preflight quota check failed for {repo_id}: projected {projected / (1024**3):.2f} GiB "
            f"> cap {max_total_gib:.1f} GiB (existing={existing_bytes / (1024**3):.2f} GiB)"
        )

    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=bool(private), exist_ok=True)
    smoke_ok = False
    if smoke_upload and hasattr(api, "upload_file"):
        smoke_path = ".hf_preflight_smoke.txt"
        payload = f"ok {time.time():.3f}\n".encode("utf-8")
        api.upload_file(
            path_or_fileobj=io.BytesIO(payload),
            path_in_repo=smoke_path,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message="stage_a_v3 preflight write smoke check",
        )
        smoke_ok = True
        if hasattr(api, "delete_file"):
            try:
                api.delete_file(
                    path_in_repo=smoke_path,
                    repo_id=repo_id,
                    repo_type=repo_type,
                    commit_message="stage_a_v3 preflight smoke cleanup",
                )
            except Exception:
                pass
    return {
        "status": "ok",
        "repo_id": repo_id,
        "repo_type": repo_type,
        "private": bool(private),
        "user": who.get("name") if isinstance(who, dict) else None,
        "existing_gib": round(existing_bytes / (1024.0 ** 3), 3),
        "projected_gib": round(projected / (1024.0 ** 3), 3),
        "smoke_upload_ok": smoke_ok,
    }


def maybe_upload_hf_cache(
    repo_id: str,
    subdir: str,
    repo_type: str,
    ram_cache_path: Path,
    eval_cache_path: Path | None,
    leakage_sig: dict[str, Any],
    pack_k: int,
    cache_target_rows: int,
    max_total_gib: float = HF_CACHE_MAX_TOTAL_GIB,
    hf_api: Any | None = None,
    upload_train_cache_only: bool = False,
    private: bool = True,
) -> dict[str, Any]:
    """Upload content-hashed Stage A caches + manifest (manifest uploaded last).

    When upload_train_cache_only=True, skips the multi-GiB uncompressed lossless eval
    PNG store and uploads ONLY the compressed train JPEG cache + manifest.
    """
    include_eval = not bool(upload_train_cache_only)
    manifest = build_cache_manifest(
        ram_cache_path=ram_cache_path,
        eval_cache_path=eval_cache_path,
        leakage_sig=leakage_sig,
        pack_k=pack_k,
        cache_target_rows=cache_target_rows,
        include_eval_cache=include_eval,
    )
    new_bytes = int(manifest["total_bytes"])
    max_bytes = int(float(max_total_gib) * (1024 ** 3))
    if new_bytes > max_bytes:
        raise ValueError(f"HF cache size {new_bytes / (1024**3):.2f} GiB exceeds cap {max_total_gib:.1f} GiB")

    if hf_api is None:
        from huggingface_hub import HfApi  # type: ignore

        api = HfApi()
    else:
        api = hf_api

    existing_bytes = 0
    if hasattr(api, "repo_info"):
        try:
            info = api.repo_info(repo_id=repo_id, repo_type=repo_type, files_metadata=True)
            for sib in getattr(info, "siblings", None) or ():
                existing_bytes += int(getattr(sib, "size", 0) or 0)
        except Exception:
            existing_bytes = 0
    if existing_bytes + new_bytes > max_bytes:
        raise ValueError(
            f"HF cache upload would bring repo {repo_id} to {(existing_bytes + new_bytes) / (1024**3):.2f} GiB "
            f"(exceeds cap {max_total_gib:.1f} GiB)"
        )

    t0 = time.perf_counter()
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=bool(private), exist_ok=True)
    # Upload blobs first, then manifest last so manifest only exists when blobs are complete.
    upload_pairs: list[tuple[str, Path]] = [("ram_cache", ram_cache_path)]
    if include_eval and eval_cache_path is not None:
        upload_pairs.append(("eval_cache", eval_cache_path))
    for key, p in upload_pairs:
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=_hf_join(subdir, manifest["files"][key]["filename"]),
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=f"stage_a cache upload: {key}",
        )
    manifest_local = ram_cache_path.parent / "hf_cache_manifest.json"
    manifest_local.parent.mkdir(parents=True, exist_ok=True)
    manifest_local.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(manifest_local),
        path_in_repo=_hf_join(subdir, HF_CACHE_MANIFEST_NAME),
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message="stage_a cache upload: manifest.json",
    )
    return {
        "status": "uploaded",
        "repo_id": repo_id,
        "subdir": subdir,
        "private": bool(private),
        "train_cache_only": bool(upload_train_cache_only),
        "total_gib": round(new_bytes / (1024.0 ** 3), 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "manifest": manifest,
    }


@dataclass
class RawEvalItem:
    sample: NormalizedGroundingSample  # image=None to save RAM; orig_size preserved
    image_key: str
    benchmark: str
    input_ids_s1: torch.Tensor
    attention_mask_s1: torch.Tensor
    last_token_idx_s1: torch.Tensor
    input_ids_s2: torch.Tensor
    attention_mask_s2: torch.Tensor
    last_token_idx_s2: torch.Tensor


def _image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _pil_to_u8_chw(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.uint8)
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def build_eval_pool_raw(
    processor: Any,
    cache_path: Path,
    stage1_preset: str = "stage1",
) -> tuple[list[RawEvalItem], dict[str, bytes]]:
    """Cache ScreenSpot-v2 (1,272) + ScreenSpot-Pro (1,581) with lossless image bytes."""
    g1 = get_stage_a_v2_geometry(stage1_preset)
    if cache_path.is_file():
        t0 = time.perf_counter()
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        items = blob["items"]
        img_store = blob["img_store"]
        cached_preset = blob.get("stage1_preset")
        cached_seq = blob.get("stage1_seq_len")
        actual_seq = int(items[0].input_ids_s1.shape[-1]) if items else g1["seq_len"]
        if (
            (cached_preset is not None and str(cached_preset) != str(stage1_preset))
            or (cached_seq is not None and int(cached_seq) != int(g1["seq_len"]))
            or (actual_seq != int(g1["seq_len"]))
        ):
            rebuilt_items: list[RawEvalItem] = []
            for it in items:
                tok_ids = processor.tokenizer.encode(f"Locate UI element: {it.sample.instruction}", add_special_tokens=False)
                b1 = build_static_lfm3_input_ids(tok_ids, num_image_tokens=g1["num_patches"], max_text_tokens=g1["max_text_tokens"])
                rebuilt_items.append(
                    RawEvalItem(
                        sample=it.sample,
                        image_key=it.image_key,
                        benchmark=it.benchmark,
                        input_ids_s1=b1["input_ids"],
                        attention_mask_s1=b1["attention_mask"],
                        last_token_idx_s1=b1["last_token_idx"],
                        input_ids_s2=it.input_ids_s2,
                        attention_mask_s2=it.attention_mask_s2,
                        last_token_idx_s2=it.last_token_idx_s2,
                    )
                )
            items = rebuilt_items
            print(
                f"[eval-cache] REBUILT s1 tokens for {stage1_preset} (seq={g1['seq_len']}, M={g1['num_patches']}; "
                f"cached preset={cached_preset} seq={actual_seq}) across {len(items)} items in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        else:
            print(
                f"[eval-cache] RELOADED {len(items)} items ({len(img_store)} unique imgs, preset={stage1_preset}, seq={actual_seq}) from {cache_path} in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        return items, img_store

    from datasets import load_dataset  # type: ignore
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore

    g2 = get_stage_a_v2_geometry("stage2")

    def _tok_pair(instruction: str) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        tok_ids = processor.tokenizer.encode(f"Locate UI element: {instruction}", add_special_tokens=False)
        b1 = build_static_lfm3_input_ids(tok_ids, num_image_tokens=g1["num_patches"], max_text_tokens=g1["max_text_tokens"])
        b2 = build_static_lfm3_input_ids(tok_ids, num_image_tokens=g2["num_patches"], max_text_tokens=g2["max_text_tokens"])
        return b1, b2

    items: list[RawEvalItem] = []
    img_store: dict[str, bytes] = {}

    t0 = time.perf_counter()
    ds_v2 = load_dataset(HF_REPOS["screenspot_v2"], split="test")
    for idx, row in enumerate(ds_v2):
        s = normalize_screenspot_v2_row(row, variant="hongxinli")
        if s is None or s.image is None:
            continue
        rgb = s.image.convert("RGB")
        # Deduplicate exact image bytes via sha256
        sha = compute_image_sha256(rgb)
        key = f"v2:{sha}"
        if key not in img_store:
            img_store[key] = _image_to_png_bytes(rgb)
        b1, b2 = _tok_pair(s.instruction)
        s_meta = NormalizedGroundingSample(
            instruction=s.instruction,
            bbox_norm1000=s.bbox_norm1000,
            point_norm1000=s.point_norm1000,
            orig_size=[rgb.width, rgb.height],
            source_name=s.source_name,
            image=None,
            filename=s.filename,
            ui_type=s.ui_type,
            platform=s.platform,
            application=s.application,
        )
        items.append(
            RawEvalItem(
                sample=s_meta,
                image_key=key,
                benchmark="screenspot_v2",
                input_ids_s1=b1["input_ids"],
                attention_mask_s1=b1["attention_mask"],
                last_token_idx_s1=b1["last_token_idx"],
                input_ids_s2=b2["input_ids"],
                attention_mask_s2=b2["attention_mask"],
                last_token_idx_s2=b2["last_token_idx"],
            )
        )
    print(
        f"[eval-cache] ScreenSpot-v2: {sum(1 for x in items if x.benchmark=='screenspot_v2')} items in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    t1 = time.perf_counter()
    files = list_repo_files(HF_REPOS["screenspot_pro"], repo_type="dataset")
    ann_files = sorted(f for f in files if f.startswith("annotations/") and f.endswith(".json"))
    pro_dir = Path("/content/data/screenspot_pro")
    pro_dir.mkdir(parents=True, exist_ok=True)
    needed_imgs: set[str] = set()
    all_pro_rows: list[dict[str, Any]] = []
    for af in ann_files:
        local_ann = hf_hub_download(HF_REPOS["screenspot_pro"], filename=af, repo_type="dataset")
        rows = json.loads(Path(local_ann).read_text(encoding="utf-8"))
        for row in rows:
            all_pro_rows.append(row)
            needed_imgs.add(str(row["img_filename"]))

    def _dl_pro(rel_name: str) -> tuple[str, Path | None]:
        for attempt in range(3):
            try:
                p = hf_hub_download(HF_REPOS["screenspot_pro"], filename=f"images/{rel_name}", repo_type="dataset")
                return rel_name, Path(p)
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        return rel_name, None

    pro_paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        for rel_name, p in ex.map(_dl_pro, sorted(needed_imgs)):
            if p is not None and p.is_file():
                pro_paths[rel_name] = p

    for row in all_pro_rows:
        fname = str(row.get("img_filename") or "")
        ip = pro_paths.get(fname)
        if ip is None:
            continue
        key = f"pro:{fname}"
        if key not in img_store:
            # Store exact original PNG/image file bytes (lossless, native 4K).
            img_store[key] = ip.read_bytes()
        s = normalize_screenspot_pro_row(row, image=None, image_path=str(ip))
        if s is None:
            continue
        b1, b2 = _tok_pair(s.instruction)
        items.append(
            RawEvalItem(
                sample=s,
                image_key=key,
                benchmark="screenspot_pro",
                input_ids_s1=b1["input_ids"],
                attention_mask_s1=b1["attention_mask"],
                last_token_idx_s1=b1["last_token_idx"],
                input_ids_s2=b2["input_ids"],
                attention_mask_s2=b2["attention_mask"],
                last_token_idx_s2=b2["last_token_idx"],
            )
        )
    mb_store = sum(len(v) for v in img_store.values()) / (1024.0 * 1024.0)
    print(
        f"[eval-cache] ScreenSpot-Pro: {sum(1 for x in items if x.benchmark=='screenspot_pro')} items "
        f"({len(pro_paths)}/{len(needed_imgs)} imgs) in {time.perf_counter()-t1:.1f}s | total_store={mb_store:.1f} MiB",
        flush=True,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "items": items,
            "img_store": img_store,
            "stage1_preset": str(stage1_preset),
            "stage1_seq_len": int(g1["seq_len"]),
            "stage1_num_patches": int(g1["num_patches"]),
        },
        cache_path,
    )
    print(f"[eval-cache] SAVED {cache_path}", flush=True)
    return items, img_store


def _download_osatlas_desktop_subset(
    osatlas_dir: Path,
    budget_s: float,
    include_windows_split: bool = False,
) -> list[tuple[str, str]]:
    """Download OS-Atlas desktop linux + macos (+ optional split windows) annotations/zips.

    NOTE: On HF (`OS-Copilot/OS-Atlas-data`), `desktop_domain/linux_images.zip` (2.9 GiB)
    and `desktop_domain/macos_images.zip` (5.1 GiB) are standalone zips, while Windows is
    split into `desktop_domain/windows_image_aa`..`ad` (~68 GiB total; no `windows_images.zip`).
    """
    from huggingface_hub import hf_hub_download, list_repo_files  # type: ignore

    osatlas_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    files = set(list_repo_files(HF_REPOS["osatlas"], repo_type="dataset"))
    candidates = [
        ("desktop_domain/linux_splited.json", "desktop_domain/linux_images.zip"),
        ("desktop_domain/macos_splited.json", "desktop_domain/macos_images.zip"),
    ]
    downloaded: list[tuple[str, str]] = []
    for ann_rel, zip_rel in candidates:
        if (time.perf_counter() - t0) > budget_s:
            break
        if ann_rel not in files or zip_rel not in files:
            continue
        ann_dst = osatlas_dir / Path(ann_rel).name
        if not ann_dst.is_file():
            p = hf_hub_download(HF_REPOS["osatlas"], filename=ann_rel, repo_type="dataset")
            shutil.copy2(p, ann_dst)
        marker = osatlas_dir / f".extracted_{Path(zip_rel).stem}"
        if not marker.is_file():
            print(f"[osatlas] downloading {zip_rel}...", flush=True)
            zp = hf_hub_download(HF_REPOS["osatlas"], filename=zip_rel, repo_type="dataset")
            print(f"[osatlas] extracting {zip_rel}...", flush=True)
            sub_dir = osatlas_dir / Path(zip_rel).stem
            sub_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(sub_dir)
            marker.write_text("ok\n", encoding="utf-8")
            print(f"[osatlas] extracted {zip_rel} in {time.perf_counter()-t0:.1f}s", flush=True)
        downloaded.append((ann_rel, zip_rel))

    if include_windows_split and (time.perf_counter() - t0) <= budget_s:
        win_ann = "desktop_domain/windows_splited.json"
        win_parts = sorted(f for f in files if f.startswith("desktop_domain/windows_image_"))
        if win_ann in files and win_parts:
            ann_dst = osatlas_dir / Path(win_ann).name
            if not ann_dst.is_file():
                p = hf_hub_download(HF_REPOS["osatlas"], filename=win_ann, repo_type="dataset")
                shutil.copy2(p, ann_dst)
            marker = osatlas_dir / ".extracted_windows_images"
            if not marker.is_file():
                print(f"[osatlas] downloading {len(win_parts)} split windows archive parts...", flush=True)
                local_parts: list[Path] = []
                for part_rel in win_parts:
                    if (time.perf_counter() - t0) > budget_s:
                        local_parts = []
                        break
                    local_parts.append(Path(hf_hub_download(HF_REPOS["osatlas"], filename=part_rel, repo_type="dataset")))
                if len(local_parts) == len(win_parts):
                    joined = osatlas_dir / "windows_images_joined.zip"
                    with joined.open("wb") as out_f:
                        for lp in local_parts:
                            with lp.open("rb") as in_f:
                                shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)
                    sub_dir = osatlas_dir / "windows_images"
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(joined, "r") as zf:
                        zf.extractall(sub_dir)
                    joined.unlink(missing_ok=True)
                    marker.write_text("ok\n", encoding="utf-8")
                    downloaded.append((win_ann, "desktop_domain/windows_image_*"))
    return downloaded


def _range_fetch_and_encode_member(
    reader: VirtualConcatZipReader,
    member_name: str,
    jpeg_quality: int,
) -> tuple[str, bytes, int, int, str] | None:
    """Thread-safe helper: fetch one ZIP member over Range, decode RGB, hash RGB, and encode native JPEG."""
    try:
        raw = reader.read_member(member_name)
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            ow, oh = rgb.size
            if ow <= 0 or oh <= 0:
                return None
            # Hash canonical decoded RGB pixels (matching ZeroLeakageIndex / stage_a_data.py).
            sha = compute_image_sha256(rgb)
            jpeg = encode_image_to_jpeg_bytes(rgb, max_side=None, quality=jpeg_quality)
        return member_name, jpeg, ow, oh, sha
    except Exception:
        return None


def _download_hf_json_if_missing(repo_id: str, filename: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download  # type: ignore

    local_dir.mkdir(parents=True, exist_ok=True)
    target = local_dir / filename
    if target.is_file() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=str(local_dir)))


def _local_zip_reader_from_hf(repo_id: str, filename: str, local_dir: Path) -> VirtualConcatZipReader:
    """Download a compact ZIP once via hf_hub_download and serve zero-HTTP local seek reads."""
    from huggingface_hub import hf_hub_download  # type: ignore

    local_dir.mkdir(parents=True, exist_ok=True)
    p = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=str(local_dir)))
    return VirtualConcatZipReader.from_local_file(p)


def ingest_osatlas_windows_via_range_zip(
    leakage_idx: ZeroLeakageIndex,
    tokenize_fn: Any,
    img_bytes_by_sha: dict[str, tuple[bytes, int, int]],
    records: list[dict[str, Any]],
    osatlas_dir: Path,
    budget_s: float = 360.0,
    max_images: int = 25_000,
    target_rows: int = 100_000,
    jpeg_quality: int = 85,
    max_workers: int = 16,
    zip_reader: VirtualConcatZipReader | None = None,
    annotations_data: list[dict[str, Any]] | None = None,
    max_elems_per_image: int = 16,
    seed: int = 42,
) -> dict[str, int]:
    """Ingest OS-Copilot/OS-Atlas-data Windows split via multi-threaded HTTP Range ZIP64 reads.

    Reads only the ~16.28 MB central directory inside windows_image_ad and fetches exact
    byte ranges of stored PNGs across windows_image_aa..ad with strict ZeroLeakageIndex.
    """
    t0 = time.perf_counter()
    deadline = t0 + float(budget_s)
    kept = 0
    leaks = 0
    imgs_added = 0
    if annotations_data is None:
        json_p = _download_hf_json_if_missing(HF_REPOS["osatlas"], "desktop_domain/windows_splited.json", osatlas_dir / "windows_meta")
        annotations_data = json.loads(json_p.read_text(encoding="utf-8"))
    if zip_reader is None:
        base_url = f"https://huggingface.co/datasets/{HF_REPOS['osatlas']}/resolve/main/desktop_domain"
        urls = [f"{base_url}/windows_image_{p}" for p in ("aa", "ab", "ac", "ad")]
        zip_reader = VirtualConcatZipReader.from_hf_urls(urls, timeout_s=15.0)
    members = zip_reader.load_central_directory()

    # Map exact path -> member name, and unique basename -> member name (fail closed on basename collisions).
    exact_map: dict[str, str] = {}
    base_map: dict[str, str | None] = {}
    for mname in members:
        exact_map[mname] = mname
        bn = Path(mname).name
        if bn not in base_map:
            base_map[bn] = mname
        elif base_map[bn] != mname:
            base_map[bn] = None

    # P1.8 fix: deterministically shuffle annotations_data before selecting + cap elements/image!
    rng_win = random.Random(int(seed))
    ann_shuffled = list(annotations_data)
    rng_win.shuffle(ann_shuffled)
    cap_per_img = max(1, int(max_elems_per_image))

    selected: list[tuple[str, str, list[dict[str, Any]]]] = []
    for entry in ann_shuffled:
        if len(selected) >= int(max_images):
            break
        fn = str(entry.get("img_filename") or entry.get("image") or "")
        mname = exact_map.get(fn)
        if mname is None:
            mname = base_map.get(Path(fn).name)
        elems = entry.get("elements") or []
        if not mname or not elems:
            continue
        if _is_blocked_source_tag(mname) or _is_blocked_source_tag(fn):
            leaks += 1
            continue
        if len(elems) > cap_per_img:
            elems = list(elems)
            rng_win.shuffle(elems)
            elems = elems[:cap_per_img]
        selected.append((fn, mname, elems))

    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, min(int(max_workers), 32))
    chunk_sz = max(workers * 2, 32)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for start in range(0, len(selected), chunk_sz):
            if time.perf_counter() >= deadline or kept >= int(target_rows):
                break
            batch = selected[start : start + chunk_sz]
            futs = [
                ex.submit(_range_fetch_check_and_encode_member, zip_reader, mname, jpeg_quality, leakage_idx, fn)
                for fn, mname, _ in batch
            ]
            for (fn, mname, elems), fut in zip(batch, futs):
                if kept >= int(target_rows):
                    break
                fetched = fut.result()
                if fetched is None:
                    continue
                status, jpeg, ow, oh, sha = fetched
                if status == "leak":
                    leaks += 1
                    continue
                if jpeg is None:
                    continue
                if sha not in img_bytes_by_sha:
                    img_bytes_by_sha[sha] = (jpeg, ow, oh)
                    imgs_added += 1
                for elem in elems:
                    if kept >= int(target_rows):
                        break
                    s = normalize_osatlas_element(fn, elem, orig_size=(ow, oh), image=None, domain="windows")
                    if s is None:
                        continue
                    leaked, _ = leakage_idx.check_sample(filename=s.filename or fn, raw_source_tag=mname, sha256=sha)
                    if leaked:
                        leaks += 1
                        continue
                    records.append(
                        {
                            "image_sha256": sha,
                            "jpeg_bytes": img_bytes_by_sha[sha][0],
                            "orig_w": ow,
                            "orig_h": oh,
                            "instruction": s.instruction,
                            "bbox_norm1000": s.bbox_norm1000,
                            "point_norm1000": s.point_norm1000,
                            "source_name": "osatlas_windows",
                            "filename": s.filename or fn,
                            "token_ids": tokenize_fn(s.instruction),
                            "is_point_only": s.is_point_only,
                        }
                    )
                    kept += 1
    return {"kept": kept, "leaks": leaks, "images_added": imgs_added}


def _range_fetch_check_and_encode_member(
    reader: VirtualConcatZipReader,
    member_name: str,
    jpeg_quality: int,
    leakage_idx: ZeroLeakageIndex,
    filename: str = "",
) -> tuple[str, bytes | None, int, int, str] | None:
    """Fetch one ZIP member, run ZeroLeakageIndex on RAW decoded RGB BEFORE JPEG encoding."""
    try:
        raw = reader.read_member(member_name)
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            ow, oh = rgb.size
            if ow <= 0 or oh <= 0:
                return None
            sha = compute_image_sha256(rgb)
            leaked, _ = leakage_idx.check_sample(
                image=rgb,
                filename=filename or member_name,
                raw_source_tag=member_name,
                sha256=sha,
            )
            if leaked:
                return "leak", None, ow, oh, sha
            jpeg = encode_image_to_jpeg_bytes(rgb, max_side=None, quality=jpeg_quality)
        return "ok", jpeg, ow, oh, sha
    except Exception:
        return None


def _validate_aria_ui_json_filenames(
    json_filename: str | None,
    json_filenames: Sequence[str] | None,
) -> list[str]:
    """Strict allowlist validator for Aria-UI desktop JSONs (ARIA_UI_CLEAN_FIX_JSONS only)."""
    if json_filenames is not None:
        names = [str(n) for n in json_filenames]
    elif json_filename is not None:
        names = [str(json_filename)]
    else:
        return list(ARIA_UI_CLEAN_FIX_JSONS)
    if not names:
        raise ValueError(f"Aria-UI json_filenames cannot be empty; allowed: {ARIA_UI_CLEAN_FIX_JSONS}")
    allowed_l = {n.lower() for n in ARIA_UI_CLEAN_FIX_JSONS}
    deprecated_l = {n.lower() for n in ARIA_UI_DEPRECATED_FILES}
    for n in names:
        nl = n.strip().lower()
        base_l = nl.rsplit("/", 1)[-1]
        if nl in deprecated_l or base_l in deprecated_l:
            if "with_instructions" in nl:
                raise ValueError(
                    f"refusing deprecated/recaptioned Aria-UI file {n!r} (with_instructions); "
                    f"use {ARIA_UI_CLEAN_FIX_JSONS} with raw AT-SPI fields only"
                )
            raise ValueError(
                f"refusing deprecated broken Aria-UI file {n!r}; "
                f"use {ARIA_UI_CLEAN_FIX_JSONS} with raw AT-SPI fields only"
            )
        if nl not in allowed_l:
            raise ValueError(
                f"refusing non-allowlisted Aria-UI file {n!r}; "
                f"only approved fixed raw-AT-SPI files are allowed: {ARIA_UI_CLEAN_FIX_JSONS}"
            )
    return names


def ingest_aria_ui_desktop_via_range_zip(
    leakage_idx: ZeroLeakageIndex,
    tokenize_fn: Any,
    img_bytes_by_sha: dict[str, tuple[bytes, int, int]],
    records: list[dict[str, Any]],
    cache_dir: Path,
    budget_s: float = 240.0,
    max_images: int = 10_000,
    target_rows: int = 50_000,
    jpeg_quality: int = 85,
    max_workers: int = 16,
    zip_readers: list[VirtualConcatZipReader] | None = None,
    annotations_data: list[dict[str, Any]] | None = None,
    json_filename: str | None = None,
    json_filenames: Sequence[str] | None = None,
    min_crop_rgb_std: float = 0.0,
) -> dict[str, int]:
    """Ingest Aria-UI FIXED desktop snapshots using strictly raw AT-SPI fields.

    - Strictly rejects deprecated broken `desktop/aria_ui_desktop.json` and
      `desktop/aria_ui_desktop_with_instructions.json` (and `screenshots.zip`).
    - Defaults to `fix_batch_2` and `fix` JSONs paired with `screenshots_fix_batch2.zip`
      and `screenshots_fix.zip`.
    - Strips ALL LLM-generated fields (`element_caption`, `instructions`, etc.) from every element.
    """
    validated_jsons = _validate_aria_ui_json_filenames(json_filename, json_filenames)
    kept = 0
    leaks = 0
    imgs_added = 0
    if annotations_data is None:
        annotations_data = []
        for jf in validated_jsons:
            # Pair each clean JSON explicitly with its matching ZIP archive index so
            # overlapping basenames between fix_batch_2 (0) and fix (1) never collide.
            arch_idx = 0 if "batch_2" in jf.lower() or "batch2" in jf.lower() else 1
            json_p = _download_hf_json_if_missing(HF_REPOS["aria_ui_desktop"], jf, cache_dir / "aria_ui_meta")
            chunk_data = json.loads(json_p.read_text(encoding="utf-8"))
            if isinstance(chunk_data, list):
                for row in chunk_data:
                    if isinstance(row, dict) and "_archive_idx" not in row:
                        row["_archive_idx"] = arch_idx
                annotations_data.extend(chunk_data)
    if zip_readers is None:
        zip_readers = []
        base_url = f"https://huggingface.co/datasets/{HF_REPOS['aria_ui_desktop']}/resolve/main/desktop"
        for zname in ARIA_UI_CLEAN_FIX_ZIPS:
            try:
                zip_readers.append(_local_zip_reader_from_hf(HF_REPOS["aria_ui_desktop"], f"desktop/{zname}", cache_dir / "aria_ui_zips"))
            except Exception as exc:
                print(f"[aria_ui] hf_hub_download failed for {zname}, falling back to Range URL: {exc}", flush=True)
                zip_readers.append(VirtualConcatZipReader.from_hf_urls([f"{base_url}/{zname}"], timeout_s=15.0))
    # Scope member lookups per archive to prevent cross-zip and intra-zip basename collisions.
    archive_lookups: list[tuple[VirtualConcatZipReader, dict[str, str], dict[str, str | None]]] = []
    for zr in zip_readers:
        exact_map: dict[str, str] = {}
        base_map: dict[str, str | None] = {}
        for mname in zr.load_central_directory():
            exact_map[mname] = mname
            bn = Path(mname).name
            if bn not in base_map:
                base_map[bn] = mname
            elif base_map[bn] != mname:
                base_map[bn] = None
        archive_lookups.append((zr, exact_map, base_map))
    # Start fetch/decode budget AFTER metadata & ZIP central-directory setup so large
    # initial downloads cannot expire the deadline before a single image is decoded.
    t0 = time.perf_counter()
    deadline = t0 + float(budget_s)

    def _resolve_member(fn: str, arch_idx: int | None = None) -> tuple[VirtualConcatZipReader, str] | None:
        base_fn = Path(fn).name
        if arch_idx is not None:
            if 0 <= arch_idx < len(archive_lookups):
                zr, exact_map, base_map = archive_lookups[arch_idx]
                hit_m = exact_map.get(fn)
                if hit_m is None:
                    hit_m = base_map.get(base_fn)
                if hit_m is not None:
                    return zr, hit_m
            # Explicit _archive_idx hint missed: fail closed rather than cross-binding another ZIP.
            return None
        # Exact relative-path match across archives only when unique.
        exact_hits = [(zr, exact_map[fn]) for zr, exact_map, _base_map in archive_lookups if fn in exact_map]
        if len(exact_hits) == 1:
            return exact_hits[0]
        if len(exact_hits) > 1:
            return None
        # Basename fallback only when unambiguous within and across all archives.
        base_hits: list[tuple[VirtualConcatZipReader, str]] = []
        for zr, _exact_map, base_map in archive_lookups:
            if base_fn in base_map:
                hit_b = base_map[base_fn]
                if hit_b is None:
                    return None
                base_hits.append((zr, hit_b))
        if len(base_hits) == 1:
            return base_hits[0]
        return None

    selected: list[tuple[str, VirtualConcatZipReader, str, list[dict[str, Any]]]] = []
    for entry in annotations_data:
        if len(selected) >= int(max_images):
            break
        fn = str(entry.get("img_file") or entry.get("img_filename") or "")
        elems = [strip_aria_ui_llm_fields(el) for el in (entry.get("elements") or []) if isinstance(el, dict)]
        arch_hint = entry.get("_archive_idx")
        hit = _resolve_member(fn, int(arch_hint) if isinstance(arch_hint, int) else None)
        if not hit or not elems:
            continue
        if _is_blocked_source_tag(hit[1]) or _is_blocked_source_tag(fn):
            leaks += 1
            continue
        selected.append((fn, hit[0], hit[1], elems))

    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, min(int(max_workers), 32))
    chunk_sz = max(workers * 2, 32)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for start in range(0, len(selected), chunk_sz):
            if time.perf_counter() >= deadline or kept >= int(target_rows):
                break
            batch = selected[start : start + chunk_sz]
            futs = [
                ex.submit(_range_fetch_check_and_encode_member, zr, mname, jpeg_quality, leakage_idx, fn)
                for fn, zr, mname, _ in batch
            ]
            for (fn, _, mname, elems), fut in zip(batch, futs):
                if kept >= int(target_rows):
                    break
                fetched = fut.result()
                if fetched is None:
                    continue
                status, jpeg, ow, oh, sha = fetched
                if status == "leak" or jpeg is None:
                    leaks += 1
                    continue
                rgb_for_std: Image.Image | None = None
                if float(min_crop_rgb_std) > 0.0:
                    try:
                        with Image.open(io.BytesIO(jpeg)) as im_std:
                            rgb_for_std = im_std.convert("RGB")
                    except Exception:
                        rgb_for_std = None
                if sha not in img_bytes_by_sha:
                    img_bytes_by_sha[sha] = (jpeg, ow, oh)
                    imgs_added += 1
                for elem in elems:
                    if kept >= int(target_rows):
                        break
                    s = normalize_aria_ui_desktop_element(fn, elem, ow, oh, source_name="aria_ui_desktop")
                    if s is None:
                        continue
                    if float(min_crop_rgb_std) > 0.0 and rgb_for_std is not None:
                        if _bbox_crop_rgb_std(rgb_for_std, s.bbox_norm1000) < float(min_crop_rgb_std):
                            continue
                    leaked, _ = leakage_idx.check_sample(filename=s.filename or fn, raw_source_tag=mname, sha256=sha)
                    if leaked:
                        leaks += 1
                        continue
                    records.append(
                        {
                            "image_sha256": sha,
                            "jpeg_bytes": img_bytes_by_sha[sha][0],
                            "orig_w": ow,
                            "orig_h": oh,
                            "instruction": s.instruction,
                            "bbox_norm1000": s.bbox_norm1000,
                            "point_norm1000": s.point_norm1000,
                            "source_name": "aria_ui_desktop",
                            "filename": s.filename or fn,
                            "token_ids": tokenize_fn(s.instruction),
                            "is_point_only": s.is_point_only,
                        }
                    )
                    kept += 1
    return {"kept": kept, "leaks": leaks, "images_added": imgs_added}


def _extract_gui360_entry_image_and_controls(entry: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Extract (image_path, uia_controls) from either flat or real HF GUI-360 conversation schema."""
    fn = str(entry.get("image") or entry.get("img_filename") or entry.get("screenshot") or "").strip()
    if not fn:
        imgs = entry.get("images")
        if isinstance(imgs, (list, tuple)) and imgs:
            fn = str(imgs[0] or "").strip()
    controls = entry.get("uia_controls_info") or entry.get("controls") or entry.get("elements")
    if not isinstance(controls, list) or not controls:
        controls = []
        conv = entry.get("conversation") or entry.get("conversations") or []
        if isinstance(conv, list):
            for turn in conv:
                if not isinstance(turn, dict):
                    continue
                role = str(turn.get("from") or turn.get("role") or "").strip().lower()
                if role not in ("gpt", "assistant"):
                    continue
                val = turn.get("value") or turn.get("content")
                if isinstance(val, str):
                    try:
                        parsed = json.loads(val)
                    except Exception:
                        parsed = None
                elif isinstance(val, list):
                    parsed = val
                else:
                    parsed = None
                if isinstance(parsed, list):
                    for item in parsed:
                        if not isinstance(item, dict):
                            continue
                        src = str(item.get("source") or "uia").strip().lower()
                        if src != "uia":
                            continue
                        controls.append(item)
                    if controls:
                        break
    return fn, [c for c in controls if isinstance(c, dict)]


def ingest_gui360_uia_screen_parsing(
    leakage_idx: ZeroLeakageIndex,
    tokenize_fn: Any,
    img_bytes_by_sha: dict[str, tuple[bytes, int, int]],
    records: list[dict[str, Any]],
    cache_dir: Path,
    split_path: str = "processed_data/screen_parsing_train_resize/training_data.json",
    images_dir: Path | None = None,
    annotations_data: list[dict[str, Any]] | None = None,
    max_images: int = 45_000,
    target_rows: int = 360_000,
    max_elems_per_image: int = 16,
    jpeg_quality: int = 82,
    min_side_px: float = 4.0,
    max_area_frac: float = 0.35,
    min_crop_rgb_std: float = 0.0,
    min_res_max_dim: int = 0,
    seed: int = 42,
    images_tar_path: Path | None = None,
) -> dict[str, int]:
    """Ingest vyokky/GUI-360 deterministic Windows UIA screen_parsing ONLY (no LLM thoughts)."""
    import tarfile

    assert_clean_dataset_split(HF_REPOS["gui360"], split_path)
    kept = 0
    leaks = 0
    imgs_added = 0
    auto_hf = annotations_data is None
    if annotations_data is None:
        json_p = cache_dir / "gui360" / Path(split_path).name
        if not json_p.is_file():
            json_p = _download_hf_json_if_missing(HF_REPOS["gui360"], split_path, cache_dir / "gui360")
        raw = json.loads(json_p.read_text(encoding="utf-8"))
        annotations_data = raw if isinstance(raw, list) else []
    if images_dir is None:
        images_dir = cache_dir / "gui360" / "images"
    items = list(annotations_data)
    random.Random(seed).shuffle(items)

    images_root = images_dir.resolve()

    def _resolve_disk_image(fn: str) -> Path | None:
        norm_fn = str(fn or "").replace("\\", "/").strip()
        while norm_fn.startswith("./"):
            norm_fn = norm_fn[2:]
        norm_fn = norm_fn.lstrip("/")
        if not norm_fn:
            return None
        if any(part == ".." for part in Path(norm_fn).parts):
            return None
        candidates = [images_dir / norm_fn]
        if norm_fn.startswith("images/") and images_dir.name == "images":
            rel_sub = norm_fn[len("images/") :]
            if rel_sub:
                candidates.append(images_dir / rel_sub)
        for cand in candidates:
            try:
                resolved = cand.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(images_root):
                continue
            if resolved.is_file():
                return resolved
        return None

    def _process_gui360_image(fn: str, rgb: Image.Image, controls: list[dict[str, Any]], seen_idx: int) -> bool:
        nonlocal kept, leaks, imgs_added
        ow, oh = rgb.size
        if min_res_max_dim > 0 and max(ow, oh) < int(min_res_max_dim):
            return False
        sha = compute_image_sha256(rgb)
        leaked, _ = leakage_idx.check_sample(image=rgb, filename=fn, raw_source_tag="gui360", sha256=sha)
        if leaked:
            leaks += 1
            return False
        jbytes = encode_image_to_jpeg_bytes(rgb, max_side=None, quality=jpeg_quality)
        valid_samples: list[NormalizedGroundingSample] = []
        for ctrl in controls:
            s = normalize_gui360_uia_element(
                fn,
                ctrl,
                ow,
                oh,
                image=rgb if min_crop_rgb_std > 0.0 else None,
                source_name="gui360",
                min_side_px=min_side_px,
                max_area_frac=max_area_frac,
                min_crop_rgb_std=min_crop_rgb_std,
            )
            if s is not None:
                valid_samples.append(s)
        if not valid_samples:
            return False
        if len(valid_samples) > int(max_elems_per_image):
            random.Random(seed + seen_idx).shuffle(valid_samples)
            valid_samples = valid_samples[: int(max_elems_per_image)]
        if sha not in img_bytes_by_sha:
            img_bytes_by_sha[sha] = (jbytes, ow, oh)
            imgs_added += 1
        for s in valid_samples:
            if kept >= int(target_rows):
                break
            records.append(
                {
                    "image_sha256": sha,
                    "jpeg_bytes": img_bytes_by_sha[sha][0],
                    "orig_w": ow,
                    "orig_h": oh,
                    "instruction": s.instruction,
                    "bbox_norm1000": s.bbox_norm1000,
                    "point_norm1000": s.point_norm1000,
                    "source_name": "gui360",
                    "filename": s.filename or fn,
                    "token_ids": tokenize_fn(s.instruction),
                    "is_point_only": False,
                }
            )
            kept += 1
        return True

    parsed_entries: list[tuple[str, list[dict[str, Any]]]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        fn, controls = _extract_gui360_entry_image_and_controls(entry)
        if not fn or not controls:
            continue
        if _is_blocked_source_tag(fn):
            leaks += 1
            continue
        parsed_entries.append((fn, controls))

    seen_imgs = 0
    missing_for_tar: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    for fn, controls in parsed_entries:
        if seen_imgs >= int(max_images) or kept >= int(target_rows):
            break
        img_p = _resolve_disk_image(fn)
        if img_p is None:
            norm_k = fn.lstrip("./")
            if norm_k not in missing_for_tar:
                missing_for_tar[norm_k] = (fn, controls)
            continue
        try:
            with Image.open(img_p) as im:
                rgb = im.convert("RGB")
        except Exception:
            continue
        if _process_gui360_image(fn, rgb, controls, seen_imgs):
            seen_imgs += 1

    # Stream from images.tar.gz if images were not pre-extracted to disk.
    if missing_for_tar and seen_imgs < int(max_images) and kept < int(target_rows):
        tar_p = images_tar_path
        if tar_p is None and auto_hf:
            tar_rel = str(Path(split_path).parent / "images.tar.gz")
            local_tar = cache_dir / "gui360" / "images.tar.gz"
            if local_tar.is_file():
                tar_p = local_tar
            else:
                try:
                    from huggingface_hub import hf_hub_download  # type: ignore

                    tar_p = Path(
                        hf_hub_download(
                            repo_id=HF_REPOS["gui360"],
                            filename=tar_rel,
                            repo_type="dataset",
                            local_dir=str(cache_dir / "gui360"),
                        )
                    )
                except Exception as exc:
                    print(f"[gui360] images.tar.gz download failed ({tar_rel}): {exc}", flush=True)
                    tar_p = None
        if tar_p is not None and tar_p.is_file():
            try:
                with tarfile.open(tar_p, mode="r:*") as tf:
                    for member in tf:
                        if seen_imgs >= int(max_images) or kept >= int(target_rows):
                            break
                        if not member.isfile():
                            continue
                        m_norm = member.name.lstrip("./")
                        hit = missing_for_tar.get(m_norm)
                        if hit is None and not m_norm.startswith("images/"):
                            hit = missing_for_tar.get(f"images/{m_norm}")
                        if hit is None:
                            continue
                        fn, controls = hit
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        try:
                            with Image.open(io.BytesIO(fobj.read())) as im:
                                rgb = im.convert("RGB")
                        except Exception:
                            continue
                        if _process_gui360_image(fn, rgb, controls, seen_imgs):
                            seen_imgs += 1
            except Exception as exc:
                print(f"[gui360] tar stream error ({tar_p}): {exc}", flush=True)

    return {"kept": kept, "leaks": leaks, "images_added": imgs_added}


def ingest_writer_omniact_train(
    leakage_idx: ZeroLeakageIndex,
    tokenize_fn: Any,
    img_bytes_by_sha: dict[str, tuple[bytes, int, int]],
    records: list[dict[str, Any]],
    cache_dir: Path,
    split_name: str = "train.json",
    images_dir: Path | None = None,
    annotations_data: dict[str, Any] | list[dict[str, Any]] | None = None,
    max_images: int = 8_000,
    target_rows: int = 40_000,
    jpeg_quality: int = 82,
    min_side_px: float = 4.0,
    max_area_frac: float = 0.35,
    zip_reader: VirtualConcatZipReader | None = None,
) -> dict[str, int]:
    """Ingest Writer/omniact train.json ONLY (replaces GPT-4o recaptioned ShowUI-desktop)."""
    assert_clean_dataset_split(HF_REPOS["omniact"], split_name)
    kept = 0
    leaks = 0
    imgs_added = 0
    auto_hf = annotations_data is None
    if annotations_data is None:
        json_p = cache_dir / "omniact" / Path(split_name).name
        if not json_p.is_file():
            json_p = _download_hf_json_if_missing(HF_REPOS["omniact"], split_name, cache_dir / "omniact")
        annotations_data = json.loads(json_p.read_text(encoding="utf-8"))
    if images_dir is None:
        images_dir = cache_dir / "omniact"
    if zip_reader is None and auto_hf:
        try:
            zip_reader = _local_zip_reader_from_hf(HF_REPOS["omniact"], "data.zip", cache_dir / "omniact")
        except Exception as exc:
            print(f"[omniact] data.zip download failed, trying disk only: {exc}", flush=True)
            zip_reader = None

    zip_members: dict[str, str] = {}
    if zip_reader is not None:
        for mname in zip_reader.load_central_directory():
            zip_members[mname] = mname
            norm_m = mname.lstrip("./")
            if norm_m not in zip_members:
                zip_members[norm_m] = mname

    def _read_omniact_bytes(rel_path: str) -> bytes | None:
        norm_p = rel_path.lstrip("./")
        disk_p = images_dir / norm_p
        if disk_p.is_file():
            return disk_p.read_bytes()
        base_p = images_dir / Path(norm_p).name
        if base_p.is_file():
            return base_p.read_bytes()
        if zip_reader is not None:
            hit_m = zip_members.get(rel_path) or zip_members.get(norm_p)
            if hit_m is not None:
                try:
                    return zip_reader.read_member(hit_m)
                except Exception:
                    return None
        return None

    entries = list(annotations_data.values()) if isinstance(annotations_data, dict) else list(annotations_data)
    seen_imgs = 0
    seen_pairs: set[tuple[str, str]] = set()
    for entry in entries:
        if seen_imgs >= int(max_images) or kept >= int(target_rows):
            break
        if not isinstance(entry, dict):
            continue
        fn = str(entry.get("image") or entry.get("img_filename") or entry.get("screenshot") or "").strip()
        if not fn:
            continue
        box_ref = entry.get("box")
        box_key = box_ref.strip() if isinstance(box_ref, str) else ""
        pair_key = (fn, box_key)
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        raw_img = _read_omniact_bytes(fn)
        if raw_img is None:
            continue
        try:
            with Image.open(io.BytesIO(raw_img)) as im:
                rgb = im.convert("RGB")
                ow, oh = rgb.size
                sha = compute_image_sha256(rgb)
                leaked, _ = leakage_idx.check_sample(image=rgb, filename=fn, raw_source_tag="omniact_train", sha256=sha)
                if leaked:
                    leaks += 1
                    continue
                jbytes = encode_image_to_jpeg_bytes(rgb, max_side=None, quality=jpeg_quality)
        except Exception:
            continue

        norm_entry = entry
        if box_key:
            raw_box = _read_omniact_bytes(box_key)
            if raw_box is None:
                continue
            try:
                box_obj = json.loads(raw_box.decode("utf-8"))
            except Exception:
                continue
            if isinstance(box_obj, (dict, list)):
                norm_entry = {"elements": box_obj}

        samples = normalize_omniact_train_entry(
            fn,
            norm_entry,
            ow,
            oh,
            source_name="omniact_train",
            split_name=split_name,
            min_side_px=min_side_px,
            max_area_frac=max_area_frac,
        )
        if not samples:
            continue
        if sha not in img_bytes_by_sha:
            img_bytes_by_sha[sha] = (jbytes, ow, oh)
            imgs_added += 1
        seen_imgs += 1
        for s in samples:
            if kept >= int(target_rows):
                break
            records.append(
                {
                    "image_sha256": sha,
                    "jpeg_bytes": img_bytes_by_sha[sha][0],
                    "orig_w": ow,
                    "orig_h": oh,
                    "instruction": s.instruction,
                    "bbox_norm1000": s.bbox_norm1000,
                    "point_norm1000": s.point_norm1000,
                    "source_name": "omniact_train",
                    "filename": s.filename or fn,
                    "token_ids": tokenize_fn(s.instruction),
                    "is_point_only": False,
                }
            )
            kept += 1
    return {"kept": kept, "leaks": leaks, "images_added": imgs_added}


def ingest_extra_wds_dir(
    wds_dir: Path,
    leakage_idx: ZeroLeakageIndex,
    tokenize_fn: Any,
    img_bytes_by_sha: dict[str, tuple[bytes, int, int]],
    records: list[dict[str, Any]],
    jpeg_quality: int = 82,
    max_images: int | None = None,
    target_rows: int | None = None,
    min_side_px: float = 4.0,
    max_area_frac: float = 0.35,
    min_crop_rgb_std: float = 0.0,
) -> dict[str, int]:
    """Ingest optional local WebDataset .tar shard directory (Track C Pro-UI factory hook)."""
    kept = 0
    imgs_added = 0
    wds_stats: dict[str, int] = {"leaks": 0, "images_seen": 0, "dropped_quality": 0}
    for sha, raw_img, ow, oh, samples in iter_extra_wds_shard_samples(
        wds_dir=wds_dir,
        leakage_idx=leakage_idx,
        max_images=max_images,
        max_rows=target_rows,
        min_side_px=min_side_px,
        max_area_frac=max_area_frac,
        min_crop_rgb_std=min_crop_rgb_std,
        stats_out=wds_stats,
    ):
        if sha not in img_bytes_by_sha:
            with Image.open(io.BytesIO(raw_img)) as im:
                if im.format == "JPEG" and len(raw_img) > 0:
                    jbytes = raw_img
                else:
                    jbytes = encode_image_to_jpeg_bytes(im.convert("RGB"), max_side=None, quality=jpeg_quality)
            img_bytes_by_sha[sha] = (jbytes, ow, oh)
            imgs_added += 1
        for s in samples:
            if target_rows is not None and kept >= int(target_rows):
                return {"kept": kept, "leaks": int(wds_stats["leaks"]), "images_added": imgs_added}
            records.append(
                {
                    "image_sha256": sha,
                    "jpeg_bytes": img_bytes_by_sha[sha][0],
                    "orig_w": ow,
                    "orig_h": oh,
                    "instruction": s.instruction,
                    "bbox_norm1000": s.bbox_norm1000,
                    "point_norm1000": s.point_norm1000,
                    "source_name": s.source_name or "pro_ui_wds",
                    "filename": s.filename,
                    "token_ids": tokenize_fn(s.instruction),
                    "is_point_only": s.is_point_only,
                }
            )
            kept += 1
    return {"kept": kept, "leaks": int(wds_stats["leaks"]), "images_added": imgs_added}


def ingest_aguvis_omniact_via_range_zip(
    leakage_idx: ZeroLeakageIndex,
    tokenize_fn: Any,
    img_bytes_by_sha: dict[str, tuple[bytes, int, int]],
    records: list[dict[str, Any]],
    cache_dir: Path,
    budget_s: float = 180.0,
    max_images: int = 6_726,
    target_rows: int = 15_000,
    jpeg_quality: int = 85,
    max_workers: int = 16,
    zip_reader: VirtualConcatZipReader | None = None,
    annotations_data: list[dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Ingest xlangai/aguvis-stage1 omniact_fix.json + omniact.zip via HTTP Range reads."""
    t0 = time.perf_counter()
    deadline = t0 + float(budget_s)
    kept = 0
    leaks = 0
    imgs_added = 0
    if annotations_data is None:
        json_p = _download_hf_json_if_missing(HF_REPOS["aguvis_stage1"], "omniact_fix.json", cache_dir / "aguvis_meta")
        annotations_data = json.loads(json_p.read_text(encoding="utf-8"))
    if zip_reader is None:
        try:
            zip_reader = _local_zip_reader_from_hf(HF_REPOS["aguvis_stage1"], "omniact.zip", cache_dir / "aguvis_zips")
        except Exception as exc:
            print(f"[omniact] hf_hub_download failed, falling back to Range URL: {exc}", flush=True)
            url = f"https://huggingface.co/datasets/{HF_REPOS['aguvis_stage1']}/resolve/main/omniact.zip"
            zip_reader = VirtualConcatZipReader.from_hf_urls([url], timeout_s=15.0)
    members = zip_reader.load_central_directory()
    by_base: dict[str, str] = {}
    for mname in members:
        by_base[mname] = mname
        by_base[Path(mname).name] = mname

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in annotations_data:
        fn = str(row.get("image") or row.get("img_filename") or "")
        if not fn:
            continue
        mname = by_base.get(fn) or by_base.get(Path(fn).name)
        if not mname:
            continue
        if _is_blocked_source_tag(mname) or _is_blocked_source_tag(fn):
            leaks += 1
            continue
        if mname not in grouped and len(grouped) >= int(max_images):
            continue
        grouped.setdefault(mname, []).append(row)

    items = list(grouped.items())[: int(max_images)]
    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, min(int(max_workers), 32))
    chunk_sz = max(workers * 2, 32)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for start in range(0, len(items), chunk_sz):
            if time.perf_counter() >= deadline or kept >= int(target_rows):
                break
            batch = items[start : start + chunk_sz]
            futs = [
                ex.submit(_range_fetch_check_and_encode_member, zip_reader, mname, jpeg_quality, leakage_idx, Path(mname).name)
                for mname, _ in batch
            ]
            for (mname, rows), fut in zip(batch, futs):
                if kept >= int(target_rows):
                    break
                fetched = fut.result()
                if fetched is None:
                    continue
                status, jpeg, ow, oh, sha = fetched
                if status == "leak":
                    leaks += 1
                    continue
                if jpeg is None:
                    continue
                fn = Path(mname).name
                if sha not in img_bytes_by_sha:
                    img_bytes_by_sha[sha] = (jpeg, ow, oh)
                    imgs_added += 1
                for row in rows:
                    if kept >= int(target_rows):
                        break
                    for s in normalize_aguvis_omniact_rows(row, ow, oh, source_name="aguvis_omniact"):
                        if kept >= int(target_rows):
                            break
                        leaked, _ = leakage_idx.check_sample(filename=s.filename or fn, raw_source_tag=mname, sha256=sha)
                        if leaked:
                            leaks += 1
                            continue
                        records.append(
                            {
                                "image_sha256": sha,
                                "jpeg_bytes": img_bytes_by_sha[sha][0],
                                "orig_w": ow,
                                "orig_h": oh,
                                "instruction": s.instruction,
                                "bbox_norm1000": s.bbox_norm1000,
                                "point_norm1000": s.point_norm1000,
                                "source_name": "aguvis_omniact",
                                "filename": s.filename or fn,
                                "token_ids": tokenize_fn(s.instruction),
                                "is_point_only": s.is_point_only,
                            }
                        )
                        kept += 1
    return {"kept": kept, "leaks": leaks, "images_added": imgs_added}


def apply_v12_hygiene_filter_to_records(
    records: Sequence[dict[str, Any]],
    *,
    leakage_idx: ZeroLeakageIndex | None = None,
    cfg: DataFilterConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run canonical v12.data_filter hygiene, bbox sanity, minor-OOB clamping & dedup on cache records."""
    adapted: list[dict[str, Any]] = []
    for r in records:
        row = dict(r)
        if "orig_size" not in row:
            row["orig_size"] = [int(row.get("orig_w", 0)), int(row.get("orig_h", 0))]
        adapted.append(row)
    kept_adapted, report = filter_grounding_samples(
        adapted,
        cfg=cfg,
        leakage_index=leakage_idx,
    )
    kept_records: list[dict[str, Any]] = []
    for row in kept_adapted:
        out_r = dict(row)
        out_r.pop("orig_size", None)
        kept_records.append(out_r)
    return kept_records, report.to_dict()


def build_time_budgeted_v2_cache(
    leakage_idx: ZeroLeakageIndex,
    processor: Any,
    cache_path: Path,
    osatlas_dir: Path,
    target_total_rows: int = 200_000,
    pack_size_k: int = 8,
    jpeg_quality: int = 85,
    cache_budget_s: float = 1200.0,
    decode_workers: int = 44,
    seed: int = 42,
    include_windows_split: bool = False,
    include_showui_desktop: bool = True,
    include_osatlas_windows: bool = True,
    include_aria_ui_desktop: bool = True,
    include_aguvis_omniact: bool = True,
    include_jedi_rule_based: bool = False,
    include_gui360_uia: bool = False,
    include_writer_omniact: bool = False,
    extra_wds_dir: Path | None = None,
    osatlas_windows_max_images: int = 25_000,
    osatlas_windows_target_rows: int = 100_000,
    osatlas_windows_max_elems: int = 16,
    min_crop_rgb_std: float = 0.0,
    min_desktop_res_max_dim: int = 0,
    range_source_overrides: dict[str, Any] | None = None,
    skip_streaming_sources: bool = False,
    spatial_pack: bool = False,
    apply_v12_data_filter: bool = False,
    v12_filter_cfg: DataFilterConfig | None = None,
) -> tuple[list[MultiQueryPack], LeakageGuardReport, dict[str, Any]]:
    """Build large zero-leakage multi-source JPEG RAM cache within a strict time budget.

    Stage A v7 (`--data-preset stage_a_v7_pro_desktop`):
      - `include_osatlas_windows=True`: uncapped Windows UIA split via Range ZIP64
      - `include_aria_ui_desktop=True`: clean fix_batch_2 + fix JSONs (raw AT-SPI fields ONLY)
      - `include_gui360_uia=True`: vyokky/GUI-360 Windows UIA screen_parsing ONLY
      - `include_jedi_rule_based=True`: 4 verified rule-based Jedi splits ONLY
      - `include_writer_omniact=True`: Writer/omniact train.json ONLY (replaces ShowUI-desktop)
      - `extra_wds_dir`: optional local WebDataset .tar shard dir (Track C Pro-UI factory)
      - `include_showui_desktop=False`: GPT-4o recaptions strictly OFF
    """
    cur_sig = _leakage_index_signature(leakage_idx)
    if leakage_idx.is_empty():
        raise ValueError("ZeroLeakageIndex is empty")

    if cache_path.is_file():
        t_ld = time.perf_counter()
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        rep = LeakageGuardReport(**blob["report"])
        assert_zero_leakage(rep)
        if blob.get("leakage_index_sig") != cur_sig:
            raise ValueError("cached leakage_index_sig mismatch; rebuild cache")
        packs = blob["packs"]
        leaked = [p.image_sha256 for p in packs if p.image_sha256 in leakage_idx.sha256_set]
        if leaked:
            raise ValueError(f"cached packs leaked {len(leaked)} sha256 entries")
        stats = dict(blob.get("stats", {}))
        # R3-P1-4 fix: never silently skip --v12-data-filter when reloading an unfiltered cache!
        if apply_v12_data_filter and not stats.get("v12_filter_report"):
            flat_records: list[dict[str, Any]] = []
            for p in packs:
                for q in p.queries:
                    if not isinstance(q, dict):
                        flat_records.append(
                            {
                                "image_sha256": p.image_sha256,
                                "jpeg_bytes": p.jpeg_bytes,
                                "orig_w": int(p.orig_w),
                                "orig_h": int(p.orig_h),
                                "instruction": "",
                                "bbox_norm1000": None,
                                "point_norm1000": None,
                                "source_name": str(p.source_name or ""),
                                "filename": str(p.filename or ""),
                            }
                        )
                        continue
                    raw_bbox = q.get("bbox_norm1000")
                    raw_pt = q.get("point_norm1000")
                    flat_records.append(
                        {
                            "image_sha256": p.image_sha256,
                            "jpeg_bytes": p.jpeg_bytes,
                            "orig_w": int(p.orig_w),
                            "orig_h": int(p.orig_h),
                            "instruction": str(q.get("instruction", "")),
                            "bbox_norm1000": list(raw_bbox) if isinstance(raw_bbox, (list, tuple)) else raw_bbox,
                            "point_norm1000": list(raw_pt) if isinstance(raw_pt, (list, tuple)) else raw_pt,
                            "source_name": str(q.get("source_name") or p.source_name or ""),
                            "filename": str(q.get("filename") or p.filename or ""),
                            "token_ids": q.get("token_ids"),
                            "is_point_only": bool(q.get("is_point_only", False)),
                        }
                    )
            kept_records, v12_reload_rep = apply_v12_hygiene_filter_to_records(
                flat_records,
                leakage_idx=leakage_idx,
                cfg=v12_filter_cfg,
            )
            if not kept_records:
                raise RuntimeError("v12.data_filter on reloaded cache produced 0 records; failing closed")
            packs = group_annotations_into_multiquery_packs(
                kept_records,
                pack_size_k=pack_size_k,
                split_oversized=True,
                seed=seed,
                spatial_pack=bool(spatial_pack or stats.get("spatial_pack", False)),
            )
            kept_jpegs = {p.image_sha256: p.jpeg_bytes for p in packs}
            stats["v12_filter_report"] = v12_reload_rep
            stats["unique_images"] = len(kept_jpegs)
            stats["total_annotations"] = len(kept_records)
            stats["total_packs"] = len(packs)
            stats["avg_queries_per_pack"] = round(len(kept_records) / max(len(packs), 1), 3)
            stats["ram_jpeg_mb"] = round(sum(len(b) for b in kept_jpegs.values()) / (1024.0 * 1024.0), 2)
            stats["spatial_pack"] = bool(spatial_pack or stats.get("spatial_pack", False))
            print(
                f"[cache] v12.data_filter applied on reload: "
                f"{v12_reload_rep.get('total_kept')}/{v12_reload_rep.get('total_in')} kept",
                flush=True,
            )
        elif (spatial_pack and not bool(stats.get("spatial_pack", False))) or any(len(p.queries) > pack_size_k for p in packs):
            packs = repack_packs_spatially(packs, pack_size_k=pack_size_k, seed=seed, split_oversized=True)
            stats["spatial_pack"] = True
            stats["total_packs"] = len(packs)
        print(f"[cache] RELOADED {len(packs)} packs ({stats.get('total_annotations')} anns, {stats.get('ram_jpeg_mb')} MB) in {time.perf_counter()-t_ld:.1f}s", flush=True)
        return packs, rep, stats

    t_global = time.perf_counter()
    deadline = t_global + float(cache_budget_s)
    # Allocate balanced quotas across sources, rolling unused budget into uground.
    per_source_target = max(10_000, target_total_rows // 4)
    img_bytes_by_sha: dict[str, tuple[bytes, int, int]] = {}
    records: list[dict[str, Any]] = []
    leaks_dropped: dict[str, int] = {
        "osatlas_windows": 0,
        "aria_ui_desktop": 0,
        "aguvis_omniact": 0,
        "gui360": 0,
        "omniact_train": 0,
        "extra_wds": 0,
        "jedi_rule_based": 0,
        "waveui": 0,
        "mind2web": 0,
        "showui_desktop": 0,
        "osatlas": 0,
        "uground": 0,
    }
    kept_by_source: dict[str, int] = {
        "osatlas_windows": 0,
        "aria_ui_desktop": 0,
        "aguvis_omniact": 0,
        "gui360": 0,
        "omniact_train": 0,
        "extra_wds": 0,
        "jedi_rule_based": 0,
        "waveui": 0,
        "mind2web": 0,
        "showui_desktop": 0,
        "osatlas": 0,
        "uground": 0,
    }
    osatlas_by_domain: dict[str, int] = {}
    source_errors: dict[str, str] = {}
    tok_cache: dict[str, list[int]] = {}
    overrides = range_source_overrides or {}

    def _tokenize(txt: str) -> list[int]:
        if txt not in tok_cache:
            tok_cache[txt] = processor.tokenizer.encode(f"Locate UI element: {txt}", add_special_tokens=False)
        return tok_cache[txt]

    def _process_sample_pure(s: NormalizedGroundingSample | None, src_key: str) -> tuple[str, Any]:
        """Thread-safe pure image hashing + leakage check + JPEG encode."""
        if s is None or s.image is None:
            return "skip", None
        try:
            rgb = s.image.convert("RGB")
            sha = compute_image_sha256(rgb)
            leaked, reason = leakage_idx.check_sample(
                image=rgb, filename=s.filename, url=s.url, raw_source_tag=s.raw_source_tag, sha256=sha
            )
            if leaked:
                return "leak", reason
            jbytes = encode_image_to_jpeg_bytes(rgb, max_side=None, quality=jpeg_quality)
            ow, oh = rgb.size
            return "ok", (sha, jbytes, ow, oh, s, src_key)
        except Exception:
            return "skip", None

    def _commit(res_list: list[tuple[str, Any]], src_key: str, cap: int) -> int:
        added = 0
        for status, payload in res_list:
            if status == "leak":
                leaks_dropped[src_key] += 1
                continue
            if status != "ok":
                continue
            if kept_by_source[src_key] >= cap or len(records) >= target_total_rows:
                break
            sha, jbytes, ow, oh, s, _ = payload
            if sha not in img_bytes_by_sha:
                img_bytes_by_sha[sha] = (jbytes, ow, oh)
            jb, w0, h0 = img_bytes_by_sha[sha]
            records.append(
                {
                    "image_sha256": sha,
                    "jpeg_bytes": jb,
                    "orig_w": w0,
                    "orig_h": h0,
                    "instruction": s.instruction,
                    "bbox_norm1000": s.bbox_norm1000,
                    "point_norm1000": s.point_norm1000,
                    "source_name": src_key,
                    "filename": s.filename or "",
                    "token_ids": _tokenize(s.instruction),
                    "is_point_only": s.is_point_only,
                }
            )
            kept_by_source[src_key] += 1
            added += 1
        return added

    def _stream_source(src_key: str, repo_id: str, norm_fn: Any, cap: int, src_budget_s: float) -> None:
        t0 = time.perf_counter()
        src_deadline = min(deadline, t0 + src_budget_s)
        print(f"[cache] {src_key}: start cap={cap} budget={src_budget_s:.0f}s", flush=True)
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset(repo_id, split="train", streaming=True)
            chunk: list[NormalizedGroundingSample | None] = []
            last_log = t0
            with ThreadPoolExecutor(max_workers=min(decode_workers, 32)) as ex:
                it = iter(ds)
                while kept_by_source[src_key] < cap and len(records) < target_total_rows and time.perf_counter() < src_deadline:
                    try:
                        row = next(it)
                    except StopIteration:
                        break
                    except Exception as e:
                        print(f"[cache] {src_key}: transient iter err: {e}", flush=True)
                        time.sleep(0.5)
                        continue
                    try:
                        s = norm_fn(row)
                    except Exception:
                        s = None
                    if s is not None and s.image is not None:
                        chunk.append(s)
                    if len(chunk) >= 128:
                        res = list(ex.map(lambda sm: _process_sample_pure(sm, src_key), chunk))
                        _commit(res, src_key, cap)
                        chunk.clear()
                        now = time.perf_counter()
                        if now - last_log >= 20.0:
                            print(
                                f"[cache] {src_key}: kept={kept_by_source[src_key]}/{cap} "
                                f"leaks={leaks_dropped[src_key]} total={len(records)} "
                                f"imgs={len(img_bytes_by_sha)} t={now-t_global:.0f}s",
                                flush=True,
                            )
                            last_log = now
                if chunk and kept_by_source[src_key] < cap:
                    res = list(ex.map(lambda sm: _process_sample_pure(sm, src_key), chunk))
                    _commit(res, src_key, cap)
        except Exception as exc:
            source_errors[src_key] = str(exc)
            print(f"[cache] {src_key}: stream err: {exc}", flush=True)
        print(
            f"[cache] {src_key}: DONE kept={kept_by_source[src_key]} leaks={leaks_dropped[src_key]} "
            f"in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    # 0. Stage A v4 zero-distillation Range-zip sources (OS-Atlas Windows, Aria-UI raw desktop, Aguvis OmniAct)
    if include_osatlas_windows:
        try:
            ov = overrides.get("osatlas_windows", {})
            w_res = ingest_osatlas_windows_via_range_zip(
                leakage_idx=leakage_idx,
                tokenize_fn=_tokenize,
                img_bytes_by_sha=img_bytes_by_sha,
                records=records,
                osatlas_dir=osatlas_dir,
                budget_s=min(360.0, max(60.0, (deadline - time.perf_counter()) * 0.35)),
                max_images=int(ov.get("max_images", osatlas_windows_max_images)),
                target_rows=int(ov.get("target_rows", min(target_total_rows, osatlas_windows_target_rows))),
                jpeg_quality=jpeg_quality,
                max_workers=max(1, min(int(decode_workers), 24)),
                zip_reader=ov.get("zip_reader"),
                annotations_data=ov.get("annotations_data"),
                max_elems_per_image=int(ov.get("max_elems_per_image", osatlas_windows_max_elems)),
                seed=seed,
            )
            kept_by_source["osatlas_windows"] += int(w_res["kept"])
            leaks_dropped["osatlas_windows"] += int(w_res["leaks"])
            osatlas_by_domain["windows"] = osatlas_by_domain.get("windows", 0) + int(w_res["kept"])
            print(f"[cache] osatlas_windows (range-zip64): DONE {w_res}", flush=True)
        except Exception as exc:
            source_errors["osatlas_windows"] = str(exc)
            print(f"[cache] osatlas_windows err: {exc}", flush=True)

    if include_aria_ui_desktop:
        try:
            ov = overrides.get("aria_ui_desktop", {})
            a_res = ingest_aria_ui_desktop_via_range_zip(
                leakage_idx=leakage_idx,
                tokenize_fn=_tokenize,
                img_bytes_by_sha=img_bytes_by_sha,
                records=records,
                cache_dir=osatlas_dir.parent,
                budget_s=min(240.0, max(45.0, (deadline - time.perf_counter()) * 0.25)),
                max_images=int(ov.get("max_images", 10_000)),
                target_rows=int(ov.get("target_rows", 50_000)),
                jpeg_quality=jpeg_quality,
                max_workers=max(1, min(int(decode_workers), 24)),
                zip_readers=ov.get("zip_readers"),
                annotations_data=ov.get("annotations_data"),
            )
            kept_by_source["aria_ui_desktop"] += int(a_res["kept"])
            leaks_dropped["aria_ui_desktop"] += int(a_res["leaks"])
            print(f"[cache] aria_ui_desktop (raw AXTree range-zip): DONE {a_res}", flush=True)
        except Exception as exc:
            source_errors["aria_ui_desktop"] = str(exc)
            print(f"[cache] aria_ui_desktop err: {exc}", flush=True)

    if include_aguvis_omniact:
        try:
            ov = overrides.get("aguvis_omniact", {})
            g_res = ingest_aguvis_omniact_via_range_zip(
                leakage_idx=leakage_idx,
                tokenize_fn=_tokenize,
                img_bytes_by_sha=img_bytes_by_sha,
                records=records,
                cache_dir=osatlas_dir.parent,
                budget_s=min(180.0, max(30.0, (deadline - time.perf_counter()) * 0.20)),
                max_images=int(ov.get("max_images", 6_726)),
                target_rows=int(ov.get("target_rows", 15_000)),
                jpeg_quality=jpeg_quality,
                max_workers=max(1, min(int(decode_workers), 24)),
                zip_reader=ov.get("zip_reader"),
                annotations_data=ov.get("annotations_data"),
            )
            kept_by_source["aguvis_omniact"] += int(g_res["kept"])
            leaks_dropped["aguvis_omniact"] += int(g_res["leaks"])
            print(f"[cache] aguvis_omniact (range-zip): DONE {g_res}", flush=True)
        except Exception as exc:
            source_errors["aguvis_omniact"] = str(exc)
            print(f"[cache] aguvis_omniact err: {exc}", flush=True)

    if include_gui360_uia:
        try:
            ov = overrides.get("gui360", {})
            g360_res = ingest_gui360_uia_screen_parsing(
                leakage_idx=leakage_idx,
                tokenize_fn=_tokenize,
                img_bytes_by_sha=img_bytes_by_sha,
                records=records,
                cache_dir=osatlas_dir.parent,
                split_path=str(ov.get("split_path", "processed_data/screen_parsing_train_resize/training_data.json")),
                images_dir=Path(ov["images_dir"]) if ov.get("images_dir") is not None else None,
                annotations_data=ov.get("annotations_data"),
                max_images=int(ov.get("max_images", 45_000)),
                target_rows=int(ov.get("target_rows", min(target_total_rows, 360_000))),
                max_elems_per_image=int(ov.get("max_elems_per_image", max(pack_size_k * 2, 16))),
                jpeg_quality=jpeg_quality,
                min_crop_rgb_std=float(ov.get("min_crop_rgb_std", min_crop_rgb_std)),
                min_res_max_dim=int(ov.get("min_res_max_dim", min_desktop_res_max_dim)),
                seed=seed,
            )
            kept_by_source["gui360"] += int(g360_res["kept"])
            leaks_dropped["gui360"] += int(g360_res["leaks"])
            print(f"[cache] gui360 (UIA screen_parsing): DONE {g360_res}", flush=True)
        except Exception as exc:
            source_errors["gui360"] = str(exc)
            print(f"[cache] gui360 err: {exc}", flush=True)

    if include_writer_omniact:
        try:
            ov = overrides.get("omniact_train", {})
            om_res = ingest_writer_omniact_train(
                leakage_idx=leakage_idx,
                tokenize_fn=_tokenize,
                img_bytes_by_sha=img_bytes_by_sha,
                records=records,
                cache_dir=osatlas_dir.parent,
                split_name=str(ov.get("split_name", "train.json")),
                images_dir=Path(ov["images_dir"]) if ov.get("images_dir") is not None else None,
                annotations_data=ov.get("annotations_data"),
                max_images=int(ov.get("max_images", 8_000)),
                target_rows=int(ov.get("target_rows", min(target_total_rows, 40_000))),
                jpeg_quality=jpeg_quality,
            )
            kept_by_source["omniact_train"] += int(om_res["kept"])
            leaks_dropped["omniact_train"] += int(om_res["leaks"])
            print(f"[cache] omniact_train (Writer/omniact): DONE {om_res}", flush=True)
        except Exception as exc:
            source_errors["omniact_train"] = str(exc)
            print(f"[cache] omniact_train err: {exc}", flush=True)

    if extra_wds_dir is not None:
        try:
            ov = overrides.get("extra_wds", {})
            wds_res = ingest_extra_wds_dir(
                wds_dir=Path(extra_wds_dir),
                leakage_idx=leakage_idx,
                tokenize_fn=_tokenize,
                img_bytes_by_sha=img_bytes_by_sha,
                records=records,
                jpeg_quality=jpeg_quality,
                max_images=ov.get("max_images"),
                target_rows=ov.get("target_rows", min(target_total_rows, 400_000)),
                min_crop_rgb_std=float(ov.get("min_crop_rgb_std", min_crop_rgb_std)),
            )
            kept_by_source["extra_wds"] += int(wds_res["kept"])
            leaks_dropped["extra_wds"] += int(wds_res["leaks"])
            print(f"[cache] extra_wds ({extra_wds_dir}): DONE {wds_res}", flush=True)
        except Exception as exc:
            source_errors["extra_wds"] = str(exc)
            print(f"[cache] extra_wds err: {exc}", flush=True)

    # Optional Stage A v6 clean rule-based Jedi splits (closed-model splits strictly blocked).
    if include_jedi_rule_based:
        try:
            from stage_a_data import JEDI_CLEAN_RULE_BASED_SPLITS

            j_ov = overrides.get("jedi_rule_based", {})
            j_cap = int(j_ov.get("target_rows", min(target_total_rows, 50_000)))
            j_splits = j_ov.get("splits")
            j_chunk: list[NormalizedGroundingSample] = []
            if j_splits is not None:
                for src_name, jsonl_path, images_dir, repo_jsonl in j_splits:
                    assert_clean_dataset_split(HF_REPOS["jedi"], repo_jsonl)
                    for samp in iter_clean_jedi_rule_based_samples(
                        jsonl_path=Path(jsonl_path),
                        split_repo_path=repo_jsonl,
                        source_name=src_name,
                        images_dir=Path(images_dir) if images_dir is not None else None,
                        leakage_idx=leakage_idx,
                        max_rows=max(0, j_cap - kept_by_source["jedi_rule_based"]),
                    ):
                        j_chunk.append(samp)
                        if len(j_chunk) >= 128:
                            res = [_process_sample_pure(sm, "jedi_rule_based") for sm in j_chunk]
                            _commit(res, "jedi_rule_based", j_cap)
                            j_chunk.clear()
                if j_chunk and kept_by_source["jedi_rule_based"] < j_cap:
                    res = [_process_sample_pure(sm, "jedi_rule_based") for sm in j_chunk]
                    _commit(res, "jedi_rule_based", j_cap)
            else:
                j_dir = Path(j_ov.get("data_dir", osatlas_dir.parent / "jedi_rule_based"))
                for src_name, repo_jsonl, _repo_tar in JEDI_CLEAN_RULE_BASED_SPLITS:
                    assert_clean_dataset_split(HF_REPOS["jedi"], repo_jsonl)
                    local_jsonl = j_dir / Path(repo_jsonl).name
                    local_imgs = j_dir / src_name
                    if not local_jsonl.is_file() or not local_imgs.is_dir():
                        print(f"[cache] jedi_rule_based skip {src_name}: missing extracted {local_jsonl} / {local_imgs}", flush=True)
                        continue
                    for samp in iter_clean_jedi_rule_based_samples(
                        jsonl_path=local_jsonl,
                        split_repo_path=repo_jsonl,
                        source_name=src_name,
                        images_dir=local_imgs,
                        leakage_idx=leakage_idx,
                        max_rows=max(0, j_cap - kept_by_source["jedi_rule_based"]),
                    ):
                        j_chunk.append(samp)
                        if len(j_chunk) >= 128:
                            res = [_process_sample_pure(sm, "jedi_rule_based") for sm in j_chunk]
                            _commit(res, "jedi_rule_based", j_cap)
                            j_chunk.clear()
                if j_chunk and kept_by_source["jedi_rule_based"] < j_cap:
                    res = [_process_sample_pure(sm, "jedi_rule_based") for sm in j_chunk]
                    _commit(res, "jedi_rule_based", j_cap)
            print(
                f"[cache] jedi_rule_based: DONE kept={kept_by_source['jedi_rule_based']} "
                f"leaks={leaks_dropped['jedi_rule_based']}",
                flush=True,
            )
        except Exception as exc:
            source_errors["jedi_rule_based"] = str(exc)
            print(f"[cache] jedi_rule_based err: {exc}", flush=True)

    # Optional legacy ShowUI-desktop (OFF by default: readme discloses GPT-4o recaptions!)
    if not skip_streaming_sources and include_showui_desktop and "showui_desktop" in HF_REPOS:
        _stream_source(
            "showui_desktop",
            HF_REPOS["showui_desktop"],
            normalize_showui_desktop_row,
            min(per_source_target, 25_000),
            min(240.0, max(90.0, (deadline - time.perf_counter()) * 0.25)),
        )

    # 1. waveui (~8k clean total in dataset usually; cap up to per_source_target, max 120s)
    if not skip_streaming_sources:
        _stream_source("waveui", HF_REPOS["waveui"], normalize_waveui_row, min(per_source_target, 50_000), 120.0)

        # 2. mind2web (pre-crop leakage check + viewport cropped tall web pages, max 140s)
        _stream_source(
            "mind2web",
            HF_REPOS["mind2web"],
            lambda r: normalize_mind2web_row(r, crop_tall_viewport=True, pre_crop_leakage_idx=leakage_idx),
            min(per_source_target, 50_000),
            140.0,
        )

    # 3. osatlas desktop (linux + macos + optional split windows zips, parallel CPU encode!)
    if not skip_streaming_sources:
        t_os = time.perf_counter()
        os_budget = min(280.0, max(30.0, deadline - time.perf_counter() - 150.0))
        os_cap = min(per_source_target * 2, 120_000)
        try:
            _download_osatlas_desktop_subset(
                osatlas_dir,
                budget_s=os_budget * 0.65,
                include_windows_split=include_windows_split,
            )
            img_idx: dict[str, Path] = {}
            for p in osatlas_dir.rglob("*"):
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                    img_idx[p.name] = p
                    img_idx[p.name.lower()] = p
                    img_idx[p.relative_to(osatlas_dir).as_posix()] = p
            print(f"[cache] osatlas indexed {len(img_idx)} lookup keys", flush=True)

            # Group jobs by unique image so each PNG is decoded, hashed, checked, and JPEG-encoded ONCE!
            jobs: list[tuple[str, Path, list[dict[str, Any]], str]] = []
            for af in sorted(osatlas_dir.glob("*.json")):
                dom = infer_osatlas_desktop_domain(af.name)
                try:
                    rows = json.loads(af.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(rows, list):
                    continue
                for item in rows:
                    if not isinstance(item, dict):
                        continue
                    img_name = str(item.get("img_filename", "")).strip()
                    ip = img_idx.get(img_name) or img_idx.get(Path(img_name).name) or img_idx.get(Path(img_name).name.lower())
                    if ip is None or not ip.is_file():
                        continue
                    els = [el for el in item.get("elements", []) if isinstance(el, dict)][: max(pack_size_k * 2, 16)]
                    if els:
                        jobs.append((img_name, ip, els, dom))
            random.Random(seed).shuffle(jobs)

            def _os_img_job(job: tuple[str, Path, list[dict[str, Any]], str]) -> tuple[str, Any]:
                img_name, ip, els, dom = job
                try:
                    with Image.open(ip) as im:
                        rgb = im.convert("RGB")
                    sha = compute_image_sha256(rgb)
                    leaked, reason = leakage_idx.check_sample(image=rgb, filename=img_name, sha256=sha)
                    if leaked:
                        return "leak", reason
                    ow, oh = rgb.size
                    jbytes = encode_image_to_jpeg_bytes(rgb, max_side=None, quality=jpeg_quality)
                    samples = []
                    for el in els:
                        s = normalize_osatlas_element(img_name, el, orig_size=(ow, oh), image=None, domain=dom)
                        if s is not None:
                            samples.append(s)
                    if not samples:
                        return "skip", None
                    return "ok", (sha, jbytes, ow, oh, samples, dom)
                except Exception:
                    return "skip", None

            os_deadline = min(deadline - 60.0, t_os + os_budget)
            with ThreadPoolExecutor(max_workers=decode_workers) as ex:
                batch_sz = 128
                for i in range(0, len(jobs), batch_sz):
                    if kept_by_source["osatlas"] >= os_cap or len(records) >= target_total_rows or time.perf_counter() >= os_deadline:
                        break
                    res = list(ex.map(_os_img_job, jobs[i : i + batch_sz]))
                    for status, payload in res:
                        if status == "leak":
                            leaks_dropped["osatlas"] += 1
                            continue
                        if status != "ok":
                            continue
                        sha, jbytes, ow, oh, samples, dom = payload
                        if sha not in img_bytes_by_sha:
                            img_bytes_by_sha[sha] = (jbytes, ow, oh)
                        jb, w0, h0 = img_bytes_by_sha[sha]
                        for s in samples:
                            if kept_by_source["osatlas"] >= os_cap or len(records) >= target_total_rows:
                                break
                            records.append(
                                {
                                    "image_sha256": sha,
                                    "jpeg_bytes": jb,
                                    "orig_w": w0,
                                    "orig_h": h0,
                                    "instruction": s.instruction,
                                    "bbox_norm1000": s.bbox_norm1000,
                                    "point_norm1000": s.point_norm1000,
                                    "source_name": s.source_name or f"osatlas_{dom}",
                                    "filename": s.filename or "",
                                    "token_ids": _tokenize(s.instruction),
                                    "is_point_only": s.is_point_only,
                                }
                            )
                            kept_by_source["osatlas"] += 1
                            osatlas_by_domain[dom] = osatlas_by_domain.get(dom, 0) + 1
            print(
                f"[cache] osatlas: DONE kept={kept_by_source['osatlas']} by_domain={osatlas_by_domain} "
                f"leaks={leaks_dropped['osatlas']} in {time.perf_counter()-t_os:.1f}s",
                flush=True,
            )
        except Exception as exc:
            source_errors["osatlas"] = str(exc)
            print(f"[cache] osatlas err: {exc}", flush=True)

        # 4. uground absorbs ALL remaining budget up to target_total_rows!
        rem_s = max(60.0, deadline - time.perf_counter())
        ug_cap = max(10_000, target_total_rows - len(records))
        _stream_source("uground", HF_REPOS["uground"], normalize_uground_row, ug_cap, rem_s)

    v12_filter_report: dict[str, Any] | None = None
    if apply_v12_data_filter and records:
        records, v12_filter_report = apply_v12_hygiene_filter_to_records(
            records,
            leakage_idx=leakage_idx,
            cfg=v12_filter_cfg,
        )
        print(f"[cache] v12.data_filter applied: {v12_filter_report.get('total_kept')}/{v12_filter_report.get('total_in')} kept", flush=True)

    if not records:
        raise RuntimeError("cache build produced 0 records; failing closed")

    packs = group_annotations_into_multiquery_packs(
        records, pack_size_k=pack_size_k, split_oversized=True, seed=seed, spatial_pack=bool(spatial_pack)
    )
    # R3-P2-3 fix: compute unique_images & ram_jpeg_mb from post-filter kept records only!
    kept_shas = {r["image_sha256"] for r in records}
    kept_img_bytes = {sha: img_bytes_by_sha[sha] for sha in kept_shas if sha in img_bytes_by_sha}
    total_jpeg_bytes = sum(len(v[0]) for v in kept_img_bytes.values())
    stats = {
        "unique_images": len(kept_img_bytes),
        "total_annotations": len(records),
        "total_packs": len(packs),
        "avg_queries_per_pack": round(len(records) / max(len(packs), 1), 3),
        "ram_jpeg_mb": round(total_jpeg_bytes / (1024.0 * 1024.0), 2),
        "jpeg_max_side": None,
        "v12_filter_report": v12_filter_report,
        "jpeg_quality": jpeg_quality,
        "spatial_pack": bool(spatial_pack),
        "kept_by_source": kept_by_source,
        "osatlas_by_domain": osatlas_by_domain,
        "leaks_dropped": leaks_dropped,
        "total_leaks_dropped": sum(leaks_dropped.values()),
        "source_errors": source_errors,
        "elapsed_s": round(time.perf_counter() - t_global, 1),
    }
    report = LeakageGuardReport(
        verified=True,
        overlap_count=0,
        split_id=f"stage_a_v2_ram_{len(records)}",
        group_key="image_sha256",
        note=f"zero-leakage verified: kept={len(records)} unique_imgs={stats['unique_images']} dropped={stats['total_leaks_dropped']} ram={stats['ram_jpeg_mb']}MB",
    )
    assert_zero_leakage(report)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "packs": packs,
            "report": report.__dict__,
            "stats": stats,
            "leakage_index_sig": cur_sig,
        },
        cache_path,
    )
    print(f"[cache] SAVED {cache_path} | {stats}", flush=True)
    return packs, report, stats



def _index_osatlas_images(osatlas_dir: Path) -> dict[str, Path]:
    """Recursively index image paths under osatlas_dir by relative POSIX path and basename."""
    idx: dict[str, Path] = {}
    for p in osatlas_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in _OSATLAS_IMAGE_EXTS:
            continue
        rel = p.relative_to(osatlas_dir).as_posix()
        idx[rel] = p
        idx.setdefault(p.name, p)
        idx.setdefault(p.name.lower(), p)
    return idx


def _load_osatlas_local_records(
    osatlas_dir: Path,
    cap: int,
    pack_size_k: int,
    accept_fn: Callable[[NormalizedGroundingSample | None, str], bool],
) -> tuple[int, int]:
    """Safely load OS-Atlas local JSON annotations (skips non-list files like prompts.json)."""
    img_index = _index_osatlas_images(osatlas_dir)
    kept = 0
    skipped_json = 0
    for af in sorted(osatlas_dir.rglob("*.json")):
        if kept >= cap:
            break
        try:
            rows = json.loads(af.read_text(encoding="utf-8"))
        except Exception:
            skipped_json += 1
            continue
        if not isinstance(rows, list):
            skipped_json += 1
            continue
        for item in rows:
            if kept >= cap:
                break
            if not isinstance(item, dict):
                continue
            img_name = str(item.get("img_filename", "")).strip()
            if not img_name:
                continue
            img_path = img_index.get(img_name) or img_index.get(Path(img_name).name) or img_index.get(Path(img_name).name.lower())
            if img_path is None or not img_path.is_file():
                continue
            try:
                with Image.open(img_path) as im:
                    pil = im.convert("RGB")
            except Exception:
                continue
            ow, oh = pil.size
            elements = item.get("elements", [])
            if not isinstance(elements, list):
                continue
            dom = infer_osatlas_desktop_domain(af.name)
            for el in elements[:pack_size_k]:
                if kept >= cap:
                    break
                if not isinstance(el, dict):
                    continue
                if accept_fn(normalize_osatlas_element(img_name, el, orig_size=(ow, oh), image=pil, domain=dom), "osatlas"):
                    kept += 1
    return kept, skipped_json

