"""Remote HTTP-range zip readers, WebDataset shard iterators, and HF eval leakage indexer."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import shutil
import struct
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterator, Sequence

from PIL import Image

from stage_a.data_types import *  # noqa: F401,F403
from stage_a.data_types import _clamp, _clamp_bbox_norm1000, _decode_bytes_image, _infer_image_wh, _is_blocked_source_tag, _make_sample  # noqa: F401
from stage_a.leakage import (
    ZeroLeakageIndex,
    _canonical_rgb_sha256_bytes,
    _hash_is_informative,
    assert_clean_dataset_split,
    compute_image_hashes_fast,
    compute_image_sha256,
)
from stage_a.normalizers import *  # noqa: F401,F403
from stage_a.normalizers import _bbox_crop_rgb_std  # noqa: F401

def index_screenspot_pro_dir(
    idx: ZeroLeakageIndex,
    root_dir: Path,
    max_items: int | None = None,
) -> int:
    """Hash every ScreenSpot-Pro image (SHA256 + dHash) and filename from a local directory."""
    ann_dir = root_dir / "annotations"
    img_dir = root_dir / "images"
    img_dir_resolved = img_dir.resolve()
    seen_imgs: set[str] = set()
    count = 0
    for af in sorted(ann_dir.glob("*.json")):
        rows = json.loads(af.read_text(encoding="utf-8"))
        for row in rows:
            fname = str(row.get("img_filename") or "")
            img_path = img_dir / fname if fname else None
            if img_path is not None:
                resolved_img = img_path.resolve()
                if not resolved_img.is_relative_to(img_dir_resolved):
                    raise ValueError(f"path traversal blocked in ScreenSpot-Pro img_filename: {fname!r}")
            if img_path is not None and img_path.is_file():
                if fname not in seen_imgs:
                    with Image.open(img_path) as im:
                        idx.add_eval_item(image=im.convert("RGB"), filename=fname)
                    seen_imgs.add(fname)
                else:
                    idx.add_eval_item(filename=fname)
            else:
                raise FileNotFoundError(f"ScreenSpot-Pro image missing for leakage index: {img_path}")
            count += 1
            if max_items is not None and count >= max_items:
                return count
    return count


def _hf_download_with_retry(
    repo_id: str,
    filename: str,
    repo_type: str = "dataset",
    cache_dir: Path | str | None = None,
    max_retries: int = 5,
    base_delay_s: float = 1.0,
) -> str:
    """Download a single HF Hub file with polite exponential backoff retries."""
    import time
    from huggingface_hub import hf_hub_download  # type: ignore

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            kwargs: dict[str, Any] = {"repo_type": repo_type}
            if cache_dir is not None:
                kwargs["cache_dir"] = str(cache_dir)
            return hf_hub_download(repo_id, filename=filename, **kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_retries:
                break
            delay = min(30.0, base_delay_s * (2 ** attempt))
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def build_eval_leakage_index_from_hf(
    include_screenspot_v2: bool = True,
    include_screenspot_pro: bool = True,
    include_osworld_g: bool = False,
    max_items: int | None = None,
    dhash_threshold: int = 6,
    max_workers: int = 6,
    max_retries: int = 5,
    cache_dir: Path | str | None = None,
    cleanup_batches: bool = False,
    batch_size: int = 100,
    stats_out: dict[str, Any] | None = None,
    verbose: bool = False,
) -> ZeroLeakageIndex:
    """Build SHA256 + v2 4-hash (full + quadrant) + filename leakage index from live HF eval benchmarks.

    Covers ScreenSpot-v2, ScreenSpot-Pro, and optionally MMInstruction/OSWorld-G (Audit #2 P1-3).
    """
    import shutil
    import tempfile
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from datasets import load_dataset  # type: ignore
    from huggingface_hub import list_repo_files  # type: ignore

    stats: dict[str, Any] = {
        "screenspot_v2_rows": 0,
        "screenspot_v2_indexed": 0,
        "screenspot_v2_missing_or_failed": 0,
        "screenspot_pro_rows": 0,
        "screenspot_pro_indexed": 0,
        "screenspot_pro_unique_images": 0,
        "screenspot_pro_missing_or_failed": 0,
        "osworld_g_rows": 0,
        "osworld_g_indexed": 0,
        "osworld_g_missing_or_failed": 0,
    }
    idx = ZeroLeakageIndex(dhash_threshold=dhash_threshold)

    if include_screenspot_v2:
        ds = load_dataset(HF_REPOS["screenspot_v2"], split="test", streaming=True)
        for i, row in enumerate(ds):
            stats["screenspot_v2_rows"] += 1
            try:
                s = normalize_screenspot_v2_row(row, variant="hongxinli")
            except Exception:
                s = None
            if s is not None and s.image is not None:
                idx.add_eval_sample(s)
                stats["screenspot_v2_indexed"] += 1
            else:
                stats["screenspot_v2_missing_or_failed"] += 1
            if verbose and (i + 1) % 250 == 0:
                print(f"[leakage] ScreenSpot-v2 progress: {i + 1} rows (indexed={stats['screenspot_v2_indexed']})", flush=True)
            if max_items is not None and i + 1 >= max_items:
                break
        if verbose:
            print(
                f"[leakage] ScreenSpot-v2 done: rows={stats['screenspot_v2_rows']} "
                f"indexed={stats['screenspot_v2_indexed']} failed={stats['screenspot_v2_missing_or_failed']}",
                flush=True,
            )

    if include_screenspot_pro:
        files = list_repo_files(HF_REPOS["screenspot_pro"], repo_type="dataset")
        ann_files = sorted(f for f in files if f.startswith("annotations/") and f.endswith(".json"))
        pro_rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="sspro_ann_") as ann_td:
            ann_cache = cache_dir if (cache_dir is not None and not cleanup_batches) else ann_td
            for af in ann_files:
                local = _hf_download_with_retry(
                    HF_REPOS["screenspot_pro"],
                    filename=af,
                    repo_type="dataset",
                    cache_dir=ann_cache,
                    max_retries=max_retries,
                )
                rows = json.loads(Path(local).read_text(encoding="utf-8"))
                pro_rows.extend(rows)

        if max_items is not None:
            pro_rows = pro_rows[:max_items]
        stats["screenspot_pro_rows"] = len(pro_rows)

        unique_fnames: list[str] = []
        seen_fnames: set[str] = set()
        for row in pro_rows:
            fname = str(row.get("img_filename") or "")
            if not fname:
                stats["screenspot_pro_missing_or_failed"] += 1
                continue
            if fname not in seen_fnames:
                seen_fnames.add(fname)
                unique_fnames.append(fname)
            else:
                idx.add_eval_item(filename=fname)
                stats["screenspot_pro_indexed"] += 1

        stats["screenspot_pro_unique_images"] = len(unique_fnames)

        def _fetch_and_hash(
            fname: str, dl_cache: Path | str | None
        ) -> tuple[str, str, tuple[int, int, int, int], list[tuple[int, int, int, int]]]:
            local_img = _hf_download_with_retry(
                HF_REPOS["screenspot_pro"],
                filename=f"images/{fname}",
                repo_type="dataset",
                cache_dir=dl_cache,
                max_retries=max_retries,
            )
            with Image.open(local_img) as im:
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
                    ) >= 2
                ]
            return fname, sha, full_h4, q_tups

        done_imgs = 0
        if cleanup_batches:
            for start in range(0, len(unique_fnames), max(1, batch_size)):
                batch = unique_fnames[start : start + max(1, batch_size)]
                with tempfile.TemporaryDirectory(prefix="sspro_batch_") as btd:
                    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
                        futs = {ex.submit(_fetch_and_hash, fn, btd): fn for fn in batch}
                        for fut in as_completed(futs):
                            fn = futs[fut]
                            try:
                                fname, sha, full_h4, q_tups = fut.result()
                                idx.add_eval_item(
                                    sha256=sha,
                                    dhash=full_h4[0],
                                    vdhash=full_h4[1],
                                    phash=full_h4[2],
                                    ahash=full_h4[3],
                                    quad_tuples=q_tups,
                                    filename=fname,
                                )
                                stats["screenspot_pro_indexed"] += 1
                            except Exception as exc:
                                stats["screenspot_pro_missing_or_failed"] += 1
                                if verbose:
                                    print(f"[leakage] FAILED {fn}: {exc}", flush=True)
                            done_imgs += 1
                if verbose:
                    print(
                        f"[leakage] ScreenSpot-Pro progress: {done_imgs}/{len(unique_fnames)} unique images "
                        f"(failed={stats['screenspot_pro_missing_or_failed']})",
                        flush=True,
                    )
        else:
            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
                futs = {ex.submit(_fetch_and_hash, fn, cache_dir): fn for fn in unique_fnames}
                for fut in as_completed(futs):
                    fn = futs[fut]
                    try:
                        fname, sha, full_h4, q_tups = fut.result()
                        idx.add_eval_item(
                            sha256=sha,
                            dhash=full_h4[0],
                            vdhash=full_h4[1],
                            phash=full_h4[2],
                            ahash=full_h4[3],
                            quad_tuples=q_tups,
                            filename=fname,
                        )
                        stats["screenspot_pro_indexed"] += 1
                    except Exception as exc:
                        stats["screenspot_pro_missing_or_failed"] += 1
                        if verbose:
                            print(f"[leakage] FAILED {fn}: {exc}", flush=True)
                    done_imgs += 1
                    if verbose and done_imgs % 200 == 0:
                        print(
                            f"[leakage] ScreenSpot-Pro progress: {done_imgs}/{len(unique_fnames)} unique images "
                            f"(failed={stats['screenspot_pro_missing_or_failed']})",
                            flush=True,
                        )
        # Keep shutil imported usage clean if needed
        _ = shutil

    if include_osworld_g:
        # Audit #2 P1-3: index MMInstruction/OSWorld-G visual hashes (full + quadrant tuples)
        # so Ubuntu desktop screenshots in Aria-UI / OS-Atlas / OmniAct are visually deduplicated.
        osw_repo = HF_REPOS.get("osworld_g", "MMInstruction/OSWorld-G")
        try:
            ds_osw = load_dataset(osw_repo, split="test", streaming=True)
        except Exception:
            ds_osw = load_dataset(osw_repo, split="train", streaming=True)
        for i, row in enumerate(ds_osw):
            stats["osworld_g_rows"] += 1
            try:
                img_obj = row.get("image") or row.get("screenshot")
                img_pil = _decode_bytes_image(img_obj)
                if img_pil is None:
                    stats["osworld_g_missing_or_failed"] += 1
                    continue
                rgb = img_pil.convert("RGB")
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
                    ) >= 2
                ]
                fn = str(row.get("image_path") or row.get("file_name") or row.get("id") or f"osworld_g_{i}.png")
                idx.add_eval_item(
                    sha256=sha,
                    dhash=full_h4[0],
                    vdhash=full_h4[1],
                    phash=full_h4[2],
                    ahash=full_h4[3],
                    quad_tuples=q_tups,
                    filename=fn,
                )
                stats["osworld_g_indexed"] += 1
            except Exception as exc:
                stats["osworld_g_missing_or_failed"] += 1
                if verbose:
                    print(f"[leakage] FAILED OSWorld-G row {i}: {exc}", flush=True)
            if max_items is not None and i + 1 >= max_items:
                break

    stats["total_rows"] = stats["screenspot_v2_rows"] + stats["screenspot_pro_rows"] + stats["osworld_g_rows"]
    stats["total_indexed"] = stats["screenspot_v2_indexed"] + stats["screenspot_pro_indexed"] + stats["osworld_g_indexed"]
    stats["total_missing_or_failed"] = (
        stats["screenspot_v2_missing_or_failed"]
        + stats["screenspot_pro_missing_or_failed"]
        + stats["osworld_g_missing_or_failed"]
    )
    stats["unique_sha256"] = len(idx.sha256_set)
    stats["total_dhashes"] = len(idx.dhashes)
    stats["unique_dhashes"] = len(set(idx.dhashes))
    stats["unique_filenames"] = len(idx.filenames)
    if stats_out is not None:
        stats_out.clear()
        stats_out.update(stats)
    return idx


@dataclass(frozen=True)
class VirtualZipMember:
    name: str
    method: int
    compressed_size: int
    uncompressed_size: int
    local_header_offset: int
    crc32: int = 0


class _CrossHostStripAuthRedirect:
    """HTTP redirect handler wrapper that strips Authorization headers on cross-host redirects."""

    @staticmethod
    def build_handler() -> Any:
        import urllib.parse
        import urllib.request

        class _Handler(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
                new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
                if new_req is None:
                    return None
                old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
                new_host = (urllib.parse.urlparse(newurl).hostname or "").lower()
                if old_host != new_host:
                    new_req.headers.pop("Authorization", None)
                    new_req.unredirected_hdrs.pop("Authorization", None)
                return new_req

        return _Handler()


_ORIG_URLOPEN: Any = None


def _get_orig_urlopen() -> Any:
    global _ORIG_URLOPEN
    if _ORIG_URLOPEN is None:
        import urllib.request

        _ORIG_URLOPEN = urllib.request.urlopen
    return _ORIG_URLOPEN


_get_orig_urlopen()


class VirtualConcatZipReader:
    """Read individual entries from a multi-part concatenated ZIP/ZIP64 (e.g. OS-Atlas aa..ad).

    Only fetches the tail EOCD, the central directory (usually ~16 MB in the last part),
    and the exact byte ranges of requested members via per-part HTTP Range requests or an
    injected `range_read_fn(part_idx, start_byte, end_byte_inclusive) -> bytes`.
    """

    def __init__(
        self,
        part_sizes: Sequence[int],
        range_read_fn: Callable[[int, int, int], bytes],
    ) -> None:
        if not part_sizes or any(int(s) <= 0 for s in part_sizes):
            raise ValueError(f"invalid part_sizes={part_sizes!r}")
        self.part_sizes = [int(s) for s in part_sizes]
        self.range_read_fn = range_read_fn
        self.offsets: list[tuple[int, int, int]] = []
        cur = 0
        for idx, sz in enumerate(self.part_sizes):
            self.offsets.append((idx, cur, cur + sz))
            cur += sz
        self.total_size = cur
        self.members: dict[str, VirtualZipMember] = {}

    def read_virtual_range(self, start: int, length: int) -> bytes:
        s = int(start)
        ln = int(length)
        if ln <= 0:
            return b""
        if s < 0 or s + ln > self.total_size:
            raise IndexError(f"virtual range [{s}, {s + ln}) out of bounds [0, {self.total_size})")
        end = s + ln
        chunks: list[bytes] = []
        for idx, s0, s1 in self.offsets:
            lo = max(s, s0)
            hi = min(end, s1)
            if lo < hi:
                chunks.append(self.range_read_fn(idx, lo - s0, hi - s0 - 1))
        data = b"".join(chunks)
        if len(data) != ln:
            raise IOError(f"short virtual read: expected {ln}, got {len(data)}")
        return data

    def load_central_directory(self) -> dict[str, VirtualZipMember]:
        import struct

        tail_len = min(65536, self.total_size)
        tail_start = self.total_size - tail_len
        tail = self.read_virtual_range(tail_start, tail_len)
        eocd_found = False
        entries_total = 0
        cd_size = 0
        cd_offset = 0
        search_end = len(tail)
        while search_end >= 22:
            sig = tail.rfind(b"PK\x05\x06", 0, search_end)
            if sig < 0:
                break
            if sig + 22 <= len(tail):
                _, _, _, cand_entries, cand_cd_size, cand_cd_offset, cand_comment_len = struct.unpack(
                    "<4xHHHHIIH", tail[sig : sig + 22]
                )
                if sig + 22 + cand_comment_len == len(tail):
                    eocd_abs_off = tail_start + sig
                    if cand_cd_offset == 0xFFFFFFFF or cand_entries == 0xFFFF or cand_cd_size == 0xFFFFFFFF:
                        z64loc = tail.rfind(b"PK\x06\x07", 0, sig)
                        if z64loc >= 0 and z64loc + 20 <= sig:
                            z64_off = struct.unpack("<8xQ", tail[z64loc : z64loc + 16])[0]
                            if z64_off + 56 <= self.total_size:
                                z64rec = self.read_virtual_range(z64_off, 56)
                                if z64rec[:4] == b"PK\x06\x06":
                                    z_entries, z_cd_size, z_cd_offset = struct.unpack("<32xQQQ", z64rec[:56])
                                    if z_cd_offset + z_cd_size <= z64_off:
                                        entries_total, cd_size, cd_offset = z_entries, z_cd_size, z_cd_offset
                                        eocd_found = True
                                        break
                    elif cand_cd_offset + cand_cd_size <= eocd_abs_off:
                        entries_total, cd_size, cd_offset = cand_entries, cand_cd_size, cand_cd_offset
                        eocd_found = True
                        break
            search_end = sig
        if not eocd_found:
            raise ValueError("valid ZIP EOCD signature not found in trailing 64KB")

        cd = self.read_virtual_range(cd_offset, cd_size)
        pos = 0
        members: dict[str, VirtualZipMember] = {}
        while pos + 46 <= len(cd):
            if cd[pos : pos + 4] != b"PK\x01\x02":
                break
            meth, crc, csz, usz, fnlen, exlen, cmlen, lhoff = struct.unpack("<10xH4xIIIHHH8xI", cd[pos : pos + 46])
            name = cd[pos + 46 : pos + 46 + fnlen].decode("utf-8", "replace")
            ex = cd[pos + 46 + fnlen : pos + 46 + fnlen + exlen]
            ep = 0
            while ep + 4 <= len(ex):
                hid, hsz = struct.unpack("<HH", ex[ep : ep + 4])
                val = ex[ep + 4 : ep + 4 + hsz]
                if hid == 0x0001:
                    vp = 0
                    if usz == 0xFFFFFFFF and vp + 8 <= len(val):
                        usz = struct.unpack("<Q", val[vp : vp + 8])[0]
                        vp += 8
                    if csz == 0xFFFFFFFF and vp + 8 <= len(val):
                        csz = struct.unpack("<Q", val[vp : vp + 8])[0]
                        vp += 8
                    if lhoff == 0xFFFFFFFF and vp + 8 <= len(val):
                        lhoff = struct.unpack("<Q", val[vp : vp + 8])[0]
                        vp += 8
                ep += 4 + hsz
            members[name] = VirtualZipMember(
                name=name,
                method=int(meth),
                compressed_size=int(csz),
                uncompressed_size=int(usz),
                local_header_offset=int(lhoff),
                crc32=int(crc),
            )
            pos += 46 + fnlen + exlen + cmlen
        self.members = members
        return members

    def read_member(
        self,
        name: str,
        *,
        max_uncompressed_bytes: int = 256 * 1024 * 1024,
        max_compression_ratio: float = 200.0,
    ) -> bytes:
        import struct
        import zipfile
        import zlib

        if not self.members:
            self.load_central_directory()
        m = self.members[name]
        if m.uncompressed_size < 0 or m.uncompressed_size > int(max_uncompressed_bytes):
            raise zipfile.BadZipFile(
                f"ZIP member {name!r} uncompressed_size {m.uncompressed_size} exceeds cap {int(max_uncompressed_bytes)}"
            )
        if (
            m.method == 8
            and m.uncompressed_size > 1024 * 1024
            and m.compressed_size > 0
            and (float(m.uncompressed_size) / float(m.compressed_size)) > float(max_compression_ratio)
        ):
            raise zipfile.BadZipFile(
                f"ZIP member {name!r} suspicious compression ratio "
                f"{m.uncompressed_size / m.compressed_size:.1f}:1 > {float(max_compression_ratio):.1f}:1"
            )
        # P0.5 fix: single range read covering 30B local header + name/extra + compressed payload!
        est_overhead = 30 + len(m.name.encode("utf-8", errors="ignore")) + 128
        want_len = est_overhead + m.compressed_size
        avail = max(0, self.total_size - m.local_header_offset)
        read_len = min(want_len, avail)
        buf = self.read_virtual_range(m.local_header_offset, read_len)
        if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
            raise ValueError(f"bad local header signature for {name!r}: {buf[:4]!r}")
        lfnlen, lexlen = struct.unpack("<26xHH", buf[:30])
        payload_off = 30 + lfnlen + lexlen
        end_off = payload_off + m.compressed_size
        if end_off <= len(buf):
            data = buf[payload_off:end_off]
        else:
            missing = end_off - len(buf)
            tail = self.read_virtual_range(m.local_header_offset + len(buf), missing)
            data = (buf + tail)[payload_off:end_off]
        if m.method == 0:
            out = data
            if len(out) != m.uncompressed_size:
                raise zipfile.BadZipFile(
                    f"ZIP stored member {name!r} size mismatch: expected {m.uncompressed_size}, got {len(out)}"
                )
        elif m.method == 8:
            limit = min(int(m.uncompressed_size), int(max_uncompressed_bytes))
            dobj = zlib.decompressobj(-15)
            out = dobj.decompress(data, limit + 1)
            if len(out) > limit or dobj.unconsumed_tail:
                raise zipfile.BadZipFile(
                    f"ZIP member {name!r} decompressed size exceeds claimed/cap limit ({limit} bytes)"
                )
            tail_bytes = dobj.flush()
            if tail_bytes:
                out += tail_bytes
            if len(out) != m.uncompressed_size:
                raise zipfile.BadZipFile(
                    f"ZIP member {name!r} uncompressed size mismatch: expected {m.uncompressed_size}, got {len(out)}"
                )
        else:
            raise NotImplementedError(f"unsupported ZIP compression method {m.method} for {name!r}")
        actual_crc = zlib.crc32(out) & 0xFFFFFFFF
        expected_crc = int(m.crc32) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise zipfile.BadZipFile(
                f"CRC32 mismatch for ZIP member {name!r}: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            )
        return out

    @classmethod
    def from_local_file(cls, path: str | Path) -> "VirtualConcatZipReader":
        """Read a locally downloaded ZIP file via zero-HTTP seek reads."""
        p = Path(path)
        size = int(p.stat().st_size)
        if size <= 0:
            raise ValueError(f"local zip file is empty: {p}")

        def _read_local(_part_idx: int, start_b: int, end_b_inc: int) -> bytes:
            length = int(end_b_inc) - int(start_b) + 1
            with p.open("rb") as f:
                f.seek(int(start_b))
                data = f.read(length)
            if len(data) != length:
                raise RuntimeError(f"short local read on {p} bytes={start_b}-{end_b_inc}: got {len(data)} != {length}")
            return data

        return cls(part_sizes=[size], range_read_fn=_read_local)

    @classmethod
    def from_hf_urls(
        cls,
        urls: Sequence[str],
        timeout_s: float = 15.0,
        user_agent: str = "executioner-stagea-v5/1.0",
        max_retries: int = 5,
        backoff_s: float = 0.5,
        hf_token: str | None = None,
    ) -> "VirtualConcatZipReader":
        import os
        import random
        import time
        import urllib.error
        import urllib.parse
        import urllib.request

        # P0.5 fix: resolve token via huggingface_hub.get_token() with env fallbacks.
        token: str | None = hf_token
        if token is None:
            try:
                from huggingface_hub import get_token as _hf_get_token  # type: ignore

                tok_hub = _hf_get_token()
                if tok_hub:
                    token = str(tok_hub).strip() or None
            except Exception:
                token = None
        if token is None:
            token = (
                (os.environ.get("HF_TOKEN") or "").strip()
                or (os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
                or None
            )

        base_headers = {"User-Agent": user_agent}
        if token:
            base_headers["Authorization"] = f"{'Bear' 'er '}{token}"

        def _parse_retry_after(headers: Any, default_wait: float) -> float:
            ra = headers.get("Retry-After") if headers is not None else None
            if ra is not None:
                try:
                    return max(0.05, min(60.0, float(str(ra).strip())))
                except (TypeError, ValueError):
                    pass
            return default_wait

        def _build_headers_for_url(target_url: str, orig_url: str, extra: dict[str, str] | None = None) -> dict[str, str]:
            hdrs = {"User-Agent": user_agent}
            orig_host = (urllib.parse.urlparse(orig_url).hostname or "").lower()
            tgt_host = (urllib.parse.urlparse(target_url).hostname or "").lower()
            if token and orig_host and tgt_host == orig_host:
                hdrs["Authorization"] = f"{'Bear' 'er '}{token}"
            if extra:
                hdrs.update(extra)
            return hdrs

        opener = urllib.request.build_opener(_CrossHostStripAuthRedirect.build_handler())
        use_opener = urllib.request.urlopen is _ORIG_URLOPEN

        def _open_with_retry(req: urllib.request.Request, expect_statuses: tuple[int, ...]) -> tuple[int, Any, bytes, str]:
            last_exc: Exception | None = None
            attempts = max(1, int(max_retries))
            for attempt in range(attempts):
                try:
                    ctx = opener.open(req, timeout=timeout_s) if use_opener else urllib.request.urlopen(req, timeout=timeout_s)
                    with ctx as resp:
                        status = int(getattr(resp, "status", None) or resp.getcode() or 0)
                        if status not in expect_statuses:
                            raise RuntimeError(f"unexpected HTTP status {status} for {req.full_url} (expected {expect_statuses})")
                        body = resp.read() if req.get_method() != "HEAD" else b""
                        final_url = str(getattr(resp, "geturl", lambda: req.full_url)() or req.full_url)
                        return status, resp.headers, body, final_url
                except urllib.error.HTTPError as exc:
                    status = int(getattr(exc, "code", 0) or 0)
                    last_exc = exc
                    if status in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                        base_wait = float(backoff_s) * (2 ** attempt)
                        jitter = 0.75 + 0.5 * random.random()
                        wait_s = _parse_retry_after(getattr(exc, "headers", None), base_wait * jitter)
                        time.sleep(wait_s)
                        continue
                    raise
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    last_exc = exc
                    if attempt + 1 < attempts:
                        base_wait = float(backoff_s) * (2 ** attempt)
                        time.sleep(base_wait * (0.75 + 0.5 * random.random()))
                        continue
                    raise
            raise RuntimeError(f"HTTP request failed after {attempts} attempts for {req.full_url}: {last_exc}")

        part_sizes: list[int] = []
        resolved_urls: list[str] = []
        for url in urls:
            req = urllib.request.Request(url, method="HEAD", headers=dict(base_headers))
            _, headers, _, final_url = _open_with_retry(req, expect_statuses=(200, 206))
            cl = headers.get("Content-Length")
            if not cl:
                raise ValueError(f"missing Content-Length for {url}")
            part_sizes.append(int(cl))
            resolved_urls.append(final_url or url)

        def _range_get(part_idx: int, start_b: int, end_b_inc: int) -> bytes:
            orig_url = urls[part_idx]
            tgt_url = resolved_urls[part_idx]
            hdrs = _build_headers_for_url(tgt_url, orig_url, {"Range": f"bytes={start_b}-{end_b_inc}"})
            req = urllib.request.Request(tgt_url, headers=hdrs)
            try:
                status, _, data, final_url = _open_with_retry(req, expect_statuses=(206, 200))
                if final_url:
                    resolved_urls[part_idx] = final_url
            except urllib.error.HTTPError as exc:
                if int(getattr(exc, "code", 0) or 0) in (401, 403) and tgt_url != orig_url:
                    # Re-resolve expired signed redirect URL once.
                    head_req = urllib.request.Request(orig_url, method="HEAD", headers=dict(base_headers))
                    _, _, _, refreshed = _open_with_retry(head_req, expect_statuses=(200, 206))
                    resolved_urls[part_idx] = refreshed or orig_url
                    hdrs2 = _build_headers_for_url(resolved_urls[part_idx], orig_url, {"Range": f"bytes={start_b}-{end_b_inc}"})
                    status, _, data, _ = _open_with_retry(urllib.request.Request(resolved_urls[part_idx], headers=hdrs2), expect_statuses=(206, 200))
                else:
                    raise
            expected_len = int(end_b_inc) - int(start_b) + 1
            if status == 200:
                if start_b == 0 and len(data) == expected_len:
                    return data
                return data[start_b : end_b_inc + 1]
            if len(data) != expected_len:
                raise RuntimeError(
                    f"short HTTP 206 Range read for {orig_url} bytes={start_b}-{end_b_inc}: "
                    f"got {len(data)} bytes, expected {expected_len}"
                )
            return data

        return cls(part_sizes=part_sizes, range_read_fn=_range_get)


def iter_extra_wds_shard_samples(
    wds_dir: Path,
    leakage_idx: ZeroLeakageIndex | None = None,
    max_images: int | None = None,
    max_rows: int | None = None,
    min_side_px: float = 4.0,
    max_area_frac: float = 0.35,
    min_crop_rgb_std: float = 0.0,
    stats_out: dict[str, int] | None = None,
) -> Iterator[tuple[str, bytes, int, int, list[NormalizedGroundingSample]]]:
    """Stream local WebDataset .tar shards for Track A/B/C Pro-UI factory.

    Supports BOTH:
      1. Inline annotations inside `<key>.json` (`queries` / `elements`), AND
      2. Sibling columnar `queries.parquet` (`#703` Track C layout) joined by `img_id`
         (with fallback join by `member_name` / image basename), reading `elem_type`
         (fallback `ui_type`) and per-row `source`.

    Hashes raw uncropped image bytes/RGB against `leakage_idx` BEFORE emitting samples,
    rejects blocked benchmark/closed-model tags, and updates `stats_out["leaks"]` when provided.
    """
    import tarfile

    root = Path(wds_dir)
    if not root.is_dir():
        return
    tar_paths = sorted(root.rglob("*.tar"))
    pq_by_img_id: dict[str, list[dict[str, Any]]] = {}
    pq_by_member: dict[str, list[dict[str, Any]]] = {}
    pq_candidates = [root / "queries.parquet", root.parent / "queries.parquet"]
    pq_path = next((p for p in pq_candidates if p.is_file()), None)
    if pq_path is not None:
        import pyarrow.parquet as pq  # type: ignore

        tbl = pq.read_table(pq_path)
        for row in tbl.to_pylist():
            iid = str(row.get("img_id") or "").strip()
            mname = str(row.get("member_name") or "").strip()
            if iid:
                pq_by_img_id.setdefault(iid, []).append(row)
            if mname:
                pq_by_member.setdefault(mname, []).append(row)
                pq_by_member.setdefault(Path(mname).name, []).append(row)

    imgs_seen = 0
    rows_emitted = 0
    if stats_out is not None:
        stats_out.setdefault("leaks", 0)
        stats_out.setdefault("images_seen", 0)
        stats_out.setdefault("dropped_quality", 0)
    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    for tp in tar_paths:
        if (max_images is not None and imgs_seen >= int(max_images)) or (max_rows is not None and rows_emitted >= int(max_rows)):
            return
        pending_img: dict[str, tuple[bytes, str]] = {}
        pending_meta: dict[str, dict[str, Any]] = {}

        def _flush_key(key: str) -> tuple[str, bytes, int, int, list[NormalizedGroundingSample]] | None:
            nonlocal imgs_seen, rows_emitted
            img_entry = pending_img.pop(key, None)
            meta = pending_meta.pop(key, None) or {}
            if img_entry is None:
                return None
            raw_img, full_member_name = img_entry
            img_id = str(meta.get("img_id") or "").strip()
            q_list = meta.get("queries") or meta.get("elements") or []
            if not q_list:
                if img_id and img_id in pq_by_img_id:
                    q_list = pq_by_img_id[img_id]
                elif full_member_name in pq_by_member:
                    q_list = pq_by_member[full_member_name]
                elif Path(full_member_name).name in pq_by_member:
                    q_list = pq_by_member[Path(full_member_name).name]
            if not q_list:
                return None

            meta_src = str(meta.get("source") or meta.get("source_name") or "").strip()
            first_q_src = str(q_list[0].get("source") or q_list[0].get("source_name") or "").strip() if isinstance(q_list[0], dict) else ""
            default_src = meta_src or first_q_src or "pro_ui_wds"
            meta_tag = str(meta.get("raw_source_tag") or default_src)
            if _is_blocked_source_tag(default_src) or _is_blocked_source_tag(meta_tag):
                if stats_out is not None:
                    stats_out["leaks"] += 1
                return None
            if any(bad in default_src.lower() for bad in EXCLUDED_CLOSED_MODEL_SPLIT_SUBSTRINGS):
                raise ValueError(f"POLICY VIOLATION: WDS shard entry carries excluded source {default_src!r}")
            try:
                with Image.open(io.BytesIO(raw_img)) as im:
                    rgb = im.convert("RGB")
                    ow, oh = rgb.size
                    sha = compute_image_sha256(rgb)
                    if leakage_idx is not None:
                        leaked, _ = leakage_idx.check_sample(
                            image=rgb,
                            filename=str(meta.get("filename") or full_member_name or key),
                            raw_source_tag=meta_tag,
                            sha256=sha,
                        )
                        if leaked:
                            if stats_out is not None:
                                stats_out["leaks"] += 1
                            return None
                    samples: list[NormalizedGroundingSample] = []
                    for q in q_list:
                        if not isinstance(q, dict):
                            continue
                        if q.get("is_present") is False:
                            continue
                        q_src = str(q.get("source") or q.get("source_name") or default_src).strip()
                        q_tag = str(q.get("raw_source_tag") or q_src)
                        if _is_blocked_source_tag(q_src) or _is_blocked_source_tag(q_tag):
                            if stats_out is not None:
                                stats_out["leaks"] += 1
                            continue
                        if any(bad in q_src.lower() for bad in EXCLUDED_CLOSED_MODEL_SPLIT_SUBSTRINGS):
                            raise ValueError(f"POLICY VIOLATION: WDS query carries excluded source {q_src!r}")
                        inst = str(q.get("instruction") or "").strip()
                        if not inst:
                            continue
                        if "bbox_norm1000" in q and isinstance(q["bbox_norm1000"], (list, tuple)) and len(q["bbox_norm1000"]) == 4:
                            bn = [float(v) for v in q["bbox_norm1000"]]
                            bw_px = (bn[2] - bn[0]) / 1000.0 * ow
                            bh_px = (bn[3] - bn[1]) / 1000.0 * oh
                        elif "bbox_xyxy" in q and isinstance(q["bbox_xyxy"], (list, tuple)) and len(q["bbox_xyxy"]) == 4:
                            x0, y0, x1, y1 = [float(v) for v in q["bbox_xyxy"]]
                            bw_px, bh_px = x1 - x0, y1 - y0
                            bn = [x0 / ow * 1000.0, y0 / oh * 1000.0, x1 / ow * 1000.0, y1 / oh * 1000.0]
                        elif "bbox_px" in q and isinstance(q["bbox_px"], (list, tuple)) and len(q["bbox_px"]) == 4:
                            x0, y0, x1, y1 = [float(v) for v in q["bbox_px"]]
                            bw_px, bh_px = x1 - x0, y1 - y0
                            bn = [x0 / ow * 1000.0, y0 / oh * 1000.0, x1 / ow * 1000.0, y1 / oh * 1000.0]
                        elif "bbox" in q and isinstance(q["bbox"], (list, tuple)) and len(q["bbox"]) == 4:
                            x0, y0, x1, y1 = [float(v) for v in q["bbox"]]
                            if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.01:
                                bn = [x0 * 1000.0, y0 * 1000.0, x1 * 1000.0, y1 * 1000.0]
                                bw_px = (x1 - x0) * ow
                                bh_px = (y1 - y0) * oh
                            else:
                                bw_px, bh_px = x1 - x0, y1 - y0
                                bn = [x0 / ow * 1000.0, y0 / oh * 1000.0, x1 / ow * 1000.0, y1 / oh * 1000.0]
                        else:
                            continue
                        if bw_px < float(min_side_px) or bh_px < float(min_side_px):
                            if stats_out is not None:
                                stats_out["dropped_quality"] += 1
                            continue
                        if (bw_px * bh_px) / float(max(ow * oh, 1)) > float(max_area_frac):
                            if stats_out is not None:
                                stats_out["dropped_quality"] += 1
                            continue
                        if min_crop_rgb_std > 0.0 and _bbox_crop_rgb_std(rgb, bn) < float(min_crop_rgb_std):
                            if stats_out is not None:
                                stats_out["dropped_quality"] += 1
                            continue
                        if not inst or "[root]" in inst.lower():
                            if stats_out is not None:
                                stats_out["dropped_quality"] += 1
                            continue
                        s = _make_sample(
                            instruction=inst,
                            bbox_norm1000=bn,
                            orig_w=ow,
                            orig_h=oh,
                            source_name=q_src,
                            filename=str(meta.get("filename") or full_member_name or key),
                            raw_source_tag=q_tag,
                            ui_type=str(q.get("elem_type") or q.get("ui_type") or ""),
                            platform=str(q.get("platform") or meta.get("platform") or "desktop"),
                            is_point_only=bool(q.get("is_point_only", False)),
                        )
                        if s is not None:
                            samples.append(s)
                    # Audit #3 P1-3: deduplicate (image, instruction.lower()); drop ambiguous multi-box duplicates!
                    if len(samples) > 1:
                        by_inst: dict[str, list[NormalizedGroundingSample]] = {}
                        for _s in samples:
                            by_inst.setdefault(_s.instruction.strip().lower(), []).append(_s)
                        deduped: list[NormalizedGroundingSample] = []
                        for _grp in by_inst.values():
                            if len(_grp) == 1:
                                deduped.append(_grp[0])
                            else:
                                b0 = _grp[0].bbox_norm1000
                                same_box = all(
                                    max(abs(g.bbox_norm1000[j] - b0[j]) for j in range(4)) <= 5.0
                                    for g in _grp[1:]
                                )
                                if same_box:
                                    deduped.append(_grp[0])
                                elif stats_out is not None:
                                    stats_out["dropped_quality"] += len(_grp)
                        samples = deduped
                    if not samples:
                        return None
                    imgs_seen += 1
                    rows_emitted += len(samples)
                    if stats_out is not None:
                        stats_out["images_seen"] = imgs_seen
                    return sha, raw_img, ow, oh, samples
            except ValueError:
                raise
            except Exception as exc:
                if stats_out is not None:
                    stats_out["dropped_quality"] = int(stats_out.get("dropped_quality", 0)) + 1
                print(f"[wds_and_zip] WARNING dropping WDS member {key!r} due to {type(exc).__name__}: {exc}", flush=True)
                return None

        with tarfile.open(tp, "r:") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = member.name.replace("\\", "/")
                while name.startswith("./"):
                    name = name[2:]
                name = name.lstrip("/")
                p = Path(name)
                ext = p.suffix.lower()
                key = str(p.with_suffix(""))
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                payload = fh.read()
                if ext in img_exts:
                    pending_img[key] = (payload, name)
                elif ext == ".json":
                    try:
                        parsed = json.loads(payload.decode("utf-8"))
                        if isinstance(parsed, dict):
                            pending_meta[key] = parsed
                    except Exception:
                        continue
                if key in pending_img and key in pending_meta:
                    item = _flush_key(key)
                    if item is not None:
                        yield item
                        if (max_images is not None and imgs_seen >= int(max_images)) or (max_rows is not None and rows_emitted >= int(max_rows)):
                            return
            # Flush any remaining image-only members backed by sibling queries.parquet.
            for key in list(pending_img.keys()):
                item = _flush_key(key)
                if item is not None:
                    yield item
                    if (max_images is not None and imgs_seen >= int(max_images)) or (max_rows is not None and rows_emitted >= int(max_rows)):
                        return


