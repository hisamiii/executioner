"""Zero-leakage perceptual/cryptographic hashing, eval guard, and stratified split."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from stage_a.data_types import *  # noqa: F401,F403
from stage_a.data_types import _is_blocked_source_tag  # noqa: F401

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def compute_image_sha256(image: Image.Image | bytes) -> str:
    """Compute SHA256 digest over raw PNG/file bytes or canonical RGB pixel bytes."""
    if isinstance(image, (bytes, bytearray)):
        return hashlib.sha256(image).hexdigest()
    rgb = image.convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.width}x{rgb.height}:".encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def compute_dhash64(image: Image.Image) -> int:
    """Compute 64-bit horizontal gradient difference hash (perceptual dedup)."""
    gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    out = 0
    for i, b in enumerate(bits):
        if b:
            out |= 1 << i
    return out


def compute_vdhash64(image: Image.Image) -> int:
    """Compute 64-bit vertical gradient difference hash (perceptual dedup)."""
    gray = image.convert("L").resize((8, 9), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[1:, :] > arr[:-1, :]
    bits = diff.flatten()
    out = 0
    for i, b in enumerate(bits):
        if b:
            out |= 1 << i
    return out


def compute_ahash64(image: Image.Image) -> int:
    """Compute 64-bit average luminance hash (perceptual dedup)."""
    gray = image.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    mean = float(arr.mean())
    bits = (arr >= mean).flatten()
    out = 0
    for i, b in enumerate(bits):
        if b:
            out |= 1 << i
    return out


@functools.lru_cache(maxsize=1)
def _dct_matrix_32() -> np.ndarray:
    """Orthonormal 32x32 DCT-II basis matrix (no scipy dependency)."""
    n = 32
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(math.pi * (i + 0.5) * k / float(n))
    mat[0, :] *= math.sqrt(1.0 / float(n))
    mat[1:, :] *= math.sqrt(2.0 / float(n))
    return mat


def compute_phash64(image: Image.Image) -> int:
    """Compute 64-bit DCT perceptual hash (32x32 -> top-left 8x8 low-frequency block)."""
    gray = image.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float64)
    c = _dct_matrix_32()
    dct = (c @ arr) @ c.T
    low = dct[:8, :8].flatten()
    med = float(np.median(low[1:])) if low.size > 1 else float(low[0])
    bits = low > med
    out = 0
    for i, b in enumerate(bits):
        if b:
            out |= 1 << i
    return out


def _hash4_from_gray_u8(gray_img: Image.Image) -> tuple[int, int, int, int]:
    """Compute (h_dhash64, v_dhash64, phash64, ahash64) from a small grayscale PIL image."""
    # h-dhash (9x8)
    arr_h = np.asarray(gray_img.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits_h = (arr_h[:, 1:] > arr_h[:, :-1]).flatten()
    dh = int(np.packbits(bits_h, bitorder="little").view(np.uint64)[0])
    # v-dhash (8x9)
    arr_v = np.asarray(gray_img.resize((8, 9), Image.Resampling.BILINEAR), dtype=np.int16)
    bits_v = (arr_v[1:, :] > arr_v[:-1, :]).flatten()
    vd = int(np.packbits(bits_v, bitorder="little").view(np.uint64)[0])
    # phash (32x32 -> top-left 8x8 DCT)
    g32 = gray_img if gray_img.size == (32, 32) else gray_img.resize((32, 32), Image.Resampling.BILINEAR)
    arr_p = np.asarray(g32, dtype=np.float64)
    c = _dct_matrix_32()
    dct = (c @ arr_p) @ c.T
    low = dct[:8, :8].flatten()
    med = float(np.median(low[1:])) if low.size > 1 else float(low[0])
    bits_p = low > med
    ph = int(np.packbits(bits_p, bitorder="little").view(np.uint64)[0])
    # ahash (8x8)
    arr_a = np.asarray(gray_img.resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32)
    bits_a = (arr_a >= float(arr_a.mean())).flatten()
    ah = int(np.packbits(bits_a, bitorder="little").view(np.uint64)[0])
    return dh, vd, ph, ah


def compute_image_hashes_fast(
    image: Image.Image | bytes,
    min_quadrant_dim: int = 32,
) -> tuple[tuple[int, int, int, int], list[tuple[int, int, int, int, float]], float, tuple[int, int]]:
    """Single-thumbnail fast perceptual hash extractor for full image + 4 quadrants.

    Downsamples ONCE to a 64x64 grayscale thumbnail (uses libjpeg DCT draft decode when given
    raw JPEG bytes!) and computes all full + quadrant (dhash, vdhash, phash, ahash) from that
    single thumbnail. Returns `(full_h4, quad_h4_with_std, full_std, (orig_w, orig_h))`.
    """
    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(image)) as im:
            ow, oh = im.size
            if im.format == "JPEG":
                im.draft("L", (128, 128))
            thumb64 = im.convert("L").resize((64, 64), Image.Resampling.BOX)
    else:
        ow, oh = image.size
        thumb64 = image.convert("L").resize((64, 64), Image.Resampling.BOX)

    g64 = np.asarray(thumb64, dtype=np.uint8)
    full_std = float(g64.std())
    full_h4 = _hash4_from_gray_u8(thumb64)
    quads: list[tuple[int, int, int, int, float]] = []
    if min(ow, oh) >= int(min_quadrant_dim):
        for y0, x0 in ((0, 0), (0, 32), (32, 0), (32, 32)):
            sl = g64[y0 : y0 + 32, x0 : x0 + 32]
            q_std = float(sl.std())
            q_im = Image.fromarray(sl, mode="L")
            q_dh, q_vd, q_ph, q_ah = _hash4_from_gray_u8(q_im)
            quads.append((q_dh, q_vd, q_ph, q_ah, q_std))
    return full_h4, quads, full_std, (ow, oh)


def _hash_is_informative(h: int, min_pop: int = 8, max_pop: int = 56) -> bool:
    """Reject near-constant sparse hashes (e.g. uniform dark UI panels) that cause FP collisions."""
    pc = (int(h) & ((1 << 64) - 1)).bit_count()
    return min_pop <= pc <= max_pop


def compute_quadrant_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Return 4 quadrant boxes (TL, TR, BL, BR) for crop-invariant eval leakage dedup."""
    w, h = int(width), int(height)
    if w < 32 or h < 32:
        return []
    mx = w // 2
    my = h // 2
    return [
        (0, 0, mx, my),
        (mx, 0, w, my),
        (0, my, mx, h),
        (mx, my, w, h),
    ]


def compute_image_3hash(image: Image.Image) -> tuple[int, int, int]:
    """Compute (h_dhash64, v_dhash64, phash64) on a raw uncropped RGB image."""
    full_h4, _quads, _std, _wh = compute_image_hashes_fast(image)
    return full_h4[0], full_h4[1], full_h4[2]


def compute_quadrant_hashes(image: Image.Image) -> tuple[list[int], list[int], list[int]]:
    """Compute (dhashes, phashes, ahashes) across the 4 quadrants of a raw RGB image."""
    _full_h4, quads, _std, _wh = compute_image_hashes_fast(image)
    return [q[0] for q in quads], [q[2] for q in quads], [q[3] for q in quads]


_RE_GENERIC_EVAL_BASENAME = re.compile(
    r"^(?:screen(?:shot)?|img|image|frame|page|capture|sample|pic)?[_-]?\d+\.(?:png|jpe?g|webp|bmp)$",
    re.IGNORECASE,
)
_GENERIC_EVAL_BASENAMES: frozenset[str] = frozenset({
    "screenshot.png",
    "screen.png",
    "image.png",
    "img.png",
    "frame.png",
    "page.png",
    "test.png",
    "screenshot.jpg",
    "screen.jpg",
    "image.jpg",
})


def is_generic_filename(basename: str) -> bool:
    bn = (basename or "").strip().lower()
    if not bn:
        return False
    return (bn in _GENERIC_EVAL_BASENAMES) or bool(_RE_GENERIC_EVAL_BASENAME.match(bn))


def normalize_parent_filename(value: str) -> str:
    """Normalize a path to `parent/basename` when a parent directory is present."""
    v = (value or "").strip().lower().replace("\\", "/")
    if not v:
        return ""
    if "://" in v:
        parsed = urlparse(v)
        v = parsed.path or parsed.netloc
    parts = [p for p in v.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}"
    return ""


def hamming_distance64(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def normalize_identifier(value: str) -> str:
    """Normalize a filename or URL to a canonical stem for leakage matching."""
    v = (value or "").strip().lower()
    if not v:
        return ""
    if "://" in v:
        parsed = urlparse(v)
        v = parsed.path or parsed.netloc
    v = v.replace("\\", "/")
    base = v.rsplit("/", 1)[-1]
    return base


class ZeroLeakageIndex:
    """Tracks held-out eval images/identifiers (v2: single-thumbnail multi-hash consensus + quadrant dedup).

    Backward-compatible with v1 eval_leakage_index.json files:
    - For v2 paired entries `(dh, vd, ph, ah)`, requires multi-hash consensus:
      `(d_dh <= t_dh AND d_vd <= t_vd) OR (d_ph <= t_ph AND (d_dh <= t_dh OR d_vd <= t_vd))`
      with low-entropy guards on quadrants so dark uniform pro-UI corners never false-positive.
    - For legacy v1-only `dhashes` (no vdhash/phash), disables uncorroborated quadrant matching
      and requires informative popcount `[8, 56]` with `dist <= min(dhash_threshold, 2)`
      (exact `dist == 0` still allowed when `dhash_threshold == 0`).
    - Setting `dhash_threshold < 0` disables all perceptual checks (exact SHA256/name mode).
    """

    def __init__(
        self,
        dhash_threshold: int = 6,
        vdhash_threshold: int | None = None,
        phash_threshold: int | None = None,
        ahash_threshold: int | None = None,
        quadrant_dhash_threshold: int | None = None,
        quadrant_phash_threshold: int | None = None,
        quadrant_ahash_threshold: int | None = None,
        min_quad_std: float = 8.0,
        version: int = 2,
    ) -> None:
        self.version = int(version)
        self.dhash_threshold = int(dhash_threshold)
        self.min_quad_std = float(min_quad_std)
        if self.dhash_threshold < 0:
            self.vdhash_threshold = -1 if vdhash_threshold is None else int(vdhash_threshold)
            self.phash_threshold = -1 if phash_threshold is None else int(phash_threshold)
            self.ahash_threshold = -1 if ahash_threshold is None else int(ahash_threshold)
            self.quadrant_dhash_threshold = -1 if quadrant_dhash_threshold is None else int(quadrant_dhash_threshold)
            self.quadrant_phash_threshold = -1 if quadrant_phash_threshold is None else int(quadrant_phash_threshold)
            self.quadrant_ahash_threshold = -1 if quadrant_ahash_threshold is None else int(quadrant_ahash_threshold)
        else:
            self.vdhash_threshold = 6 if vdhash_threshold is None else int(vdhash_threshold)
            self.phash_threshold = 8 if phash_threshold is None else int(phash_threshold)
            self.ahash_threshold = 6 if ahash_threshold is None else int(ahash_threshold)
            self.quadrant_dhash_threshold = 4 if quadrant_dhash_threshold is None else int(quadrant_dhash_threshold)
            self.quadrant_phash_threshold = 6 if quadrant_phash_threshold is None else int(quadrant_phash_threshold)
            self.quadrant_ahash_threshold = 4 if quadrant_ahash_threshold is None else int(quadrant_ahash_threshold)

        self.sha256_set: set[str] = set()
        # Unique legacy/display lists (kept deduplicated for v1/v2 compatibility & diagnostics)
        self.dhashes: list[int] = []
        self._dhash_seen: set[int] = set()
        self._dhashes_u64: np.ndarray = np.empty(0, dtype=np.uint64)
        self._dhash_dirty = False

        self.vdhashes: list[int] = []
        self._vdhash_seen: set[int] = set()
        self._vdhashes_u64: np.ndarray = np.empty(0, dtype=np.uint64)
        self._vdhash_dirty = False

        self.phashes: list[int] = []
        self._phash_seen: set[int] = set()
        self._phashes_u64: np.ndarray = np.empty(0, dtype=np.uint64)
        self._phash_dirty = False

        self.ahashes: list[int] = []
        self._ahash_seen: set[int] = set()
        self._ahashes_u64: np.ndarray = np.empty(0, dtype=np.uint64)
        self._ahash_dirty = False

        self.quadrant_dhashes: list[int] = []
        self._qdhash_seen: set[int] = set()
        self.quadrant_vdhashes: list[int] = []
        self._qvdhash_seen: set[int] = set()
        self.quadrant_phashes: list[int] = []
        self._qphash_seen: set[int] = set()
        self.quadrant_ahashes: list[int] = []
        self._qahash_seen: set[int] = set()

        # Aligned paired 4-hash tuples for multi-hash consensus (eliminates cross-image mixups!)
        self.full_tuples: list[tuple[int, int, int, int]] = []
        self._full_tuple_seen: set[tuple[int, int, int, int]] = set()
        self._ft_arr: np.ndarray = np.empty((0, 4), dtype=np.uint64)
        self._ft_dirty = False

        self.quad_tuples: list[tuple[int, int, int, int]] = []
        self._quad_tuple_seen: set[tuple[int, int, int, int]] = set()
        self._qt_arr: np.ndarray = np.empty((0, 4), dtype=np.uint64)
        self._qt_dirty = False

        self.filenames: set[str] = set()
        self.parent_filenames: set[str] = set()
        self.urls: set[str] = set()

    @staticmethod
    def _append_unique_u64(val: int, lst: list[int], seen: set[int]) -> bool:
        v = int(val) & ((1 << 64) - 1)
        if v in seen:
            return False
        seen.add(v)
        lst.append(v)
        return True

    @staticmethod
    def _hamming_u64_vec(arr: np.ndarray, query_hash: int) -> np.ndarray:
        a = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        xor = np.bitwise_xor(a, np.uint64(int(query_hash) & ((1 << 64) - 1)))
        return _POPCOUNT_LUT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)

    @classmethod
    def _min_dist_u64(cls, arr: np.ndarray, query_hash: int) -> int:
        if arr.size == 0:
            return 65
        return int(cls._hamming_u64_vec(arr, query_hash).min())

    def _sync_dhash_array(self) -> np.ndarray:
        if self._dhash_dirty or self._dhashes_u64.size != len(self.dhashes):
            self._dhashes_u64 = np.asarray(self.dhashes, dtype=np.uint64)
            self._dhash_dirty = False
        return self._dhashes_u64

    def _sync_array(self, attr_list: str, attr_arr: str, attr_dirty: str) -> np.ndarray:
        lst = getattr(self, attr_list)
        arr = getattr(self, attr_arr)
        dirty = getattr(self, attr_dirty)
        if dirty or arr.size != len(lst):
            arr = np.asarray(lst, dtype=np.uint64)
            setattr(self, attr_arr, arr)
            setattr(self, attr_dirty, False)
        return arr

    def _sync_tuple_array(self, attr_list: str, attr_arr: str, attr_dirty: str) -> np.ndarray:
        lst = getattr(self, attr_list)
        arr = getattr(self, attr_arr)
        dirty = getattr(self, attr_dirty)
        if dirty or arr.shape[0] != len(lst):
            if lst:
                arr = np.asarray(lst, dtype=np.uint64).reshape(-1, 4)
            else:
                arr = np.empty((0, 4), dtype=np.uint64)
            setattr(self, attr_arr, arr)
            setattr(self, attr_dirty, False)
        return arr

    def _add_full_tuple(self, dh: int, vd: int, ph: int, ah: int) -> None:
        m = (1 << 64) - 1
        tup = (int(dh) & m, int(vd) & m, int(ph) & m, int(ah) & m)
        if tup not in self._full_tuple_seen:
            self._full_tuple_seen.add(tup)
            self.full_tuples.append(tup)
            self._ft_dirty = True

    def _add_quad_tuple(self, dh: int, vd: int, ph: int, ah: int) -> None:
        m = (1 << 64) - 1
        tup = (int(dh) & m, int(vd) & m, int(ph) & m, int(ah) & m)
        if tup not in self._quad_tuple_seen:
            self._quad_tuple_seen.add(tup)
            self.quad_tuples.append(tup)
            self._qt_dirty = True

    def _consensus_match(
        self,
        table: np.ndarray,
        cand_h4: tuple[int, int, int, int],
        t_dh: int,
        t_vd: int,
        t_ph: int,
        require_informative: bool = True,
    ) -> tuple[bool, int, int, int]:
        """Vectorized multi-hash consensus against aligned [N, 4] `(dh, vd, ph, ah)` table."""
        if table.shape[0] == 0:
            return False, 65, 65, 65
        c_dh, c_vd, c_ph, _c_ah = cand_h4
        dh_inf = _hash_is_informative(c_dh)
        vd_inf = _hash_is_informative(c_vd)
        ph_inf = _hash_is_informative(c_ph)
        if require_informative and sum((dh_inf, vd_inf, ph_inf)) < 2:
            return False, 65, 65, 65
        col_dh = np.ascontiguousarray(table[:, 0])
        col_vd = np.ascontiguousarray(table[:, 1])
        col_ph = np.ascontiguousarray(table[:, 2])
        d_dh = self._hamming_u64_vec(col_dh, c_dh)
        d_vd = self._hamming_u64_vec(col_vd, c_vd)
        d_ph = self._hamming_u64_vec(col_ph, c_ph)
        cond = np.zeros(table.shape[0], dtype=bool)
        if t_dh >= 0 and t_vd >= 0 and (not require_informative or (dh_inf and vd_inf)):
            dh_vd_match = (d_dh <= t_dh) & (d_vd <= t_vd)
            if t_ph >= 0 and (not require_informative or ph_inf):
                # Guard against correlated dark-layout dHash+vdHash collisions when DCT pHash strongly disagrees.
                dh_vd_match &= d_ph <= max(int(t_ph) + 8, 16)
            cond |= dh_vd_match
        if t_ph >= 0 and (not require_informative or ph_inf):
            if t_dh >= 0 and (not require_informative or dh_inf):
                cond |= (d_ph <= t_ph) & (d_dh <= t_dh)
            if t_vd >= 0 and (not require_informative or vd_inf):
                cond |= (d_ph <= t_ph) & (d_vd <= t_vd)
        if require_informative:
            # Also require each matched ref entry to have informative hashes (prevents all-zero dark hits)
            r_pop_dh = _POPCOUNT_LUT[col_dh.view(np.uint8).reshape(-1, 8)].sum(axis=1)
            r_pop_vd = _POPCOUNT_LUT[col_vd.view(np.uint8).reshape(-1, 8)].sum(axis=1)
            r_pop_ph = _POPCOUNT_LUT[col_ph.view(np.uint8).reshape(-1, 8)].sum(axis=1)
            ref_ok = (
                ((r_pop_dh >= 8) & (r_pop_dh <= 56)).astype(np.int32)
                + ((r_pop_vd >= 8) & (r_pop_vd <= 56)).astype(np.int32)
                + ((r_pop_ph >= 8) & (r_pop_ph <= 56)).astype(np.int32)
            ) >= 2
            cond &= ref_ok
        hits = np.flatnonzero(cond)
        if hits.size == 0:
            return False, 65, 65, 65
        i0 = int(hits[0])
        return True, int(d_dh[i0]), int(d_vd[i0]), int(d_ph[i0])

    def min_dhash_distance(self, query_dhash: int) -> int:
        """Vectorized uint64 Hamming distance via byte popcount LUT."""
        return self._min_dist_u64(self._sync_dhash_array(), query_dhash)

    def min_vdhash_distance(self, query_hash: int) -> int:
        return self._min_dist_u64(self._sync_array("vdhashes", "_vdhashes_u64", "_vdhash_dirty"), query_hash)

    def min_phash_distance(self, query_hash: int) -> int:
        return self._min_dist_u64(self._sync_array("phashes", "_phashes_u64", "_phash_dirty"), query_hash)

    def min_ahash_distance(self, query_hash: int) -> int:
        return self._min_dist_u64(self._sync_array("ahashes", "_ahashes_u64", "_ahash_dirty"), query_hash)

    def add_eval_item(
        self,
        image: Image.Image | bytes | None = None,
        filename: str = "",
        url: str = "",
        sha256: str | None = None,
        dhash: int | None = None,
        vdhash: int | None = None,
        phash: int | None = None,
        ahash: int | None = None,
        quadrant_dhashes: Sequence[int] | None = None,
        quadrant_vdhashes: Sequence[int] | None = None,
        quadrant_phashes: Sequence[int] | None = None,
        quadrant_ahashes: Sequence[int] | None = None,
        quad_tuples: Sequence[tuple[int, int, int, int]] | None = None,
    ) -> None:
        if sha256:
            self.sha256_set.add(sha256)
        if dhash is not None and self._append_unique_u64(dhash, self.dhashes, self._dhash_seen):
            self._dhash_dirty = True
        if vdhash is not None and self._append_unique_u64(vdhash, self.vdhashes, self._vdhash_seen):
            self._vdhash_dirty = True
        if phash is not None and self._append_unique_u64(phash, self.phashes, self._phash_seen):
            self._phash_dirty = True
        if ahash is not None and self._append_unique_u64(ahash, self.ahashes, self._ahash_seen):
            self._ahash_dirty = True
        if dhash is not None and vdhash is not None and phash is not None:
            self._add_full_tuple(dhash, vdhash, phash, 0 if ahash is None else ahash)
        if quadrant_dhashes:
            for qh in quadrant_dhashes:
                self._append_unique_u64(qh, self.quadrant_dhashes, self._qdhash_seen)
        if quadrant_vdhashes:
            for qh in quadrant_vdhashes:
                self._append_unique_u64(qh, self.quadrant_vdhashes, self._qvdhash_seen)
        if quadrant_phashes:
            for qh in quadrant_phashes:
                self._append_unique_u64(qh, self.quadrant_phashes, self._qphash_seen)
        if quadrant_ahashes:
            for qh in quadrant_ahashes:
                self._append_unique_u64(qh, self.quadrant_ahashes, self._qahash_seen)
        if quad_tuples:
            for qt in quad_tuples:
                if len(qt) == 4:
                    q_dh, q_vd, q_ph, q_ah = qt
                    self._add_quad_tuple(q_dh, q_vd, q_ph, q_ah)
                    self._append_unique_u64(q_dh, self.quadrant_dhashes, self._qdhash_seen)
                    self._append_unique_u64(q_vd, self.quadrant_vdhashes, self._qvdhash_seen)
                    self._append_unique_u64(q_ph, self.quadrant_phashes, self._qphash_seen)
                    self._append_unique_u64(q_ah, self.quadrant_ahashes, self._qahash_seen)

        if image is not None:
            if not sha256:
                pil_img = image if isinstance(image, Image.Image) else Image.open(io.BytesIO(image))
                rgb = pil_img.convert("RGB")
                self.sha256_set.add(compute_image_sha256(rgb))
                src_for_hash: Image.Image | bytes = rgb
            else:
                src_for_hash = image
            full_h4, quads, _full_std, _wh = compute_image_hashes_fast(src_for_hash)
            f_dh, f_vd, f_ph, f_ah = full_h4
            if dhash is None and self._append_unique_u64(f_dh, self.dhashes, self._dhash_seen):
                self._dhash_dirty = True
            if vdhash is None and self._append_unique_u64(f_vd, self.vdhashes, self._vdhash_seen):
                self._vdhash_dirty = True
            if phash is None and self._append_unique_u64(f_ph, self.phashes, self._phash_seen):
                self._phash_dirty = True
            if ahash is None and self._append_unique_u64(f_ah, self.ahashes, self._ahash_seen):
                self._ahash_dirty = True
            self._add_full_tuple(
                f_dh if dhash is None else dhash,
                f_vd if vdhash is None else vdhash,
                f_ph if phash is None else phash,
                f_ah if ahash is None else ahash,
            )
            if quad_tuples is None and quadrant_dhashes is None and quadrant_phashes is None and quadrant_ahashes is None:
                for q_dh, q_vd, q_ph, q_ah, q_std in quads:
                    if q_std < self.min_quad_std:
                        continue
                    inf_cnt = (
                        int(_hash_is_informative(q_dh))
                        + int(_hash_is_informative(q_vd))
                        + int(_hash_is_informative(q_ph))
                    )
                    if inf_cnt < 2:
                        continue
                    self._add_quad_tuple(q_dh, q_vd, q_ph, q_ah)
                    self._append_unique_u64(q_dh, self.quadrant_dhashes, self._qdhash_seen)
                    self._append_unique_u64(q_vd, self.quadrant_vdhashes, self._qvdhash_seen)
                    self._append_unique_u64(q_ph, self.quadrant_phashes, self._qphash_seen)
                    self._append_unique_u64(q_ah, self.quadrant_ahashes, self._qahash_seen)

        fn = normalize_identifier(filename)
        pfn = normalize_parent_filename(filename)
        if fn:
            if is_generic_filename(fn) and pfn:
                self.parent_filenames.add(pfn)
            else:
                self.filenames.add(fn)
                if pfn:
                    self.parent_filenames.add(pfn)
        un = normalize_identifier(url)
        if un:
            self.urls.add(un)

    def add_eval_sample(self, sample: NormalizedGroundingSample) -> None:
        self.add_eval_item(image=sample.image, filename=sample.filename, url=sample.url)

    def is_empty(self) -> bool:
        return not (
            self.sha256_set
            or self.dhashes
            or self.vdhashes
            or self.phashes
            or self.ahashes
            or self.full_tuples
            or self.quad_tuples
            or self.quadrant_dhashes
            or self.quadrant_phashes
            or self.quadrant_ahashes
            or self.filenames
            or self.parent_filenames
            or self.urls
        )

    def check_sample(
        self,
        image: Image.Image | bytes | None = None,
        filename: str = "",
        url: str = "",
        raw_source_tag: str = "",
        sha256: str | None = None,
    ) -> tuple[bool, str]:
        """Return (is_leaked, reason)."""
        if _is_blocked_source_tag(raw_source_tag):
            return True, f"blocked_source_tag:{raw_source_tag}"
        fn = normalize_identifier(filename)
        pfn = normalize_parent_filename(filename)
        if fn:
            if is_generic_filename(fn):
                if pfn and pfn in self.parent_filenames:
                    return True, f"parent_filename_match:{pfn}"
                if fn in self.filenames:
                    return True, f"filename_match:{fn}"
            else:
                if fn in self.filenames:
                    return True, f"filename_match:{fn}"
                if pfn and pfn in self.parent_filenames:
                    return True, f"parent_filename_match:{pfn}"
        un = normalize_identifier(url)
        if un and un in self.urls:
            return True, f"url_match:{un}"
        if sha256 is not None and sha256 in self.sha256_set:
            return True, f"sha256_match:{sha256[:12]}"
        if image is not None:
            if sha256 is None:
                pil_img = image if isinstance(image, Image.Image) else Image.open(io.BytesIO(image))
                rgb = pil_img.convert("RGB")
                sha = compute_image_sha256(rgb)
                if sha in self.sha256_set:
                    return True, f"sha256_match:{sha[:12]}"
                hash_input: Image.Image | bytes = rgb
            else:
                hash_input = image

            perceptual_on = (
                self.dhash_threshold >= 0
                or self.vdhash_threshold >= 0
                or self.phash_threshold >= 0
                or self.ahash_threshold >= 0
                or self.quadrant_dhash_threshold >= 0
                or self.quadrant_phash_threshold >= 0
                or self.quadrant_ahash_threshold >= 0
            )
            if not perceptual_on:
                return False, ""

            has_v2_full = bool(self.full_tuples)
            has_v2_quad = bool(self.quad_tuples)
            has_v1_dhash_only = (not has_v2_full) and bool(self.dhashes)
            has_ahash_only = (
                self.ahash_threshold >= 0
                and bool(self.ahashes)
                and (self.dhash_threshold < 0 and self.vdhash_threshold < 0 and self.phash_threshold < 0)
            )
            has_quad_ahash_only = (
                self.quadrant_ahash_threshold >= 0
                and bool(self.quadrant_ahashes)
                and (self.quadrant_dhash_threshold < 0 and self.quadrant_phash_threshold < 0)
            )
            if not (has_v2_full or has_v2_quad or has_v1_dhash_only or has_ahash_only or has_quad_ahash_only):
                return False, ""

            full_h4, cand_quads, full_std, wh = compute_image_hashes_fast(hash_input)

            # 1. Paired v2 multi-hash consensus (full vs full)
            if has_v2_full:
                ft_arr = self._sync_tuple_array("full_tuples", "_ft_arr", "_ft_dirty")
                matched, d_dh, d_vd, d_ph = self._consensus_match(
                    ft_arr,
                    full_h4,
                    t_dh=self.dhash_threshold,
                    t_vd=self.vdhash_threshold,
                    t_ph=self.phash_threshold,
                    require_informative=(self.dhash_threshold > 0),
                )
                if matched:
                    return True, f"dhash_match:dh={d_dh},vd={d_vd},ph={d_ph}"

            # 1b. Explicit ahash-only mode (when dhash/vdhash/phash are disabled and ahash_threshold >= 0)
            if has_ahash_only:
                c_ah = full_h4[3]
                if self.ahash_threshold == 0:
                    if self.min_ahash_distance(c_ah) == 0:
                        return True, "ahash_match:dist=0"
                elif full_std >= 4.0 and _hash_is_informative(c_ah):
                    min_ah = self.min_ahash_distance(c_ah)
                    if min_ah <= self.ahash_threshold:
                        return True, f"ahash_match:dist={min_ah}"

            # 2. Legacy v1-only dhash fallback (no vdhash/phash to corroborate).
            # Never runs uncorroborated quadrant matching against v1 dhashes!
            if has_v1_dhash_only and self.dhash_threshold >= 0:
                pil_ex = hash_input if isinstance(hash_input, Image.Image) else Image.open(io.BytesIO(hash_input))
                dh_full = compute_dhash64(pil_ex)
                c_dh = full_h4[0]
                if self.dhash_threshold == 0:
                    # Exact match path (check both full-res dhash and 64x64 thumbnail dhash).
                    if self.min_dhash_distance(dh_full) == 0 or self.min_dhash_distance(c_dh) == 0:
                        return True, "dhash_match:dist=0"
                else:
                    if full_std >= 4.0 and (_hash_is_informative(dh_full) or _hash_is_informative(c_dh)):
                        d_arr = self._sync_dhash_array()
                        ref_pop = _POPCOUNT_LUT[d_arr.view(np.uint8).reshape(-1, 8)].sum(axis=1)
                        valid_mask = (ref_pop >= 8) & (ref_pop <= 56)
                        if valid_mask.any():
                            min_d = 65
                            if _hash_is_informative(dh_full):
                                min_d = min(min_d, int(self._hamming_u64_vec(d_arr[valid_mask], dh_full).min()))
                            if _hash_is_informative(c_dh):
                                min_d = min(min_d, int(self._hamming_u64_vec(d_arr[valid_mask], c_dh).min()))
                            if min_d <= min(self.dhash_threshold, 2):
                                return True, f"dhash_match:dist={min_d}"

            # 3. Cropped eval quadrant in train (candidate full vs eval quadrant tuples)
            if has_v2_quad and (self.quadrant_dhash_threshold >= 0 or self.quadrant_phash_threshold >= 0):
                if full_std >= self.min_quad_std:
                    qt_arr = self._sync_tuple_array("quad_tuples", "_qt_arr", "_qt_dirty")
                    matched, d_dh, d_vd, d_ph = self._consensus_match(
                        qt_arr,
                        full_h4,
                        t_dh=self.quadrant_dhash_threshold,
                        t_vd=self.quadrant_dhash_threshold,
                        t_ph=self.quadrant_phash_threshold,
                        require_informative=True,
                    )
                    if matched:
                        return True, f"quadrant_match:dh={d_dh},vd={d_vd},ph={d_ph}"
            if has_quad_ahash_only and full_std >= self.min_quad_std:
                c_ah = full_h4[3]
                if self.quadrant_ahash_threshold == 0 or _hash_is_informative(c_ah):
                    q_ah_arr = np.asarray(self.quadrant_ahashes, dtype=np.uint64)
                    min_qah = self._min_dist_u64(q_ah_arr, c_ah)
                    if min_qah <= self.quadrant_ahash_threshold:
                        return True, f"quadrant_ahash_match:dist={min_qah}"

            # 4. Eval image is a cropped quadrant of train (candidate quadrants vs eval v2 full tuples)
            if has_v2_full and min(wh) >= 64 and (self.quadrant_dhash_threshold >= 0 or self.quadrant_phash_threshold >= 0):
                ft_arr = self._sync_tuple_array("full_tuples", "_ft_arr", "_ft_dirty")
                for q_dh, q_vd, q_ph, q_ah, q_std in cand_quads:
                    if q_std < self.min_quad_std:
                        continue
                    matched, d_dh, d_vd, d_ph = self._consensus_match(
                        ft_arr,
                        (q_dh, q_vd, q_ph, q_ah),
                        t_dh=self.quadrant_dhash_threshold,
                        t_vd=self.quadrant_dhash_threshold,
                        t_ph=self.quadrant_phash_threshold,
                        require_informative=True,
                    )
                    if matched:
                        return True, f"cand_quadrant_match:dh={d_dh},vd={d_vd},ph={d_ph}"
        return False, ""

    def filter_samples(
        self,
        samples: Iterable[NormalizedGroundingSample],
        strict: bool = False,
    ) -> tuple[list[NormalizedGroundingSample], list[dict[str, str]]]:
        """Filter out leaked samples, or raise ValueError immediately when strict=True."""
        kept: list[NormalizedGroundingSample] = []
        dropped: list[dict[str, str]] = []
        for s in samples:
            leaked, reason = self.check_sample(
                image=s.image,
                filename=s.filename,
                url=s.url,
                raw_source_tag=s.raw_source_tag,
            )
            if leaked:
                rec = {"source": s.source_name, "filename": s.filename, "reason": reason}
                dropped.append(rec)
                if strict:
                    raise ValueError(f"ZERO-LEAKAGE VIOLATION detected: {rec}")
            else:
                kept.append(s)
        return kept, dropped

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "dhash_threshold": self.dhash_threshold,
            "vdhash_threshold": self.vdhash_threshold,
            "phash_threshold": self.phash_threshold,
            "ahash_threshold": self.ahash_threshold,
            "quadrant_dhash_threshold": self.quadrant_dhash_threshold,
            "quadrant_phash_threshold": self.quadrant_phash_threshold,
            "quadrant_ahash_threshold": self.quadrant_ahash_threshold,
            "min_quad_std": self.min_quad_std,
            "sha256_set": sorted(self.sha256_set),
            "dhashes": self.dhashes,
            "vdhashes": self.vdhashes,
            "phashes": self.phashes,
            "ahashes": self.ahashes,
            "quadrant_dhashes": self.quadrant_dhashes,
            "quadrant_vdhashes": self.quadrant_vdhashes,
            "quadrant_phashes": self.quadrant_phashes,
            "quadrant_ahashes": self.quadrant_ahashes,
            "full_tuples": [list(t) for t in self.full_tuples],
            "quad_tuples": [list(t) for t in self.quad_tuples],
            "filenames": sorted(self.filenames),
            "parent_filenames": sorted(self.parent_filenames),
            "urls": sorted(self.urls),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ZeroLeakageIndex":
        data = json.loads(path.read_text(encoding="utf-8"))
        idx = cls(
            dhash_threshold=int(data.get("dhash_threshold", 6)),
            vdhash_threshold=data.get("vdhash_threshold"),
            phash_threshold=data.get("phash_threshold"),
            ahash_threshold=data.get("ahash_threshold"),
            quadrant_dhash_threshold=data.get("quadrant_dhash_threshold"),
            quadrant_phash_threshold=data.get("quadrant_phash_threshold"),
            quadrant_ahash_threshold=data.get("quadrant_ahash_threshold"),
            min_quad_std=float(data.get("min_quad_std", 8.0)),
            version=int(data.get("version", 1)),
        )
        idx.sha256_set = set(data.get("sha256_set", []))
        for x in data.get("dhashes", []):
            idx._append_unique_u64(x, idx.dhashes, idx._dhash_seen)
        for x in data.get("vdhashes", []):
            idx._append_unique_u64(x, idx.vdhashes, idx._vdhash_seen)
        for x in data.get("phashes", []):
            idx._append_unique_u64(x, idx.phashes, idx._phash_seen)
        for x in data.get("ahashes", []):
            idx._append_unique_u64(x, idx.ahashes, idx._ahash_seen)
        for x in data.get("quadrant_dhashes", []):
            idx._append_unique_u64(x, idx.quadrant_dhashes, idx._qdhash_seen)
        for x in data.get("quadrant_vdhashes", []):
            idx._append_unique_u64(x, idx.quadrant_vdhashes, idx._qvdhash_seen)
        for x in data.get("quadrant_phashes", []):
            idx._append_unique_u64(x, idx.quadrant_phashes, idx._qphash_seen)
        for x in data.get("quadrant_ahashes", []):
            idx._append_unique_u64(x, idx.quadrant_ahashes, idx._qahash_seen)
        for ft in data.get("full_tuples", []):
            if isinstance(ft, (list, tuple)) and len(ft) == 4:
                idx._add_full_tuple(ft[0], ft[1], ft[2], ft[3])
        for qt in data.get("quad_tuples", []):
            if isinstance(qt, (list, tuple)) and len(qt) == 4:
                idx._add_quad_tuple(qt[0], qt[1], qt[2], qt[3])
        idx._dhash_dirty = True
        idx._vdhash_dirty = True
        idx._phash_dirty = True
        idx._ahash_dirty = True
        idx._ft_dirty = True
        idx._qt_dirty = True
        idx.filenames = set(data.get("filenames", []))
        idx.parent_filenames = set(data.get("parent_filenames", []))
        idx.urls = set(data.get("urls", []))
        return idx


def assert_clean_dataset_split(repo_id: str, split_path: str) -> None:
    """Fail-closed policy guard blocking closed-model synthesized splits & eval benchmarks."""
    repo_l = str(repo_id or "").lower()
    split_l = str(split_path or "").lower()
    combined = f"{repo_l}/{split_l}"
    for bad_repo in EXCLUDED_TRAIN_REPO_SUBSTRINGS:
        if bad_repo in repo_l or bad_repo in combined:
            raise ValueError(
                f"POLICY VIOLATION: refusing to load excluded benchmark/closed-model repo {repo_id!r}:{split_path!r} "
                f"(matched {bad_repo!r})"
            )
    for bad in EXCLUDED_CLOSED_MODEL_SPLIT_SUBSTRINGS:
        if bad in combined:
            raise ValueError(
                f"POLICY VIOLATION: refusing to load closed-model/excluded split {repo_id!r}:{split_path!r} "
                f"(matched {bad!r})"
            )
    if "xlangai/jedi" in repo_l:
        allowed = {s[1].lower() for s in JEDI_CLEAN_RULE_BASED_SPLITS} | {s[2].lower() for s in JEDI_CLEAN_RULE_BASED_SPLITS}
        if split_l not in allowed:
            raise ValueError(
                f"POLICY VIOLATION: Jedi split {split_path!r} is not in JEDI_CLEAN_RULE_BASED_SPLITS"
            )
    if "gui-actor-data" in repo_l:
        raise ValueError(
            f"POLICY VIOLATION: GUI-Actor-Data split {split_path!r} is blocked/fail-closed "
            f"(wave_ui_bbox.json disallowed; uground_bbox.json disabled pending zero GPT-4o Web-Direct provenance proof)"
        )
    if "vyokky/gui-360" in repo_l:
        if any(bad in split_l for bad in ("grounding_resize", "thought", "trajectory", "action", "test", "val", "dev", "eval", "validation")):
            raise ValueError(
                f"POLICY VIOLATION: vyokky/GUI-360 split {split_path!r} is strictly excluded (must be train screen_parsing only)"
            )
        if ("screen_parsing" not in split_l and "uia_controls" not in split_l) or "train" not in split_l:
            raise ValueError(
                f"POLICY VIOLATION: vyokky/GUI-360 split {split_path!r} must be deterministic train UIA screen_parsing only"
            )
    if "writer/omniact" in repo_l:
        base_l = split_l.rsplit("/", 1)[-1]
        allowed_omniact_files = {"train.json", "data.zip", "annotation.zip"}
        if any(bad in split_l for bad in ("test", "val", "dev", "eval", "validation")):
            raise ValueError(
                f"POLICY VIOLATION: Writer/omniact split {split_path!r} must be train only"
            )
        if base_l not in allowed_omniact_files and not split_l.startswith("metadata/"):
            raise ValueError(
                f"POLICY VIOLATION: Writer/omniact split {split_path!r} is not in strict train allowlist {sorted(allowed_omniact_files)}"
            )


def _canonical_rgb_sha256_bytes(raw: bytes) -> tuple[str, int, int]:
    """Decode bytes to canonical RGB PIL image and return (canonical_rgb_sha256, width, height)."""
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        h_sha = compute_image_sha256(rgb)
    return h_sha, w, h


@dataclass(frozen=True)
class LeakageGuardReport:
    """Explicit attestation that train/eval data have zero leakage."""

    verified: bool
    overlap_count: int = 0
    split_id: str = ""
    group_key: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assert_zero_leakage(report: LeakageGuardReport | None) -> None:
    """Strictly reject any run without a verified zero-overlap leakage guard."""
    if report is None:
        raise ValueError("leakage guard missing: run must provide LeakageGuardReport")
    if report.verified is not True:
        raise ValueError(
            f"leakage guard not verified (verified={report.verified!r}, note={report.note!r})"
        )
    if not isinstance(report.overlap_count, int) or isinstance(report.overlap_count, bool):
        raise ValueError(f"leakage overlap_count must be int, got {report.overlap_count!r}")
    if report.overlap_count != 0:
        raise ValueError(
            f"leakage detected: overlap_count={report.overlap_count} (must be 0, note={report.note!r})"
        )


class FinalTestGuard:
    """Seals the untouched final_test split during iterative search."""

    def __init__(self, items: Sequence[Any], split_id: str) -> None:
        self._items = tuple(items)
        self.split_id = split_id
        self._unlocked = False
        self._audit_reason: str | None = None

    @property
    def is_unlocked(self) -> bool:
        return self._unlocked

    def __len__(self) -> int:
        return len(self._items)

    def unlock_for_final_audit(self, reason: str) -> tuple[Any, ...]:
        if not reason or not reason.strip():
            raise ValueError("final_test unlock requires a non-empty audit reason")
        self._unlocked = True
        self._audit_reason = reason.strip()
        return self._items

    def peek_items(self) -> tuple[Any, ...]:
        if not self._unlocked:
            raise RuntimeError(
                f"final_test split {self.split_id!r} is sealed during search; "
                "call unlock_for_final_audit(reason=...) only after promotion"
            )
        return self._items


def split_micro_val_and_final_test(
    items: Sequence[Any],
    strata_fn: Callable[[Any], Any],
    micro_val_fraction: float = 0.5,
    seed: int = 42,
    group_fn: Callable[[Any], Any] | None = None,
) -> tuple[list[Any], FinalTestGuard, LeakageGuardReport]:
    """Deterministic stratified split into micro_val and sealed final_test.

    When group_fn is provided, entire groups are assigned together so no group
    can ever straddle micro_val and final_test.
    """
    if not (0.0 < micro_val_fraction < 1.0):
        raise ValueError(f"micro_val_fraction must be in (0, 1), got {micro_val_fraction!r}")
    if len(items) < 2:
        raise ValueError(f"need at least 2 items to split, got {len(items)}")

    rng = random.Random(seed)
    micro_val: list[Any] = []
    final_test: list[Any] = []

    if group_fn is None:
        buckets: dict[str, list[Any]] = defaultdict(list)
        for item in items:
            key = repr(strata_fn(item))
            buckets[key].append(item)
        for key in sorted(buckets):
            bucket = list(buckets[key])
            rng.shuffle(bucket)
            n_val = int(round(len(bucket) * micro_val_fraction))
            if len(bucket) >= 2:
                n_val = max(1, min(len(bucket) - 1, n_val))
            micro_val.extend(bucket[:n_val])
            final_test.extend(bucket[n_val:])

        def _default_item_fingerprint(x: Any) -> str:
            if isinstance(x, NormalizedGroundingSample):
                return json.dumps(
                    {
                        "source": x.source_name,
                        "filename": x.filename,
                        "url": x.url,
                        "instruction": x.instruction,
                        "bbox": x.bbox_norm1000,
                        "orig_size": x.orig_size,
                    },
                    sort_keys=True,
                )
            if isinstance(x, dict):
                return json.dumps(x, sort_keys=True, default=repr)
            return repr(x)

        val_fps = {_default_item_fingerprint(x) for x in micro_val}
        test_fps = {_default_item_fingerprint(x) for x in final_test}
        overlap_count = len(val_fps & test_fps)
        group_key = "item_content"
    else:
        groups: dict[Any, list[Any]] = defaultdict(list)
        for item in items:
            gid = group_fn(item)
            if gid is None or gid == "":
                raise ValueError("group_fn returned empty/None group id; failing closed")
            groups[gid].append(item)
        if len(groups) < 2:
            raise ValueError(f"need at least 2 distinct groups to split, got {len(groups)}")

        # Assign each group a deterministic primary stratum (mode, tie-broken by repr).
        stratum_groups: dict[str, list[Any]] = defaultdict(list)
        for gid in sorted(groups, key=repr):
            counts: dict[str, int] = defaultdict(int)
            for item in groups[gid]:
                counts[repr(strata_fn(item))] += 1
            primary = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            stratum_groups[primary].append(gid)

        for key in sorted(stratum_groups):
            gids = list(stratum_groups[key])
            rng.shuffle(gids)
            n_val_g = int(round(len(gids) * micro_val_fraction))
            if len(gids) >= 2:
                n_val_g = max(1, min(len(gids) - 1, n_val_g))
            for gid in gids[:n_val_g]:
                micro_val.extend(groups[gid])
            for gid in gids[n_val_g:]:
                final_test.extend(groups[gid])

        val_gids = {group_fn(x) for x in micro_val}
        test_gids = {group_fn(x) for x in final_test}
        overlap_count = len(val_gids & test_gids)
        group_key = "group_fn"

    if not micro_val or not final_test:
        raise RuntimeError(
            f"stratified split produced empty partition (micro_val={len(micro_val)}, final_test={len(final_test)})"
        )

    split_sig = hashlib.sha256(
        f"{seed}:{micro_val_fraction}:{len(micro_val)}:{len(final_test)}".encode("utf-8")
    ).hexdigest()[:12]
    split_id = f"split_{split_sig}"
    report = LeakageGuardReport(
        verified=(overlap_count == 0),
        overlap_count=overlap_count,
        split_id=split_id,
        group_key=group_key,
        note=f"stratified split micro_val={len(micro_val)} final_test={len(final_test)}",
    )
    assert_zero_leakage(report)
    return micro_val, FinalTestGuard(final_test, split_id=split_id), report


