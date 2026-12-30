#!/usr/bin/env python3
"""Standalone CPU-only high-res Pro-UI synthetic grounding data factory (Phase 2 Track C).

Renders 6 dense desktop archetypes (CAD, DAW, NLE, IDE, Spreadsheet, EDA/Vector)
with real open-source SVG icons (Lucide/Codicons/Bootstrap) across ScreenSpot-Pro
resolutions (1080p/1440p/1600p/4K/32:9 ultrawide) inside isolated headless Firefox
WebDriver BiDi workers pinned to CPU software rendering (`nice -n 10`).

Writes sharded WebDataset `.tar` archives (JPEG q=82) + Zstd `queries.parquet` +
`manifest.json`, with exact `getBoundingClientRect() * devicePixelRatio` pixel bboxes.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import http.server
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
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import websockets
from PIL import Image, ImageDraw, ImageFont

FACTORY_DIR = Path(__file__).resolve().parent
TRAINING_DIR = FACTORY_DIR.parent
for _p in (str(FACTORY_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from archetypes import render_archetype_html  # noqa: E402
from icon_bank import IconBank, get_icon_bank  # noqa: E402
from query_gen import SelectedAnnotation, select_and_generate_annotations  # noqa: E402
from themes import ARCHETYPES, sample_platform, sample_resolution, sample_theme  # noqa: E402
from v12.complexity_synth import (  # noqa: E402
    ComplexitySynthConfig,
    DesktopWindow,
    MultiWindowComplexitySynthesizer,
    WindowAnnotation,
)

SOURCE_TAG = "pro_ui_synth_track_c"
DEFAULT_SHARD_SIZE = 500
DEFAULT_JPEG_QUALITY = 82


@dataclass(frozen=True)
class SampleSpec:
    idx: int
    seed: int
    archetype: str
    width: int
    height: int
    platform: str
    font_scale: float
    dpr: float = 1.0


def build_sample_specs(count: int, seed: int, start_idx: int = 0) -> list[SampleSpec]:
    specs: list[SampleSpec] = []
    for i in range(start_idx, start_idx + count):
        srng = random.Random(seed * 1_000_003 + i * 7919)
        archetype = ARCHETYPES[i % len(ARCHETYPES)]
        w, h = sample_resolution(srng)
        platform = sample_platform(srng)
        fs = round(srng.uniform(0.92, 1.12), 3)
        specs.append(
            SampleSpec(
                idx=i,
                seed=seed * 1_000_003 + i * 7919 + 17,
                archetype=archetype,
                width=w,
                height=h,
                platform=platform,
                font_scale=fs,
                dpr=1.0,
            )
        )
    return specs


class InMemoryHTMLServer:
    """Thread-safe localhost server serving generated HTML strings without disk churn."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pages: dict[str, bytes] = {}
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                key = self.path.lstrip("/")
                with parent._lock:
                    data = parent._pages.get(key)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._srv.server_address[1])
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def put(self, key: str, html_str: str) -> str:
        raw = html_str.encode("utf-8")
        with self._lock:
            self._pages[key] = raw
        return f"http://127.0.0.1:{self.port}/{key}"

    def delete(self, key: str) -> None:
        with self._lock:
            self._pages.pop(key, None)

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def _cpu_only_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["LIBGL_ALWAYS_SOFTWARE"] = "1"
    env["GALLIUM_DRIVER"] = "llvmpipe"
    env["MOZ_DISABLE_RDD_SANDBOX"] = "1"
    env["MOZ_DISABLE_CONTENT_SANDBOX"] = "0"
    env["MESA_GL_VERSION_OVERRIDE"] = ""
    return env


def _nice_preexec() -> None:
    try:
        os.nice(10)
    except OSError:
        pass


class FirefoxBiDiCPUWorker:
    """Headless Firefox WebDriver BiDi worker strictly forced onto CPU software rendering."""

    def __init__(self, width: int = 2560, height: int = 1440) -> None:
        self.width = width
        self.height = height
        self._cur_vp: tuple[int, int, float] | None = None
        self.prof_dir: str | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.ws: Any = None
        self.ctx: str = ""
        self._mid = 0
        self._bidi_jpeg_supported: bool | None = None

    async def __aenter__(self) -> "FirefoxBiDiCPUWorker":
        self.prof_dir = tempfile.mkdtemp(prefix="proui_ff_")
        user_js = Path(self.prof_dir) / "user.js"
        user_js.write_text(
            "\n".join(
                [
                    'user_pref("browser.startup.homepage_override.mstone", "ignore");',
                    'user_pref("toolkit.telemetry.enabled", false);',
                    'user_pref("datareporting.healthreport.uploadEnabled", false);',
                    'user_pref("identity.fxaccounts.enabled", false);',
                    'user_pref("app.update.enabled", false);',
                    'user_pref("layout.css.devPixelsPerPx", "1.0");',
                    'user_pref("browser.tabs.warnOnClose", false);',
                    'user_pref("dom.disable_open_during_load", false);',
                    # Strictly CPU software rendering (never touch Radeon 8060S GPU)
                    'user_pref("gfx.webrender.software", true);',
                    'user_pref("gfx.webrender.software.opengl", false);',
                    'user_pref("gfx.webrender.all", false);',
                    'user_pref("layers.acceleration.disabled", true);',
                    'user_pref("media.hardware-video-decoding.enabled", false);',
                    'user_pref("webgl.disabled", true);',
                    'user_pref("browser.cache.disk.enable", false);',
                    'user_pref("browser.cache.memory.enable", false);',
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        self.proc = subprocess.Popen(
            [
                "firefox",
                "--headless",
                "--no-remote",
                "--profile",
                self.prof_dir,
                f"--window-size={self.width},{self.height}",
                "--remote-debugging-port=0",
                "about:blank",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=_cpu_only_env(),
            preexec_fn=_nice_preexec,
        )
        ws_url = None
        t0 = time.time()
        assert self.proc.stdout is not None
        while time.time() - t0 < 25.0:
            line = await asyncio.to_thread(self.proc.stdout.readline)
            if not line:
                break
            m = re.search(r"ws://127\.0\.0\.1:\d+", line)
            if m:
                ws_url = m.group(0) + "/session"
                break
        if not ws_url:
            raise RuntimeError("failed to start headless firefox BiDi endpoint")

        self.ws = await websockets.connect(ws_url, max_size=64 * 1024 * 1024)
        await self._call("session.new", {"capabilities": {}})
        tree = await self._call("browsingContext.getTree", {})
        self.ctx = tree["contexts"][0]["context"]
        await self.set_viewport(self.width, self.height, 1.0)
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.ws is not None:
            try:
                await self.ws.close()
            except Exception:
                pass
        if self.proc is not None:
            self.proc.terminate()
            try:
                await asyncio.to_thread(self.proc.wait, 5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.prof_dir:
            shutil.rmtree(self.prof_dir, ignore_errors=True)

    async def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._mid += 1
        mid = self._mid
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            raw = await self.ws.recv()
            msg = json.loads(raw)
            if msg.get("id") == mid:
                if msg.get("type") == "error":
                    raise RuntimeError(f"BiDi {method} failed: {msg.get('error')} {msg.get('message')}")
                return msg.get("result", {})

    async def set_viewport(self, width: int, height: int, dpr: float = 1.0) -> None:
        vp = (int(width), int(height), float(dpr))
        if self._cur_vp == vp:
            return
        await self._call(
            "browsingContext.setViewport",
            {
                "context": self.ctx,
                "viewport": {"width": vp[0], "height": vp[1]},
                "devicePixelRatio": vp[2],
            },
        )
        self._cur_vp = vp

    async def navigate(self, url: str) -> None:
        await self._call(
            "browsingContext.navigate",
            {"context": self.ctx, "url": url, "wait": "complete"},
        )
        # Ensure one paint/layout flush after synchronous canvas script executes
        await self._call(
            "script.evaluate",
            {
                "expression": "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))",
                "target": {"context": self.ctx},
                "awaitPromise": True,
            },
        )

    async def extract_gt(self) -> dict[str, Any]:
        res = await self._call(
            "script.evaluate",
            {
                "expression": "JSON.stringify(window.__extractGroundTruth ? window.__extractGroundTruth() : {elements:[]})",
                "target": {"context": self.ctx},
                "awaitPromise": False,
            },
        )
        val = res.get("result", {})
        if val.get("type") != "string":
            return {"elements": []}
        return json.loads(val["value"])

    async def capture_jpeg(self, quality: int = DEFAULT_JPEG_QUALITY) -> tuple[bytes, int, int]:
        if self._bidi_jpeg_supported is not False:
            try:
                res = await self._call(
                    "browsingContext.captureScreenshot",
                    {
                        "context": self.ctx,
                        "format": {"type": "image/jpeg", "quality": round(quality / 100.0, 2)},
                    },
                )
                raw = base64.b64decode(res["data"])
                im = Image.open(io.BytesIO(raw))
                w, h = im.size
                self._bidi_jpeg_supported = True
                return raw, w, h
            except Exception:
                self._bidi_jpeg_supported = False

        res = await self._call("browsingContext.captureScreenshot", {"context": self.ctx})
        png_bytes = base64.b64decode(res["data"])
        im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        w, h = im.size
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, subsampling=2, optimize=False)
        return buf.getvalue(), w, h


def _draw_overlay(jpeg_bytes: bytes, anns: list[SelectedAnnotation], title: str) -> Image.Image:
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGBA")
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
        # Small index tag offset slightly to avoid hiding the target glyph
        tag = f"{idx+1}"
        tx = x0 if x0 + 26 < im.width else max(0, x0 - 20)
        ty = y1 + 2 if y1 + 20 < im.height else max(0, y0 - 18)
        draw.rectangle([tx, ty, tx + 22, ty + 16], fill=color)
        draw.text((tx + 3, ty + 1), tag, fill=(255, 255, 255, 255), font=font)

    # Banner with title + legend
    draw.rectangle([0, 0, min(im.width, 1180), 30], fill=(0, 0, 0, 195))
    draw.text((10, 4), f"{title}  [red=icon, blue=text, n={len(anns)}]", fill=(255, 255, 255, 255), font=font_hdr)
    return Image.alpha_composite(im, overlay).convert("RGB")


def save_preview_artifacts(previews: list[tuple[str, bytes, list[SelectedAnnotation]]], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    thumbs: list[Image.Image] = []
    for name, jpg_bytes, anns in previews:
        ov = _draw_overlay(jpg_bytes, anns, name)
        p = out_dir / f"{name}.jpg"
        ov.save(p, format="JPEG", quality=88)
        saved.append(str(p))
        # Save legend JSON for manual audit
        (out_dir / f"{name}.json").write_text(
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
        # Build contact sheet thumbnail (960x540 letterboxed)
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
        sp = out_dir / "contact_sheet.jpg"
        sheet.save(sp, format="JPEG", quality=88)
        saved.append(str(sp))
    return saved


PARQUET_SCHEMA = pa.schema(
    [
        ("img_id", pa.string()),
        ("shard_id", pa.int32()),
        ("member_name", pa.string()),
        ("image_sha256", pa.string()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("bbox_xyxy", pa.list_(pa.float32())),
        ("bbox_norm1000", pa.list_(pa.float32())),
        ("point_norm1000", pa.list_(pa.float32())),
        ("instruction", pa.string()),
        ("elem_type", pa.string()),
        ("query_family", pa.string()),
        ("archetype", pa.string()),
        ("application", pa.string()),
        ("platform", pa.string()),
        ("theme", pa.string()),
        ("theme_family", pa.string()),
        ("font_scale", pa.float32()),
        ("icon_name", pa.string()),
        ("concept_id", pa.string()),
        ("region", pa.string()),
        ("tool_id", pa.string()),
        ("min_px", pa.float32()),
        ("max_px", pa.float32()),
        ("area_frac", pa.float32()),
        ("is_present", pa.bool_()),
        ("is_point_only", pa.bool_()),
        ("source", pa.string()),
    ]
)


def _render_single_html(spec: SampleSpec, bank: IconBank) -> tuple[str, str, str, str]:
    rng = random.Random(spec.seed)
    theme = sample_theme(rng, spec.archetype)
    html_str, app_name = render_archetype_html(
        spec.archetype, bank, rng, theme, spec.width, spec.height, spec.platform, spec.font_scale
    )
    return html_str, app_name, theme.name, theme.family


def synthesize_multi_window_desktops(
    rendered_items: list[tuple[SampleSpec, bytes, str, str, str, str, list[SelectedAnnotation]]],
    *,
    multi_window_frac: float = 0.25,
    seed: int = 42,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    cfg: ComplexitySynthConfig | None = None,
) -> list[tuple[SampleSpec, bytes, str, str, str, str, list[SelectedAnnotation]]]:
    """Compose multi-window high-res Pro-UI desktops via canonical v12.complexity_synth."""
    frac = float(multi_window_frac)
    if frac <= 0.0 or len(rendered_items) < 2:
        return []
    n_comp = max(1, int(round(len(rendered_items) * frac)))
    rng = random.Random(int(seed) ^ 0xC0FFEE)
    synth = MultiWindowComplexitySynthesizer(cfg or ComplexitySynthConfig(seed=seed))
    next_idx = max(t[0].idx for t in rendered_items) + 1

    windows: list[tuple[SampleSpec, DesktopWindow, str, str, str]] = []
    for sp, jpg_bytes, _sha, app_name, theme_name, theme_fam, anns in rendered_items:
        with Image.open(io.BytesIO(jpg_bytes)) as im:
            pil = im.convert("RGB")
        w_anns = [
            WindowAnnotation(
                instruction=a.instruction,
                bbox_px=(float(a.bbox_xyxy[0]), float(a.bbox_xyxy[1]), float(a.bbox_xyxy[2]), float(a.bbox_xyxy[3])),
                ui_type=a.elem_type,
                source_name=SOURCE_TAG,
                platform=sp.platform,
                extra={
                    "query_family": a.query_family,
                    "icon_name": a.icon_name,
                    "concept_id": a.concept_id,
                    "region": a.region,
                    "tool_id": a.tool_id,
                },
            )
            for a in anns
            if a.is_present
        ]
        if w_anns:
            windows.append((sp, DesktopWindow(image=pil, annotations=w_anns, title=app_name, platform=sp.platform), app_name, theme_name, theme_fam))

    if len(windows) < 2:
        return []

    composites: list[tuple[SampleSpec, bytes, str, str, str, str, list[SelectedAnnotation]]] = []
    for i in range(n_comp):
        p_idx = rng.randrange(len(windows))
        sp_p, primary_win, app_name, theme_name, theme_fam = windows[p_idx]
        dist_pool = [w[1] for j, w in enumerate(windows) if j != p_idx]
        res = synth.composite(primary_win, dist_pool, rng=rng)
        if not res.annotations:
            continue
        buf = io.BytesIO()
        res.image.save(buf, format="JPEG", quality=int(jpeg_quality), optimize=False)
        jpg_bytes = buf.getvalue()
        sha = hashlib.sha256(jpg_bytes).hexdigest()
        cw, ch = int(res.canvas_w), int(res.canvas_h)
        comp_anns: list[SelectedAnnotation] = []
        for a in res.annotations:
            bx_px = [float(v) for v in a["bbox_px"]]
            bx_n = [float(v) for v in a["bbox_norm1000"]]
            pt_n = [0.5 * (bx_n[0] + bx_n[2]), 0.5 * (bx_n[1] + bx_n[3])]
            bw = max(0.0, bx_px[2] - bx_px[0])
            bh = max(0.0, bx_px[3] - bx_px[1])
            ex = a.get("extra") or {}
            comp_anns.append(
                SelectedAnnotation(
                    instruction=str(a["instruction"]),
                    bbox_xyxy=bx_px,
                    bbox_norm1000=bx_n,
                    point_norm1000=pt_n,
                    elem_type=str(a.get("ui_type", "icon")),
                    query_family=str(ex.get("query_family", "multi_window")),
                    icon_name=str(ex.get("icon_name", "")),
                    concept_id=str(ex.get("concept_id", "")),
                    region=str(ex.get("region", "multi_window")),
                    tool_id=str(ex.get("tool_id", "")),
                    min_px=min(bw, bh),
                    max_px=max(bw, bh),
                    area_frac=(bw * bh) / float(max(1, cw * ch)),
                    is_present=True,
                )
            )
        comp_sp = SampleSpec(
            idx=next_idx + i,
            seed=int(seed) + 100_000 + i,
            archetype=sp_p.archetype,
            platform=res.platform,
            width=cw,
            height=ch,
            dpr=1.0,
            font_scale=sp_p.font_scale,
        )
        composites.append((comp_sp, jpg_bytes, sha, f"{app_name}_multiwin", theme_name, theme_fam, comp_anns))
    return composites


async def generate_dataset(
    out_dir: Path,
    count: int = 200,
    seed: int = 42,
    num_workers: int = 6,
    shard_size: int = DEFAULT_SHARD_SIZE,
    jpeg_quality: int = DEFAULT_JPEG_QUALITY,
    preview_dir: Path | None = None,
    min_anns: int = 12,
    max_anns: int = 20,
    progress_every: int = 25,
    multi_window_frac: float = 0.0,
) -> dict[str, Any]:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    bank = get_icon_bank()
    specs = build_sample_specs(count=count, seed=seed)
    srv = InMemoryHTMLServer()

    # Distribute specs across workers, grouped by resolution inside each worker to minimize viewport realloc
    buckets: list[list[SampleSpec]] = [[] for _ in range(max(1, min(num_workers, len(specs))))]
    for i, sp in enumerate(specs):
        buckets[i % len(buckets)].append(sp)
    for b in buckets:
        b.sort(key=lambda s: (s.width, s.height, s.idx))

    results_lock = asyncio.Lock()
    rendered_items: list[tuple[SampleSpec, bytes, str, str, str, str, list[SelectedAnnotation]]] = []
    done_counter = 0

    async def worker_loop(wid: int, items: list[SampleSpec]) -> None:
        nonlocal done_counter
        if not items:
            return
        async with FirefoxBiDiCPUWorker(items[0].width, items[0].height) as ff:
            for sp in items:
                html_str, app_name, theme_name, theme_fam = _render_single_html(sp, bank)
                key = f"w{wid}_{sp.idx}.html"
                url = srv.put(key, html_str)
                try:
                    await ff.set_viewport(sp.width, sp.height, sp.dpr)
                    await ff.navigate(url)
                    gt = await ff.extract_gt()
                    jpg_bytes, cap_w, cap_h = await ff.capture_jpeg(quality=jpeg_quality)
                finally:
                    srv.delete(key)

                if cap_w != sp.width or cap_h != sp.height:
                    raise RuntimeError(
                        f"captured size mismatch for idx={sp.idx}: got {cap_w}x{cap_h}, expected {sp.width}x{sp.height}"
                    )

                qrng = random.Random(sp.seed ^ 0x5A5A5A5A)
                anns = select_and_generate_annotations(
                    gt.get("elements", []),
                    sp.width,
                    sp.height,
                    qrng,
                    min_count=min_anns,
                    max_count=max_anns,
                )
                sha = hashlib.sha256(jpg_bytes).hexdigest()
                async with results_lock:
                    rendered_items.append((sp, jpg_bytes, sha, app_name, theme_name, theme_fam, anns))
                    done_counter += 1
                    if done_counter % progress_every == 0 or done_counter == count:
                        dt = max(1e-6, time.time() - t_start)
                        print(
                            f"[pro_ui_synth] {done_counter}/{count} rendered ({done_counter/dt:.2f} imgs/sec, elapsed {dt:.1f}s)",
                            flush=True,
                        )

    try:
        await asyncio.gather(*(worker_loop(w, b) for w, b in enumerate(buckets)))
    finally:
        srv.close()

    elapsed_s = max(1e-6, time.time() - t_start)

    # Sort deterministically by sample idx before optional v12 multi-window compositing + sharding
    rendered_items.sort(key=lambda t: t[0].idx)
    mw_items = synthesize_multi_window_desktops(
        rendered_items,
        multi_window_frac=multi_window_frac,
        seed=seed,
        jpeg_quality=jpeg_quality,
    )
    if mw_items:
        rendered_items.extend(mw_items)

    rows: list[dict[str, Any]] = []
    shard_files: list[str] = []
    total_jpg_bytes = 0
    res_counter: Counter[str] = Counter()
    arch_counter: Counter[str] = Counter()
    plat_counter: Counter[str] = Counter()
    elem_counter: Counter[str] = Counter()
    fam_counter: Counter[str] = Counter()
    theme_fam_counter: Counter[str] = Counter()
    tiny_px_count = 0
    tiny_area_count = 0

    previews_by_arch: dict[str, tuple[str, bytes, list[SelectedAnnotation]]] = {}

    for pos, (sp, jpg_bytes, sha, app_name, theme_name, theme_fam, anns) in enumerate(rendered_items):
        shard_id = pos // shard_size
        member_name = f"img_{sp.idx:07d}.jpg"
        img_id = f"{SOURCE_TAG}_{sp.idx:07d}"
        res_counter[f"{sp.width}x{sp.height}"] += 1
        arch_counter[sp.archetype] += 1
        plat_counter[sp.platform] += 1
        theme_fam_counter[theme_fam] += 1
        total_jpg_bytes += len(jpg_bytes)

        if sp.archetype not in previews_by_arch and anns:
            previews_by_arch[sp.archetype] = (
                f"{sp.archetype}_{sp.width}x{sp.height}_{theme_fam}",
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
                    "width": sp.width,
                    "height": sp.height,
                    "bbox_xyxy": a.bbox_xyxy,
                    "bbox_norm1000": a.bbox_norm1000,
                    "point_norm1000": a.point_norm1000,
                    "instruction": a.instruction,
                    "elem_type": a.elem_type,
                    "query_family": a.query_family,
                    "archetype": sp.archetype,
                    "application": app_name,
                    "platform": sp.platform,
                    "theme": theme_name,
                    "theme_family": theme_fam,
                    "font_scale": sp.font_scale,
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

    # Write tar shards
    n_shards = (len(rendered_items) + shard_size - 1) // shard_size
    for sid in range(n_shards):
        chunk = rendered_items[sid * shard_size : (sid + 1) * shard_size]
        tar_path = shards_dir / f"img_{sid:05d}.tar"
        with tarfile.open(tar_path, "w") as tf:
            for sp, jpg_bytes, sha, app_name, theme_name, theme_fam, anns in chunk:
                member_name = f"img_{sp.idx:07d}.jpg"
                ti = tarfile.TarInfo(name=member_name)
                ti.size = len(jpg_bytes)
                ti.mtime = 0
                tf.addfile(ti, io.BytesIO(jpg_bytes))
                meta_bytes = json.dumps(
                    {
                        "img_id": f"{SOURCE_TAG}_{sp.idx:07d}",
                        "sha256": sha,
                        "width": sp.width,
                        "height": sp.height,
                        "archetype": sp.archetype,
                        "application": app_name,
                        "platform": sp.platform,
                        "theme": theme_name,
                        "num_annotations": len(anns),
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                mj = tarfile.TarInfo(name=f"img_{sp.idx:07d}.json")
                mj.size = len(meta_bytes)
                mj.mtime = 0
                tf.addfile(mj, io.BytesIO(meta_bytes))
        shard_files.append(f"shards/{tar_path.name}")

    # Write Zstd Parquet manifest
    pq_path = out_dir / "queries.parquet"
    table = pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)
    pq.write_table(table, pq_path, compression="zstd", compression_level=6)

    preview_paths: list[str] = []
    if preview_dir is not None:
        ordered_previews = [previews_by_arch[a] for a in ARCHETYPES if a in previews_by_arch]
        preview_paths = save_preview_artifacts(ordered_previews, preview_dir)

    n_imgs = len(rendered_items)
    n_anns = len(rows)
    disk_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file() and (preview_dir is None or preview_dir not in p.parents))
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
        "num_workers": num_workers,
        "elapsed_s": round(elapsed_s, 3),
        "imgs_per_sec": round(n_imgs / elapsed_s, 3),
        "total_jpeg_bytes": total_jpg_bytes,
        "avg_jpeg_kb": round((total_jpg_bytes / max(1, n_imgs)) / 1024.0, 2),
        "disk_bytes": disk_bytes,
        "disk_mb": round(disk_bytes / (1024.0 * 1024.0), 2),
        "projected_40k_hours": round((40000.0 / max(1e-6, n_imgs / elapsed_s)) / 3600.0, 2),
        "projected_40k_gib": round((disk_bytes / max(1, n_imgs)) * 40000.0 / (1024.0**3), 2),
        "icon_share": round(elem_counter["icon"] / max(1, n_anns), 4),
        "tiny_lt25px_share": round(tiny_px_count / max(1, n_anns), 4),
        "tiny_lt005pct_area_share": round(tiny_area_count / max(1, n_anns), 4),
        "ultrawide_32_9_share": round(ultrawide_n / max(1, n_imgs), 4),
        "gt_1080p_share": round(gt_1080_n / max(1, n_imgs), 4),
        "resolution_histogram": dict(res_counter.most_common()),
        "archetype_histogram": dict(arch_counter),
        "platform_histogram": dict(plat_counter),
        "theme_family_histogram": dict(theme_fam_counter),
        "elem_type_histogram": dict(elem_counter),
        "query_family_histogram": dict(fam_counter),
        "preview_files": preview_paths,
        "multi_window_composite_count": len(mw_items),
        "gpu_disabled_env": True,
        "nice_level": 10,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pro-UI synthetic grounding data factory (Phase 2 Track C)")
    ap.add_argument("--out-dir", type=Path, default=FACTORY_DIR / "out" / "pilot_200")
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    ap.add_argument("--jpeg-quality", type=int, default=DEFAULT_JPEG_QUALITY)
    ap.add_argument("--preview-dir", type=Path, default=FACTORY_DIR / "out" / "preview_verify")
    ap.add_argument("--min-anns", type=int, default=12)
    ap.add_argument("--max-anns", type=int, default=20)
    ap.add_argument("--multi-window-frac", type=float, default=0.0, help="v12: fraction of multi-window composite desktops synthesized via v12.complexity_synth")
    return ap.parse_args()


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ROCR_VISIBLE_DEVICES"] = ""
    _nice_preexec()
    args = parse_args()
    manifest = asyncio.run(
        generate_dataset(
            out_dir=args.out_dir,
            count=args.count,
            seed=args.seed,
            num_workers=args.workers,
            shard_size=args.shard_size,
            jpeg_quality=args.jpeg_quality,
            preview_dir=args.preview_dir,
            min_anns=args.min_anns,
            max_anns=args.max_anns,
            multi_window_frac=args.multi_window_frac,
        )
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
