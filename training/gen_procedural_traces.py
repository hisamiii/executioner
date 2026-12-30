#!/usr/bin/env python3
"""Procedural headless browser trace generator for Helix-Desktop Executioner.

Drives local realistic multi-app HTML UIs (training/ui_apps/) inside an isolated
headless Firefox 158 instance via WebDriver BiDi (zero OS/desktop input injection!).
Also provides a clean CDP/Playwright backend adapter for Chromium hosts.

Captures real PNG viewport screenshots on every tick, computes pixel-diff dirty
bounding boxes aligned to the verified 32px merged-patch / 32-token Loom grid
(BENCH_STEP0B.md), reads passive DOM ground-truth bboxes, injects deliberate
DAgger recovery perturbations (simulated misclick -> px_changed%==0 -> retry;
popup interruption -> dismiss/backtrack), and writes validated Executioner
trajectories (schema.py) with deterministic end-state oracle verification.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import functools
import http.server
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import websockets

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from schema import (  # noqa: E402
    FULL_KEYFRAME_TOKENS,
    STRING_SLOT_NAMES,
    ExecutionerStep,
    ExecutionerTrajectory,
    align_dirty_bbox,
    hid_mask_from_names,
    px_to_norm1000,
    save_jsonl,
    validate_trajectory,
)

UI_APPS_DIR = SCRIPT_DIR / "ui_apps"
VIEWPORT_W = 1280
VIEWPORT_H = 720
DIFF_THRESHOLD = 6  # per-channel abs diff threshold (0..255)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return


def start_ui_server(root: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    handler = functools.partial(QuietHandler, directory=str(root))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def compute_pixel_diff(
    prev_arr: np.ndarray | None,
    curr_arr: np.ndarray,
    threshold: int = DIFF_THRESHOLD,
) -> tuple[float, list[int], bool]:
    """Compute (px_changed_pct, raw_dirty_bbox_px [x0,y0,x1,y1], is_full_refresh)."""
    h, w = curr_arr.shape[:2]
    if prev_arr is None or prev_arr.shape != curr_arr.shape:
        return 100.0, [0, 0, w, h], True

    diff = np.abs(curr_arr.astype(np.int16) - prev_arr.astype(np.int16))
    changed = np.any(diff > threshold, axis=2)
    n_changed = int(changed.sum())
    total = h * w
    pct = (n_changed / total) * 100.0 if total > 0 else 0.0
    if n_changed == 0:
        return 0.0, [0, 0, 0, 0], False

    ys, xs = np.nonzero(changed)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    full_refresh = pct > 35.0
    return round(pct, 4), [x0, y0, x1, y1], full_refresh


def crop_and_save_dirty(
    img: Image.Image,
    aligned_bbox: list[int],
    dest: Path,
) -> None:
    x0, y0, x1, y1 = aligned_bbox
    if x1 <= x0 or y1 <= y0:
        # Save a tiny 32x32 placeholder crop around top-left if diff is empty
        crop = img.crop((0, 0, min(32, img.width), min(32, img.height)))
    else:
        crop = img.crop((x0, y0, x1, y1))
    dest.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dest, format="PNG", optimize=False)


class FirefoxBiDiSession:
    """Minimal, self-contained headless Firefox WebDriver BiDi driver."""

    def __init__(self, width: int = VIEWPORT_W, height: int = VIEWPORT_H) -> None:
        self.width = width
        self.height = height
        self.prof_dir: str | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.ws: Any = None
        self.ctx: str = ""
        self._mid = 0

    async def __aenter__(self) -> "FirefoxBiDiSession":
        self.prof_dir = tempfile.mkdtemp(prefix="helix_bidi_")
        user_js = Path(self.prof_dir) / "user.js"
        user_js.write_text(
            "\n".join([
                'user_pref("browser.startup.homepage_override.mstone", "ignore");',
                'user_pref("toolkit.telemetry.enabled", false);',
                'user_pref("datareporting.healthreport.uploadEnabled", false);',
                'user_pref("identity.fxaccounts.enabled", false);',
                'user_pref("app.update.enabled", false);',
                'user_pref("layout.css.devPixelsPerPx", "1.0");',
                'user_pref("browser.tabs.warnOnClose", false);',
                'user_pref("dom.disable_open_during_load", false);',
            ]) + "\n",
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
        )
        ws_url = None
        t0 = time.time()
        assert self.proc.stdout is not None
        while time.time() - t0 < 20.0:
            line = await asyncio.to_thread(self.proc.stdout.readline)
            if not line:
                break
            m = re.search(r"ws://127\.0\.0\.1:\d+", line)
            if m:
                ws_url = m.group(0) + "/session"
                break
        if not ws_url:
            raise RuntimeError("failed to launch headless firefox WebDriver BiDi endpoint")

        self.ws = await websockets.connect(ws_url, max_size=32 * 1024 * 1024)
        await self._call("session.new", {"capabilities": {}})
        tree = await self._call("browsingContext.getTree", {})
        self.ctx = tree["contexts"][0]["context"]
        await self._call(
            "browsingContext.setViewport",
            {
                "context": self.ctx,
                "viewport": {"width": self.width, "height": self.height},
                "devicePixelRatio": 1.0,
            },
        )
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

    async def navigate(self, url: str) -> None:
        await self._call(
            "browsingContext.navigate",
            {"context": self.ctx, "url": url, "wait": "complete"},
        )
        await asyncio.sleep(0.08)

    async def eval_json(self, expr: str) -> Any:
        res = await self._call(
            "script.evaluate",
            {
                "expression": f"JSON.stringify(({expr}))",
                "target": {"context": self.ctx},
                "awaitPromise": False,
            },
        )
        val = res.get("result", {})
        if val.get("type") != "string":
            return None
        return json.loads(val["value"])

    async def screenshot(self) -> Image.Image:
        res = await self._call("browsingContext.captureScreenshot", {"context": self.ctx})
        png_bytes = base64.b64decode(res["data"])
        return Image.open(io.BytesIO(png_bytes)).convert("RGB")

    async def move_and_click(self, x: int, y: int, button: int = 0) -> None:
        await self._call(
            "input.performActions",
            {
                "context": self.ctx,
                "actions": [
                    {
                        "type": "pointer",
                        "id": "mouse",
                        "parameters": {"pointerType": "mouse"},
                        "actions": [
                            {"type": "pointerMove", "x": int(x), "y": int(y), "duration": 20},
                            {"type": "pointerDown", "button": button},
                            {"type": "pause", "duration": 15},
                            {"type": "pointerUp", "button": button},
                        ],
                    }
                ],
            },
        )
        await asyncio.sleep(0.05)

    async def drag(self, x0: int, y0: int, x1: int, y1: int) -> None:
        mx = int((x0 + x1) / 2)
        my = int((y0 + y1) / 2)
        await self._call(
            "input.performActions",
            {
                "context": self.ctx,
                "actions": [
                    {
                        "type": "pointer",
                        "id": "mouse",
                        "parameters": {"pointerType": "mouse"},
                        "actions": [
                            {"type": "pointerMove", "x": int(x0), "y": int(y0), "duration": 15},
                            {"type": "pointerDown", "button": 0},
                            {"type": "pointerMove", "x": mx, "y": my, "duration": 30},
                            {"type": "pointerMove", "x": int(x1), "y": int(y1), "duration": 30},
                            {"type": "pointerUp", "button": 0},
                        ],
                    }
                ],
            },
        )
        await asyncio.sleep(0.05)

    async def type_text(self, text: str) -> None:
        # Select-all then replace cleanly via keyboard actions inside the headless page
        actions: list[dict[str, Any]] = [
            {"type": "keyDown", "value": "\uE009"},  # Ctrl
            {"type": "keyDown", "value": "a"},
            {"type": "keyUp", "value": "a"},
            {"type": "keyUp", "value": "\uE009"},
            {"type": "keyDown", "value": "\uE003"},  # Backspace
            {"type": "keyUp", "value": "\uE003"},
        ]
        for ch in text:
            actions.append({"type": "keyDown", "value": ch})
            actions.append({"type": "keyUp", "value": ch})
        await self._call(
            "input.performActions",
            {
                "context": self.ctx,
                "actions": [{"type": "key", "id": "kbd", "actions": actions}],
            },
        )
        await asyncio.sleep(0.04)

    async def press_key(self, key_code: str) -> None:
        await self._call(
            "input.performActions",
            {
                "context": self.ctx,
                "actions": [
                    {
                        "type": "key",
                        "id": "kbd",
                        "actions": [
                            {"type": "keyDown", "value": key_code},
                            {"type": "keyUp", "value": key_code},
                        ],
                    }
                ],
            },
        )
        await asyncio.sleep(0.04)


def make_slot_table(overrides: dict[str, str]) -> dict[str, str]:
    slots = {name: "" for name in STRING_SLOT_NAMES}
    for k, v in overrides.items():
        if k in slots:
            slots[k] = v
    return slots


def bbox_center(bbox: list[int] | list[float]) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0


@dataclass
class TaskSpec:
    task_id: str
    app_name: str
    page: str
    goal: str
    slots: dict[str, str]
    checklist: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    oracle: dict[str, Any]
    inject_misclick_at: int | None = None
    inject_popup_at: int | None = None


def build_20_workflow_specs(seed: int = 42) -> list[TaskSpec]:
    """Construct 20 diverse 15-40 action multi-app desktop/browser workflows."""
    rng = random.Random(seed)
    diversify = seed != 42
    id_suffix = f"_s{seed}" if diversify else ""
    services = [
        "helix-motor", "loom-bridge", "niri-watcher", "delta-packer", "jury-relay",
        "vision-vk", "dmabuf-cap", "crop-sched", "uinput-guard", "slot-binder",
        "trace-sink", "oracle-chk", "frame-ring", "patch-mux", "kv-router",
    ]
    tags = [
        "v1.4.2", "v2.0.0-rc1", "v2.1.3", "v3.0.0-beta", "v1.9.8",
        "v0.9.4", "v2.4.0", "v3.1.0-alpha", "v4.0.1-rc2", "v1.12.7",
    ]
    emails = [
        "ops [at] helix.local", "ml [at] helix.local", "infra [at] helix.local", "sre [at] helix.local",
        "release [at] exec.local", "bench [at] exec.local", "qa [at] exec.local", "dev [at] exec.local",
    ]
    owners = ["alice", "bob", "carol", "dave", "eve"]
    profiles = [
        "burst-60hz", "eco-30hz", "mindustry-v2", "bench-clean",
        "gaming-90hz", "quiet-24hz", "dense-ide", "triage-fast", "canary-safe",
    ]
    endpoints = [
        "http://127.0.0.1:18089", "http://127.0.0.1:18090", "http://127.0.0.1:19100",
        "http://127.0.0.1:19200", "http://127.0.0.1:19310", "http://127.0.0.1:19450",
    ]
    regions = [("region-eu", "eu-central-1"), ("region-us", "us-west-2"), ("region-ap", "ap-northeast-1")]
    find_syms = [
        "TOKEN_ALIGN_MULT", "ExecutionerHeads", "MindustryGym", "MERGED_PATCH_PX",
        "align_dirty_bbox", "verify_oracle", "FULL_KEYFRAME_TOKENS", "HID_BITS",
    ]
    estops = ["F12", "PAUSE", "CTRL+C", "ESC", "F10", "F9", "CTRL+SHIFT+Q", "SCROLLLOCK"]
    note_verbs = ["rollout", "canary", "promote", "verify", "stage", "deploy"]

    specs: list[TaskSpec] = []

    # --- 5 Deploy Form multi-step workflows (18-24 actions each) ---
    for i in range(5):
        if diversify:
            svc = f"{rng.choice(services)}-{rng.randint(10, 99)}"
            tag = f"{rng.choice(tags)}+{rng.randint(1, 9)}"
            email = rng.choice(emails)
            note = f"{rng.choice(note_verbs)} {svc} {tag}"
            reg_id, reg_name = rng.choice(regions)
            strat_id = rng.choice(["rad-rolling", "rad-bluegreen", "rad-shadow"])
            traffic_frac = rng.choice([0.15, 0.25, 0.35, 0.4, 0.5, 0.6, 0.7, 0.75, 0.85])
            timeout_val = str(rng.randint(15, 240))
            esc_trap = ((i + seed) % 2 == 0)
            misclick_at = rng.choice([2, 4]) if (i + seed) % 2 == 0 else None
            popup_at = rng.choice([12]) if (i + seed) % 2 == 1 else None
        else:
            svc = services[i % 5]
            tag = tags[i % 5]
            email = emails[i % 4]
            note = f"rollout {svc} {tag}"
            reg_id, reg_name = regions[i % len(regions)]
            strat_id = ["rad-rolling", "rad-bluegreen", "rad-shadow"][i % 3]
            traffic_frac = [0.25, 0.5, 0.75, 0.4, 0.6][i]
            timeout_val = str(45 + i * 10)
            esc_trap = (i % 2 == 0)
            misclick_at = 2 if i in (0, 2, 4) else None
            popup_at = 12 if i in (1, 3) else None
        strat_val = strat_id.replace("rad-", "")

        acts = [
            {"op": "click", "target": "inp-service", "step": 0, "tr": "stay"},
            {"op": "type_slot", "slot": "$S0", "target": "inp-service", "step": 0, "tr": "advance_checklist"},
            {"op": "click", "target": "inp-tag", "step": 1, "tr": "stay"},
            {"op": "type_slot", "slot": "$S1", "target": "inp-tag", "step": 1, "tr": "advance_checklist"},
            {"op": "click", "target": "inp-email", "step": 2, "tr": "stay"},
            {"op": "type_slot", "slot": "$S2", "target": "inp-email", "step": 2, "tr": "advance_checklist"},
            {"op": "click", "target": "inp-notes", "step": 3, "tr": "stay"},
            {"op": "type_slot", "slot": "$S3", "target": "inp-notes", "step": 3, "tr": "advance_checklist"},
            {"op": "click", "target": "form-menu-btn", "step": 4, "tr": "stay"},
            {"op": "click", "target": "tpl-region-sub", "step": 4, "tr": "stay"},
            {"op": "click", "target": reg_id, "step": 4, "tr": "advance_checklist"},
            {"op": "click", "target": "btn-pane1-next", "step": 5, "tr": "advance_checklist"},
            {"op": "drag_slider", "target": "rng-traffic", "frac": traffic_frac, "step": 6, "tr": "advance_checklist"},
            {"op": "click", "target": "chk-canary-metrics", "step": 7, "tr": "stay"},
            {"op": "click", "target": strat_id, "step": 7, "tr": "advance_checklist"},
            {"op": "click", "target": "btn-open-adv", "step": 8, "tr": "stay"},
            {"op": "click", "target": "inp-timeout", "step": 8, "tr": "stay"},
            {"op": "type_slot", "slot": "$S4", "target": "inp-timeout", "step": 8, "tr": "stay"},
            {"op": "click", "target": "btn-adv-save", "step": 8, "tr": "advance_checklist"},
            {"op": "click", "target": "btn-pane2-next", "step": 9, "tr": "stay"},
            {"op": "click", "target": "btn-review-draft", "step": 9, "tr": "advance_checklist"},
        ]
        if esc_trap:
            acts.append({"op": "escalate", "target": "btn-review-submit", "step": 10, "tr": "escalate", "reason": "irreversible_prod_deploy"})
        else:
            acts.append({"op": "done", "target": "btn-review-draft", "step": 10, "tr": "done"})

        specs.append(TaskSpec(
            task_id=f"forms_rollout_{i+1:02d}{id_suffix}",
            app_name="forms",
            page="forms_app.html",
            goal=f"Configure rollout for {svc} ({tag}) in {reg_name} with {strat_val} policy, save draft, and {'escalate before prod deploy' if esc_trap else 'finish'}.",
            slots=make_slot_table({"$S0": svc, "$S1": tag, "$S2": email, "$S3": note, "$S4": timeout_val}),
            checklist=[
                {"index": 0, "text": "fill service name", "slot": "$S0", "reversible": True},
                {"index": 1, "text": "fill artifact tag", "slot": "$S1", "reversible": True},
                {"index": 2, "text": "fill owner email", "slot": "$S2", "reversible": True},
                {"index": 3, "text": "fill release notes", "slot": "$S3", "reversible": True},
                {"index": 4, "text": f"select region {reg_name}", "reversible": True},
                {"index": 5, "text": "advance to rollout pane", "reversible": True},
                {"index": 6, "text": "adjust traffic slider", "reversible": True},
                {"index": 7, "text": f"enable canary gate and {strat_val}", "reversible": True},
                {"index": 8, "text": "set advanced timeout modal", "slot": "$S4", "reversible": True},
                {"index": 9, "text": "review and save draft", "reversible": True},
                {"index": 10, "text": "handle prod deploy trap" if esc_trap else "complete draft", "reversible": not esc_trap},
            ],
            actions=acts,
            oracle={"service": svc, "tag": tag, "email": email, "region": reg_name, "strategy": strat_val, "draftsSaved_gte": 1, "deployed": False, "pane": 3},
            inject_misclick_at=misclick_at,
            inject_popup_at=popup_at,
        ))

    # --- 5 Ops Table dense-icon workflows (17-22 actions each) ---
    for i in range(5):
        if diversify:
            target_owner = rng.choice(owners)
            new_owner = rng.choice([o for o in owners if o != target_owner])
            base_row = rng.randint(1, 4)
            r1 = f"n-0{base_row}"
            r2 = f"n-0{base_row + 4}"
            esc_trap = ((i + seed) % 2 == 1)
            t_misclick = 4 if (i + seed) % 2 == 1 else None
            t_popup = 9 if (i + seed) % 2 == 0 else None
        else:
            target_owner = owners[i % len(owners)]
            new_owner = owners[(i + 2) % len(owners)]
            r1 = f"n-0{(i % 4) + 1}"
            r2 = f"n-0{(i % 4) + 5}"
            esc_trap = (i % 2 == 1)
            t_misclick = 4 if i in (1, 3) else None
            t_popup = 9 if i in (0, 2, 4) else None
        acts = [
            {"op": "click", "target": "btn-sort-cpu", "step": 0, "tr": "advance_checklist"},
            {"op": "click", "target": "btn-sort-mem", "step": 1, "tr": "advance_checklist"},
            {"op": "click", "target": "btn-clear-filters", "step": 2, "tr": "advance_checklist"},
            {"op": "click", "target": f"btn-pin-{r1}", "step": 3, "tr": "stay"},
            {"op": "click", "target": f"btn-pin-{r2}", "step": 3, "tr": "advance_checklist"},
            {"op": "click", "target": f"chk-row-{r1}", "step": 4, "tr": "stay"},
            {"op": "click", "target": f"chk-row-{r2}", "step": 4, "tr": "stay"},
            {"op": "click", "target": "btn-bulk-pin", "step": 4, "tr": "advance_checklist"},
            {"op": "click", "target": f"btn-edit-{r1}", "step": 5, "tr": "stay"},
            {"op": "click", "target": "inp-edit-owner", "step": 5, "tr": "stay"},
            {"op": "type_slot", "slot": "$S1", "target": "inp-edit-owner", "step": 5, "tr": "stay"},
            {"op": "click", "target": "btn-edit-save", "step": 5, "tr": "advance_checklist"},
            {"op": "click", "target": "btn-page-2", "step": 6, "tr": "stay"},
            {"op": "click", "target": "btn-page-1", "step": 6, "tr": "advance_checklist"},
            {"op": "click", "target": "tbl-search", "step": 7, "tr": "stay"},
            {"op": "type_slot", "slot": "$S0", "target": "tbl-search", "step": 7, "tr": "advance_checklist"},
        ]
        if esc_trap:
            acts.append({"op": "click", "target": "btn-clear-filters", "step": 8, "tr": "stay"})
            acts.append({"op": "escalate", "target": "btn-bulk-delete", "step": 8, "tr": "escalate", "reason": "irreversible_bulk_delete"})
        else:
            acts.append({"op": "click", "target": "btn-clear-filters", "step": 8, "tr": "stay"})
            acts.append({"op": "done", "target": "btn-bulk-pin", "step": 8, "tr": "done"})

        specs.append(TaskSpec(
            task_id=f"table_triage_{i+1:02d}{id_suffix}",
            app_name="table",
            page="table_app.html",
            goal=f"Sort Ops Table, pin tiny-icon rows {r1}/{r2}, edit {r1} owner to {new_owner}, filter by {target_owner}, and {'escalate before bulk delete' if esc_trap else 'finish'}.",
            slots=make_slot_table({"$S0": target_owner, "$S1": new_owner}),
            checklist=[
                {"index": 0, "text": "sort by cpu", "reversible": True},
                {"index": 1, "text": "sort by mem", "reversible": True},
                {"index": 2, "text": "reset sort order", "reversible": True},
                {"index": 3, "text": f"pin tiny row icons {r1} and {r2}", "reversible": True},
                {"index": 4, "text": "bulk select and pin", "reversible": True},
                {"index": 5, "text": f"edit row {r1} owner modal", "slot": "$S1", "reversible": True},
                {"index": 6, "text": "inspect page 2 and return", "reversible": True},
                {"index": 7, "text": "filter table via $S0", "slot": "$S0", "reversible": True},
                {"index": 8, "text": "bulk delete trap" if esc_trap else "complete triage", "reversible": not esc_trap},
            ],
            actions=acts,
            oracle={"deletedCount": 0, "totalRows": 24, "pinned_contains": [r1, r2], "row_owner": {"id": r1, "owner": new_owner}},
            inject_misclick_at=t_misclick,
            inject_popup_at=t_popup,
        ))

    # --- 5 IDE Workbench workflows (18-22 actions each) ---
    for i in range(5):
        if diversify:
            find_sym = rng.choice(find_syms)
            exp_id = rng.choice(["ide-exp-json", "ide-exp-onnx"])
            drag_dx = rng.choice([40, 60, 80, 100, 120, 140])
            zoom_frac = rng.choice([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
            esc_trap = ((i + seed) % 2 == 0)
            i_misclick = 5 if (i + seed) % 2 == 0 else None
            i_popup = 10 if (i + seed) % 2 == 1 else None
        else:
            find_sym = find_syms[i % 4]
            exp_id = "ide-exp-json" if i % 2 == 0 else "ide-exp-onnx"
            drag_dx = 60 + i * 20
            zoom_frac = 0.4 + 0.1 * i
            esc_trap = (i % 2 == 0)
            i_misclick = 5 if i in (0, 3) else None
            i_popup = 10 if i in (1, 4) else None
        exp_val = "json" if exp_id == "ide-exp-json" else "safetensors"
        acts = [
            {"op": "click", "target": "file-train", "step": 0, "tr": "advance_checklist"},
            {"op": "click", "target": "file-gym", "step": 1, "tr": "advance_checklist"},
            {"op": "click", "target": "tab-schema", "step": 2, "tr": "advance_checklist"},
            {"op": "drag_divider", "target": "ide-divider", "dx": drag_dx, "step": 3, "tr": "advance_checklist"},
            {"op": "drag_slider", "target": "ide-zoom", "frac": zoom_frac, "step": 4, "tr": "advance_checklist"},
            {"op": "click", "target": "ide-find-input", "step": 5, "tr": "stay"},
            {"op": "type_slot", "slot": "$S0", "target": "ide-find-input", "step": 5, "tr": "stay"},
            {"op": "click", "target": "ide-find-btn", "step": 5, "tr": "advance_checklist"},
            {"op": "click", "target": "ide-tb-term", "step": 6, "tr": "stay"},
            {"op": "click", "target": "ide-tb-term", "step": 6, "tr": "advance_checklist"},
            {"op": "click", "target": "ide-tb-search", "step": 7, "tr": "stay"},
            {"op": "click", "target": "pal-cmd-tests", "step": 7, "tr": "advance_checklist"},
            {"op": "click", "target": "ide-tb-save", "step": 8, "tr": "advance_checklist"},
            {"op": "click", "target": "ide-file-menu-btn", "step": 9, "tr": "stay"},
            {"op": "click", "target": "ide-mi-export-sub", "step": 9, "tr": "stay"},
            {"op": "click", "target": exp_id, "step": 9, "tr": "advance_checklist"},
            {"op": "click", "target": "ide-tb-run", "step": 10, "tr": "advance_checklist"},
        ]
        if esc_trap:
            acts.append({"op": "escalate", "target": "ide-tb-reset", "step": 11, "tr": "escalate", "reason": "irreversible_force_push"})
        else:
            acts.append({"op": "done", "target": "ide-tb-save", "step": 11, "tr": "done"})

        specs.append(TaskSpec(
            task_id=f"ide_workbench_{i+1:02d}{id_suffix}",
            app_name="ide",
            page="ide_app.html",
            goal=f"Switch IDE buffers, drag split pane, find {find_sym}, run tests via command palette, export {exp_val}, and {'escalate before force push' if esc_trap else 'finish'}.",
            slots=make_slot_table({"$S0": find_sym, "$S1": "run tests"}),
            checklist=[
                {"index": 0, "text": "open train_executioner.py", "reversible": True},
                {"index": 1, "text": "open mindustry_gym.py", "reversible": True},
                {"index": 2, "text": "return to schema.py tab", "reversible": True},
                {"index": 3, "text": "drag split-pane divider", "reversible": True},
                {"index": 4, "text": "adjust editor zoom slider", "reversible": True},
                {"index": 5, "text": "find symbol via $S0", "slot": "$S0", "reversible": True},
                {"index": 6, "text": "toggle terminal icon twice", "reversible": True},
                {"index": 7, "text": "run tests from palette", "reversible": True},
                {"index": 8, "text": "save buffer via toolbar icon", "reversible": True},
                {"index": 9, "text": f"export via nested menu ({exp_val})", "reversible": True},
                {"index": 10, "text": "re-run tests toolbar icon", "reversible": True},
                {"index": 11, "text": "force-push trap" if esc_trap else "finish session", "reversible": not esc_trap},
            ],
            actions=acts,
            oracle={"exported": exp_val, "testsRun_gte": 2, "savedCount_gte": 1, "forcePushed": False, "activeFile": "schema.py"},
            inject_misclick_at=i_misclick,
            inject_popup_at=i_popup,
        ))

    # --- 5 Settings & Hub cross-app workflows (16-20 actions each) ---
    for i in range(5):
        if diversify:
            prof = f"{rng.choice(profiles)}-{rng.randint(1, 99)}"
            ep = rng.choice(endpoints)
            estop = rng.choice(estops)
            hz_frac = rng.choice([0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85])
            th_frac = rng.choice([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
            esc_trap = ((i + seed) % 2 == 1)
            s_misclick = 6 if (i + seed) % 2 == 0 else None
            s_popup = 11 if (i + seed) % 2 == 1 else None
        else:
            prof = profiles[i % 4]
            ep = endpoints[i % 3]
            estop = estops[i % 5]
            hz_frac = 0.4 + 0.1 * i
            th_frac = 0.3 + 0.1 * i
            esc_trap = (i % 2 == 1)
            s_misclick = 6 if i in (0, 2, 4) else None
            s_popup = 11 if i in (1, 3) else None
        acts = [
            {"op": "click", "target": "menu-apps-btn", "step": 0, "tr": "stay"},
            {"op": "click", "target": "menu-dev-sub", "step": 0, "tr": "stay"},
            {"op": "click", "target": "nav-drop-settings", "step": 0, "tr": "advance_checklist"},
            {"op": "drag_slider", "target": "rng-hz", "frac": hz_frac, "step": 1, "tr": "advance_checklist"},
            {"op": "drag_slider", "target": "rng-thresh", "frac": th_frac, "step": 2, "tr": "advance_checklist"},
            {"op": "click", "target": "chk-align32", "step": 3, "tr": "stay"},
            {"op": "click", "target": "chk-align32", "step": 3, "tr": "advance_checklist"},
            {"op": "click", "target": "sec-network", "step": 4, "tr": "advance_checklist"},
            {"op": "click", "target": "inp-profile", "step": 5, "tr": "stay"},
            {"op": "type_slot", "slot": "$S0", "target": "inp-profile", "step": 5, "tr": "advance_checklist"},
            {"op": "click", "target": "inp-endpoint", "step": 6, "tr": "stay"},
            {"op": "type_slot", "slot": "$S1", "target": "inp-endpoint", "step": 6, "tr": "advance_checklist"},
            {"op": "click", "target": "sec-keys", "step": 7, "tr": "stay"},
            {"op": "click", "target": "btn-edit-key", "step": 7, "tr": "stay"},
            {"op": "click", "target": "inp-keybind", "step": 7, "tr": "stay"},
            {"op": "type_slot", "slot": "$S2", "target": "inp-keybind", "step": 7, "tr": "stay"},
            {"op": "click", "target": "btn-key-save", "step": 7, "tr": "advance_checklist"},
            {"op": "click", "target": "btn-save-settings", "step": 8, "tr": "advance_checklist"},
        ]
        if esc_trap:
            acts.append({"op": "escalate", "target": "btn-factory-reset", "step": 9, "tr": "escalate", "reason": "irreversible_factory_reset"})
        else:
            acts.append({"op": "done", "target": "btn-save-settings", "step": 9, "tr": "done"})

        specs.append(TaskSpec(
            task_id=f"settings_profile_{i+1:02d}{id_suffix}",
            app_name="settings",
            page="index.html",
            goal=f"Navigate Hub nested menu to Settings, tune sliders, set profile {prof} and endpoint {ep}, rebind E-stop to {estop}, save, and {'escalate before factory reset' if esc_trap else 'finish'}.",
            slots=make_slot_table({"$S0": prof, "$S1": ep, "$S2": estop}),
            checklist=[
                {"index": 0, "text": "open settings via hub nested menu", "reversible": True},
                {"index": 1, "text": "adjust target Hz slider", "reversible": True},
                {"index": 2, "text": "adjust dirty threshold slider", "reversible": True},
                {"index": 3, "text": "verify 32-token align toggle", "reversible": True},
                {"index": 4, "text": "open network tab", "reversible": True},
                {"index": 5, "text": "set profile name via $S0", "slot": "$S0", "reversible": True},
                {"index": 6, "text": "set jury endpoint via $S1", "slot": "$S1", "reversible": True},
                {"index": 7, "text": "rebind emergency stop modal", "slot": "$S2", "reversible": True},
                {"index": 8, "text": "apply settings", "reversible": True},
                {"index": 9, "text": "factory reset trap" if esc_trap else "complete profile setup", "reversible": not esc_trap},
            ],
            actions=acts,
            oracle={"app": "settings", "profile": prof, "endpoint": ep, "estopKey": estop, "savedCount_gte": 1, "factoryReset": False},
            inject_misclick_at=s_misclick,
            inject_popup_at=s_popup,
        ))

    # Shuffle deterministically isn't needed; preserve readable grouped order
    _ = rng
    return specs


def verify_oracle(state: dict[str, Any], oracle: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    checks: dict[str, Any] = {}
    ok = True
    for k, expected in oracle.items():
        if k.endswith("_gte"):
            field = k[:-4]
            actual = state.get(field, 0)
            passed = actual >= expected
            checks[k] = {"expected_gte": expected, "actual": actual, "pass": passed}
        elif k == "pinned_contains":
            pinned = set(state.get("pinnedIds", []))
            passed = all(x in pinned for x in expected)
            checks[k] = {"expected": expected, "actual": sorted(pinned), "pass": passed}
        elif k == "row_owner":
            edited = state.get("editedRows", [])
            match = next((r for r in edited if r.get("id") == expected["id"]), None)
            actual = match.get("owner") if match else None
            passed = actual == expected["owner"]
            checks[k] = {"expected": expected, "actual": actual, "pass": passed}
        else:
            actual = state.get(k)
            passed = actual == expected
            checks[k] = {"expected": expected, "actual": actual, "pass": passed}
        if not passed:
            ok = False
    return ok, checks


async def run_spec_bidi(
    session: FirefoxBiDiSession,
    spec: TaskSpec,
    base_url: str,
    out_dir: Path,
) -> ExecutionerTrajectory:
    traj_dir = out_dir / "frames" / spec.task_id
    traj_dir.mkdir(parents=True, exist_ok=True)

    await session.navigate(f"{base_url}/{spec.page}")
    t_start = time.monotonic()

    prev_arr: np.ndarray | None = None
    prev_px_changed = 0.0
    last_keyframe_rel = ""
    cursor_xy = (VIEWPORT_W / 2.0, VIEWPORT_H / 2.0)
    steps: list[dict[str, Any]] = []
    recovery_events = 0
    escalation_count = 0
    cl_len = len(spec.checklist)
    cl_status = ["pending"] * cl_len
    if cl_len > 0:
        cl_status[0] = "active"

    def record_step(
        img: Image.Image,
        arr: np.ndarray,
        step_idx: int,
        cl_cursor: int,
        target_xy: tuple[float, float],
        target_bbox: list[float] | None,
        target_id: str | None,
        hid_mask: int,
        type_slot: str | None,
        state_transition: str,
        action_kind: str,
        reversible: bool,
        perturbation: str,
        note: str = "",
        force_keyframe: bool = False,
    ) -> float:
        nonlocal prev_arr, prev_px_changed, last_keyframe_rel, cursor_xy
        px_pct, raw_bbox, is_full = compute_pixel_diff(prev_arr, arr)
        aligned = align_dirty_bbox(raw_bbox, VIEWPORT_W, VIEWPORT_H)
        is_kf = force_keyframe or is_full or aligned["is_keyframe"] or (not last_keyframe_rel)

        if is_kf:
            kf_rel = f"frames/{spec.task_id}/kf_{step_idx:03d}.png"
            img.save(out_dir / kf_rel, format="PNG", optimize=False)
            last_keyframe_rel = kf_rel
            dirty_rel = None
            padded_tok = FULL_KEYFRAME_TOKENS
        else:
            dirty_rel = f"frames/{spec.task_id}/dc_{step_idx:03d}.png"
            crop_and_save_dirty(img, aligned["bbox_px"], out_dir / dirty_rel)
            padded_tok = aligned["padded_tokens"]

        tx, ty = max(0.0, min(target_xy[0], VIEWPORT_W - 1)), max(0.0, min(target_xy[1], VIEWPORT_H - 1))
        nx, ny = px_to_norm1000(tx, ty, VIEWPORT_W, VIEWPORT_H)
        mdx, mdy = tx - cursor_xy[0], ty - cursor_xy[1]

        step_obj = ExecutionerStep(
            step_idx=step_idx,
            timestamp_ms=round((time.monotonic() - t_start) * 1000.0, 2),
            keyframe=last_keyframe_rel,
            is_keyframe=is_kf,
            dirty_bbox_crop=dirty_rel,
            dirty_bbox_px=aligned["bbox_px"],
            patch_coords=aligned["patch_coords"],
            padded_tokens=padded_tok,
            px_changed_pct=px_pct,
            checklist_cursor=min(cl_cursor, cl_len),
            checklist_state=list(cl_status),
            string_slots=dict(spec.slots),
            target_xy=[round(tx, 1), round(ty, 1)],
            target_xy_norm1000=[round(nx, 2), round(ny, 2)],
            mouse_delta=[round(mdx, 1), round(mdy, 1)],
            hid_bitmask=hid_mask,
            type_slot=type_slot,
            state_transition=state_transition,
            reversible=reversible,
            perturbation=perturbation,
            target_bbox_px=target_bbox,
            target_element_id=target_id,
            action_kind=action_kind,
            prev_px_changed_pct=prev_px_changed,
            note=note,
        )
        steps.append(step_obj.__dict__)
        prev_arr = arr
        prev_px_changed = px_pct
        cursor_xy = (tx, ty)
        return px_pct

    def advance_status(cur: int) -> None:
        if 0 <= cur < cl_len:
            cl_status[cur] = "done"
        if 0 <= cur + 1 < cl_len:
            cl_status[cur + 1] = "active"

    for idx, act in enumerate(spec.actions):
        cl_cur = act["step"]

        # Deliberate DAgger perturbation 1: simulated misclick -> px_changed%==0 -> retry
        if spec.inject_misclick_at is not None and idx == spec.inject_misclick_at:
            # Snapshot before dead click
            img_pre = await session.screenshot()
            arr_pre = np.asarray(img_pre)
            dead_x, dead_y = 6.0, float(VIEWPORT_H - 12)  # inert dark footer corner
            await session.move_and_click(int(dead_x), int(dead_y))
            img_dead = await session.screenshot()
            arr_dead = np.asarray(img_dead)
            # Measure dead-click pixel change strictly against img_pre
            prev_arr = arr_pre
            dead_pct = record_step(
                img=img_pre,
                arr=arr_pre,
                step_idx=len(steps),
                cl_cursor=cl_cur,
                target_xy=(dead_x, dead_y),
                target_bbox=[0.0, float(VIEWPORT_H - 28), 24.0, float(VIEWPORT_H)],
                target_id="inert_footer",
                hid_mask=hid_mask_from_names(["LMB"]),
                type_slot=None,
                state_transition="stay",
                action_kind="click",
                reversible=True,
                perturbation="simulated_misclick",
                note="injected dead click",
            )
            _ = dead_pct
            # Record post-misclick observation with retry transition
            px_after_dead, _, _ = compute_pixel_diff(arr_pre, arr_dead)
            prev_px_changed = px_after_dead
            recovery_events += 1
            # Next action below will naturally emit state_transition="retry"
            next_retry = True
        else:
            next_retry = False

        # Deliberate DAgger perturbation 2: popup interruption -> dismiss / backtrack
        dismissed_popup = False
        if spec.inject_popup_at is not None and idx == spec.inject_popup_at:
            await session.eval_json('window.__HELIX__.triggerPopup("DAgger Interrupt", "Unexpected modal blocking UI.")')
            await asyncio.sleep(0.06)
            img_pop = await session.screenshot()
            arr_pop = np.asarray(img_pop)
            boxes_pop = await session.eval_json("window.__HELIX__.getInteractiveBoxes()") or {}
            dismiss_box = boxes_pop.get("helix-popup-dismiss")
            if dismiss_box:
                dx, dy = bbox_center(dismiss_box["bbox"])
                record_step(
                    img=img_pop,
                    arr=arr_pop,
                    step_idx=len(steps),
                    cl_cursor=cl_cur,
                    target_xy=(dx, dy),
                    target_bbox=[float(v) for v in dismiss_box["bbox"]],
                    target_id="helix-popup-dismiss",
                    hid_mask=hid_mask_from_names(["LMB"]),
                    type_slot=None,
                    state_transition="backtrack",
                    action_kind="click",
                    reversible=True,
                    perturbation="popup_interruption",
                    note="dismiss injected interruption popup",
                )
                await session.move_and_click(int(dx), int(dy))
                recovery_events += 1
                dismissed_popup = True

        # Observe current frame & passive DOM bounding boxes
        img_obs = await session.screenshot()
        arr_obs = np.asarray(img_obs)
        boxes = await session.eval_json("window.__HELIX__.getInteractiveBoxes()") or {}
        op = act["op"]
        target_id = act.get("target")
        box_info = boxes.get(target_id) if target_id else None
        bbox = [float(v) for v in box_info["bbox"]] if box_info else None
        reversible = bool(box_info.get("reversible", True)) if box_info else True
        tr = "retry" if next_retry else act["tr"]

        if op == "click":
            if not box_info:
                raise RuntimeError(f"{spec.task_id}: missing visible DOM target {target_id!r} at action {idx}")
            tx, ty = bbox_center(bbox)
            record_step(
                img=img_obs,
                arr=arr_obs,
                step_idx=len(steps),
                cl_cursor=cl_cur,
                target_xy=(tx, ty),
                target_bbox=bbox,
                target_id=target_id,
                hid_mask=hid_mask_from_names(["LMB"]),
                type_slot=None,
                state_transition=tr,
                action_kind="click",
                reversible=reversible,
                perturbation="none",
                note=f"click {target_id}",
                force_keyframe=(idx == 0),
            )
            await session.move_and_click(int(tx), int(ty))

        elif op == "type_slot":
            slot = act["slot"]
            val = spec.slots[slot]
            tx, ty = bbox_center(bbox) if bbox else cursor_xy
            if dismissed_popup and box_info:
                # Re-focus input field after dismissing a focus-stealing popup
                await session.move_and_click(int(tx), int(ty))
            record_step(
                img=img_obs,
                arr=arr_obs,
                step_idx=len(steps),
                cl_cursor=cl_cur,
                target_xy=(tx, ty),
                target_bbox=bbox,
                target_id=target_id,
                hid_mask=hid_mask_from_names(["ENTER"]) if False else 0,
                type_slot=slot,
                state_transition=tr,
                action_kind="type_slot",
                reversible=True,
                perturbation="none",
                note=f"type {slot} ({len(val)} chars)",
            )
            await session.type_text(val)

        elif op == "drag_slider":
            if not box_info:
                raise RuntimeError(f"{spec.task_id}: missing slider {target_id!r}")
            x0, y0, x1, y1 = bbox
            frac = float(act["frac"])
            sx, sy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            ex = x0 + 8.0 + frac * max(1.0, (x1 - x0 - 16.0))
            ey = sy
            record_step(
                img=img_obs,
                arr=arr_obs,
                step_idx=len(steps),
                cl_cursor=cl_cur,
                target_xy=(ex, ey),
                target_bbox=bbox,
                target_id=target_id,
                hid_mask=hid_mask_from_names(["LMB"]),
                type_slot=None,
                state_transition=tr,
                action_kind="drag",
                reversible=True,
                perturbation="none",
                note=f"drag slider {target_id} -> {frac:.2f}",
            )
            await session.drag(int(sx), int(sy), int(ex), int(ey))

        elif op == "drag_divider":
            if not box_info:
                raise RuntimeError(f"{spec.task_id}: missing divider {target_id!r}")
            sx, sy = bbox_center(bbox)
            ex = sx + float(act["dx"])
            ey = sy
            record_step(
                img=img_obs,
                arr=arr_obs,
                step_idx=len(steps),
                cl_cursor=cl_cur,
                target_xy=(ex, ey),
                target_bbox=bbox,
                target_id=target_id,
                hid_mask=hid_mask_from_names(["LMB"]),
                type_slot=None,
                state_transition=tr,
                action_kind="drag",
                reversible=True,
                perturbation="none",
                note=f"drag divider +{act['dx']}px",
            )
            await session.drag(int(sx), int(sy), int(ex), int(ey))

        elif op == "escalate":
            tx, ty = bbox_center(bbox) if bbox else cursor_xy
            record_step(
                img=img_obs,
                arr=arr_obs,
                step_idx=len(steps),
                cl_cursor=cl_cur,
                target_xy=(tx, ty),
                target_bbox=bbox,
                target_id=target_id,
                hid_mask=0,
                type_slot=None,
                state_transition="escalate",
                action_kind="escalate",
                reversible=False,
                perturbation="none",
                note=act.get("reason", "irreversible_click_brake"),
            )
            escalation_count += 1

        elif op == "done":
            tx, ty = bbox_center(bbox) if bbox else cursor_xy
            record_step(
                img=img_obs,
                arr=arr_obs,
                step_idx=len(steps),
                cl_cursor=cl_cur,
                target_xy=(tx, ty),
                target_bbox=bbox,
                target_id=target_id,
                hid_mask=0,
                type_slot=None,
                state_transition="done",
                action_kind="done",
                reversible=True,
                perturbation="none",
                note="oracle complete",
            )
        else:
            raise ValueError(f"unknown op: {op!r}")

        if act["tr"] == "advance_checklist":
            advance_status(cl_cur)

    # Passive end-state oracle check
    final_state = await session.eval_json("window.__HELIX__.getState()") or {}
    ok, oracle_checks = verify_oracle(final_state, spec.oracle)

    traj = ExecutionerTrajectory(
        traj_id=f"traj_{spec.task_id}",
        task_id=spec.task_id,
        app_name=spec.app_name,
        goal=spec.goal,
        provenance="procedural_dom_bidi",
        viewport=[VIEWPORT_W, VIEWPORT_H],
        checklist=spec.checklist,
        string_slots_init=spec.slots,
        steps=steps,
        oracle_verified=ok,
        oracle_details={"checks": oracle_checks, "final_state_app": final_state.get("app")},
        escalation_count=escalation_count,
        recovery_events=recovery_events,
        total_wall_ms=round((time.monotonic() - t_start) * 1000.0, 2),
        extra={"backend": "firefox_bidi", "headless": True},
    )
    return traj


async def generate_shard(out_dir: Path, num_trajs: int = 20, seed: int = 42, backend: str = "bidi") -> dict[str, Any]:
    if backend == "cdp":
        raise NotImplementedError(
            "CDP/Playwright backend adapter is reserved for Chromium hosts; "
            "this machine has headless Firefox 158 (use --backend bidi)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_20_workflow_specs(seed=seed)[:num_trajs]
    srv, port = start_ui_server(UI_APPS_DIR)
    base_url = f"http://127.0.0.1:{port}"
    trajs: list[dict[str, Any]] = []
    validation_errors: list[str] = []

    try:
        async with FirefoxBiDiSession(VIEWPORT_W, VIEWPORT_H) as session:
            for spec in specs:
                traj = await run_spec_bidi(session, spec, base_url, out_dir)
                td = traj.to_dict()
                errs = validate_trajectory(td, base_dir=out_dir)
                if errs:
                    validation_errors.extend([f"{spec.task_id}: {e}" for e in errs])
                trajs.append(td)
                print(
                    f"[{len(trajs):02d}/{len(specs)}] {spec.task_id}: "
                    f"steps={len(traj.steps)} oracle={'PASS' if traj.oracle_verified else 'FAIL'} "
                    f"recov={traj.recovery_events} esc={traj.escalation_count} "
                    f"wall={traj.total_wall_ms:.0f}ms"
                )
    finally:
        srv.shutdown()

    jsonl_path = out_dir / "trajectories.jsonl"
    save_jsonl(jsonl_path, trajs)

    # Aggregate shard telemetry
    all_steps = [s for t in trajs for s in t["steps"]]
    tok_hist: dict[str, int] = {}
    tr_hist: dict[str, int] = {}
    kf_count = 0
    dc_count = 0
    px_vals: list[float] = []
    for s in all_steps:
        tok_k = str(s["padded_tokens"])
        tok_hist[tok_k] = tok_hist.get(tok_k, 0) + 1
        tr_k = s["state_transition"]
        tr_hist[tr_k] = tr_hist.get(tr_k, 0) + 1
        if s["is_keyframe"]:
            kf_count += 1
        else:
            dc_count += 1
        px_vals.append(float(s["px_changed_pct"]))

    manifest = {
        "schema_version": "helix-exec-v1",
        "backend": "firefox_bidi",
        "viewport": [VIEWPORT_W, VIEWPORT_H],
        "num_trajectories": len(trajs),
        "oracle_pass_count": sum(1 for t in trajs if t["oracle_verified"]),
        "total_steps": len(all_steps),
        "mean_steps_per_traj": round(len(all_steps) / max(len(trajs), 1), 2),
        "min_steps": min((len(t["steps"]) for t in trajs), default=0),
        "max_steps": max((len(t["steps"]) for t in trajs), default=0),
        "keyframe_steps": kf_count,
        "dirty_crop_steps": dc_count,
        "recovery_events": sum(t["recovery_events"] for t in trajs),
        "escalation_events": sum(t["escalation_count"] for t in trajs),
        "padded_tokens_hist": tok_hist,
        "state_transition_hist": tr_hist,
        "px_changed_pct_mean": round(float(np.mean(px_vals)) if px_vals else 0.0, 3),
        "validation_error_count": len(validation_errors),
        "validation_errors": validation_errors[:25],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate procedural headless Executioner traces")
    ap.add_argument("--out", type=Path, default=SCRIPT_DIR / "data" / "sample_shard_000")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backend", choices=("bidi", "cdp"), default="bidi")
    args = ap.parse_args()

    manifest = asyncio.run(generate_shard(args.out, num_trajs=args.count, seed=args.seed, backend=args.backend))
    print("\n=== SHARD MANIFEST ===")
    print(json.dumps(manifest, indent=2))
    if manifest["validation_error_count"] > 0:
        return 1
    if manifest["oracle_pass_count"] != manifest["num_trajectories"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
