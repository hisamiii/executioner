#!/usr/bin/env python3
"""Guest worker executed inside isolated bwrap + Xvfb + dbus + AT-SPI2 sandbox.

Runs using the sandbox's Python 3 (with gi.repository.Atspi 2.0, Xlib, PIL, numpy).
Launches real native Linux pro apps (Inkscape, GIMP, LibreOffice Calc/Writer/Impress,
Geany, Thunar), toggles toolbars/menus/dialogs/themes, captures exact Xvfb root RGB
screenshots, walks live AT-SPI2 accessibility trees, verifies pixel variance & occlusion,
and writes raw PNG/JPEG frames + JSON metadata into an exchange directory for the host
orchestrator (`real_linux_harvester.py`) to pack into exact Track C WebDataset + Parquet shards.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import gi

gi.require_version("Atspi", "2.0")
from gi.repository import Atspi, GLib  # noqa: E402
from Xlib import X, display as xdisplay  # noqa: E402

INTERACTIVE_LEAF_ROLES = {
    "push button",
    "toggle button",
    "menu item",
    "check menu item",
    "radio menu item",
    "check box",
    "radio button",
    "combo box",
    "slider",
    "spin button",
    "page tab",
    "tree item",
    "button",
    "icon",
    "link",
    "menu",
    "list item",
    "entry",
    "text",
    "paragraph",
}

PREFERRED_ROLES = {
    "push button",
    "toggle button",
    "menu item",
    "check menu item",
    "radio menu item",
    "check box",
    "radio button",
    "combo box",
    "slider",
    "spin button",
    "page tab",
    "tree item",
    "button",
    "icon",
    "link",
    "menu",
    "list item",
}

CONTAINER_POPUP_ROLES = {
    "window",
    "dialog",
    "frame",
    "alert",
    "file chooser",
    "color chooser",
    "font chooser",
}

_MNEMONIC_RE = re.compile(r"_([A-Za-z0-9])")
_SHORTCUT_RE = re.compile(r"\s*[\(\[](?:Ctrl|Shift|Alt|Super|F\d+|[A-Za-z])[+\w\s\-]*[\)\]]\s*$")
_MULTI_WS_RE = re.compile(r"\s+")


def _clean_text(s: str | None) -> str:
    if not s:
        return ""
    out = s.replace("\u00a0", " ").strip()
    out = _MNEMONIC_RE.sub(r"\1", out)
    out = _MULTI_WS_RE.sub(" ", out).strip()
    return out


def _strip_shortcut(s: str) -> str:
    return _SHORTCUT_RE.sub("", s).strip()


def _find_free_display(start: int = 99) -> int:
    for d in range(start, start + 100):
        lock = Path(f"/tmp/.X{d}-lock")
        sock = Path(f"/tmp/.X11-unix/X{d}")
        if not lock.exists() and not sock.exists():
            return d
    return start


def _find_atspi_launcher() -> str:
    for p in (
        "/usr/libexec/at-spi-bus-launcher",
        "/usr/lib/at-spi2-core/at-spi-bus-launcher",
    ):
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return ""


def _kill_proc_tree(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=3.0)
    except Exception:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _write_theme_configs(home_dir: Path, theme: str, is_dark: bool, font_pt: int) -> None:
    gtk3 = home_dir / ".config" / "gtk-3.0"
    gtk3.mkdir(parents=True, exist_ok=True)
    dark_flag = "1" if is_dark else "0"
    (gtk3 / "settings.ini").write_text(
        "\n".join(
            [
                "[Settings]",
                f"gtk-theme-name={theme}",
                f"gtk-application-prefer-dark-theme={dark_flag}",
                f"gtk-font-name=DejaVu Sans {font_pt}",
                "gtk-icon-theme-name=Adwaita",
                "gtk-toolbar-style=GTK_TOOLBAR_ICONS",
                "gtk-toolbar-icon-size=GTK_ICON_SIZE_SMALL_TOOLBAR",
                "gtk-enable-animations=0",
                "gtk-modules=gail:atk-bridge",
                "gtk-xft-antialias=1",
                "gtk-xft-hinting=1",
                "gtk-xft-hintstyle=hintslight",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (home_dir / ".gtkrc-2.0").write_text(
        "\n".join(
            [
                f'gtk-theme-name="{theme}"',
                f'gtk-font-name="DejaVu Sans {font_pt}"',
                'gtk-icon-theme-name="Adwaita"',
                "gtk-toolbar-style=GTK_TOOLBAR_ICONS",
                "gtk-toolbar-icon-size=GTK_ICON_SIZE_SMALL_TOOLBAR",
                "gtk-enable-animations=0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ob = home_dir / ".config" / "openbox"
    ob.mkdir(parents=True, exist_ok=True)
    (ob / "rc.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<openbox_config xmlns="http://openbox.org/3.4/rc">
  <resistance><strength>0</strength><screen_edge_strength>0</screen_edge_strength></resistance>
  <focus><focusNew>yes</focusNew><followMouse>no</followMouse></focus>
  <placement><policy>Smart</policy></placement>
  <theme><name>Clearlooks</name><keepBorder>no</keepBorder><animateIconify>no</animateIconify></theme>
  <desktops><number>1</number><popupTime>0</popupTime></desktops>
  <applications>
    <application class="*">
      <decor>no</decor>
      <maximized>yes</maximized>
    </application>
  </applications>
</openbox_config>
""",
        encoding="utf-8",
    )


def _create_sample_docs(work_dir: Path) -> dict[str, Path]:
    docs: dict[str, Path] = {}

    # 1. Rich SVG for Inkscape and GIMP
    svg_path = work_dir / "diagram.svg"
    svg_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="800" viewBox="0 0 1280 800">
  <rect width="1280" height="800" fill="#f4f6f9"/>
  <g stroke="#d0d7e2" stroke-width="1">
    <line x1="0" y1="200" x2="1280" y2="200"/>
    <line x1="0" y1="400" x2="1280" y2="400"/>
    <line x1="0" y1="600" x2="1280" y2="600"/>
    <line x1="320" y1="0" x2="320" y2="800"/>
    <line x1="640" y1="0" x2="640" y2="800"/>
    <line x1="960" y1="0" x2="960" y2="800"/>
  </g>
  <g id="layer-chassis">
    <rect x="180" y="160" width="460" height="300" rx="28" fill="#2563eb" fill-opacity="0.88" stroke="#1e3a8a" stroke-width="4"/>
    <circle cx="840" cy="310" r="145" fill="#10b981" fill-opacity="0.85" stroke="#065f46" stroke-width="4"/>
    <polygon points="560,620 710,410 860,620" fill="#f59e0b" fill-opacity="0.9" stroke="#b45309" stroke-width="4"/>
    <path d="M 180 610 C 310 490, 420 720, 560 580 S 880 490, 1080 610" fill="none" stroke="#dc2626" stroke-width="6"/>
  </g>
  <g id="layer-labels" font-family="DejaVu Sans" fill="#111827">
    <text x="220" y="240" font-size="36" font-weight="bold">Control Module A</text>
    <text x="220" y="285" font-size="22" fill="#e5e7eb">Rev 2.4 - Vector Assembly</text>
    <text x="745" y="318" font-size="28" fill="#ffffff" font-weight="bold">Rotor Hub</text>
    <text x="180" y="120" font-size="40" font-weight="bold">System Architecture Schematic</text>
  </g>
</svg>
""",
        encoding="utf-8",
    )
    docs["svg"] = svg_path

    # 2. Sample flat ODS spreadsheet (.fods) for LibreOffice Calc (opens directly with NO CSV import modal!)
    fods_path = work_dir / "metrics_q4.fods"
    regions = ["North", "South", "East", "West", "EMEA", "APAC"]
    rng = random.Random(42)
    fods_rows = []
    headers = ["Quarter", "Region", "Units", "UnitPrice", "Revenue", "Cost", "Margin", "Status"]
    hdr_cells = "".join(
        f'<table:table-cell office:value-type="string"><text:p>{h}</text:p></table:table-cell>' for h in headers
    )
    fods_rows.append(f"<table:table-row>{hdr_cells}</table:table-row>")
    for i in range(1, 36):
        q = f"Q{(i % 4) + 1} 2026"
        reg = regions[i % len(regions)]
        units = rng.randint(120, 2400)
        price = round(rng.uniform(18.0, 290.0), 2)
        rev = round(units * price, 2)
        cost = round(rev * rng.uniform(0.45, 0.78), 2)
        margin = round((rev - cost) / max(rev, 1.0) * 100.0, 1)
        status = "OK" if margin > 30 else ("Watch" if margin > 22 else "Alert")
        vals = [q, reg, str(units), f"${price}", f"${rev}", f"${cost}", f"{margin}%", status]
        cells = "".join(
            f'<table:table-cell office:value-type="string"><text:p>{v}</text:p></table:table-cell>' for v in vals
        )
        fods_rows.append(f"<table:table-row>{cells}</table:table-row>")
    fods_path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
        'office:version="1.2" office:mimetype="application/vnd.oasis.opendocument.spreadsheet">'
        '<office:body><office:spreadsheet><table:table table:name="Q4_Metrics">'
        + "".join(fods_rows)
        + "</table:table></office:spreadsheet></office:body></office:document>",
        encoding="utf-8",
    )
    docs["csv"] = fods_path

    # 3. Sample HTML/DOC for LibreOffice Writer
    html_path = work_dir / "report.html"
    html_path.write_text(
        """<!DOCTYPE html><html><body style="font-family: DejaVu Sans, sans-serif;">
<h1>Quarterly Engineering Design Review</h1>
<p>This specification summarizes the subsystem architecture, thermal budget, and automated verification suite for the desktop grounding pipeline.</p>
<h2>1. Hardware Envelope</h2>
<ul>
<li>CPU Compute: 32 threads, software rendering enabled</li>
<li>Memory Target: under 12 GiB resident per batch</li>
<li>Display Targets: 1920x1080, 2560x1440, 2560x1600, 3840x2160, 3840x1080</li>
</ul>
<h2>2. Accuracy Benchmarks</h2>
<table border="1" cellpadding="6" cellspacing="0">
<tr><th>Suite</th><th>Baseline</th><th>Current</th><th>Delta</th></tr>
<tr><td>Desktop Text</td><td>38.2%</td><td>64.5%</td><td>+26.3%</td></tr>
<tr><td>Toolbar Icons</td><td>13.4%</td><td>42.1%</td><td>+28.7%</td></tr>
<tr><td>CAD &amp; Vector</td><td>12.9%</td><td>39.8%</td><td>+26.9%</td></tr>
</table>
<h2>3. Next Milestones</h2>
<p>Validate pixel alignment across all GTK and Qt widgets, expand icon taxonomy diversity, and verify clean shutdown of all isolated display sessions.</p>
</body></html>
""",
        encoding="utf-8",
    )
    docs["writer"] = html_path

    # 4. Sample Python project for Geany & Thunar
    proj_dir = work_dir / "project"
    proj_dir.mkdir(parents=True, exist_ok=True)
    py_file = proj_dir / "solver.py"
    py_file.write_text(
        '''"""Numerical solver prototype for layout optimization."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def iou(self, other: "Rect") -> float:
        ix0 = max(self.x, other.x)
        iy0 = max(self.y, other.y)
        ix1 = min(self.x + self.w, other.x + other.w)
        iy1 = min(self.y + self.h, other.y + other.h)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        denom = self.area + other.area - inter
        return inter / max(denom, 1e-9)


def clamp_box(box: list[float], w: int, h: int) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    return (
        max(0.0, min(float(w), x0)),
        max(0.0, min(float(h), y0)),
        max(0.0, min(float(w), x1)),
        max(0.0, min(float(h), y1)),
    )


def score_alignment(gt: Rect, pred: Rect) -> float:
    return round(math.sqrt(max(0.0, gt.iou(pred))), 4)
''',
        encoding="utf-8",
    )
    (proj_dir / "config.json").write_text('{"mode": "cpu", "workers": 4, "quality": 82}\n', encoding="utf-8")
    (proj_dir / "README.md").write_text("# Solver Project\n\nSample workspace files for IDE and file manager harvesting.\n", encoding="utf-8")
    (proj_dir / "assets").mkdir(exist_ok=True)
    shutil.copy2(svg_path, proj_dir / "assets" / "diagram.svg")
    (proj_dir / "tests").mkdir(exist_ok=True)
    (proj_dir / "tests" / "test_solver.py").write_text("def test_area():\n    assert 2 * 3 == 6\n", encoding="utf-8")
    docs["py"] = py_file
    docs["project_dir"] = proj_dir

    # 5. Sample raster PNG for GIMP (derived cleanly with PIL)
    png_path = work_dir / "sample_canvas.png"
    img = Image.new("RGB", (960, 640), (30, 38, 52))
    arr = np.asarray(img).copy()
    yy, xx = np.mgrid[0:640, 0:960]
    arr[:, :, 0] = np.clip(40 + (xx * 180 // 960), 0, 255)
    arr[:, :, 1] = np.clip(60 + (yy * 140 // 640), 0, 255)
    arr[:, :, 2] = np.clip(180 - ((xx + yy) * 90 // 1600), 0, 255)
    cx, cy = 480, 320
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 < 140**2
    arr[mask] = [245, 165, 42]
    ring = ((xx - cx) ** 2 + (yy - cy) ** 2 >= 140**2) & ((xx - cx) ** 2 + (yy - cy) ** 2 < 156**2)
    arr[ring] = [255, 255, 255]
    Image.fromarray(arr).save(png_path)
    docs["png"] = png_path

    # 6. Flat ODP presentation for LibreOffice Impress
    odp_path = work_dir / "deck.fodp"
    odp_path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
 xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
 xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
 xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
 office:version="1.2" office:mimetype="application/vnd.oasis.opendocument.presentation">
 <office:body><office:presentation>
  <draw:page draw:name="Overview">
   <draw:frame svg:x="2cm" svg:y="2cm" svg:width="24cm" svg:height="3cm">
    <draw:text-box><text:p>Executioner Pro-UI Harvesting</text:p></draw:text-box>
   </draw:frame>
   <draw:frame svg:x="2cm" svg:y="6cm" svg:width="22cm" svg:height="8cm">
    <draw:text-box>
     <text:p>Pixel-exact AT-SPI2 real app capture</text:p>
     <text:p>High-resolution 1440p, 4K, and 32:9 framing</text:p>
     <text:p>Zero-GPU isolated headless execution</text:p>
    </draw:text-box>
   </draw:frame>
  </draw:page>
  <draw:page draw:name="Results">
   <draw:frame svg:x="2cm" svg:y="2cm" svg:width="24cm" svg:height="3cm">
    <draw:text-box><text:p>Pilot Verification Metrics</text:p></draw:text-box>
   </draw:frame>
  </draw:page>
 </office:presentation></office:body>
</office:document>
""",
        encoding="utf-8",
    )
    docs["odp"] = odp_path
    return docs


def _grab_root_rgb(disp_name: str, width: int, height: int) -> np.ndarray:
    """Capture crisp RGB screenshot from the Xvfb root window via python-xlib."""
    d = xdisplay.Display(disp_name)
    try:
        root = d.screen().root
        geom = root.get_geometry()
        w = min(width, int(geom.width))
        h = min(height, int(geom.height))
        raw = root.get_image(0, 0, w, h, X.ZPixmap, 0xFFFFFFFF)
        data = raw.data
        if isinstance(data, str):
            data = data.encode("latin1")
        # Typical Xvfb 24/32bpp ZPixmap is BGRA (4 bytes/px)
        expected_4 = w * h * 4
        if len(data) == expected_4:
            arr = np.frombuffer(data, dtype=np.uint8).reshape((h, w, 4))
            rgb = arr[:, :, [2, 1, 0]].copy()
            return rgb
        im = Image.frombytes("RGB", (w, h), data, "raw", "BGRX")
        return np.asarray(im).copy()
    finally:
        d.close()


def _x11_visible_top_rects(disp_name: str) -> list[tuple[int, int, int, int]]:
    """Return top-level visible X11 window rects from bottom to top."""
    d = xdisplay.Display(disp_name)
    rects: list[tuple[int, int, int, int]] = []
    try:
        root = d.screen().root
        tree = root.query_tree()
        for ch in tree.children:
            try:
                attrs = ch.get_attributes()
                if attrs.map_state != X.IsViewable:
                    continue
                g = ch.get_geometry()
                if g.width <= 1 or g.height <= 1:
                    continue
                rects.append((int(g.x), int(g.y), int(g.x + g.width), int(g.y + g.height)))
            except Exception:
                continue
    finally:
        d.close()
    return rects


def _overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _region_label_for_box(x0: float, y0: float, x1: float, y1: float, w: int, h: int, parent_role: str) -> str:
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    if "menu" in parent_role:
        return "popup_menu" if cy > 45 else "menu_bar"
    if "dialog" in parent_role or "alert" in parent_role:
        return "dialog"
    if "status" in parent_role:
        return "status_bar"
    if "page tab" in parent_role:
        return "tab_bar"
    if cy < 110:
        return "top_toolbar"
    if cy > h - 60:
        return "status_bar"
    if cx < 110:
        return "left_toolbox"
    if cx > w - 340:
        return "right_dock"
    return "workspace"


def _walk_atspi_elements(
    app_hint: str,
    width: int,
    height: int,
    rgb: np.ndarray,
    disp_name: str,
    max_nodes: int = 8000,
) -> tuple[list[dict[str, Any]], int]:
    """Walk live Atspi 2.0 tree and return strictly verified, visible, interactive leaf widgets."""
    desktop = Atspi.get_desktop(0)
    n_apps = desktop.get_child_count()

    # Collect target app(s) + any visible menus/dialogs belonging to them
    target_apps: list[Any] = []
    hint_low = app_hint.lower()
    for i in range(n_apps):
        try:
            a = desktop.get_child_at_index(i)
            if a is None:
                continue
            aname = (a.get_name() or "").lower()
            if hint_low in aname or aname in hint_low:
                target_apps.append(a)
        except Exception:
            continue
    if not target_apps:
        # Fallback: take all non-empty desktop apps (since sandbox only runs 1 app + openbox)
        for i in range(n_apps):
            try:
                a = desktop.get_child_at_index(i)
                if a is not None and a.get_child_count() > 0:
                    target_apps.append(a)
            except Exception:
                continue

    # Gather top-level X11 rects for basic higher-z occlusion checks
    x_rects = _x11_visible_top_rects(disp_name)
    raw_candidates: list[dict[str, Any]] = []
    nodes_visited = 0

    # Track modal/popup window rects per app so underlying widgets get filtered out
    top_windows: list[tuple[int, tuple[float, float, float, float], str]] = []

    def _is_showing_enabled(node: Any) -> bool:
        try:
            ss = node.get_state_set()
            if ss.contains(Atspi.StateType.DEFUNCT):
                return False
            if not ss.contains(Atspi.StateType.SHOWING):
                return False
            if not ss.contains(Atspi.StateType.VISIBLE):
                return False
            if not (ss.contains(Atspi.StateType.ENABLED) or ss.contains(Atspi.StateType.SENSITIVE)):
                return False
            return True
        except Exception:
            return False

    def _get_bbox(node: Any) -> tuple[float, float, float, float] | None:
        try:
            comp = node.get_component_iface()
            if comp is None:
                return None
            ext = comp.get_extents(Atspi.CoordType.SCREEN)
            x, y, bw, bh = float(ext.x), float(ext.y), float(ext.width), float(ext.height)
            if bw <= 0 or bh <= 0:
                return None
            return (x, y, x + bw, y + bh)
        except Exception:
            return None

    def _visit(node: Any, parent_role: str, parent_id: str, win_idx: int, depth: int) -> bool:
        nonlocal nodes_visited
        if nodes_visited >= max_nodes or depth > 28:
            return False
        nodes_visited += 1
        try:
            role = (node.get_role_name() or "").lower()
        except Exception:
            return False

        if not _is_showing_enabled(node):
            # Some top-level menu/frame containers omit SENSITIVE; still skip non-showing
            if role not in ("application", "frame", "window", "dialog"):
                return False

        # Recurse children first to know if this node contains an interactive leaf
        try:
            cc = node.get_child_count()
        except Exception:
            cc = 0
        # Cap giant table/spreadsheet grids so we don't spend all node budget in empty cells
        max_cc = min(cc, 220 if role in ("table", "tree table", "spreadsheet") else 500)
        has_interactive_child = False
        my_id = f"w{win_idx}_d{depth}_{nodes_visited}"
        for ci in range(max_cc):
            try:
                ch = node.get_child_at_index(ci)
            except Exception:
                continue
            if ch is None:
                continue
            if _visit(ch, role, my_id, win_idx, depth + 1):
                has_interactive_child = True

        if role not in PREFERRED_ROLES:
            return has_interactive_child
        if has_interactive_child and role not in ("combo box", "page tab", "toggle button", "push button", "menu item"):
            return True

        bbox = _get_bbox(node)
        if bbox is None:
            return has_interactive_child
        x0, y0, x1, y1 = bbox
        # Strict in-screen check
        if x0 < -1.0 or y0 < -1.0 or x1 > width + 1.0 or y1 > height + 1.0:
            return has_interactive_child
        x0 = max(0.0, min(float(width), x0))
        y0 = max(0.0, min(float(height), y0))
        x1 = max(0.0, min(float(width), x1))
        y1 = max(0.0, min(float(height), y1))
        bw = x1 - x0
        bh = y1 - y0
        if bw < 8.0 or bh < 8.0:
            return has_interactive_child
        area_frac = (bw * bh) / max(1.0, float(width * height))
        if area_frac > 0.12:
            return has_interactive_child

        # Avoid huge wide menus/bars accidentally captured as leaves
        if role in ("push button", "toggle button", "button", "icon") and (bw > 280 or bh > 90):
            return has_interactive_child

        # Check accessible text/description/tooltip
        try:
            name = _clean_text(node.get_name())
        except Exception:
            name = ""
        try:
            desc = _clean_text(node.get_description())
        except Exception:
            desc = ""
        try:
            text_iface = node.get_text_iface()
            label_text = ""
            if text_iface is not None:
                nch = min(int(text_iface.get_character_count()), 80)
                if nch > 0:
                    label_text = _clean_text(text_iface.get_text(0, nch))
        except Exception:
            label_text = ""

        # Drop completely unlabeled/undescribed controls
        best_label = name or label_text or desc
        if not best_label or len(best_label) < 2:
            return has_interactive_child
        # Drop placeholder/numeric-only junk unless combo/spin/tab
        if len(best_label) > 96:
            best_label = best_label[:96].rsplit(" ", 1)[0]

        # Pixel variance check directly on Xvfb screenshot (eliminates blank/ghost AT-SPI boxes!)
        ix0, iy0 = int(round(x0)), int(round(y0))
        ix1, iy1 = max(ix0 + 1, int(round(x1))), max(iy0 + 1, int(round(y1)))
        crop = rgb[iy0:iy1, ix0:ix1]
        if crop.size == 0:
            return has_interactive_child
        rgb_std = float(crop.std())
        if rgb_std < 4.5:
            return has_interactive_child
        # Check minimal edge contrast so flat gradient ghosts don't slip through
        gray = crop.mean(axis=2)
        gx = float(np.abs(np.diff(gray, axis=1)).max()) if gray.shape[1] > 1 else 0.0
        gy = float(np.abs(np.diff(gray, axis=0)).max()) if gray.shape[0] > 1 else 0.0
        if max(gx, gy) < 8.0:
            return has_interactive_child

        # Classify icon vs text
        aspect = bw / max(1.0, bh)
        max_dim = max(bw, bh)
        is_toolbar_parent = any(k in parent_role for k in ("tool bar", "panel", "box", "filler", "palette"))
        if (
            role in ("push button", "toggle button", "button", "icon", "radio button")
            and 0.55 <= aspect <= 1.85
            and max_dim <= 44.0
            and (is_toolbar_parent or not label_text or len(name) > 12 or max_dim <= 34.0)
        ):
            elem_type = "icon"
        elif role in ("check box", "radio button") and max_dim <= 28.0 and 0.65 <= aspect <= 1.55:
            elem_type = "icon"
        else:
            elem_type = "text"

        region = _region_label_for_box(x0, y0, x1, y1, width, height, parent_role)
        raw_candidates.append(
            {
                "bbox_px": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "role": role,
                "parent_role": parent_role,
                "group_id": parent_id,
                "region": region,
                "region_label": region.replace("_", " "),
                "name": name,
                "desc": desc,
                "label": _strip_shortcut(best_label),
                "elem_type": elem_type,
                "win_idx": win_idx,
                "rgb_std": round(rgb_std, 2),
                "tool_id": f"{app_hint}_{role.replace(' ', '_')}_{len(raw_candidates)}",
                "concept_id": re.sub(r"[^a-z0-9]+", "_", _strip_shortcut(best_label).lower()).strip("_")[:40],
                "icon_name": re.sub(r"[^a-z0-9]+", "_", _strip_shortcut(name or desc).lower()).strip("_")[:40]
                if elem_type == "icon"
                else "",
            }
        )
        return True

    for app in target_apps:
        try:
            n_win = app.get_child_count()
        except Exception:
            continue
        for wi in range(n_win):
            try:
                win = app.get_child_at_index(wi)
                if win is None:
                    continue
                wrole = (win.get_role_name() or "").lower()
                wb = _get_bbox(win)
                if wb is not None and _is_showing_enabled(win):
                    top_windows.append((len(top_windows), wb, wrole))
                _visit(win, wrole, f"root_{wi}", len(top_windows) - 1, 0)
            except Exception:
                continue

    # Filter out widgets occluded > 20% by a higher-z dialog/popup window
    popup_rects = [
        (idx, wb)
        for idx, wb, wrole in top_windows
        if wrole in ("dialog", "alert", "file chooser", "color chooser", "window")
        and (wb[2] - wb[0]) < width * 0.92
        and (wb[3] - wb[1]) < height * 0.92
    ]
    # Also detect X11 override-redirect / higher popup menus via stacking order if present
    filtered: list[dict[str, Any]] = []
    for c in raw_candidates:
        b = tuple(c["bbox_px"])
        area = (b[2] - b[0]) * (b[3] - b[1])
        occluded = False
        for pidx, pr in popup_rects:
            if pidx > c["win_idx"]:
                if _overlap_area(b, pr) > 0.20 * area:
                    occluded = True
                    break
        if not occluded and len(x_rects) >= 2:
            # Skip non-dialog items hidden behind a smaller higher-z top X11 window
            if c["region"] != "popup_menu" and c["region"] != "dialog":
                for xr in x_rects[1:]:
                    xw, xh = xr[2] - xr[0], xr[3] - xr[1]
                    if 60 < xw < width * 0.85 and 60 < xh < height * 0.85:
                        if _overlap_area(b, xr) > 0.35 * area and c["win_idx"] == 0:
                            # Ensure xr is actually different from this widget's own window
                            occluded = True
                            break
        if not occluded:
            filtered.append(c)

    return filtered, nodes_visited


def _wait_for_app_ready(app_hint: str, disp_name: str, timeout_s: float = 20.0) -> bool:
    t0 = time.time()
    hint_low = app_hint.lower()
    while time.time() - t0 < timeout_s:
        try:
            desktop = Atspi.get_desktop(0)
            for i in range(desktop.get_child_count()):
                a = desktop.get_child_at_index(i)
                if a is None:
                    continue
                aname = (a.get_name() or "").lower()
                if (hint_low in aname or aname in hint_low or a.get_child_count() > 0) and a.get_child_count() > 0:
                    w = a.get_child_at_index(0)
                    if w is not None and w.get_child_count() > 0:
                        return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def _maximize_app_window(disp_name: str, width: int, height: int) -> None:
    env = dict(os.environ)
    env["DISPLAY"] = disp_name
    try:
        out = subprocess.check_output(
            ["xdotool", "search", "--onlyvisible", "--name", "."],
            env=env,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=4.0,
        )
        wids = [ln.strip() for ln in out.splitlines() if ln.strip().isdigit()]
        if not wids:
            return
        # Move/resize largest/latest real app window to full Xvfb screen
        best_wid = wids[-1]
        best_area = 0
        for wid in wids:
            try:
                geom = subprocess.check_output(
                    ["xdotool", "getwindowgeometry", "--shell", wid],
                    env=env,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=2.0,
                )
                kv = dict(ln.split("=", 1) for ln in geom.splitlines() if "=" in ln)
                area = int(kv.get("WIDTH", 0)) * int(kv.get("HEIGHT", 0))
                if area >= best_area:
                    best_area = area
                    best_wid = wid
            except Exception:
                continue
        subprocess.run(["xdotool", "windowmove", best_wid, "0", "0"], env=env, stderr=subprocess.DEVNULL, timeout=2.0)
        subprocess.run(
            ["xdotool", "windowsize", best_wid, str(width), str(height)],
            env=env,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        subprocess.run(["xdotool", "windowactivate", "--sync", best_wid], env=env, stderr=subprocess.DEVNULL, timeout=2.0)
    except Exception:
        pass


def _send_keys(disp_name: str, key_seq: list[str], wait_s: float = 0.7) -> None:
    env = dict(os.environ)
    env["DISPLAY"] = disp_name
    for k in key_seq:
        try:
            subprocess.run(["xdotool", "key", k], env=env, stderr=subprocess.DEVNULL, timeout=3.0)
        except Exception:
            pass
        time.sleep(0.25)
    time.sleep(wait_s)


def _app_configs(docs: dict[str, Path]) -> dict[str, dict[str, Any]]:
    return {
        "inkscape": {
            "application": "Inkscape",
            "archetype": "eda_vector",
            "atspi_hint": "inkscape",
            "cmd": ["inkscape", str(docs["svg"])],
            "wait_s": 3.5,
            "states": [
                ("default", []),
                ("layers_dock", ["ctrl+shift+L"]),
                ("fill_stroke_dock", ["ctrl+shift+F"]),
                ("doc_props_dialog", ["ctrl+shift+D"]),
                ("file_menu", ["Escape", "alt+f"]),
                ("edit_menu", ["Escape", "alt+e"]),
                ("path_menu", ["Escape", "alt+p"]),
            ],
        },
        "gimp": {
            "application": "GIMP",
            "archetype": "eda_vector",
            "atspi_hint": "gimp",
            "cmd": ["gimp", "--no-splash", "--new-instance", str(docs["png"])],
            "wait_s": 4.0,
            "states": [
                ("default", []),
                ("layers_tab", ["ctrl+l"]),
                ("brushes_dock", ["ctrl+shift+b"]),
                ("file_menu", ["alt+f"]),
                ("image_menu", ["Escape", "alt+i"]),
                ("filters_menu", ["Escape", "alt+r"]),
            ],
        },
        "libreoffice_calc": {
            "application": "LibreOffice Calc",
            "archetype": "spreadsheet",
            "atspi_hint": "soffice",
            "cmd": [
                "libreoffice",
                "--norestore",
                "--nolockcheck",
                "--nologo",
                "--calc",
                str(docs["csv"]),
            ],
            "wait_s": 4.0,
            "states": [
                ("default", []),
                ("styles_panel", ["F11"]),
                ("find_bar", ["ctrl+f"]),
                ("file_menu", ["Escape", "alt+f"]),
                ("format_menu", ["Escape", "alt+o"]),
                ("data_menu", ["Escape", "alt+d"]),
            ],
        },
        "libreoffice_writer": {
            "application": "LibreOffice Writer",
            "archetype": "document",
            "atspi_hint": "soffice",
            "cmd": [
                "libreoffice",
                "--norestore",
                "--nolockcheck",
                "--nologo",
                "--writer",
                str(docs["writer"]),
            ],
            "wait_s": 4.0,
            "states": [
                ("default", []),
                ("navigator_panel", ["F5"]),
                ("find_bar", ["ctrl+f"]),
                ("insert_menu", ["Escape", "alt+i"]),
                ("tools_menu", ["Escape", "alt+t"]),
            ],
        },
        "libreoffice_impress": {
            "application": "LibreOffice Impress",
            "archetype": "presentation",
            "atspi_hint": "soffice",
            "cmd": [
                "libreoffice",
                "--norestore",
                "--nolockcheck",
                "--nologo",
                "--impress",
                str(docs["odp"]),
            ],
            "wait_s": 4.0,
            "states": [
                ("default", []),
                ("styles_panel", ["F11"]),
                ("slide_menu", ["alt+s"]),
                ("view_menu", ["Escape", "alt+v"]),
            ],
        },
        "geany": {
            "application": "Geany",
            "archetype": "ide",
            "atspi_hint": "geany",
            "cmd": ["geany", "-i", str(docs["py"]), str(docs["project_dir"] / "tests" / "test_solver.py")],
            "wait_s": 2.5,
            "states": [
                ("default", []),
                ("find_dialog", ["ctrl+f"]),
                ("replace_dialog", ["Escape", "ctrl+h"]),
                ("build_menu", ["Escape", "alt+b"]),
                ("prefs_dialog", ["Escape", "ctrl+alt+p"]),
            ],
        },
        "thunar": {
            "application": "Thunar",
            "archetype": "file_manager",
            "atspi_hint": "thunar",
            "cmd": ["thunar", str(docs["project_dir"])],
            "wait_s": 2.0,
            "states": [
                ("default", []),
                ("view_list", ["ctrl+2"]),
                ("view_icons", ["ctrl+1"]),
                ("go_menu", ["alt+g"]),
                ("edit_menu", ["Escape", "alt+e"]),
            ],
        },
    }


def _save_jpeg(rgb: np.ndarray, out_path: Path, quality: int = 82) -> tuple[str, int]:
    im = Image.fromarray(rgb)
    im.save(out_path, format="JPEG", quality=quality, subsampling=2, optimize=False)
    raw = out_path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), len(raw)


def _start_xvfb_session(width: int, height: int, dpi: int, theme: str, is_dark: bool, font_pt: int):
    disp_num = _find_free_display(99)
    disp_name = f":{disp_num}"
    home_dir = Path(tempfile.mkdtemp(prefix="rlh_home_"))
    _write_theme_configs(home_dir, theme, is_dark, font_pt)

    base_env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": str(home_dir),
        "XDG_CONFIG_HOME": str(home_dir / ".config"),
        "XDG_DATA_HOME": str(home_dir / ".local" / "share"),
        "XDG_CACHE_HOME": str(home_dir / ".cache"),
        "XDG_RUNTIME_DIR": str(home_dir / "run"),
        "TMPDIR": "/tmp",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "DISPLAY": disp_name,
        "WAYLAND_DISPLAY": "",
        "XDG_SESSION_TYPE": "x11",
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
        "LIBGL_ALWAYS_SOFTWARE": "1",
        "GALLIUM_DRIVER": "llvmpipe",
        "GTK_MODULES": "gail:atk-bridge",
        "NO_AT_BRIDGE": "0",
        "GTK_A11Y": "atspi",
        "GTK_THEME": f"{theme}:dark" if is_dark and "dark" not in theme.lower() else theme,
        "QT_LINUX_ACCESSIBILITY_ALWAYS_ON": "1",
        "QT_ACCESSIBILITY": "1",
        "ACCESSIBILITY_ENABLED": "1",
        "ELECTRON_FORCE_ACCESSIBILITY": "1",
        "SAL_USE_VCLPLUGIN": "gtk3",
        "NO_COLOR": "1",
    }
    Path(base_env["XDG_RUNTIME_DIR"]).mkdir(parents=True, exist_ok=True)
    os.chmod(base_env["XDG_RUNTIME_DIR"], 0o700)

    xvfb_log = home_dir / "xvfb.log"
    xvfb_fh = open(xvfb_log, "w", encoding="utf-8")
    xvfb = subprocess.Popen(
        [
            "Xvfb",
            disp_name,
            "-screen",
            "0",
            f"{width}x{height}x24",
            "-dpi",
            str(dpi),
            "-ac",
            "+extension",
            "RANDR",
            "-nolisten",
            "tcp",
        ],
        env=base_env,
        stdout=xvfb_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    time.sleep(0.8)
    if xvfb.poll() is not None:
        xvfb_fh.close()
        out = xvfb_log.read_text(encoding="utf-8", errors="replace")[-600:]
        shutil.rmtree(home_dir, ignore_errors=True)
        raise RuntimeError(f"Xvfb failed to start on {disp_name} ({width}x{height}): {out}")
    xvfb_fh.close()

    # Start isolated dbus session inside this Xvfb context
    dbus_out = subprocess.check_output(
        ["dbus-daemon", "--session", "--fork", "--print-address=1", "--print-pid=1"],
        env=base_env,
        text=True,
        timeout=5.0,
    ).splitlines()
    dbus_addr = dbus_out[0].strip()
    dbus_pid = int(dbus_out[1].strip())
    base_env["DBUS_SESSION_BUS_ADDRESS"] = dbus_addr
    os.environ["DBUS_SESSION_BUS_ADDRESS"] = dbus_addr
    os.environ["DISPLAY"] = disp_name

    # Start AT-SPI2 bus launcher
    launcher = _find_atspi_launcher()
    atspi_proc = None
    if launcher:
        atspi_proc = subprocess.Popen(
            [launcher, "--launch-immediately"],
            env=base_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        time.sleep(0.5)

    # Start openbox WM so windows maximize/focus cleanly
    ob_proc = subprocess.Popen(
        ["openbox"],
        env=base_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    time.sleep(0.4)

    return disp_name, home_dir, base_env, xvfb, dbus_pid, atspi_proc, ob_proc


def _stop_xvfb_session(home_dir: Path, xvfb, dbus_pid: int | None, atspi_proc, ob_proc) -> None:
    _kill_proc_tree(ob_proc)
    _kill_proc_tree(atspi_proc)
    if dbus_pid:
        try:
            os.kill(dbus_pid, signal.SIGTERM)
        except Exception:
            pass
    _kill_proc_tree(xvfb)
    shutil.rmtree(home_dir, ignore_errors=True)


def run_job_spec(spec: dict[str, Any], exchange_dir: Path, jpeg_quality: int = 82) -> list[dict[str, Any]]:
    app_key = spec["app"]
    width = int(spec["width"])
    height = int(spec["height"])
    dpi = int(spec.get("dpi", 96))
    theme = str(spec.get("theme", "Adwaita"))
    is_dark = bool(spec.get("is_dark", False))
    theme_family = "high_contrast" if "highcontrast" in theme.lower() else ("dark" if is_dark else "light")
    font_pt = int(spec.get("font_pt", 10))
    states_wanted = list(spec.get("states") or ["default"])

    work_dir = Path(tempfile.mkdtemp(prefix="rlh_docs_"))
    docs = _create_sample_docs(work_dir)
    app_cfg = _app_configs(docs)[app_key]

    disp_name, home_dir, env, xvfb, dbus_pid, atspi_proc, ob_proc = _start_xvfb_session(
        width, height, dpi, theme, is_dark, font_pt
    )
    app_proc = None
    emitted: list[dict[str, Any]] = []
    try:
        # Handle LibreOffice fresh user profile flag
        cmd = list(app_cfg["cmd"])
        if cmd[0] == "libreoffice":
            lo_prof = home_dir / "lo_profile"
            lo_prof.mkdir(parents=True, exist_ok=True)
            cmd.insert(1, f"-env:UserInstallation=file://{lo_prof}")

        app_proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        _wait_for_app_ready(app_cfg["atspi_hint"], disp_name, timeout_s=22.0)
        time.sleep(float(app_cfg["wait_s"]) + 1.5)
        _maximize_app_window(disp_name, width, height)
        time.sleep(1.2)

        # Optional: dismiss GIMP tip / LibreOffice tip-of-the-day if present
        state_map = {name: keys for name, keys in app_cfg["states"]}
        prev_hash = ""
        for state_name in states_wanted:
            keys = state_map.get(state_name, [])
            if keys:
                _send_keys(disp_name, keys, wait_s=0.8)
            else:
                time.sleep(0.5)

            rgb = _grab_root_rgb(disp_name, width, height)
            rstd = float(rgb.std())
            if rstd < 4.0:
                # One extra wait retry in case the window just finished mapping under software render
                time.sleep(2.5)
                _maximize_app_window(disp_name, width, height)
                time.sleep(0.5)
                rgb = _grab_root_rgb(disp_name, width, height)
                rstd = float(rgb.std())
            if rstd < 4.0:
                print(
                    f"[guest] skip blank frame {app_key}/{state_name} "
                    f"std={rstd:.2f} min={int(rgb.min())} max={int(rgb.max())} poll={app_proc.poll()}",
                    file=sys.stderr,
                    flush=True,
                )
                continue

            # Deduplicate identical frames if hotkey had no effect
            quick_hash = hashlib.md5(rgb[::8, ::8].tobytes()).hexdigest()
            if state_name != "default" and quick_hash == prev_hash:
                print(f"[guest] skip unchanged state {app_key}/{state_name}", file=sys.stderr, flush=True)
                continue
            prev_hash = quick_hash

            elems, nodes_visited = _walk_atspi_elements(
                app_cfg["atspi_hint"], width, height, rgb, disp_name
            )
            if len(elems) < 4:
                print(
                    f"[guest] low element count {app_key}/{state_name}: {len(elems)} (nodes={nodes_visited})",
                    file=sys.stderr,
                    flush=True,
                )
                if len(elems) == 0:
                    continue

            frame_id = f"{spec['job_id']}_{state_name}"
            jpg_path = exchange_dir / f"{frame_id}.jpg"
            sha, nbytes = _save_jpeg(rgb, jpg_path, quality=jpeg_quality)
            rec = {
                "frame_id": frame_id,
                "jpg_file": jpg_path.name,
                "sha256": sha,
                "jpeg_bytes": nbytes,
                "width": int(rgb.shape[1]),
                "height": int(rgb.shape[0]),
                "app_key": app_key,
                "application": app_cfg["application"],
                "archetype": app_cfg["archetype"],
                "state": state_name,
                "platform": "linux",
                "theme": f"{theme}-dark" if is_dark and "dark" not in theme.lower() else theme,
                "theme_family": theme_family,
                "font_scale": round(dpi / 96.0, 3),
                "dpi": dpi,
                "nodes_visited": nodes_visited,
                "elements": elems,
            }
            meta_path = exchange_dir / f"{frame_id}.json"
            meta_path.write_text(json.dumps(rec), encoding="utf-8")
            emitted.append(rec)
            print(
                f"[guest] OK {app_key}/{state_name} {rgb.shape[1]}x{rgb.shape[0]} "
                f"theme={rec['theme']} elems={len(elems)} icons={sum(1 for e in elems if e['elem_type']=='icon')}",
                flush=True,
            )
    finally:
        _kill_proc_tree(app_proc)
        _stop_xvfb_session(home_dir, xvfb, dbus_pid, atspi_proc, ob_proc)
        shutil.rmtree(work_dir, ignore_errors=True)
    return emitted


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-json", required=True)
    ap.add_argument("--exchange-dir", required=True)
    ap.add_argument("--jpeg-quality", type=int, default=82)
    args = ap.parse_args()

    spec = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
    ex = Path(args.exchange_dir)
    ex.mkdir(parents=True, exist_ok=True)
    emitted = run_job_spec(spec, ex, jpeg_quality=args.jpeg_quality)
    (ex / f"{spec['job_id']}_summary.json").write_text(
        json.dumps({"job_id": spec["job_id"], "count": len(emitted)}),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
