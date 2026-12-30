"""Six hyper-dense realistic Pro-UI HTML/CSS/Canvas/SVG archetypes."""

from __future__ import annotations

import html
import json
import random
from dataclasses import dataclass
from typing import Any

from icon_bank import IconBank, ResolvedIcon
from themes import Theme, base_css, theme_css_vars


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _gt_attr(
    tool_id: str,
    elem_type: str,
    region: str,
    region_label: str,
    group_id: str = "",
    concept_id: str = "",
    icon_name: str = "",
    func_phrases: list[str] | tuple[str, ...] = (),
    visual_tags: list[str] | tuple[str, ...] = (),
    label: str = "",
    row_context: str = "",
) -> str:
    payload = {
        "tool_id": tool_id,
        "elem_type": elem_type,
        "region": region,
        "region_label": region_label,
        "group_id": group_id,
        "concept_id": concept_id,
        "icon_name": icon_name,
        "func_phrases": list(func_phrases),
        "visual_tags": list(visual_tags),
        "label": label,
        "row_context": row_context,
    }
    encoded = _esc(json.dumps(payload, separators=(",", ":")))
    return f'data-gt="{encoded}"'


class _UIBuilder:
    def __init__(self, bank: IconBank, rng: random.Random, lib_pref: str | None) -> None:
        self.bank = bank
        self.rng = rng
        self.lib_pref = lib_pref
        self.stroke_w = rng.choice([1.65, 1.85, 2.0, 2.15])
        self._id_counter = 0

    def next_id(self, prefix: str = "el") -> str:
        self._id_counter += 1
        return f"{prefix}_{self._id_counter}"

    def icon(self, concept_id: str, lib_override: str | None = None) -> ResolvedIcon:
        return self.bank.resolve(
            concept_id,
            self.rng,
            lib_pref=lib_override or self.lib_pref,
            stroke_w=self.stroke_w,
        )

    def icon_btn(
        self,
        concept_id: str,
        size: int = 20,
        region: str = "toolbar",
        region_label: str = "top toolbar",
        group_id: str = "",
        extra_cls: str = "",
        active: bool = False,
        row_context: str = "",
        func_override: list[str] | None = None,
        annotate: bool = True,
    ) -> str:
        ic = self.icon(concept_id)
        cls = f"icon-btn sz-{size}"
        if active:
            cls += " active"
        if extra_cls:
            cls += f" {extra_cls}"
        gt = ""
        if annotate:
            gt = " " + _gt_attr(
                tool_id=self.next_id("ic"),
                elem_type="icon",
                region=region,
                region_label=region_label,
                group_id=group_id,
                concept_id=ic.concept_id,
                icon_name=ic.icon_name,
                func_phrases=func_override if func_override else ic.func_phrases,
                visual_tags=ic.visual_tags,
                row_context=row_context,
            )
        return f'<button class="{cls}" type="button"{gt}>{ic.svg}</button>'

    def text_ctrl(
        self,
        tag: str,
        label: str,
        cls: str,
        region: str,
        region_label: str,
        group_id: str = "",
        inner_html: str | None = None,
        annotate: bool = True,
        style: str = "",
    ) -> str:
        gt = ""
        if annotate:
            gt = " " + _gt_attr(
                tool_id=self.next_id("tx"),
                elem_type="text",
                region=region,
                region_label=region_label,
                group_id=group_id,
                label=label,
            )
        st = f' style="{_esc(style)}"' if style else ""
        content = inner_html if inner_html is not None else _esc(label)
        return f'<{tag} class="{cls}"{st}{gt}>{content}</{tag}>'


def _window_chrome(
    ub: _UIBuilder,
    platform: str,
    title: str,
    app_icon_concept: str,
    center_html: str = "",
    left_extra: str = "",
) -> str:
    app_ic = ub.icon(app_icon_concept)
    if platform == "macos":
        lights = (
            '<div class="mac-lights">'
            '<span class="mac-dot" style="background:#ff5f57"></span>'
            '<span class="mac-dot" style="background:#febc2e"></span>'
            '<span class="mac-dot" style="background:#28c840"></span>'
            "</div>"
        )
        return (
            f'<div class="titlebar">{lights}{left_extra}'
            f'<span style="width:14px;height:14px;display:inline-flex;color:var(--accent)">{app_ic.svg}</span>'
            f'<span class="app-title">{_esc(title)}</span>'
            f'<span class="spacer"></span>{center_html}<span class="spacer"></span>'
            f"</div>"
        )
    elif platform == "windows":
        min_btn = ub.icon("minimize", lib_override="codicon")
        max_btn = ub.icon("maximize", lib_override="codicon")
        cls_btn = ub.icon("win_close", lib_override="codicon")
        grp = "win_chrome_btns"
        win_btns = (
            '<div class="win-btns">'
            f'<span class="win-btn" {_gt_attr(ub.next_id("wc"), "icon", "window_controls", "window title bar", grp, "minimize", min_btn.icon_name, ["minimize window"], ["minimize dash button"])}>{min_btn.svg}</span>'
            f'<span class="win-btn" {_gt_attr(ub.next_id("wc"), "icon", "window_controls", "window title bar", grp, "maximize", max_btn.icon_name, ["maximize window", "restore window"], ["maximize square button"])}>{max_btn.svg}</span>'
            f'<span class="win-btn close-win" {_gt_attr(ub.next_id("wc"), "icon", "window_controls", "window title bar", grp, "win_close", cls_btn.icon_name, ["close window"], ["window close X button"])}>{cls_btn.svg}</span>'
            "</div>"
        )
        return (
            f'<div class="titlebar">'
            f'<span style="width:14px;height:14px;display:inline-flex;color:var(--accent)">{app_ic.svg}</span>'
            f"{left_extra}"
            f'<span class="app-title">{_esc(title)}</span>'
            f'<span class="spacer"></span>{center_html}<span class="spacer"></span>'
            f"{win_btns}</div>"
        )
    else:  # linux_gtk
        min_btn = ub.icon("minimize", lib_override="lucide")
        max_btn = ub.icon("maximize", lib_override="lucide")
        cls_btn = ub.icon("win_close", lib_override="lucide")
        grp = "gtk_chrome_btns"
        btns = (
            '<div style="display:flex;gap:4px;align-items:center">'
            f'<button class="icon-btn sz-20 bordered" {_gt_attr(ub.next_id("gc"), "icon", "window_controls", "window header bar", grp, "minimize", min_btn.icon_name, ["minimize window"], ["minimize button"])}>{min_btn.svg}</button>'
            f'<button class="icon-btn sz-20 bordered" {_gt_attr(ub.next_id("gc"), "icon", "window_controls", "window header bar", grp, "maximize", max_btn.icon_name, ["maximize window"], ["maximize button"])}>{max_btn.svg}</button>'
            f'<button class="icon-btn sz-20 bordered" {_gt_attr(ub.next_id("gc"), "icon", "window_controls", "window header bar", grp, "win_close", cls_btn.icon_name, ["close window"], ["close X button"])}>{cls_btn.svg}</button>'
            "</div>"
        )
        return (
            f'<div class="titlebar">'
            f'<span style="width:14px;height:14px;display:inline-flex;color:var(--accent)">{app_ic.svg}</span>'
            f"{left_extra}"
            f'<span class="app-title">{_esc(title)}</span>'
            f'<span class="spacer"></span>{center_html}<span class="spacer"></span>'
            f"{btns}</div>"
        )


def _maybe_popup(
    ub: _UIBuilder,
    rng: random.Random,
    width: int,
    height: int,
    menu_entries: list[tuple[str, str, str]],
    prob: float = 0.42,
) -> str:
    """Optionally emit a realistic floating context menu / dropdown."""
    if rng.random() > prob or not menu_entries:
        return ""
    x = int(rng.uniform(width * 0.22, width * 0.68))
    y = int(rng.uniform(height * 0.14, height * 0.56))
    hl_idx = rng.randrange(len(menu_entries))
    items_html = []
    for i, (cid, label, shortcut) in enumerate(menu_entries):
        if label == "---":
            items_html.append('<div class="popup-sep"></div>')
            continue
        ic = ub.icon(cid)
        cls = "popup-item hl" if i == hl_idx else "popup-item"
        gt = _gt_attr(
            tool_id=ub.next_id("pm"),
            elem_type="text",
            region="popup_menu",
            region_label="open context menu",
            group_id="popup_menu_items",
            label=label,
        )
        items_html.append(
            f'<div class="{cls}" {gt}>{ic.svg}<span>{_esc(label)}</span>'
            f'<span class="sc">{_esc(shortcut)}</span></div>'
        )
    return (
        f'<div class="popup-menu" style="left:{x}px;top:{y}px;">'
        + "".join(items_html)
        + "</div>"
    )


def _extractor_script(canvas_js: str) -> str:
    return f"""
<script>
(function() {{
  try {{
    {canvas_js}
  }} catch (e) {{
    window.__canvasError = String(e);
  }}
  window.__extractGroundTruth = function() {{
    const dpr = window.devicePixelRatio || 1;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const nodes = document.querySelectorAll('[data-gt]');
    const out = [];
    for (const el of nodes) {{
      const rect = el.getBoundingClientRect();
      if (rect.width < 6 || rect.height < 6) continue;
      if (rect.right <= 2 || rect.bottom <= 2 || rect.left >= vw - 2 || rect.top >= vh - 2) continue;
      const cx = rect.left + rect.width * 0.5;
      const cy = rect.top + rect.height * 0.5;
      if (cx < 0 || cx >= vw || cy < 0 || cy >= vh) continue;
      const checkPts = [
        [cx, cy],
        [rect.left + Math.min(3, rect.width * 0.2), rect.top + Math.min(3, rect.height * 0.2)],
        [rect.right - Math.min(3, rect.width * 0.2), rect.top + Math.min(3, rect.height * 0.2)],
        [rect.left + Math.min(3, rect.width * 0.2), rect.bottom - Math.min(3, rect.height * 0.2)],
        [rect.right - Math.min(3, rect.width * 0.2), rect.bottom - Math.min(3, rect.height * 0.2)],
      ];
      let hits = 0;
      for (const [px, py] of checkPts) {{
        const topEl = document.elementFromPoint(px, py);
        if (topEl && (topEl === el || el.contains(topEl))) hits++;
      }}
      if (hits < 4) continue;
      let meta = null;
      try {{ meta = JSON.parse(el.getAttribute('data-gt')); }} catch (e) {{ continue; }}
      meta.visible = true;
      meta.bbox_px = [
        rect.left * dpr,
        rect.top * dpr,
        rect.right * dpr,
        rect.bottom * dpr
      ];
      out.push(meta);
    }}
    return {{
      vw: vw,
      vh: vh,
      dpr: dpr,
      phys_w: Math.round(vw * dpr),
      phys_h: Math.round(vh * dpr),
      elements: out
    }};
  }};
}})();
</script>
"""


def _wrap_html(theme: Theme, font_scale: float, extra_css: str, body_html: str, canvas_js: str) -> str:
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<style>{theme_css_vars(theme, font_scale)}{base_css()}{extra_css}</style>"
        f"</head><body>{body_html}{_extractor_script(canvas_js)}</body></html>"
    )


# ---------------------------------------------------------------------------
# 1. CAD / 3D Viewport (Blender / AutoCAD / SolidWorks style)
# ---------------------------------------------------------------------------
def _build_cad(ub: _UIBuilder, rng: random.Random, theme: Theme, w: int, h: int, platform: str, fs: float) -> tuple[str, str]:
    app_names = [
        ("Blender 4.3", "assembly_gearbox.blend"),
        ("FreeCAD 1.0", "chassis_bracket_rev4.FCStd"),
        ("SolidDesign Pro", "impeller_housing.sldprt"),
        ("AutoDraft 2025", "floorplan_level3.dwg"),
        ("CADWorks Studio", "servo_mount_v2.step"),
    ]
    app_name, fname = rng.choice(app_names)
    icon_sz = rng.choice([18, 20, 22])
    left_w = rng.randint(205, 285)
    right_w = rng.randint(240, 320)
    flip = rng.random() < 0.2
    bottom_h = rng.randint(120, 180)
    seed = rng.randint(1, 99999)

    menu_items = ["File", "Edit", "Sketch", "View", "Mesh", "Modify", "Assemble", "Render", "Window", "Help"]
    menubar = '<div class="menubar">' + "".join(
        ub.text_ctrl("span", m, "menu-item", "menu_bar", "top menu bar", "cad_menu", style="")
        for m in menu_items
    ) + "</div>"

    ribbon_tabs = ["Solid", "Surface", "Sheet Metal", "Mesh", "Render", "Simulate", "Inspect"]
    act_tab = rng.randrange(len(ribbon_tabs))
    rtabs = '<div class="tab-strip">' + "".join(
        ub.text_ctrl("div", t, "tab active" if i == act_tab else "tab", "ribbon_tabs", "ribbon tab bar", "cad_rtabs")
        for i, t in enumerate(ribbon_tabs)
    ) + '<span style="flex:1"></span>' + ub.icon_btn("search", 18, "ribbon_tabs", "ribbon tab bar", "cad_rtabs_r") + ub.icon_btn("settings", 18, "ribbon_tabs", "ribbon tab bar", "cad_rtabs_r") + "</div>"

    tb_concepts = [
        "new_file", "open_folder", "save", "export", "|",
        "undo", "redo", "|",
        "select_cursor", "move_gizmo", "rotate_gizmo", "scale_gizmo", "|",
        "box_3d", "polygon", "circle_shape", "rect_shape", "extrude", "mirror", "flip_v", "cube_slice", "|",
        "wireframe", "axis_x", "magnet", "magnet_vert", "grid", "ruler", "anchor", "|",
        "camera", "sun_light", "wrench", "compass", "|",
        "zoom_in", "zoom_out", "zoom_fit",
    ]
    tb_html = '<div class="toolbar">'
    for c in tb_concepts:
        if c == "|":
            tb_html += '<span class="tb-sep"></span>'
        else:
            tb_html += ub.icon_btn(c, icon_sz, "top_toolbar", "top CAD toolbar", "cad_top_tb", active=(c == "select_cursor" or (c == "magnet" and rng.random() < 0.5)))
    tb_html += "</div>"

    # Left vertical viewport tool strip
    vtools = ["select_cursor", "move_gizmo", "rotate_gizmo", "scale_gizmo", "target", "hand_pan", "zoom_in", "pen_bezier", "circle_shape", "rect_shape", "polygon", "extrude", "cube_slice", "mirror", "ruler", "anchor"]
    vstrip = '<div class="cad-vstrip">' + "".join(
        ub.icon_btn(c, icon_sz, "left_tool_strip", "left viewport tool strip", "cad_vtools", active=(i == rng.randint(0, 2)))
        for i, c in enumerate(vtools)
    ) + "</div>"

    # Outliner / Feature tree
    scene_items = [
        ("Collection", "folder", 0), ("Scene Camera", "camera", 1), ("Key Sun Light", "sun_light", 1),
        ("Housing_Main", "box_3d", 1), ("Flange_Bolt_A", "circle_shape", 2), ("Flange_Bolt_B", "circle_shape", 2),
        ("Shaft_Coupler", "axis_x", 1), ("Bearing_608ZZ", "polygon", 1), ("Gear_Drive_24T", "wrench_cog", 1),
        ("Sketch_Profile_01", "pen_bezier", 2), ("Extrude_Boss_12mm", "extrude", 2), ("Chamfer_Edge_2mm", "cube_slice", 2),
        ("Bracket_Left", "rect_shape", 1), ("Bracket_Right", "rect_shape", 1), ("Rib_Support", "triangle_mesh", 2),
        ("Datum_Plane_XY", "grid", 1), ("Mirror_Symmetry", "mirror", 1), ("Mesh_Collider", "wireframe", 1),
    ]
    sel_idx = rng.randint(2, 10)
    outliner_rows = []
    for i, (nm, ic, depth) in enumerate(scene_items):
        pad = 6 + depth * 14
        row_ic = ub.icon(ic)
        cls = "tree-row selected" if i == sel_idx else "tree-row"
        eye = ub.icon_btn("eye_on" if rng.random() > 0.2 else "eye_off", 16, "outliner", "outliner panel", "", row_context=nm, annotate=(i in (1, 3, 5, 7, 9)))
        lck = ub.icon_btn("lock" if rng.random() < 0.25 else "unlock", 16, "outliner", "outliner panel", "", extra_cls="subtle", row_context=nm, annotate=(i in (3, 6)))
        outliner_rows.append(
            f'<div class="{cls}" style="padding-left:{pad}px">'
            f'<span class="ti" style="display:inline-flex">{row_ic.svg}</span>'
            f'<span style="overflow:hidden;text-overflow:ellipsis">{_esc(nm)}</span>'
            f'<span class="spacer"></span>{eye}{lck}</div>'
        )
    outliner = (
        f'<div class="pane" style="width:{left_w}px">'
        '<div class="panel-hdr"><span class="panel-hdr-title">Outliner</span><span class="spacer"></span>'
        + ub.icon_btn("search", 16, "outliner_header", "outliner header", "outliner_hdr")
        + ub.icon_btn("filter", 16, "outliner_header", "outliner header", "outliner_hdr")
        + ub.icon_btn("new_folder", 16, "outliner_header", "outliner header", "outliner_hdr")
        + ub.icon_btn("collapse_all", 16, "outliner_header", "outliner header", "outliner_hdr")
        + '</div><div style="overflow:hidden;flex:1">' + "".join(outliner_rows) + "</div></div>"
    )

    # Right Properties inspector with icon tab rail
    prop_icons = ["wrench_cog", "sliders", "sun_light", "axis_x", "wrench", "layers", "palette", "wireframe", "camera", "globe"]
    prop_rail = '<div class="prop-rail">' + "".join(
        ub.icon_btn(c, 18, "properties_rail", "properties icon tab rail", "cad_prop_rail", active=(i == 3))
        for i, c in enumerate(prop_icons)
    ) + "</div>"
    props_list = [
        ("Location X", f"{rng.uniform(-12, 48):.3f} mm"),
        ("Location Y", f"{rng.uniform(-12, 48):.3f} mm"),
        ("Location Z", f"{rng.uniform(0, 24):.3f} mm"),
        ("Rotation X", f"{rng.uniform(-90, 90):.1f}°"),
        ("Rotation Y", f"{rng.uniform(-90, 90):.1f}°"),
        ("Rotation Z", f"{rng.uniform(0, 360):.1f}°"),
        ("Scale X", "1.000"),
        ("Scale Y", "1.000"),
        ("Scale Z", "1.000"),
        ("Bevel Width", f"{rng.uniform(0.2, 4.0):.2f} mm"),
        ("Segments", str(rng.randint(2, 16))),
        ("Tolerance", "0.005 mm"),
        ("Material", rng.choice(["Al 6061-T6", "ABS Matte", "Steel 304", "Titanium"])),
        ("Density", "2.70 g/cm³"),
        ("Mass", f"{rng.uniform(0.4, 8.2):.2f} kg"),
    ]
    prop_rows = [
        f'<div class="prop-row"><span class="prop-label">{_esc(k)}</span><span class="prop-val">{_esc(v)}</span></div>'
        for k, v in props_list
    ]
    slider_pct = rng.randint(22, 82)
    prop_rows.append(
        f'<div class="prop-row"><span class="prop-label">Roughness</span><div class="slider-track"><div class="slider-fill" style="width:{slider_pct}%"></div><div class="slider-thumb" style="left:{slider_pct}%"></div></div></div>'
    )
    prop_rows.append(
        f'<div class="prop-row"><span class="prop-label">Metallic</span><div class="slider-track"><div class="slider-fill" style="width:{100-slider_pct//2}%"></div><div class="slider-thumb" style="left:{100-slider_pct//2}%"></div></div></div>'
    )
    inspector = (
        f'<div class="pane" style="width:{right_w}px;display:flex;flex-direction:column">'
        '<div class="panel-hdr"><span class="panel-hdr-title">Properties</span><span class="spacer"></span>'
        + ub.icon_btn("pin", 16, "properties_header", "properties header", "cad_prop_hdr")
        + ub.icon_btn("more_v", 16, "properties_header", "properties header", "cad_prop_hdr")
        + '</div><div style="display:flex;flex:1;overflow:hidden">'
        + prop_rail
        + '<div style="flex:1;padding:4px 0;overflow:hidden">' + "".join(prop_rows) + "</div></div></div>"
    )

    # Floating viewport HUD icon bars (top-right shading + bottom-right camera/ortho)
    vp_hud_top = (
        '<div class="vp-hud-tr">'
        + ub.icon_btn("wireframe", 18, "viewport_hud", "top right viewport toolbar", "vp_hud_tr")
        + ub.icon_btn("box_3d", 18, "viewport_hud", "top right viewport toolbar", "vp_hud_tr", active=True)
        + ub.icon_btn("sun_light", 18, "viewport_hud", "top right viewport toolbar", "vp_hud_tr")
        + ub.icon_btn("globe", 18, "viewport_hud", "top right viewport toolbar", "vp_hud_tr")
        + '<span class="tb-sep"></span>'
        + ub.icon_btn("eye_on", 18, "viewport_hud", "top right viewport toolbar", "vp_hud_tr")
        + ub.icon_btn("grid", 18, "viewport_hud", "top right viewport toolbar", "vp_hud_tr", active=True)
        + ub.icon_btn("chevron_down", 16, "viewport_hud", "top right viewport toolbar", "vp_hud_tr")
        + "</div>"
    )
    vp_hud_br = (
        '<div class="vp-hud-br">'
        + ub.icon_btn("hand_pan", 18, "viewport_hud", "bottom right viewport controls", "vp_hud_br")
        + ub.icon_btn("zoom_in", 18, "viewport_hud", "bottom right viewport controls", "vp_hud_br")
        + ub.icon_btn("camera", 18, "viewport_hud", "bottom right viewport controls", "vp_hud_br")
        + ub.icon_btn("compass", 18, "viewport_hud", "bottom right viewport controls", "vp_hud_br")
        + ub.icon_btn("zoom_fit", 18, "viewport_hud", "bottom right viewport controls", "vp_hud_br")
        + "</div>"
    )
    viewport = (
        '<div class="vp-wrap">'
        '<canvas id="cad-canvas" class="vp-canvas"></canvas>'
        '<div class="vp-info">User Perspective · Objects: 18 · Verts: 42,816 · Faces: 41,204 · Tris: 82,408</div>'
        f"{vstrip}{vp_hud_top}{vp_hud_br}</div>"
    )

    # Bottom command / timeline strip
    tl_btns = (
        '<div class="panel-hdr" style="gap:3px">'
        '<span class="panel-hdr-title">Timeline</span><span class="tb-sep"></span>'
        + ub.icon_btn("skip_back", 16, "timeline_bar", "timeline transport bar", "cad_tl")
        + ub.icon_btn("rewind", 16, "timeline_bar", "timeline transport bar", "cad_tl")
        + ub.icon_btn("play", 16, "timeline_bar", "timeline transport bar", "cad_tl")
        + ub.icon_btn("fast_fwd", 16, "timeline_bar", "timeline transport bar", "cad_tl")
        + ub.icon_btn("skip_fwd", 16, "timeline_bar", "timeline transport bar", "cad_tl")
        + ub.icon_btn("record", 16, "timeline_bar", "timeline transport bar", "cad_tl", extra_cls="danger-tint")
        + ub.icon_btn("keyframe", 16, "timeline_bar", "timeline transport bar", "cad_tl")
        + '<span class="spacer"></span><span class="mono">Frame: 120 / 250 · 60 fps</span></div>'
    )
    bottom = (
        f'<div class="cad-bottom" style="height:{bottom_h}px">'
        f"{tl_btns}<canvas id='cad-tl-canvas' style='width:100%;flex:1;display:block'></canvas></div>"
    )

    center_col = f'<div style="flex:1;display:flex;flex-direction:column;min-width:0;overflow:hidden">{viewport}{bottom}</div>'
    mid = (
        f'<div style="flex:1;display:flex;min-height:0;overflow:hidden">{inspector}{center_col}{outliner}</div>'
        if flip
        else f'<div style="flex:1;display:flex;min-height:0;overflow:hidden">{outliner}{center_col}{inspector}</div>'
    )

    statusbar = (
        '<div class="statusbar">'
        '<span class="sb-group">Command: <b>EXTRUDE</b> select faces to offset</span>'
        '<span class="spacer"></span>'
        '<span class="sb-group">SNAP</span>'
        + ub.icon_btn("magnet", 16, "status_bar", "bottom status bar", "cad_sb", active=True)
        + ub.icon_btn("grid", 16, "status_bar", "bottom status bar", "cad_sb", active=True)
        + ub.icon_btn("ruler", 16, "status_bar", "bottom status bar", "cad_sb")
        + '<span class="mono">X: 12.40 Y: -4.18 Z: 0.00 mm</span>'
        + ub.icon_btn("settings", 16, "status_bar", "bottom status bar", "cad_sb")
        + "</div>"
    )

    popup = _maybe_popup(
        ub, rng, w, h,
        [
            ("extrude", "Extrude Faces", "E"),
            ("cube_slice", "Loop Cut / Slide", "Ctrl+R"),
            ("mirror", "Mirror Along X", "Ctrl+M"),
            ("box_3d", "Apply Scale", "Ctrl+A"),
            ("", "---", ""),
            ("copy", "Duplicate Linked", "Alt+D"),
            ("delete", "Delete Vertices", "X"),
        ],
    )

    extra_css = """
.pane { display:flex; flex-direction:column; background:var(--bg-panel); border-right:1px solid var(--border); border-left:1px solid var(--border); overflow:hidden; flex-shrink:0; }
.prop-rail { width:26px; background:var(--bg-panel-alt); border-right:1px solid var(--border-subtle); display:flex; flex-direction:column; align-items:center; padding:4px 0; gap:3px; flex-shrink:0; }
.vp-wrap { position:relative; flex:1; min-height:0; background:var(--bg-canvas); overflow:hidden; }
.vp-canvas { width:100%; height:100%; display:block; }
.vp-info { position:absolute; top:8px; left:40px; font-size:calc(10px * var(--fs)); color:var(--text-muted); font-family:var(--font-mono); pointer-events:none; text-shadow:0 1px 2px rgba(0,0,0,0.6); }
.cad-vstrip { position:absolute; top:30px; left:6px; display:flex; flex-direction:column; gap:2px; padding:3px; background:var(--bg-panel); border:1px solid var(--border); border-radius:4px; opacity:0.95; }
.vp-hud-tr { position:absolute; top:6px; right:8px; display:flex; align-items:center; gap:2px; padding:2px 4px; background:var(--bg-panel); border:1px solid var(--border); border-radius:4px; opacity:0.95; }
.vp-hud-br { position:absolute; bottom:8px; right:8px; display:flex; align-items:center; gap:2px; padding:2px 4px; background:var(--bg-panel); border:1px solid var(--border); border-radius:4px; opacity:0.95; }
.cad-bottom { display:flex; flex-direction:column; background:var(--bg-panel); border-top:1px solid var(--border); flex-shrink:0; }
"""
    canvas_js = f"""
const c = document.getElementById('cad-canvas');
const cw = c.clientWidth, ch = c.clientHeight;
c.width = cw; c.height = ch;
const ctx = c.getContext('2d');
const isLight = {'true' if theme.is_light else 'false'};
const grad = ctx.createLinearGradient(0, 0, 0, ch);
grad.addColorStop(0, isLight ? '#d8e0ec' : '#30343d');
grad.addColorStop(1, isLight ? '#f4f6fa' : '#1d2026');
ctx.fillStyle = grad; ctx.fillRect(0, 0, cw, ch);
// Perspective grid
const cx = cw * 0.5, cy = ch * 0.53;
const ang = {rng.uniform(0.35, 0.78):.3f};
const rot = {rng.uniform(-0.7, 0.7):.3f};
const unit = Math.min(cw * 0.042, ch * 0.095);
function proj(x, y, z) {{
  const rx = x * Math.cos(rot) - y * Math.sin(rot);
  const ry = x * Math.sin(rot) + y * Math.cos(rot);
  const px = cx + rx * unit;
  const py = cy + (ry * Math.sin(ang) - z * Math.cos(ang)) * unit;
  return [px, py];
}}
ctx.lineWidth = 1;
for (let i = -8; i <= 8; i++) {{
  ctx.strokeStyle = i === 0 ? 'rgba(239,68,68,0.6)' : (i % 4 === 0 ? 'rgba(140,150,170,0.45)' : 'rgba(120,130,150,0.22)');
  let a = proj(-8, i, 0), b = proj(8, i, 0);
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  ctx.strokeStyle = i === 0 ? 'rgba(34,197,94,0.6)' : (i % 4 === 0 ? 'rgba(140,150,170,0.45)' : 'rgba(120,130,150,0.22)');
  a = proj(i, -8, 0); b = proj(i, 8, 0);
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
}}
// Draw multiple wireframe/shaded 3D blocks
let s = {seed};
function rand() {{ s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; }}
function drawBox(ox, oy, oz, sx, sy, sz, fillCol, edgeCol) {{
  const v = [
    proj(ox, oy, oz), proj(ox+sx, oy, oz), proj(ox+sx, oy+sy, oz), proj(ox, oy+sy, oz),
    proj(ox, oy, oz+sz), proj(ox+sx, oy, oz+sz), proj(ox+sx, oy+sy, oz+sz), proj(ox, oy+sy, oz+sz),
  ];
  const faces = [[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];
  ctx.fillStyle = fillCol;
  ctx.strokeStyle = edgeCol;
  ctx.lineWidth = 1.4;
  for (const f of faces) {{
    ctx.beginPath();
    ctx.moveTo(v[f[0]][0], v[f[0]][1]);
    for (let k=1;k<4;k++) ctx.lineTo(v[f[k]][0], v[f[k]][1]);
    ctx.closePath(); ctx.fill(); ctx.stroke();
  }}
}}
drawBox(-2.2, -1.6, 0, 4.4, 3.2, 0.9, isLight ? 'rgba(120,145,180,0.55)' : 'rgba(120,135,155,0.42)', '{theme.accent}');
drawBox(-1.3, -1.0, 0.9, 2.6, 2.0, 1.8, isLight ? 'rgba(95,120,160,0.65)' : 'rgba(150,160,175,0.38)', isLight ? '#2a3548' : '#d8dee9');
drawBox(2.8, -0.8, 0, 1.2, 1.6, 2.6, 'rgba(232,125,13,0.22)', '#e87d0d');
for (let i=0; i<3; i++) {{
  drawBox(-4.2 + i*1.1, 2.1, 0, 0.7, 0.7, 0.6 + rand()*2.0, 'rgba(59,130,246,0.18)', '#60a5fa');
}}
// Axis triad top-right below HUD
const gx = cw - 68, gy = 92;
[[34,-8,'#ef4444','X'],[-28,-14,'#22c55e','Y'],[0,-36,'#3b82f6','Z']].forEach(([dx,dy,col,lbl]) => {{
  ctx.strokeStyle = col; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(gx, gy); ctx.lineTo(gx+dx, gy+dy); ctx.stroke();
  ctx.fillStyle = col; ctx.beginPath(); ctx.arc(gx+dx, gy+dy, 8, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = '#fff'; ctx.font = 'bold 9px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(lbl, gx+dx, gy+dy);
}});
// Timeline canvas
const tc = document.getElementById('cad-tl-canvas');
tc.width = tc.clientWidth; tc.height = tc.clientHeight;
const tctx = tc.getContext('2d');
tctx.fillStyle = '{theme.bg_panel_alt}'; tctx.fillRect(0,0,tc.width,tc.height);
tctx.strokeStyle = '{theme.grid_line}'; tctx.fillStyle = '{theme.text_dim}'; tctx.font = '10px monospace';
for (let x=40; x<tc.width; x+=28) {{
  tctx.beginPath(); tctx.moveTo(x,0); tctx.lineTo(x,tc.height); tctx.stroke();
  if (((x-40)/28)%5===0) tctx.fillText(String((x-40)/28*10), x+3, 12);
}}
const playX = 40 + 12 * 28;
tctx.strokeStyle = '{theme.accent}'; tctx.lineWidth = 2;
tctx.beginPath(); tctx.moveTo(playX,0); tctx.lineTo(playX,tc.height); tctx.stroke();
for (let r=0; r<4; r++) {{
  for (let k=0; k<6; k++) {{
    const kx = 80 + ((k*7+r*3)%28)*28;
    const ky = 28 + r*20;
    tctx.fillStyle = (k===2&&r===1) ? '{theme.accent}' : '#f59e0b';
    tctx.beginPath(); tctx.moveTo(kx,ky-5); tctx.lineTo(kx+5,ky); tctx.lineTo(kx,ky+5); tctx.lineTo(kx-5,ky); tctx.closePath(); tctx.fill();
  }}
}}
"""
    body = f'<div class="app-root">{_window_chrome(ub, platform, f"{app_name} - {fname}", "box_3d")}{menubar}{rtabs}{tb_html}{mid}{statusbar}{popup}</div>'
    return _wrap_html(theme, fs, extra_css, body, canvas_js), app_name


# ---------------------------------------------------------------------------
# 2. DAW / Audio Workstation (Ableton / FL Studio / Reaper style)
# ---------------------------------------------------------------------------
def _build_daw(ub: _UIBuilder, rng: random.Random, theme: Theme, w: int, h: int, platform: str, fs: float) -> tuple[str, str]:
    app_names = [
        ("LiveStation 12", "midnight_synth_mix.als"),
        ("BeatForge Studio", "drums_session_128bpm.flp"),
        ("WaveRack DAW", "mastering_v3.rpp"),
        ("SonicDesk Pro", "film_score_cue04.prj"),
    ]
    app_name, fname = rng.choice(app_names)
    bpm = rng.choice([92, 110, 124, 128, 140, 152, 174])
    icon_sz = rng.choice([18, 20, 22])
    left_w = rng.randint(190, 250)
    mixer_h = rng.randint(200, 260)
    n_tracks = rng.randint(6, 9)
    n_mixer = min(16, max(8, w // 175))
    seed = rng.randint(1, 99999)

    transport = (
        '<div class="toolbar" style="height:36px;gap:4px">'
        + ub.icon_btn("skip_back", icon_sz, "transport_bar", "top transport bar", "daw_transport")
        + ub.icon_btn("rewind", icon_sz, "transport_bar", "top transport bar", "daw_transport")
        + ub.icon_btn("play", icon_sz, "transport_bar", "top transport bar", "daw_transport", active=True, extra_cls="success-tint")
        + ub.icon_btn("stop", icon_sz, "transport_bar", "top transport bar", "daw_transport")
        + ub.icon_btn("record", icon_sz, "transport_bar", "top transport bar", "daw_transport", extra_cls="danger-tint")
        + ub.icon_btn("loop", icon_sz, "transport_bar", "top transport bar", "daw_transport", active=rng.random() < 0.6)
        + ub.icon_btn("fast_fwd", icon_sz, "transport_bar", "top transport bar", "daw_transport")
        + '<span class="tb-sep"></span>'
        + f'<div class="daw-lcd"><span class="lbl">BPM</span><span class="val">{bpm}.00</span></div>'
        + f'<div class="daw-lcd"><span class="lbl">SIG</span><span class="val">4/4</span></div>'
        + f'<div class="daw-lcd"><span class="lbl">BAR</span><span class="val">017.3.2</span></div>'
        + '<span class="tb-sep"></span>'
        + ub.icon_btn("metronome", icon_sz, "transport_bar", "top transport bar", "daw_tp_right", active=rng.random() < 0.5)
        + ub.icon_btn("magnet", icon_sz, "transport_bar", "top transport bar", "daw_tp_right", active=True)
        + ub.icon_btn("cut", icon_sz, "transport_bar", "top transport bar", "daw_tp_right")
        + ub.icon_btn("pen_bezier", icon_sz, "transport_bar", "top transport bar", "daw_tp_right")
        + ub.icon_btn("sliders", icon_sz, "transport_bar", "top transport bar", "daw_tp_right")
        + ub.icon_btn("waveform", icon_sz, "transport_bar", "top transport bar", "daw_tp_right")
        + '<span style="flex:1"></span>'
        + ub.icon_btn("cpu", 18, "transport_bar", "top transport bar", "daw_sys")
        + ub.icon_btn("plug", 18, "transport_bar", "top transport bar", "daw_sys")
        + ub.icon_btn("volume_on", 18, "transport_bar", "top transport bar", "daw_sys")
        + ub.icon_btn("settings", 18, "transport_bar", "top transport bar", "daw_sys")
        + "</div>"
    )

    browser_cats = [
        ("Sounds", "waveform"), ("Drums", "disc"), ("Synths", "sliders"),
        ("Audio Effects", "zap"), ("MIDI Effects", "code_braces"),
        ("Samples", "folder"), ("Plugins (VST3)", "plug"), ("Presets", "bookmark"),
        ("User Library", "star"), ("Current Project", "home"),
    ]
    brows_html = (
        f'<div class="daw-browser" style="width:{left_w}px">'
        '<div class="panel-hdr"><span class="panel-hdr-title">Browser</span><span class="spacer"></span>'
        + ub.icon_btn("search", 16, "browser_header", "browser header", "daw_bh")
        + ub.icon_btn("plus", 16, "browser_header", "browser header", "daw_bh")
        + "</div>"
        + "".join(
            f'<div class="tree-row{" selected" if i==2 else ""}"><span class="ti" style="display:inline-flex">{ub.icon(ic if ic != "disc" else "pcb_via").svg}</span><span>{_esc(nm)}</span></div>'
            for i, (nm, ic) in enumerate(browser_cats)
        )
        + '<div class="popup-sep"></div>'
        + "".join(
            f'<div class="tree-row" style="padding-left:18px;color:var(--text-muted)"><span class="ti" style="display:inline-flex">{ub.icon("waveform").svg}</span><span>{_esc(s)}</span></div>'
            for s in ["Kick_909_Dry.wav", "Snare_Crisp_04.wav", "Hat_Closed_12.wav", "Bass_Saw_C1.fxp", "Pad_Warm_Air.als", "Vox_Chop_Em.wav"]
        )
        + "</div>"
    )

    track_names = ["Kick", "Snare", "Hi-Hat", "Sub Bass", "Lead Synth", "Warm Pad", "Pluck Arp", "Vocal Bus", "FX Riser"]
    track_cols = ["#f97316", "#eab308", "#22c55e", "#06b6d4", "#3b82f6", "#8b5cf6", "#ec4899", "#f43f5e", "#14b8a6"]
    th_rows = []
    for i in range(n_tracks):
        tname = track_names[i % len(track_names)]
        tcol = track_cols[i % len(track_cols)]
        mute_ic = ub.icon_btn("volume_off" if i == 3 else "volume_on", 16, "track_headers", f"track {i+1} controls", f"daw_trk_{i}", active=(i == 3), row_context=f"Track {i+1} ({tname})", annotate=(i in (0, 2, 3, 5)))
        solo_ic = ub.icon_btn("headphones", 16, "track_headers", f"track {i+1} controls", f"daw_trk_{i}", active=(i == 1), row_context=f"Track {i+1} ({tname})", annotate=(i in (1, 4)))
        arm_ic = ub.icon_btn("record", 16, "track_headers", f"track {i+1} controls", f"daw_trk_{i}", extra_cls="danger-tint" if i == 0 else "subtle", row_context=f"Track {i+1} ({tname})", annotate=(i == 0))
        th_rows.append(
            f'<div class="daw-trk-hdr" style="border-left:4px solid {tcol}">'
            f'<div style="display:flex;align-items:center;gap:4px;overflow:hidden"><span class="mono" style="color:var(--text-dim)">{i+1}</span>'
            f'<span style="font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{_esc(tname)}</span></div>'
            f'<div style="display:flex;align-items:center;gap:2px;margin-top:3px">{mute_ic}{solo_ic}{arm_ic}<span style="flex:1"></span><span class="mono" style="font-size:9.5px;color:var(--text-muted)">{rng.uniform(-12, 2):.1f} dB</span></div>'
            "</div>"
        )

    arrange = (
        '<div style="flex:1;display:flex;flex-direction:column;min-width:0;overflow:hidden">'
        '<div class="panel-hdr"><span class="panel-hdr-title">Arrangement</span><span class="tb-sep"></span>'
        + ub.icon_btn("select_cursor", 16, "arrangement_toolbar", "arrangement toolbar", "daw_arr", active=True)
        + ub.icon_btn("cut", 16, "arrangement_toolbar", "arrangement toolbar", "daw_arr")
        + ub.icon_btn("pencil", 16, "arrangement_toolbar", "arrangement toolbar", "daw_arr")
        + ub.icon_btn("eraser", 16, "arrangement_toolbar", "arrangement toolbar", "daw_arr")
        + ub.icon_btn("zoom_in", 16, "arrangement_toolbar", "arrangement toolbar", "daw_arr")
        + ub.icon_btn("zoom_out", 16, "arrangement_toolbar", "arrangement toolbar", "daw_arr")
        + ub.icon_btn("zoom_fit", 16, "arrangement_toolbar", "arrangement toolbar", "daw_arr")
        + '<span class="spacer"></span><span class="mono">Grid: 1/16</span></div>'
        '<div style="flex:1;display:flex;min-height:0;overflow:hidden">'
        f'<div class="daw-trk-col">{"".join(th_rows)}</div>'
        '<canvas id="daw-canvas" style="flex:1;height:100%;display:block;min-width:0"></canvas>'
        "</div></div>"
    )

    strips = []
    for i in range(n_mixer):
        lbl = "MASTER" if i == n_mixer - 1 else (track_names[i % len(track_names)])
        tcol = theme.accent if i == n_mixer - 1 else track_cols[i % len(track_cols)]
        fader_pct = rng.randint(30, 88)
        lvl_pct = rng.randint(25, 92)
        pan_deg = rng.randint(-60, 60)
        m_btn = ub.icon_btn("volume_off" if i == 3 else "volume_on", 16, "mixer_strip", "mixer channel strip", f"mx_{i}", row_context=f"{lbl} mixer channel", annotate=(i in (2, 5)))
        s_btn = ub.icon_btn("headphones", 16, "mixer_strip", "mixer channel strip", f"mx_{i}", row_context=f"{lbl} mixer channel", annotate=(i == 4))
        fx_btn = ub.icon_btn("plug", 16, "mixer_strip", "mixer channel strip", f"mx_{i}", extra_cls="subtle", row_context=f"{lbl} mixer channel", annotate=(i == 6))
        knob = f'<svg viewBox="0 0 28 28" width="24" height="24"><circle cx="14" cy="14" r="10" fill="var(--bg-input)" stroke="var(--border)" stroke-width="1.5"/><line x1="14" y1="14" x2="{14+7*0.7:.1f}" y2="{14-7*0.7:.1f}" stroke="{tcol}" stroke-width="2" transform="rotate({pan_deg} 14 14)"/></svg>'
        strips.append(
            f'<div class="mx-strip{" master" if i == n_mixer - 1 else ""}">'
            f'<div class="mx-name" style="border-top:3px solid {tcol}">{_esc(lbl)}</div>'
            f'<div style="display:flex;justify-content:center;padding:3px 0">{knob}</div>'
            f'<div style="display:flex;gap:2px;justify-content:center;margin-bottom:4px">{m_btn}{s_btn}{fx_btn}</div>'
            f'<div class="mx-meter-area">'
            f'<div class="mx-meter"><div class="mx-meter-fill" style="height:{lvl_pct}%;background:linear-gradient(to top,#22c55e 0%,#22c55e 65%,#eab308 85%,#ef4444 100%)"></div></div>'
            f'<div class="mx-fader"><div class="mx-fader-cap" style="bottom:{fader_pct}%"></div></div>'
            f'<div class="mx-meter"><div class="mx-meter-fill" style="height:{max(10,lvl_pct-rng.randint(0,12))}%;background:linear-gradient(to top,#22c55e 0%,#22c55e 65%,#eab308 85%,#ef4444 100%)"></div></div>'
            "</div>"
            f'<div class="mono" style="text-align:center;font-size:9px;color:var(--text-dim);padding:2px 0">{rng.uniform(-14, 1):.1f} dB</div>'
            "</div>"
        )
    mixer = (
        f'<div class="daw-mixer" style="height:{mixer_h}px">'
        '<div class="panel-hdr"><span class="panel-hdr-title">Mixer & Piano Roll</span><span class="spacer"></span>'
        + ub.icon_btn("sliders", 16, "mixer_header", "mixer header", "daw_mh")
        + ub.icon_btn("bar_chart_2", 16, "mixer_header", "mixer header", "daw_mh")
        + ub.icon_btn("panel_bottom", 16, "mixer_header", "mixer header", "daw_mh")
        + '</div><div style="flex:1;display:flex;overflow:hidden">'
        + "".join(strips)
        + '<canvas id="daw-piano" style="flex:1;min-width:220px;border-left:1px solid var(--border);display:block"></canvas>'
        + "</div></div>"
    )

    statusbar = (
        '<div class="statusbar">'
        '<span class="sb-group">Audio: PipeWire 48 kHz / 128 smp (2.7 ms)</span>'
        '<span class="spacer"></span>'
        + ub.icon_btn("mic", 16, "status_bar", "bottom status bar", "daw_sb")
        + ub.icon_btn("headphones", 16, "status_bar", "bottom status bar", "daw_sb")
        + f'<span class="mono">CPU {rng.randint(11,38)}% · RAM 3.2 GB</span>'
        + "</div>"
    )
    popup = _maybe_popup(
        ub, rng, w, h,
        [
            ("cut", "Split Clip at Playhead", "Ctrl+E"),
            ("copy", "Duplicate Clip", "Ctrl+D"),
            ("waveform", "Consolidate Audio", "Ctrl+J"),
            ("sliders", "Show Automation Lane", "A"),
            ("", "---", ""),
            ("volume_off", "Mute / Deactivate Clip", "0"),
            ("delete", "Delete Clip", "Del"),
        ],
    )
    extra_css = """
.daw-lcd { display:inline-flex; align-items:center; gap:5px; padding:2px 8px; background:var(--bg-input); border:1px solid var(--border); border-radius:3px; font-family:var(--font-mono); }
.daw-lcd .lbl { font-size:9px; color:var(--text-dim); }
.daw-lcd .val { font-size:12px; color:var(--accent); font-weight:700; }
.daw-browser { background:var(--bg-panel); border-right:1px solid var(--border); display:flex; flex-direction:column; flex-shrink:0; overflow:hidden; }
.daw-trk-col { width:168px; background:var(--bg-panel); border-right:1px solid var(--border); display:flex; flex-direction:column; flex-shrink:0; }
.daw-trk-hdr { flex:1; padding:4px 6px; border-bottom:1px solid var(--border-subtle); display:flex; flex-direction:column; justify-content:center; }
.daw-mixer { display:flex; flex-direction:column; background:var(--bg-panel); border-top:1px solid var(--border); flex-shrink:0; }
.mx-strip { width:82px; border-right:1px solid var(--border-subtle); display:flex; flex-direction:column; flex-shrink:0; background:var(--bg-panel); }
.mx-strip.master { background:var(--bg-panel-alt); border-left:2px solid var(--border); }
.mx-name { text-align:center; font-size:10px; font-weight:600; padding:3px 2px; border-bottom:1px solid var(--border-subtle); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.mx-meter-area { flex:1; display:flex; justify-content:center; gap:7px; padding:6px 0; position:relative; }
.mx-meter { width:7px; height:100%; background:var(--bg-input); border-radius:2px; position:relative; overflow:hidden; }
.mx-meter-fill { position:absolute; left:0; right:0; bottom:0; border-radius:2px; }
.mx-fader { width:12px; height:100%; background:var(--bg-input); border:1px solid var(--border-subtle); border-radius:2px; position:relative; }
.mx-fader-cap { position:absolute; left:-4px; right:-4px; height:12px; background:var(--text-muted); border:1px solid var(--border); border-radius:2px; transform:translateY(50%); }
"""
    cols_js = json.dumps(track_cols)
    canvas_js = f"""
const c = document.getElementById('daw-canvas');
c.width = c.clientWidth; c.height = c.clientHeight;
const ctx = c.getContext('2d');
const cw = c.width, ch = c.height;
ctx.fillStyle = '{theme.bg_canvas}'; ctx.fillRect(0, 0, cw, ch);
const nT = {n_tracks};
const th = ch / nT;
const cols = {cols_js};
let s = {seed};
function rand() {{ s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; }}
for (let x = 0; x < cw; x += 48) {{
  ctx.strokeStyle = x % 192 === 0 ? '{theme.grid_major}' : '{theme.grid_line}';
  ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, ch); ctx.stroke();
}}
for (let r = 0; r < nT; r++) {{
  const y = r * th;
  ctx.strokeStyle = '{theme.border_subtle}';
  ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(cw, y); ctx.stroke();
  let x = Math.floor(rand() * 3) * 48;
  while (x < cw - 80) {{
    const cl = (2 + Math.floor(rand() * 5)) * 48;
    const col = cols[r % cols.length];
    ctx.fillStyle = col + '44';
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.2;
    ctx.fillRect(x + 2, y + 4, cl - 4, th - 8);
    ctx.strokeRect(x + 2, y + 4, cl - 4, th - 8);
    // Waveform inside clip
    ctx.strokeStyle = col;
    ctx.beginPath();
    const midY = y + th * 0.5;
    for (let wx = x + 6; wx < x + cl - 6; wx += 3) {{
      const amp = (0.15 + rand() * 0.72) * (th * 0.34);
      ctx.moveTo(wx, midY - amp); ctx.lineTo(wx, midY + amp);
    }}
    ctx.stroke();
    x += cl + Math.floor(rand() * 2) * 48;
  }}
}}
const ph = Math.floor(cw * 0.34);
ctx.strokeStyle = '{theme.accent}'; ctx.lineWidth = 2;
ctx.beginPath(); ctx.moveTo(ph, 0); ctx.lineTo(ph, ch); ctx.stroke();
// Piano roll
const pc = document.getElementById('daw-piano');
pc.width = pc.clientWidth; pc.height = pc.clientHeight;
const pctx = pc.getContext('2d');
pctx.fillStyle = '{theme.bg_canvas}'; pctx.fillRect(0, 0, pc.width, pc.height);
const rows = 14, rh = pc.height / rows;
for (let r = 0; r < rows; r++) {{
  const black = [1,3,6,8,10].includes(r % 12);
  pctx.fillStyle = black ? 'rgba(0,0,0,0.18)' : 'rgba(255,255,255,0.02)';
  pctx.fillRect(28, r*rh, pc.width-28, rh);
  pctx.fillStyle = black ? '#1c1c20' : '#d8dce2';
  pctx.fillRect(0, r*rh, 26, rh-1);
  pctx.strokeStyle = '{theme.grid_line}';
  pctx.beginPath(); pctx.moveTo(28, r*rh); pctx.lineTo(pc.width, r*rh); pctx.stroke();
}}
for (let x = 28; x < pc.width; x += 28) {{
  pctx.strokeStyle = ((x-28)%112===0) ? '{theme.grid_major}' : '{theme.grid_line}';
  pctx.beginPath(); pctx.moveTo(x, 0); pctx.lineTo(x, pc.height); pctx.stroke();
}}
for (let i = 0; i < 26; i++) {{
  const nx = 28 + Math.floor(rand() * Math.max(4, (pc.width - 60) / 28)) * 28;
  const ny = Math.floor(rand() * rows) * rh;
  const nw = (1 + Math.floor(rand() * 3)) * 28 - 2;
  pctx.fillStyle = '{theme.accent}';
  pctx.fillRect(nx + 1, ny + 2, nw, rh - 4);
}}
"""
    mid = f'<div style="flex:1;display:flex;min-height:0;overflow:hidden">{brows_html}{arrange}</div>'
    body = f'<div class="app-root">{_window_chrome(ub, platform, f"{app_name} - {fname}", "waveform")}{transport}{mid}{mixer}{statusbar}{popup}</div>'
    return _wrap_html(theme, fs, extra_css, body, canvas_js), app_name


# ---------------------------------------------------------------------------
# 3. NLE / Video Editor (DaVinci Resolve / Premiere Pro style)
# ---------------------------------------------------------------------------
def _build_nle(ub: _UIBuilder, rng: random.Random, theme: Theme, w: int, h: int, platform: str, fs: float) -> tuple[str, str]:
    app_names = [
        ("CutGrade Resolve", "doc_episode_07_final.drp"),
        ("FrameLine NLE", "commercial_cut_v5.prproj"),
        ("CineEdit Pro", "trailer_4k_master.fcpx"),
    ]
    app_name, fname = rng.choice(app_names)
    icon_sz = rng.choice([18, 20, 22])
    bin_w = rng.randint(230, 320)
    insp_w = rng.randint(260, 340)
    tl_h = rng.randint(230, 310)
    seed = rng.randint(1, 99999)

    pages = ["Media", "Cut", "Edit", "Fusion", "Color", "Fairlight", "Deliver"]
    act_p = rng.choice([2, 4])
    topbar = (
        '<div class="toolbar" style="height:28px">'
        + ub.icon_btn("open_folder", 18, "top_toolbar", "top NLE toolbar", "nle_top_l")
        + ub.icon_btn("import", 18, "top_toolbar", "top NLE toolbar", "nle_top_l")
        + ub.icon_btn("save", 18, "top_toolbar", "top NLE toolbar", "nle_top_l")
        + ub.icon_btn("undo", 18, "top_toolbar", "top NLE toolbar", "nle_top_l")
        + ub.icon_btn("redo", 18, "top_toolbar", "top NLE toolbar", "nle_top_l")
        + '<span class="spacer"></span>'
        + "".join(
            ub.text_ctrl("div", p, "tab active" if i == act_p else "tab", "workspace_tabs", "workspace tabs bar", "nle_pages", style="height:24px;border-radius:3px")
            for i, p in enumerate(pages)
        )
        + '<span class="spacer"></span>'
        + ub.icon_btn("export", 18, "top_toolbar", "top NLE toolbar", "nle_top_r")
        + ub.icon_btn("settings", 18, "top_toolbar", "top NLE toolbar", "nle_top_r")
        + "</div>"
    )

    clips = ["A001_drone_city.mov", "B004_interview.mp4", "C012_broll_lab.mov", "A008_sunset_timelapse.r3d", "SFX_whoosh_01.wav", "MUS_underscore.wav", "GFX_lower_third.png", "LUT_Kodak2383.cube"]
    clip_cols = ["#2563eb", "#0d9488", "#d97706", "#7c3aed", "#16a34a", "#059669", "#db2777", "#64748b"]
    bin_cards = []
    for i, cn in enumerate(clips):
        col = clip_cols[i % len(clip_cols)]
        bin_cards.append(
            f'<div class="nle-clip"><div class="nle-thumb" style="background:linear-gradient(135deg,{col},{col}44)"><span class="mono" style="font-size:9px;color:#fff;opacity:0.9">00:0{i+1}:1{i}</span></div>'
            f'<div style="font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:2px 3px">{_esc(cn)}</div></div>'
        )
    media_bin = (
        f'<div class="pane" style="width:{bin_w}px">'
        '<div class="panel-hdr"><span class="panel-hdr-title">Media Pool</span><span class="spacer"></span>'
        + ub.icon_btn("search", 16, "media_bin_header", "media pool header", "nle_bh")
        + ub.icon_btn("grid", 16, "media_bin_header", "media pool header", "nle_bh", active=True)
        + ub.icon_btn("list", 16, "media_bin_header", "media pool header", "nle_bh")
        + ub.icon_btn("import", 16, "media_bin_header", "media pool header", "nle_bh")
        + '</div><div class="nle-bin-grid">' + "".join(bin_cards) + "</div></div>"
    )

    monitors = (
        '<div style="flex:1;display:flex;gap:4px;padding:4px;background:var(--bg-app);min-width:0;overflow:hidden">'
        '<div class="nle-mon"><div class="panel-hdr"><span>Source: A001_drone_city.mov</span><span class="spacer"></span><span class="mono">01:02:14:08</span></div>'
        '<canvas id="nle-src" style="flex:1;width:100%;display:block"></canvas>'
        '<div class="nle-mon-bar">'
        + ub.icon_btn("skip_back", 16, "source_monitor", "source monitor controls", "nle_src_c")
        + ub.icon_btn("play", 16, "source_monitor", "source monitor controls", "nle_src_c")
        + ub.icon_btn("skip_fwd", 16, "source_monitor", "source monitor controls", "nle_src_c")
        + ub.icon_btn("loop", 16, "source_monitor", "source monitor controls", "nle_src_c")
        + ub.icon_btn("camera", 16, "source_monitor", "source monitor controls", "nle_src_c")
        + '</div></div>'
        '<div class="nle-mon"><div class="panel-hdr"><span>Program: Timeline_01</span><span class="spacer"></span><span class="mono">00:04:22:19</span></div>'
        '<canvas id="nle-pgm" style="flex:1;width:100%;display:block"></canvas>'
        '<div class="nle-mon-bar">'
        + ub.icon_btn("skip_back", 16, "program_monitor", "program monitor controls", "nle_pgm_c")
        + ub.icon_btn("rewind", 16, "program_monitor", "program monitor controls", "nle_pgm_c")
        + ub.icon_btn("play", 16, "program_monitor", "program monitor controls", "nle_pgm_c", active=True)
        + ub.icon_btn("fast_fwd", 16, "program_monitor", "program monitor controls", "nle_pgm_c")
        + ub.icon_btn("skip_fwd", 16, "program_monitor", "program monitor controls", "nle_pgm_c")
        + ub.icon_btn("subtitles", 16, "program_monitor", "program monitor controls", "nle_pgm_c")
        + ub.icon_btn("zoom_fit", 16, "program_monitor", "program monitor controls", "nle_pgm_c")
        + '</div></div></div>'
    )

    color_panel = (
        f'<div class="pane" style="width:{insp_w}px">'
        '<div class="panel-hdr"><span class="panel-hdr-title">Color Wheels</span><span class="spacer"></span>'
        + ub.icon_btn("palette", 16, "color_header", "color panel header", "nle_ch", active=True)
        + ub.icon_btn("sliders", 16, "color_header", "color panel header", "nle_ch")
        + ub.icon_btn("refresh", 16, "color_header", "color panel header", "nle_ch")
        + '</div><canvas id="nle-wheels" style="width:100%;height:130px;display:block"></canvas>'
        '<div style="padding:4px 0">'
        + "".join(
            f'<div class="prop-row"><span class="prop-label">{lbl}</span><div class="slider-track"><div class="slider-fill" style="width:{pct}%"></div><div class="slider-thumb" style="left:{pct}%"></div></div><span class="mono" style="width:32px;text-align:right">{(pct-50)/10:+.1f}</span></div>'
            for lbl, pct in [("Exposure", 58), ("Contrast", 64), ("Highlights", 42), ("Shadows", 55), ("Saturation", 68), ("Temp", 47)]
        )
        + "</div></div>"
    )

    tl_toolbar = (
        '<div class="toolbar" style="height:28px;gap:3px">'
        + ub.icon_btn("select_cursor", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb", active=True)
        + ub.icon_btn("cut", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb", func_override=["split clip", "razor blade tool", "cut clip at playhead"])
        + ub.icon_btn("move_gizmo", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb")
        + ub.icon_btn("magnet", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb", active=True, func_override=["toggle snapping", "magnetic snap tool"])
        + ub.icon_btn("link", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb", active=True, func_override=["link audio and video clips", "toggle linked selection"])
        + ub.icon_btn("unlink", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb")
        + ub.icon_btn("keyframe", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb")
        + ub.icon_btn("bookmark", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb")
        + ub.icon_btn("subtitles", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb")
        + ub.icon_btn("mic", icon_sz, "timeline_toolbar", "timeline edit toolbar", "nle_tl_tb")
        + '<span class="spacer"></span>'
        + ub.icon_btn("zoom_out", 18, "timeline_toolbar", "timeline edit toolbar", "nle_tl_z")
        + ub.icon_btn("zoom_in", 18, "timeline_toolbar", "timeline edit toolbar", "nle_tl_z")
        + ub.icon_btn("zoom_fit", 18, "timeline_toolbar", "timeline edit toolbar", "nle_tl_z")
        + "</div>"
    )
    tl_labels = [("V3", "#a855f7"), ("V2", "#3b82f6"), ("V1", "#2563eb"), ("A1", "#10b981"), ("A2", "#059669"), ("A3", "#14b8a6")]
    tl_hdrs = "".join(
        f'<div class="nle-trk-hdr"><span class="badge" style="background:{c}">{lbl}</span>'
        + ub.icon_btn("eye_on" if lbl.startswith("V") else "volume_on", 16, "timeline_headers", f"track {lbl} header", "", row_context=f"track {lbl}", annotate=(lbl in ("V1", "A1")))
        + ub.icon_btn("lock", 16, "timeline_headers", f"track {lbl} header", "", extra_cls="subtle", row_context=f"track {lbl}", annotate=(lbl == "V2"))
        + "</div>"
        for lbl, c in tl_labels
    )
    timeline = (
        f'<div style="height:{tl_h}px;display:flex;flex-direction:column;background:var(--bg-panel);border-top:1px solid var(--border);flex-shrink:0">'
        f'{tl_toolbar}<div style="flex:1;display:flex;min-height:0;overflow:hidden">'
        f'<div style="width:94px;display:flex;flex-direction:column;border-right:1px solid var(--border);flex-shrink:0">{tl_hdrs}</div>'
        '<canvas id="nle-tl" style="flex:1;height:100%;display:block;min-width:0"></canvas></div></div>'
    )
    statusbar = (
        '<div class="statusbar">'
        '<span>Sequence: 3840x2160 · 23.976 fps · Rec.709</span><span class="spacer"></span>'
        '<span class="mono">Cache: 94% · GPU Off (Software)</span></div>'
    )
    popup = _maybe_popup(
        ub, rng, w, h,
        [
            ("cut", "Razor Split at Playhead", "Ctrl+B"),
            ("unlink", "Unlink Audio/Video", "Ctrl+Alt+L"),
            ("keyframe", "Add Speed Keyframe", "K"),
            ("bookmark", "Add Timeline Marker", "M"),
            ("", "---", ""),
            ("palette", "Copy Color Grade", "Ctrl+C"),
            ("delete", "Ripple Delete", "Shift+Del"),
        ],
    )
    extra_css = """
.pane { display:flex; flex-direction:column; background:var(--bg-panel); border-right:1px solid var(--border); border-left:1px solid var(--border); overflow:hidden; flex-shrink:0; }
.nle-bin-grid { display:grid; grid-template-columns:1fr 1fr; gap:6px; padding:6px; overflow:hidden; }
.nle-clip { background:var(--bg-panel-alt); border:1px solid var(--border-subtle); border-radius:3px; overflow:hidden; }
.nle-thumb { height:56px; display:flex; align-items:flex-end; justify-content:flex-end; padding:3px 4px; }
.nle-mon { flex:1; display:flex; flex-direction:column; background:var(--bg-panel); border:1px solid var(--border); border-radius:3px; overflow:hidden; min-width:0; }
.nle-mon-bar { height:26px; display:flex; align-items:center; justify-content:center; gap:4px; background:var(--bg-panel-alt); border-top:1px solid var(--border-subtle); }
.nle-trk-hdr { flex:1; display:flex; align-items:center; gap:4px; padding:0 5px; border-bottom:1px solid var(--border-subtle); }
"""
    canvas_js = f"""
function drawFrame(id, seedOffset, label) {{
  const c = document.getElementById(id); c.width = c.clientWidth; c.height = c.clientHeight;
  const ctx = c.getContext('2d'); const w = c.width, h = c.height;
  const g = ctx.createLinearGradient(0, 0, w, h);
  g.addColorStop(0, seedOffset ? '#1e293b' : '#0f172a');
  g.addColorStop(0.55, seedOffset ? '#334155' : '#1e3a5f');
  g.addColorStop(1, seedOffset ? '#0f172a' : '#3b2f4a');
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
  // Stylized horizon & subject silhouettes
  ctx.fillStyle = 'rgba(245,158,11,0.55)'; ctx.beginPath(); ctx.arc(w*(0.3+0.3*seedOffset), h*0.36, Math.min(w,h)*0.12, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle = 'rgba(15,23,42,0.75)';
  ctx.beginPath(); ctx.moveTo(0, h); ctx.lineTo(0, h*0.62); ctx.lineTo(w*0.28, h*0.48); ctx.lineTo(w*0.56, h*0.64); ctx.lineTo(w*0.82, h*0.44); ctx.lineTo(w, h*0.58); ctx.lineTo(w, h); ctx.closePath(); ctx.fill();
  // Safe area guides
  ctx.strokeStyle = 'rgba(255,255,255,0.22)'; ctx.lineWidth = 1;
  ctx.strokeRect(w*0.1, h*0.1, w*0.8, h*0.8);
  ctx.fillStyle = 'rgba(0,0,0,0.5)'; ctx.fillRect(8, h-24, 92, 18);
  ctx.fillStyle = '#e2e8f0'; ctx.font = '10px monospace'; ctx.fillText(label, 14, h-12);
}}
drawFrame('nle-src', 0, 'SRC 23.976');
drawFrame('nle-pgm', 1, 'PGM 4K REC');
// Color wheels
const wc = document.getElementById('nle-wheels'); wc.width = wc.clientWidth; wc.height = wc.clientHeight;
const wctx = wc.getContext('2d');
wctx.fillStyle = '{theme.bg_panel_alt}'; wctx.fillRect(0,0,wc.width,wc.height);
const labels = ['LIFT','GAMMA','GAIN'];
for (let i=0; i<3; i++) {{
  const cx = (i+0.5)*wc.width/3, cy = wc.height*0.46, r = Math.min(wc.width/7.5, wc.height*0.33);
  const rg = wctx.createRadialGradient(cx,cy,2,cx,cy,r);
  rg.addColorStop(0,'#e2e8f0'); rg.addColorStop(1,'#334155');
  wctx.fillStyle = rg; wctx.beginPath(); wctx.arc(cx,cy,r,0,Math.PI*2); wctx.fill();
  wctx.strokeStyle = '{theme.border}'; wctx.lineWidth = 1.5; wctx.stroke();
  // Subtle hue arc
  ['#ef4444','#eab308','#22c55e','#3b82f6'].forEach((col,k)=>{{
    wctx.strokeStyle = col; wctx.lineWidth = 2.5;
    wctx.beginPath(); wctx.arc(cx,cy,r+3,k*Math.PI/2,k*Math.PI/2+1.2); wctx.stroke();
  }});
  wctx.fillStyle = '#fff'; wctx.beginPath(); wctx.arc(cx+(i-1)*4, cy+(i===1?-3:2), 3.5, 0, Math.PI*2); wctx.fill();
  wctx.fillStyle = '{theme.text_muted}'; wctx.font = 'bold 9px sans-serif'; wctx.textAlign='center';
  wctx.fillText(labels[i], cx, wc.height-8);
}}
// Timeline canvas
const tc = document.getElementById('nle-tl'); tc.width = tc.clientWidth; tc.height = tc.clientHeight;
const tctx = tc.getContext('2d');
tctx.fillStyle = '{theme.bg_canvas}'; tctx.fillRect(0,0,tc.width,tc.height);
const nT = 6, th = tc.height / nT;
const tcols = ['#a855f7','#3b82f6','#2563eb','#10b981','#059669','#14b8a6'];
let s = {seed}; function rand(){{s=(s*16807)%2147483647;return (s-1)/2147483646;}}
for (let r=0; r<nT; r++) {{
  const y = r*th; tctx.strokeStyle = '{theme.border_subtle}'; tctx.beginPath(); tctx.moveTo(0,y); tctx.lineTo(tc.width,y); tctx.stroke();
  let x = (r<2? 80 : 0) + Math.floor(rand()*40);
  while (x < tc.width - 70) {{
    const cl = 70 + Math.floor(rand()*160);
    tctx.fillStyle = tcols[r]+'66'; tctx.strokeStyle = tcols[r];
    tctx.fillRect(x, y+3, cl-3, th-6); tctx.strokeRect(x, y+3, cl-3, th-6);
    if (r>=3) {{
      tctx.strokeStyle = '#6ee7b7'; tctx.beginPath();
      for (let wx=x+3; wx<x+cl-6; wx+=3) {{ const a=rand()*(th*0.3); tctx.moveTo(wx,y+th/2-a); tctx.lineTo(wx,y+th/2+a); }}
      tctx.stroke();
    }}
    x += cl + (r<2? 45 : 4);
  }}
}}
const px = Math.floor(tc.width*0.42);
tctx.strokeStyle = '#ef4444'; tctx.lineWidth = 2; tctx.beginPath(); tctx.moveTo(px,0); tctx.lineTo(px,tc.height); tctx.stroke();
"""
    mid = f'<div style="flex:1;display:flex;min-height:0;overflow:hidden">{media_bin}{monitors}{color_panel}</div>'
    body = f'<div class="app-root">{_window_chrome(ub, platform, f"{app_name} - {fname}", "clapper")}{topbar}{mid}{timeline}{statusbar}{popup}</div>'
    return _wrap_html(theme, fs, extra_css, body, canvas_js), app_name


# ---------------------------------------------------------------------------
# 4. IDE / Dev Workspace (VS Code / JetBrains / Android Studio style)
# ---------------------------------------------------------------------------
def _build_ide(ub: _UIBuilder, rng: random.Random, theme: Theme, w: int, h: int, platform: str, fs: float) -> tuple[str, str]:
    app_names = [
        ("CodeStudio", "executioner"),
        ("JetIDE Pro", "loom-runtime"),
        ("AndroidWorkbench", "mobile-client"),
    ]
    app_name, proj = rng.choice(app_names)
    icon_sz = rng.choice([18, 20, 22])
    side_w = rng.randint(215, 290)
    term_h = rng.randint(145, 220)
    split_ed = w >= 2400 or rng.random() < 0.7

    search_pill = f'<div class="pill-search">{ub.icon("search").svg}<span>{_esc(proj)} · Ctrl+P</span></div>'
    title_html = _window_chrome(ub, platform, f"{app_name} - {proj}", "code_xml", center_html=search_pill)

    act_icons = ["explorer", "search", "git_branch", "debug_bug", "extensions", "database", "sparkle", "pcb_chip"]
    act_bar = (
        '<div class="ide-actbar">'
        + "".join(ub.icon_btn(c, 22, "activity_bar", "left activity bar", "ide_act", active=(i == 0)) for i, c in enumerate(act_icons))
        + '<span style="flex:1"></span>'
        + ub.icon_btn("bell", 20, "activity_bar", "left activity bar", "ide_act_b")
        + ub.icon_btn("settings", 20, "activity_bar", "left activity bar", "ide_act_b")
        + "</div>"
    )

    files = [
        ("training", "open_folder", 0), ("stage_a_data.py", "file_code", 1), ("train_executioner.py", "file_code", 1),
        ("schema.py", "file_code", 1), ("data_factory", "open_folder", 1), ("pro_ui_synth.py", "file_code", 2),
        ("archetypes.py", "file_code", 2), ("icon_bank.py", "file_code", 2), ("query_gen.py", "file_code", 2),
        ("runtime", "folder", 0), ("src", "open_folder", 1), ("main.rs", "file_code", 2),
        ("config.toml", "file_text", 1), ("Cargo.toml", "file_text", 0), ("README.md", "file_text", 0),
    ]
    sel_f = rng.choice([5, 6, 7, 8, 11])
    explorer = (
        f'<div class="pane" style="width:{side_w}px">'
        '<div class="panel-hdr"><span class="panel-hdr-title">Explorer</span><span class="spacer"></span>'
        + ub.icon_btn("new_file", 16, "explorer_header", "explorer header", "ide_eh")
        + ub.icon_btn("new_folder", 16, "explorer_header", "explorer header", "ide_eh")
        + ub.icon_btn("refresh", 16, "explorer_header", "explorer header", "ide_eh")
        + ub.icon_btn("collapse_all", 16, "explorer_header", "explorer header", "ide_eh")
        + '</div><div style="padding:3px 0;overflow:hidden">'
        + "".join(
            f'<div class="tree-row{" selected" if i==sel_f else ""}" style="padding-left:{6+d*14}px">'
            f'<span class="ti" style="display:inline-flex">{ub.icon(ic).svg}</span><span>{_esc(nm)}</span></div>'
            for i, (nm, ic, d) in enumerate(files)
        )
        + "</div></div>"
    )

    code_lines_a = [
        ("kw", "def ", "fn", "build_spatial_pack", "tx", "(samples, pack_k: int = 8) -> list:"),
        ("cm", "    \"\"\"Group nearby grounding queries inside one native crop.\"\"\"", "", "", "", ""),
        ("kw", "    if not ", "tx", "samples:", "", ""),
        ("kw", "        return ", "tx", "[]", "", ""),
        ("tx", "    buckets = ", "fn", "sorted", "tx", "(samples, key=lambda s: (s.y0, s.x0))"),
        ("tx", "    packs, cur = [], []", "", "", "", ""),
        ("kw", "    for ", "tx", "item ", "kw", "in buckets:"),
        ("tx", "        cur.append(item)", "", "", "", ""),
        ("kw", "        if ", "tx", "len(cur) >= pack_k:", "", ""),
        ("tx", "            packs.append(", "fn", "MultiQueryPack", "tx", "(cur))"),
        ("tx", "            cur = []", "", "", "", ""),
        ("kw", "    if ", "tx", "cur:", "", ""),
        ("tx", "        packs.append(", "fn", "MultiQueryPack", "tx", "(cur))"),
        ("kw", "    return ", "tx", "packs", "", ""),
        ("", "", "", "", "", ""),
        ("kw", "def ", "fn", "verify_bbox_bounds", "tx", "(box, w: int, h: int) -> bool:"),
        ("tx", "    x0, y0, x1, y1 = box", "", "", "", ""),
        ("kw", "    return ", "tx", "0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h", "", ""),
    ]

    def _code_block(tabs: list[str], act: int, grp: str, with_dbg: bool) -> str:
        t_html = '<div class="tab-strip">' + "".join(
            f'<div class="tab{" active" if i==act else ""}">'
            + ub.text_ctrl("span", t, "", "editor_tabs", "editor tab bar", f"{grp}_tabs")
            + ub.icon_btn("close", 16, "editor_tabs", "editor tab bar", f"{grp}_x", extra_cls="subtle", func_override=["close active tab" if i==act else f"close {t} tab"], annotate=(i == act))
            + "</div>"
            for i, t in enumerate(tabs)
        ) + '<span style="flex:1"></span>'
        if with_dbg:
            t_html += (
                ub.icon_btn("play", 16, "editor_toolbar", "editor top-right toolbar", "ide_ed_tb", extra_cls="success-tint", func_override=["run current file", "start execution"])
                + ub.icon_btn("debug_bug", 16, "editor_toolbar", "editor top-right toolbar", "ide_ed_tb")
                + ub.icon_btn("step_over", 16, "editor_toolbar", "editor top-right toolbar", "ide_ed_tb")
                + ub.icon_btn("step_into", 16, "editor_toolbar", "editor top-right toolbar", "ide_ed_tb")
                + ub.icon_btn("step_out", 16, "editor_toolbar", "editor top-right toolbar", "ide_ed_tb")
                + ub.icon_btn("restart_dbg", 16, "editor_toolbar", "editor top-right toolbar", "ide_ed_tb")
                + ub.icon_btn("split_h", 16, "editor_toolbar", "editor top-right toolbar", "ide_ed_tb")
                + ub.icon_btn("more_h", 16, "editor_toolbar", "editor top-right toolbar", "ide_ed_tb")
            )
        t_html += "</div>"

        lines_html = []
        kw_col = "#c678dd" if not theme.is_light else "#7c3aed"
        fn_col = "#61afef" if not theme.is_light else "#1d4ed8"
        cm_col = theme.text_dim
        for i in range(max(len(code_lines_a), 26)):
            ln = code_lines_a[i % len(code_lines_a)]
            bp = '<span class="bp-dot"></span>' if i in (4, 9) else '<span style="width:8px;display:inline-block"></span>'
            parts = []
            for j in range(0, len(ln), 2):
                kind, txt = ln[j], ln[j + 1]
                if not txt:
                    continue
                col = kw_col if kind == "kw" else (fn_col if kind == "fn" else (cm_col if kind == "cm" else theme.text))
                parts.append(f'<span style="color:{col}">{_esc(txt)}</span>')
            lines_html.append(f'<div class="code-line">{bp}<span class="ln">{i+1:2d}</span><span class="ct">{"".join(parts)}</span></div>')
        return f'<div class="ed-pane">{t_html}<div class="code-body">{"".join(lines_html)}</div></div>'

    ed1 = _code_block(["pro_ui_synth.py", "archetypes.py", "query_gen.py"], 0, "ed1", True)
    ed2 = _code_block(["stage_a_data.py", "schema.py"], 0, "ed2", False) if split_ed else ""
    editors = f'<div style="flex:1;display:flex;min-height:0;overflow:hidden">{ed1}{ed2}<canvas id="ide-mini" style="width:74px;background:var(--bg-panel-alt);border-left:1px solid var(--border-subtle);flex-shrink:0"></canvas></div>'

    term_tabs = ["Problems", "Output", "Debug Console", "Terminal"]
    terminal = (
        f'<div class="ide-term" style="height:{term_h}px">'
        '<div class="tab-strip">'
        + "".join(ub.text_ctrl("div", t, "tab active" if i==3 else "tab", "bottom_panel_tabs", "bottom panel tabs", "ide_tt") for i, t in enumerate(term_tabs))
        + '<span style="flex:1"></span>'
        + ub.icon_btn("plus", 16, "terminal_toolbar", "terminal toolbar", "ide_trm_tb")
        + ub.icon_btn("split_h", 16, "terminal_toolbar", "terminal toolbar", "ide_trm_tb")
        + ub.icon_btn("delete", 16, "terminal_toolbar", "terminal toolbar", "ide_trm_tb")
        + ub.icon_btn("chevron_up", 16, "terminal_toolbar", "terminal toolbar", "ide_trm_tb")
        + ub.icon_btn("close", 16, "terminal_toolbar", "terminal toolbar", "ide_trm_tb")
        + '</div><div class="term-body mono">'
        '<div><span style="color:var(--success)">q@flowz13</span> <span style="color:var(--accent)">~/executioner</span> $ nice -n 10 pytest training/data_factory/test_pro_ui_factory.py</div>'
        '<div>collecting ... collected 8 items</div>'
        '<div><span style="color:var(--success)">test_bbox_exact_alignment PASSED</span>  [12%]</div>'
        '<div><span style="color:var(--success)">test_tiny_icon_ratio PASSED</span>      [37%]</div>'
        '<div><span style="color:var(--success)">test_ultrawide_ratio PASSED</span>      [62%]</div>'
        '</div></div>'
    )

    statusbar = (
        '<div class="statusbar">'
        + ub.icon_btn("git_branch", 16, "status_bar", "bottom status bar", "ide_sb")
        + '<span>main*</span>'
        + ub.icon_btn("error_x", 16, "status_bar", "bottom status bar", "ide_sb", extra_cls="subtle")
        + '<span>0</span>'
        + ub.icon_btn("warning", 16, "status_bar", "bottom status bar", "ide_sb", extra_cls="warn-tint")
        + '<span>2</span>'
        + '<span class="spacer"></span>'
        + ub.icon_btn("panel_left", 16, "status_bar", "bottom status bar", "ide_sb_r")
        + ub.icon_btn("panel_bottom", 16, "status_bar", "bottom status bar", "ide_sb_r")
        + ub.icon_btn("panel_right", 16, "status_bar", "bottom status bar", "ide_sb_r")
        + '<span class="mono">Ln 14, Col 28 · Spaces: 4 · UTF-8</span>'
        + ub.icon_btn("bell", 16, "status_bar", "bottom status bar", "ide_sb_r")
        + "</div>"
    )

    popup = _maybe_popup(
        ub, rng, w, h,
        [
            ("search", "Go to Definition", "F12"),
            ("code_braces", "Format Document", "Shift+Alt+F"),
            ("pencil", "Rename Symbol", "F2"),
            ("", "---", ""),
            ("cut", "Cut", "Ctrl+X"),
            ("copy", "Copy", "Ctrl+C"),
            ("paste", "Paste", "Ctrl+V"),
        ],
    )
    extra_css = """
.ide-actbar { width:40px; background:var(--bg-chrome); border-right:1px solid var(--border); display:flex; flex-direction:column; align-items:center; padding:6px 0; gap:6px; flex-shrink:0; }
.pane { display:flex; flex-direction:column; background:var(--bg-panel); border-right:1px solid var(--border); overflow:hidden; flex-shrink:0; }
.ed-pane { flex:1; display:flex; flex-direction:column; min-width:0; border-right:1px solid var(--border); overflow:hidden; }
.code-body { flex:1; background:var(--bg-canvas); padding:6px 0; overflow:hidden; font-family:var(--font-mono); font-size:calc(11.5px * var(--fs)); line-height:1.45; }
.code-line { display:flex; align-items:center; padding:0 8px; gap:8px; white-space:pre; }
.bp-dot { width:8px; height:8px; border-radius:50%; background:#ef4444; display:inline-block; flex-shrink:0; }
.ln { width:26px; text-align:right; color:var(--text-dim); flex-shrink:0; }
.ide-term { display:flex; flex-direction:column; background:var(--bg-panel); border-top:1px solid var(--border); flex-shrink:0; }
.term-body { flex:1; background:var(--bg-input); padding:8px 10px; font-size:calc(11px * var(--fs)); line-height:1.5; color:var(--text-muted); overflow:hidden; }
.statusbar svg { width:13px; height:13px; }
"""
    canvas_js = f"""
const mc = document.getElementById('ide-mini');
mc.width = mc.clientWidth; mc.height = mc.clientHeight;
const ctx = mc.getContext('2d');
ctx.fillStyle = '{theme.bg_panel_alt}'; ctx.fillRect(0,0,mc.width,mc.height);
for (let y=6; y<mc.height-10; y+=4) {{
  const len = 14 + ((y * 37) % 44);
  ctx.fillStyle = (y%20===0) ? '{theme.accent}' : '{theme.text_dim}';
  ctx.globalAlpha = (y%20===0) ? 0.65 : 0.35;
  ctx.fillRect(8, y, Math.min(len, mc.width-14), 2);
}}
ctx.globalAlpha = 0.14; ctx.fillStyle = '{theme.accent}'; ctx.fillRect(0, 12, mc.width, 64);
"""
    center = f'<div style="flex:1;display:flex;flex-direction:column;min-width:0;overflow:hidden">{editors}{terminal}</div>'
    mid = f'<div style="flex:1;display:flex;min-height:0;overflow:hidden">{act_bar}{explorer}{center}</div>'
    body = f'<div class="app-root">{title_html}{mid}{statusbar}{popup}</div>'
    return _wrap_html(theme, fs, extra_css, body, canvas_js), app_name


# ---------------------------------------------------------------------------
# 5. Spreadsheet / BI Grid (Excel / LibreOffice Calc style)
# ---------------------------------------------------------------------------
def _build_spreadsheet(ub: _UIBuilder, rng: random.Random, theme: Theme, w: int, h: int, platform: str, fs: float) -> tuple[str, str]:
    app_names = [
        ("SheetGrid Calc", "q4_financial_model.xlsx"),
        ("OfficeCalc Pro", "telemetry_audit_2026.ods"),
        ("LedgerBI", "benchmark_results.xlsx"),
    ]
    app_name, fname = rng.choice(app_names)
    icon_sz = rng.choice([18, 20])
    n_cols = min(22, max(12, w // 118))
    n_rows = min(46, max(24, (h - 210) // 22))
    sel_r, sel_c = rng.randint(2, 8), rng.randint(1, 5)
    col_letter = chr(65 + sel_c)

    q_access = (
        '<div style="display:flex;align-items:center;gap:2px;margin-left:6px">'
        + ub.icon_btn("save", 16, "quick_access", "quick access toolbar", "ss_qa")
        + ub.icon_btn("undo", 16, "quick_access", "quick access toolbar", "ss_qa")
        + ub.icon_btn("redo", 16, "quick_access", "quick access toolbar", "ss_qa")
        + ub.icon_btn("print", 16, "quick_access", "quick access toolbar", "ss_qa")
        + "</div>"
    )
    tabs = ["Home", "Insert", "Page Layout", "Formulas", "Data", "Review", "View", "Charts"]
    rtabs = '<div class="tab-strip">' + "".join(
        ub.text_ctrl("div", t, "tab active" if i == 0 else "tab", "ribbon_tabs", "ribbon tab bar", "ss_rt")
        for i, t in enumerate(tabs)
    ) + "</div>"

    ribbon_groups = [
        ("Clipboard", ["paste", "cut", "copy", "brush"]),
        ("Font", ["bold", "italic", "underline", "strikethrough", "borders", "paint_bucket", "highlighter"]),
        ("Alignment", ["align_left", "align_center", "align_right", "wrap_text", "merge_cells"]),
        ("Number", ["currency", "percent", "decimals_inc", "sigma_fn"]),
        ("Data", ["sort_asc", "sort_desc", "filter", "autosum", "table_icon", "freeze_pane"]),
        ("Charts", ["chart_bar", "chart_line", "chart_pie", "bar_chart_2"]),
        ("Review", ["search", "bookmark", "lock", "share"]),
    ]
    r_html = '<div class="ss-ribbon">'
    for gname, icons in ribbon_groups:
        r_html += '<div class="ss-rgrp"><div class="ss-rgrp-icons">'
        for cid in icons:
            r_html += ub.icon_btn(cid, icon_sz, "ribbon_toolbar", f"{gname} ribbon group", f"ss_rg_{gname}", active=(cid == "bold" and rng.random() < 0.4))
        r_html += f'</div><div class="ss-rgrp-lbl">{_esc(gname)}</div></div>'
    r_html += "</div>"

    fbar = (
        '<div class="ss-fbar">'
        f'<div class="ss-namebox mono">{col_letter}{sel_r}</div>'
        + ub.icon_btn("error_x", 16, "formula_bar", "formula bar", "ss_fb", extra_cls="subtle")
        + ub.icon_btn("check", 16, "formula_bar", "formula bar", "ss_fb", extra_cls="success-tint")
        + ub.icon_btn("sigma_fn", 16, "formula_bar", "formula bar", "ss_fb")
        + f'<div class="ss-formula mono">=SUM({col_letter}2:{col_letter}{sel_r+6}) * 1.0825</div>'
        + "</div>"
    )

    headers = ["Metric", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "YTD", "YoY%", "Target", "Var", "Status", "Owner", "Notes", "Q1", "Q2"]
    row_labels = ["Revenue", "COGS", "Gross Profit", "R&D", "S&M", "G&A", "EBITDA", "CapEx", "FCF", "Headcount", "ARPU", "Churn%", "Latency p50", "Latency p99", "Throughput", "Hit Rate"]
    grid_rows = []
    hdr_cells = '<div class="ss-rh"></div>' + "".join(
        f'<div class="ss-ch">{chr(65+c)}</div>' for c in range(n_cols)
    )
    grid_rows.append(f'<div class="ss-row">{hdr_cells}</div>')
    for r in range(1, n_rows + 1):
        cells = [f'<div class="ss-rh">{r}</div>']
        for c in range(n_cols):
            if r == 1:
                val = headers[c % len(headers)]
                cls = "ss-cell hdr"
            elif c == 0:
                val = row_labels[(r - 2) % len(row_labels)]
                cls = "ss-cell"
            else:
                val = f"{rng.uniform(12.4, 985.2):.2f}" if (r % 4 != 0) else f"{rng.uniform(-4.5, 28.9):+.1f}%"
                cls = "ss-cell num"
            if r == sel_r and c == sel_c:
                cls += " sel"
            cells.append(f'<div class="{cls}">{_esc(val)}</div>')
        grid_rows.append(f'<div class="ss-row">{"".join(cells)}</div>')

    chart_box = (
        '<div class="ss-chart-card">'
        '<div class="panel-hdr"><span>Quarterly Revenue & Margin</span><span class="spacer"></span>'
        + ub.icon_btn("filter", 16, "chart_toolbar", "chart toolbar", "ss_ct")
        + ub.icon_btn("more_v", 16, "chart_toolbar", "chart toolbar", "ss_ct")
        + '</div><canvas id="ss-chart" style="width:100%;height:190px;display:block"></canvas></div>'
    )

    grid_wrap = f'<div class="ss-grid-wrap">{"".join(grid_rows)}{chart_box}</div>'
    sheet_tabs = ["Summary", "Revenue_Model", "Benchmarks", "Telemetry_Raw", "Charts"]
    sheetbar = (
        '<div class="statusbar" style="gap:4px">'
        + ub.icon_btn("arrow_left", 16, "sheet_bar", "sheet tabs bar", "ss_sh_nav")
        + ub.icon_btn("arrow_right", 16, "sheet_bar", "sheet tabs bar", "ss_sh_nav")
        + "".join(
            ub.text_ctrl("div", s, "tab active" if i == 0 else "tab", "sheet_tabs", "sheet tabs bar", "ss_sheets", style="height:20px;font-size:10px")
            for i, s in enumerate(sheet_tabs)
        )
        + ub.icon_btn("plus", 16, "sheet_bar", "sheet tabs bar", "ss_sh_add", func_override=["add new sheet", "insert worksheet"])
        + '<span class="spacer"></span>'
        + '<span class="mono">SUM: 14,829.40 · AVG: 423.70</span>'
        + ub.icon_btn("zoom_out", 16, "status_bar", "bottom right zoom controls", "ss_zoom")
        + '<span class="mono">100%</span>'
        + ub.icon_btn("zoom_in", 16, "status_bar", "bottom right zoom controls", "ss_zoom")
        + "</div>"
    )
    popup = _maybe_popup(
        ub, rng, w, h,
        [
            ("cut", "Cut Cells", "Ctrl+X"),
            ("copy", "Copy Values", "Ctrl+C"),
            ("paste", "Paste Special", "Ctrl+Shift+V"),
            ("", "---", ""),
            ("sort_asc", "Sort A to Z", ""),
            ("filter", "Filter by Selection", ""),
            ("autosum", "Insert Formula", "="),
        ],
    )
    extra_css = f"""
.ss-ribbon {{ display:flex; align-items:stretch; background:var(--bg-panel); border-bottom:1px solid var(--border); padding:3px 6px; gap:8px; height:52px; flex-shrink:0; overflow:hidden; }}
.ss-rgrp {{ display:flex; flex-direction:column; justify-content:space-between; border-right:1px solid var(--border-subtle); padding-right:8px; }}
.ss-rgrp-icons {{ display:flex; align-items:center; gap:2px; flex:1; }}
.ss-rgrp-lbl {{ font-size:9px; color:var(--text-dim); text-align:center; }}
.ss-fbar {{ display:flex; align-items:center; gap:4px; height:26px; padding:0 6px; background:var(--bg-panel-alt); border-bottom:1px solid var(--border); flex-shrink:0; }}
.ss-namebox {{ width:64px; height:19px; display:flex; align-items:center; justify-content:center; background:var(--bg-input); border:1px solid var(--border); font-size:10.5px; }}
.ss-formula {{ flex:1; height:19px; display:flex; align-items:center; padding:0 8px; background:var(--bg-input); border:1px solid var(--border); font-size:10.5px; }}
.ss-grid-wrap {{ position:relative; flex:1; overflow:hidden; background:var(--bg-panel); }}
.ss-row {{ display:flex; height:22px; }}
.ss-rh {{ width:36px; flex-shrink:0; background:var(--bg-panel-alt); border-right:1px solid var(--border); border-bottom:1px solid var(--border-subtle); display:flex; align-items:center; justify-content:center; font-size:10px; color:var(--text-muted); }}
.ss-ch {{ flex:1; min-width:80px; background:var(--bg-panel-alt); border-right:1px solid var(--border); border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:center; font-size:10px; font-weight:600; color:var(--text-muted); }}
.ss-cell {{ flex:1; min-width:80px; border-right:1px solid var(--border-subtle); border-bottom:1px solid var(--border-subtle); display:flex; align-items:center; padding:0 5px; font-size:10.5px; white-space:nowrap; overflow:hidden; }}
.ss-cell.hdr {{ font-weight:700; background:var(--accent-soft); }}
.ss-cell.num {{ justify-content:flex-end; font-family:var(--font-mono); font-size:10px; }}
.ss-cell.sel {{ outline:2px solid var(--accent); outline-offset:-1px; background:var(--accent-soft); }}
.ss-chart-card {{ position:absolute; right:26px; bottom:26px; width:{min(460, max(320, w//5))}px; background:var(--bg-panel); border:1px solid var(--border); border-radius:4px; box-shadow:0 6px 20px rgba(0,0,0,0.22); overflow:hidden; }}
"""
    canvas_js = f"""
const c = document.getElementById('ss-chart'); c.width = c.clientWidth; c.height = c.clientHeight;
const ctx = c.getContext('2d');
ctx.fillStyle = '{theme.bg_panel}'; ctx.fillRect(0,0,c.width,c.height);
const pad = 28, gw = c.width-pad*2, gh = c.height-pad*2;
for (let i=0; i<=4; i++) {{
  const y = pad + (gh*i)/4;
  ctx.strokeStyle = '{theme.grid_line}'; ctx.beginPath(); ctx.moveTo(pad,y); ctx.lineTo(c.width-pad,y); ctx.stroke();
}}
const vals = [42,58,51,69,76,84,79,92,88,95,86,104];
const bw = gw / vals.length * 0.6;
vals.forEach((v,i)=>{{
  const x = pad + (gw/vals.length)*i + 4;
  const bh = (v/115)*gh;
  ctx.fillStyle = '{theme.accent}';
  ctx.fillRect(x, pad+gh-bh, bw, bh);
}});
ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 2; ctx.beginPath();
vals.forEach((v,i)=>{{
  const x = pad + (gw/vals.length)*i + 4 + bw/2;
  const y = pad + gh - ((v*0.72+12)/115)*gh;
  if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
}});
ctx.stroke();
"""
    body = f'<div class="app-root">{_window_chrome(ub, platform, f"{app_name} - {fname}", "table_icon", left_extra=q_access)}{rtabs}{r_html}{fbar}{grid_wrap}{sheetbar}{popup}</div>'
    return _wrap_html(theme, fs, extra_css, body, canvas_js), app_name


# ---------------------------------------------------------------------------
# 6. Vector / Raster / PCB EDA Tool (Inkscape / GIMP / KiCad style)
# ---------------------------------------------------------------------------
def _build_eda_vector(ub: _UIBuilder, rng: random.Random, theme: Theme, w: int, h: int, platform: str, fs: float) -> tuple[str, str]:
    is_pcb = rng.random() < 0.50
    app_names = (
        [("KiBoard PCB", "flight_controller_rev3.kicad_pcb"), ("TraceEDA Pro", "sensor_hat_4layer.pcb")]
        if is_pcb
        else [("VectorFlow", "logo_brand_kit.svg"), ("InkForge Studio", "ui_icons_pack.svg"), ("RasterLab", "poster_composite.xcf")]
    )
    app_name, fname = rng.choice(app_names)
    icon_sz = rng.choice([18, 20, 22])
    right_w = rng.randint(235, 310)
    seed = rng.randint(1, 99999)

    menu_items = ["File", "Edit", "View", "Layer", "Object" if not is_pcb else "Place", "Path" if not is_pcb else "Route", "Inspect", "Tools", "Help"]
    menubar = '<div class="menubar">' + "".join(
        ub.text_ctrl("span", m, "menu-item", "menu_bar", "top menu bar", "eda_menu") for m in menu_items
    ) + "</div>"

    top_tb_icons = (
        ["new_file", "open_folder", "save", "export", "|", "undo", "redo", "|", "pcb_chip", "pcb_trace", "pcb_via", "pcb_drc", "|", "grid", "magnet", "ruler", "zoom_in", "zoom_out", "zoom_fit", "|", "settings"]
        if is_pcb
        else ["new_file", "open_folder", "save", "export", "|", "undo", "redo", "|", "group_objs", "ungroup_objs", "boolean_union", "align_center_h", "align_center_v", "mirror", "flip_v", "|", "grid", "magnet", "ruler", "zoom_in", "zoom_out", "zoom_fit", "|", "settings"]
    )
    topbar = '<div class="toolbar">' + "".join(
        '<span class="tb-sep"></span>' if c == "|" else ub.icon_btn(c, icon_sz, "top_toolbar", "top tool options bar", "eda_top_tb", active=(c in ("magnet", "pcb_trace")))
        for c in top_tb_icons
    ) + "</div>"

    left_tools = (
        ["select_cursor", "pcb_chip", "pcb_trace", "pcb_via", "target", "rect_shape", "circle_shape", "polygon", "ruler", "text_tool", "delete", "zoom_in", "hand_pan", "layers", "pcb_drc", "zap", "anchor", "mirror"]
        if is_pcb
        else ["select_cursor", "spline", "pen_bezier", "brush", "pencil", "eraser", "eyedropper", "paint_bucket", "gradient", "crop", "wand", "lasso", "rect_shape", "circle_shape", "polygon", "text_tool", "zoom_in", "hand_pan"]
    )
    ltools = '<div class="eda-ltools">' + "".join(
        ub.icon_btn(c, icon_sz, "left_tool_palette", "left vertical tool palette", "eda_ltools", active=(i == 2))
        for i, c in enumerate(left_tools)
    ) + "</div>"

    layer_names = (
        [("F.Cu", "#ef4444"), ("B.Cu", "#22c55e"), ("In1.GND", "#eab308"), ("In2.PWR", "#f97316"), ("F.SilkS", "#e2e8f0"), ("B.SilkS", "#94a3b8"), ("F.Mask", "#a855f7"), ("Edge.Cuts", "#fde047"), ("Dwgs.User", "#64748b")]
        if is_pcb
        else [("Foreground", "#3b82f6"), ("Highlights", "#f59e0b"), ("Vector Logo", "#10b981"), ("Typography", "#e2e8f0"), ("Shadow Pass", "#64748b"), ("Background", "#8b5cf6")]
    )
    layer_rows = []
    for i, (lnm, lcol) in enumerate(layer_names):
        vis = ub.icon_btn("eye_on" if i < 6 else "eye_off", 16, "layers_panel", "layers panel", "", row_context=f"layer {lnm}", annotate=(i in (0, 2, 4)))
        lck = ub.icon_btn("lock" if i == 5 else "unlock", 16, "layers_panel", "layers panel", "", extra_cls="subtle", row_context=f"layer {lnm}", annotate=(i == 5))
        layer_rows.append(
            f'<div class="tree-row{" selected" if i==0 else ""}">'
            f'<span style="width:10px;height:10px;background:{lcol};border-radius:2px;flex-shrink:0"></span>'
            f'<span>{_esc(lnm)}</span><span class="spacer"></span>{vis}{lck}</div>'
        )
    right_panel = (
        f'<div class="pane" style="width:{right_w}px">'
        '<div class="panel-hdr"><span class="panel-hdr-title">' + ("Appearance / Layers" if is_pcb else "Layers & Stroke") + '</span><span class="spacer"></span>'
        + ub.icon_btn("plus", 16, "layers_header", "layers panel header", "eda_lh")
        + ub.icon_btn("layers", 16, "layers_header", "layers panel header", "eda_lh")
        + ub.icon_btn("delete", 16, "layers_header", "layers panel header", "eda_lh")
        + '</div><div style="padding:3px 0">' + "".join(layer_rows) + '</div>'
        '<div class="panel-hdr" style="border-top:1px solid var(--border)"><span class="panel-hdr-title">' + ("Nets / Track Width" if is_pcb else "Swatches / Opacity") + '</span></div>'
        '<div style="padding:6px 8px">'
        '<div class="swatch-grid">'
        + "".join(f'<span class="swatch" style="background:{c}"></span>' for c in ["#ef4444","#f97316","#f59e0b","#84cc16","#22c55e","#14b8a6","#0ea5e9","#3b82f6","#6366f1","#8b5cf6","#d946ef","#f43f5e","#ffffff","#94a3b8","#334155","#000000"])
        + '</div><div class="prop-row" style="padding:6px 0"><span class="prop-label">' + ("Track (mm)" if is_pcb else "Opacity") + '</span><div class="slider-track"><div class="slider-fill" style="width:72%"></div><div class="slider-thumb" style="left:72%"></div></div></div>'
        + "</div></div>"
    )

    swatches_bar = (
        '<div class="eda-swbar">'
        + "".join(f'<span style="width:14px;height:14px;background:{c};border-radius:2px;display:inline-block;flex-shrink:0"></span>' for c in ["#000","#334","#647","#94a","#cbd","#fff","#ef4444","#f97316","#eab308","#22c55e","#14b8a6","#06b6d4","#3b82f6","#6366f1","#a855f7","#ec4899"])
        + '<span style="flex:1"></span>'
        + ub.icon_btn("grid", 16, "status_bar", "bottom status bar", "eda_sb", active=True)
        + ub.icon_btn("magnet", 16, "status_bar", "bottom status bar", "eda_sb", active=True)
        + ub.icon_btn("ruler", 16, "status_bar", "bottom status bar", "eda_sb")
        + f'<span class="mono" style="margin-left:8px">X: {rng.uniform(10,180):.2f} mm  Y: {rng.uniform(10,120):.2f} mm  Zoom: {rng.choice([100,125,150,200])}%</span>'
        + "</div>"
    )

    popup = _maybe_popup(
        ub, rng, w, h,
        [
            ("pcb_trace" if is_pcb else "pen_bezier", "Route Single Track" if is_pcb else "Stroke to Path", "X"),
            ("pcb_via" if is_pcb else "group_objs", "Place Through Via" if is_pcb else "Group Selection", "V" if is_pcb else "Ctrl+G"),
            ("pcb_drc" if is_pcb else "boolean_union", "Run DRC Check" if is_pcb else "Union Paths", "Ctrl+Shift+U"),
            ("", "---", ""),
            ("mirror", "Flip Horizontal", "H"),
            ("delete", "Delete Selected", "Del"),
        ],
    )
    extra_css = """
.pane { display:flex; flex-direction:column; background:var(--bg-panel); border-left:1px solid var(--border); overflow:hidden; flex-shrink:0; }
.eda-ltools { width:52px; background:var(--bg-panel); border-right:1px solid var(--border); display:grid; grid-template-columns:1fr 1fr; align-content:start; justify-items:center; gap:3px; padding:6px 3px; flex-shrink:0; }
.swatch-grid { display:grid; grid-template-columns:repeat(8, 1fr); gap:4px; }
.swatch { height:16px; border-radius:2px; border:1px solid var(--border); display:block; }
.eda-swbar { display:flex; align-items:center; gap:3px; height:24px; padding:0 8px; background:var(--bg-chrome); border-top:1px solid var(--border); font-size:10px; color:var(--text-muted); flex-shrink:0; }
"""
    canvas_js = f"""
const c = document.getElementById('eda-canvas');
c.width = c.clientWidth; c.height = c.clientHeight;
const ctx = c.getContext('2d'); const cw = c.width, ch = c.height;
const isPcb = {'true' if is_pcb else 'false'};
let s = {seed}; function rand(){{s=(s*16807)%2147483647;return (s-1)/2147483646;}}
if (isPcb) {{
  ctx.fillStyle = '#0c1112'; ctx.fillRect(0,0,cw,ch);
  for (let x=20; x<cw; x+=24) {{ for (let y=20; y<ch; y+=24) {{ ctx.fillStyle='rgba(148,163,184,0.2)'; ctx.fillRect(x,y,1.5,1.5); }} }}
  // Board outline + mounting holes
  const bx=cw*0.10, by=ch*0.10, bw=cw*0.80, bh=ch*0.80;
  ctx.strokeStyle='#fde047'; ctx.lineWidth=2; ctx.strokeRect(bx,by,bw,bh);
  ctx.strokeStyle='rgba(239,68,68,0.18)'; ctx.setLineDash([6,4]); ctx.strokeRect(bx+10,by+10,bw-20,bh-20); ctx.setLineDash([]);
  [[bx+28,by+28],[bx+bw-28,by+28],[bx+28,by+bh-28],[bx+bw-28,by+bh-28]].forEach(([mx,my])=>{{
    ctx.fillStyle='#eab308'; ctx.beginPath(); ctx.arc(mx,my,12,0,Math.PI*2); ctx.fill();
    ctx.fillStyle='#0c1112'; ctx.beginPath(); ctx.arc(mx,my,6.5,0,Math.PI*2); ctx.fill();
  }});
  // Main IC footprint
  const ix=cw*0.42, iy=ch*0.34, isz=Math.min(bw,bh)*0.30;
  ctx.strokeStyle='#e2e8f0'; ctx.lineWidth=1.5; ctx.strokeRect(ix,iy,isz,isz);
  ctx.fillStyle='#e2e8f0'; ctx.font='bold 12px monospace'; ctx.textAlign='center'; ctx.fillText('STM32H743', ix+isz/2, iy+isz/2);
  ctx.fillStyle='#94a3b8'; ctx.font='10px monospace'; ctx.fillText('U1 LQFP-100', ix+isz/2, iy+isz/2+15);
  for (let p=0; p<10; p++) {{
    const py = iy + 14 + p*(isz-28)/9;
    ctx.fillStyle='#d97706'; ctx.fillRect(ix-14, py-3, 12, 6); ctx.fillRect(ix+isz+2, py-3, 12, 6);
    // Copper traces
    ctx.strokeStyle = p%2===0 ? '#ef4444' : '#22c55e'; ctx.lineWidth=2.5;
    ctx.beginPath(); ctx.moveTo(ix-14, py); ctx.lineTo(ix-52-p*14, py); ctx.lineTo(ix-92-p*14, py + (p%2===0?-45:45)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(ix+isz+14, py); ctx.lineTo(ix+isz+54+p*12, py); ctx.lineTo(ix+isz+90+p*12, py + (p%2===0?38:-38)); ctx.stroke();
    // Vias
    ctx.fillStyle='#eab308'; ctx.beginPath(); ctx.arc(ix-92-p*14, py+(p%2===0?-45:45), 4, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle='#0c1112'; ctx.beginPath(); ctx.arc(ix-92-p*14, py+(p%2===0?-45:45), 1.8, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle='#eab308'; ctx.beginPath(); ctx.arc(ix+isz+90+p*12, py+(p%2===0?38:-38), 4, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle='#0c1112'; ctx.beginPath(); ctx.arc(ix+isz+90+p*12, py+(p%2===0?38:-38), 1.8, 0, Math.PI*2); ctx.fill();
  }}
  // Auxiliary packages & decoupling caps
  const aux = [[bx+bw*0.14,by+bh*0.18,90,64,'U2 IMU'],[bx+bw*0.72,by+bh*0.18,86,58,'U3 LDO_3V3'],[bx+bw*0.16,by+bh*0.66,110,56,'J1 USB-C'],[bx+bw*0.68,by+bh*0.66,104,60,'J2 SPI_HDR']];
  aux.forEach(([ax,ay,aw,ah,lbl])=>{{
    ctx.strokeStyle='#cbd5e1'; ctx.lineWidth=1.2; ctx.strokeRect(ax,ay,aw,ah);
    ctx.fillStyle='#cbd5e1'; ctx.font='10px monospace'; ctx.textAlign='center'; ctx.fillText(lbl, ax+aw/2, ay+ah/2+3);
    for (let k=0;k<5;k++) {{
      const px = ax + 10 + k*(aw-20)/4;
      ctx.fillStyle='#d97706'; ctx.fillRect(px-3, ay-7, 6, 6); ctx.fillRect(px-3, ay+ah+1, 6, 6);
    }}
  }});
  for (let cidx=0; cidx<18; cidx++) {{
    const cxp = bx + 80 + rand()*(bw-160), cyp = by + 70 + rand()*(bh-140);
    if (cxp>ix-30 && cxp<ix+isz+30 && cyp>iy-30 && cyp<iy+isz+30) continue;
    ctx.fillStyle='#94a3b8'; ctx.fillRect(cxp, cyp, 12, 7);
    ctx.fillStyle='#d97706'; ctx.fillRect(cxp-2, cyp, 4, 7); ctx.fillRect(cxp+10, cyp, 4, 7);
  }}
  // Silkscreen title
  ctx.fillStyle='#e2e8f0'; ctx.font='bold 11px monospace'; ctx.textAlign='left';
  ctx.fillText('REV 3.2  ·  4-LAYER FR4  ·  1.6mm  ·  DRC OK', bx+56, by+bh-20);
}} else {{
  ctx.fillStyle = '{theme.bg_canvas}'; ctx.fillRect(0,0,cw,ch);
  const px=cw*0.16, py=ch*0.12, pw=cw*0.68, ph=ch*0.76;
  ctx.fillStyle='#ffffff'; ctx.fillRect(px,py,pw,ph);
  ctx.strokeStyle='#94a3b8'; ctx.strokeRect(px,py,pw,ph);
  // Crisp vector artwork + bezier handles
  const cx=px+pw*0.5, cy=py+ph*0.5, r=Math.min(pw,ph)*0.26;
  ctx.fillStyle='{theme.accent}'; ctx.globalAlpha=0.85;
  ctx.beginPath(); ctx.arc(cx-r*0.4, cy, r*0.75, 0, Math.PI*2); ctx.fill();
  ctx.fillStyle='#f59e0b'; ctx.globalAlpha=0.82;
  ctx.beginPath(); ctx.moveTo(cx+r*0.1, cy-r*0.8); ctx.lineTo(cx+r*1.0, cy+r*0.65); ctx.lineTo(cx-r*0.2, cy+r*0.65); ctx.closePath(); ctx.fill();
  ctx.globalAlpha=1;
  // Selection box & handles
  ctx.strokeStyle='#2563eb'; ctx.setLineDash([4,3]); ctx.lineWidth=1.5;
  ctx.strokeRect(cx-r*1.2, cy-r*0.9, r*2.3, r*1.8); ctx.setLineDash([]);
  [[cx-r*1.2,cy-r*0.9],[cx+r*1.1,cy-r*0.9],[cx-r*1.2,cy+r*0.9],[cx+r*1.1,cy+r*0.9]].forEach(([hx,hy])=>{{
    ctx.fillStyle='#fff'; ctx.strokeStyle='#2563eb'; ctx.fillRect(hx-4,hy-4,8,8); ctx.strokeRect(hx-4,hy-4,8,8);
  }});
}}
// Top & left rulers
ctx.fillStyle='{theme.bg_panel_alt}'; ctx.fillRect(0,0,cw,18); ctx.fillRect(0,0,18,ch);
ctx.strokeStyle='{theme.border}'; ctx.beginPath(); ctx.moveTo(0,18); ctx.lineTo(cw,18); ctx.moveTo(18,0); ctx.lineTo(18,ch); ctx.stroke();
ctx.fillStyle='{theme.text_dim}'; ctx.font='8px monospace';
for (let x=40; x<cw; x+=60) {{ ctx.fillText(String(x-20), x, 11); }}
"""
    mid = (
        f'<div style="flex:1;display:flex;min-height:0;overflow:hidden">{ltools}'
        '<canvas id="eda-canvas" style="flex:1;height:100%;display:block;min-width:0"></canvas>'
        f'{right_panel}</div>'
    )
    body = f'<div class="app-root">{_window_chrome(ub, platform, f"{app_name} - {fname}", "pcb_chip" if is_pcb else "pen_bezier")}{menubar}{topbar}{mid}{swatches_bar}{popup}</div>'
    return _wrap_html(theme, fs, extra_css, body, canvas_js), app_name


def render_archetype_html(
    archetype: str,
    bank: IconBank,
    rng: random.Random,
    theme: Theme,
    width: int,
    height: int,
    platform: str,
    font_scale: float,
) -> tuple[str, str]:
    lib_pref = rng.choices(["lucide", "codicon", "bootstrap", None], weights=[0.42, 0.24, 0.14, 0.20], k=1)[0]
    if archetype == "ide":
        lib_pref = rng.choices(["codicon", "lucide", None], weights=[0.65, 0.25, 0.10], k=1)[0]
    ub = _UIBuilder(bank, rng, lib_pref=lib_pref)
    if archetype == "cad":
        return _build_cad(ub, rng, theme, width, height, platform, font_scale)
    if archetype == "daw":
        return _build_daw(ub, rng, theme, width, height, platform, font_scale)
    if archetype == "nle":
        return _build_nle(ub, rng, theme, width, height, platform, font_scale)
    if archetype == "ide":
        return _build_ide(ub, rng, theme, width, height, platform, font_scale)
    if archetype == "spreadsheet":
        return _build_spreadsheet(ub, rng, theme, width, height, platform, font_scale)
    if archetype == "eda_vector":
        return _build_eda_vector(ub, rng, theme, width, height, platform, font_scale)
    raise ValueError(f"Unknown archetype: {archetype}")
