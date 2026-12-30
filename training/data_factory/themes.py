"""Theme palettes, font stacks, resolution specs, and window chrome builders."""

from __future__ import annotations

import random
from dataclasses import dataclass

# Resolution distribution matching ScreenSpot-Pro (88% >1080p, 15% 32:9 ultrawide).
RESOLUTION_SPECS: list[tuple[int, int, float]] = [
    (2560, 1440, 0.35),  # QHD (dominant in ScreenSpot-Pro: 32.5%)
    (3840, 2160, 0.20),  # 4K UHD (17.1%)
    (2560, 1600, 0.18),  # 16:10 WQXGA
    (1920, 1080, 0.12),  # 1080p FHD
    (3840, 1080, 0.10),  # 32:9 ultrawide (11.4%)
    (5120, 1440, 0.05),  # 32:9 DQHD (3.9%)
]

ARCHETYPES: tuple[str, ...] = (
    "cad",
    "daw",
    "nle",
    "ide",
    "spreadsheet",
    "eda_vector",
)

# Window chrome distribution biased toward Windows & macOS matching ScreenSpot-Pro
PLATFORM_WEIGHTS: list[tuple[str, float]] = [
    ("windows", 0.55),
    ("macos", 0.35),
    ("linux", 0.10),
]

ACCENTS: dict[str, tuple[str, str]] = {
    "blue": ("#3b82f6", "#2563eb"),
    "sky": ("#0ea5e9", "#0284c7"),
    "orange": ("#f59e0b", "#d97706"),
    "blender_orange": ("#e87d0d", "#c96806"),
    "emerald": ("#10b981", "#059669"),
    "violet": ("#8b5cf6", "#7c3aed"),
    "rose": ("#f43f5e", "#e11d48"),
    "teal": ("#14b8a6", "#0d9488"),
    "green_excel": ("#217346", "#185c37"),
    "amber": ("#f59e0b", "#b45309"),
}

FONT_STACKS: tuple[str, ...] = (
    "'DejaVu Sans', 'Liberation Sans', 'Noto Sans', Arial, sans-serif",
    "'Liberation Sans', 'Noto Sans', 'Helvetica Neue', Arial, sans-serif",
    "'Noto Sans', 'Ubuntu', 'DejaVu Sans', system-ui, sans-serif",
    "'Cantarell', 'DejaVu Sans', system-ui, sans-serif",
)

MONO_STACKS: tuple[str, ...] = (
    "'DejaVu Sans Mono', 'Liberation Mono', 'Noto Sans Mono', monospace",
    "'Liberation Mono', 'DejaVu Sans Mono', monospace",
)


@dataclass(frozen=True)
class Theme:
    name: str
    family: str  # "dark" | "light" | "slate" | "high_contrast"
    bg_app: str
    bg_chrome: str
    bg_panel: str
    bg_panel_alt: str
    bg_input: str
    bg_hover: str
    bg_active: str
    bg_canvas: str
    bg_menu: str
    border: str
    border_subtle: str
    text: str
    text_muted: str
    text_dim: str
    icon: str
    icon_muted: str
    accent: str
    accent_dark: str
    accent_soft: str
    danger: str
    success: str
    warning: str
    grid_line: str
    grid_major: str
    font_sans: str
    font_mono: str
    is_light: bool


_BASE_THEMES: list[dict[str, str | bool]] = [
    {
        "name": "dark_obsidian",
        "family": "dark",
        "bg_app": "#16181c",
        "bg_chrome": "#1d2026",
        "bg_panel": "#21252b",
        "bg_panel_alt": "#1a1d23",
        "bg_input": "#121417",
        "bg_hover": "#2c313c",
        "bg_active": "#343b49",
        "bg_canvas": "#111317",
        "bg_menu": "#262b33",
        "border": "#363c48",
        "border_subtle": "#2a2f38",
        "text": "#e4e7ec",
        "text_muted": "#a2aab8",
        "text_dim": "#6e7787",
        "icon": "#d0d6e0",
        "icon_muted": "#8c96a6",
        "grid_line": "#252932",
        "grid_major": "#313744",
        "is_light": False,
    },
    {
        "name": "dark_blender",
        "family": "dark",
        "bg_app": "#1d1d1d",
        "bg_chrome": "#232323",
        "bg_panel": "#2c2c2c",
        "bg_panel_alt": "#262626",
        "bg_input": "#181818",
        "bg_hover": "#3a3a3a",
        "bg_active": "#474747",
        "bg_canvas": "#383838",
        "bg_menu": "#252525",
        "border": "#424242",
        "border_subtle": "#333333",
        "text": "#e6e6e6",
        "text_muted": "#b0b0b0",
        "text_dim": "#7d7d7d",
        "icon": "#dcdcdc",
        "icon_muted": "#999999",
        "grid_line": "#444444",
        "grid_major": "#525252",
        "is_light": False,
    },
    {
        "name": "dark_resolve",
        "family": "dark",
        "bg_app": "#141416",
        "bg_chrome": "#1b1b1f",
        "bg_panel": "#222227",
        "bg_panel_alt": "#18181c",
        "bg_input": "#111114",
        "bg_hover": "#2f2f37",
        "bg_active": "#3a3a45",
        "bg_canvas": "#0d0d10",
        "bg_menu": "#25252b",
        "border": "#35353f",
        "border_subtle": "#272730",
        "text": "#dadce2",
        "text_muted": "#979ba8",
        "text_dim": "#656975",
        "icon": "#c8cbd4",
        "icon_muted": "#838896",
        "grid_line": "#25252c",
        "grid_major": "#32323c",
        "is_light": False,
    },
    {
        "name": "slate_nord",
        "family": "slate",
        "bg_app": "#242933",
        "bg_chrome": "#29303d",
        "bg_panel": "#2e3440",
        "bg_panel_alt": "#272d38",
        "bg_input": "#1e232c",
        "bg_hover": "#3b4252",
        "bg_active": "#434c5e",
        "bg_canvas": "#1d222a",
        "bg_menu": "#333a47",
        "border": "#465063",
        "border_subtle": "#394152",
        "text": "#eceff4",
        "text_muted": "#aeb6c5",
        "text_dim": "#7c8598",
        "icon": "#d8dee9",
        "icon_muted": "#9aa4b8",
        "grid_line": "#2f3644",
        "grid_major": "#3f4859",
        "is_light": False,
    },
    {
        "name": "slate_steel",
        "family": "slate",
        "bg_app": "#32363c",
        "bg_chrome": "#383c43",
        "bg_panel": "#3f444c",
        "bg_panel_alt": "#363a41",
        "bg_input": "#2a2d32",
        "bg_hover": "#4b515a",
        "bg_active": "#565d68",
        "bg_canvas": "#2b2f35",
        "bg_menu": "#3a3f46",
        "border": "#575d66",
        "border_subtle": "#474c54",
        "text": "#eef0f3",
        "text_muted": "#c2c7cf",
        "text_dim": "#9096a0",
        "icon": "#e1e4e8",
        "icon_muted": "#b0b6bf",
        "grid_line": "#3d424a",
        "grid_major": "#4f5560",
        "is_light": False,
    },
    {
        "name": "light_office",
        "family": "light",
        "bg_app": "#e6e8ec",
        "bg_chrome": "#f3f4f6",
        "bg_panel": "#ffffff",
        "bg_panel_alt": "#f7f8fa",
        "bg_input": "#ffffff",
        "bg_hover": "#e5e9f0",
        "bg_active": "#d4dceb",
        "bg_canvas": "#f1f3f6",
        "bg_menu": "#ffffff",
        "border": "#c5cad3",
        "border_subtle": "#dfe3ea",
        "text": "#1f242d",
        "text_muted": "#525b6a",
        "text_dim": "#7c8594",
        "icon": "#2b3340",
        "icon_muted": "#5f6878",
        "grid_line": "#e1e5eb",
        "grid_major": "#c9cfd9",
        "is_light": True,
    },
    {
        "name": "light_classic_cad",
        "family": "light",
        "bg_app": "#d9dce1",
        "bg_chrome": "#e7e9ed",
        "bg_panel": "#f0f2f5",
        "bg_panel_alt": "#e3e6eb",
        "bg_input": "#fcfcfd",
        "bg_hover": "#d7dde6",
        "bg_active": "#c2cde0",
        "bg_canvas": "#f7f9fc",
        "bg_menu": "#f5f6f8",
        "border": "#adb4c0",
        "border_subtle": "#cdd2db",
        "text": "#181c22",
        "text_muted": "#495261",
        "text_dim": "#6e7787",
        "icon": "#222730",
        "icon_muted": "#555f70",
        "grid_line": "#dce2eb",
        "grid_major": "#b9c4d4",
        "is_light": True,
    },
    {
        "name": "high_contrast_dark",
        "family": "high_contrast",
        "bg_app": "#000000",
        "bg_chrome": "#0a0a0d",
        "bg_panel": "#101014",
        "bg_panel_alt": "#060608",
        "bg_input": "#000000",
        "bg_hover": "#222230",
        "bg_active": "#2e3650",
        "bg_canvas": "#000000",
        "bg_menu": "#0e0e14",
        "border": "#6f7790",
        "border_subtle": "#3f4558",
        "text": "#ffffff",
        "text_muted": "#d8deec",
        "text_dim": "#a8b2c8",
        "icon": "#ffffff",
        "icon_muted": "#d0d8ea",
        "grid_line": "#222634",
        "grid_major": "#3d445c",
        "is_light": False,
    },
]


def sample_resolution(rng: random.Random) -> tuple[int, int]:
    r = rng.random()
    acc = 0.0
    for w, h, p in RESOLUTION_SPECS:
        acc += p
        if r <= acc:
            return w, h
    return RESOLUTION_SPECS[0][0], RESOLUTION_SPECS[0][1]


def sample_platform(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for plat, p in PLATFORM_WEIGHTS:
        acc += p
        if r <= acc:
            return plat
    return "windows"


def sample_theme(rng: random.Random, archetype: str) -> Theme:
    # Realistic archetype theme priors with full diversity (light/dark/slate/high_contrast)
    if archetype == "spreadsheet":
        weights = [0.12, 0.04, 0.04, 0.08, 0.06, 0.44, 0.16, 0.06]
    elif archetype == "cad":
        weights = [0.18, 0.24, 0.08, 0.12, 0.16, 0.06, 0.12, 0.04]
    elif archetype == "nle":
        weights = [0.28, 0.14, 0.34, 0.08, 0.06, 0.03, 0.02, 0.05]
    elif archetype == "daw":
        weights = [0.22, 0.16, 0.14, 0.14, 0.20, 0.04, 0.05, 0.05]
    elif archetype == "eda_vector":
        weights = [0.18, 0.12, 0.08, 0.12, 0.16, 0.14, 0.14, 0.06]
    else:  # ide
        weights = [0.30, 0.08, 0.12, 0.16, 0.06, 0.16, 0.06, 0.06]

    base = rng.choices(_BASE_THEMES, weights=weights, k=1)[0]
    accent_pool = {
        "cad": ["blender_orange", "blue", "sky", "teal"],
        "daw": ["amber", "orange", "emerald", "sky", "rose"],
        "nle": ["blue", "sky", "violet", "amber"],
        "ide": ["blue", "sky", "violet", "teal", "emerald"],
        "spreadsheet": ["green_excel", "emerald", "blue", "teal"],
        "eda_vector": ["blue", "teal", "rose", "violet", "orange"],
    }[archetype]
    accent_name = rng.choice(accent_pool)
    accent, accent_dark = ACCENTS[accent_name]
    is_light = bool(base["is_light"])
    accent_soft = f"{accent}28" if not is_light else f"{accent}22"

    return Theme(
        name=f"{base['name']}_{accent_name}",
        family=str(base["family"]),
        bg_app=str(base["bg_app"]),
        bg_chrome=str(base["bg_chrome"]),
        bg_panel=str(base["bg_panel"]),
        bg_panel_alt=str(base["bg_panel_alt"]),
        bg_input=str(base["bg_input"]),
        bg_hover=str(base["bg_hover"]),
        bg_active=str(base["bg_active"]),
        bg_canvas=str(base["bg_canvas"]),
        bg_menu=str(base["bg_menu"]),
        border=str(base["border"]),
        border_subtle=str(base["border_subtle"]),
        text=str(base["text"]),
        text_muted=str(base["text_muted"]),
        text_dim=str(base["text_dim"]),
        icon=str(base["icon"]),
        icon_muted=str(base["icon_muted"]),
        accent=accent,
        accent_dark=accent_dark,
        accent_soft=accent_soft,
        danger="#ef4444" if not is_light else "#dc2626",
        success="#22c55e" if not is_light else "#16a34a",
        warning="#f59e0b" if not is_light else "#d97706",
        grid_line=str(base["grid_line"]),
        grid_major=str(base["grid_major"]),
        font_sans=rng.choice(FONT_STACKS),
        font_mono=rng.choice(MONO_STACKS),
        is_light=is_light,
    )


def theme_css_vars(theme: Theme, font_scale: float = 1.0) -> str:
    return f"""
:root {{
  --bg-app: {theme.bg_app};
  --bg-chrome: {theme.bg_chrome};
  --bg-panel: {theme.bg_panel};
  --bg-panel-alt: {theme.bg_panel_alt};
  --bg-input: {theme.bg_input};
  --bg-hover: {theme.bg_hover};
  --bg-active: {theme.bg_active};
  --bg-canvas: {theme.bg_canvas};
  --bg-menu: {theme.bg_menu};
  --border: {theme.border};
  --border-subtle: {theme.border_subtle};
  --text: {theme.text};
  --text-muted: {theme.text_muted};
  --text-dim: {theme.text_dim};
  --icon: {theme.icon};
  --icon-muted: {theme.icon_muted};
  --accent: {theme.accent};
  --accent-dark: {theme.accent_dark};
  --accent-soft: {theme.accent_soft};
  --danger: {theme.danger};
  --success: {theme.success};
  --warning: {theme.warning};
  --grid-line: {theme.grid_line};
  --grid-major: {theme.grid_major};
  --font-sans: {theme.font_sans};
  --font-mono: {theme.font_mono};
  --fs: {font_scale:.3f};
}}
"""


def base_css() -> str:
    return """
* {
  box-sizing: border-box;
  margin: 0;
  padding: 0;
  user-select: none;
}
html, body {
  width: 100%;
  height: 100%;
  overflow: hidden;
  background: var(--bg-app);
  color: var(--text);
  font-family: var(--font-sans);
  font-size: calc(11.5px * var(--fs));
  line-height: 1.25;
  -webkit-font-smoothing: antialiased;
}
.app-root {
  display: flex;
  flex-direction: column;
  width: 100vw;
  height: 100vh;
  overflow: hidden;
  background: var(--bg-app);
}
.titlebar {
  display: flex;
  align-items: center;
  height: 28px;
  min-height: 28px;
  padding: 0 8px;
  background: var(--bg-chrome);
  border-bottom: 1px solid var(--border-subtle);
  gap: 8px;
  white-space: nowrap;
}
.titlebar .app-title {
  font-size: calc(11px * var(--fs));
  color: var(--text-muted);
  overflow: hidden;
  text-overflow: ellipsis;
}
.titlebar .spacer { flex: 1; }
.menubar {
  display: flex;
  align-items: center;
  height: 22px;
  min-height: 22px;
  padding: 0 6px;
  background: var(--bg-chrome);
  border-bottom: 1px solid var(--border);
  gap: 2px;
}
.menu-item {
  padding: 2px 7px;
  border-radius: 3px;
  font-size: calc(11px * var(--fs));
  color: var(--text);
  cursor: default;
}
.menu-item:hover, .menu-item.open {
  background: var(--bg-hover);
}
.win-btns {
  display: flex;
  align-items: center;
  height: 100%;
  gap: 0;
  margin-right: -8px;
}
.win-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 28px;
  color: var(--icon-muted);
}
.win-btn.close-win:hover { background: #c42b1c; color: #fff; }
.mac-lights {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 0 4px;
}
.mac-dot {
  width: 11px;
  height: 11px;
  border-radius: 50%;
  display: inline-block;
}
.icon-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  border: 1px solid transparent;
  border-radius: 3px;
  background: transparent;
  color: var(--icon);
  padding: 0;
  cursor: default;
}
.icon-btn svg {
  display: block;
  width: 72%;
  height: 72%;
}
.icon-btn.sz-16 { width: 16px; height: 16px; }
.icon-btn.sz-18 { width: 18px; height: 18px; }
.icon-btn.sz-20 { width: 20px; height: 20px; }
.icon-btn.sz-22 { width: 22px; height: 22px; }
.icon-btn.sz-24 { width: 24px; height: 24px; }
.icon-btn.active {
  background: var(--accent-soft);
  border-color: var(--accent);
  color: var(--accent);
}
.icon-btn.subtle {
  color: var(--icon-muted);
}
.icon-btn.bordered {
  background: var(--bg-input);
  border-color: var(--border-subtle);
}
.icon-btn.danger-tint { color: var(--danger); }
.icon-btn.success-tint { color: var(--success); }
.icon-btn.warn-tint { color: var(--warning); }
.tb-sep {
  width: 1px;
  height: 16px;
  background: var(--border);
  margin: 0 4px;
  flex-shrink: 0;
}
.tb-hsep {
  height: 1px;
  width: 16px;
  background: var(--border);
  margin: 3px 0;
  flex-shrink: 0;
}
.toolbar {
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 2px 6px;
  background: var(--bg-panel);
  border-bottom: 1px solid var(--border);
  min-height: 28px;
  overflow: hidden;
  flex-wrap: nowrap;
}
.statusbar {
  display: flex;
  align-items: center;
  height: 22px;
  min-height: 22px;
  padding: 0 8px;
  background: var(--bg-chrome);
  border-top: 1px solid var(--border);
  gap: 10px;
  font-size: calc(10.5px * var(--fs));
  color: var(--text-muted);
  white-space: nowrap;
  overflow: hidden;
}
.statusbar .spacer { flex: 1; }
.sb-group {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}
.panel-hdr {
  display: flex;
  align-items: center;
  height: 24px;
  min-height: 24px;
  padding: 0 6px;
  background: var(--bg-panel-alt);
  border-bottom: 1px solid var(--border-subtle);
  font-size: calc(10.5px * var(--fs));
  font-weight: 600;
  letter-spacing: 0.02em;
  color: var(--text-muted);
  gap: 4px;
}
.panel-hdr .spacer { flex: 1; }
.panel-hdr-title { text-transform: uppercase; font-size: calc(10px * var(--fs)); }
.tab-strip {
  display: flex;
  align-items: stretch;
  height: 26px;
  min-height: 26px;
  background: var(--bg-panel-alt);
  border-bottom: 1px solid var(--border);
  overflow: hidden;
}
.tab {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 0 8px;
  border-right: 1px solid var(--border-subtle);
  color: var(--text-muted);
  font-size: calc(11px * var(--fs));
  white-space: nowrap;
  background: var(--bg-panel-alt);
}
.tab.active {
  background: var(--bg-panel);
  color: var(--text);
  border-top: 2px solid var(--accent);
}
.tab svg { width: 13px; height: 13px; flex-shrink: 0; }
.tree-row {
  display: flex;
  align-items: center;
  height: 20px;
  padding: 0 6px;
  gap: 4px;
  color: var(--text);
  font-size: calc(11px * var(--fs));
  white-space: nowrap;
  overflow: hidden;
}
.tree-row.selected {
  background: var(--accent-soft);
  color: var(--text);
}
.tree-row .spacer { flex: 1; }
.tree-row svg.ti { width: 13px; height: 13px; flex-shrink: 0; color: var(--icon-muted); }
.prop-row {
  display: flex;
  align-items: center;
  height: 22px;
  padding: 0 8px;
  gap: 6px;
  font-size: calc(10.5px * var(--fs));
}
.prop-label {
  width: 78px;
  flex-shrink: 0;
  color: var(--text-muted);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.prop-val {
  flex: 1;
  height: 17px;
  padding: 0 5px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: 2px;
  color: var(--text);
  font-family: var(--font-mono);
  font-size: calc(10px * var(--fs));
}
.slider-track {
  position: relative;
  height: 4px;
  border-radius: 2px;
  background: var(--border);
  flex: 1;
}
.slider-fill {
  position: absolute;
  left: 0; top: 0; bottom: 0;
  border-radius: 2px;
  background: var(--accent);
}
.slider-thumb {
  position: absolute;
  top: -4px;
  width: 10px;
  height: 12px;
  border-radius: 2px;
  background: var(--text);
  border: 1px solid var(--border);
  transform: translateX(-50%);
}
.popup-menu {
  position: fixed;
  z-index: 900;
  min-width: 185px;
  background: var(--bg-menu);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 4px 0;
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
}
.popup-item {
  display: flex;
  align-items: center;
  height: 22px;
  padding: 0 10px;
  gap: 8px;
  font-size: calc(11px * var(--fs));
  color: var(--text);
  white-space: nowrap;
}
.popup-item.hl {
  background: var(--accent);
  color: #ffffff;
}
.popup-item svg { width: 13px; height: 13px; flex-shrink: 0; }
.popup-item .sc { margin-left: auto; color: var(--text-dim); font-size: calc(10px * var(--fs)); padding-left: 16px; }
.popup-item.hl .sc { color: rgba(255,255,255,0.85); }
.popup-sep { height: 1px; background: var(--border-subtle); margin: 3px 6px; }
.pill-search {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 20px;
  padding: 0 8px;
  background: var(--bg-input);
  border: 1px solid var(--border-subtle);
  border-radius: 4px;
  color: var(--text-dim);
  font-size: calc(10.5px * var(--fs));
  min-width: 220px;
}
.pill-search svg { width: 12px; height: 12px; flex-shrink: 0; }
.badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 15px;
  padding: 0 4px;
  border-radius: 3px;
  background: var(--bg-active);
  color: var(--text);
  font-size: calc(9.5px * var(--fs));
  font-family: var(--font-mono);
}
.badge.accent { background: var(--accent); color: #fff; }
.mono { font-family: var(--font-mono); }
"""
