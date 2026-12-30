"""Open-source SVG icon loader and semantic concept bank (Lucide/Codicons/Bootstrap)."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

FACTORY_DIR = Path(__file__).resolve().parent
NPM_MODULES = FACTORY_DIR / "assets" / "npm_icons" / "node_modules"

LIB_DIRS: dict[str, Path] = {
    "lucide": NPM_MODULES / "lucide-static" / "icons",
    "codicon": NPM_MODULES / "@vscode" / "codicons" / "src" / "icons",
    "bootstrap": NPM_MODULES / "bootstrap-icons" / "icons",
}

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SIZE_ATTR_RE = re.compile(r'\s+(?:width|height|class)="[^"]*"')
_STROKE_W_RE = re.compile(r'stroke-width="[^"]*"')


@dataclass(frozen=True)
class IconConcept:
    concept_id: str
    candidates: tuple[tuple[str, str], ...]  # (lib, icon_stem)
    func_phrases: tuple[str, ...]
    visual_tags: tuple[str, ...]


@dataclass(frozen=True)
class ResolvedIcon:
    concept_id: str
    lib: str
    icon_name: str
    svg: str
    func_phrases: tuple[str, ...]
    visual_tags: tuple[str, ...]


# Verified across lucide-static, @vscode/codicons, and bootstrap-icons;
# unavailable candidates are filtered out at load time automatically.
_CONCEPT_DEFS: list[tuple[str, list[tuple[str, str]], list[str], list[str]]] = [
    # --- File & Common ---
    ("new_file", [("lucide", "file-plus"), ("codicon", "new-file"), ("bootstrap", "file-earmark-plus")],
     ["create new file", "new document", "add a new file"], ["file with plus icon", "blank page plus icon"]),
    ("open_folder", [("lucide", "folder-open"), ("codicon", "folder-opened"), ("bootstrap", "folder2-open")],
     ["open folder", "open project directory", "browse files"], ["open folder icon", "folder button"]),
    ("new_folder", [("lucide", "folder-plus"), ("codicon", "new-folder"), ("bootstrap", "folder-plus")],
     ["create new folder", "new directory"], ["folder with plus icon", "add folder button"]),
    ("save", [("lucide", "save"), ("codicon", "save"), ("bootstrap", "floppy")],
     ["save current file", "save document", "save project"], ["floppy disk icon", "save icon"]),
    ("save_all", [("lucide", "save-all"), ("codicon", "save-all")],
     ["save all open files", "save workspace"], ["double floppy icon", "save all icon"]),
    ("export", [("lucide", "download"), ("lucide", "file-output"), ("codicon", "export"), ("bootstrap", "box-arrow-up-right")],
     ["export file", "download output", "export current asset"], ["export arrow icon", "download icon"]),
    ("import", [("lucide", "upload"), ("lucide", "file-input"), ("bootstrap", "box-arrow-in-down")],
     ["import asset", "upload file", "load external file"], ["import arrow icon", "upload icon"]),
    ("print", [("lucide", "printer"), ("bootstrap", "printer")],
     ["print document", "open print dialog"], ["printer icon"]),
    ("undo", [("lucide", "undo-2"), ("codicon", "discard"), ("bootstrap", "arrow-counterclockwise")],
     ["undo last action", "revert change"], ["undo curved arrow icon", "left curved arrow button"]),
    ("redo", [("lucide", "redo-2"), ("codicon", "redo"), ("bootstrap", "arrow-clockwise")],
     ["redo last action", "reapply change"], ["redo curved arrow icon", "right curved arrow button"]),
    ("cut", [("lucide", "scissors"), ("bootstrap", "scissors")],
     ["cut selection", "split clip", "razor tool"], ["scissors icon", "cutting blade icon"]),
    ("copy", [("lucide", "copy"), ("codicon", "copy"), ("bootstrap", "copy")],
     ["copy selection", "duplicate item"], ["overlapping squares icon", "copy icon"]),
    ("paste", [("lucide", "clipboard-paste"), ("bootstrap", "clipboard")],
     ["paste from clipboard", "insert copied item"], ["clipboard icon", "paste icon"]),
    ("delete", [("lucide", "trash-2"), ("codicon", "trash"), ("bootstrap", "trash3")],
     ["delete selected item", "remove entry", "move to trash"], ["trash can icon", "bin icon"]),
    ("search", [("lucide", "search"), ("codicon", "search"), ("bootstrap", "search")],
     ["search workspace", "find in file", "open search"], ["magnifying glass icon", "search lens icon"]),
    ("filter", [("lucide", "filter"), ("codicon", "filter"), ("bootstrap", "funnel")],
     ["filter list", "toggle column filter"], ["funnel icon", "filter button"]),
    ("settings", [("lucide", "settings"), ("codicon", "settings-gear"), ("bootstrap", "gear")],
     ["open settings", "preferences", "configure options"], ["gear icon", "cogwheel button"]),
    ("sliders", [("lucide", "sliders-horizontal"), ("codicon", "settings"), ("bootstrap", "sliders")],
     ["adjust parameters", "open mixer controls", "open tuning sliders"], ["horizontal sliders icon", "tuning bars icon"]),
    ("refresh", [("lucide", "refresh-cw"), ("codicon", "refresh"), ("bootstrap", "arrow-repeat")],
     ["refresh view", "reload data", "sync workspace"], ["circular arrows icon", "reload icon"]),
    ("more_h", [("lucide", "ellipsis"), ("codicon", "ellipsis"), ("bootstrap", "three-dots")],
     ["more actions", "open overflow menu"], ["three dots icon", "ellipsis menu button"]),
    ("more_v", [("lucide", "ellipsis-vertical"), ("codicon", "kebab-vertical"), ("bootstrap", "three-dots-vertical")],
     ["more options", "open context menu"], ["vertical three dots icon", "kebab menu icon"]),
    ("close", [("lucide", "x"), ("codicon", "close"), ("bootstrap", "x-lg")],
     ["close active tab", "dismiss panel", "close view"], ["X close button", "cross close icon"]),
    ("plus", [("lucide", "plus"), ("codicon", "add"), ("bootstrap", "plus-lg")],
     ["add new item", "create entry", "insert new"], ["plus icon", "add button"]),
    ("minus", [("lucide", "minus"), ("codicon", "remove"), ("bootstrap", "dash-lg")],
     ["decrease value", "collapse item", "remove one"], ["minus icon", "dash button"]),
    ("minimize", [("codicon", "chrome-minimize"), ("lucide", "minus")],
     ["minimize window"], ["window minimize line button"]),
    ("maximize", [("codicon", "chrome-maximize"), ("lucide", "square"), ("bootstrap", "square")],
     ["maximize window", "restore window"], ["window maximize square button"]),
    ("win_close", [("codicon", "chrome-close"), ("lucide", "x")],
     ["close window"], ["window close X button"]),
    ("collapse_all", [("lucide", "chevrons-up"), ("codicon", "collapse-all"), ("bootstrap", "arrows-collapse")],
     ["collapse all tree nodes", "fold all"], ["collapse all icon"]),
    ("expand_all", [("lucide", "chevrons-down"), ("codicon", "expand-all"), ("bootstrap", "arrows-expand")],
     ["expand all items", "unfold all"], ["expand all icon"]),
    ("pin", [("lucide", "pin"), ("codicon", "pin"), ("bootstrap", "pin-angle")],
     ["pin tab", "pin panel in place"], ["pushpin icon", "thumbtack icon"]),
    ("lock", [("lucide", "lock"), ("codicon", "lock"), ("bootstrap", "lock")],
     ["lock layer", "toggle read-only lock"], ["padlock icon", "lock button"]),
    ("unlock", [("lucide", "lock-open"), ("codicon", "unlock"), ("bootstrap", "unlock")],
     ["unlock layer", "allow editing"], ["open padlock icon", "unlock button"]),
    ("eye_on", [("lucide", "eye"), ("codicon", "eye"), ("bootstrap", "eye")],
     ["toggle layer visibility", "hide or show object"], ["eye icon", "visibility toggle icon"]),
    ("eye_off", [("lucide", "eye-off"), ("codicon", "eye-closed"), ("bootstrap", "eye-slash")],
     ["show hidden layer", "enable visibility"], ["slashed eye icon", "hidden eye toggle"]),
    ("link", [("lucide", "link-2"), ("codicon", "link"), ("bootstrap", "link-45deg")],
     ["link selection", "toggle linked selection"], ["chain link icon"]),
    ("unlink", [("lucide", "unlink-2"), ("bootstrap", "x-diamond")],
     ["unlink audio and video", "break link"], ["broken chain link icon"]),
    ("magnet", [("lucide", "magnet"), ("bootstrap", "magnet")],
     ["toggle snap to grid", "enable snapping", "toggle magnetic snap"], ["magnet icon", "horseshoe magnet button"]),
    ("grid", [("lucide", "grid-3x3"), ("lucide", "layout-grid"), ("bootstrap", "grid-3x3")],
     ["toggle grid overlay", "show snap grid"], ["grid squares icon", "matrix grid button"]),
    ("ruler", [("lucide", "ruler"), ("bootstrap", "rulers")],
     ["toggle rulers", "measure distance tool"], ["ruler icon", "measure icon"]),
    ("zoom_in", [("lucide", "zoom-in"), ("codicon", "zoom-in"), ("bootstrap", "zoom-in")],
     ["zoom in", "magnify canvas"], ["magnifying glass plus icon", "zoom in lens"]),
    ("zoom_out", [("lucide", "zoom-out"), ("codicon", "zoom-out"), ("bootstrap", "zoom-out")],
     ["zoom out", "shrink view"], ["magnifying glass minus icon", "zoom out lens"]),
    ("zoom_fit", [("lucide", "maximize-2"), ("lucide", "scan"), ("codicon", "screen-full"), ("bootstrap", "arrows-fullscreen")],
     ["zoom to fit", "fit canvas to window", "frame selection"], ["expand corners icon", "zoom to fit icon"]),
    ("help", [("lucide", "circle-help"), ("lucide", "help-circle"), ("codicon", "question"), ("bootstrap", "question-circle")],
     ["open help documentation", "show shortcuts"], ["question mark circle icon"]),
    ("info", [("lucide", "info"), ("codicon", "info"), ("bootstrap", "info-circle")],
     ["show element info", "inspect details"], ["info circle icon"]),
    ("bell", [("lucide", "bell"), ("codicon", "bell"), ("bootstrap", "bell")],
     ["open notifications", "show alerts"], ["bell icon", "notification bell"]),
    ("home", [("lucide", "home"), ("codicon", "home"), ("bootstrap", "house")],
     ["go to home view", "reset home camera"], ["house icon", "home button"]),
    ("bookmark", [("lucide", "bookmark"), ("codicon", "bookmark"), ("bootstrap", "bookmark")],
     ["bookmark item", "add marker bookmark"], ["bookmark ribbon icon"]),
    ("star", [("lucide", "star"), ("codicon", "star-empty"), ("bootstrap", "star")],
     ["favorite item", "star asset"], ["star icon"]),
    ("target", [("lucide", "crosshair"), ("bootstrap", "crosshair")],
     ["center cursor", "focus target", "aim pivot"], ["crosshair target icon"]),
    ("hand_pan", [("lucide", "hand"), ("bootstrap", "hand-index-thumb")],
     ["pan viewport", "hand tool"], ["hand icon", "grab pan tool"]),
    # --- CAD / 3D ---
    ("select_cursor", [("lucide", "mouse-pointer-2"), ("lucide", "mouse-pointer"), ("bootstrap", "cursor")],
     ["select tool", "pick object mode"], ["pointer arrow icon", "cursor select icon"]),
    ("move_gizmo", [("lucide", "move"), ("bootstrap", "arrows-move")],
     ["move tool", "translate selected object"], ["four-way arrows icon", "move crosshair icon"]),
    ("rotate_gizmo", [("lucide", "rotate-cw"), ("lucide", "refresh-ccw"), ("bootstrap", "arrow-clockwise")],
     ["rotate tool", "spin selected geometry"], ["circular rotate arrow icon"]),
    ("scale_gizmo", [("lucide", "scaling"), ("lucide", "expand"), ("bootstrap", "aspect-ratio")],
     ["scale tool", "resize object"], ["scale box arrow icon"]),
    ("box_3d", [("lucide", "box"), ("bootstrap", "box")],
     ["add cube primitive", "solid shaded mode", "3D mesh view"], ["3D cube icon", "isometric box icon"]),
    ("wireframe", [("lucide", "codesandbox"), ("lucide", "boxes"), ("bootstrap", "bounding-box")],
     ["wireframe shading mode", "bounding box view"], ["wireframe cube icon", "outline box icon"]),
    ("extrude", [("lucide", "arrow-up-from-line"), ("lucide", "layers-2"), ("bootstrap", "layers")],
     ["extrude selected face", "boss extrude"], ["upward extrude arrow icon"]),
    ("mirror", [("lucide", "flip-horizontal-2"), ("lucide", "flip-horizontal"), ("bootstrap", "symmetry-vertical")],
     ["mirror geometry", "flip horizontally"], ["symmetry mirror icon", "flip horizontal icon"]),
    ("flip_v", [("lucide", "flip-vertical-2"), ("lucide", "flip-vertical"), ("bootstrap", "symmetry-horizontal")],
     ["flip vertically", "mirror along X axis"], ["vertical mirror icon"]),
    ("camera", [("lucide", "camera"), ("bootstrap", "camera")],
     ["switch to camera view", "render frame"], ["camera icon"]),
    ("sun_light", [("lucide", "sun"), ("bootstrap", "sun")],
     ["toggle scene lighting", "add sun lamp"], ["sun icon", "lighting button"]),
    ("wrench", [("lucide", "wrench"), ("codicon", "wrench"), ("bootstrap", "wrench")],
     ["open modifiers", "tools inspector"], ["wrench icon", "spanner icon"]),
    ("compass", [("lucide", "compass"), ("codicon", "compass"), ("bootstrap", "compass")],
     ["toggle viewport gizmo", "orbit navigation"], ["compass icon"]),
    ("anchor", [("lucide", "anchor"), ("bootstrap", "pin-map")],
     ["constrain point", "toggle pivot anchor"], ["anchor icon"]),
    ("cube_slice", [("lucide", "slice"), ("lucide", "scissors")],
     ["section cut", "bisect mesh"], ["slice blade icon"]),
    ("axis_x", [("lucide", "axis-3d"), ("bootstrap", "diagram-3")],
     ["toggle transform orientation", "show local axes"], ["3D axes icon"]),
    ("magnet_vert", [("lucide", "target"), ("bootstrap", "bullseye")],
     ["snap to vertex", "concentric constraint"], ["bullseye snap icon"]),
    ("polygon", [("lucide", "pentagon"), ("lucide", "hexagon"), ("bootstrap", "hexagon")],
     ["draw polygon sketch", "edit mesh faces"], ["hexagon shape icon"]),
    ("circle_shape", [("lucide", "circle"), ("bootstrap", "circle")],
     ["draw circle", "ellipse tool"], ["circle outline icon"]),
    ("rect_shape", [("lucide", "square"), ("bootstrap", "square")],
     ["draw rectangle", "box select tool"], ["rectangle outline icon"]),
    ("triangle_mesh", [("lucide", "triangle"), ("bootstrap", "triangle")],
     ["triangulate mesh", "warning diagnostics"], ["triangle icon"]),
    # --- DAW / Audio / NLE ---
    ("play", [("lucide", "play"), ("codicon", "play"), ("bootstrap", "play-fill")],
     ["play timeline", "start playback"], ["play triangle icon"]),
    ("pause", [("lucide", "pause"), ("codicon", "debug-pause"), ("bootstrap", "pause-fill")],
     ["pause playback", "hold transport"], ["pause bars icon"]),
    ("stop", [("lucide", "square"), ("codicon", "debug-stop"), ("bootstrap", "stop-fill")],
     ["stop playback", "halt transport"], ["stop square icon"]),
    ("record", [("lucide", "circle-dot"), ("codicon", "circle-filled"), ("bootstrap", "record-circle")],
     ["arm recording", "start audio record", "record take"], ["red record circle icon", "record dot button"]),
    ("skip_back", [("lucide", "skip-back"), ("bootstrap", "skip-start-fill")],
     ["jump to start", "previous marker"], ["skip back icon"]),
    ("skip_fwd", [("lucide", "skip-forward"), ("bootstrap", "skip-end-fill")],
     ["jump to end", "next marker"], ["skip forward icon"]),
    ("rewind", [("lucide", "rewind"), ("bootstrap", "rewind-fill")],
     ["step back", "rewind timeline"], ["double left arrow icon", "rewind icon"]),
    ("fast_fwd", [("lucide", "fast-forward"), ("bootstrap", "fast-forward-fill")],
     ["fast forward", "shuttle forward"], ["double right arrow icon", "fast forward icon"]),
    ("loop", [("lucide", "repeat"), ("bootstrap", "repeat")],
     ["toggle loop playback", "enable cycle range"], ["loop arrows icon", "repeat icon"]),
    ("metronome", [("lucide", "timer"), ("lucide", "clock"), ("bootstrap", "stopwatch")],
     ["toggle metronome", "set tempo click"], ["stopwatch icon", "metronome timer icon"]),
    ("volume_on", [("lucide", "volume-2"), ("bootstrap", "volume-up")],
     ["mute audio output", "toggle speaker sound"], ["speaker icon", "volume button"]),
    ("volume_off", [("lucide", "volume-x"), ("bootstrap", "volume-mute")],
     ["unmute track", "mute channel"], ["muted speaker icon", "speaker X icon"]),
    ("headphones", [("lucide", "headphones"), ("bootstrap", "headphones")],
     ["solo track", "enable cue monitor"], ["headphones icon", "solo monitor icon"]),
    ("mic", [("lucide", "mic"), ("bootstrap", "mic")],
     ["arm microphone input", "record voiceover"], ["microphone icon"]),
    ("waveform", [("lucide", "audio-waveform"), ("lucide", "activity"), ("bootstrap", "soundwave")],
     ["show audio waveform", "open oscilloscope"], ["waveform zig-zag icon"]),
    ("film", [("lucide", "film"), ("bootstrap", "film")],
     ["open media pool", "toggle video track"], ["film strip icon"]),
    ("clapper", [("lucide", "clapperboard"), ("bootstrap", "camera-reels")],
     ["open edit workspace", "scene slate"], ["clapperboard icon"]),
    ("palette", [("lucide", "palette"), ("bootstrap", "palette")],
     ["open color grading", "show swatches panel"], ["color palette icon"]),
    ("keyframe", [("lucide", "diamond"), ("bootstrap", "diamond")],
     ["add keyframe", "toggle animation diamond"], ["diamond keyframe icon"]),
    ("subtitles", [("lucide", "captions"), ("bootstrap", "badge-cc")],
     ["toggle captions", "open subtitle track"], ["captions icon", "CC icon"]),
    # --- IDE / Dev ---
    ("explorer", [("codicon", "files"), ("lucide", "files"), ("bootstrap", "files")],
     ["open file explorer", "show project tree"], ["stacked files icon"]),
    ("git_branch", [("codicon", "source-control"), ("lucide", "git-branch"), ("bootstrap", "diagram-2")],
     ["open source control", "switch git branch"], ["git branch icon"]),
    ("debug_bug", [("codicon", "debug-alt"), ("lucide", "bug"), ("bootstrap", "bug")],
     ["open run and debug", "start debugger"], ["bug icon", "debug insect icon"]),
    ("extensions", [("codicon", "extensions"), ("lucide", "blocks"), ("bootstrap", "grid")],
     ["open extensions panel", "manage plugins"], ["four blocks icon", "extensions grid icon"]),
    ("terminal", [("codicon", "terminal"), ("lucide", "terminal"), ("bootstrap", "terminal")],
     ["toggle integrated terminal", "open shell panel"], ["terminal prompt icon"]),
    ("split_h", [("codicon", "split-horizontal"), ("lucide", "columns-2"), ("bootstrap", "layout-split")],
     ["split editor right", "dual pane horizontal"], ["split window icon"]),
    ("split_v", [("codicon", "split-vertical"), ("lucide", "rows-2")],
     ["split editor down", "stack panes vertically"], ["horizontal split pane icon"]),
    ("step_over", [("codicon", "debug-step-over"), ("lucide", "corner-right-down")],
     ["step over next line", "debugger step over"], ["curved step over arrow icon"]),
    ("step_into", [("codicon", "debug-step-into"), ("lucide", "arrow-down-to-line")],
     ["step into function", "debugger step into"], ["down arrow into dot icon"]),
    ("step_out", [("codicon", "debug-step-out"), ("lucide", "arrow-up-from-dot")],
     ["step out of function", "debugger step out"], ["up arrow out icon"]),
    ("restart_dbg", [("codicon", "debug-restart"), ("lucide", "rotate-ccw")],
     ["restart debug session", "rerun build"], ["restart arrow icon"]),
    ("warning", [("codicon", "warning"), ("lucide", "triangle-alert"), ("bootstrap", "exclamation-triangle")],
     ["show warnings", "jump to problems"], ["warning triangle icon"]),
    ("error_x", [("codicon", "error"), ("lucide", "circle-x"), ("bootstrap", "x-circle")],
     ["show build errors", "open error list"], ["error circle X icon"]),
    ("check", [("codicon", "check"), ("lucide", "check"), ("bootstrap", "check-lg")],
     ["apply changes", "confirm edit"], ["checkmark icon"]),
    ("code_braces", [("codicon", "symbol-method"), ("lucide", "braces"), ("bootstrap", "braces")],
     ["open code outline", "format document"], ["curly braces icon"]),
    ("database", [("codicon", "database"), ("lucide", "database"), ("bootstrap", "database")],
     ["open database explorer", "connect data source"], ["database cylinder icon"]),
    ("history", [("codicon", "history"), ("lucide", "history"), ("bootstrap", "clock-history")],
     ["show timeline history", "open recent changes"], ["clock history icon"]),
    ("sparkle", [("codicon", "sparkle"), ("lucide", "sparkles"), ("bootstrap", "stars")],
     ["open quick assist", "smart suggestions"], ["sparkles icon"]),
    ("wrap_text", [("codicon", "word-wrap"), ("lucide", "wrap-text")],
     ["toggle word wrap", "wrap long lines"], ["wrap arrow icon"]),
    # --- Spreadsheet ---
    ("bold", [("lucide", "bold"), ("codicon", "bold"), ("bootstrap", "type-bold")],
     ["toggle bold text", "make cell bold"], ["bold B icon"]),
    ("italic", [("lucide", "italic"), ("codicon", "italic"), ("bootstrap", "type-italic")],
     ["toggle italic text", "italicize cell"], ["italic I icon"]),
    ("underline", [("lucide", "underline"), ("bootstrap", "type-underline")],
     ["underline text", "toggle underline"], ["underlined U icon"]),
    ("strikethrough", [("lucide", "strikethrough"), ("bootstrap", "type-strikethrough")],
     ["strikethrough text"], ["crossed-out S icon"]),
    ("align_left", [("lucide", "align-left"), ("bootstrap", "text-left")],
     ["align text left", "left justify"], ["left alignment lines icon"]),
    ("align_center", [("lucide", "align-center"), ("bootstrap", "text-center")],
     ["center align text", "center cell"], ["center alignment lines icon"]),
    ("align_right", [("lucide", "align-right"), ("bootstrap", "text-right")],
     ["align text right", "right justify"], ["right alignment lines icon"]),
    ("merge_cells", [("lucide", "table-cells-merge"), ("lucide", "combine"), ("bootstrap", "arrows-collapse-vertical")],
     ["merge selected cells", "merge and center"], ["merge cells icon"]),
    ("sort_asc", [("lucide", "arrow-up-a-z"), ("lucide", "arrow-down-up"), ("bootstrap", "sort-alpha-down")],
     ["sort ascending", "order A to Z"], ["sort arrows icon"]),
    ("sort_desc", [("lucide", "arrow-down-z-a"), ("bootstrap", "sort-alpha-up")],
     ["sort descending", "order Z to A"], ["descending sort icon"]),
    ("autosum", [("lucide", "sigma"), ("bootstrap", "currency-exchange")],
     ["insert autosum formula", "sum selected range"], ["sigma sum icon"]),
    ("percent", [("lucide", "percent"), ("bootstrap", "percent")],
     ["format as percentage", "percent style"], ["percent symbol icon"]),
    ("currency", [("lucide", "dollar-sign"), ("bootstrap", "currency-dollar")],
     ["format as currency", "accounting number format"], ["dollar sign icon"]),
    ("chart_bar", [("lucide", "bar-chart-3"), ("lucide", "chart-column"), ("bootstrap", "bar-chart")],
     ["insert bar chart", "create column chart"], ["bar chart icon"]),
    ("chart_line", [("lucide", "line-chart"), ("lucide", "chart-line"), ("bootstrap", "graph-up")],
     ["insert line chart", "trend plot"], ["line graph icon"]),
    ("chart_pie", [("lucide", "pie-chart"), ("lucide", "chart-pie"), ("bootstrap", "pie-chart")],
     ["insert pie chart"], ["pie chart icon"]),
    ("table_icon", [("lucide", "table"), ("codicon", "table"), ("bootstrap", "table")],
     ["format as table", "insert data table"], ["table grid icon"]),
    ("freeze_pane", [("lucide", "snowflake"), ("bootstrap", "snow")],
     ["freeze top row", "freeze panes"], ["snowflake freeze icon"]),
    ("paint_bucket", [("lucide", "paint-bucket"), ("bootstrap", "paint-bucket")],
     ["fill background color", "cell fill color"], ["paint bucket icon"]),
    ("highlighter", [("lucide", "highlighter"), ("bootstrap", "highlighter")],
     ["highlight text color", "font highlight"], ["marker highlighter icon"]),
    ("borders", [("lucide", "square-dashed"), ("bootstrap", "border-all")],
     ["edit cell borders", "apply all borders"], ["grid border icon"]),
    ("decimals_inc", [("lucide", "hash"), ("bootstrap", "123")],
     ["format number decimals", "change numeric format"], ["hash number icon"]),
    # --- Vector / Raster / PCB EDA ---
    ("pen_bezier", [("lucide", "pen-tool"), ("bootstrap", "vector-pen")],
     ["pen bezier tool", "draw vector path"], ["fountain pen nib icon", "bezier pen icon"]),
    ("brush", [("lucide", "paintbrush"), ("lucide", "brush"), ("bootstrap", "brush")],
     ["brush tool", "paint stroke"], ["paintbrush icon"]),
    ("pencil", [("lucide", "pencil"), ("codicon", "edit"), ("bootstrap", "pencil")],
     ["freehand pencil tool", "edit path"], ["pencil icon"]),
    ("eraser", [("lucide", "eraser"), ("bootstrap", "eraser")],
     ["eraser tool", "remove pixels"], ["eraser icon"]),
    ("eyedropper", [("lucide", "pipette"), ("bootstrap", "eyedropper")],
     ["eyedropper color picker", "sample canvas color"], ["pipette dropper icon"]),
    ("crop", [("lucide", "crop"), ("bootstrap", "crop")],
     ["crop canvas", "trim image bounds"], ["crop corners icon"]),
    ("layers", [("lucide", "layers"), ("codicon", "layers"), ("bootstrap", "layers")],
     ["open layers panel", "manage layer stack"], ["stacked layers icon"]),
    ("text_tool", [("lucide", "type"), ("bootstrap", "fonts")],
     ["text tool", "insert typography"], ["capital T text icon"]),
    ("wand", [("lucide", "wand-2"), ("lucide", "wand-sparkles"), ("bootstrap", "magic")],
     ["magic wand select", "auto-select region"], ["magic wand icon"]),
    ("lasso", [("lucide", "lasso"), ("bootstrap", "bounding-box-circles")],
     ["lasso selection tool", "freeform select"], ["lasso loop icon"]),
    ("spline", [("lucide", "spline"), ("bootstrap", "bezier2")],
     ["edit bezier curve", "node editing tool"], ["bezier curve icon"]),
    ("gradient", [("lucide", "blend"), ("bootstrap", "circle-half")],
     ["gradient fill tool", "adjust blend"], ["gradient circle icon"]),
    ("pcb_chip", [("lucide", "cpu"), ("codicon", "chip"), ("bootstrap", "cpu")],
     ["place IC footprint", "open chip layout"], ["microchip icon", "CPU pinout icon"]),
    ("pcb_trace", [("lucide", "route"), ("lucide", "git-commit-horizontal"), ("bootstrap", "bezier")],
     ["route copper trace", "interactive router"], ["trace routing path icon"]),
    ("pcb_drc", [("lucide", "shield-check"), ("bootstrap", "shield-check")],
     ["run design rule check", "verify PCB rules"], ["shield check icon"]),
    ("pcb_via", [("lucide", "disc"), ("bootstrap", "record-circle-fill")],
     ["add through-hole via", "place PCB via"], ["concentric ring via icon"]),
    ("align_center_h", [("lucide", "align-center-horizontal"), ("bootstrap", "align-middle")],
     ["align centers horizontally", "distribute middle"], ["horizontal center align icon"]),
    ("align_center_v", [("lucide", "align-center-vertical"), ("bootstrap", "align-center")],
     ["align centers vertically", "center vertically"], ["vertical center align icon"]),
    ("group_objs", [("lucide", "group"), ("bootstrap", "collection")],
     ["group selected objects", "combine group"], ["grouped squares icon"]),
    ("ungroup_objs", [("lucide", "ungroup"), ("bootstrap", "boxes")],
     ["ungroup selection", "separate objects"], ["ungroup squares icon"]),
    ("boolean_union", [("lucide", "layers-3"), ("lucide", "square-plus"), ("bootstrap", "union")],
     ["union boolean paths", "combine shapes"], ["overlapping shapes union icon"]),
    ("chevron_down", [("lucide", "chevron-down"), ("codicon", "chevron-down"), ("bootstrap", "chevron-down")],
     ["open dropdown", "expand options"], ["down chevron icon"]),
    ("chevron_right", [("lucide", "chevron-right"), ("codicon", "chevron-right"), ("bootstrap", "chevron-right")],
     ["expand node", "go forward"], ["right chevron icon"]),
    ("folder", [("lucide", "folder"), ("codicon", "folder"), ("bootstrap", "folder")],
     ["open folder", "toggle directory"], ["folder icon"]),
    ("file_code", [("lucide", "file-code-2"), ("codicon", "file-code"), ("bootstrap", "file-code")],
     ["open source file"], ["code file icon"]),
    ("file_text", [("lucide", "file-text"), ("codicon", "file"), ("bootstrap", "file-text")],
     ["open document"], ["document page icon"]),
    ("wrench_cog", [("lucide", "cog"), ("bootstrap", "gear-wide-connected")],
     ["build configuration", "engine settings"], ["gear cog icon"]),
    ("zap", [("lucide", "zap"), ("codicon", "zap"), ("bootstrap", "lightning-charge")],
     ["quick action", "power rail net"], ["lightning bolt icon"]),
    ("gauge", [("lucide", "gauge"), ("bootstrap", "speedometer2")],
     ["performance monitor", "open profiler"], ["gauge dial icon"]),
    ("panel_left", [("lucide", "panel-left"), ("codicon", "layout-sidebar-left"), ("bootstrap", "layout-sidebar")],
     ["toggle left sidebar", "show/hide left panel"], ["left sidebar toggle icon"]),
    ("panel_bottom", [("lucide", "panel-bottom"), ("codicon", "layout-panel"), ("bootstrap", "layout-sidebar-reverse")],
     ["toggle bottom panel", "show/hide terminal dock"], ["bottom panel toggle icon"]),
    ("panel_right", [("lucide", "panel-right"), ("codicon", "layout-sidebar-right")],
     ["toggle right inspector", "show/hide right panel"], ["right sidebar toggle icon"]),
    ("image", [("lucide", "image"), ("bootstrap", "image")],
     ["insert image", "open texture view"], ["picture frame icon"]),
    ("globe", [("lucide", "globe"), ("codicon", "globe"), ("bootstrap", "globe")],
     ["open web preview", "network settings"], ["globe icon"]),
    ("share", [("lucide", "share-2"), ("bootstrap", "share")],
     ["share project", "export link"], ["share nodes icon"]),
    ("moon", [("lucide", "moon"), ("bootstrap", "moon")],
     ["toggle dark theme", "night mode"], ["crescent moon icon"]),
    ("download_cloud", [("lucide", "cloud-download"), ("bootstrap", "cloud-download")],
     ["pull remote updates", "download preset"], ["cloud download icon"]),
    ("flame", [("lucide", "flame"), ("codicon", "flame"), ("bootstrap", "fire")],
     ["hot reload", "show flame graph"], ["flame icon"]),
    ("plug", [("lucide", "plug"), ("codicon", "plug"), ("bootstrap", "plug")],
     ["connect audio device", "manage plugins"], ["plug icon"]),
    ("radio", [("lucide", "radio"), ("bootstrap", "broadcast")],
     ["enable broadcast", "toggle live stream"], ["radio waves icon"]),
    ("cpu", [("lucide", "cpu"), ("bootstrap", "cpu")],
     ["CPU meter", "hardware settings"], ["processor chip icon"]),
    ("chevron_up", [("lucide", "chevron-up"), ("codicon", "chevron-up"), ("bootstrap", "chevron-up")],
     ["collapse section", "move up"], ["up chevron icon"]),
    ("arrow_left", [("lucide", "arrow-left"), ("codicon", "arrow-left"), ("bootstrap", "arrow-left")],
     ["navigate back", "previous view"], ["left arrow icon"]),
    ("arrow_right", [("lucide", "arrow-right"), ("codicon", "arrow-right"), ("bootstrap", "arrow-right")],
     ["navigate forward", "next view"], ["right arrow icon"]),
    ("list", [("lucide", "list"), ("codicon", "list-unordered"), ("bootstrap", "list-ul")],
     ["switch to list view", "bullet list"], ["list lines icon"]),
    ("kanban", [("lucide", "kanban"), ("bootstrap", "kanban")],
     ["switch board view", "mixer layout"], ["columns board icon"]),
    ("columns_3", [("lucide", "columns-3"), ("bootstrap", "layout-three-columns")],
     ["three-column layout", "show side panels"], ["three columns icon"]),
    ("code_xml", [("lucide", "code-2"), ("codicon", "code"), ("bootstrap", "code-slash")],
     ["view source code", "edit expression"], ["angle brackets code icon"]),
    ("bar_chart_2", [("lucide", "chart-bar"), ("codicon", "graph"), ("bootstrap", "bar-chart-line")],
     ["open spectrum analyzer", "show telemetry graph"], ["chart bars icon"]),
    ("sigma_fn", [("lucide", "variable"), ("codicon", "symbol-variable"), ("bootstrap", "calculator")],
     ["insert function", "edit formula variable"], ["formula variable icon"]),
    ("move_up_down", [("lucide", "chevrons-up-down"), ("codicon", "fold")],
     ["expand or collapse", "toggle dropdown"], ["up-down chevrons icon"]),
]


class IconBank:
    """Lazy-cached open-source SVG icon loader with deterministic concept mapping."""

    def __init__(self) -> None:
        self._svg_cache: dict[tuple[str, str], str] = {}
        self.concepts: dict[str, IconConcept] = {}
        for cid, candidates, func_phrases, visual_tags in _CONCEPT_DEFS:
            valid = [
                (lib, stem)
                for lib, stem in candidates
                if lib in LIB_DIRS and (LIB_DIRS[lib] / f"{stem}.svg").is_file()
            ]
            if valid:
                self.concepts[cid] = IconConcept(
                    concept_id=cid,
                    candidates=tuple(valid),
                    func_phrases=tuple(func_phrases),
                    visual_tags=tuple(visual_tags),
                )
        if len(self.concepts) < 100:
            raise RuntimeError(
                f"IconBank found only {len(self.concepts)} concepts; verify npm_icons install at {NPM_MODULES}"
            )

    def _load_svg(self, lib: str, stem: str, stroke_w: float | None = None) -> str:
        key = (lib, stem)
        raw = self._svg_cache.get(key)
        if raw is None:
            path = LIB_DIRS[lib] / f"{stem}.svg"
            text = path.read_text(encoding="utf-8")
            text = _COMMENT_RE.sub("", text).strip()
            # Drop explicit width/height/class so CSS controls exact crisp sizing
            text = re.sub(
                r"<svg([^>]*)>",
                lambda m: "<svg" + _SIZE_ATTR_RE.sub("", m.group(1)) + ' width="16" height="16">',
                text,
                count=1,
                flags=re.DOTALL,
            )
            self._svg_cache[key] = text
            raw = text
        if lib == "lucide" and stroke_w is not None:
            return _STROKE_W_RE.sub(f'stroke-width="{stroke_w:.2f}"', raw, count=1)
        return raw

    def resolve(
        self,
        concept_id: str,
        rng: random.Random,
        lib_pref: str | None = None,
        stroke_w: float | None = None,
    ) -> ResolvedIcon:
        concept = self.concepts.get(concept_id)
        if concept is None:
            concept = self.concepts["settings"]
        cands = concept.candidates
        if lib_pref:
            pref = [c for c in cands if c[0] == lib_pref]
            if pref:
                lib, stem = rng.choice(pref)
            else:
                lib, stem = rng.choice(cands)
        else:
            lib, stem = rng.choice(cands)
        svg = self._load_svg(lib, stem, stroke_w=stroke_w)
        return ResolvedIcon(
            concept_id=concept.concept_id,
            lib=lib,
            icon_name=f"{lib}:{stem}",
            svg=svg,
            func_phrases=concept.func_phrases,
            visual_tags=concept.visual_tags,
        )

    def raw_svg(self, lib: str, stem: str, stroke_w: float | None = None) -> str:
        if (LIB_DIRS[lib] / f"{stem}.svg").is_file():
            return self._load_svg(lib, stem, stroke_w=stroke_w)
        return self._load_svg("lucide", "square", stroke_w=stroke_w)


_GLOBAL_BANK: IconBank | None = None


def get_icon_bank() -> IconBank:
    global _GLOBAL_BANK
    if _GLOBAL_BANK is None:
        _GLOBAL_BANK = IconBank()
    return _GLOBAL_BANK
