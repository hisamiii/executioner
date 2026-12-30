"""Stage B `$S0..$S7` desktop trajectory state machine schema (``sb-sm-v1``).

Job: ``v12_21_sb_schema_sm`` (category ``executioner v12_lab / stage_b_jury``).
This module is the typed backbone that sibling Stage B jobs (``v12_22_sb_jury_verifier``,
``v12_23_sb_traj_packer``, ``v12_24_sb_synth_gui_env``, ``v12_25_sb_credit_assign``)
share. It is fully self-contained (stdlib only) and aligned with the read-only
reference ``training/schema.py`` (``helix-exec-v1``): same ``$S`` label style,
same 0-1000 normalized coordinate space (``norm_0_1000`` teacher config), and the
same HID key bitmask layout.

Design overview
---------------
A Stage B trajectory is a chain of typed steps. Each step records one transition

    ``state --action--> next_state``

and is validated against an explicit allowlist relation ``ALLOWED_TRANSITIONS``.
 Anything not in the relation is rejected with :class:`InvalidTransitionError`.

States (8)::

    $S0 INIT     trajectory created; goal/checklist loaded, no frame observed yet
    $S1 OBSERVE  viewport frame(s) ingested; screen state refreshed
    $S2 PLAN     active checklist item selected, target grounded, action chosen
    $S3 ACT      one typed motor action dispatched to the desktop
    $S4 VERIFY   post-action frame captured; Jury checks the item post-condition
    $S5 RECOVER  post-condition failed; retry/backtrack (DAgger-style recovery)
    $S6 FINISH   terminal success (all items verified, oracle passed)
    $S7 ABORT    terminal failure (escalation budget exhausted / unrecoverable)

Typed actions (9): ``click``, ``double_click``, ``type``, ``hotkey``, ``drag``,
``scroll`` (motor actions), plus ``wait``, ``finish``, ``abort``.

Allowed transitions (from_state, action_kind) -> {next_states}::

    $S0 INIT    wait -> {$S1}              finish -> {$S6}   abort -> {$S7}
    $S1 OBSERVE wait -> {$S1, $S2}         finish -> {$S6}   abort -> {$S7}
    $S2 PLAN    wait -> {$S1}              <motor> -> {$S3}  finish -> {$S6}  abort -> {$S7}
    $S3 ACT     wait -> {$S4}              abort -> {$S7}
    $S4 VERIFY  wait -> {$S4, $S2, $S5}    finish -> {$S6}   abort -> {$S7}
    $S5 RECOVER wait -> {$S1, $S2}         <motor> -> {$S3}  abort -> {$S7}
    $S6 FINISH  (terminal: no outgoing transitions)
    $S7 ABORT   (terminal: no outgoing transitions)

    <motor> = click | double_click | type | hotkey | drag | scroll

Discipline encoded by the table:

* Motor actions are legal **only** from ``$S2 PLAN`` and ``$S5 RECOVER`` and always
  land in ``$S3 ACT`` — no actuation before a grounded decision, no chaining of two
  motor actions without an intervening verification.
* Every motor action must be followed by ``wait -> $S4`` so the Jury verifies the
  post-condition before anything else happens.
* Jury verdicts are encoded as the exit edge chosen from ``$S4`` on ``wait``:
  ``$S4`` (pending), ``$S2`` (pass -> plan next item), ``$S5`` (fail -> recover).
* ``finish``/``abort`` are the only edges into the terminal states ``$S6``/``$S7``.
* All failures route through ``$S5 RECOVER``; entries into ``$S5`` are counted
  against ``Trajectory.max_escalations`` (default 3).

Trajectory-level invariants (enforced by :func:`validate_trajectory`):

1. ``steps`` is non-empty; ``step_idx`` is contiguous from 0.
2. ``timestamp_ms`` is non-decreasing.
3. The first step starts in ``$S0`` (unique entry state).
4. Steps chain: ``steps[i].next_state == steps[i+1].state``.
5. No step reaches a terminal state before the final step; the final step must
   land in ``$S6`` or ``$S7``.
6. Entries into ``$S5`` must not exceed ``max_escalations``.

Serialization: canonical JSON (``sort_keys=True``, compact separators, UTF-8),
one trajectory per line (JSONL). Round-trips are byte-identical. Deserialization
is strict: unknown/missing keys, unknown action kinds, and invalid transitions
are all rejected with typed errors.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Iterable

SCHEMA_VERSION = "sb-sm-v1"

__all__ = [
    "SCHEMA_VERSION",
    "STATE_NAMES",
    "STATE_INFO",
    "StateInfo",
    "INITIAL_STATE",
    "TERMINAL_STATES",
    "HID_BITS",
    "ACTION_KINDS",
    "MOTOR_ACTION_KINDS",
    "ACTION_REGISTRY",
    "ALLOWED_TRANSITIONS",
    "SchemaError",
    "ActionValidationError",
    "InvalidTransitionError",
    "TrajectoryValidationError",
    "Action",
    "ClickAction",
    "DoubleClickAction",
    "TypeAction",
    "HotkeyAction",
    "DragAction",
    "ScrollAction",
    "WaitAction",
    "FinishAction",
    "AbortAction",
    "action_from_dict",
    "allowed_next_states",
    "is_transition_allowed",
    "validate_transition",
    "TrajectoryStep",
    "step_to_dict",
    "step_from_dict",
    "Trajectory",
    "validate_trajectory",
    "trajectory_to_dict",
    "trajectory_from_dict",
    "trajectory_to_jsonline",
    "trajectory_from_jsonline",
    "save_jsonl",
    "load_jsonl",
]

# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------

STATE_NAMES: tuple[str, ...] = tuple(f"$S{i}" for i in range(8))
"""The eight Stage B state IDs, ``$S0`` .. ``$S7`` (label style per schema.py)."""

INITIAL_STATE = "$S0"
"""Unique entry state of every trajectory."""

TERMINAL_STATES: frozenset[str] = frozenset({"$S6", "$S7"})
"""Terminal states: ``$S6`` FINISH (success) and ``$S7`` ABORT (failure)."""

RECOVER_STATE = "$S5"
"""Recovery state; entries into it are counted against the escalation budget."""


@dataclass(frozen=True)
class StateInfo:
    """Static metadata for one state."""

    state_id: str
    name: str
    description: str
    is_terminal: bool


_STATE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("$S0", "INIT", "Trajectory created; goal/checklist loaded, no frame observed yet."),
    ("$S1", "OBSERVE", "Viewport frame(s) ingested; screen state refreshed."),
    ("$S2", "PLAN", "Active checklist item selected, target grounded, action chosen."),
    ("$S3", "ACT", "One typed motor action dispatched to the desktop."),
    ("$S4", "VERIFY", "Post-action frame captured; Jury checks the item post-condition."),
    ("$S5", "RECOVER", "Post-condition failed; retry/backtrack (DAgger-style recovery)."),
    ("$S6", "FINISH", "Terminal success: all items verified, oracle passed."),
    ("$S7", "ABORT", "Terminal failure: escalation budget exhausted or unrecoverable."),
)

STATE_INFO: dict[str, StateInfo] = {
    sid: StateInfo(sid, name, desc, sid in TERMINAL_STATES) for sid, name, desc in _STATE_SPECS
}
"""Map of state ID -> :class:`StateInfo` for all eight states."""

# ---------------------------------------------------------------------------
# HID key bitmask (identical layout to reference training/schema.py helix-exec-v1)
# ---------------------------------------------------------------------------

HID_BITS: dict[str, int] = {
    "W": 1 << 0,
    "A": 1 << 1,
    "S": 1 << 2,
    "D": 1 << 3,
    "SHIFT": 1 << 4,
    "SPACE": 1 << 5,
    "R": 1 << 6,
    "CTRL": 1 << 7,
    "ALT": 1 << 8,
    "ENTER": 1 << 9,
    "ESC": 1 << 10,
    "TAB": 1 << 11,
    "BACKSPACE": 1 << 12,
    "LMB": 1 << 13,
    "RMB": 1 << 14,
    "MMB": 1 << 15,
}
"""HID key/button name -> uint16 bit, aligned with ``schema.py`` ``HID_BITS``."""

# Coordinate space: 0-1000 normalized ("norm_0_1000"), matching the schema.py
# teacher grounding config (TEACHER_GROUNDING_CONFIG["coord_space"]).
COORD_MIN = 0.0
COORD_MAX = 1000.0
MAX_TEXT_LEN = 4096
MAX_REASON_LEN = 512
MAX_WAIT_MS = 60_000
MAX_SCROLL_DELTA = 120.0
MAX_HOTKEY_KEYS = 4
MOUSE_BUTTONS: frozenset[str] = frozenset({"left", "right", "middle"})

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SchemaError(ValueError):
    """Base class for all ``sb-sm-v1`` schema errors."""


class ActionValidationError(SchemaError):
    """Raised when an action's parameters fail validation."""


class InvalidTransitionError(SchemaError):
    """Raised when a (from_state, action_kind, next_state) triple is not allowed."""

    def __init__(
        self,
        from_state: str,
        action_kind: str,
        to_state: str,
        allowed_next: Iterable[str],
    ) -> None:
        self.from_state = from_state
        self.action_kind = action_kind
        self.to_state = to_state
        self.allowed_next: tuple[str, ...] = tuple(sorted(allowed_next))
        allowed_txt = ", ".join(self.allowed_next) if self.allowed_next else "none (forbidden or terminal state)"
        super().__init__(
            f"invalid transition {from_state} --[{action_kind}]--> {to_state}; "
            f"allowed next states from {from_state} on {action_kind!r}: {allowed_txt}"
        )


class TrajectoryValidationError(SchemaError):
    """Raised when a trajectory violates cross-step invariants; carries all errors."""

    def __init__(self, errors: Iterable[str]) -> None:
        self.errors: list[str] = list(errors)
        super().__init__(
            f"trajectory validation failed with {len(self.errors)} error(s): "
            + " | ".join(self.errors)
        )


# ---------------------------------------------------------------------------
# Field validators (shared by actions, steps, trajectories)
# ---------------------------------------------------------------------------


def _require_number(value: Any, name: str, lo: float, hi: float, err: type[SchemaError]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise err(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or not (lo <= v <= hi):
        raise err(f"{name} must be finite and within [{lo}, {hi}], got {value!r}")
    return v


def _require_int(value: Any, name: str, lo: int, hi: int, err: type[SchemaError]) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise err(f"{name} must be an int, got {value!r}")
    if not (lo <= value <= hi):
        raise err(f"{name} must be within [{lo}, {hi}], got {value!r}")
    return value


def _require_str(value: Any, name: str, min_len: int, max_len: int, err: type[SchemaError]) -> str:
    if not isinstance(value, str):
        raise err(f"{name} must be a str, got {type(value).__name__}")
    if not (min_len <= len(value) <= max_len):
        raise err(f"{name} length must be within [{min_len}, {max_len}], got {len(value)}")
    return value


def _require_coord(value: Any, name: str) -> float:
    return _require_number(value, name, COORD_MIN, COORD_MAX, ActionValidationError)


def _require_button(value: Any) -> str:
    if not isinstance(value, str) or value not in MOUSE_BUTTONS:
        raise ActionValidationError(f"button must be one of {sorted(MOUSE_BUTTONS)}, got {value!r}")
    return value


def _require_state(value: Any) -> str:
    if not isinstance(value, str) or value not in STATE_INFO:
        raise SchemaError(f"unknown state {value!r}; expected one of {list(STATE_NAMES)}")
    return value


# ---------------------------------------------------------------------------
# Typed actions
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Convert tuples/lists recursively so action dicts are JSON-native."""
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    return value


class Action:
    """Base class for typed Stage B actions.

    Subclasses are frozen dataclasses validated in ``__post_init__``; instances
    are immutable and hashable. ``kind`` is the JSON discriminator and
    ``param_fields`` lists the exact serialized parameter keys (strict schema:
    no missing keys, no unknown keys).
    """

    kind: ClassVar[str]
    param_fields: ClassVar[tuple[str, ...]] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a flat JSON-native dict with a ``kind`` discriminator."""
        data: dict[str, Any] = {"kind": self.kind}
        for name in self.param_fields:
            data[name] = _jsonable(getattr(self, name))
        return data


@dataclass(frozen=True)
class ClickAction(Action):
    """Single mouse click at normalized ``(x, y)`` in 0-1000 space."""

    kind: ClassVar[str] = "click"
    param_fields: ClassVar[tuple[str, ...]] = ("x", "y", "button")

    x: float
    y: float
    button: str = "left"

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _require_coord(self.x, "x"))
        object.__setattr__(self, "y", _require_coord(self.y, "y"))
        object.__setattr__(self, "button", _require_button(self.button))


@dataclass(frozen=True)
class DoubleClickAction(Action):
    """Double mouse click at normalized ``(x, y)`` in 0-1000 space."""

    kind: ClassVar[str] = "double_click"
    param_fields: ClassVar[tuple[str, ...]] = ("x", "y", "button")

    x: float
    y: float
    button: str = "left"

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _require_coord(self.x, "x"))
        object.__setattr__(self, "y", _require_coord(self.y, "y"))
        object.__setattr__(self, "button", _require_button(self.button))


@dataclass(frozen=True)
class TypeAction(Action):
    """Type text into the focused element (text carried inline, 1..4096 chars)."""

    kind: ClassVar[str] = "type"
    param_fields: ClassVar[tuple[str, ...]] = ("text",)

    text: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", _require_str(self.text, "text", 1, MAX_TEXT_LEN, ActionValidationError))


@dataclass(frozen=True)
class HotkeyAction(Action):
    """Press a key chord (1..4 keys) from the schema.py HID table.

    Key names are normalized to upper case; ``hid_bitmask`` exposes the same
    uint16 encoding used by ``schema.py`` (e.g. CTRL+S -> 132).
    """

    kind: ClassVar[str] = "hotkey"
    param_fields: ClassVar[tuple[str, ...]] = ("keys",)

    keys: tuple[str, ...]

    def __post_init__(self) -> None:
        keys = self.keys
        if isinstance(keys, str) or not isinstance(keys, (tuple, list)):
            raise ActionValidationError(f"keys must be a list/tuple of key names, got {keys!r}")
        if not (1 <= len(keys) <= MAX_HOTKEY_KEYS):
            raise ActionValidationError(f"keys must have 1..{MAX_HOTKEY_KEYS} entries, got {len(keys)}")
        norm: list[str] = []
        for k in keys:
            if not isinstance(k, str):
                raise ActionValidationError(f"key name must be a str, got {k!r}")
            ku = k.upper()
            if ku not in HID_BITS:
                raise ActionValidationError(f"unknown HID key {k!r}; expected one of {sorted(HID_BITS)}")
            norm.append(ku)
        if len(set(norm)) != len(norm):
            raise ActionValidationError(f"duplicate keys in hotkey: {norm}")
        object.__setattr__(self, "keys", tuple(norm))

    @property
    def hid_bitmask(self) -> int:
        """uint16 HID bitmask of the chord (same layout as ``schema.py``)."""
        mask = 0
        for k in self.keys:
            mask |= HID_BITS[k]
        return mask


@dataclass(frozen=True)
class DragAction(Action):
    """Drag from ``(x0, y0)`` to ``(x1, y1)`` (normalized 0-1000); start != end."""

    kind: ClassVar[str] = "drag"
    param_fields: ClassVar[tuple[str, ...]] = ("x0", "y0", "x1", "y1", "button")

    x0: float
    y0: float
    x1: float
    y1: float
    button: str = "left"

    def __post_init__(self) -> None:
        object.__setattr__(self, "x0", _require_coord(self.x0, "x0"))
        object.__setattr__(self, "y0", _require_coord(self.y0, "y0"))
        object.__setattr__(self, "x1", _require_coord(self.x1, "x1"))
        object.__setattr__(self, "y1", _require_coord(self.y1, "y1"))
        object.__setattr__(self, "button", _require_button(self.button))
        if (self.x0, self.y0) == (self.x1, self.y1):
            raise ActionValidationError(
                f"drag start == end ({self.x0}, {self.y0}); a drag must move the pointer"
            )


@dataclass(frozen=True)
class ScrollAction(Action):
    """Scroll at pointer ``(x, y)`` by wheel delta ``(dx, dy)`` in [-120, 120]."""

    kind: ClassVar[str] = "scroll"
    param_fields: ClassVar[tuple[str, ...]] = ("x", "y", "dx", "dy")

    x: float
    y: float
    dx: float
    dy: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _require_coord(self.x, "x"))
        object.__setattr__(self, "y", _require_coord(self.y, "y"))
        object.__setattr__(
            self, "dx", _require_number(self.dx, "dx", -MAX_SCROLL_DELTA, MAX_SCROLL_DELTA, ActionValidationError)
        )
        object.__setattr__(
            self, "dy", _require_number(self.dy, "dy", -MAX_SCROLL_DELTA, MAX_SCROLL_DELTA, ActionValidationError)
        )
        if self.dx == 0.0 and self.dy == 0.0:
            raise ActionValidationError("scroll delta (dx, dy) must not both be zero")


@dataclass(frozen=True)
class WaitAction(Action):
    """Wait ``duration_ms`` (1..60000) — settle/observe/await-post-frame tick."""

    kind: ClassVar[str] = "wait"
    param_fields: ClassVar[tuple[str, ...]] = ("duration_ms",)

    duration_ms: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "duration_ms", _require_int(self.duration_ms, "duration_ms", 1, MAX_WAIT_MS, ActionValidationError)
        )


@dataclass(frozen=True)
class FinishAction(Action):
    """Terminate the trajectory successfully in ``$S6`` (reason optional)."""

    kind: ClassVar[str] = "finish"
    param_fields: ClassVar[tuple[str, ...]] = ("reason",)

    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "reason", _require_str(self.reason, "reason", 0, MAX_REASON_LEN, ActionValidationError))


@dataclass(frozen=True)
class AbortAction(Action):
    """Terminate the trajectory in ``$S7``; ``reason`` required (1..512 chars)."""

    kind: ClassVar[str] = "abort"
    param_fields: ClassVar[tuple[str, ...]] = ("reason", "escalation_count")

    reason: str
    escalation_count: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "reason", _require_str(self.reason, "reason", 1, MAX_REASON_LEN, ActionValidationError))
        object.__setattr__(
            self,
            "escalation_count",
            _require_int(self.escalation_count, "escalation_count", 0, 1000, ActionValidationError),
        )


ACTION_KINDS: tuple[str, ...] = (
    "click",
    "double_click",
    "type",
    "hotkey",
    "drag",
    "scroll",
    "wait",
    "finish",
    "abort",
)
"""All nine action kinds, in canonical order."""

MOTOR_ACTION_KINDS: frozenset[str] = frozenset(
    {"click", "double_click", "type", "hotkey", "drag", "scroll"}
)
"""Action kinds that actuate the desktop (gated behind PLAN/RECOVER states)."""

ACTION_REGISTRY: dict[str, type[Action]] = {
    cls.kind: cls
    for cls in (
        ClickAction,
        DoubleClickAction,
        TypeAction,
        HotkeyAction,
        DragAction,
        ScrollAction,
        WaitAction,
        FinishAction,
        AbortAction,
    )
}
"""Map of action kind -> action class."""


def action_from_dict(data: dict[str, Any]) -> Action:
    """Strictly deserialize an action dict produced by :meth:`Action.to_dict`.

    Raises :class:`ActionValidationError` on non-dict input, missing/unknown
    ``kind``, missing keys, unknown keys, or invalid parameter values.
    """
    if not isinstance(data, dict):
        raise ActionValidationError(f"action must be a JSON object, got {type(data).__name__}")
    if "kind" not in data:
        raise ActionValidationError("action dict missing required key 'kind'")
    kind = data["kind"]
    if not isinstance(kind, str) or kind not in ACTION_REGISTRY:
        raise ActionValidationError(
            f"unknown action kind {kind!r}; expected one of {list(ACTION_KINDS)}"
        )
    cls = ACTION_REGISTRY[kind]
    expected = {"kind", *cls.param_fields}
    got = set(data.keys())
    missing = expected - got
    extra = got - expected
    if missing:
        raise ActionValidationError(f"action {kind!r} missing keys: {sorted(missing)}")
    if extra:
        raise ActionValidationError(f"action {kind!r} has unknown keys: {sorted(extra)}")
    params = {k: v for k, v in data.items() if k != "kind"}
    try:
        return cls(**params)  # type: ignore[arg-type]
    except ActionValidationError:
        raise
    except TypeError as exc:  # defensive: key sets were checked above
        raise ActionValidationError(f"action {kind!r} constructor rejected params: {exc}") from exc


# ---------------------------------------------------------------------------
# Transition table
# ---------------------------------------------------------------------------


def _build_transitions() -> dict[tuple[str, str], frozenset[str]]:
    table: dict[tuple[str, str], frozenset[str]] = {}

    def add(from_state: str, action_kind: str, *to_states: str) -> None:
        table[(from_state, action_kind)] = frozenset(to_states)

    # $S0 INIT — no observation yet, so motor actions are forbidden.
    add("$S0", "wait", "$S1")
    add("$S0", "finish", "$S6")
    add("$S0", "abort", "$S7")
    # $S1 OBSERVE — keep observing, or observation complete -> plan.
    add("$S1", "wait", "$S1", "$S2")
    add("$S1", "finish", "$S6")
    add("$S1", "abort", "$S7")
    # $S2 PLAN — motor actions execute (land in $S3 ACT); wait re-observes.
    add("$S2", "wait", "$S1")
    for kind in sorted(MOTOR_ACTION_KINDS):
        add("$S2", kind, "$S3")
    add("$S2", "finish", "$S6")
    add("$S2", "abort", "$S7")
    # $S3 ACT — exactly one motor action per visit; then wait -> verify.
    add("$S3", "wait", "$S4")
    add("$S3", "abort", "$S7")
    # $S4 VERIFY — jury verdict encoded as the exit edge: pending ($S4),
    # pass -> plan next item ($S2), fail -> recover ($S5).
    add("$S4", "wait", "$S4", "$S2", "$S5")
    add("$S4", "finish", "$S6")
    add("$S4", "abort", "$S7")
    # $S5 RECOVER — retry directly (motor -> $S3) or backtrack (wait -> $S1/$S2).
    add("$S5", "wait", "$S1", "$S2")
    for kind in sorted(MOTOR_ACTION_KINDS):
        add("$S5", kind, "$S3")
    add("$S5", "abort", "$S7")
    # $S6 FINISH and $S7 ABORT are terminal: no entries.
    return table


ALLOWED_TRANSITIONS: dict[tuple[str, str], frozenset[str]] = _build_transitions()
"""Allowlist relation: (from_state, action_kind) -> frozenset of allowed next states.

A step ``state --action--> next_state`` is valid iff
``next_state in ALLOWED_TRANSITIONS.get((state, action.kind), frozenset())``.
"""


def allowed_next_states(from_state: str, action_kind: str) -> frozenset[str]:
    """Return the allowed next states for ``(from_state, action_kind)``.

    Raises :class:`SchemaError` on unknown state IDs or action kinds.
    """
    _require_state(from_state)
    if not isinstance(action_kind, str) or action_kind not in ACTION_REGISTRY:
        raise SchemaError(f"unknown action kind {action_kind!r}; expected one of {list(ACTION_KINDS)}")
    return ALLOWED_TRANSITIONS.get((from_state, action_kind), frozenset())


def is_transition_allowed(from_state: str, action_kind: str, to_state: str) -> bool:
    """True iff the triple ``(from_state, action_kind, to_state)`` is allowlisted.

    Raises :class:`SchemaError` on unknown state IDs or action kinds.
    """
    _require_state(to_state)
    return to_state in allowed_next_states(from_state, action_kind)


def validate_transition(from_state: str, action_kind: str, to_state: str) -> None:
    """Raise :class:`InvalidTransitionError` unless the triple is allowlisted.

    Raises :class:`SchemaError` on unknown state IDs or action kinds.
    """
    _require_state(to_state)
    allowed = allowed_next_states(from_state, action_kind)
    if to_state not in allowed:
        raise InvalidTransitionError(from_state, action_kind, to_state, allowed)


# ---------------------------------------------------------------------------
# Step records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrajectoryStep:
    """One Stage B transition: ``state --action--> next_state``.

    Validated strictly at construction: field types/ranges, known state IDs,
    and transition allowlist membership (raises :class:`InvalidTransitionError`).
    """

    step_idx: int
    timestamp_ms: float
    state: str
    action: Action
    next_state: str
    note: str = ""

    STEP_FIELDS: ClassVar[tuple[str, ...]] = (
        "step_idx",
        "timestamp_ms",
        "state",
        "action",
        "next_state",
        "note",
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "step_idx", _require_int(self.step_idx, "step_idx", 0, 10_000_000, SchemaError))
        ts = self.timestamp_ms
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            raise SchemaError(f"timestamp_ms must be a number, got {ts!r}")
        tsf = float(ts)
        if not math.isfinite(tsf) or tsf < 0.0:
            raise SchemaError(f"timestamp_ms must be finite and >= 0, got {ts!r}")
        object.__setattr__(self, "timestamp_ms", tsf)
        _require_state(self.state)
        _require_state(self.next_state)
        if not isinstance(self.action, Action):
            raise SchemaError(f"action must be an Action instance, got {type(self.action).__name__}")
        if not isinstance(self.note, str):
            raise SchemaError(f"note must be a str, got {type(self.note).__name__}")
        validate_transition(self.state, self.action.kind, self.next_state)


def step_to_dict(step: TrajectoryStep) -> dict[str, Any]:
    """Serialize a step to a flat JSON-native dict."""
    return {
        "step_idx": step.step_idx,
        "timestamp_ms": step.timestamp_ms,
        "state": step.state,
        "action": step.action.to_dict(),
        "next_state": step.next_state,
        "note": step.note,
    }


def step_from_dict(data: dict[str, Any]) -> TrajectoryStep:
    """Strictly deserialize a step dict (exact key set; transition re-validated)."""
    if not isinstance(data, dict):
        raise SchemaError(f"step must be a JSON object, got {type(data).__name__}")
    expected = set(TrajectoryStep.STEP_FIELDS)
    got = set(data.keys())
    missing = expected - got
    extra = got - expected
    if missing:
        raise SchemaError(f"step missing keys: {sorted(missing)}")
    if extra:
        raise SchemaError(f"step has unknown keys: {sorted(extra)}")
    return TrajectoryStep(
        step_idx=data["step_idx"],
        timestamp_ms=data["timestamp_ms"],
        state=data["state"],
        action=action_from_dict(data["action"]),
        next_state=data["next_state"],
        note=data["note"],
    )


# ---------------------------------------------------------------------------
# Trajectory records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Trajectory:
    """A complete Stage B desktop trajectory (chain of validated steps).

    Field-level rules are enforced at construction; cross-step invariants are
    enforced by :func:`validate_trajectory` / :meth:`validate` (deserialization
    always runs them). ``max_escalations`` bounds entries into ``$S5`` RECOVER.
    """

    traj_id: str
    task_id: str
    goal: str
    steps: tuple[TrajectoryStep, ...]
    app_name: str = ""
    viewport: tuple[int, int] = (1920, 1080)
    max_escalations: int = 3
    schema_version: str = SCHEMA_VERSION

    TRAJ_FIELDS: ClassVar[tuple[str, ...]] = (
        "schema_version",
        "traj_id",
        "task_id",
        "goal",
        "app_name",
        "viewport",
        "max_escalations",
        "steps",
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "traj_id", _require_str(self.traj_id, "traj_id", 1, 512, SchemaError))
        object.__setattr__(self, "task_id", _require_str(self.task_id, "task_id", 1, 512, SchemaError))
        object.__setattr__(self, "goal", _require_str(self.goal, "goal", 1, 2048, SchemaError))
        object.__setattr__(self, "app_name", _require_str(self.app_name, "app_name", 0, 256, SchemaError))
        vp = self.viewport
        if not isinstance(vp, (tuple, list)) or len(vp) != 2:
            raise SchemaError(f"viewport must be a (width, height) pair, got {vp!r}")
        w = _require_int(vp[0], "viewport[0]", 1, 100_000, SchemaError)
        h = _require_int(vp[1], "viewport[1]", 1, 100_000, SchemaError)
        object.__setattr__(self, "viewport", (w, h))
        object.__setattr__(
            self, "max_escalations", _require_int(self.max_escalations, "max_escalations", 1, 1000, SchemaError)
        )
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaError(f"unsupported schema_version {self.schema_version!r}; expected {SCHEMA_VERSION!r}")
        steps = self.steps
        if not isinstance(steps, (tuple, list)):
            raise SchemaError(f"steps must be a tuple/list of TrajectoryStep, got {type(steps).__name__}")
        steps_t = tuple(steps)
        for i, s in enumerate(steps_t):
            if not isinstance(s, TrajectoryStep):
                raise SchemaError(f"steps[{i}] must be a TrajectoryStep, got {type(s).__name__}")
        object.__setattr__(self, "steps", steps_t)

    def validate(self) -> None:
        """Raise :class:`TrajectoryValidationError` if any cross-step invariant fails."""
        errors = validate_trajectory(self)
        if errors:
            raise TrajectoryValidationError(errors)


def validate_trajectory(traj: Trajectory) -> list[str]:
    """Return a list of cross-step invariant violations (empty == valid).

    Reads only public attributes, so it can also audit foreign/legacy
    trajectory-like records. Per-step legality (including transition
    allowlist membership) is guaranteed by :class:`TrajectoryStep`
    construction; the rules below are the chain-level discipline.
    """
    errs: list[str] = []
    steps = traj.steps
    if len(steps) == 0:
        errs.append("steps must be non-empty")
        return errs
    for i, s in enumerate(steps):
        if s.step_idx != i:
            errs.append(f"step {i}: step_idx {s.step_idx} != position {i} (must be contiguous from 0)")
    for i in range(1, len(steps)):
        if steps[i].timestamp_ms < steps[i - 1].timestamp_ms:
            errs.append(
                f"step {i}: timestamp_ms {steps[i].timestamp_ms} < previous "
                f"{steps[i - 1].timestamp_ms} (must be non-decreasing)"
            )
    if steps[0].state != INITIAL_STATE:
        errs.append(f"step 0: state must be {INITIAL_STATE} (INIT), got {steps[0].state}")
    for i in range(len(steps) - 1):
        if steps[i].next_state != steps[i + 1].state:
            errs.append(
                f"step {i}->{i + 1}: next_state {steps[i].next_state} != next step state "
                f"{steps[i + 1].state} (chain broken)"
            )
        if steps[i].next_state in TERMINAL_STATES:
            errs.append(f"step {i}: reaches terminal {steps[i].next_state} before the final step")
    last = steps[-1]
    if last.next_state not in TERMINAL_STATES:
        errs.append(
            f"final step {len(steps) - 1}: next_state must be terminal {sorted(TERMINAL_STATES)}, "
            f"got {last.next_state}"
        )
    escalations = sum(1 for s in steps if s.next_state == RECOVER_STATE)
    if escalations > traj.max_escalations:
        errs.append(
            f"escalation budget exceeded: {escalations} entries into {RECOVER_STATE} "
            f"> max_escalations={traj.max_escalations}"
        )
    return errs


def trajectory_to_dict(traj: Trajectory) -> dict[str, Any]:
    """Serialize a trajectory to a JSON-native dict (canonical key set)."""
    return {
        "schema_version": traj.schema_version,
        "traj_id": traj.traj_id,
        "task_id": traj.task_id,
        "goal": traj.goal,
        "app_name": traj.app_name,
        "viewport": [traj.viewport[0], traj.viewport[1]],
        "max_escalations": traj.max_escalations,
        "steps": [step_to_dict(s) for s in traj.steps],
    }


def trajectory_from_dict(data: dict[str, Any]) -> Trajectory:
    """Strictly deserialize and fully validate a trajectory dict.

    Raises :class:`TrajectoryValidationError` on unknown/missing keys, bad
    ``schema_version``, invalid steps (including invalid transitions), or any
    cross-step invariant violation.
    """
    if not isinstance(data, dict):
        raise TrajectoryValidationError([f"trajectory must be a JSON object, got {type(data).__name__}"])
    expected = set(Trajectory.TRAJ_FIELDS)
    got = set(data.keys())
    missing = expected - got
    extra = got - expected
    errs: list[str] = []
    if missing:
        errs.append(f"missing keys: {sorted(missing)}")
    if extra:
        errs.append(f"unknown keys: {sorted(extra)}")
    if errs:
        raise TrajectoryValidationError(errs)
    if data["schema_version"] != SCHEMA_VERSION:
        raise TrajectoryValidationError(
            [f"unsupported schema_version {data['schema_version']!r}; expected {SCHEMA_VERSION!r}"]
        )
    steps_raw = data["steps"]
    if not isinstance(steps_raw, list):
        raise TrajectoryValidationError(["steps must be a list"])
    steps: list[TrajectoryStep] = []
    for i, sd in enumerate(steps_raw):
        try:
            steps.append(step_from_dict(sd))
        except SchemaError as exc:
            raise TrajectoryValidationError([f"step {i}: {exc}"]) from exc
    try:
        traj = Trajectory(
            traj_id=data["traj_id"],
            task_id=data["task_id"],
            goal=data["goal"],
            app_name=data["app_name"],
            viewport=data["viewport"],
            max_escalations=data["max_escalations"],
            steps=tuple(steps),
            schema_version=data["schema_version"],
        )
    except SchemaError as exc:
        raise TrajectoryValidationError([str(exc)]) from exc
    traj.validate()
    return traj


# ---------------------------------------------------------------------------
# JSONL serialization (canonical, byte-identical round-trips)
# ---------------------------------------------------------------------------


def _canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def trajectory_to_jsonline(traj: Trajectory) -> str:
    """Serialize a trajectory to one canonical JSON line (validates first)."""
    traj.validate()
    return _canonical_dumps(trajectory_to_dict(traj))


def trajectory_from_jsonline(line: str) -> Trajectory:
    """Parse and strictly validate one JSON line into a :class:`Trajectory`."""
    try:
        data = json.loads(line)
    except json.JSONDecodeError as exc:
        raise TrajectoryValidationError([f"invalid JSON: {exc}"]) from exc
    return trajectory_from_dict(data)


def save_jsonl(path: str | Path, trajectories: Iterable[Trajectory]) -> int:
    """Write trajectories as canonical JSONL (one per line).

    All trajectories are validated *before* the file is touched, so an invalid
    record never leaves a partial file behind. Returns the number written.
    """
    lines = [trajectory_to_jsonline(traj) for traj in trajectories]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    return len(lines)


def load_jsonl(path: str | Path) -> list[Trajectory]:
    """Load and strictly validate a JSONL file of trajectories.

    Raises :class:`TrajectoryValidationError` with the 1-based line number on
    the first invalid line.
    """
    p = Path(path)
    out: list[Trajectory] = []
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(trajectory_from_jsonline(line))
            except TrajectoryValidationError as exc:
                raise TrajectoryValidationError(
                    [f"line {lineno}: {msg}" for msg in exc.errors]
                ) from exc
    return out


if __name__ == "__main__":
    n_pairs = len(ALLOWED_TRANSITIONS)
    n_triples = sum(len(v) for v in ALLOWED_TRANSITIONS.values())
    print(f"sb-sm-v1: {len(STATE_NAMES)} states, {len(ACTION_KINDS)} action kinds")
    print(f"allowed (state, action) pairs: {n_pairs} / {len(STATE_NAMES) * len(ACTION_KINDS)}")
    print(f"allowed (state, action, next_state) triples: {n_triples} / {len(STATE_NAMES) ** 2 * len(ACTION_KINDS)}")
    for sid in STATE_NAMES:
        info = STATE_INFO[sid]
        print(f"  {sid} {info.name:<8} terminal={info.is_terminal}  {info.description}")
