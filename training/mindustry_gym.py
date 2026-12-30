#!/usr/bin/env python3
"""Headless Mindustry state-hook & deterministic verifier for Helix-Desktop.

Wraps the official Anuken/Mindustry server-release.jar (v160.8, downloaded into
training/mindustry/) using its built-in Rhino JS console (`js <script>`) for
exact, zero-latency deterministic state snapshots and micro-task verification:
  - waves survived, enemies alive, core HP / gameOver
  - core item inventory & items/sec throughput
  - power produced / needed / satisfaction uptime
  - defense (turret) & economy (drill/conveyor) building counts
  - exact tile/block inspection and programmatic micro-task setup

All state files stay strictly inside training/mindustry/ (cwd is pinned there).
Designed for Step 1 Coherency Gate (15 Mindustry micro-tasks) and future GRPO.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import random
import re
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_JAR = SCRIPT_DIR / "mindustry" / "server-release.jar"
STATE_MARKER = "HELIX_JSON:"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def compute_grpo_reward(
    task_success: bool,
    steps: int,
    wall_time_s: float,
    escalations: int,
    alpha: float = 0.01,
    beta: float = 0.02,
    gamma: float = 0.15,
) -> float:
    """SPEC.md reward = task_success - alpha*steps - beta*wall_time - gamma*escalations."""
    base = 1.0 if task_success else 0.0
    return round(base - alpha * steps - beta * wall_time_s - gamma * escalations, 6)


def compute_items_per_sec(prev_state: dict[str, Any], curr_state: dict[str, Any]) -> dict[str, float]:
    """Compute core item throughput delta (items/sec) using simulation tick (60 Hz)."""
    dt_ticks = float(curr_state.get("tick", 0)) - float(prev_state.get("tick", 0))
    dt_s = dt_ticks / 60.0 if dt_ticks > 0 else float(curr_state.get("host_ts", 0.0)) - float(prev_state.get("host_ts", 0.0))
    if dt_s <= 1e-6:
        return {}
    prev_items = prev_state.get("core_items", {})
    curr_items = curr_state.get("core_items", {})
    out: dict[str, float] = {}
    for k in sorted(set(prev_items.keys()) | set(curr_items.keys())):
        delta = float(curr_items.get(k, 0)) - float(prev_items.get(k, 0))
        if delta != 0.0:
            out[k] = round(delta / dt_s, 4)
    return out


def verify_mindustry_oracle(
    state: dict[str, Any],
    oracle: dict[str, Any],
    prev_state: dict[str, Any] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Deterministic pass/fail verifier for a Mindustry micro-task oracle dict."""
    checks: dict[str, Any] = {}
    ok = True

    def record(name: str, passed: bool, expected: Any, actual: Any) -> None:
        nonlocal ok
        checks[name] = {"expected": expected, "actual": actual, "pass": bool(passed)}
        if not passed:
            ok = False

    if "game_over" in oracle:
        record("game_over", state.get("game_over") == oracle["game_over"], oracle["game_over"], state.get("game_over"))

    if "min_wave" in oracle:
        actual = int(state.get("wave", 0))
        record("min_wave", actual >= int(oracle["min_wave"]), oracle["min_wave"], actual)

    if "min_core_hp_ratio" in oracle:
        max_hp = max(float(state.get("core_max_hp", 1.0)), 1.0)
        ratio = float(state.get("core_hp", 0.0)) / max_hp
        record("min_core_hp_ratio", ratio >= float(oracle["min_core_hp_ratio"]), oracle["min_core_hp_ratio"], round(ratio, 4))

    if "min_turrets" in oracle:
        actual = int(state.get("turret_count", 0))
        record("min_turrets", actual >= int(oracle["min_turrets"]), oracle["min_turrets"], actual)

    if "min_drills" in oracle:
        actual = int(state.get("drill_count", 0))
        record("min_drills", actual >= int(oracle["min_drills"]), oracle["min_drills"], actual)

    if "min_conveyors" in oracle:
        actual = int(state.get("conveyor_count", 0))
        record("min_conveyors", actual >= int(oracle["min_conveyors"]), oracle["min_conveyors"], actual)

    if "min_walls" in oracle:
        actual = int(state.get("wall_count", 0))
        record("min_walls", actual >= int(oracle["min_walls"]), oracle["min_walls"], actual)

    if "min_power_satisfaction" in oracle:
        actual = float(state.get("power_satisfaction", 0.0))
        record("min_power_satisfaction", actual >= float(oracle["min_power_satisfaction"]), oracle["min_power_satisfaction"], actual)

    if "min_power_produced" in oracle:
        actual = float(state.get("power_produced", 0.0))
        record("min_power_produced", actual >= float(oracle["min_power_produced"]), oracle["min_power_produced"], actual)

    if "min_items" in oracle:
        items = state.get("core_items", {})
        for item_name, need in oracle["min_items"].items():
            actual = int(items.get(item_name, 0))
            record(f"item_{item_name}", actual >= int(need), need, actual)

    if "min_items_per_sec" in oracle:
        rates = compute_items_per_sec(prev_state, state) if prev_state else state.get("items_per_sec", {})
        for item_name, need in oracle["min_items_per_sec"].items():
            actual = float(rates.get(item_name, 0.0))
            record(f"rate_{item_name}", actual >= float(need), need, actual)

    if "min_buildings_total" in oracle:
        actual = int(state.get("buildings_total", 0))
        record("min_buildings_total", actual >= int(oracle["min_buildings_total"]), oracle["min_buildings_total"], actual)

    if "tile_blocks" in oracle:
        tiles = state.get("tiles", {})
        for coord_key, expected_block in oracle["tile_blocks"].items():
            actual = tiles.get(coord_key)
            record(f"tile_{coord_key}", actual == expected_block, expected_block, actual)

    if "max_enemies" in oracle:
        actual = int(state.get("enemies", 0))
        record("max_enemies", actual <= int(oracle["max_enemies"]), oracle["max_enemies"], actual)

    return ok, checks


@dataclass
class MindustryConfig:
    jar_path: Path = DEFAULT_JAR
    work_dir: Path = DEFAULT_JAR.parent
    map_name: str = "Glacier"
    mode: str = "survival"
    max_heap: str = "512M"
    port: int | None = None
    startup_timeout_s: float = 20.0


class MindustryGym:
    """Context-managed headless Mindustry server with live JS state hooks."""

    def __init__(self, cfg: MindustryConfig | None = None) -> None:
        self.cfg = cfg or MindustryConfig()
        self.proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str] = queue.Queue()
        self._reader: threading.Thread | None = None
        self.port: int = self.cfg.port or _free_port()

    def start(self) -> None:
        if not self.cfg.jar_path.is_file():
            raise FileNotFoundError(
                f"Mindustry server jar not found at {self.cfg.jar_path}. "
                "Download server-release.jar from Anuken/Mindustry releases."
            )
        self.cfg.work_dir.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            ["nice", "-n", "10", "java", f"-Xmx{self.cfg.max_heap}", "-jar", str(self.cfg.jar_path)],
            cwd=str(self.cfg.work_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._pump_stdout, daemon=True)
        self._reader.start()
        self._wait_for(r"Server loaded\.", timeout=self.cfg.startup_timeout_s)
        self.send_cmd(f"config port {self.port}")
        self.send_cmd(f"host {self.cfg.map_name} {self.cfg.mode}")
        self._wait_for(r"Opened a server on port", timeout=self.cfg.startup_timeout_s)

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write("exit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
        finally:
            self.proc = None

    def __enter__(self) -> "MindustryGym":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _pump_stdout(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            self._lines.put(line.rstrip("\n"))

    def _wait_for(self, pattern: str, timeout: float = 10.0) -> str:
        rx = re.compile(pattern)
        deadline = time.monotonic() + timeout
        recent: list[str] = []
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                line = self._lines.get(timeout=min(remaining, 0.25))
            except queue.Empty:
                if self.proc is not None and self.proc.poll() is not None:
                    raise RuntimeError(f"Mindustry exited early (rc={self.proc.returncode}); log={recent[-10:]}")
                continue
            recent.append(line)
            if rx.search(line):
                return line
        raise TimeoutError(f"Timed out waiting for {pattern!r}; tail={recent[-10:]}")

    def send_cmd(self, cmd: str) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("Mindustry server is not running")
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def run_js_json(self, js_expr_returning_obj: str, timeout: float = 8.0) -> dict[str, Any]:
        """Run a JS snippet on the server returning a JSON-serializable object."""
        # Single-line wrapper printing HELIX_JSON:<json>
        wrapper = (
            f"var __r = (function(){{ {js_expr_returning_obj} }})(); "
            f"print('{STATE_MARKER}' + JSON.stringify(__r));"
        )
        self.send_cmd("js " + wrapper)
        line = self._wait_for(re.escape(STATE_MARKER), timeout=timeout)
        clean = re.sub(r"\x1b\[[0-9;]*m", "", line)
        payload = clean.split(STATE_MARKER, 1)[1].lstrip()
        obj, _ = json.JSONDecoder().raw_decode(payload)
        return obj

    def query_state(self, tile_coords: list[tuple[int, int]] | None = None) -> dict[str, Any]:
        """Snapshot live deterministic state from the headless Mindustry engine."""
        tiles_js = "[]"
        if tile_coords:
            tiles_js = json.dumps([[int(x), int(y)] for x, y in tile_coords])
        script = (
            "var core = Team.sharded.core(); "
            "var items = {}; "
            "if (core) { Vars.content.items().each(function(it){ var n = core.items.get(it); if (n > 0) items[it.name] = n; }); } "
            "var turrets=0, drills=0, conveyors=0, walls=0, total=0; "
            "var pProd=0, pNeed=0, pSatMin=1.0, pSeen=false; "
            "Team.sharded.data().buildings.each(function(b){ "
            "  total++; var bn = b.block.name; "
            "  if (b.block instanceof Turret) turrets++; "
            "  else if (b.block instanceof Drill) drills++; "
            "  else if (b.block instanceof Conveyor || bn.indexOf('conveyor')>=0) conveyors++; "
            "  else if (b.block instanceof Wall) walls++; "
            "  if (b.power && b.power.graph) { "
            "    pSeen=true; var g=b.power.graph; "
            "    pProd += g.getPowerProduced()*60; pNeed += g.getPowerNeeded()*60; "
            "    var s = g.getSatisfaction(); if (s < pSatMin) pSatMin = s; "
            "  } "
            "}); "
            f"var reqTiles = {tiles_js}; var tmap = {{}}; "
            "for (var i=0;i<reqTiles.length;i++){ var tc=reqTiles[i]; var t=Vars.world.tile(tc[0],tc[1]); "
            "  tmap[tc[0]+','+tc[1]] = t ? t.block().name : 'oob'; } "
            "return { "
            "  map: Vars.state.map ? Vars.state.map.name() : '', "
            "  wave: Vars.state.wave, "
            "  enemies: Vars.state.enemies, "
            "  game_over: Vars.state.gameOver, "
            "  tick: Vars.state.tick, "
            "  world_w: Vars.world.width(), "
            "  world_h: Vars.world.height(), "
            "  core_x: core ? core.tileX() : -1, "
            "  core_y: core ? core.tileY() : -1, "
            "  core_hp: core ? core.health : 0, "
            "  core_max_hp: core ? core.maxHealth : 0, "
            "  core_items: items, "
            "  turret_count: turrets, "
            "  drill_count: drills, "
            "  conveyor_count: conveyors, "
            "  wall_count: walls, "
            "  buildings_total: total, "
            "  power_produced: Math.round(pProd*100)/100, "
            "  power_needed: Math.round(pNeed*100)/100, "
            "  power_satisfaction: pSeen ? Math.round(pSatMin*1000)/1000 : 1.0, "
            "  tiles: tmap "
            "};"
        )
        st = self.run_js_json(script)
        st["host_ts"] = time.time()
        return st

    def place_block(self, x: int, y: int, block_name: str, rotation: int = 0) -> dict[str, Any]:
        """Place a block deterministically on tile (x, y) for micro-task setup/testing."""
        script = (
            f"var t = Vars.world.tile({int(x)}, {int(y)}); "
            f"var b = Vars.content.block('{block_name}'); "
            "if (!t || !b) return {ok:false, reason:'bad_tile_or_block'}; "
            f"t.setNet(b, Team.sharded, {int(rotation)}); "
            "return {ok:true, block: t.block().name, x: t.x, y: t.y};"
        )
        return self.run_js_json(script)

    def remove_block(self, x: int, y: int) -> dict[str, Any]:
        script = (
            f"var t = Vars.world.tile({int(x)}, {int(y)}); "
            "if (!t) return {ok:false}; "
            "t.setNet(Blocks.air, Team.derelict, 0); "
            "return {ok:true, block: t.block().name};"
        )
        return self.run_js_json(script)

    def trigger_wave(self) -> None:
        self.send_cmd("runwave")


def run_smoke_test() -> int:
    print(f"mindustry jar: {DEFAULT_JAR} (exists={DEFAULT_JAR.is_file()})")
    with MindustryGym() as gym:
        s0 = gym.query_state()
        print("initial state:", json.dumps(s0, indent=2))
        cx, cy = int(s0["core_x"]), int(s0["core_y"])
        # Place deterministic defense + economy micro-setup near core
        tx1, ty1 = cx + 6, cy
        tx2, ty2 = cx + 6, cy + 2
        tx3, ty3 = cx + 4, cy + 4
        r1 = gym.place_block(tx1, ty1, "duo")
        r2 = gym.place_block(tx2, ty2, "copper-wall")
        r3 = gym.place_block(tx3, ty3, "mechanical-drill")
        print("placed:", r1, r2, r3)
        time.sleep(0.3)
        s1 = gym.query_state(tile_coords=[(tx1, ty1), (tx2, ty2), (tx3, ty3)])
        print("post-place state:", json.dumps({
            "wave": s1["wave"],
            "turret_count": s1["turret_count"],
            "wall_count": s1["wall_count"],
            "drill_count": s1["drill_count"],
            "buildings_total": s1["buildings_total"],
            "tiles": s1["tiles"],
            "core_items_count": len(s1["core_items"]),
        }, indent=2))
        oracle = {
            "game_over": False,
            "min_turrets": s0["turret_count"] + 1,
            "min_walls": s0["wall_count"] + 1,
            "min_drills": s0["drill_count"] + 1,
            "tile_blocks": {
                f"{tx1},{ty1}": "duo",
                f"{tx2},{ty2}": "copper-wall",
                f"{tx3},{ty3}": "mechanical-drill",
            },
        }
        ok, checks = verify_mindustry_oracle(s1, oracle, prev_state=s0)
        reward = compute_grpo_reward(ok, steps=3, wall_time_s=0.3, escalations=0)
        print("oracle:", "PASS" if ok else "FAIL", json.dumps(checks))
        print("grpo_reward:", reward)
        return 0 if ok else 1


def _build_mindustry_episode_spec(ep_idx: int, seed: int, cx: int, cy: int, world_w: int, world_h: int) -> dict[str, Any]:
    """Construct a deterministic headless Mindustry micro-task episode spec."""
    rng = random.Random(seed * 1009 + ep_idx)
    families = [
        "defense_turret_line",
        "economy_drill_cluster",
        "power_grid_setup",
        "fortified_core_ring",
        "wave_readiness_check",
    ]
    family = families[ep_idx % len(families)]
    # Pick a clean offset near the core, strictly inside map bounds
    ox = rng.randint(4, 14) * (1 if (ep_idx % 2 == 0) else -1)
    oy = rng.randint(4, 14)

    def clamp_tile(tx: int, ty: int) -> tuple[int, int]:
        return max(4, min(world_w - 5, tx)), max(4, min(world_h - 5, ty))

    placements: list[tuple[int, int, str, int]] = []
    trigger_wave = False
    oracle: dict[str, Any] = {"game_over": False}

    if family == "defense_turret_line":
        turret = rng.choice(["duo", "scatter", "scorch"])
        wall = rng.choice(["copper-wall", "titanium-wall"])
        n_walls = rng.randint(2, 4)
        tx, ty = clamp_tile(cx + ox, cy + oy)
        placements.append((tx, ty, turret, 0))
        for k in range(n_walls):
            wx, wy = clamp_tile(tx + k, ty + 2)
            placements.append((wx, wy, wall, 0))
        oracle["min_turrets_delta"] = 1
        oracle["min_walls_delta"] = n_walls
        goal = f"Place {turret} turret and {n_walls} {wall} tiles near ({tx},{ty}) without losing core."
    elif family == "economy_drill_cluster":
        drill = rng.choice(["mechanical-drill", "pneumatic-drill"])
        n_conv = rng.randint(2, 4)
        dx, dy = clamp_tile(cx + ox, cy + oy)
        placements.append((dx, dy, drill, 0))
        for k in range(n_conv):
            kx, ky = clamp_tile(dx + 2 + k, dy)
            placements.append((kx, ky, "conveyor", 0))
        oracle["min_drills_delta"] = 1
        oracle["min_conveyors_delta"] = n_conv
        goal = f"Place {drill} and {n_conv}-tile conveyor line starting at ({dx},{dy})."
    elif family == "power_grid_setup":
        px, py = clamp_tile(cx + ox, cy + oy)
        placements.append((px, py, "solar-panel", 0))
        placements.append((clamp_tile(px + 2, py)[0], clamp_tile(px + 2, py)[1], "solar-panel", 0))
        placements.append((clamp_tile(px + 4, py)[0], clamp_tile(px + 4, py)[1], "solar-panel", 0))
        oracle["min_power_satisfaction"] = 1.0
        oracle["min_power_produced_delta"] = 5.0
        oracle["min_buildings_delta"] = 3
        goal = f"Deploy 3 solar-panel power generators near ({px},{py}) with 100% power satisfaction."
    elif family == "fortified_core_ring":
        turret = rng.choice(["duo", "scatter"])
        bx, by = clamp_tile(cx + ox, cy + oy)
        placements.append((bx, by, turret, 0))
        placements.append((clamp_tile(bx + 2, by)[0], clamp_tile(bx + 2, by)[1], "copper-wall", 0))
        placements.append((clamp_tile(bx + 4, by)[0], clamp_tile(bx + 4, by)[1], "mechanical-drill", 0))
        placements.append((clamp_tile(bx + 6, by)[0], clamp_tile(bx + 6, by)[1], "conveyor", 0))
        oracle["min_turrets_delta"] = 1
        oracle["min_walls_delta"] = 1
        oracle["min_drills_delta"] = 1
        oracle["min_conveyors_delta"] = 1
        goal = f"Deploy mixed defense+economy cluster ({turret}, copper-wall, mechanical-drill, conveyor) near ({bx},{by})."
    else:  # wave_readiness_check
        tx, ty = clamp_tile(cx + ox, cy + oy)
        placements.append((tx, ty, "duo", 0))
        placements.append((clamp_tile(tx + 1, ty + 2)[0], clamp_tile(tx + 1, ty + 2)[1], "copper-wall", 0))
        placements.append((clamp_tile(tx + 2, ty + 2)[0], clamp_tile(tx + 2, ty + 2)[1], "copper-wall", 0))
        trigger_wave = True
        oracle["min_turrets_delta"] = 1
        oracle["min_walls_delta"] = 2
        oracle["min_core_hp_ratio"] = 0.9
        oracle["min_wave_delta"] = 1
        goal = f"Fortify near ({tx},{ty}), trigger next wave, and keep core HP >= 90%."

    # Deduplicate tile coordinates defensively
    uniq: dict[tuple[int, int], tuple[int, int, str, int]] = {}
    for x, y, b, rot in placements:
        uniq[(x, y)] = (x, y, b, rot)
    dedup_placements = list(uniq.values())
    return {
        "episode_id": f"mindustry_{ep_idx:03d}_{family}",
        "family": family,
        "goal": goal,
        "placements": dedup_placements,
        "trigger_wave": trigger_wave,
        "oracle_spec": oracle,
    }


def generate_episodes_shard(
    out_path: Path,
    count: int = 50,
    seed: int = 42,
    map_name: str = "Glacier",
) -> dict[str, Any]:
    """Generate oracle-verified headless Mindustry episodes into a JSONL shard."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    episodes: list[dict[str, Any]] = []
    family_counts: dict[str, int] = {}
    oracle_pass = 0
    total_steps = 0

    with MindustryGym(MindustryConfig(map_name=map_name)) as gym:
        base_state = gym.query_state()
        cx, cy = int(base_state["core_x"]), int(base_state["core_y"])
        world_w, world_h = int(base_state["world_w"]), int(base_state["world_h"])

        for ep_idx in range(count):
            t0 = time.monotonic()
            spec = _build_mindustry_episode_spec(ep_idx, seed, cx, cy, world_w, world_h)
            placements: list[tuple[int, int, str, int]] = spec["placements"]
            coords = [(x, y) for x, y, _, _ in placements]

            # Clear target tiles first so each episode measures a clean delta
            for x, y in coords:
                gym.remove_block(x, y)
            s_start = gym.query_state(tile_coords=coords)
            steps: list[dict[str, Any]] = []
            placed_blocks: dict[str, str] = {}

            for step_idx, (x, y, block_name, rot) in enumerate(placements):
                res = gym.place_block(x, y, block_name, rotation=rot)
                steps.append({
                    "step_idx": step_idx,
                    "action": "place_block",
                    "x": x,
                    "y": y,
                    "block": block_name,
                    "rotation": rot,
                    "result": res,
                })
                if res.get("ok"):
                    placed_blocks[f"{x},{y}"] = str(res.get("block") or block_name)

            if spec["trigger_wave"]:
                gym.trigger_wave()
                steps.append({
                    "step_idx": len(steps),
                    "action": "trigger_wave",
                    "result": {"ok": True},
                })
                time.sleep(0.35)
            else:
                time.sleep(0.1)

            s_end = gym.query_state(tile_coords=coords)

            # Resolve relative oracle thresholds against s_start
            ospec = dict(spec["oracle_spec"])
            oracle: dict[str, Any] = {
                "game_over": ospec.get("game_over", False),
                "tile_blocks": {f"{x},{y}": b for x, y, b, _ in placements},
            }
            if "min_turrets_delta" in ospec:
                oracle["min_turrets"] = int(s_start["turret_count"]) + int(ospec["min_turrets_delta"])
            if "min_walls_delta" in ospec:
                oracle["min_walls"] = int(s_start["wall_count"]) + int(ospec["min_walls_delta"])
            if "min_drills_delta" in ospec:
                oracle["min_drills"] = int(s_start["drill_count"]) + int(ospec["min_drills_delta"])
            if "min_conveyors_delta" in ospec:
                oracle["min_conveyors"] = int(s_start["conveyor_count"]) + int(ospec["min_conveyors_delta"])
            if "min_buildings_delta" in ospec:
                oracle["min_buildings_total"] = int(s_start["buildings_total"]) + int(ospec["min_buildings_delta"])
            if "min_power_satisfaction" in ospec:
                oracle["min_power_satisfaction"] = float(ospec["min_power_satisfaction"])
            if "min_power_produced_delta" in ospec:
                oracle["min_power_produced"] = round(float(s_start["power_produced"]) + float(ospec["min_power_produced_delta"]), 2)
            if "min_core_hp_ratio" in ospec:
                oracle["min_core_hp_ratio"] = float(ospec["min_core_hp_ratio"])
            if "min_wave_delta" in ospec:
                oracle["min_wave"] = int(s_start["wave"]) + int(ospec["min_wave_delta"])

            ok, checks = verify_mindustry_oracle(s_end, oracle, prev_state=s_start)
            wall_s = round(time.monotonic() - t0, 4)
            reward = compute_grpo_reward(ok, steps=len(steps), wall_time_s=wall_s, escalations=0)
            rates = compute_items_per_sec(s_start, s_end)

            # Cleanup placed tiles after episode so the map stays bounded/clean
            for x, y in coords:
                gym.remove_block(x, y)

            ep = {
                "schema_version": "helix-mindustry-v1",
                "provenance": "mindustry_headless_hook",
                "episode_id": spec["episode_id"],
                "family": spec["family"],
                "map": map_name,
                "goal": spec["goal"],
                "steps": steps,
                "num_steps": len(steps),
                "initial_state": {
                    "wave": s_start["wave"],
                    "tick": s_start["tick"],
                    "core_hp": s_start["core_hp"],
                    "core_items": s_start["core_items"],
                    "buildings_total": s_start["buildings_total"],
                },
                "final_state": {
                    "wave": s_end["wave"],
                    "tick": s_end["tick"],
                    "enemies": s_end["enemies"],
                    "game_over": s_end["game_over"],
                    "core_hp": s_end["core_hp"],
                    "core_max_hp": s_end["core_max_hp"],
                    "core_items": s_end["core_items"],
                    "turret_count": s_end["turret_count"],
                    "drill_count": s_end["drill_count"],
                    "conveyor_count": s_end["conveyor_count"],
                    "wall_count": s_end["wall_count"],
                    "buildings_total": s_end["buildings_total"],
                    "power_produced": s_end["power_produced"],
                    "power_needed": s_end["power_needed"],
                    "power_satisfaction": s_end["power_satisfaction"],
                    "tiles": s_end["tiles"],
                },
                "items_per_sec": rates,
                "oracle": oracle,
                "oracle_verified": ok,
                "oracle_checks": checks,
                "grpo_reward": reward,
                "wall_time_s": wall_s,
            }
            episodes.append(ep)
            family_counts[spec["family"]] = family_counts.get(spec["family"], 0) + 1
            if ok:
                oracle_pass += 1
            total_steps += len(steps)
            if (ep_idx + 1) % 10 == 0 or ep_idx == 0:
                print(
                    f"[mindustry {ep_idx+1:02d}/{count}] {spec['episode_id']}: "
                    f"steps={len(steps)} oracle={'PASS' if ok else 'FAIL'} reward={reward:.4f} wave={s_end['wave']}",
                    flush=True,
                )

    with out_path.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep) + "\n")

    summary = {
        "schema_version": "helix-mindustry-v1",
        "provenance": "mindustry_headless_hook",
        "map": map_name,
        "output_path": str(out_path),
        "output_bytes": out_path.stat().st_size,
        "num_episodes": len(episodes),
        "oracle_pass_count": oracle_pass,
        "total_steps": total_steps,
        "mean_steps_per_episode": round(total_steps / max(len(episodes), 1), 2),
        "mean_reward": round(sum(e["grpo_reward"] for e in episodes) / max(len(episodes), 1), 4),
        "family_counts": family_counts,
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless Mindustry Gym hook")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--generate-episodes", action="store_true")
    ap.add_argument("--out", type=Path, default=SCRIPT_DIR / "data" / "stage_b_shards" / "mindustry_000.jsonl")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--map", type=str, default="Glacier")
    args = ap.parse_args()
    if args.smoke_test:
        return run_smoke_test()
    if args.generate_episodes:
        summary = generate_episodes_shard(args.out, count=args.count, seed=args.seed, map_name=args.map)
        print("\n=== MINDUSTRY SHARD SUMMARY ===")
        print(json.dumps(summary, indent=2))
        return 0 if summary["oracle_pass_count"] == summary["num_episodes"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
