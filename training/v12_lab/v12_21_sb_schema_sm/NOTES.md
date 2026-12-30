# v12_21_sb_schema_sm — Stage B `$S0..$S7` Desktop Trajectory State Machine Schema

- **Job:** `v12_21_sb_schema_sm` (category `executioner v12_lab / stage_b_jury`, `$0 CU` CPU-only)
- **Date:** 2026-12-22
- **Deliverables:** `sb_schema_sm.py` (module, stdlib-only), `test_module.py` (80 unittest tests), `metrics.json`, this file.
- **Result:** `80/80` tests PASS, exit `0`, wall `~0.03 s` on CPU (limit `<10 s`). Schema version `sb-sm-v1`.

---

## 1. Design

A Stage B trajectory is a chain of typed steps, each recording one transition
`state --action--> next_state`, validated against an explicit allowlist relation
`ALLOWED_TRANSITIONS`. Anything outside the relation raises `InvalidTransitionError`.

### States (8)

| State | Name | Role |
|---|---|---|
| `$S0` | INIT | Trajectory created; goal/checklist loaded, no frame observed (unique entry) |
| `$S1` | OBSERVE | Viewport frame(s) ingested; screen state refreshed |
| `$S2` | PLAN | Checklist item selected, target grounded, action chosen |
| `$S3` | ACT | One typed motor action dispatched |
| `$S4` | VERIFY | Post-action frame captured; **Jury** checks the post-condition |
| `$S5` | RECOVER | Post-condition failed; retry/backtrack (DAgger-style) |
| `$S6` | FINISH | Terminal success (oracle passed) |
| `$S7` | ABORT | Terminal failure (budget exhausted / unrecoverable) |

### Typed actions (9)

`click`, `double_click`, `type`, `hotkey`, `drag`, `scroll` (motor) + `wait`, `finish`, `abort`.
Each is a frozen, validated dataclass; pointer coords use the schema.py `norm_0_1000`
space; `HotkeyAction.hid_bitmask` reproduces the schema.py uint16 HID layout
(e.g. `CTRL+S = (1<<7)|(1<<2) = 132`).

### Allowed transitions (28 of 72 state-action pairs; 32 of 576 triples)

```
$S0 INIT    wait→{$S1}            finish→{$S6}   abort→{$S7}
$S1 OBSERVE wait→{$S1,$S2}        finish→{$S6}   abort→{$S7}
$S2 PLAN    wait→{$S1}  <motor>→{$S3}  finish→{$S6}  abort→{$S7}
$S3 ACT     wait→{$S4}            abort→{$S7}
$S4 VERIFY  wait→{$S4,$S2,$S5}    finish→{$S6}   abort→{$S7}
$S5 RECOVER wait→{$S1,$S2}  <motor>→{$S3}  abort→{$S7}
$S6/$S7     terminal — no outgoing edges
<motor> = click | double_click | type | hotkey | drag | scroll
```

Discipline encoded: motor actions only from `$S2`/`$S5`, always landing in `$S3`;
every actuation must pass `$S3 --wait--> $S4` (Jury verifies before anything else);
Jury verdicts are the `$S4` exit edge (`$S4`=pending, `$S2`=pass, `$S5`=fail);
`finish`/`abort` are the only edges into terminals; all failures route through `$S5`.

Trajectory-level invariants: non-empty steps, contiguous `step_idx` from 0,
non-decreasing `timestamp_ms`, first state `$S0`, chained `next_state == state`,
no early terminal, final step terminal, and entries into `$S5` ≤ `max_escalations`
(default 3).

## 2. Formulas & measured metrics

- Pair density: `28 / (8 states × 9 kinds) = 28/72 = 0.3889`.
- Triple count: `Σ |ALLOWED_TRANSITIONS[(s,a)]| = 32` of `8² × 9 = 576` possible;
  forbidden `= 576 − 32 = 544` — **all 544 verified rejected** exhaustively.
- Escalation count of a trajectory: `esc(traj) = #{steps i : next_state_i = $S5}`;
  valid iff `esc(traj) ≤ max_escalations`.
- Canonical serialization: `json.dumps(obj, sort_keys=True, separators=(",",":"), ensure_ascii=False)`
  → round-trip is **byte-identical** (`max_roundtrip_error = 0.0`).
- Latency (63-step trajectory, 300 reps, CPU): validate `p50 = 0.0052 ms`,
  `p95 = 0.0054 ms`; serialize-to-JSONL `p50 = 0.078 ms`, `p95 = 0.085 ms`.
- Serialized size: `161.67 bytes/step` avg over 36 steps (3 trajectories).
- `param_count = 0` (pure schema, no learned parameters).

Full numbers in `metrics.json` (`key_metrics`).

## 3. Findings

1. **Exhaustive verification is cheap and total.** The full 576-case
   `(from, action, to)` matrix is checked in ~ms; acceptance matches the allowlist
   exactly (32 accept / 544 strict `InvalidTransitionError` rejections), at both the
   `validate_transition` level and the `TrajectoryStep` constructor level.
2. **The table has no dead ends.** BFS from `$S0` reaches all 8 states, and every
   non-terminal state can still reach a terminal — the schema cannot strand a
   trajectory mid-flight.
3. **Structure theorems hold by construction** (tested as table scans): motor
   actions only originate at `$S2`/`$S5` and always land in `$S3`; only
   `finish`/`abort` enter `$S6`/`$S7`; `$S3` permits no motor chaining.
4. **Strict deserialization pays off.** Unknown/missing keys at action, step, and
   trajectory level, unknown action kinds, bad `schema_version`, malformed JSON,
   and invalid transitions inside JSONL are all rejected with line-numbered
   `TrajectoryValidationError`s — corrupted packs fail loudly, never silently.
5. **`save_jsonl` validates all records before opening the file**, so a bad
   trajectory never leaves a partial pack behind.

## 4. Leakage / determinism

No GT or eval data is read by any delivered code (`param_count = 0`; nothing is
trained or scored). All test trajectories are hand-authored inline; the read-only
`foveafocus_v10_per_sample.jsonl` reference was used for format context only.
No train/test split exists because no estimator is fit. Tests use no randomness,
no network, fixed timestamps, and confine all file I/O to the job directory
(`_tmp_test_artifacts/`, removed after the run).

## 5. Recommendation for `v12`

1. **Adopt `sb-sm-v1` as the single Stage B trajectory backbone** for
   `v12_22_sb_jury_verifier`, `v12_23_sb_traj_packer`, `v12_24_sb_synth_gui_env`,
   and `v12_25_sb_credit_assign` — import `sb_schema_sm.py`, do not re-define
   states/actions per job.
2. **Keep the Jury gate hard:** every motor action must transit `$S4 VERIFY`
   before the next decision; encode verdicts as `$S4` exit edges (`$S2` pass /
   `$S5` fail / `$S4` pending). If `v12_22` needs richer verdict payloads, add an
   optional `verdict` field to `TrajectoryStep` rather than new states.
3. **Enforce the escalation budget at generation time** in `v12_24` (default
   `max_escalations = 3`); the schema already rejects over-budget packs.
4. **Credit assignment (`v12_25`) can key on state semantics:** entries into `$S5`
   are recovery events, `$S4→$S2` edges are Jury-confirmed progress, `$S6`/`$S7`
   are episode outcomes — all directly countable from validated JSONL.
5. **Alignment to keep:** `norm_0_1000` coords and the HID bitmask layout match
   `schema.py` (`helix-exec-v1`), so Stage B packs can be joined with Stage A
   step records without coordinate conversion.
