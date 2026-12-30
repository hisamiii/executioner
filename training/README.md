# Helix-Desktop Executioner Track B (`training/`)

Step 1 Coherency Gate prep: procedural headless browser trace generator, real validated sample shard, headless Mindustry state-hook gym, 50-task deterministic eval suite, and Colab-ready `LFM3-VL-2B` Executioner bf16 training harness.

All artifacts live inside `./training/`. Zero local `8060S` GPU usage and zero live desktop input injection.

## 1. Local Environment Audit (`flowz13`, CPU-only)
- Python venv: `training/.venv` (Python `3.13.17`, `torch 2.16.0+cpu`, `cuda=False`, `numpy 2.5.5`, `pillow 13.0.0`, `pytest 9.2.0`, `websockets 17.4`).
- Headless browser: **Mozilla Firefox `158.0.1`** with native WebDriver BiDi (`--headless --no-remote --remote-debugging-port=0`, isolated temp profile, `1280x720`, `devicePixelRatio=1.0`). No Chromium / Playwright binary installed locally (`--backend cdp` is reserved as an adapter stub for Chromium hosts).
- AT-SPI: `gi.repository.Atspi 2.0` importable (unused here because all UIs run strictly inside isolated headless Firefox).
- Java / Mindustry: OpenJDK `21.0.12.1` (Temurin) + official `Anuken/Mindustry` `v160.8` `server-release.jar` (`19M`, SHA256 recorded in `training/mindustry/server-release.jar.sha256`).
- Primary binary `LFM3-VL-2B` specs read directly from `models/LFM3-VL-2B-Q4_K_M.gguf` and `models/mmproj-LFM3-VL-2B-F16.gguf`:
  - LLM: `d_model=2048`, `n_layers=24` (`13` shortconv `k=7`, `5` SWA-256, `6` global attn), `n_heads=16`, `n_kv_heads=4`, `head_dim=128`, `ffn_dim=7680`.
  - Vision: `vis_dim=1024`, `vis_ffn_dim=2560`, `vis_layers=14` (`8` conv2d + `6` GQA attn), `vis_heads=16`, `vis_kv_heads=8`, `patch_size=16`, `spatial_merge=2` (`32x32` px per merged token), `proj_dim=2048`.

## 2. Files Created
- [schema.py](training/schema.py): unified `helix-exec-v1` schema, validator, `32px` / `32`-token Loom alignment (`32/64/96/128/208`), HID 16-bit mask codec, `0-1000` <-> pixel conversion helpers, and ToS-clean provenance allowlist (`mistral-5-flash` `0-1000` + `reasoning_effort="low"` + `max_tokens=4096`; `deepseek-v4-1-flash-1017` checklists).
- `ui_apps/`: realistic multi-app desktop/browser HTML UIs (`index.html`, `forms_app.html`, `table_app.html`, `ide_app.html`, `settings_app.html`, `app.css`, `helix_bridge.js`) with nested menus, overlapping modals, drag sliders, split-pane drag, dense 24-row table with `22x22` icon buttons, and irreversible-click traps.
- [gen_procedural_traces.py](training/gen_procedural_traces.py): headless Firefox WebDriver BiDi trace generator with real pixel-diff dirty crops, passive DOM ground-truth bboxes, DAgger perturbations (simulated misclick -> `px_changed_pct==0.0` -> `retry`; popup interruption -> `backtrack` + input re-focus), and end-state oracle checks.
- [mindustry_gym.py](training/mindustry_gym.py): context-managed headless Mindustry server launcher (`cwd` pinned inside `training/mindustry/`, `-Xmx512M`, ephemeral port) using Rhino `js` state hooks for waves, core items & items/sec, power satisfaction, building counts, tile blocks, and `SPEC.md` GRPO reward computation.
- [build_eval_suite.py](training/build_eval_suite.py) + [eval_suite_50.json](training/eval_suite_50.json) + [eval_runner.py](training/eval_runner.py): 50 hard tasks (`35` multi-step desktop/browser workflows + `15` Mindustry micro-tasks, `16` irreversible escalation traps) with deterministic pass/fail oracles and step/escalation counters.
- [train_executioner.py](training/train_executioner.py): Colab-ready bf16 PyTorch trainer implementing `pointer_attn` + sub-patch `(dx, dy)` MLP, `mouse_delta`, 16-bit `hid_bitmask`, `type_slot($S0..$S7)`, `state_transition`, 23-dim continuous proprioceptive motor history projection, and optional `K=2` `<ACT_2>` chunk head. Enforces zero per-step `.item()`/`.cpu()`/`.numpy()` sync calls inside `train_step()`/`compute_executioner_loss()` and a non-lowerable `STRICT_MFU_FLOOR = 0.25`.
- [STAGE_A_DATA.md](training/STAGE_A_DATA.md) + [stage_a_data.py](training/stage_a_data.py): live-verified `LiquidAI/LFM3-VL-2B` + open HF grounding dataset schemas, streaming loaders, static XLA shapes (`512x416 -> 208` merged patches), and SHA256/dHash/filename/source zero-leakage guard.
- [merge_and_export.py](training/merge_and_export.py) + [eval_stage_a.py](training/eval_stage_a.py) + [run_stage_a_colab.sh](training/run_stage_a_colab.sh): LoRA merge + `< 1e-3` forward parity check, FP16 action head export, ScreenSpot-v2 (`>=75%`) / ScreenSpot-Pro (`>=40%`, `<25px` tiny-icon & per-app breakdown) eval harness, and turnkey Colab TPU v6e-1 / A100 launcher.
- [tests/test_training_suite.py](training/tests/test_training_suite.py): CPU-only pytest checks covering schema, generated shard, Mindustry oracle, 50-task eval suite, stale path absence, Stage A normalizers, zero-leakage dedup guard, LoRA merge parity, AST zero host-sync check, strict MFU floor, `K=2` shapes/gradients, and `eval_stage_a` scoring math.

## 3. Verified Local Results
### Sample Shard (`data/sample_shard_000/`, `15M`)
- Trajectories: **`20/20` oracle PASS**, **`0` schema validation errors**
- Total steps: **`404`** (mean `20.2`, min `18`, max `23`)
- Visual delta split: `240` keyframes (`208` tok) / `164` dirty crops (`32`: `111`, `64`: `26`, `96`: `26`, `128`: `1`); mean `px_changed_pct`: `16.036%`
- DAgger recovery events: **`19`** (`10` `simulated_misclick` with `px_changed_pct == 0.0` -> `10` `retry`; `9` `popup_interruption` -> `9` `backtrack`)
- Tiny targets (`min(w, h) < 25px`): **`216`** steps
- Transitions: `stay=180`, `advance_checklist=185`, `retry=10`, `backtrack=9`, `escalate=10`, `done=10`

### Headless Mindustry Smoke Test (`mindustry_gym.py --smoke-test`)
- Loaded `Glacier` (`150x250`, `core=(81,26)`, `core_hp=6000`, `copper=200`, `wave=1`, `game_over=false`)
- Placed `duo` at `(87,26)`, `copper-wall` at `(87,28)`, `mechanical-drill` at `(85,30)`
- Post-place snapshot verified `turret_count=1`, `wall_count=1`, `drill_count=1`, `buildings_total=4`, exact `tile_blocks` match -> **`oracle: PASS`**, `grpo_reward=0.964`

### 50-Task Eval Runner (`eval_runner.py --self-test`)
- **`50/50` pass** (`desktop_pass=35/35`, `mindustry_pass=15/15`, `escalation_trap_pass=16/16`, `mean_steps=20.8`, `mean_auto_steps_before_esc=20.48`, `mean_grpo_reward=0.732`)
- Negative escalation-trap test (un-escalated trap fails strictly): **PASS**

### Training Harness CPU Dry-Run (`train_executioner.py --dry-run`)
- Synthetic `K=2`, `6` steps, `bs=4`, `bf16=true`: `losses=[19.67887, 20.75154, 14.05819]`, `finite_grad_params=66`, `total_params=1928262`, `elapsed_s=0.426`, `mfu_preflight=skipped_cpu_dry_run`

### Pytest (`pytest -v training/tests/test_training_suite.py`)
- **`12 passed in 1.60s`** (100% pass rate)

## 4. Ready-to-Run Colab Commands
Upload `training/` (or your full generated shards under `training/data/`).

**Colab A100 (CUDA bf16, strict MFU gate >= 0.25):**
```bash
python3 training/train_executioner.py \
  --device cuda --hw-profile a100 --mfu-gate 0.25 \
  --data-jsonl training/data/sample_shard_000/trajectories.jsonl \
  --chunk-k 2 --batch-size 16 --steps 500 --log-every 25
```

**Colab TPU v6e-1 (`torch_xla` bf16, zero per-step host sync):**
```bash
python3 training/train_executioner.py \
  --device xla --hw-profile tpu_v6e --mfu-gate 0.25 \
  --data-jsonl training/data/sample_shard_000/trajectories.jsonl \
  --chunk-k 2 --batch-size 32 --steps 500 --log-every 25
```

**Note on backbone weights for real Step 1 FT:** `train_executioner.py` currently includes `MiniTransformerBlock` as the self-contained mock backbone for dry-runs and shape/gradient verification; swap in `LiquidAI/LFM3-VL-2B` (and `Qwen3.5-2B` for the Step 1 head-to-head) vision+LLM hidden states on Colab while keeping `ExecutionerActionHeads`, `MotorHistoryEncoder`, loss, and preflight MFU gate unchanged.
