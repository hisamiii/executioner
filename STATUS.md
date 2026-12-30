# Executioner Status (live working state)

- **repo:** `.` (NOT git). Full history: [STATUS-HISTORY.md](STATUS-HISTORY.md), older `v0..v8`: [STATUS_ARCHIVE_2026_12.md](STATUS_ARCHIVE_2026_12.md). Research: [executioner.md](file://<home>/.local/share/seimei/research/executioner.md).
- **current focus:** Stage A 1-step pointer grounding (`LFM3-VL-2B` Loom/HRX, `14.87 ms` p50). Do NOT touch `runtime/`, Stage B, or Stage C until Stage A reaches `60-70%` `ScreenSpot-Pro`.
- **active best (`v10_grpo`, zero-leakage):**
  - Pipeline `2,853` (`fused_local`): **`40.80%` Pro** (`645/1581`) / **`87.42%` v2** (`1112/1272`).
  - Untouched `final_test` (`fused_local`): **`40.65%` Pro** (`585/1439`) / **`87.47%` v2**.
  - Standalone `eval_stage_a.py` (`--use-local-3x3`, `2,853`): **`40.16%` Pro** / **`88.05%` v2**.
  - Checkpoints SHA256-verified in `training/results/stage_a_v10/` and on `<remote-staging>/executioner/stage_a_v10/`.
- **latest run (`v11_datamaxx` no-teacher, REGRESSION - kept off default):**
  - `v11 SFT` (`opt=0830`, peak micro-val was `opt=0420` `41.55%` Pro): `36.05%` Pro / `84.04%` v2 (`-4.75pp / -3.38pp` vs `v10_grpo`).
  - `v11 GRPO`: `35.04%` Pro / `83.88%` v2 (`-5.76pp / -3.54pp` vs `v10_grpo`). Artifacts SHA256-verified in `training/results/stage_a_v11/`.
- **staged data:** `<remote-staging>/executioner/raw_desktop/` (`310.55 GB`, 15 MD5-verified archives: `GUI-360`, `OS-Atlas`, `Aria-UI`, `Aguvis`, `ShowUI`, `UGround v1 s00..s04`).
- **v12 `70%+` readiness (2026-12-25, STRICT `GO`):**
  - Passed 12-stage iterative 6-plane adversarial disassembly (`12 P0 -> 5 P0 -> 2 P0 -> 1 P0 -> 1 P0 -> 0 P0 / 0 P1` **`GO`**): [EXEC_AUDIT_6PLANE_R6_GO.md](docs/EXEC_AUDIT_6PLANE_R6_GO.md), **`355 passed, 3 skipped, 0 failed`** (`peak RSS 984.2 MiB`), `7/7` `training/v12/` modules `100%` wired live, `108/108` BF16/FP16/FP32 no-autocast head matrix green, `ModelEMA` persistent-only export verified (`max_tol=0.0`, `strict=True`).
  - Launch recipe (`[G4-1]`, `[G4-2]`, `[H100-1]`, `[EVAL-1A/B/C]` all verified & HBM-preflighted): [EXEC_70PLUS_SEARCH_R2.md](docs/EXEC_70PLUS_SEARCH_R2.md) — ready for user approval to launch GPU run.
- **handed-off VMs (NEVER touch/exec/stop):**
  - `<colab-vm>` (`<colab-vm-id>`, 2026-12-22) -> `<handoff>` (`<handoff>`).
  - `<colab-vm>` (`<colab-vm-id>`, 2026-12-24 16:51 CET) -> `<handoff>` (`<handoff>`).
