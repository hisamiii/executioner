# v12 A/B Run Configs for Colab (cat2, 2026-12-23)

Branch: `fix/v12-cross-integration-f1-f5` @ `2635bca` (F1-F5 fixes `b612bcb`, observability `1fbe049`, on-path smoke `2635bca`).
Venue: Colab (the `/content` infrastructure, stage-A bbox packs and the LiquidAI/LFM3-VL-2B base model exist there; none of them exist locally post-cleanup).

## Baseline (control)

Standard stage-A GRPO training config with **all v12 keys absent** (every flag defaults OFF).
Off-path behavior is bit-identical to pre-fix code (verified by before/after probe + exact-key-set
regression test), so this baseline is directly comparable to cat4's validated numbers.

```json
{}
```

## Treatment (all four integrations on, per the accepted smoke recipe)

```json
{
  "use_subpatch_offset": 1,
  "subpatch_offset_hidden": 128,
  "subpatch_gate_mode": "soft",
  "subpatch_gate_topk": 3,
  "use_uncertainty_cal": 1,
  "uncertainty_loss_weight": 0.1,
  "uncertainty_query_dim": 0,
  "grpo_use_tiny_iou_shaper": true,
  "grpo_tiny_iou_gate_to_tiny": true,
  "grpo_use_aepo_adv_norm": true,
  "grpo_aepo_dynamic_kl": true,
  "grpo_chained_frac": 0.0
}
```

Rationale for each non-obvious key:
- `subpatch_gate_mode="soft"`: the "hard" gate gives zero gradient on misses (cold-start dead zone).
- `grpo_tiny_iou_gate_to_tiny=true`: keeps legacy rewards for large boxes and avoids the F7 silent
  GUI-G2 reward override; if running the shaper globally instead, set `grpo_use_gui_g2=false` explicitly.
- `grpo_chained_frac=0.0`: isolates the treatment from the F7 reward-scale mixing (shaper-scale vs
  legacy chained-scale rewards blended 50/50 within groups at the 0.25 default). A follow-up A/B-2
  with `grpo_chained_frac=0.25` can measure that mixing effect separately.
- `grpo_aepo_dynamic_kl=true`: controller init beta = `grpo_beta_kl` (default 0.02), bounds default
  [0.0, 0.5]; `compute_grpo_loss` fails closed if the controller is missing (it is wired at training
  start on this branch).

## Data

bbox-annotated packs only. The F3 uncertainty aux loss is fail-closed and raises ValueError if a
batch lacks `pointer_idx` / `target_bbox_norm1000` (point-only rows); the standard rlvr_grpo path
already filters to bbox-only packs.

## Evaluation and comparison

Evaluate both runs with cat4's protocol (`bounded_eval.py --strategies baseline,two_pass`) and
compare against cat4's validated baseline: **single-pass 13.54%, two_pass 38.08%**.

## Observability (what to watch in the logs)

- Startup: `[v12] effective flags: ...` line must show every treatment flag true and `controller=yes`.
- Periodic progress log: `unc_total` (F3 aux loss) and `grpo_kl_beta` (controller beta) are tracked
  and printed when the flags are on; both are absent when flags are off (flags-off logging unchanged).
- Success signals seen in the CPU on-path smoke (`v12_lab/cat2_v12_onpath_smoke.py`, PASS):
  subpatch_xy leaves the 0.5 zero-init constant, p_hit moves off 0.5, beta adapts within [0.0, 0.5].

## Known open items (out of scope for this A/B)

F6-F19 from `V12_CROSS_INTEGRATION_REVIEW.md` remain open (stage-1 shaper bypass, GUI-G2 override
semantics, warm-start key-drop guard for the new heads, etc.). The warm-start guard (F17) matters
if the treatment run warm-starts from a legacy checkpoint: `subpatch_mlp.*` weights would be silently
dropped under `strict_heads=False` -- prefer fresh init or add the guard first.
