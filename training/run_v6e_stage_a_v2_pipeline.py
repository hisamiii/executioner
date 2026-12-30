#!/usr/bin/env python3
"""End-to-end Stage A SFT & RLVR GRPO Pipeline CLI.

Modularized into training/stage_a/ (0-cycle DAG):
  data_ingest, hbm_preflight, export -> eval_batched -> train_loop -> pipeline CLI
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from optim_and_losses import (  # noqa: F401,E402
    HardFocusGroundingLoss,
    SimCCAuxHead,
    TrueRho1ReferenceScorer,
)
from run_v6e_stage_a_v2 import (  # noqa: F401,E402
    AC_MODES,
    ModelEMA,
    _apply_selective_ac_mode,
    _cosine_lr,
    _maybe_enable_activation_checkpointing,
    _select_device,
    _sync_device,
    apply_lr_scale,
    apply_stage_a_v2_compile,
    build_v2_optimizer,
    clear_shared_prefix_specs,
    compute_grounding_step_loss_v4,
    forward_k_packed_bundle,
    load_warm_start_bundle,
)
from stage_a.data_ingest import *  # noqa: F401,F403,E402
from stage_a.data_ingest import _download_hf_json_if_missing, _leakage_index_signature, _pil_to_u8_chw, _range_fetch_and_encode_member, _validate_aria_ui_json_filenames  # noqa: F401,E402
from stage_a.hbm_preflight import *  # noqa: F401,F403,E402
from stage_a.export import *  # noqa: F401,F403,E402
from stage_a.export import _export_from_cpu_dicts  # noqa: F401,E402
from stage_a.eval_batched import *  # noqa: F401,F403,E402
from stage_a.eval_batched import _decode_batch_rich_preds  # noqa: F401,E402
from stage_a.train_loop import *  # noqa: F401,F403,E402
from stage_a.train_loop import _make_fresh_v2_bundle, _train_run  # noqa: F401,E402
from stage_a.data_types import DATA_PRESETS, HF_REPOS, STAGE1_PRESET_NAMES  # noqa: F401,E402
from stage_a.geometry import get_stage_a_v2_geometry, is_stage1_preset  # noqa: F401,E402
from stage_a.leakage import (  # noqa: F401,E402
    LeakageGuardReport,
    ZeroLeakageIndex,
    assert_zero_leakage,
    split_micro_val_and_final_test,
)
from stage_a.prefetch import (  # noqa: F401,E402
    MultiQueryPack,
    ThreadedMultiqueryPrefetcher,
    compute_pack_sampling_weights,
    repack_packs_spatially,
)
from train_executioner import STRICT_MFU_FLOOR  # noqa: F401,E402
from v12.aepo_reward import AEPOConfig  # noqa: F401,E402
from v12.data_filter import V12SamplingMixConfig  # noqa: F401,E402
from v12.v12_config import (  # noqa: F401,E402
    V12GRPOConfig,
    V12SFTConfig,
    v12_grpo_preset,
    v12_sft_preset,
    validate_v12_config,
)

def _v4_cfg_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Canonical Stage A v4/v5/v6/RLVR v2/v12 config flags propagated to preflight, sweep, and winner configs."""
    explicit_dests: set[str] = set(getattr(args, "_explicit_dests", set()))
    # v12 P0-5 fix: do NOT silently zero stage1_multiscale_prob or hard_neg_prob when fovea_warp_prob > 0!
    default_s1_ms = float(getattr(args, "stage1_multiscale_prob", 0.50))
    default_hn = float(getattr(args, "hard_neg_prob", 0.35))
    return {
        "stage1_multiscale_prob": default_s1_ms,
        "stage1_m1008_zoom_prob": float(getattr(args, "stage1_m1008_zoom_prob", 0.0)),
        "use_present_head": bool(getattr(args, "use_present_head", True)),
        "present_hidden": int(getattr(args, "present_hidden", 256)),
        "pointer_dim": int(getattr(args, "pointer_dim", 256)),
        "pointer_num_heads": int(getattr(args, "pointer_num_heads", 1)),
        "stage1_preset": str(getattr(args, "stage1_preset", "stage1")),
        "present_bce_weight": float(getattr(args, "present_bce_weight", 0.5)),
        "tile_routing_weight": float(getattr(args, "tile_routing_weight", 0.5)),
        "tile_routing_prob": float(getattr(args, "tile_routing_prob", 0.25)),
        "hard_neg_prob": default_hn,
        "stage2_hard_neg_prob": float(getattr(args, "stage2_hard_neg_prob", 0.15)),
        "post_export_cmd": getattr(args, "post_export_cmd", None),
        "stage2_offcenter_jitter_frac": float(getattr(args, "stage2_offcenter_jitter_frac", 0.42)),
        "windows_desktop_mult": float(getattr(args, "windows_desktop_mult", 1.4)),
        "tiny_px_threshold": float(getattr(args, "tiny_px_threshold", 25.0)),
        "tiny_icon_mult": float(getattr(args, "tiny_icon_mult", 3.0)),
        "target_epochs": float(getattr(args, "target_epochs", 0.0)),
        "max_opt_steps": int(getattr(args, "max_opt_steps", 0)),
        "lr_llm": float(getattr(args, "lr_llm", 1e-3)),
        "vision_lr_mult": float(getattr(args, "vision_lr_mult", 0.35)),
        "lr_head_mult": float(getattr(args, "lr_head_mult", 1.0)),
        "freeze_backbone_steps": int(getattr(args, "freeze_backbone_steps", 0)),
        "_freeze_backbone_steps_explicit": ("freeze_backbone_steps" in explicit_dests),
        "lr_min_ratio": float(getattr(args, "lr_min_ratio", 0.1)),
        "ema_decay": float(getattr(args, "ema_decay", 0.0)),
        "ema_device": str(getattr(args, "ema_device", "auto")),
        "ema_dtype": getattr(args, "ema_dtype", None),
        "dynamo_cache_size_limit": int(getattr(args, "dynamo_cache_size_limit", 64)),
        "use_local_3x3": bool(getattr(args, "use_local_3x3", False)),
        "init_from_merged": getattr(args, "init_from_merged", None),
        "init_from_subfolder": str(getattr(args, "init_from_subfolder", "merged_strict")),
        "coord_mode": str(getattr(args, "coord_mode", "fused_local")),
        "default_rho1_mode": str(getattr(args, "default_rho1_mode", "robust_trim")),
        "adaptive_tiling": bool(getattr(args, "adaptive_tiling", True)),
        "tile_beam_k": int(getattr(args, "tile_beam_k", 2)),
        "keep_full_candidate": bool(getattr(args, "keep_full_candidate", True)),
        "rlvr_grpo": bool(getattr(args, "rlvr_grpo", False)),
        "grpo_group_size": int(getattr(args, "grpo_group_size", 8)),
        "grpo_tau": float(getattr(args, "grpo_patch_temp", getattr(args, "grpo_tau", 1.4))),
        "grpo_patch_temp": float(getattr(args, "grpo_patch_temp", getattr(args, "grpo_tau", 1.4))),
        "grpo_sub_sigma": float(getattr(args, "grpo_sub_sigma", 0.15)),
        "grpo_clip_eps": float(getattr(args, "grpo_clip_eps", 0.2)),
        "grpo_beta_kl": float(getattr(args, "grpo_beta_kl", 0.02)),
        "grpo_stage1_dense_weight": float(getattr(args, "grpo_stage1_dense_weight", 0.35)),
        "grpo_tile_loss_weight": float(getattr(args, "grpo_tile_loss_weight", 0.5)),
        "grpo_sft_anchor_weight": float(getattr(args, "grpo_sft_anchor_weight", 0.15)),
        "grpo_chained_frac": float(getattr(args, "grpo_chained_frac", 0.25)),
        "grpo_log_every": int(getattr(args, "grpo_log_every", 10)),
        "grpo_ref_cache_mb": float(getattr(args, "grpo_ref_cache_mb", 0.0)),
        "grpo_ref_logits_path": str(args.grpo_ref_logits_path) if getattr(args, "grpo_ref_logits_path", None) is not None else None,
        "grpo_offline_ref_skip_uncached": bool(getattr(args, "grpo_offline_ref_skip_uncached", True)),
        "grpo_min_p_hit": float(getattr(args, "grpo_min_p_hit", 0.0)),
        "grpo_max_p_hit": float(getattr(args, "grpo_max_p_hit", 0.95)),
        "grpo_max_impossible_d_err_px": float(getattr(args, "grpo_max_impossible_d_err_px", 500.0)),
        "grpo_ppo_epochs": int(getattr(args, "grpo_ppo_epochs", 1)),
        "spatial_pack": bool(getattr(args, "spatial_pack", False)),
        "shared_visual_prefix": bool(getattr(args, "shared_visual_prefix", False)),
        "cautious_wd": bool(getattr(args, "cautious_wd", False)),
        "ac_mode": getattr(args, "ac_mode", None),
        "dense_desktop_mult": float(getattr(args, "dense_desktop_mult", 2.0)),
        "max_pack_weight_ratio": getattr(args, "max_pack_weight_ratio", None),
        "synth_max_frac": getattr(args, "synth_max_frac", None),
        # Stage A v9 (#727 compute multiplier stack + GUI-G2 / AEPO GRPO)
        "max_text_tokens": getattr(args, "max_text_tokens", None),
        "lr_schedule": str(getattr(args, "lr_schedule", "cosine")),
        "wsd_cooldown_frac": float(getattr(args, "wsd_cooldown_frac", 0.20)),
        "progressive_res_switch_frac": float(getattr(args, "progressive_res_switch_frac", 0.0)),
        "use_coupled_simcc": bool(getattr(args, "use_coupled_simcc", False)),
        "gui_g2_weight": float(getattr(args, "gui_g2_weight", 0.0)),
        "grpo_sub_lp_weight": float(getattr(args, "grpo_sub_lp_weight", 0.1)),
        "grpo_use_gui_g2": bool(getattr(args, "grpo_use_gui_g2", True)),
        "grpo_gui_g2_alpha": float(getattr(args, "grpo_gui_g2_alpha", 0.5)),
        "grpo_gui_g2_hit_bonus": float(getattr(args, "grpo_gui_g2_hit_bonus", 0.5)),
        "grpo_use_aepo": bool(getattr(args, "grpo_use_aepo", True)),
        "grpo_aepo_target_entropy": float(getattr(args, "grpo_aepo_target_entropy", 0.20)),
        "grpo_aepo_entropy_coef": float(getattr(args, "grpo_aepo_entropy_coef", 0.02)),
        # Stage A v11: InnerZoom + FoveaFocus aug + optional Teacher KD
        "enable_innerzoom": bool(getattr(args, "enable_innerzoom", False)),
        "innerzoom_rank": int(getattr(args, "innerzoom_rank", 128)),
        "innerzoom_aux_weight": float(getattr(args, "innerzoom_aux_weight", 0.15)),
        "innerzoom_gamma_init": float(getattr(args, "innerzoom_gamma_init", 0.0)),
        "grpo_innerzoom_aux_weight": float(getattr(args, "grpo_innerzoom_aux_weight", 0.0)),
        "fovea_warp_prob": float(getattr(args, "fovea_warp_prob", 0.0)),
        "teacher_kd_dir": str(args.teacher_kd_dir) if getattr(args, "teacher_kd_dir", None) is not None else None,
        "teacher_kd_lambda": float(getattr(args, "teacher_kd_lambda", 0.0)),
        "teacher_kd_temp": float(getattr(args, "teacher_kd_temp", 1.5)),
        # Stage A v12: precision heads + RLVR shaper/AEPO (P1-7 complete CLI exposure)
        "grpo_use_tiny_iou_shaper": bool(getattr(args, "grpo_use_tiny_iou_shaper", False)),
        "grpo_tiny_iou_gate_to_tiny": bool(getattr(args, "grpo_tiny_iou_gate_to_tiny", False)),
        "grpo_use_aepo_adv_norm": bool(getattr(args, "grpo_use_aepo_adv_norm", False)),
        "grpo_aepo_dynamic_kl": bool(getattr(args, "grpo_aepo_dynamic_kl", False)),
        "grpo_aepo_target_kl": float(getattr(args, "grpo_aepo_target_kl", 0.04)),
        "grpo_aepo_eps_pos": float(getattr(args, "grpo_aepo_eps_pos", 0.20)),
        "grpo_aepo_eps_neg": float(getattr(args, "grpo_aepo_eps_neg", 0.30)),
        "use_subpatch_offset": int(getattr(args, "use_subpatch_offset", 0)),
        "subpatch_offset_hidden": int(getattr(args, "subpatch_offset_hidden", 128)),
        "subpatch_offset_uncertainty": int(getattr(args, "subpatch_offset_uncertainty", 0)),
        "subpatch_gate_mode": str(getattr(args, "subpatch_gate_mode", "none")),
        "subpatch_gate_topk": int(getattr(args, "subpatch_gate_topk", 3)),
        "subpatch_soft_frac": float(getattr(args, "subpatch_soft_frac", 0.0)),
        "use_uncertainty_cal": int(getattr(args, "use_uncertainty_cal", 0)),
        "uncertainty_loss_weight": float(getattr(args, "uncertainty_loss_weight", 0.1)),
        "v12_preset": str(getattr(args, "v12_preset", "none")),
    }


def resolve_winner_config(
    args: argparse.Namespace,
    summary: dict[str, Any],
    best_batch_cfg: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve full training winner config (supports --winner-cfg-json, --skip-sweep, or sweep winner)."""
    if args.winner_cfg_json is not None and args.winner_cfg_json.is_file():
        w_blob = json.loads(args.winner_cfg_json.read_text(encoding="utf-8"))
        return str(w_blob["name"]), dict(w_blob["cfg"])
    v4_ov = _v4_cfg_overrides(args)
    if bool(getattr(args, "skip_sweep", False)):
        if best_batch_cfg is not None:
            base_cfg = dict(best_batch_cfg)
        elif "best_batch" in summary and isinstance(summary["best_batch"], dict) and "cfg" in summary["best_batch"]:
            base_cfg = dict(summary["best_batch"]["cfg"])
        else:
            first_spec = next((s.strip() for s in str(getattr(args, "batch_candidates", "8:16:ac")).split(",") if s.strip()), "8:16:ac")
            b1_s, b2_s, ac_s = first_spec.split(":")
            base_cfg = {
                "stage1_batch_images": int(b1_s),
                "stage2_batch_images": int(b2_s),
                "pack_k": int(getattr(args, "pack_k", 4)),
                "grad_accum": int(getattr(args, "grad_accum", 16)),
                "activation_checkpointing": ac_s.lower() == "ac",
                "single_graph_compile": (str(getattr(args, "compile_mode", "whole_lm")) != "none"),
                "compile_mode": str(getattr(args, "compile_mode", "whole_lm")),
                "tpu_opt_foreach": bool(getattr(args, "tpu_opt_foreach", False)),
            }
        opt_name = str(getattr(args, "default_winner_opt", "tpu_muon"))
        rho1_mode = str(getattr(args, "default_rho1_mode", "robust_trim"))
        w_name = f"{opt_name}_{rho1_mode}_simcc"
        w_cfg = dict(
            base_cfg,
            optimizer=opt_name,
            rho1_mode=rho1_mode,
            use_simcc=True,
            **v4_ov,
        )
        return w_name, w_cfg
    w_cfg = dict(summary["sweep_winner"]["cfg"])
    explicit_dests: set[str] = set(getattr(args, "_explicit_dests", set()))
    for k, v in v4_ov.items():
        if k in explicit_dests:
            w_cfg[k] = v
        else:
            w_cfg.setdefault(k, v)
    if "default_rho1_mode" in explicit_dests:
        w_cfg["rho1_mode"] = str(args.default_rho1_mode)
    return str(summary["sweep_winner"]["name"]), w_cfg


def parse_pipeline_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("cache", "preflight", "sweep", "train", "eval", "all"), default="all")
    ap.add_argument("--leakage-index", type=Path, default=Path("/content/executioner/training/data/eval_leakage_index.json"))
    ap.add_argument("--ram-cache", type=Path, default=Path("/content/cache/stage_a_v2_jpeg_packs.pt"))
    ap.add_argument("--eval-cache", type=Path, default=Path("/content/cache/eval_pool_v2_lossless.pt"))
    ap.add_argument("--osatlas-dir", type=Path, default=Path("/content/data/osatlas"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/executioner/training/artifacts/stage_a_v2"))
    ap.add_argument("--rho1-ref-ckpt", type=Path, default=None)
    ap.add_argument("--cache-target-rows", type=int, default=200_000)
    ap.add_argument("--cache-budget-s", type=float, default=1200.0)
    ap.add_argument("--include-osatlas-windows-split", action="store_true", default=False, help="Download ~68 GiB split OS-Atlas Windows zip parts if budget/disk allow")
    ap.add_argument("--include-osatlas-windows", action="store_true", default=True, help="Stage A v4: ingest OS-Atlas Windows via HTTP Range ZIP64 (no 71 GB download)")
    ap.add_argument("--no-include-osatlas-windows", action="store_false", dest="include_osatlas_windows")
    ap.add_argument("--include-aria-ui-desktop", action="store_true", default=True, help="Stage A v4: ingest raw Aria-UI desktop AXTree ONLY via Range zips")
    ap.add_argument("--no-include-aria-ui-desktop", action="store_false", dest="include_aria_ui_desktop")
    ap.add_argument("--include-aguvis-omniact", action="store_true", default=True, help="Stage A v4: ingest xlangai/aguvis-stage1 omniact_fix.json via Range zip")
    ap.add_argument("--no-include-aguvis-omniact", action="store_false", dest="include_aguvis_omniact")
    ap.add_argument("--include-showui-desktop", action="store_true", default=True, help="ShowUI-desktop (ON by default per user request; toggleable via --no-include-showui-desktop)")
    ap.add_argument("--no-include-showui-desktop", action="store_false", dest="include_showui_desktop")
    ap.add_argument("--include-jedi-rule-based", action="store_true", default=False, help="Stage A v6: ingest ONLY clean rule-based Jedi splits (doc/scroll/ethercalc/slide; closed-model splits strictly blocked)")
    ap.add_argument("--include-gui360-uia", action="store_true", default=False, help="Phase 1 v7: ingest vyokky/GUI-360 deterministic Windows UIA screen_parsing ONLY")
    ap.add_argument("--no-include-gui360-uia", action="store_false", dest="include_gui360_uia")
    ap.add_argument("--include-writer-omniact", action="store_true", default=False, help="Phase 1 v7: ingest Writer/omniact train.json ONLY (replaces ShowUI-desktop)")
    ap.add_argument("--no-include-writer-omniact", action="store_false", dest="include_writer_omniact")
    ap.add_argument("--extra-wds-dir", type=Path, default=None, help="Phase 2 Track C: optional local WebDataset .tar shard directory for Pro-UI factory")
    ap.add_argument("--data-preset", choices=tuple(DATA_PRESETS.keys()), default="legacy", help="Data preset: legacy (default) or stage_a_v7_pro_desktop")
    ap.add_argument("--osatlas-windows-max-images", type=int, default=25_000)
    ap.add_argument("--osatlas-windows-target-rows", type=int, default=100_000)
    ap.add_argument("--osatlas-windows-max-elems", type=int, default=16)
    ap.add_argument("--dense-desktop-mult", type=float, default=2.0)
    ap.add_argument("--max-pack-weight-ratio", type=float, default=None, help="Optional ceiling cap for max/min pack sampling weight ratio (e.g. 3.0)")
    ap.add_argument("--synth-max-frac", type=float, default=None, help="Stage A v8: cap synthetic source sampling fraction (e.g. 0.20 so synth never drowns real UIs)")
    ap.add_argument("--min-crop-rgb-std", type=float, default=0.0, help="Optional minimum RGB std for bbox crop visual sanity filter (e.g. 3.0)")
    ap.add_argument("--min-desktop-res-max-dim", type=int, default=0, help="Optional minimum max(W,H) resolution floor for desktop sources (e.g. 1280)")
    ap.add_argument("--include-gui-actor-uground-bbox", action="store_true", default=False, help="DISABLED/FAIL-CLOSED pending zero GPT-4o Web-Direct provenance proof (raises POLICY VIOLATION)")
    ap.add_argument("--hf-cache-repo", type=str, default=None, help=f"Optional HF repo for cache persistence (e.g. {DEFAULT_HF_CACHE_REPO})")
    ap.add_argument("--hf-cache-subdir", type=str, default=DEFAULT_HF_CACHE_SUBDIR)
    ap.add_argument("--hf-cache-repo-type", choices=("model", "dataset"), default="model")
    ap.add_argument("--hf-cache-upload", action="store_true", default=True)
    ap.add_argument("--no-hf-cache-upload", action="store_false", dest="hf_cache_upload")
    ap.add_argument("--upload-train-cache-only", action="store_true", default=False, help="Upload only compressed train JPEG cache (skip multi-GiB lossless eval PNG store)")
    ap.add_argument("--hf-private", action="store_true", default=True, dest="hf_private", help="Create/upload HF repo as private (default)")
    ap.add_argument("--hf-public", action="store_false", dest="hf_private", help="Create/upload HF repo as public")
    ap.add_argument("--hf-preflight-check", action="store_true", default=True, help="Run pre-training HF write/quota smoke check before burning TPU minutes")
    ap.add_argument("--no-hf-preflight-check", action="store_false", dest="hf_preflight_check")
    ap.add_argument("--skip-sweep", action="store_true", default=False, help="Skip equal-wall sweep and go straight to full cosine schedule")
    ap.add_argument("--default-winner-opt", choices=("tpu_muon", "polar_normuon"), default="tpu_muon")
    ap.add_argument("--default-rho1-mode", choices=("robust_trim", "off"), default="robust_trim")
    ap.add_argument("--three-stage-eval", action="store_true", default=True, help="Use 3-stage coarse->mid-2x->1:1 zoom on >=2000px screens (2-stage on <2000px)")
    ap.add_argument("--no-three-stage-eval", action="store_false", dest="three_stage_eval")
    ap.add_argument("--stage1-multiscale-prob", type=float, default=0.50, help="Stage-1 aspect-matched mid-scale crop fraction (0.45..0.70x) to learn Mid-2x zoom")
    ap.add_argument("--stage1-m1008-zoom-prob", type=float, default=0.0, help="v10 forensics: probability of 0.35x-0.50x aspect-preserving native zoom crop on >=1280px screens during stage1_m1008 SFT")
    ap.add_argument("--use-present-head", action="store_true", default=True, help="Attach present_head([act_hidden, attended]) to unified PointerAttentionHead (default True)")
    ap.add_argument("--no-use-present-head", action="store_false", dest="use_present_head")
    ap.add_argument("--present-hidden", type=int, default=256)
    ap.add_argument("--pointer-dim", type=int, default=256, help="PointerAttentionHead projection dim (256 default)")
    ap.add_argument("--pointer-num-heads", type=int, default=1, help="PointerAttentionHead heads (1=v3/v5/v8 compatible)")
    ap.add_argument(
        "--stage1-preset",
        choices=STAGE1_PRESET_NAMES,
        default="stage1",
        help="Stage-1 coarse res: stage1 (512x896 M=448), stage1_m720 (640x1152 M=720), or stage1_m1008 (768x1344 M=1008)",
    )
    ap.add_argument("--present-bce-weight", type=float, default=0.5)
    ap.add_argument("--tile-routing-weight", type=float, default=0.5, help="Stage A v6: live listwise + pairwise margin tile-router weight (SFT & RLVR)")
    ap.add_argument("--tile-routing-prob", type=float, default=0.25, help="Stage A v6: fraction of Stage-1 microbatches scheduled as static T=4 sibling-tile routing batches")
    ap.add_argument("--hard-neg-prob", type=float, default=0.35, help="Stage A v6: Stage-1 hard-negative disjoint crop fraction (auto-clamped to 0 when --use-present-head is off)")
    ap.add_argument("--stage2-hard-neg-prob", type=float, default=0.15, help="Stage A v6: Stage-2 hard-negative crop fraction when --use-present-head is enabled (auto-clamped to 0 otherwise)")
    ap.add_argument("--post-export-cmd", type=str, default=None, help="Optional shell hook run immediately after pre-eval merged_strict export (EXECUTIONER_MERGED_DIR set)")
    ap.add_argument("--stage2-offcenter-jitter-frac", type=float, default=0.42, help="Audit #3 P1-2: +/- off-center zoom-crop jitter frac (default 0.42 covers outer crop ring)")
    ap.add_argument("--windows-desktop-mult", type=float, default=1.4, help="Stage A v5: oversampling mult for Windows desktop packs (default 1.4)")
    ap.add_argument("--tiny-px-threshold", type=float, default=25.0, help="Stage A v6: tiny icon threshold in native pixels")
    ap.add_argument("--tiny-icon-mult", type=float, default=3.0, help="Stage A v6: oversampling multiplier for tiny <25px / icon targets")
    ap.add_argument("--target-epochs", type=float, default=0.0, help="Audit #1 P1-1: 0.0=decay over wall_clock_s (default); >0 overrides cosine horizon")
    ap.add_argument("--max-opt-steps", type=int, default=0, help="v12 P0-3: explicit optimizer step budget for exact WSD cooldown completion (0=wall-clock)")
    ap.add_argument("--lr-llm", type=float, default=1e-3, help="Base LLM LR (e.g. 2e-4 for v5 warm-start, 5e-5 for GRPO)")
    ap.add_argument("--vision-lr-mult", type=float, default=0.35, help="Stage A v6: Vision tower LR multiplier relative to --lr-llm (default 0.35)")
    ap.add_argument("--lr-head-mult", type=float, default=1.0, help="Action/present/simcc head LR multiplier relative to --lr-llm")
    ap.add_argument("--freeze-backbone-steps", type=int, default=0, help="Warm-start steps freezing backbone while training heads only")
    ap.add_argument("--lr-min-ratio", type=float, default=0.1, help="Cosine LR min-ratio relative to base LR")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Optional full-model warmup EMA decay (0.0 disables)")
    ap.add_argument("--ema-device", type=str, default="auto", help="v12 MFU: EMA storage device ('auto'=GPU on >=48GiB CUDA else CPU, 'gpu', 'cpu')")
    ap.add_argument("--ema-dtype", type=str, default=None, choices=(None, "bf16", "fp32", "fp16"), help="v12 MFU: EMA tensor dtype (default fp32 everywhere; avoid bf16 ULP freeze at decay>=0.99)")
    ap.add_argument("--dynamo-cache-size-limit", type=int, default=64, help="v12 MFU: minimum torch._dynamo.config.cache_size_limit to avoid eager fallback")
    ap.add_argument("--use-local-3x3", action="store_true", default=False, help="v12 P0-7: enable smooth local 3x3 patch pointer decoding in batched eval")
    ap.add_argument("--save-preds", type=Path, default=None, help="v12 forensics: optional JSONL path for per-sample final eval predictions")
    ap.add_argument("--init-from-merged", type=str, default=None, help="Warm-start local dir or HF repo (e.g. hisamiii/executioner-stagea-v3)")
    ap.add_argument("--init-from-subfolder", type=str, default="merged_strict", help="Subfolder inside --init-from-merged bundle")
    ap.add_argument("--tiled-2x2-eval", action="store_true", default=False, help="Stage A v4/v5/v6: evaluate zero-GT tiled pipeline")
    ap.add_argument("--adaptive-tiling", action="store_true", default=True, help="Stage A v6: aspect-aware adaptive tiling (1x3/1x4 ultrawide, 2x2 QHD, 3x3 4K/5K)")
    ap.add_argument("--no-adaptive-tiling", action="store_false", dest="adaptive_tiling")
    ap.add_argument("--tile-beam-k", type=int, default=2, help="Stage A v6: route top-K Stage-1 candidates into Stage-3 native 1:1 re-scoring")
    ap.add_argument("--keep-full-candidate", action="store_true", default=True, help="Stage A v6: keep global 'full' view in tile candidate pool")
    ap.add_argument("--no-keep-full-candidate", action="store_false", dest="keep_full_candidate")
    ap.add_argument("--tile-frac", type=float, default=0.60)
    ap.add_argument("--coord-mode", choices=("unified", "pointer", "simcc_local", "fused_local", "fused", "ptr2d", "simcc"), default="fused_local")
    ap.add_argument("--rlvr-grpo", action="store_true", default=False, help="Phase 2: enable single-pass Grounding RLVR v2 (GRPO) on bbox-only packs")
    ap.add_argument("--grpo-group-size", type=int, default=8)
    ap.add_argument("--grpo-tau", type=float, default=1.4)
    ap.add_argument("--grpo-patch-temp", type=float, default=1.4, help="Stage A v6 RLVR v2 patch sampling temperature")
    ap.add_argument("--grpo-sub-sigma", type=float, default=0.15)
    ap.add_argument("--grpo-clip-eps", type=float, default=0.2)
    ap.add_argument("--grpo-beta-kl", type=float, default=0.02)
    ap.add_argument("--grpo-stage1-dense-weight", type=float, default=0.35)
    ap.add_argument("--grpo-tile-loss-weight", type=float, default=0.5)
    ap.add_argument("--grpo-sft-anchor-weight", type=float, default=0.15)
    ap.add_argument("--grpo-chained-frac", type=float, default=0.25)
    ap.add_argument("--grpo-log-every", type=int, default=10)
    ap.add_argument("--grpo-ref-cache-mb", type=float, default=0.0, help="Exact CPU BF16 cache budget (MB) for deterministic Stage-1 GRPO ref logits (0=disabled)")
    ap.add_argument("--grpo-ref-logits-path", type=Path, default=None, help="Offline FP16 GRPO ref logits + difficulty table (.pt) eliminating live ref model on TPU/CUDA")
    ap.add_argument("--grpo-offline-ref-skip-uncached", action="store_true", default=True, help="When --grpo-ref-logits-path is loaded without live ref, cleanly skip KL on uncached stage2/crop/tile batches")
    ap.add_argument("--no-grpo-offline-ref-skip-uncached", action="store_false", dest="grpo_offline_ref_skip_uncached")
    ap.add_argument("--grpo-min-p-hit", type=float, default=0.0, help="Minimum p_hit filter when --grpo-ref-logits-path is loaded")
    ap.add_argument("--grpo-max-p-hit", type=float, default=0.95, help="Drop saturated easy queries with p_hit > threshold when offline ref table is loaded")
    ap.add_argument("--grpo-max-impossible-d-err-px", type=float, default=500.0, help="Drop impossible outlier queries with p_hit==0 and d_box_px > threshold")
    ap.add_argument("--grpo-ppo-epochs", type=int, default=1, help="Number of clipped PPO inner epochs reusing sampled rollouts (1=single-pass default)")
    ap.add_argument("--spatial-pack", action="store_true", default=False, help="Cluster per-image queries spatially to maximize in-crop multi-query eff_util")
    ap.add_argument("--no-spatial-pack", action="store_false", dest="spatial_pack")
    ap.add_argument("--shared-visual-prefix", action="store_true", default=False, help="Enable causal shared-visual-prefix tree packing (K=2..8) inside language_model")
    ap.add_argument("--cautious-wd", action="store_true", default=False, help="Opt-in sign-gated Cautious Weight Decay in Muon + AdamW")
    # Stage A v9 (#727 verified 3.0x-4.0x compute multiplier stack + GUI-G2 / AEPO GRPO)
    ap.add_argument("--max-text-tokens", type=int, default=None, help="v9 Spec E-1: decouple T_q from 141 (e.g. 32 or 45) for 1.26x-1.82x FLOPs/query")
    ap.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine", help="v9 Spec E-2: LR schedule ('cosine' or 'wsd')")
    ap.add_argument("--wsd-cooldown-frac", type=float, default=0.20, help="v9 Spec E-2: WSD final linear cooldown fraction")
    ap.add_argument("--progressive-res-switch-frac", type=float, default=0.0, help="v9 Spec E-2: fraction of wallclock in M=448 before switching to M=1008 (e.g. 0.55 or 0.60)")
    ap.add_argument("--use-coupled-simcc", action="store_true", default=False, help="v9 Spec E-3: Coupled 2D-marginal SimCC head (non-zero visual patch grad)")
    ap.add_argument("--gui-g2-weight", type=float, default=0.0, help="v9 Spec E-3: GUI-G2 adaptive-variance Gaussian soft-point loss weight (e.g. 0.15)")
    ap.add_argument("--grpo-sub-lp-weight", type=float, default=0.1, help="Audit #2 P1-4: subpatch log-prob balance weight (default 0.1)")
    ap.add_argument("--grpo-use-gui-g2", action="store_true", default=True, help="v9 Phase-2: GUI-G2 continuous bbox-proportional Gaussian spatial reward")
    ap.add_argument("--no-grpo-use-gui-g2", action="store_false", dest="grpo_use_gui_g2")
    ap.add_argument("--grpo-gui-g2-alpha", type=float, default=0.5, help="v9 Phase-2: GUI-G2 sigma = alpha * bbox_side")
    ap.add_argument("--grpo-gui-g2-hit-bonus", type=float, default=0.5, help="v9 Phase-2: strict in-box bonus weight in GUI-G2 reward")
    ap.add_argument("--grpo-use-aepo", action="store_true", default=True, help="v9 Phase-2: InfiGUI-G1 Adaptive Entropy Policy Optimization (AEPO)")
    ap.add_argument("--no-grpo-use-aepo", action="store_false", dest="grpo_use_aepo")
    ap.add_argument("--grpo-aepo-target-entropy", type=float, default=0.20, help="v9 Phase-2: AEPO target normalized pointer entropy fraction")
    ap.add_argument("--grpo-aepo-entropy-coef", type=float, default=0.02, help="v9 Phase-2: AEPO base entropy bonus coefficient")
    # Stage A v11: InnerZoom mid-layer cue bridging + FoveaFocus aug + optional Teacher KD
    ap.add_argument("--enable-innerzoom", action="store_true", default=False, help="v11: enable InnerZoomPointerHead tapping L10/L14/L18 full_attention layers")
    ap.add_argument("--innerzoom-rank", type=int, default=128, help="v11: low-rank spatial attention dim for InnerZoomPointerHead")
    ap.add_argument("--innerzoom-aux-weight", type=float, default=0.15, help="v11: deep supervision CE weight at L14 & L18 during SFT")
    ap.add_argument("--innerzoom-gamma-init", type=float, default=0.0, help="v12: InnerZoom initial residual gate (0.0 preserves exact step-0 warm-start parity)")
    ap.add_argument("--grpo-innerzoom-aux-weight", type=float, default=0.0, help="v12: InnerZoom aux CE weight during GRPO (default 0.0)")
    ap.add_argument("--fovea-warp-prob", type=float, default=0.0, help="v11: probability of FoveaFocus invertible density warp augmentation in SFT & GRPO")
    ap.add_argument("--teacher-kd-dir", type=Path, default=None, help="v11: optional sparse top-16 teacher soft-heatmap .pt file or dir")
    ap.add_argument("--teacher-kd-lambda", type=float, default=0.0, help="v11: teacher soft-heatmap blend weight (0.0 disables)")
    ap.add_argument("--teacher-kd-temp", type=float, default=1.5, help="v11: teacher KD temperature")
    ap.add_argument("--grpo-use-tiny-iou-shaper", action="store_true", default=False, help="v12: enable TinyIconRewardShaper on stage1 & stage2 GRPO")
    ap.add_argument("--grpo-tiny-iou-gate-to-tiny", action="store_true", default=False, help="v12: apply TinyIconRewardShaper only to tiny (<25px) targets")
    ap.add_argument("--grpo-use-aepo-adv-norm", action="store_true", default=False, help="v12: enable AEPO advantage norm + asymmetric clipping")
    ap.add_argument("--grpo-aepo-dynamic-kl", action="store_true", default=False, help="v12: enable DynamicKLController in GRPO")
    ap.add_argument("--grpo-aepo-target-kl", type=float, default=0.04, help="v12: AEPO DynamicKLController target KL")
    ap.add_argument("--grpo-aepo-eps-pos", type=float, default=0.20, help="v12: AEPO asymmetric clip epsilon for positive advantages")
    ap.add_argument("--grpo-aepo-eps-neg", type=float, default=0.30, help="v12: AEPO asymmetric clip epsilon for negative advantages")
    ap.add_argument("--use-subpatch-offset", type=int, default=0, help="v12: 1 enables bounded tanh SubPatchOffsetHead")
    ap.add_argument("--subpatch-offset-hidden", type=int, default=128, help="v12: hidden width of SubPatchOffsetHead")
    ap.add_argument("--subpatch-offset-uncertainty", type=int, default=0, help="v12: 1 adds log_sigma uncertainty output to SubPatchOffsetHead")
    ap.add_argument("--subpatch-gate-mode", type=str, default="none", choices=("none", "soft", "hard", "topk"), help="v12: subpatch loss gating mode")
    ap.add_argument("--subpatch-gate-topk", type=int, default=3, help="v12: top-k threshold when subpatch_gate_mode=topk")
    ap.add_argument("--subpatch-soft-frac", type=float, default=0.0, help="v12: fraction of steps using soft gate before annealing to subpatch_gate_mode")
    ap.add_argument("--use-uncertainty-cal", type=int, default=0, help="v12: 1 enables UncertaintyCalibrationHead")
    ap.add_argument("--uncertainty-loss-weight", type=float, default=0.1, help="v12: auxiliary loss weight for UncertaintyCalibrationHead")
    ap.add_argument("--v12-preset", choices=("none", "sft", "grpo"), default="none", help="v12: apply audited v12_config preset defaults (sft or grpo)")
    ap.add_argument("--v12-data-filter", action="store_true", default=False, help="v12: run canonical v12.data_filter hygiene & OOB clamping during cache build")
    ap.add_argument("--oversample-small-elements", action="store_true", default=True, help="Oversample small <35px targets and dense desktop packs")
    ap.add_argument("--no-oversample-small-elements", action="store_false", dest="oversample_small_elements")
    ap.add_argument("--decode-workers", type=int, default=44)
    ap.add_argument("--pack-k", type=int, default=2)
    ap.add_argument("--sweep-wall-s", type=float, default=240.0)
    ap.add_argument("--full-wall-s", type=float, default=1800.0)
    ap.add_argument("--eval-every-s", type=float, default=300.0)
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-candidates", type=str, default="12:24:ac")
    ap.add_argument("--ac-mode", choices=AC_MODES, default=None, help="Selective activation checkpointing mode (auto, full, lm_only, lm_half, lm_every3, off)")
    ap.add_argument("--compile-mode", choices=("whole_lm", "per_layer", "none"), default="whole_lm")
    ap.add_argument("--tpu-opt-foreach", action="store_true", default=False, help="Experimental: pass foreach=True to torch.tpu.optimizers (unverified on V6E1)")
    ap.add_argument("--winner-cfg-json", type=Path, default=None)
    ap.add_argument("--auto-arm-c-frozen-ref", action="store_true", default=False)
    ns = ap.parse_args(argv)
    raw_tokens = list(sys.argv[1:] if argv is None else argv)
    explicit_dests: set[str] = set()
    for tok in raw_tokens:
        opt = tok.split("=", 1)[0] if tok.startswith("--") else tok
        act = ap._option_string_actions.get(opt)
        if act is not None and act.dest:
            explicit_dests.add(str(act.dest))
    if "grpo_tau" in explicit_dests and "grpo_patch_temp" not in explicit_dests:
        ns.grpo_patch_temp = float(ns.grpo_tau)
    elif "grpo_patch_temp" in explicit_dests and "grpo_tau" not in explicit_dests:
        ns.grpo_tau = float(ns.grpo_patch_temp)
    if ns.data_preset != "legacy":
        preset = DATA_PRESETS[ns.data_preset]
        for k, v in preset.items():
            if k == "pack_size_k":
                if "pack_k" not in explicit_dests:
                    ns.pack_k = int(v)
            elif k not in explicit_dests and hasattr(ns, k):
                setattr(ns, k, v)
    # R2-P1-5 + R2-P0-1: apply audited v12_config preset defaults and fail-closed validation!
    if getattr(ns, "v12_preset", "none") == "sft":
        p_sft = v12_sft_preset()
        preset_map = {
            "stage1_preset": p_sft.stage1_preset,
            "freeze_backbone_steps": p_sft.freeze_backbone_steps,
            "lr_llm": p_sft.lr_llm,
            "vision_lr_mult": p_sft.vision_lr_mult,
            "lr_head_mult": p_sft.lr_head_mult,
            "cautious_wd": p_sft.cautious_wd,
            "wsd_cooldown_frac": p_sft.wsd_cooldown_frac,
            "ema_decay": p_sft.ema_decay,
            "ema_dtype": p_sft.ema_dtype,
            "use_subpatch_offset": 1 if p_sft.use_subpatch_offset else 0,
            "subpatch_offset_hidden": p_sft.subpatch_hidden_dim,
            "subpatch_soft_frac": p_sft.subpatch_soft_frac,
            "subpatch_gate_mode": p_sft.subpatch_final_gate_mode,
            "subpatch_gate_topk": p_sft.subpatch_gate_topk,
            "use_uncertainty_cal": 1 if p_sft.use_uncertainty_cal else 0,
            "uncertainty_loss_weight": p_sft.uncertainty_aux_weight,
            "fovea_warp_prob": p_sft.fovea_warp_prob,
            "stage1_m1008_zoom_prob": p_sft.stage1_m1008_zoom_prob,
            "stage1_multiscale_prob": p_sft.stage1_multiscale_prob,
            "hard_neg_prob": p_sft.hard_neg_prob,
            "shared_visual_prefix": p_sft.shared_visual_prefix,
            "pack_k": p_sft.pack_k,
            "max_text_tokens": p_sft.max_text_tokens,
            "spatial_pack": p_sft.spatial_pack,
            "ac_mode": p_sft.ac_mode,
            "max_pack_weight_ratio": p_sft.sampling_mix.max_pack_weight_ratio,
        }
        for k, v in preset_map.items():
            if k not in explicit_dests and hasattr(ns, k):
                setattr(ns, k, v)
    elif getattr(ns, "v12_preset", "none") == "grpo":
        p_grpo = v12_grpo_preset()
        preset_map = {
            "rlvr_grpo": True,
            "stage1_preset": p_grpo.stage1_preset,
            "lr_llm": p_grpo.lr_llm,
            "vision_lr_mult": p_grpo.vision_lr_mult,
            "lr_head_mult": p_grpo.lr_head_mult,
            "cautious_wd": p_grpo.cautious_wd,
            "grpo_group_size": p_grpo.group_size,
            "grpo_ppo_epochs": p_grpo.ppo_epochs,
            "ema_decay": p_grpo.ema_decay,
            "grpo_innerzoom_aux_weight": p_grpo.innerzoom_aux_weight,
            "grpo_chained_frac": p_grpo.grpo_chained_frac,
            "grpo_use_tiny_iou_shaper": p_grpo.use_tiny_iou_shaper,
            "grpo_tiny_iou_gate_to_tiny": p_grpo.tiny_iou_gate_to_tiny,
            "grpo_use_gui_g2": p_grpo.use_gui_g2_reward,
            "grpo_use_aepo_adv_norm": p_grpo.use_aepo_adv_norm,
            "grpo_aepo_dynamic_kl": p_grpo.aepo_dynamic_kl,
            "grpo_aepo_eps_pos": p_grpo.aepo.clip_eps_pos,
            "grpo_aepo_eps_neg": p_grpo.aepo.clip_eps_neg,
            "grpo_min_p_hit": p_grpo.difficulty_min_pass_rate,
            "grpo_max_p_hit": p_grpo.difficulty_max_pass_rate,
            "grpo_max_impossible_d_err_px": p_grpo.difficulty_rescue_dist_px,
            "fovea_warp_prob": p_grpo.fovea_warp_prob,
            "stage1_m1008_zoom_prob": p_grpo.stage1_m1008_zoom_prob,
            "stage1_multiscale_prob": p_grpo.stage1_multiscale_prob,
            "hard_neg_prob": p_grpo.hard_neg_prob,
            "shared_visual_prefix": p_grpo.shared_visual_prefix,
            "pack_k": p_grpo.pack_k,
            "max_text_tokens": p_grpo.max_text_tokens,
            "spatial_pack": p_grpo.spatial_pack,
            "ac_mode": p_grpo.ac_mode,
            "max_pack_weight_ratio": p_grpo.sampling_mix.max_pack_weight_ratio,
        }
        for k, v in preset_map.items():
            if k not in explicit_dests and hasattr(ns, k):
                setattr(ns, k, v)
    if bool(getattr(ns, "rlvr_grpo", False)) and (
        bool(getattr(ns, "grpo_use_aepo_adv_norm", False))
        or bool(getattr(ns, "grpo_aepo_dynamic_kl", False))
        or "grpo_aepo_eps_pos" in explicit_dests
        or "grpo_aepo_eps_neg" in explicit_dests
    ):
        if float(ns.grpo_aepo_eps_neg) < float(ns.grpo_aepo_eps_pos):
            raise ValueError("AEPO asymmetric clipping requires clip_eps_neg >= clip_eps_pos")
        _mpr = getattr(ns, "max_pack_weight_ratio", None)
        _eff_chained = (
            0.0
            if (bool(getattr(ns, "grpo_use_tiny_iou_shaper", False)) and "grpo_chained_frac" not in explicit_dests)
            else float(ns.grpo_chained_frac)
        )
        _smix = V12SamplingMixConfig(
            max_pack_weight_ratio=(float(_mpr) if _mpr is not None else 3.0),
            grpo_exclude_point_only=True,
        )
        validate_v12_config(
            V12GRPOConfig(
                lr_llm=float(ns.lr_llm),
                vision_lr_mult=float(ns.vision_lr_mult),
                ema_decay=float(ns.ema_decay),
                innerzoom_aux_weight=float(ns.grpo_innerzoom_aux_weight),
                group_size=int(ns.grpo_group_size),
                ppo_epochs=int(ns.grpo_ppo_epochs),
                grpo_chained_frac=_eff_chained,
                use_tiny_iou_shaper=bool(getattr(ns, "grpo_use_tiny_iou_shaper", False)),
                aepo=AEPOConfig(
                    clip_eps_pos=float(ns.grpo_aepo_eps_pos),
                    clip_eps_neg=float(ns.grpo_aepo_eps_neg),
                ),
                difficulty_min_pass_rate=float(ns.grpo_min_p_hit),
                difficulty_max_pass_rate=float(ns.grpo_max_p_hit),
                sampling_mix=_smix,
            )
        )
        if _mpr is None:
            raise ValueError(
                "v12 GRPO requires max_pack_weight_ratio <= 3.0 (pass --max-pack-weight-ratio 3.0)"
            )
    ns._explicit_dests = explicit_dests
    return ns


def main(argv: list[str] | None = None) -> int:
    args = parse_pipeline_args(argv)
    if bool(getattr(args, "include_gui_actor_uground_bbox", False)):
        raise ValueError(
            "POLICY VIOLATION: --include-gui-actor-uground-bbox is disabled/fail-closed pending "
            "zero GPT-4o Web-Direct provenance proof (use --include-jedi-rule-based instead)"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    from transformers import AutoProcessor  # type: ignore

    processor = AutoProcessor.from_pretrained(LFM3_VL_2B_SPEC["hf_repo_id"], trust_remote_code=True)
    leakage_idx = ZeroLeakageIndex.load(args.leakage_index)
    device, peak_tflops, hw_label = _select_device()
    summary["hw"] = {
        "hw_label": hw_label,
        "device": str(device),
        "peak_tflops": peak_tflops,
    }

    # 0. Pre-training HF write/quota smoke check (fail fast before burning TPU minutes!)
    if args.hf_cache_repo and args.hf_cache_upload and args.hf_preflight_check and args.stage in ("cache", "preflight", "all"):
        try:
            hf_pf = preflight_hf_write_quota_check(
                repo_id=args.hf_cache_repo,
                repo_type=args.hf_cache_repo_type,
                private=bool(args.hf_private),
                expected_upload_bytes=0,
                smoke_upload=True,
            )
            summary["hf_preflight"] = hf_pf
            print(f"[hf-preflight] OK repo={hf_pf['repo_id']} private={hf_pf['private']} existing_gib={hf_pf['existing_gib']}", flush=True)
        except Exception as exc:
            print(format_local_backup_tarball_notice(args.out_dir, f"preflight: {exc}"), flush=True)
            summary["hf_preflight"] = {"status": "failed", "error": str(exc)}
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            raise

    # 1. Caches (with optional HF content-hashed persistence)
    cur_sig = _leakage_index_signature(leakage_idx)
    both_local_before = args.ram_cache.is_file() and args.eval_cache.is_file()
    hf_cache_info: dict[str, Any] = {"status": "local_hit" if both_local_before else "disabled"}
    if args.hf_cache_repo and not both_local_before:
        hf_cache_info = maybe_download_hf_cache(
            repo_id=args.hf_cache_repo,
            subdir=args.hf_cache_subdir,
            repo_type=args.hf_cache_repo_type,
            ram_cache_path=args.ram_cache,
            eval_cache_path=args.eval_cache,
            expected_leakage_sig=cur_sig,
            expected_pack_k=args.pack_k,
        )
        print(f"[hf-cache] download={hf_cache_info.get('status')} reason={hf_cache_info.get('reason', 'ok')}", flush=True)

    packs, leakage_report, cache_stats = build_time_budgeted_v2_cache(
        leakage_idx=leakage_idx,
        processor=processor,
        cache_path=args.ram_cache,
        osatlas_dir=args.osatlas_dir,
        target_total_rows=args.cache_target_rows,
        pack_size_k=args.pack_k,
        cache_budget_s=args.cache_budget_s,
        decode_workers=args.decode_workers,
        seed=args.seed,
        include_windows_split=bool(args.include_osatlas_windows_split),
        include_showui_desktop=bool(args.include_showui_desktop),
        include_osatlas_windows=bool(args.include_osatlas_windows),
        include_aria_ui_desktop=bool(args.include_aria_ui_desktop),
        include_aguvis_omniact=bool(args.include_aguvis_omniact),
        include_jedi_rule_based=bool(args.include_jedi_rule_based),
        include_gui360_uia=bool(getattr(args, "include_gui360_uia", False)),
        include_writer_omniact=bool(getattr(args, "include_writer_omniact", False)),
        extra_wds_dir=getattr(args, "extra_wds_dir", None),
        osatlas_windows_max_images=int(getattr(args, "osatlas_windows_max_images", 25_000)),
        osatlas_windows_target_rows=int(getattr(args, "osatlas_windows_target_rows", 100_000)),
        osatlas_windows_max_elems=int(getattr(args, "osatlas_windows_max_elems", 16)),
        min_crop_rgb_std=float(getattr(args, "min_crop_rgb_std", 0.0)),
        min_desktop_res_max_dim=int(getattr(args, "min_desktop_res_max_dim", 0)),
        spatial_pack=bool(getattr(args, "spatial_pack", False)),
        apply_v12_data_filter=bool(getattr(args, "v12_data_filter", False)),
    )
    eval_items, img_store = build_eval_pool_raw(
        processor=processor,
        cache_path=args.eval_cache,
        stage1_preset=str(args.stage1_preset),
    )
    should_upload_hf = bool(
        args.hf_cache_repo
        and args.hf_cache_upload
        and (hf_cache_info.get("status") in ("miss", "rejected") or (both_local_before and args.stage == "cache"))
    )
    if should_upload_hf:
        try:
            hf_cache_info = maybe_upload_hf_cache(
                repo_id=args.hf_cache_repo,
                subdir=args.hf_cache_subdir,
                repo_type=args.hf_cache_repo_type,
                ram_cache_path=args.ram_cache,
                eval_cache_path=args.eval_cache,
                leakage_sig=cur_sig,
                pack_k=args.pack_k,
                cache_target_rows=args.cache_target_rows,
                upload_train_cache_only=bool(args.upload_train_cache_only),
                private=bool(args.hf_private),
            )
            print(
                f"[hf-cache] upload={hf_cache_info.get('status')} train_only={hf_cache_info.get('train_cache_only')} "
                f"private={hf_cache_info.get('private')} total_gib={hf_cache_info.get('total_gib')}",
                flush=True,
            )
        except Exception as exc:
            notice = format_local_backup_tarball_notice(args.out_dir, str(exc))
            print(notice, flush=True)
            hf_cache_info = {"status": "upload_failed", "error": str(exc), "backup_notice": notice}
    summary["hf_cache"] = {k: v for k, v in hf_cache_info.items() if k != "manifest"}
    micro_val_items, test_guard, split_report = split_micro_val_and_final_test(
        eval_items,
        strata_fn=lambda x: f"{x.benchmark}:{x.sample.ui_type or 'unk'}",
        micro_val_fraction=min(0.25, 256.0 / max(len(eval_items), 1)),
        seed=args.seed,
        group_fn=lambda x: f"{x.benchmark}:{x.sample.filename or x.sample.instruction[:24]}",
    )
    assert_zero_leakage(split_report)
    summary["cache_stats"] = cache_stats
    summary["leakage_guard"] = leakage_report.__dict__
    summary["split"] = {
        "eval_total": len(eval_items),
        "micro_val": len(micro_val_items),
        "micro_val_v2": sum(1 for x in micro_val_items if x.benchmark == "screenspot_v2"),
        "micro_val_pro": sum(1 for x in micro_val_items if x.benchmark == "screenspot_pro"),
        "final_test": len(test_guard),
        "verified": split_report.verified,
        "overlap_count": split_report.overlap_count,
    }
    print(f"[split] {summary['split']}", flush=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.stage == "cache":
        return 0

    # 2. MFU preflight
    if args.stage in ("preflight", "all"):
        pf_results = []
        best_batch = None
        for spec in args.batch_candidates.split(","):
            spec = spec.strip()
            if not spec:
                continue
            b1_s, b2_s, ac_s = spec.split(":")
            b1, b2 = int(b1_s), int(b2_s)
            use_ac = ac_s.lower() == "ac"
            pcfg = {
                "stage1_batch_images": b1,
                "stage2_batch_images": b2,
                "pack_k": args.pack_k,
                "grad_accum": args.grad_accum,
                "activation_checkpointing": use_ac,
                "single_graph_compile": (args.compile_mode != "none"),
                "compile_mode": args.compile_mode,
                "tpu_opt_foreach": bool(args.tpu_opt_foreach),
                "optimizer": "tpu_muon",
                "rho1_mode": str(args.default_rho1_mode),
                "use_simcc": True,
                **_v4_cfg_overrides(args),
            }
            try:
                res = _train_run(
                    name=f"pf_b{b1}_{b2}_{ac_s}",
                    cfg=pcfg,
                    packs=packs,
                    micro_val_items=micro_val_items,
                    img_store=img_store,
                    processor=processor,
                    device=device,
                    peak_tflops=peak_tflops,
                    hw_label=hw_label,
                    wall_clock_s=10.0,
                    eval_every_s=0.0,
                    out_dir=args.out_dir,
                    decode_workers=args.decode_workers,
                    seed=args.seed,
                    preflight_only=True,
                    use_three_stage_eval=bool(args.three_stage_eval),
                    stage1_multiscale_prob=float(args.stage1_multiscale_prob),
                    oversample_small_elements=bool(args.oversample_small_elements),
                )
            except Exception as exc:
                res = {"name": f"pf_b{b1}_{b2}_{ac_s}", "status": f"error:{exc}", "cfg": pcfg}
                print(f"[preflight] {res['name']} failed: {exc}", flush=True)
            pf_results.append(res)
            if res.get("status") == "ok":
                if best_batch is None or res["preflight_mfu"] > best_batch["preflight_mfu"]:
                    best_batch = res
        summary["preflight"] = pf_results
        if best_batch is None:
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            raise RuntimeError("No batch candidate cleared strict MFU floor >= 25%!")
        summary["best_batch"] = best_batch
        # Also probe polar_normuon MFU at best batch size
        pn_cfg = dict(best_batch["cfg"], optimizer="polar_normuon")
        try:
            pn_res = _train_run(
                name="pf_polar_normuon",
                cfg=pn_cfg,
                packs=packs,
                micro_val_items=micro_val_items,
                img_store=img_store,
                processor=processor,
                device=device,
                peak_tflops=peak_tflops,
                hw_label=hw_label,
                wall_clock_s=10.0,
                eval_every_s=0.0,
                out_dir=args.out_dir,
                decode_workers=args.decode_workers,
                seed=args.seed,
                preflight_only=True,
                use_three_stage_eval=bool(args.three_stage_eval),
                stage1_multiscale_prob=float(args.stage1_multiscale_prob),
                oversample_small_elements=bool(args.oversample_small_elements),
            )
        except Exception as exc:
            pn_res = {"name": "pf_polar_normuon", "status": f"error:{exc}", "cfg": pn_cfg}
        summary["preflight_polar_normuon"] = pn_res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if args.stage == "preflight":
            return 0

    best_batch_cfg = summary["best_batch"]["cfg"] if "best_batch" in summary else None

    # 3. 4-min equal-wall-clock sweep (skipped cleanly when --skip-sweep is enabled)
    if args.stage in ("sweep", "all") and not bool(args.skip_sweep):
        v4_sw = _v4_cfg_overrides(args)
        sw_rho1 = str(getattr(args, "default_rho1_mode", "off"))
        cands: list[tuple[str, dict[str, Any]]] = [
            (f"tpu_muon_{sw_rho1}_simcc", dict(best_batch_cfg, **v4_sw, optimizer="tpu_muon", rho1_mode=sw_rho1, use_simcc=True)),
        ]
        pn_pf = summary.get("preflight_polar_normuon", {})
        if pn_pf.get("status") == "ok" and float(pn_pf.get("preflight_mfu", 0.0)) >= STRICT_MFU_FLOOR:
            cands.append((f"polar_normuon_{sw_rho1}_simcc", dict(best_batch_cfg, **v4_sw, optimizer="polar_normuon", rho1_mode=sw_rho1, use_simcc=True)))
        else:
            print(f"[sweep] skipping polar_normuon (preflight status={pn_pf.get('status')} mfu={pn_pf.get('preflight_mfu')})", flush=True)
        if args.rho1_ref_ckpt is not None and args.rho1_ref_ckpt.is_file():
            cands.append(
                (
                    "tpu_muon_frozen_ref_simcc",
                    dict(best_batch_cfg, **v4_sw, optimizer="tpu_muon", rho1_mode="frozen_ref", rho1_ref_ckpt=str(args.rho1_ref_ckpt), use_simcc=True),
                )
            )
        sweep_heads_dir = args.out_dir / "sweep_heads"
        sweep_results: list[dict[str, Any]] = []
        saved_heads: dict[str, Path] = {}
        for cname, ccfg in cands:
            head_out = sweep_heads_dir / f"{cname}_heads.pt"
            try:
                r = _train_run(
                    name=cname,
                    cfg=ccfg,
                    packs=packs,
                    micro_val_items=micro_val_items,
                    img_store=img_store,
                    processor=processor,
                    device=device,
                    peak_tflops=peak_tflops,
                    hw_label=hw_label,
                    wall_clock_s=args.sweep_wall_s,
                    eval_every_s=0.0,
                    out_dir=args.out_dir,
                    decode_workers=args.decode_workers,
                    seed=args.seed,
                    export_final=False,
                    eval_bs=args.eval_bs,
                    save_head_ckpt_path=head_out,
                    use_three_stage_eval=bool(args.three_stage_eval),
                    stage1_multiscale_prob=float(args.stage1_multiscale_prob),
                    oversample_small_elements=bool(args.oversample_small_elements),
                )
                if head_out.is_file():
                    saved_heads[cname] = head_out
            except Exception as exc:
                r = {"name": cname, "status": f"error:{exc}", "cfg": ccfg, "micro_val_final_bal_s2": -1.0}
                print(f"[sweep] {cname} failed: {exc}", flush=True)
            sweep_results.append(r)
            summary["sweep"] = sweep_results
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if args.auto_arm_c_frozen_ref and (args.rho1_ref_ckpt is None or not args.rho1_ref_ckpt.is_file()):
            ab_ok = [r for r in sweep_results if r.get("status") == "ok" and float(r.get("achieved_mfu", 0.0)) >= STRICT_MFU_FLOOR and r["name"] in saved_heads]
            if ab_ok:
                ab_ok.sort(
                    key=lambda r: (
                        float(r["micro_val_final_bal_s2"]),
                        float(r["micro_val_final_extra"].get("pro_tiny_s2_acc", 0.0)),
                        -float(r["micro_val_final_extra"].get("v2_s2_err", 9999.0)),
                    ),
                    reverse=True,
                )
                ref_arm = ab_ok[0]
                win_opt = ref_arm["cfg"]["optimizer"]
                ref_path = saved_heads[ref_arm["name"]]
                arm_c_name = f"{win_opt}_frozen_ref_simcc"
                arm_c_cfg = dict(best_batch_cfg, **_v4_cfg_overrides(args), optimizer=win_opt, rho1_mode="frozen_ref", rho1_ref_ckpt=str(ref_path), use_simcc=True)
                print(f"[sweep] running Arm C {arm_c_name} using frozen ref from {ref_arm['name']} ({ref_path})", flush=True)
                try:
                    rc = _train_run(
                        name=arm_c_name,
                        cfg=arm_c_cfg,
                        packs=packs,
                        micro_val_items=micro_val_items,
                        img_store=img_store,
                        processor=processor,
                        device=device,
                        peak_tflops=peak_tflops,
                        hw_label=hw_label,
                        wall_clock_s=args.sweep_wall_s,
                        eval_every_s=0.0,
                        out_dir=args.out_dir,
                        decode_workers=args.decode_workers,
                        seed=args.seed,
                        export_final=False,
                        eval_bs=args.eval_bs,
                        use_three_stage_eval=bool(args.three_stage_eval),
                        stage1_multiscale_prob=float(args.stage1_multiscale_prob),
                        oversample_small_elements=bool(args.oversample_small_elements),
                    )
                except Exception as exc:
                    rc = {"name": arm_c_name, "status": f"error:{exc}", "cfg": arm_c_cfg, "micro_val_final_bal_s2": -1.0}
                    print(f"[sweep] {arm_c_name} failed: {exc}", flush=True)
                sweep_results.append(rc)
                summary["sweep"] = sweep_results
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        ok_cands = [r for r in sweep_results if r.get("status") == "ok" and float(r.get("achieved_mfu", 0.0)) >= STRICT_MFU_FLOOR]
        if not ok_cands:
            ok_cands = [r for r in sweep_results if r.get("status") == "ok"]
        if not ok_cands:
            raise RuntimeError("All sweep candidates failed!")
        ok_cands.sort(
            key=lambda r: (
                float(r["micro_val_final_bal_s2"]),
                float(r["micro_val_final_extra"].get("pro_tiny_s2_acc", 0.0)),
                -float(r["micro_val_final_extra"].get("v2_s2_err", 9999.0)),
            ),
            reverse=True,
        )
        summary["sweep_winner"] = {"name": ok_cands[0]["name"], "cfg": ok_cands[0]["cfg"], "bal_s2": ok_cands[0]["micro_val_final_bal_s2"]}
        print(f"[sweep] WINNER={summary['sweep_winner']}", flush=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if args.stage == "sweep":
            return 0

    # 4. Full winner training
    if args.stage in ("train", "all"):
        w_name, w_cfg = resolve_winner_config(args, summary, best_batch_cfg=best_batch_cfg)
        if bool(args.skip_sweep) and (args.winner_cfg_json is None or not args.winner_cfg_json.is_file()):
            summary["sweep_winner"] = {"name": w_name, "cfg": w_cfg, "skipped_sweep": True}
            print(f"[sweep] SKIPPED (--skip-sweep); launching full schedule with {w_name}", flush=True)
        full_res = _train_run(
            name=f"{w_name}_full",
            cfg=w_cfg,
            packs=packs,
            micro_val_items=micro_val_items,
            img_store=img_store,
            processor=processor,
            device=device,
            peak_tflops=peak_tflops,
            hw_label=hw_label,
            wall_clock_s=args.full_wall_s,
            eval_every_s=args.eval_every_s,
            out_dir=args.out_dir,
            decode_workers=args.decode_workers,
            seed=args.seed,
            export_final=True,
            leakage_report=leakage_report,
            cache_stats=cache_stats,
            eval_bs=args.eval_bs,
            use_three_stage_eval=bool(args.three_stage_eval),
            stage1_multiscale_prob=float(args.stage1_multiscale_prob),
            oversample_small_elements=bool(args.oversample_small_elements),
        )
        summary["full_train"] = full_res
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if str(full_res.get("status", "")) != "ok":
            print(
                f"[pipeline] ERROR full_train failed with status={full_res.get('status')!r}; aborting without eval.",
                flush=True,
            )
            return 2
        if args.stage == "train":
            return 0

    # 5. Untouched final_test ONCE (+ full 2,853 benchmark reports)
    if args.stage in ("eval", "all"):
        persisted_ft = summary.get("full_train")
        if isinstance(persisted_ft, dict) and str(persisted_ft.get("status", "")) != "ok":
            print(
                f"[pipeline] ERROR persisted full_train status={persisted_ft.get('status')!r} != 'ok'; "
                "refusing to evaluate stale merged_strict.",
                flush=True,
            )
            return 2
        unlocked = list(test_guard.unlock_for_final_audit(reason="stage_a_v3_final_untouched_audit_once"))
        reps = run_final_untouched_eval(
            merged_dir=args.out_dir / "merged_strict",
            final_test_items=unlocked,
            img_store=img_store,
            out_dir=args.out_dir,
            eval_bs=args.eval_bs,
            micro_val_items=micro_val_items,
            use_three_stage_eval=bool(args.three_stage_eval),
            use_tiled_2x2_eval=bool(args.tiled_2x2_eval),
            tile_frac=float(args.tile_frac),
            coord_mode=str(args.coord_mode),
            adaptive_tiling=bool(args.adaptive_tiling),
            tile_beam_k=int(args.tile_beam_k),
            keep_full_candidate=bool(args.keep_full_candidate),
            stage1_preset=str(args.stage1_preset) if "stage1_preset" in getattr(args, "_explicit_dests", set()) else "auto",
            use_local_3x3=bool(getattr(args, "use_local_3x3", False)),
            save_preds_path=getattr(args, "save_preds", None),
        )
        summary["untouched_final_test_reports"] = reps
        full_name = "eval_full_benchmarks_2853_3stage.json" if bool(args.three_stage_eval) else "eval_full_benchmarks_2853_2stage.json"
        full_json = args.out_dir / full_name
        if full_json.is_file():
            summary["full_benchmarks_2853_reports"] = json.loads(full_json.read_text(encoding="utf-8"))
        tiled_json = args.out_dir / "eval_untouched_final_test_tiled2x2.json"
        if tiled_json.is_file():
            summary["untouched_final_test_tiled2x2_reports"] = json.loads(tiled_json.read_text(encoding="utf-8"))
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

