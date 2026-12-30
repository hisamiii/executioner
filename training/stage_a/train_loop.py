"""Stage A SFT & GRPO bundle builder, stationary ref cache, and main training loop."""

from __future__ import annotations

import copy
import gc
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import torch

from optim_and_losses import (
    CoupledMarginalSimCCHead,
    HardFocusGroundingLoss,
    SimCCAuxHead,
    TrueRho1ReferenceScorer,
    compute_wsd_lr_scale,
)
from run_v6e_stage_a_v2 import (
    ModelEMA,
    _apply_selective_ac_mode,
    _cosine_lr,
    _maybe_enable_activation_checkpointing,
    _sync_device,
    apply_lr_scale,
    apply_stage_a_v2_compile,
    build_v2_optimizer,
    clear_shared_prefix_specs,
    compute_grounding_step_loss_v4,
    forward_k_packed_bundle,
    load_warm_start_bundle,
)
from stage_a.data_ingest import RawEvalItem
from stage_a.data_types import LFM3_MERGE_SIZE, LFM3_PATCH_DIM
from stage_a.eval_batched import (
    eval_three_stage_zero_gt_batched,
    eval_tiled_2x2_three_stage_zero_gt_batched,
    eval_two_stage_zero_gt_batched,
)
from stage_a.export import (
    _export_from_cpu_dicts,
    build_stripped_cpu_state_dict,
    export_stage_a_v2_bundle,
    run_post_export_hook,
)
from stage_a.encoding import lfm3_patchify_tensor, normalize_u8_to_lfm3_bf16
from stage_a.geometry import get_stage_a_v2_geometry, is_stage1_preset
from stage_a.leakage import LeakageGuardReport
from stage_a.hbm_preflight import (
    _get_hbm_stats_gib,
    check_stage_a_hbm_budget,
    estimate_v6e_hbm_gib,
    resolve_ac_mode,
)
from stage_a.prefetch import (
    MultiQueryPack,
    ThreadedMultiqueryPrefetcher,
    compute_pack_sampling_weights,
)
from stage_a_grpo import (
    OfflineRefLogitTable,
    StageAGrpoConfig,
    filter_bbox_only_packs,
    run_stage_a_grpo_step,
    _v12_18_effective_beta_kl,  # F2 (cat2): controller-aware effective KL beta for ref gating
)
import stage_a_grpo as _sag_v12  # F2 (cat2): module access for the v12_18 KL controller singleton
from v12.aepo_reward import AEPOConfig
from v12.data_filter import V12SamplingMixConfig
from v12.v12_config import V12GRPOConfig, V12SFTConfig, validate_v12_config
from train_executioner import (
    LFM3_VL_2B_PARAM_BREAKDOWN,
    LFM3_VL_2B_SPEC,
    STRICT_MFU_FLOOR,
    ExecutionerActionHeads,
    ExecutionerConfig,
    MotorHistoryEncoder,
    assert_mfu_meets_gate,
    build_patch_centers_and_step,
    build_stage_a_v2_param_groups,
    compute_uncertainty_aux_loss,  # F3 (cat2): v12_16 uncertainty aux loss
    enforce_mfu_gate,
    estimate_lfm3_stage_a_v2_flops,
    precompute_static_vision_kwargs,
)

class StationaryRefLogitCache:
    """Exact bounded CPU cache for frozen GRPO reference (pointer_logits, subpatch_xy).

    Only caches deterministic uncropped LetterboxTransform views (zero false hits on
    random crops, jitter, or hard negatives). Zero HBM footprint; exact bit-level parity
    when policy/ref run in identical BF16/FP32 dtype.
    """

    def __init__(self, max_mb: float = 256.0) -> None:
        self.max_bytes = int(max(0.0, float(max_mb)) * 1024 * 1024)
        self._used_bytes = 0
        self._store: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}
        self.hits = 0
        self.misses = 0
        self.batch_skips = 0
        self.batch_total = 0

    def __len__(self) -> int:
        return len(self._store)

    def lookup_batch(
        self,
        keys: Sequence[tuple[Any, ...] | None] | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        self.batch_total += 1
        if not keys or self.max_bytes <= 0:
            self.misses += 1
            return None
        ptr_list: list[torch.Tensor] = []
        sub_list: list[torch.Tensor] = []
        for k in keys:
            if k is None:
                self.misses += 1
                return None
            entry = self._store.get(k)
            if entry is None:
                self.misses += 1
                return None
            ptr_list.append(entry[0])
            sub_list.append(entry[1])
        self.hits += 1
        self.batch_skips += 1
        ptr = torch.stack(ptr_list, dim=0).to(device=device, non_blocking=True)
        sub = torch.stack(sub_list, dim=0).to(device=device, non_blocking=True)
        return ptr, sub

    def store_batch(
        self,
        keys: Sequence[tuple[Any, ...] | None] | None,
        pointer_logits: torch.Tensor,
        subpatch_xy: torch.Tensor,
    ) -> int:
        if not keys or self.max_bytes <= 0:
            return 0
        if len(keys) != int(pointer_logits.shape[0]) or len(keys) != int(subpatch_xy.shape[0]):
            return 0
        stored = 0
        ptr_cpu = pointer_logits.detach().cpu()
        sub_cpu = subpatch_xy.detach().cpu()
        for i, k in enumerate(keys):
            if k is None or k in self._store:
                continue
            p_row = ptr_cpu[i].contiguous()
            s_row = sub_cpu[i].contiguous()
            nbytes = int(p_row.numel() * p_row.element_size() + s_row.numel() * s_row.element_size())
            if self._used_bytes + nbytes > self.max_bytes:
                break
            self._store[k] = (p_row, s_row)
            self._used_bytes += nbytes
            stored += 1
        return stored

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._store),
            "used_mb": round(self._used_bytes / float(1024 * 1024), 2),
            "max_mb": round(self.max_bytes / float(1024 * 1024), 2),
            "hits": self.hits,
            "misses": self.misses,
            "batch_skips": self.batch_skips,
            "batch_total": self.batch_total,
            "hit_rate": round(self.batch_skips / float(max(self.batch_total, 1)), 4),
        }


def build_stationary_grpo_ref(
    base: torch.nn.Module,
    head: torch.nn.Module,
    device: torch.device,
    compile_mode: str = "none",
) -> tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]:
    """Instantiate stationary on-device BF16 GRPO reference policy BEFORE AC and torch.compile.

    Guarantees:
      - NEVER deepcopies a torch.compile-wrapped OptimizedModule (root OR nested submodule).
      - Stays stationary on `device` in eval mode with `requires_grad_(False)` (zero host-device thrash).
      - Disables activation checkpointing and strips `make_inputs_require_grad` hooks on
        `ref_inner`, `ref_inner.language_model`, `ref_inner.vision_tower`, and submodules.
      - Compiles `ref_base.model` cleanly via `apply_stage_a_v2_compile` when `compile_mode != "none"`.
    """
    if any(type(m).__name__ == "OptimizedModule" for m in base.modules()):
        raise RuntimeError(
            "build_stationary_grpo_ref must be called BEFORE torch.compile wraps base or any submodule!"
        )
    ref_base = copy.deepcopy(base).to(device=device).eval()
    for p_r in ref_base.parameters():
        p_r.requires_grad_(False)
    ref_inner = getattr(ref_base, "model", ref_base)
    for target in (
        ref_inner,
        getattr(ref_inner, "language_model", None),
        getattr(ref_inner, "vision_tower", None),
    ):
        if target is None:
            continue
        if hasattr(target, "gradient_checkpointing_disable"):
            try:
                target.gradient_checkpointing_disable()
            except Exception:
                pass
        if hasattr(target, "gradient_checkpointing"):
            try:
                target.gradient_checkpointing = False
            except Exception:
                pass
        if hasattr(target, "disable_input_require_grads"):
            try:
                target.disable_input_require_grads()
            except Exception:
                pass
    for mod in ref_inner.modules():
        if hasattr(mod, "gradient_checkpointing") and bool(getattr(mod, "gradient_checkpointing", False)):
            try:
                mod.gradient_checkpointing = False
            except Exception:
                pass
        if hasattr(mod, "_iz_persistent_capture"):
            try:
                delattr(mod, "_iz_persistent_capture")
            except Exception:
                try:
                    mod._iz_persistent_capture = None
                except Exception:
                    pass
        hooks = getattr(mod, "_forward_hooks", None)
        if hooks:
            drop_ids = [
                hid
                for hid, hfn in list(hooks.items())
                if any(
                    tok in str(getattr(hfn, "__qualname__", getattr(hfn, "__name__", type(hfn).__name__))).lower()
                    for tok in ("make_inputs_require_grad", "require_grad", "_midlayercapturehook", "_make_hook")
                )
            ]
            for hid in drop_ids:
                hooks.pop(hid, None)
        if hasattr(mod, "_require_grads_hook"):
            hook_handle = getattr(mod, "_require_grads_hook", None)
            if hook_handle is not None and hasattr(hook_handle, "remove"):
                try:
                    hook_handle.remove()
                except Exception:
                    pass
            try:
                mod._require_grads_hook = None
            except Exception:
                pass
    if str(compile_mode) != "none":
        apply_stage_a_v2_compile(ref_inner, str(compile_mode))

    ref_head = copy.deepcopy(head).to(device=device).eval()
    for p_r in ref_head.parameters():
        p_r.requires_grad_(False)
    return ref_base, ref_inner, ref_head


def resolve_warm_start_v12_head_config(
    ws_hcfg: dict[str, Any],
    *,
    innerzoom_enabled: bool,
    innerzoom_rank: int,
    innerzoom_fuse_hidden: int,
    use_subpatch_offset: int,
    subpatch_offset_hidden: int,
    subpatch_offset_uncertainty: int,
    use_uncertainty_cal: int,
    uncertainty_hidden_dim: int,
    uncertainty_query_dim: int,
    uncertainty_query_proj_dim: int,
    log_path: Any = None,
) -> dict[str, Any]:
    """Sync InnerZoom and v12 head enable flags & dimensions from warm-start head_config.json.

    R3-P1-2 fix: always syncs subpatch/uncertainty dimensions whenever the warm-start checkpoint
    enabled that head, even when the CLI already passed `--use-subpatch-offset 1` or
    `--use-uncertainty-cal 1` (preventing silent shape-skip of trained weights).
    """
    eff_enable_iz = bool(innerzoom_enabled)
    eff_iz_rank = int(innerzoom_rank)
    eff_iz_fuse = int(innerzoom_fuse_hidden)
    eff_use_subpatch = int(use_subpatch_offset)
    eff_subpatch_hidden = int(subpatch_offset_hidden)
    eff_subpatch_unc = int(subpatch_offset_uncertainty)
    eff_use_unc_cal = int(use_uncertainty_cal)
    eff_unc_hidden = int(uncertainty_hidden_dim)
    eff_unc_qdim = int(uncertainty_query_dim)
    eff_unc_qproj = int(uncertainty_query_proj_dim)
    if int(ws_hcfg.get("innerzoom_enabled", 0)) > 0:
        if not eff_enable_iz and log_path is not None:
            print(f"[v11] auto-enabled InnerZoom from warm-start {log_path}", flush=True)
        eff_enable_iz = True
        eff_iz_rank = int(ws_hcfg.get("innerzoom_rank", eff_iz_rank))
        eff_iz_fuse = int(ws_hcfg.get("innerzoom_fuse_hidden", eff_iz_fuse))
    if int(ws_hcfg.get("use_subpatch_offset", 0)) > 0:
        if eff_use_subpatch <= 0 and log_path is not None:
            print(f"[v12] auto-enabled SubPatchOffsetHead from warm-start {log_path}", flush=True)
        eff_use_subpatch = int(ws_hcfg.get("use_subpatch_offset", 1))
        eff_subpatch_hidden = int(ws_hcfg.get("subpatch_offset_hidden", eff_subpatch_hidden))
        eff_subpatch_unc = int(ws_hcfg.get("subpatch_offset_uncertainty", eff_subpatch_unc))
    if int(ws_hcfg.get("use_uncertainty_cal", 0)) > 0:
        if eff_use_unc_cal <= 0 and log_path is not None:
            print(f"[v12] auto-enabled UncertaintyCalibrationHead from warm-start {log_path}", flush=True)
        eff_use_unc_cal = int(ws_hcfg.get("use_uncertainty_cal", 1))
        eff_unc_hidden = int(ws_hcfg.get("uncertainty_hidden_dim", eff_unc_hidden))
        eff_unc_qdim = int(ws_hcfg.get("uncertainty_query_dim", eff_unc_qdim))
        eff_unc_qproj = int(ws_hcfg.get("uncertainty_query_proj_dim", eff_unc_qproj))
    return {
        "innerzoom_enabled": eff_enable_iz,
        "innerzoom_rank": eff_iz_rank,
        "innerzoom_fuse_hidden": eff_iz_fuse,
        "use_subpatch_offset": eff_use_subpatch,
        "subpatch_offset_hidden": eff_subpatch_hidden,
        "subpatch_offset_uncertainty": eff_subpatch_unc,
        "use_uncertainty_cal": eff_use_unc_cal,
        "uncertainty_hidden_dim": eff_unc_hidden,
        "uncertainty_query_dim": eff_unc_qdim,
        "uncertainty_query_proj_dim": eff_unc_qproj,
    }


def build_ema_merged_cpu_state_dict(
    module: torch.nn.Module,
    ema_tracker: ModelEMA | None,
    module_name: str,
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Build a full stripped CPU state_dict preserving frozen keys and overlaying EMA weights.

    R3-P0-1 + R5-P0-1 fix: ModelEMA intentionally skips frozen (`requires_grad=False`) tensors
    and non-persistent (`persistent=False`) buffers. Always start from the full module
    state_dict and only overlay keys already present in `sd` so strict reloads
    (`load_unified_action_heads`, `load_simcc_aux_head`, `verify_exact_reload_parity`)
    never see missing or unexpected non-persistent keys.
    """
    sd = {k: v.clone() for k, v in build_stripped_cpu_state_dict(module, dtype=dtype).items()}
    if ema_tracker is not None:
        for k, v in ema_tracker.get_state_dict(module_name, dtype=dtype).items():
            if k in sd:
                sd[k] = v
    return sd


def update_merge_report_for_final_ckpt(
    mr_path: Path,
    *,
    chosen: str,
    best_opt: int,
    best_score: float,
    final_sel_score: float,
    best_bal_score: float,
    final_score: float,
    export_rep: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Atomically update on-disk merge_report.json (both meta and top-level) for final ckpt."""
    if not mr_path.is_file():
        return None
    mr_doc = json.loads(mr_path.read_text(encoding="utf-8"))
    updated = {
        "chosen_ckpt": chosen,
        "best_opt": best_opt,
        "best_micro_val_sel_score": round(max(best_score, final_sel_score), 4),
        "final_micro_val_sel_score": round(final_sel_score, 4),
        "best_micro_val_bal_s2": round(best_bal_score if best_bal_score >= 0.0 else final_score, 4),
        "final_micro_val_bal_s2": round(final_score, 4),
    }
    mr_doc.setdefault("meta", {}).update(updated)
    mr_doc.update(updated)
    tmp_mr = mr_path.with_suffix(".json.tmp")
    tmp_mr.write_text(json.dumps(mr_doc, indent=2), encoding="utf-8")
    tmp_mr.replace(mr_path)
    if isinstance(export_rep, dict):
        export_rep.setdefault("meta", {}).update(updated)
        export_rep.update(updated)
    return mr_doc


def _make_fresh_v2_bundle(
    device: torch.device,
    seed: int,
    use_ac: bool,
    use_compile: bool,
    use_simcc: bool,
    optimizer_name: str,
    lr_llm: float,
    vision_lr_mult: float,
    lr_head_mult: float,
    weight_decay: float,
    normuon_beta2: float,
    rho1_mode: str,
    rho1_ref_ckpt: Path | None,
    compile_mode: str = "whole_lm",
    tpu_opt_foreach: bool = False,
    present_hidden: int = 0,
    pointer_dim: int = 256,
    pointer_num_heads: int = 1,
    stage1_preset: str = "stage1",
    init_from_merged: str | None = None,
    init_from_subfolder: str = "merged_strict",
    build_grpo_ref: bool = False,
    exclude_simcc_from_opt: bool = False,
    ac_mode: str | None = None,
    cautious_wd: bool = False,
    hw_label: str | None = None,
    use_coupled_simcc: bool = False,
    enable_innerzoom: bool = False,
    innerzoom_rank: int = 128,
    innerzoom_gamma_init: float = 0.0,
    # F1/F5 (cat2, 2026-12-23): v12 flags wired from the driver config (unified training/v12/).
    # Defaults preserve pre-fix behavior exactly.
    use_subpatch_offset: int = 0,
    subpatch_offset_hidden: int = 128,
    subpatch_offset_uncertainty: int = 0,
    subpatch_gate_mode: str = "none",
    subpatch_gate_topk: int = 3,
    use_uncertainty_cal: int = 0,
    uncertainty_hidden_dim: int = 32,
    uncertainty_query_dim: int = 0,
    uncertainty_query_proj_dim: int = 8,
    uncertainty_zero_grad_isolation: int = 1,
    uncertainty_loss_weight: float = 0.1,
    dynamo_cache_size_limit: int = 64,
) -> dict[str, Any]:
    from transformers import AutoModelForImageTextToText  # type: ignore

    torch.manual_seed(seed)
    base = AutoModelForImageTextToText.from_pretrained(
        LFM3_VL_2B_SPEC["hf_repo_id"], trust_remote_code=True, dtype=torch.bfloat16
    ).to(device).train()
    inner = base.model

    # Auto-detect InnerZoom + v12 precision heads (SubPatchOffsetHead, UncertaintyCalibrationHead)
    # from warm-start head_config.json so GRPO/resume can NEVER silently drop trained v12 weights!
    eff_enable_iz = bool(enable_innerzoom)
    eff_iz_rank = int(innerzoom_rank)
    eff_iz_fuse = 64
    eff_use_subpatch = int(use_subpatch_offset)
    eff_subpatch_hidden = int(subpatch_offset_hidden)
    eff_subpatch_unc = int(subpatch_offset_uncertainty)
    eff_use_unc_cal = int(use_uncertainty_cal)
    eff_unc_hidden = int(uncertainty_hidden_dim)
    eff_unc_qdim = int(uncertainty_query_dim)
    eff_unc_qproj = int(uncertainty_query_proj_dim)
    if init_from_merged:
        ws_root = Path(str(init_from_merged).strip())
        ws_dir = (ws_root / str(init_from_subfolder)) if (init_from_subfolder and (ws_root / str(init_from_subfolder)).is_dir()) else ws_root
        ws_hcfg_p = ws_dir / "head_config.json"
        if ws_hcfg_p.is_file():
            try:
                ws_hcfg = json.loads(ws_hcfg_p.read_text(encoding="utf-8"))
                synced = resolve_warm_start_v12_head_config(
                    ws_hcfg,
                    innerzoom_enabled=eff_enable_iz,
                    innerzoom_rank=eff_iz_rank,
                    innerzoom_fuse_hidden=eff_iz_fuse,
                    use_subpatch_offset=eff_use_subpatch,
                    subpatch_offset_hidden=eff_subpatch_hidden,
                    subpatch_offset_uncertainty=eff_subpatch_unc,
                    use_uncertainty_cal=eff_use_unc_cal,
                    uncertainty_hidden_dim=eff_unc_hidden,
                    uncertainty_query_dim=eff_unc_qdim,
                    uncertainty_query_proj_dim=eff_unc_qproj,
                    log_path=ws_hcfg_p,
                )
                eff_enable_iz = bool(synced["innerzoom_enabled"])
                eff_iz_rank = int(synced["innerzoom_rank"])
                eff_iz_fuse = int(synced["innerzoom_fuse_hidden"])
                eff_use_subpatch = int(synced["use_subpatch_offset"])
                eff_subpatch_hidden = int(synced["subpatch_offset_hidden"])
                eff_subpatch_unc = int(synced["subpatch_offset_uncertainty"])
                eff_use_unc_cal = int(synced["use_uncertainty_cal"])
                eff_unc_hidden = int(synced["uncertainty_hidden_dim"])
                eff_unc_qdim = int(synced["uncertainty_query_dim"])
                eff_unc_qproj = int(synced["uncertainty_query_proj_dim"])
            except Exception:
                pass

    g1_ecfg = get_stage_a_v2_geometry(stage1_preset)
    ecfg = ExecutionerConfig(
        d_model=LFM3_VL_2B_SPEC["d_model"],
        n_heads=LFM3_VL_2B_SPEC["n_heads"],
        n_kv_heads=LFM3_VL_2B_SPEC["n_kv_heads"],
        n_layers=LFM3_VL_2B_SPEC["n_layers"],
        ffn_dim=LFM3_VL_2B_SPEC["ffn_dim"],
        vocab_size=LFM3_VL_2B_SPEC["vocab_size"],
        num_patches_total=g1_ecfg["num_patches"],
        stage1_h=g1_ecfg["image_h"],
        stage1_w=g1_ecfg["image_w"],
        pointer_dim=int(pointer_dim),
        pointer_num_heads=int(pointer_num_heads),
        chunk_k=1,
        present_hidden=int(present_hidden),
        innerzoom_enabled=1 if eff_enable_iz else 0,
        innerzoom_rank=eff_iz_rank,
        innerzoom_fuse_hidden=eff_iz_fuse,
        innerzoom_gamma_init=float(innerzoom_gamma_init),
        # F1 + R2-P1-5: v12 flags wired from driver config & warm-start auto-detection
        use_subpatch_offset=eff_use_subpatch,
        subpatch_offset_hidden=eff_subpatch_hidden,
        subpatch_offset_uncertainty=eff_subpatch_unc,
        subpatch_gate_mode=str(subpatch_gate_mode),
        subpatch_gate_topk=int(subpatch_gate_topk),
        use_uncertainty_cal=eff_use_unc_cal,
        uncertainty_hidden_dim=eff_unc_hidden,
        uncertainty_query_dim=eff_unc_qdim,
        uncertainty_query_proj_dim=eff_unc_qproj,
        uncertainty_zero_grad_isolation=int(uncertainty_zero_grad_isolation),
        uncertainty_loss_weight=float(uncertainty_loss_weight),
        approx_model_params=LFM3_VL_2B_PARAM_BREAKDOWN["n_llm_non_emb"],
    )
    motor_hist_enc = MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model).to(device="cpu", dtype=torch.float16).eval()
    head = ExecutionerActionHeads(ecfg).to(device=device, dtype=torch.bfloat16).train()
    simcc_cls = CoupledMarginalSimCCHead if use_coupled_simcc else SimCCAuxHead
    simcc_head = (
        simcc_cls(d_model=ecfg.d_model, n_bins_x=256, n_bins_y=256).to(device=device, dtype=torch.bfloat16).train()
        if use_simcc
        else None
    )
    ws_rep: dict[str, Any] | None = None
    if init_from_merged:
        ws_rep = load_warm_start_bundle(
            init_from=str(init_from_merged),
            base_model=base,
            action_head=head,
            simcc_head=simcc_head,
            motor_hist_enc=motor_hist_enc,
            subfolder=str(init_from_subfolder),
            strict_heads=False,
        )
        dropped_iz = [k for k in ws_rep.get("head_unexpected_keys", []) if "iz_" in k]
        if dropped_iz:
            raise RuntimeError(
                f"warm-start refused to silently drop {len(dropped_iz)} InnerZoom keys ({dropped_iz[:4]}): "
                "pass --enable-innerzoom or ensure head_config.json has innerzoom_enabled=1"
            )
        dropped_v12_sp = [k for k in ws_rep.get("head_unexpected_keys", []) if "subpatch_offset_head" in k]
        if dropped_v12_sp:
            raise RuntimeError(
                f"warm-start refused to silently drop {len(dropped_v12_sp)} SubPatchOffsetHead keys ({dropped_v12_sp[:4]}): "
                "pass --use-subpatch-offset 1 or ensure head_config.json has use_subpatch_offset=1"
            )
        dropped_v12_unc = [k for k in ws_rep.get("head_unexpected_keys", []) if "uncertainty_head" in k]
        if dropped_v12_unc:
            raise RuntimeError(
                f"warm-start refused to silently drop {len(dropped_v12_unc)} UncertaintyCalibrationHead keys ({dropped_v12_unc[:4]}): "
                "pass --use-uncertainty-cal 1 or ensure head_config.json has use_uncertainty_cal=1"
            )
        # v12 P0-6 (F17): explicit warm-start guard/notice when subpatch_mlp -> subpatch_offset_head.
        if eff_use_subpatch > 0:
            dropped_sub = [k for k in ws_rep.get("head_unexpected_keys", []) if "subpatch_mlp" in k]
            if dropped_sub:
                print(
                    f"[v12] warm-start note (F17): skipped {len(dropped_sub)} legacy subpatch_mlp keys "
                    f"while initializing new SubPatchOffsetHead ({len(ws_rep.get('head_missing_keys', []))} missing head keys)",
                    flush=True,
                )
        print(
            f"[v4] warm-start from {ws_rep['bundle_dir']}: "
            f"bb={ws_rep['backbone_loaded_keys']} head={len(ws_rep['head_loaded_keys'])} "
            f"head_missing={len(ws_rep['head_missing_keys'])} simcc={len(ws_rep['simcc_loaded_keys'])}",
            flush=True,
        )
    rho1_scorer = None
    if rho1_mode == "frozen_ref":
        if rho1_ref_ckpt is None or not rho1_ref_ckpt.is_file():
            raise ValueError(f"frozen_ref requires existing --rho1-ref-ckpt, got {rho1_ref_ckpt!r}")
        ref_head = copy.deepcopy(head).to(device=device, dtype=torch.float32)
        if rho1_ref_ckpt.suffix == ".safetensors":
            from safetensors.torch import load_file  # type: ignore
            sd_ref = load_file(str(rho1_ref_ckpt), device="cpu")
        else:
            sd_ref = torch.load(rho1_ref_ckpt, map_location="cpu", weights_only=True)
        sub_ref = {k[len("head_step1.") :]: v.float() for k, v in sd_ref.items() if k.startswith("head_step1.")}
        if not sub_ref:
            raise ValueError(f"rho1 ref ckpt {rho1_ref_ckpt} missing head_step1.* keys")
        res_ref = ref_head.load_state_dict(sub_ref, strict=False)
        matched_ref = set(sub_ref) - set(res_ref.unexpected_keys)
        if not matched_ref:
            raise RuntimeError(f"rho1 ref ckpt {rho1_ref_ckpt} matched 0 head keys")
        rho1_scorer = TrueRho1ReferenceScorer(ref_head, mode="frozen", calibrated=True)

    effective_compile_mode = "none" if not use_compile else str(compile_mode)
    # Build stationary BF16 GRPO reference BEFORE enabling AC or compiling `inner`
    # (never deepcopy OptimizedModule or carry gradient-checkpointing/require-grad hooks!).
    ref_base = None
    ref_inner = None
    ref_head = None
    if build_grpo_ref:
        ref_base, ref_inner, ref_head = build_stationary_grpo_ref(
            base,
            head,
            device=device,
            compile_mode=effective_compile_mode,
        )
    eff_ac_mode = resolve_ac_mode(use_ac, ac_mode, hw_label=hw_label)
    use_ac = bool(use_ac and eff_ac_mode != "off")
    ckpt_enabled = _maybe_enable_activation_checkpointing(inner, use_ac)
    if use_ac and eff_ac_mode != "full":
        _apply_selective_ac_mode(inner, eff_ac_mode, hw_label=hw_label)

    param_groups = build_stage_a_v2_param_groups(
        inner,
        head,
        simcc_head=None if exclude_simcc_from_opt else simcc_head,
        lm_head=getattr(base, "lm_head", None),
        lr_llm=lr_llm,
        lr_vision_mult=vision_lr_mult,
        lr_head_mult=lr_head_mult,
        weight_decay=weight_decay,
        freeze_stage_b_heads=True,
    )
    applied_compile_mode = apply_stage_a_v2_compile(
        inner,
        effective_compile_mode,
        dynamo_cache_size_limit=int(dynamo_cache_size_limit),
    )

    opt_bundle = build_v2_optimizer(
        param_groups,
        optimizer_name=optimizer_name,
        device=device,
        normuon_beta2=normuon_beta2,
        use_bfloat16_moments=True,
        tpu_opt_foreach=tpu_opt_foreach,
        cautious_wd=bool(cautious_wd),
    )
    return {
        "base": base,
        "inner": inner,
        "head": head,
        "simcc_head": simcc_head,
        "motor_hist_enc": motor_hist_enc,
        "ecfg": ecfg,
        "rho1_scorer": rho1_scorer,
        "param_groups": param_groups,
        "opt_bundle": opt_bundle,
        "ckpt_enabled": ckpt_enabled,
        "ac_mode": eff_ac_mode,
        "compile_mode": applied_compile_mode,
        "ref_base": ref_base,
        "ref_inner": ref_inner,
        "ref_head": ref_head,
        "warm_start_report": ws_rep,
    }


def compute_eval_selection_score(
    bal_score: float,
    extra: dict[str, Any],
    stage1_preset: str,
) -> float:
    """Compute canonical checkpoint selection metric (v12 P0-1 like-for-like fix).

    On `stage1_m1008`, weights balanced 3-stage/2-stage accuracy (0.85) with Stage-1
    ScreenSpot-Pro accuracy (0.15) so peak checkpoints are consistently compared on the
    exact same scale across mid-evals and final eval.
    """
    bal = float(bal_score)
    if str(stage1_preset) == "stage1_m1008":
        return 0.85 * bal + 0.15 * float(extra.get("pro_s1_acc", 0.0))
    return bal


def resolve_warm_start_freeze_backbone_steps(
    cfg_freeze_steps: int | None,
    warm_start_report: dict[str, Any] | None,
    *,
    explicit_freeze_steps: bool = False,
    default_missing_head_freeze_steps: int = 50,
) -> int:
    """Ensure safe backbone freeze warmup when warm-starting with newly initialized head keys.

    If `cfg_freeze_steps > 0`, always honors it. If `cfg_freeze_steps == 0` and
    `warm_start_report` has `head_missing_keys > 0` without an explicit user override,
    automatically enables `default_missing_head_freeze_steps` (default 50) so fresh
    InnerZoom / SubPatchOffsetHead layers warm up before unfreezing the backbone.
    """
    req = max(0, int(cfg_freeze_steps or 0))
    if req > 0:
        return req
    if explicit_freeze_steps or not isinstance(warm_start_report, dict):
        return 0
    missing = warm_start_report.get("head_missing_keys") or ()
    # R3-P0-1 defense-in-depth: frozen Stage-B keys (mouse_delta/hid_bitmask/type_slot/state_transition)
    # are not trained in Stage A and must never trigger a spurious 50-step GRPO backbone freeze.
    _FROZEN_STAGE_B_PREFIXES = ("mouse_delta.", "hid_bitmask.", "type_slot.", "state_transition.")
    trainable_missing = [
        k for k in missing if not str(k).startswith(_FROZEN_STAGE_B_PREFIXES)
    ]
    if len(trainable_missing) > 0:
        return max(0, int(default_missing_head_freeze_steps))
    return 0


def estimate_live_total_opt_steps(
    wall_clock_s: float,
    opt_steps: int,
    train_elapsed_s: float,
    pf_wall_s: float,
    *,
    live_step_ema_s: float | None = None,
    max_opt_steps: int = 0,
    target_epochs_opt: int = 0,
) -> int:
    """Estimate total optimizer steps for WSD/cosine schedules without truncating cooldown.

    - Explicit `max_opt_steps > 0`: deterministic step horizon (exact cooldown to min_ratio).
    - Wall-clock mode: incorporates live observed step time (including EMA / logging / IO)
      so WSD cooldown always completes cleanly to `lr_min_ratio` before wall-clock expires.
    """
    if int(max_opt_steps) > 0:
        return max(1, int(max_opt_steps))
    eff_step_s = max(float(pf_wall_s), 0.05)
    if live_step_ema_s is not None and float(live_step_ema_s) > 0.0:
        if int(opt_steps) >= 2:
            eff_step_s = max(float(live_step_ema_s), 0.05)
        else:
            eff_step_s = max(eff_step_s, float(live_step_ema_s))
    remaining_s = max(0.0, float(wall_clock_s) - max(0.0, float(train_elapsed_s)))
    rem_steps = int(round(remaining_s / eff_step_s))
    est = max(int(opt_steps) + 1, int(opt_steps) + rem_steps)
    # P1-3a fix: when wall-clock binds below target_epochs_opt, min (not max!) ensures WSD cooldown finishes!
    if int(target_epochs_opt) > 0:
        est = min(est, int(target_epochs_opt))
    return max(int(opt_steps) + 1, est)


def resolve_ema_store_device_and_dtype(
    device: torch.device,
    hw_label: str,
    ema_device: str | None = "auto",
    ema_dtype: str | None = None,
) -> tuple[torch.device | str, torch.dtype]:
    """Select on-GPU BF16/FP32 EMA on 48+ GiB CUDA GPUs (G4/H100) vs CPU FP32 on TPU/CPU."""
    dev_key = str(ema_device or "auto").strip().lower()
    if dev_key == "cpu":
        store_dev: torch.device | str = "cpu"
    elif dev_key in ("gpu", "cuda"):
        store_dev = device if device.type == "cuda" else "cpu"
    elif dev_key == "auto":
        if device.type == "cuda":
            from stage_a.hbm_preflight import _infer_hbm_gib_for_ac

            hbm_gib = _infer_hbm_gib_for_ac(hw_label=hw_label)
            store_dev = device if (hbm_gib is None or hbm_gib >= 48.0) else "cpu"
        else:
            store_dev = "cpu"
    else:
        store_dev = torch.device(dev_key)

    resolved_dev = store_dev if isinstance(store_dev, torch.device) else torch.device(store_dev)
    dtype_val = ModelEMA._parse_store_dtype(ema_dtype, resolved_dev)
    return store_dev, dtype_val


def resolve_grpo_offline_ref_for_batch(
    offline_ref_table: OfflineRefLogitTable | None,
    raw_b: dict[str, Any],
    *,
    beta_kl: float,
    device: torch.device,
    dtype: torch.dtype,
    has_live_ref: bool,
    skip_uncached: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, bool, str]:
    """Resolve offline FP16 GRPO ref logits for a batch without crashing on uncached views.

    Returns: `(ref_pointer_logits, ref_subpatch_xy, skip_kl, status)` where `status` is one of:
      - `'disabled'`: beta_kl == 0 or no offline_ref_table loaded
      - `'offline_hit'`: served directly from compact FP16 OfflineRefLogitTable
      - `'live_fallback'`: table missed and live ref model is present
      - `'skipped_uncached'`: table missed, no live ref (16 GiB V5E1 mode), KL cleanly skipped
    """
    if float(beta_kl) == 0.0 or offline_ref_table is None:
        return None, None, float(beta_kl) == 0.0, "disabled"
    ref_keys = raw_b.get("_offline_ref_keys")
    if ref_keys is None:
        ref_keys = raw_b.get("_ref_cache_keys")
    offline_hit = offline_ref_table.lookup_batch(ref_keys, device, dtype=dtype)
    if offline_hit is not None:
        return offline_hit[0], offline_hit[1], False, "offline_hit"
    if has_live_ref:
        return None, None, False, "live_fallback"
    if skip_uncached:
        return None, None, True, "skipped_uncached"
    raise RuntimeError(
        "offline_ref_table missed batch keys with no live ref model instantiated; "
        "enable --grpo-offline-ref-skip-uncached, precompute all active queries, or set --grpo-beta-kl 0.0"
    )


def validate_train_run_v12_cfg(cfg: dict[str, Any]) -> None:
    """R5-P2-1: Fail-closed v12 config guard inside `_train_run` for direct callers / --winner-cfg-json.

    Mirrors `parse_pipeline_args` + `validate_v12_config` whenever `v12_preset` or v12 mode is
    active (checking `lr_llm`, `vision_lr_mult`, `max_pack_weight_ratio`, `ema_decay`, and GRPO
    AEPO / difficulty bounds) while leaving legacy non-v12 configs untouched.
    """
    raw_preset = str(cfg.get("v12_preset", "none") or "none").strip().lower()
    if raw_preset not in ("none", "sft", "grpo"):
        raise ValueError(f"unsupported v12_preset={raw_preset!r} (expected 'none', 'sft', or 'grpo')")
    use_rlvr_grpo = bool(cfg.get("rlvr_grpo", False))
    grpo_aepo_active = bool(cfg.get("grpo_use_aepo_adv_norm", False)) or bool(cfg.get("grpo_aepo_dynamic_kl", False))
    grpo_v12_active = (raw_preset == "grpo") or (
        use_rlvr_grpo
        and (
            grpo_aepo_active
            or bool(cfg.get("grpo_use_tiny_iou_shaper", False))
            or bool(cfg.get("use_subpatch_offset", 0))
            or bool(cfg.get("use_uncertainty_cal", 0))
        )
    )
    sft_v12_active = (raw_preset == "sft") or (
        (not use_rlvr_grpo)
        and (bool(cfg.get("use_subpatch_offset", 0)) or bool(cfg.get("use_uncertainty_cal", 0)))
    )

    if grpo_v12_active:
        if raw_preset == "grpo" and not use_rlvr_grpo:
            raise ValueError("v12_preset='grpo' requires rlvr_grpo=True")
        lr_llm = float(cfg.get("lr_llm", 1e-3))
        vision_lr_mult = float(cfg.get("vision_lr_mult", 0.35))
        ema_decay = float(cfg.get("ema_decay", 0.0))
        mpr = cfg.get("max_pack_weight_ratio", None)
        if mpr is None or float(mpr) <= 0.0 or float(mpr) > 3.0:
            raise ValueError(
                f"v12 GRPO requires 0 < max_pack_weight_ratio <= 3.0 (got {mpr!r}; pass --max-pack-weight-ratio 3.0)"
            )
        use_tiny_iou = bool(cfg.get("grpo_use_tiny_iou_shaper", False))
        eff_chained = float(cfg.get("grpo_chained_frac", 0.0 if use_tiny_iou else 0.25))
        validate_v12_config(
            V12GRPOConfig(
                lr_llm=lr_llm,
                vision_lr_mult=vision_lr_mult,
                ema_decay=ema_decay,
                innerzoom_aux_weight=float(cfg.get("grpo_innerzoom_aux_weight", 0.0)),
                group_size=int(cfg.get("grpo_group_size", 8)),
                ppo_epochs=max(1, int(cfg.get("grpo_ppo_epochs", 1))),
                grpo_chained_frac=eff_chained,
                use_tiny_iou_shaper=use_tiny_iou,
                aepo=AEPOConfig(
                    clip_eps_pos=float(cfg.get("grpo_aepo_eps_pos", 0.20)),
                    clip_eps_neg=float(cfg.get("grpo_aepo_eps_neg", 0.30)),
                ),
                difficulty_min_pass_rate=float(cfg.get("grpo_min_p_hit", 0.0)),
                difficulty_max_pass_rate=float(cfg.get("grpo_max_p_hit", 0.95)),
                sampling_mix=V12SamplingMixConfig(
                    max_pack_weight_ratio=float(mpr),
                    grpo_exclude_point_only=True,
                ),
            )
        )
        return

    if sft_v12_active:
        if raw_preset == "sft" and use_rlvr_grpo:
            raise ValueError("v12_preset='sft' cannot be combined with rlvr_grpo=True")
        lr_llm = float(cfg.get("lr_llm", 1e-3))
        vision_lr_mult = float(cfg.get("vision_lr_mult", 0.35))
        ema_decay = float(cfg.get("ema_decay", 0.0))
        mpr = cfg.get("max_pack_weight_ratio", None)
        if not (0.0 < lr_llm <= 2e-4):
            raise ValueError(
                f"v12 SFT requires 0 < lr_llm <= 2e-4 (got {lr_llm}; pass --lr-llm 5e-5 or --v12-preset sft)"
            )
        if vision_lr_mult < 0.0 or (lr_llm * vision_lr_mult) > 1e-4:
            raise ValueError(
                f"v12 SFT requires vision_lr <= 1e-4 (got {lr_llm * vision_lr_mult:.2e}; "
                "pass --lr-llm 5e-5 --vision-lr-mult 0.5)"
            )
        if mpr is None or float(mpr) <= 0.0 or float(mpr) > 3.0:
            raise ValueError(
                f"v12 SFT requires 0 < max_pack_weight_ratio <= 3.0 (got {mpr!r}; pass --max-pack-weight-ratio 3.0)"
            )
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"v12 SFT requires ema_decay in [0, 1), got {ema_decay!r}")
        if raw_preset == "sft":
            eff_freeze = int(cfg.get("freeze_backbone_steps", 0))
            if eff_freeze <= 0 and cfg.get("init_from_merged") and not bool(cfg.get("_freeze_backbone_steps_explicit", False)):
                eff_freeze = 50
            validate_v12_config(
                V12SFTConfig(
                    freeze_backbone_steps=eff_freeze,
                    lr_llm=lr_llm,
                    vision_lr_mult=vision_lr_mult,
                    lr_head_mult=float(cfg.get("lr_head_mult", 1.0)),
                    ema_decay=ema_decay,
                    use_subpatch_offset=bool(cfg.get("use_subpatch_offset", 0)),
                    use_innerzoom_sparse=bool(cfg.get("enable_innerzoom", False)),
                    use_uncertainty_cal=bool(cfg.get("use_uncertainty_cal", 0)),
                    stage1_multiscale_prob=float(cfg.get("stage1_multiscale_prob", 0.0)),
                    hard_neg_prob=float(cfg.get("hard_neg_prob", 0.0)),
                    shared_visual_prefix=bool(cfg.get("shared_visual_prefix", False)),
                    pack_k=int(cfg.get("pack_k", 1)),
                    sampling_mix=V12SamplingMixConfig(max_pack_weight_ratio=float(mpr)),
                )
            )


def _train_run(
    name: str,
    cfg: dict[str, Any],
    packs: list[MultiQueryPack],
    micro_val_items: list[RawEvalItem],
    img_store: dict[str, bytes],
    processor: Any,
    device: torch.device,
    peak_tflops: float,
    hw_label: str,
    wall_clock_s: float,
    eval_every_s: float,
    out_dir: Path,
    decode_workers: int,
    seed: int,
    export_final: bool = False,
    leakage_report: LeakageGuardReport | None = None,
    cache_stats: dict[str, Any] | None = None,
    eval_bs: int = 8,
    preflight_only: bool = False,
    save_head_ckpt_path: Path | None = None,
    use_three_stage_eval: bool = True,
    stage1_multiscale_prob: float = 0.45,
    oversample_small_elements: bool = True,
) -> dict[str, Any]:
    # R2-P0-1 + R2-P1-5 + R5-P2-1: fail-closed validation of v12 configs (direct callers / --winner-cfg-json)
    validate_train_run_v12_cfg(cfg)
    mfu_floor = enforce_mfu_gate(float(STRICT_MFU_FLOOR))
    b_s1 = int(cfg["stage1_batch_images"])
    b_s2 = int(cfg["stage2_batch_images"])
    pack_k = int(cfg["pack_k"])
    grad_accum = int(cfg["grad_accum"])
    use_ac = bool(cfg["activation_checkpointing"])
    ac_mode = str(cfg["ac_mode"]).lower() if cfg.get("ac_mode") else None
    opt_name = str(cfg["optimizer"])
    rho1_mode = str(cfg["rho1_mode"])
    rho1_ref_ckpt = Path(cfg["rho1_ref_ckpt"]) if cfg.get("rho1_ref_ckpt") else None
    use_simcc = bool(cfg["use_simcc"])
    use_rlvr_grpo = bool(cfg.get("rlvr_grpo", False))
    use_shared_prefix = bool(cfg.get("shared_visual_prefix", False))
    cautious_wd = bool(cfg.get("cautious_wd", False))
    grpo_beta_kl = float(cfg.get("grpo_beta_kl", 0.02))
    grpo_ppo_epochs = max(1, int(cfg.get("grpo_ppo_epochs", 1)))
    grpo_offline_ref_skip_uncached = bool(cfg.get("grpo_offline_ref_skip_uncached", True))
    grpo_ref_logits_path = cfg.get("grpo_ref_logits_path")
    offline_ref_hits = 0
    offline_ref_uncached_skips = 0
    offline_ref_table: OfflineRefLogitTable | None = None
    stage1_preset = str(cfg.get("stage1_preset", "stage1"))
    buckets = (stage1_preset, "stage2")
    if use_rlvr_grpo and grpo_ref_logits_path:
        rp = Path(grpo_ref_logits_path)
        if not rp.is_file():
            raise FileNotFoundError(f"grpo_ref_logits_path not found: {rp}")
        offline_ref_table = OfflineRefLogitTable.load(rp)
        if offline_ref_table.stage not in buckets:
            raise ValueError(
                f"offline_ref_table stage={offline_ref_table.stage!r} does not match active run buckets {buckets}"
            )
        exp_patches = int(get_stage_a_v2_geometry(offline_ref_table.stage)["num_patches"])
        got_patches = int(offline_ref_table.ref_pointer_logits.shape[-1])
        if got_patches != exp_patches:
            raise ValueError(
                f"offline_ref_table width mismatch for stage={offline_ref_table.stage!r}: "
                f"expected {exp_patches} patches, got {got_patches}"
            )

    ema_decay_pre = float(cfg.get("ema_decay", 0.995))
    ema_dev_pre, ema_dt_pre = resolve_ema_store_device_and_dtype(
        device,
        hw_label,
        ema_device=cfg.get("ema_device", "auto"),
        ema_dtype=cfg.get("ema_dtype"),
    )
    ema_on_gpu_pre = bool(ema_decay_pre > 0.0 and str(ema_dev_pre).startswith("cuda"))
    ema_dtype_pre_str = "fp32" if ema_dt_pre == torch.float32 else "bf16"
    max_text_tokens_pre = int(cfg["max_text_tokens"]) if cfg.get("max_text_tokens") is not None else None
    grpo_aepo_dyn_kl_pre = bool(cfg.get("grpo_aepo_dynamic_kl", False))
    hbm_ok, hbm_est, hbm_limit_gib = check_stage_a_hbm_budget(
        hw_label=hw_label,
        stage1_preset=stage1_preset,
        b_s1=b_s1,
        b_s2=b_s2,
        pack_k=pack_k,
        use_ac=use_ac,
        opt_name=opt_name,
        use_rlvr_grpo=use_rlvr_grpo,
        ac_mode=ac_mode,
        beta_kl=grpo_beta_kl,
        has_offline_ref=(offline_ref_table is not None),
        shared_visual_prefix=use_shared_prefix,
        max_text_tokens=max_text_tokens_pre,
        ema_on_gpu=ema_on_gpu_pre,
        ema_dtype=ema_dtype_pre_str,
        aepo_dynamic_kl=grpo_aepo_dyn_kl_pre,
    )
    # P0-12 fix: enforce HBM abort on ALL accelerators (g4, h100, rtx_pro_6000, a100, tpu_v6e, etc.)!
    if str(hw_label).strip().lower() != "cpu" and not hbm_ok:
        return {"name": name, "status": "skipped_hbm", "hbm_est": hbm_est, "hbm_limit_gib": hbm_limit_gib}

    compile_mode = "none" if not bool(cfg.get("single_graph_compile", True)) else str(cfg.get("compile_mode", "whole_lm"))
    print(
        f"\n=== START {name} | opt={opt_name} rho1={rho1_mode} simcc={use_simcc} "
        f"b=({b_s1},{b_s2}) k={pack_k} ga={grad_accum} ac={use_ac} compile={compile_mode} "
        f"wall={wall_clock_s:.0f}s | hbm_est={hbm_est} ===",
        flush=True,
    )
    freeze_backbone_steps = int(cfg.get("freeze_backbone_steps", 0))
    tiny_px_threshold = float(cfg.get("tiny_px_threshold", 25.0))
    tiny_icon_mult = float(cfg.get("tiny_icon_mult", 3.0))
    grpo_simcc_aux_w = float(cfg.get("grpo_simcc_aux_weight", 0.1))
    grpo_ref_cache_mb = float(cfg.get("grpo_ref_cache_mb", 0.0))
    if use_rlvr_grpo and grpo_ref_cache_mb > 0.0 and device.type not in ("cuda", "cpu"):
        print(
            f"[{name}] disabling StationaryRefLogitCache on device={device.type} to preserve zero hot-path host syncs",
            flush=True,
        )
    ref_logit_cache = (
        StationaryRefLogitCache(max_mb=grpo_ref_cache_mb)
        if (use_rlvr_grpo and grpo_ref_cache_mb > 0.0 and device.type in ("cuda", "cpu"))
        else None
    )
    if use_rlvr_grpo:
        packs, grpo_weights = filter_bbox_only_packs(
            packs,
            tiny_px_threshold=tiny_px_threshold,
            tiny_icon_mult=tiny_icon_mult,
        )
        if offline_ref_table is not None:
            packs, diff_stats = offline_ref_table.filter_packs(
                packs,
                stage=offline_ref_table.stage,
                min_p_hit=float(cfg.get("grpo_min_p_hit", 0.0)),
                max_p_hit=float(cfg.get("grpo_max_p_hit", 0.95)),
                max_impossible_d_err_px=float(cfg.get("grpo_max_impossible_d_err_px", 500.0)),
            )
            print(f"[{name}] offline GRPO difficulty filter: {diff_stats}", flush=True)
            packs, grpo_weights = filter_bbox_only_packs(
                packs,
                tiny_px_threshold=tiny_px_threshold,
                tiny_icon_mult=tiny_icon_mult,
            )
        if not packs:
            raise RuntimeError("RLVR GRPO requires at least one bbox-annotated desktop pack after excluding point-only rows!")
        # Audit #2 P1-4 + R2-P1-1: honor synth_max_frac, dense_desktop_mult, windows_desktop_mult, max_pack_weight_ratio, and pack_k in GRPO too!
        sample_weights = compute_pack_sampling_weights(
            packs,
            small_px_threshold=tiny_px_threshold,
            small_weight_mult=tiny_icon_mult,
            dense_desktop_mult=float(cfg.get("dense_desktop_mult", 2.0)),
            windows_desktop_mult=float(cfg.get("windows_desktop_mult", 1.4)),
            max_weight_ratio=cfg.get("max_pack_weight_ratio"),
            synth_max_frac=cfg.get("synth_max_frac"),
            pack_k=pack_k,
        )

    # F2 (cat2): a dynamic-KL run may need a live ref even when config beta_kl == 0, because the
    # controller can raise beta above zero at runtime (ref log-probs must exist whenever the
    # effective beta is non-zero).
    need_live_grpo_ref = bool(use_rlvr_grpo and (grpo_beta_kl > 0.0 or bool(cfg.get("grpo_aepo_dynamic_kl", False))) and offline_ref_table is None)
    bundle = _make_fresh_v2_bundle(
        device=device,
        seed=seed,
        use_ac=use_ac,
        use_compile=bool(cfg.get("single_graph_compile", True)),
        use_simcc=use_simcc,
        optimizer_name=opt_name,
        lr_llm=float(cfg.get("lr_llm", 1e-3)),
        vision_lr_mult=float(cfg.get("vision_lr_mult", 0.35)),
        lr_head_mult=float(cfg.get("lr_head_mult", 1.0)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        normuon_beta2=float(cfg.get("normuon_beta2", 0.95)),
        rho1_mode=rho1_mode,
        rho1_ref_ckpt=rho1_ref_ckpt,
        compile_mode=compile_mode,
        tpu_opt_foreach=bool(cfg.get("tpu_opt_foreach", False)),
        present_hidden=int(cfg.get("present_hidden", 256)) if bool(cfg.get("use_present_head", True)) else 0,
        pointer_dim=int(cfg.get("pointer_dim", 256)),
        pointer_num_heads=int(cfg.get("pointer_num_heads", 1)),
        stage1_preset=stage1_preset,
        init_from_merged=cfg.get("init_from_merged"),
        init_from_subfolder=str(cfg.get("init_from_subfolder", "merged_strict")),
        build_grpo_ref=need_live_grpo_ref,
        exclude_simcc_from_opt=(use_rlvr_grpo and grpo_simcc_aux_w <= 0.0),
        ac_mode=ac_mode,
        cautious_wd=cautious_wd,
        hw_label=hw_label,
        use_coupled_simcc=bool(cfg.get("use_coupled_simcc", False)),
        enable_innerzoom=bool(cfg.get("enable_innerzoom", False)),
        innerzoom_rank=int(cfg.get("innerzoom_rank", 128)),
        innerzoom_gamma_init=float(cfg.get("innerzoom_gamma_init", 0.0)),
        # F1/F5 (cat2): v12 flags from the driver config dict
        use_subpatch_offset=int(cfg.get("use_subpatch_offset", 0)),
        subpatch_offset_hidden=int(cfg.get("subpatch_offset_hidden", 128)),
        subpatch_offset_uncertainty=int(cfg.get("subpatch_offset_uncertainty", 0)),
        subpatch_gate_mode=str(cfg.get("subpatch_gate_mode", "none")),
        subpatch_gate_topk=int(cfg.get("subpatch_gate_topk", 3)),
        use_uncertainty_cal=int(cfg.get("use_uncertainty_cal", 0)),
        uncertainty_hidden_dim=int(cfg.get("uncertainty_hidden_dim", 32)),
        uncertainty_query_dim=int(cfg.get("uncertainty_query_dim", 0)),
        uncertainty_query_proj_dim=int(cfg.get("uncertainty_query_proj_dim", 8)),
        uncertainty_zero_grad_isolation=int(cfg.get("uncertainty_zero_grad_isolation", 1)),
        uncertainty_loss_weight=float(cfg.get("uncertainty_loss_weight", 0.1)),
        dynamo_cache_size_limit=int(cfg.get("dynamo_cache_size_limit", 64)),
    )
    ws_rep = bundle.get("warm_start_report")
    resolved_freeze = resolve_warm_start_freeze_backbone_steps(
        freeze_backbone_steps,
        ws_rep,
        explicit_freeze_steps=bool(cfg.get("_freeze_backbone_steps_explicit", False)),
    )
    if resolved_freeze != freeze_backbone_steps:
        print(
            f"[{name}] v12 P0-4 warm-start guard: auto-enabled freeze_backbone_steps={resolved_freeze} "
            f"(head_missing={len((ws_rep or {}).get('head_missing_keys', ()))})",
            flush=True,
        )
        freeze_backbone_steps = resolved_freeze
    base = bundle["base"]
    inner = bundle["inner"]
    head = bundle["head"]
    simcc_head = bundle["simcc_head"]
    motor_hist_enc = bundle["motor_hist_enc"]
    ecfg = bundle["ecfg"]
    rho1_scorer = bundle["rho1_scorer"]
    param_groups = bundle["param_groups"]
    opt_bundle = bundle["opt_bundle"]
    ref_base_eval = bundle.get("ref_base")
    ref_inner_eval = bundle.get("ref_inner")
    ref_head_eval = bundle.get("ref_head")
    tile_routing_weight = float(cfg.get("tile_routing_weight", 0.5))
    _use_tiny_shaper = bool(cfg.get("grpo_use_tiny_iou_shaper", False))
    _raw_chained_frac = float(cfg.get("grpo_chained_frac", 0.25))
    if _use_tiny_shaper and _raw_chained_frac > 0.0:
        print(
            f"[{name}] v12 P0-6 (F7): forcing grpo_chained_frac=0.0 (was {_raw_chained_frac}) "
            "because grpo_use_tiny_iou_shaper=True (prevents 50/50 reward-scale mixing)",
            flush=True,
        )
        _eff_chained_frac = 0.0
    else:
        _eff_chained_frac = _raw_chained_frac
    grpo_cfg = StageAGrpoConfig(
        group_size=int(cfg.get("grpo_group_size", 8)),
        chained_batch_frac=_eff_chained_frac,
        tau=float(cfg.get("grpo_patch_temp", cfg.get("grpo_tau", 1.4))),
        sub_sigma=float(cfg.get("grpo_sub_sigma", 0.15)),
        sub_lp_weight=float(cfg.get("grpo_sub_lp_weight", 0.1)),
        clip_eps=float(cfg.get("grpo_clip_eps", 0.2)),
        beta_kl=float(cfg.get("grpo_beta_kl", 0.02)),
        stage1_dense_weight=float(cfg.get("grpo_stage1_dense_weight", 0.35)),
        use_gui_g2_reward=bool(cfg.get("grpo_use_gui_g2", True)),
        gui_g2_alpha=float(cfg.get("grpo_gui_g2_alpha", 0.5)),
        gui_g2_hit_bonus=float(cfg.get("grpo_gui_g2_hit_bonus", 0.5)),
        use_aepo=bool(cfg.get("grpo_use_aepo", True)),
        aepo_target_entropy_frac=float(cfg.get("grpo_aepo_target_entropy", 0.20)),
        aepo_entropy_coef=float(cfg.get("grpo_aepo_entropy_coef", 0.02)),
        present_bce_weight=float(cfg.get("present_bce_weight", 0.5)),
        tile_loss_weight=float(cfg.get("grpo_tile_loss_weight", tile_routing_weight)),
        sft_anchor_weight=float(cfg.get("grpo_sft_anchor_weight", 0.15)),
        simcc_aux_weight=grpo_simcc_aux_w,
        # P0-7 fix: default GRPO innerzoom_aux_weight to 0.0 (never inherit SFT's 0.15!).
        innerzoom_aux_weight=float(cfg.get("grpo_innerzoom_aux_weight", 0.0)),
        teacher_kd_lambda=float(cfg.get("teacher_kd_lambda", 0.0)),
        teacher_kd_temp=float(cfg.get("teacher_kd_temp", 1.5)),
        log_every=int(cfg.get("grpo_log_every", 10)),
        tiny_px_threshold=tiny_px_threshold,
        tiny_icon_mult=tiny_icon_mult,
        ppo_epochs=grpo_ppo_epochs,
        # F1 (cat2): v12_17 / v12_18 flags from the driver config (defaults preserve pre-fix behavior)
        use_tiny_iou_shaper=bool(cfg.get("grpo_use_tiny_iou_shaper", False)),
        tiny_iou_gate_to_tiny=bool(cfg.get("grpo_tiny_iou_gate_to_tiny", False)),
        use_aepo_adv_norm=bool(cfg.get("grpo_use_aepo_adv_norm", False)),
        aepo_eps_pos=float(cfg.get("grpo_aepo_eps_pos", 0.20)),
        aepo_eps_neg=float(cfg.get("grpo_aepo_eps_neg", 0.30)),
        aepo_dynamic_kl=bool(cfg.get("grpo_aepo_dynamic_kl", False)),
        aepo_target_kl=float(cfg.get("grpo_aepo_target_kl", 0.04)),
        aepo_kl_min_beta=float(cfg.get("grpo_aepo_kl_min_beta", 0.005)),
        aepo_kl_max_beta=float(cfg.get("grpo_aepo_kl_max_beta", 0.25)),
        aepo_kl_lr=float(cfg.get("grpo_aepo_kl_lr", 0.5)),
        aepo_kl_deadband=float(cfg.get("grpo_aepo_kl_deadband", 0.25)),
        aepo_zero_var_tol=float(cfg.get("grpo_aepo_zero_var_tol", 1e-6)),
    )
    # F2 (cat2): initialize the v12_18 dynamic KL controller once at training start (previously
    # never called anywhere — aepo_dynamic_kl was a silent no-op). Fail closed if it cannot init.
    _kl_ctrl = None
    if use_rlvr_grpo:
        _kl_ctrl = _sag_v12._v12_18_init_kl_controller(grpo_cfg)
        if bool(grpo_cfg.aepo_dynamic_kl) and _kl_ctrl is None:
            raise RuntimeError("grpo_aepo_dynamic_kl=True but the v12_18 KL controller failed to initialize")
    _kl_obs_sum_t = torch.zeros((), device=device, dtype=torch.float32)
    _kl_obs_n = 0
    # F3 (cat2): resolve the v12_16 uncertainty head + aux-loss weight for the micro-step wiring.
    # bundle["head"] is an ExecutionerActionHeads directly (train_loop.py:362), which owns
    # .uncertainty_head when use_uncertainty_cal=1.
    _unc_head = None
    _unc_weight = 0.0
    if bool(getattr(ecfg, "use_uncertainty_cal", 0)):
        _unc_head = getattr(head, "uncertainty_head", None)
        if _unc_head is None:
            raise RuntimeError("use_uncertainty_cal=1 but no uncertainty_head module found on the action heads")
        _unc_weight = float(getattr(ecfg, "uncertainty_loss_weight", 0.1))
    # F1 (cat2): startup log of the effective v12 flag state so a run can never silently train
    # with flags off (all four integrations default OFF and were previously unreachable).
    print(
        f"[v12] effective flags: tiny_iou_shaper={bool(grpo_cfg.use_tiny_iou_shaper)} "
        f"(gate_to_tiny={bool(grpo_cfg.tiny_iou_gate_to_tiny)}) "
        f"aepo_adv_norm={bool(grpo_cfg.use_aepo_adv_norm)} dynamic_kl={bool(grpo_cfg.aepo_dynamic_kl)} "
        f"(controller={'yes' if _kl_ctrl is not None else 'no'}) "
        f"subpatch_offset={bool(getattr(ecfg, 'use_subpatch_offset', 0))} "
        f"subpatch_gate_mode={getattr(ecfg, 'subpatch_gate_mode', 'none')!r} "
        f"uncertainty_cal={bool(getattr(ecfg, 'use_uncertainty_cal', 0))} "
        f"(aux_weight={_unc_weight})",
        flush=True,
    )

    def _tok_fn(txt: str) -> list[int]:
        return processor.tokenizer.encode(txt, add_special_tokens=False)

    if not use_rlvr_grpo:
        synth_max_frac = cfg.get("synth_max_frac")
        if oversample_small_elements:
            sample_weights = compute_pack_sampling_weights(
                packs,
                small_px_threshold=tiny_px_threshold,
                small_weight_mult=tiny_icon_mult,
                dense_desktop_mult=float(cfg.get("dense_desktop_mult", 2.0)),
                windows_desktop_mult=float(cfg.get("windows_desktop_mult", 1.4)),
                max_weight_ratio=cfg.get("max_pack_weight_ratio"),
                synth_max_frac=synth_max_frac,
                pack_k=pack_k,
            )
        elif synth_max_frac is not None:
            sample_weights = compute_pack_sampling_weights(
                packs,
                small_weight_mult=1.0,
                dense_desktop_mult=1.0,
                windows_desktop_mult=1.0,
                synth_max_frac=synth_max_frac,
                pack_k=pack_k,
            )
        else:
            sample_weights = None
    max_text_tokens_cfg = cfg.get("max_text_tokens")
    max_text_tokens = int(max_text_tokens_cfg) if max_text_tokens_cfg is not None else None
    prog_res_switch_frac = float(cfg.get("progressive_res_switch_frac", 0.0))
    use_prog_res = (prog_res_switch_frac > 0.0 and stage1_preset != "stage1")
    gui_g2_w = float(cfg.get("gui_g2_weight", 0.0))
    teacher_kd_dir = cfg.get("teacher_kd_dir")
    teacher_kd_lambda = float(cfg.get("teacher_kd_lambda", 0.0))
    teacher_kd_temp = float(cfg.get("teacher_kd_temp", 1.5))
    teacher_kd_store = None
    if teacher_kd_dir and teacher_kd_lambda > 0.0:
        from optim_and_losses import SparseTeacherHeatmapStore

        teacher_kd_store = SparseTeacherHeatmapStore(teacher_kd_dir)
        print(f"[v11] loaded teacher KD store: {len(teacher_kd_store)} entries from {teacher_kd_dir}", flush=True)
    innerzoom_aux_w = float(cfg.get("innerzoom_aux_weight", 0.15))
    bucket_specs: list[tuple[str, int]] = [(stage1_preset, b_s1), ("stage2", b_s2)]
    if use_prog_res:
        bucket_specs.insert(0, ("stage1", b_s1))
    bucket_state: dict[str, dict[str, Any]] = {}
    for st, b_img in bucket_specs:
        g = get_stage_a_v2_geometry(st, max_text_tokens=max_text_tokens)
        is_s1 = is_stage1_preset(st)
        vis_kw = precompute_static_vision_kwargs(b_img, g["raw_grid_h"], g["raw_grid_w"], LFM3_MERGE_SIZE, device=device)
        grid_cpu = torch.tensor([[1, g["raw_grid_h"], g["raw_grid_w"]]] * b_img, dtype=torch.long)
        pmask = torch.ones((b_img * pack_k, g["num_patches"]), dtype=torch.bool, device=device)
        hloss = HardFocusGroundingLoss(
            grid_h=g["grid_h"],
            grid_w=g["grid_w"],
            img_h=g["image_h"],
            img_w=g["image_w"],
            focal_gamma=2.0,
            small_target_px=tiny_px_threshold,
            rho1_keep_ratio=float(cfg.get("rho1_keep_ratio", 0.6)),
            noise_ref_max=cfg.get("rho1_noise_ref_max"),
            rho1_mode=rho1_mode,
            noise_ref_quantile=0.90 if rho1_mode == "frozen_ref" else None,
            outlier_mad_mult=float(cfg.get("rho1_outlier_mad_mult", 3.0)),
            gui_g2_weight=gui_g2_w,
            teacher_kd_lambda=teacher_kd_lambda if (is_s1 and teacher_kd_store is not None) else 0.0,
            teacher_kd_temp=teacher_kd_temp,
            # F5 (cat2): wire the v12_14 gated subpatch loss mode from the driver config
            # (previously a dead knob — no live construction site ever passed it).
            subpatch_gate_mode=str(cfg.get("subpatch_gate_mode", "none")),
            subpatch_gate_topk=int(cfg.get("subpatch_gate_topk", 3)),
        )
        flops_info = estimate_lfm3_stage_a_v2_flops(
            batch_images=b_img,
            pack_k=pack_k,
            seq_len=g["seq_len"],
            raw_patches_per_img=g["raw_patches"],
            merged_patches_per_img=g["num_patches"],
            vision_trainable=True,
            proj_trainable=True,
            llm_trainable=True,
            shared_visual_prefix=use_shared_prefix,
        )
        has_present_head = bool(cfg.get("use_present_head", True))
        raw_s1_hn = float(cfg.get("stage1_hard_neg_prob", cfg.get("hard_neg_prob", 0.35)))
        raw_s2_hn = float(cfg.get("stage2_hard_neg_prob", 0.15))
        eff_hn_prob = (raw_s1_hn if is_s1 else raw_s2_hn) if has_present_head else 0.0
        eff_tile_w = float(grpo_cfg.tile_loss_weight) if use_rlvr_grpo else float(tile_routing_weight)
        eff_tile_prob = (
            float(cfg.get("tile_routing_prob", 0.25))
            if (is_s1 and eff_tile_w > 0.0 and has_present_head and b_img >= 4)
            else 0.0
        )
        pf = ThreadedMultiqueryPrefetcher(
            packs=packs,
            stage=st,
            batch_images=b_img,
            pack_k=pack_k,
            tokenizer_fn=_tok_fn,
            jitter_px=float(cfg.get("jitter_px", 160.0)) if not is_s1 else 0.0,
            num_workers=decode_workers,
            queue_size=12,
            seed=seed + (0 if is_s1 else 999),
            multiscale_prob=float(cfg.get("stage1_multiscale_prob", stage1_multiscale_prob)) if is_s1 else 0.0,
            m1008_zoom_crop_prob=float(cfg.get("stage1_m1008_zoom_prob", 0.0)) if is_s1 else 0.0,
            fovea_warp_prob=float(cfg.get("fovea_warp_prob", 0.0)) if is_s1 else 0.0,
            sample_weights=sample_weights,
            stage2_offcenter_jitter_frac=float(cfg.get("stage2_offcenter_jitter_frac", 0.0)) if not is_s1 else 0.0,
            hard_negative_crop_prob=eff_hn_prob,
            tile_routing_prob=eff_tile_prob,
            tile_routing_max_tiles=4,
            emit_ref_cache_keys=((ref_logit_cache is not None or offline_ref_table is not None or teacher_kd_store is not None) and is_s1),
            group_full_view_batches=((ref_logit_cache is not None or offline_ref_table is not None) and is_s1),
            pin_memory=(device.type == "cuda"),
            max_text_tokens=max_text_tokens,
        )
        p_centers, p_step = build_patch_centers_and_step(g["grid_h"], g["grid_w"], device=device, dtype=torch.float32)
        bucket_state[st] = {
            "geom": g,
            "batch_images": b_img,
            "vis_kw": vis_kw,
            "grid_cpu": grid_cpu,
            "pmask": pmask,
            "patch_centers_norm": p_centers,
            "patch_step_norm": p_step,
            "loss_fn": hloss,
            "flops_per_micro": float(flops_info["total_flops"]),
            "gross_tokens_per_micro": float(flops_info["gross_tokens"]),
            "prefetcher": pf,
        }

    def _to_device_batch(st: str, raw_b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        bs_st = bucket_state[st]
        u8 = raw_b["images_u8"].to(device, non_blocking=True)
        imgs_bf16 = normalize_u8_to_lfm3_bf16(u8, dtype=torch.bfloat16)
        pv_3d, _, _ = lfm3_patchify_tensor(imgs_bf16)
        out_dev = {
            "pixel_values": pv_3d.reshape(-1, LFM3_PATCH_DIM),
            "image_grid_thw": bs_st["grid_cpu"],
            "input_ids": raw_b["input_ids"].to(device, non_blocking=True),
            "attention_mask": raw_b["attention_mask"].to(device, non_blocking=True),
            "last_token_idx": raw_b["last_token_idx"].to(device, non_blocking=True),
            "pointer_idx": raw_b["pointer_idx"].to(device, non_blocking=True),
            "gaussian_heatmap": raw_b["gaussian_heatmap"].to(device, non_blocking=True),
            "subpatch_xy": raw_b["subpatch_xy"].to(device, non_blocking=True),
            "target_bbox_norm1000": raw_b["target_bbox_norm1000"].to(device, non_blocking=True),
            "target_point_norm1000": raw_b["target_point_norm1000"].to(device, non_blocking=True),
            "patch_mask": bs_st["pmask"],
            "sample_weight": raw_b["sample_weight"].to(device, non_blocking=True),
            "present_target": raw_b["present_target"].to(device, non_blocking=True)
            if "present_target" in raw_b
            else (raw_b["sample_weight"].to(device, non_blocking=True) > 0.0).to(torch.float32),
            "is_point_only": raw_b["is_point_only"].to(device, non_blocking=True)
            if "is_point_only" in raw_b
            else torch.zeros_like(raw_b["sample_weight"], dtype=torch.bool, device=device),
            "orig_wh": raw_b["orig_wh"].to(device, non_blocking=True)
            if "orig_wh" in raw_b
            else torch.tensor([float(bs_st["geom"]["image_w"]), float(bs_st["geom"]["image_h"])], device=device).unsqueeze(0).expand(raw_b["sample_weight"].shape[0], 2),
        }
        if "tile_boxes_px" in raw_b:
            tb_dev = raw_b["tile_boxes_px"].to(device, non_blocking=True)
            if tb_dev.shape[0] * pack_k == out_dev["target_bbox_norm1000"].shape[0] and pack_k > 1:
                tb_dev = tb_dev.repeat_interleave(pack_k, dim=0)
            out_dev["tile_boxes_px"] = tb_dev
        if teacher_kd_store is not None and is_stage1_preset(st):
            kd_keys = raw_b.get("_teacher_kd_keys") or raw_b.get("_offline_ref_keys")
            t_hm = teacher_kd_store.lookup_dense_batch(kd_keys, bs_st["geom"]["num_patches"], device)
            if t_hm is not None:
                out_dev["teacher_heatmap"] = t_hm
        return out_dev

    def _micro_step(
        st: str,
        freeze_backbone: bool = False,
        raw_b_override: dict[str, torch.Tensor] | None = None,
        rollout_cache: dict[str, torch.Tensor] | None = None,
        record_rollout: bool = False,
    ) -> tuple[torch.Tensor, float, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        bs_st = bucket_state[st]
        raw_b = raw_b_override if raw_b_override is not None else bs_st["prefetcher"].next_batch()
        eff_q = float((raw_b["sample_weight"] > 0.0).sum().item())
        b = _to_device_batch(st, raw_b)
        g = bs_st["geom"]
        if not use_shared_prefix:
            clear_shared_prefix_specs(inner.language_model)
        pred, simcc_logits, pt, act_h = forward_k_packed_bundle(
            inner,
            head,
            simcc_head,
            b,
            bs_st["vis_kw"],
            batch_images=bs_st["batch_images"],
            pack_k=pack_k,
            num_patches=g["num_patches"],
            patch_centers_norm=bs_st["patch_centers_norm"],
            patch_step_norm=bs_st["patch_step_norm"],
            grid_hw=(g["grid_h"], g["grid_w"]),
            shared_visual_prefix=use_shared_prefix,
            freeze_backbone=freeze_backbone,
        )
        # Optional grouped sibling-tile labels carried on batch for live compute_tile_routing_loss.
        tile_gt = raw_b.get("tile_contains_gt")
        tile_valid = raw_b.get("tile_valid_mask")
        tile_gt_dev = tile_gt.to(device, non_blocking=True) if tile_gt is not None else None
        tile_valid_dev = tile_valid.to(device, non_blocking=True) if tile_valid is not None else None
        tile_logits_dev = None
        if tile_gt_dev is not None and "present_logit" in pred:
            n_tile_slots = int(tile_gt_dev.numel())
            tile_logits_dev = pred["present_logit"].reshape(-1, pack_k)[:n_tile_slots, 0].reshape(tile_gt_dev.shape)
        if use_rlvr_grpo:
            nonlocal offline_ref_hits, offline_ref_uncached_skips
            use_prev = (not record_rollout) and (rollout_cache is not None) and ("old_log_probs" in rollout_cache)
            # P1-3b fix: reuse cached ref_ptr_logits/ref_sub_xy/skip_kl_step on ppo_ep >= 1 instead of
            # re-running expensive live ref_inner_eval forwards!
            if use_prev and rollout_cache is not None and "ref_cached" in rollout_cache:
                ref_ptr_logits = rollout_cache.get("ref_ptr_logits")
                ref_sub_xy = rollout_cache.get("ref_sub_xy")
                skip_kl_step = bool(rollout_cache.get("skip_kl_step", False))
            else:
                ref_ptr_logits, ref_sub_xy, skip_kl_step, ref_status = resolve_grpo_offline_ref_for_batch(
                    offline_ref_table,
                    raw_b,
                    beta_kl=_v12_18_effective_beta_kl(grpo_cfg),  # F2 (cat2): controller-aware effective beta
                    device=device,
                    dtype=pred["pointer_logits"].dtype,
                    has_live_ref=(ref_head_eval is not None),
                    skip_uncached=grpo_offline_ref_skip_uncached,
                )
                if ref_status == "offline_hit":
                    offline_ref_hits += 1
                elif ref_status == "skipped_uncached":
                    offline_ref_uncached_skips += 1
                # F2 (cat2): gate the live-ref forward on the controller-aware effective beta (was raw
                # grpo_cfg.beta_kl, which mismatched the callee's controller-based KL gate).
                if (not skip_kl_step) and _v12_18_effective_beta_kl(grpo_cfg) > 0.0 and ref_ptr_logits is None and ref_head_eval is not None:
                    ref_keys = raw_b.get("_ref_cache_keys")
                    use_ref_cache = ref_logit_cache is not None and ref_inner_eval is not None and ref_keys is not None
                    cached_ref = ref_logit_cache.lookup_batch(ref_keys, device) if use_ref_cache else None
                    if cached_ref is not None:
                        ref_ptr_logits, ref_sub_xy = cached_ref
                    else:
                        with torch.no_grad():
                            if ref_inner_eval is not None:
                                # Stationary BF16 ref on device: ZERO host-device thrash!
                                if not use_shared_prefix:
                                    clear_shared_prefix_specs(ref_inner_eval.language_model)
                                ref_pred, _, _, _ = forward_k_packed_bundle(
                                    ref_inner_eval,
                                    ref_head_eval,
                                    None,
                                    b,
                                    bs_st["vis_kw"],
                                    batch_images=bs_st["batch_images"],
                                    pack_k=pack_k,
                                    num_patches=g["num_patches"],
                                    patch_centers_norm=bs_st["patch_centers_norm"],
                                    patch_step_norm=bs_st["patch_step_norm"],
                                    grid_hw=(g["grid_h"], g["grid_w"]),
                                    shared_visual_prefix=use_shared_prefix,
                                )
                                clear_shared_prefix_specs(ref_inner_eval.language_model)
                            else:
                                ref_pred = ref_head_eval(act_h.detach(), pt.detach(), patch_mask=bs_st["pmask"], grid_hw=(g["grid_h"], g["grid_w"]))
                        ref_ptr_logits = ref_pred["pointer_logits"].detach()
                        ref_sub_xy = ref_pred["subpatch_xy"].detach()
                        if use_ref_cache:
                            ref_logit_cache.store_batch(ref_keys, ref_ptr_logits, ref_sub_xy)
                if record_rollout and rollout_cache is not None:
                    rollout_cache["ref_cached"] = True
                    rollout_cache["ref_ptr_logits"] = ref_ptr_logits
                    rollout_cache["ref_sub_xy"] = ref_sub_xy
                    rollout_cache["skip_kl_step"] = skip_kl_step
            r_out = rollout_cache if (record_rollout and rollout_cache is not None) else None
            loss, step_parts = run_stage_a_grpo_step(
                pred=pred,
                batch=b,
                ref_pointer_logits=ref_ptr_logits,
                ref_subpatch_xy=ref_sub_xy,
                grid_h=g["grid_h"],
                grid_w=g["grid_w"],
                stage=st,
                cfg=grpo_cfg,
                simcc_head=simcc_head,
                simcc_logits=simcc_logits,
                tile_present_logits=tile_logits_dev,
                tile_contains_gt=tile_gt_dev,
                tile_valid_mask=tile_valid_dev,
                chained_tile_boxes_px=b.get("tile_boxes_px"),
                chained_s3_xy_norm1000=None,  # uses per-rollout [B, G, 2] sampled coords inside run_stage_a_grpo_step
                old_log_probs=rollout_cache["old_log_probs"] if use_prev else None,
                pre_sampled_m=rollout_cache["sampled_m"] if use_prev else None,
                pre_sampled_u=rollout_cache["sampled_u"] if use_prev else None,
                pre_coords_norm1000=rollout_cache["coords_norm1000"] if use_prev else None,
                rollout_out=r_out,
                skip_kl=skip_kl_step,
            )
        else:
            ref_losses = None
            if rho1_scorer is not None:
                ref_losses = rho1_scorer.score_head(act_h, pt, b, grid_h=g["grid_h"], grid_w=g["grid_w"], patch_mask=bs_st["pmask"])
            loss, step_parts = compute_grounding_step_loss_v4(
                pred=pred,
                batch=b,
                loss_fn=bs_st["loss_fn"],
                grid_h=g["grid_h"],
                grid_w=g["grid_w"],
                action_head=head,
                simcc_head=simcc_head,
                simcc_logits=simcc_logits,
                ref_losses=ref_losses,
                simcc_weight=0.25,
                ptr2d_weight=float(cfg.get("patch_ptr_loss_weight", 0.5)),
                present_bce_weight=float(cfg.get("present_bce_weight", 0.5)),
                tile_routing_weight=tile_routing_weight,
                tile_contains_gt=tile_gt_dev,
                tile_valid_mask=tile_valid_dev,
                tile_present_logits=tile_logits_dev,
                innerzoom_aux_weight=innerzoom_aux_w,
            )
        # F3 (cat2): v12_16 uncertainty-calibration aux loss (no-op when the head is disabled —
        # _unc_head is None unless use_uncertainty_cal=1, preserving bit-identical off behavior).
        if _unc_head is not None and "p_hit" in pred:
            unc_loss, unc_parts = compute_uncertainty_aux_loss(
                pred=pred,
                batch=b,
                grid_hw=(g["grid_h"], g["grid_w"]),
                image_hw=(g["image_h"], g["image_w"]),
                unc_head=_unc_head,
                weight=_unc_weight,
            )
            loss = loss + unc_loss
            step_parts.update(unc_parts)
        (loss / float(grad_accum)).backward()
        clear_shared_prefix_specs(inner.language_model)
        if use_shared_prefix and int(pack_k) > 1:
            p_len = 2 + int(g["num_patches"]) + 1
            q_len = max(1, int(g["seq_len"]) - p_len)
            s_tree = p_len + int(pack_k) * q_len
            b_seq = max(1.0, float(bs_st["batch_images"] * int(pack_k)))
            proc_tokens = float(bs_st["batch_images"] * s_tree) * (eff_q / b_seq)
        else:
            proc_tokens = eff_q * float(g["seq_len"])
        return loss.detach(), proc_tokens, step_parts, raw_b

    # Warmup compile graphs + populate real grads for tpu_muon init (includes stage1 when progressive-res is active)
    t_wu = time.perf_counter()
    for st in bucket_state:
        _ = _micro_step(st)[:2]
    _sync_device(device)
    trainable_params = [p for g in param_groups for p in g["params"] if p.requires_grad]

    tpu_pg_muon: list[tuple[str, Any, list[tuple[str, torch.nn.Parameter]], Any, float]] = []
    tpu_pg_adam: list[tuple[str, Any, list[tuple[str, torch.nn.Parameter]], Any, float]] = []
    if opt_bundle["kind"] == "tpu_muon_split":
        for gname, opt_m, params, base_lr in opt_bundle["muon"]:
            active = [(f"{gname}_{i}", p) for i, p in enumerate(params) if p.requires_grad and p.grad is not None]
            if not active:
                continue
            pg = opt_m.init_param_group(dict(active))
            tpu_pg_muon.append((gname, opt_m, active, pg, base_lr))
        for gname, opt_a, params, base_lr in opt_bundle["adam"]:
            active = [(f"{gname}_{i}", p) for i, p in enumerate(params) if p.requires_grad and p.grad is not None]
            if not active:
                continue
            pg = opt_a.init_param_group(dict(active))
            tpu_pg_adam.append((gname, opt_a, active, pg, base_lr))
    for p in trainable_params:
        p.grad = None

    def _set_tpu_opt_lr(opt_obj: Any, pg_obj: Any, cur_lr: float) -> None:
        if hasattr(opt_obj, "lr"):
            try:
                opt_obj.lr = cur_lr
            except Exception:
                pass
        if hasattr(pg_obj, "hyperparams") and isinstance(pg_obj.hyperparams, dict):
            pg_obj.hyperparams["lr"] = cur_lr

    _nonfinite_skips = [0]

    def _opt_step(lr_scale: float, freeze_backbone: bool = False, bb_lr_mult: float = 1.0) -> None:
        if freeze_backbone:
            for g_pg in param_groups:
                if g_pg.get("role") in ("vision", "projector", "llm"):
                    for p_fb in g_pg["params"]:
                        p_fb.grad = None
        active_clip_params = (
            [p for p in trainable_params if p.grad is not None]
            if freeze_backbone
            else trainable_params
        )
        if active_clip_params:
            total_norm = torch.nn.utils.clip_grad_norm_(active_clip_params, 1.0, foreach=True)
            if not bool(torch.isfinite(total_norm).item()):
                _nonfinite_skips[0] += 1
                print(
                    f"[opt_step] WARNING non-finite grad norm={float(total_norm.item())}; skipping step (skipped={_nonfinite_skips[0]})",
                    flush=True,
                )
                if opt_bundle["kind"] != "tpu_muon_split":
                    opt_bundle["optimizer"].zero_grad(set_to_none=True)
                else:
                    for p_nf in active_clip_params:
                        p_nf.grad = None
                return
        if opt_bundle["kind"] == "tpu_muon_split":
            with torch.no_grad():
                for idx, (gname, opt_m, active, pg, base_lr) in enumerate(tpu_pg_muon):
                    is_bb = any(gname.startswith(pref) for pref in ("vision_", "projector_", "llm_"))
                    if freeze_backbone and is_bb:
                        for _, p in active:
                            p.grad = None
                        continue
                    _set_tpu_opt_lr(opt_m, pg, base_lr * float(lr_scale) * (float(bb_lr_mult) if is_bb else 1.0))
                    grads = {k: (p.grad if p.grad.dtype == p.dtype else p.grad.to(p.dtype)) for k, p in active if p.grad is not None}
                    if len(grads) != len(active):
                        raise RuntimeError(f"tpu_muon missing grads on {gname}")
                    pg = opt_m.step(pg, grads)
                    tpu_pg_muon[idx] = (gname, opt_m, active, pg, base_lr)
                    for _, p in active:
                        p.grad = None
                for idx, (gname, opt_a, active, pg, base_lr) in enumerate(tpu_pg_adam):
                    is_bb = any(gname.startswith(pref) for pref in ("vision_", "projector_", "llm_"))
                    if freeze_backbone and is_bb:
                        for _, p in active:
                            p.grad = None
                        continue
                    _set_tpu_opt_lr(opt_a, pg, base_lr * float(lr_scale) * (float(bb_lr_mult) if is_bb else 1.0))
                    grads = {k: (p.grad if p.grad.dtype == p.dtype else p.grad.to(p.dtype)) for k, p in active if p.grad is not None}
                    if len(grads) != len(active):
                        raise RuntimeError(f"tpu_adam missing grads on {gname}")
                    pg = opt_a.step(pg, grads)
                    tpu_pg_adam[idx] = (gname, opt_a, active, pg, base_lr)
                    for _, p in active:
                        p.grad = None
        else:
            opt_obj = opt_bundle["optimizer"]
            base_lrs = opt_bundle["base_lrs"]
            saved_wds: list[tuple[dict[str, Any], float]] = []
            for g_pg, blr in zip(opt_obj.param_groups, base_lrs):
                is_bb = g_pg.get("role") in ("vision", "projector", "llm")
                if freeze_backbone and is_bb:
                    g_pg["lr"] = 0.0
                    if "weight_decay" in g_pg:
                        saved_wds.append((g_pg, float(g_pg["weight_decay"])))
                        g_pg["weight_decay"] = 0.0
                    for p_fb in g_pg["params"]:
                        p_fb.grad = None
                else:
                    g_pg["lr"] = float(blr) * float(lr_scale) * (float(bb_lr_mult) if is_bb else 1.0)
            try:
                opt_obj.step()
            finally:
                for g_pg, orig_wd in saved_wds:
                    g_pg["weight_decay"] = orig_wd
            opt_obj.zero_grad(set_to_none=True)

    # P0.4 fix: snapshot live weights before preflight/warmup so preflight NEVER mutates live weights!
    _pf_snap_base = {k: v.detach().cpu().clone() for k, v in getattr(base, "_orig_mod", base).state_dict().items()} if not preflight_only else None
    _pf_snap_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()} if not preflight_only else None
    _pf_snap_simcc = {k: v.detach().cpu().clone() for k, v in simcc_head.state_dict().items()} if (not preflight_only and simcc_head is not None) else None

    # Compile opt step once (lr_scale=0.0 avoids mutating live weights even before restore!)
    _ = _micro_step(stage1_preset)[:2]
    _ = _micro_step("stage2")[:2]
    _opt_step(0.0)
    _sync_device(device)
    print(f"[{name}] compile warmup done in {time.perf_counter()-t_wu:.1f}s", flush=True)

    # Honest synchronous steady-state MFU preflight (full opt step with grad_accum micros)
    pf_flops = 0.0
    pf_gross = 0.0
    pf_eff = 0.0
    t_pf0 = time.perf_counter()
    for mi in range(grad_accum):
        st = buckets[mi % len(buckets)]
        _, eff_tok, _, _ = _micro_step(st)
        pf_flops += bucket_state[st]["flops_per_micro"]
        pf_gross += bucket_state[st]["gross_tokens_per_micro"]
        pf_eff += eff_tok
    _sync_device(device)
    t_pf_micro = time.perf_counter()
    _opt_step(0.0)
    _sync_device(device)
    t_pf_end = time.perf_counter()
    # Restore exact pre-preflight live weights & clear any optimizer moments touched during warmup.
    if _pf_snap_base is not None:
        with torch.no_grad():
            getattr(base, "_orig_mod", base).load_state_dict({k: v.to(device=device) for k, v in _pf_snap_base.items()}, strict=False)
            head.load_state_dict({k: v.to(device=device) for k, v in _pf_snap_head.items()}, strict=False)
            if simcc_head is not None and _pf_snap_simcc is not None:
                simcc_head.load_state_dict({k: v.to(device=device) for k, v in _pf_snap_simcc.items()}, strict=False)
        del _pf_snap_base, _pf_snap_head, _pf_snap_simcc
        if opt_bundle["kind"] == "tpu_muon_split":
            for idx, (gname, opt_m, active, _pg, base_lr) in enumerate(tpu_pg_muon):
                tpu_pg_muon[idx] = (gname, opt_m, active, opt_m.init_param_group(dict(active)), base_lr)
            for idx, (gname, opt_a, active, _pg, base_lr) in enumerate(tpu_pg_adam):
                tpu_pg_adam[idx] = (gname, opt_a, active, opt_a.init_param_group(dict(active)), base_lr)
        elif hasattr(opt_bundle["optimizer"], "state"):
            opt_bundle["optimizer"].state.clear()
    pf_micro_s = max(t_pf_micro - t_pf0, 1e-6)
    pf_opt_s = max(t_pf_end - t_pf_micro, 1e-6)
    pf_wall = max(t_pf_end - t_pf0, 1e-6)
    pf_micro_mfu = ((pf_flops / pf_micro_s) / 1e12) / peak_tflops
    pf_tflops = (pf_flops / pf_wall) / 1e12
    pf_mfu = pf_tflops / peak_tflops
    pf_qutil = pf_eff / max(pf_gross, 1.0)
    hbm_live = _get_hbm_stats_gib()
    print(
        f"[{name} preflight] wall={pf_wall:.2f}s micro={pf_micro_s:.2f}s({pf_micro_mfu*100:.2f}%) "
        f"opt={pf_opt_s:.3f}s TFLOP/s={pf_tflops:.1f} MFU={pf_mfu*100:.2f}% "
        f"eff_util={pf_qutil*100:.1f}% hbm_live={hbm_live}",
        flush=True,
    )

    if preflight_only:
        for st in bucket_state:
            bucket_state[st]["prefetcher"].close()
        del base, inner, head, simcc_head, ref_base_eval, ref_inner_eval, ref_head_eval, opt_bundle, tpu_pg_muon, tpu_pg_adam
        gc.collect()
        _sync_device(device)
        return {
            "name": name,
            "status": "ok" if pf_mfu >= mfu_floor else "below_mfu_floor",
            "preflight_tflops": round(pf_tflops, 2),
            "preflight_mfu": round(pf_mfu, 4),
            "preflight_micro_s": round(pf_micro_s, 3),
            "preflight_opt_s": round(pf_opt_s, 3),
            "preflight_micro_mfu": round(pf_micro_mfu, 4),
            "query_utilization": round(pf_qutil, 4),
            "step_wall_s": round(pf_wall, 3),
            "hbm_est": hbm_est,
            "hbm_live": hbm_live,
            "cfg": cfg,
        }

    if device.type in ("tpu", "cuda"):
        assert_mfu_meets_gate(pf_mfu, mfu_floor, detail=f"{name} preflight {hw_label}")

    t_start = time.perf_counter()
    total_flops = 0.0
    total_gross_tokens = 0.0
    total_eff_tokens = 0.0
    opt_steps = 0
    micro_steps = 0
    eval_pause_s = 0.0
    last_log = t_start
    last_eval = t_start
    accum_loss = torch.zeros((), device=device, dtype=torch.float32)
    accum_n = 0
    # On-device metric accumulators (ZERO per-step device sync; flushed every log_every / 30s).
    # Follow-up (cat2): unc_total (F3 aux loss) and grpo_kl_beta (F2 controller beta) added for
    # smoke-run visibility; both are absent from step_parts when their flags are off and the
    # accumulator skips missing keys, so flags-off logging is unchanged.
    _tracked_keys = ("grpo_active_frac", "grpo_mean_hit", "tile_top1_acc", "grpo_sft_anchor", "grpo_chained_frac", "unc_total", "grpo_kl_beta")
    accum_metrics: dict[str, torch.Tensor] = {}
    accum_metric_n: dict[str, int] = {}
    log_every_steps = max(1, int(grpo_cfg.log_every))
    max_opt_steps_cfg = max(0, int(cfg.get("max_opt_steps", 0)))
    target_epochs = float(cfg.get("target_epochs", 0.0))
    est_epoch_opts = 0
    if target_epochs > 0.0 and len(packs) > 0:
        eff_packs_per_opt = max(1.0, float(grad_accum) * 0.5 * float(b_s1 + b_s2))
        est_epoch_opts = max(0, int(round(target_epochs * float(len(packs)) / eff_packs_per_opt)))
    est_total_opt = estimate_live_total_opt_steps(
        wall_clock_s=float(wall_clock_s),
        opt_steps=0,
        train_elapsed_s=0.0,
        pf_wall_s=float(pf_wall),
        max_opt_steps=max_opt_steps_cfg,
        target_epochs_opt=est_epoch_opts,
    )
    live_step_ema_s: float | None = None
    curve: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []

    best_score = -1.0
    best_bal_score = -1.0
    best_opt = 0
    best_extra: dict[str, Any] = {}
    best_base_cpu: dict[str, torch.Tensor] | None = None
    best_head_cpu: dict[str, torch.Tensor] | None = None
    best_simcc_cpu: dict[str, torch.Tensor] | None = None
    eval_coord_mode = str(cfg.get("coord_mode", "unified"))
    eval_use_local_3x3 = bool(cfg.get("use_local_3x3", False))
    ema_decay = float(cfg.get("ema_decay", 0.0))
    if use_rlvr_grpo and ema_decay > 0.0:
        print(
            f"[{name}] WARNING (v12 Bug #7): ema_decay={ema_decay} is enabled during RLVR GRPO; "
            "recommended ema_decay=0.0 in GRPO so EMA does not drag weights back to SFT init",
            flush=True,
        )
    ema_tracker: ModelEMA | None = None
    if ema_decay > 0.0:
        # P0.1 + v12 MFU #4: track FULL model (backbone + heads) with warmup bias correction,
        # kept on-GPU (BF16/FP32 foreach_lerp_) on >=48 GiB CUDA GPUs to eliminate +1.25s D2H stall!
        ema_mods: dict[str, torch.nn.Module] = {"base": base, "head": head}
        if simcc_head is not None:
            ema_mods["simcc_head"] = simcc_head
        ema_store_dev, ema_store_dtype = resolve_ema_store_device_and_dtype(
            device=device,
            hw_label=hw_label,
            ema_device=cfg.get("ema_device", "auto"),
            ema_dtype=cfg.get("ema_dtype"),
        )
        ema_tracker = ModelEMA(
            ema_mods,
            decay=ema_decay,
            store_device=ema_store_dev,
            warmup=True,
            store_dtype=ema_store_dtype,
        )
        print(
            f"[{name}] ModelEMA enabled: decay={ema_decay} device={ema_tracker.store_device} dtype={ema_tracker.store_dtype}",
            flush=True,
        )

    def _run_mid_eval(tag: str) -> tuple[float, dict[str, float]]:
        nonlocal eval_pause_s, best_score, best_bal_score, best_opt, best_extra, best_base_cpu, best_head_cpu, best_simcc_cpu
        te0 = time.perf_counter()
        active_ema_mods = {"base": base, "head": head, **({"simcc_head": simcc_head} if simcc_head is not None else {})}
        ema_ctx = ema_tracker.apply_to_modules(active_ema_mods) if ema_tracker is not None else nullcontext()
        with ema_ctx:
            if use_three_stage_eval:
                _, bal_score, ex = eval_three_stage_zero_gt_batched(
                    inner,
                    head,
                    micro_val_items,
                    img_store,
                    device=device,
                    batch_size=eval_bs,
                    simcc_head=simcc_head,
                    coord_mode=eval_coord_mode,
                    stage1_preset=stage1_preset,
                    use_local_3x3=eval_use_local_3x3,
                )
                eval_dt = time.perf_counter() - te0
                eval_pause_s += eval_dt
                sel_score = compute_eval_selection_score(bal_score, ex, stage1_preset)
                rec = {"tag": tag, "opt": opt_steps, "bal_s2": bal_score, "bal_s3": bal_score, "sel_score": round(sel_score, 6), "ema": ema_tracker is not None, **ex}
                checkpoints.append(rec)
                cmc = ex.get("coord_mode_comparison") or {}
                cmc_str = " ".join(f"{m}={cmc[m]['bal_acc']*100:.1f}%" for m in ("unified", "simcc_local", "fused_local") if m in cmc)
                print(
                    f"[{name} EVAL-3S {tag}] opt={opt_steps:04d} | ema={ema_tracker is not None} | v2 s1={ex['v2_s1_acc']*100:.2f}% s2={ex['v2_s2_acc']*100:.2f}% s3={ex['v2_s3_acc']*100:.2f}% (err={ex['v2_s3_err']}) "
                    f"| pro s1={ex['pro_s1_acc']*100:.2f}% s2={ex['pro_s2_acc']*100:.2f}% s3={ex['pro_s3_acc']*100:.2f}% "
                    f"(tiny s1={ex['pro_tiny_s1_acc']*100:.2f}% s2={ex['pro_tiny_s2_acc']*100:.2f}% s3={ex['pro_tiny_s3_acc']*100:.2f}%) "
                    f"| bal_s3={bal_score*100:.2f}% sel={sel_score*100:.2f}%"
                    + (f" | modes[{cmc_str}]" if cmc_str else "")
                    + f" | dt={eval_dt:.1f}s",
                    flush=True,
                )
            else:
                _, bal_score, ex = eval_two_stage_zero_gt_batched(
                    inner,
                    head,
                    micro_val_items,
                    img_store,
                    device=device,
                    batch_size=eval_bs,
                    simcc_head=simcc_head,
                    coord_mode=eval_coord_mode,
                    stage1_preset=stage1_preset,
                    use_local_3x3=eval_use_local_3x3,
                )
                eval_dt = time.perf_counter() - te0
                eval_pause_s += eval_dt
                sel_score = compute_eval_selection_score(bal_score, ex, stage1_preset)
                rec = {"tag": tag, "opt": opt_steps, "bal_s2": bal_score, "sel_score": round(sel_score, 6), "ema": ema_tracker is not None, **ex}
                checkpoints.append(rec)
                cmc = ex.get("coord_mode_comparison") or {}
                cmc_str = " ".join(f"{m}={cmc[m]['bal_acc']*100:.1f}%" for m in ("unified", "simcc_local", "fused_local") if m in cmc)
                print(
                    f"[{name} EVAL {tag}] opt={opt_steps:04d} | ema={ema_tracker is not None} | v2 s1={ex['v2_s1_acc']*100:.2f}% s2={ex['v2_s2_acc']*100:.2f}% (err={ex['v2_s2_err']}) "
                    f"| pro s1={ex['pro_s1_acc']*100:.2f}% s2={ex['pro_s2_acc']*100:.2f}% (tiny s1={ex['pro_tiny_s1_acc']*100:.2f}% s2={ex['pro_tiny_s2_acc']*100:.2f}%) "
                    f"| bal_s2={bal_score*100:.2f}% sel={sel_score*100:.2f}%"
                    + (f" | modes[{cmc_str}]" if cmc_str else "")
                    + f" | dt={eval_dt:.1f}s",
                    flush=True,
                )
            bal_s2 = bal_score
            if sel_score > best_score:
                best_score = sel_score
                best_bal_score = bal_s2
                best_opt = opt_steps
                best_extra = dict(ex)
                if export_final:
                    best_base_cpu = build_ema_merged_cpu_state_dict(base, ema_tracker, "base", dtype=torch.bfloat16)
                    best_head_cpu = build_ema_merged_cpu_state_dict(head, ema_tracker, "head", dtype=torch.float16)
                    best_simcc_cpu = (
                        build_ema_merged_cpu_state_dict(simcc_head, ema_tracker, "simcc_head", dtype=torch.float16)
                        if simcc_head is not None
                        else None
                    )
        return bal_s2, ex

    lr_min_ratio = float(cfg.get("lr_min_ratio", 0.08))
    lr_schedule = str(cfg.get("lr_schedule", "cosine")).strip().lower()
    wsd_cooldown_frac = float(cfg.get("wsd_cooldown_frac", 0.20))
    bb_unfreeze_wu = max(0, int(cfg.get("backbone_unfreeze_warmup_steps", 15)))
    prog_switched = False

    while (
        (opt_steps < max_opt_steps_cfg)
        if max_opt_steps_cfg > 0
        else ((time.perf_counter() - t_start - eval_pause_s) < float(wall_clock_s))
    ):
        train_el_pre = time.perf_counter() - t_start - eval_pause_s
        est_total_opt = estimate_live_total_opt_steps(
            wall_clock_s=float(wall_clock_s),
            opt_steps=opt_steps,
            train_elapsed_s=train_el_pre,
            pf_wall_s=float(pf_wall),
            live_step_ema_s=live_step_ema_s,
            max_opt_steps=max_opt_steps_cfg,
            target_epochs_opt=est_epoch_opts,
        )
        wu_steps = min(25, max(5, est_total_opt // 10))
        if lr_schedule == "wsd":
            lr_scale = compute_wsd_lr_scale(
                opt_steps + 1,
                est_total_opt,
                warmup_steps=wu_steps,
                cooldown_frac=wsd_cooldown_frac,
                min_ratio=lr_min_ratio,
            )
        else:
            lr_scale = _cosine_lr(1.0, lr_min_ratio, opt_steps + 1, est_total_opt, warmup_steps=wu_steps)
        is_bb_frozen = opt_steps < freeze_backbone_steps
        if freeze_backbone_steps > 0 and (not is_bb_frozen) and bb_unfreeze_wu > 0:
            bb_lr_mult = min(1.0, float(opt_steps - freeze_backbone_steps + 1) / float(bb_unfreeze_wu))
        else:
            bb_lr_mult = 1.0
        elapsed_frac = (
            (float(opt_steps) / float(max(max_opt_steps_cfg, 1)))
            if max_opt_steps_cfg > 0
            else (train_el_pre / max(float(wall_clock_s), 1e-6))
        )
        if use_prog_res and (not prog_switched) and elapsed_frac >= prog_res_switch_frac:
            prog_switched = True
            best_score = -1.0
            best_bal_score = -1.0
            print(
                f"[{name}] PROGRESSIVE RES SWITCH at opt={opt_steps} ({elapsed_frac*100:.1f}%): stage1 (M=448) -> {stage1_preset} (reset best_score)",
                flush=True,
            )
        active_s1 = "stage1" if (use_prog_res and not prog_switched) else stage1_preset
        active_buckets = [active_s1, "stage2"]
        n_ppo_ep = grpo_ppo_epochs if use_rlvr_grpo else 1
        bucket_iter = opt_steps // max(1, n_ppo_ep)
        ppo_cached_micros: list[tuple[str, dict[str, torch.Tensor], dict[str, Any]]] = []
        # P0-6d: wire SubPatchGateSchedule (soft -> topk/hard) cleanly when subpatch_soft_frac > 0!
        _sp_soft_frac = float(cfg.get("subpatch_soft_frac", 0.0))
        _sp_final_mode = str(cfg.get("subpatch_gate_mode", "none"))
        if _sp_soft_frac > 0.0 and _sp_final_mode in ("hard", "topk"):
            from v12.subpatch_head import SubPatchGateSchedule

            _sp_sched = SubPatchGateSchedule(
                total_steps=max(1, int(est_total_opt)),
                soft_frac=_sp_soft_frac,
                final_mode=_sp_final_mode,
                topk=int(cfg.get("subpatch_gate_topk", 3)),
            )
            _active_sp_mode = _sp_sched.mode_at_step(opt_steps)
            for _bs_v in bucket_state.values():
                _bs_v["loss_fn"].subpatch_gate_mode = _active_sp_mode

        for ppo_ep in range(n_ppo_ep):
            # P1-3b fix: never overshoot odd max_opt_steps & advance lr_scale on inner PPO epochs!
            if max_opt_steps_cfg > 0 and opt_steps >= max_opt_steps_cfg:
                break
            if ppo_ep > 0:
                if lr_schedule == "wsd":
                    lr_scale = compute_wsd_lr_scale(
                        opt_steps + 1,
                        est_total_opt,
                        warmup_steps=wu_steps,
                        cooldown_frac=wsd_cooldown_frac,
                        min_ratio=lr_min_ratio,
                    )
                else:
                    lr_scale = _cosine_lr(1.0, lr_min_ratio, opt_steps + 1, est_total_opt, warmup_steps=wu_steps)
            t_opt_s = time.perf_counter()
            for mi in range(grad_accum):
                if ppo_ep == 0:
                    st = active_buckets[(bucket_iter * grad_accum + mi) % len(active_buckets)]
                    rc: dict[str, Any] | None = {} if n_ppo_ep > 1 else None
                    l, eff_tok, s_parts, raw_b_used = _micro_step(
                        st,
                        freeze_backbone=is_bb_frozen,
                        rollout_cache=rc,
                        record_rollout=(n_ppo_ep > 1),
                    )
                    if n_ppo_ep > 1 and rc is not None:
                        ppo_cached_micros.append((st, raw_b_used, rc))
                else:
                    st, raw_b_used, rc = ppo_cached_micros[mi]
                    l, eff_tok, s_parts, _ = _micro_step(
                        st,
                        freeze_backbone=is_bb_frozen,
                        raw_b_override=raw_b_used,
                        rollout_cache=rc,
                        record_rollout=False,
                    )
                accum_loss = accum_loss + l
                accum_n += 1
                # P0-4b fix: NEVER accumulate skipped 0.0 KL into _kl_ctrl (prevents hidden beta_kl decay!).
                if _kl_ctrl is not None and "grpo_kl" in s_parts and "grpo_kl_skipped" not in s_parts:
                    _kl_obs_sum_t = _kl_obs_sum_t + s_parts["grpo_kl"].detach().float()
                    _kl_obs_n += 1
                for mk in _tracked_keys:
                    mv = s_parts.get(mk)
                    if mv is not None:
                        if mk == "tile_top1_acc" and "tile_active_frac" in s_parts:
                            tw = s_parts["tile_active_frac"].detach().float()
                            dv = mv.detach().float() * tw
                            accum_metrics[mk] = dv if mk not in accum_metrics else (accum_metrics[mk] + dv)
                            accum_metrics["_tile_active_w"] = tw if "_tile_active_w" not in accum_metrics else (accum_metrics["_tile_active_w"] + tw)
                            accum_metric_n[mk] = accum_metric_n.get(mk, 0) + 1
                        else:
                            dv = mv.detach().float()
                            accum_metrics[mk] = dv if mk not in accum_metrics else (accum_metrics[mk] + dv)
                            accum_metric_n[mk] = accum_metric_n.get(mk, 0) + 1
                total_flops += bucket_state[st]["flops_per_micro"]
                total_gross_tokens += bucket_state[st]["gross_tokens_per_micro"]
                total_eff_tokens += eff_tok
                micro_steps += 1
            _opt_step(lr_scale, freeze_backbone=is_bb_frozen, bb_lr_mult=bb_lr_mult)
            # F2 + v12 MFU #7: single host read once per opt step for dynamic KL update.
            if _kl_ctrl is not None and _kl_obs_n > 0:
                _kl_ctrl.update(float((_kl_obs_sum_t / float(_kl_obs_n)).item()))
                _kl_obs_sum_t.zero_()
                _kl_obs_n = 0
            if ema_tracker is not None:
                if ema_tracker._store_device_obj.type != device.type:
                    _sync_device(device)
                ema_mods = {"base": base, "head": head}
                if simcc_head is not None:
                    ema_mods["simcc_head"] = simcc_head
                ema_tracker.update(ema_mods)
            elif device.type != "cuda":
                _sync_device(device)
            opt_steps += 1
            step_dt = max(time.perf_counter() - t_opt_s, 1e-4)
            live_step_ema_s = step_dt if live_step_ema_s is None else (0.75 * live_step_ema_s + 0.25 * step_dt)

        now = time.perf_counter()
        train_el = now - t_start - eval_pause_s
        should_log = (
            (now - last_log >= 30.0)
            or (use_rlvr_grpo and (opt_steps % log_every_steps == 0))
            or (train_el >= float(wall_clock_s))
        )
        if should_log:
            ml = float((accum_loss / max(accum_n, 1)).cpu())
            accum_loss.zero_()
            accum_n = 0
            flushed_m: dict[str, float] = {}
            tile_w_t = accum_metrics.pop("_tile_active_w", None)
            for mk, msum in accum_metrics.items():
                if mk == "tile_top1_acc" and tile_w_t is not None:
                    flushed_m[mk] = round(float((msum / tile_w_t.clamp_min(1e-6)).cpu().item()), 5)
                else:
                    flushed_m[mk] = round(float((msum / max(accum_metric_n.get(mk, 1), 1)).cpu().item()), 5)
            accum_metrics.clear()
            accum_metric_n.clear()
            if not math.isfinite(ml):
                raise RuntimeError(f"[{name}] non-finite loss={ml} at opt={opt_steps}")
            tf_live = (total_flops / max(train_el, 1e-6)) / 1e12
            mfu_live = tf_live / peak_tflops
            q_util = total_eff_tokens / max(total_gross_tokens, 1.0)
            rec_curve: dict[str, Any] = {
                "t_s": round(train_el, 1),
                "opt": opt_steps,
                "loss": round(ml, 5),
                "lr_scale": round(lr_scale, 4),
                "mfu": round(mfu_live, 4),
                "q_util": round(q_util, 4),
            }
            rec_curve.update(flushed_m)
            curve.append(rec_curve)
            m_str = "".join(f" {mk}={mv:.4f}" for mk, mv in flushed_m.items())
            print(
                f"[{name}] t={train_el:6.1f}/{wall_clock_s:.0f}s opt={opt_steps:04d} micro={micro_steps:05d} "
                f"loss={ml:.4f} eff_util={q_util*100:.1f}% TFLOP/s={tf_live:.1f} MFU={mfu_live*100:.2f}%{m_str}"
                + (
                    f" off_ref={offline_ref_hits} off_skip={offline_ref_uncached_skips}"
                    if offline_ref_table is not None
                    else ""
                ),
                flush=True,
            )
            last_log = now

        if eval_every_s > 0 and (now - last_eval >= eval_every_s) and (train_el < float(wall_clock_s) - 30.0):
            _run_mid_eval(f"mid_{int(train_el)}s")
            last_eval = time.perf_counter()

    _sync_device(device)
    wall_s = max(time.perf_counter() - t_start - eval_pause_s, 1e-6)
    achieved_tflops = (total_flops / wall_s) / 1e12
    achieved_mfu = achieved_tflops / peak_tflops
    q_util_final = total_eff_tokens / max(total_gross_tokens, 1.0)

    # Stage A v6 safeguard: export + persist merged_strict BEFORE running long final eval
    # so a VM reclaim during final eval never loses trained weights!
    merged_out = out_dir / "merged_strict"
    export_rep = None
    chosen = "pre_eval_final"
    if export_final:
        pre_base_sd = build_ema_merged_cpu_state_dict(base, ema_tracker, "base", dtype=torch.bfloat16)
        pre_head_sd = build_ema_merged_cpu_state_dict(head, ema_tracker, "head", dtype=torch.float16)
        pre_simcc_sd = (
            build_ema_merged_cpu_state_dict(simcc_head, ema_tracker, "simcc_head", dtype=torch.float16)
            if simcc_head is not None
            else None
        )
        export_rep = _export_from_cpu_dicts(
            base_model=base,
            base_cpu_sd=pre_base_sd,
            head_cpu_sd=pre_head_sd,
            ecfg=ecfg,
            out_dir=merged_out,
            processor=processor,
            simcc_cpu_sd=pre_simcc_sd,
            motor_hist_enc=motor_hist_enc,
            meta={
                "name": name,
                "chosen_ckpt": chosen,
                "best_opt": best_opt,
                # P2-1 fix: store unweighted bal_s2 in best_micro_val_bal_s2 and sel_score separately!
                "best_micro_val_sel_score": round(best_score, 4),
                "best_micro_val_bal_s2": round(best_bal_score if best_bal_score >= 0.0 else best_score, 4),
                "cfg": cfg,
                "preflight_mfu": round(pf_mfu, 4),
                "achieved_tflops": round(achieved_tflops, 2),
                "achieved_mfu": round(achieved_mfu, 4),
                "query_utilization": round(q_util_final, 4),
                "opt_steps": opt_steps,
                "micro_steps": micro_steps,
                "wall_s": round(wall_s, 2),
                "leakage_guard": leakage_report.__dict__ if leakage_report else None,
                "cache_stats": cache_stats,
            },
        )
        del pre_base_sd, pre_head_sd, pre_simcc_sd
        print(f"[{name}] PRE-EVAL CHECKPOINT EXPORTED {merged_out} | reload_parity={export_rep['reload_parity']}", flush=True)
        run_post_export_hook(cfg.get("post_export_cmd"), merged_out)

    final_score, final_extra = _run_mid_eval("final")
    final_sel_score = compute_eval_selection_score(final_score, final_extra, stage1_preset)

    for st in bucket_state:
        bucket_state[st]["prefetcher"].close()

    if export_final:
        # v12 P0-1 fix: compare like-for-like selection scores (best_score vs final_sel_score),
        # never apples-vs-oranges sel_score vs raw unweighted bal_s2!
        if best_base_cpu is not None and best_head_cpu is not None and best_opt != opt_steps and best_score > final_sel_score:
            print(
                f"[{name}] exporting TRUE BEST checkpoint opt={best_opt} "
                f"(sel={best_score*100:.2f}% > final_sel={final_sel_score*100:.2f}%, "
                f"bal={best_bal_score*100:.2f}% vs final_bal={final_score*100:.2f}%)",
                flush=True,
            )
            chosen = f"best_opt_{best_opt}"
            chosen_base_sd = best_base_cpu
            chosen_head_sd = best_head_cpu
            chosen_simcc_sd = best_simcc_cpu
            export_rep = _export_from_cpu_dicts(
                base_model=base,
                base_cpu_sd=chosen_base_sd,
                head_cpu_sd=chosen_head_sd,
                ecfg=ecfg,
                out_dir=merged_out,
                processor=processor,
                simcc_cpu_sd=chosen_simcc_sd,
                motor_hist_enc=motor_hist_enc,
                meta={
                    "name": name,
                    "chosen_ckpt": chosen,
                    "best_opt": best_opt,
                    "best_micro_val_sel_score": round(best_score, 4),
                    "final_micro_val_sel_score": round(final_sel_score, 4),
                    "best_micro_val_bal_s2": round(best_bal_score, 4),
                    "final_micro_val_bal_s2": round(final_score, 4),
                    "cfg": cfg,
                    "preflight_mfu": round(pf_mfu, 4),
                    "achieved_tflops": round(achieved_tflops, 2),
                    "achieved_mfu": round(achieved_mfu, 4),
                    "query_utilization": round(q_util_final, 4),
                    "opt_steps": opt_steps,
                    "micro_steps": micro_steps,
                    "wall_s": round(wall_s, 2),
                    "leakage_guard": leakage_report.__dict__ if leakage_report else None,
                    "cache_stats": cache_stats,
                },
            )
            del chosen_base_sd, chosen_head_sd, chosen_simcc_sd
            print(f"[{name}] EXPORTED {merged_out} | chosen={chosen} | reload_parity={export_rep['reload_parity']}", flush=True)
            run_post_export_hook(cfg.get("post_export_cmd"), merged_out)
        else:
            chosen = "final"
            # R2-P2-5 + R3-P1-3 fix: update on-disk merge_report.json atomically (both meta & top-level)
            # so chosen_ckpt and final_micro_val_sel_score are never stale!
            mr_path = merged_out / "merge_report.json"
            if mr_path.is_file():
                try:
                    update_merge_report_for_final_ckpt(
                        mr_path,
                        chosen=chosen,
                        best_opt=best_opt,
                        best_score=best_score,
                        final_sel_score=final_sel_score,
                        best_bal_score=best_bal_score,
                        final_score=final_score,
                        export_rep=export_rep if isinstance(export_rep, dict) else None,
                    )
                except Exception as exc:
                    print(f"[{name}] warn: failed updating merge_report.json for final ckpt: {exc}", flush=True)
            print(
                f"[{name}] keeping pre-eval exported final checkpoint {merged_out} "
                f"(final_sel={final_sel_score*100:.2f}%, final_bal={final_score*100:.2f}%)",
                flush=True,
            )

    summary = {
        "name": name,
        "status": "ok",
        "cfg": cfg,
        "preflight_tflops": round(pf_tflops, 2),
        "preflight_mfu": round(pf_mfu, 4),
        "achieved_tflops": round(achieved_tflops, 2),
        "achieved_mfu": round(achieved_mfu, 4),
        "query_utilization": round(q_util_final, 4),
        "opt_steps": opt_steps,
        "micro_steps": micro_steps,
        "wall_s": round(wall_s, 2),
        "eval_pause_s": round(eval_pause_s, 2),
        "hbm_est": hbm_est,
        "hbm_live": hbm_live,
        "micro_val_final_bal_s2": round(final_score, 4),
        "micro_val_final_sel_score": round(final_sel_score, 4),
        "micro_val_final_extra": final_extra,
        "micro_val_best_bal_s2": round(best_bal_score if best_bal_score >= 0.0 else best_score, 4),
        "micro_val_best_sel_score": round(best_score, 4),
        "micro_val_best_opt": best_opt,
        "micro_val_best_extra": best_extra,
        "chosen_ckpt": chosen,
        "checkpoints": checkpoints,
        "curve": curve,
        "export": export_rep,
    }
    if save_head_ckpt_path is not None:
        save_head_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        # P1-3c + R3-P0-1 fix: save the chosen best/EMA head weights overlaid onto full head.state_dict()
        # so frozen Stage-B keys are never dropped!
        if best_head_cpu is not None and chosen.startswith("best_opt_"):
            src_head_sd = best_head_cpu
        else:
            src_head_sd = build_ema_merged_cpu_state_dict(head, ema_tracker, "head", dtype=torch.float16)
        h_sd = {f"head_step1.{k}": v.detach().cpu().to(torch.float16).contiguous() for k, v in src_head_sd.items()}
        torch.save(h_sd, save_head_ckpt_path)
        print(f"[{name}] saved head ckpt -> {save_head_ckpt_path} ({len(h_sd)} tensors, chosen={chosen})", flush=True)

    del base, inner, head, simcc_head, opt_bundle, tpu_pg_muon, tpu_pg_adam, best_base_cpu, best_head_cpu, best_simcc_cpu
    gc.collect()
    _sync_device(device)
    return summary


