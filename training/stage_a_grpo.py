"""Stage A Grounding RLVR (GRPO) Trainer — Phase 2 of the Stage A v5 + RLVR blueprint.

100% static-shape, XLA/V6E1-native single-pass Group Relative Policy Optimization directly
on verifiable bbox-annotated desktop UI datasets (zero teacher, zero reward model, zero
autoregressive token decoding!).

Key invariants:
  - Strictly excludes point-only datasets (e.g. UGround, OmniAct) from in-bbox RLVR.
  - Single forward pass per image/stage -> samples G=8 (patch m, subpatch u) actions via
    static-shape Gumbel-max + Gaussian perturbation with exact joint log-prob.
  - Exact geometric rewards:
      * Stage 2/3: R = R_hit (1.0 if inside GT bbox) + 0.25 * exp(-d_box / 25px_native)
      * Stage 1:   R = 0.5 * R_cap_mid + 0.3 * R_cap_fine + 0.5 * R_hit
      * 2x2 tiles: +1 if chosen tile contains GT, -1 otherwise (listwise/pairwise present_logit)
  - Group-relative advantage A_i = (R_i - mean(R)) / (std(R) + 1e-4) with zero-variance
    group masking, clipped surrogate (eps=0.2), and non-negative Schulman k3 KL penalty
    to frozen v5 reference policy (beta_kl=0.02, zero extra grad memory on ref logits).
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from stage_a_data import (
    MID_ZOOM_MAX_H,
    MID_ZOOM_MAX_W,
    STAGE2_IMAGE_H,
    STAGE2_IMAGE_W,
    MultiQueryPack,
    is_stage1_preset,
    make_canonical_ref_key,
)
from train_executioner import STRICT_MFU_FLOOR, enforce_mfu_gate

# --- v12_17 & v12_18 canonical reward/AEPO integration (unified training/v12/) ---
from v12.aepo_reward import (
    AEPOConfig,
    DynamicKLController,
    TinyIconRewardShaper,
    TinyRewardConfig,
    aepo_normalize_advantages,
    asymmetric_clip_surrogate,
)

# --- v12_18 dynamic KL controller instance (cat5, 2026-12-23) ---
# Module-level singleton; the training loop calls .update(observed_kl) after
# each optimization step when gcfg.aepo_dynamic_kl=True.
_v12_18_kl_controller: DynamicKLController | None = None


def _v12_18_init_kl_controller(gcfg: StageAGrpoConfig) -> DynamicKLController | None:
    """Initialize the dynamic KL controller from config (call once at training start)."""
    global _v12_18_kl_controller
    if gcfg.aepo_dynamic_kl:
        _v12_18_kl_controller = DynamicKLController(
            target_kl=gcfg.aepo_target_kl,
            init_beta=gcfg.beta_kl,
            min_beta=gcfg.aepo_kl_min_beta,
            max_beta=gcfg.aepo_kl_max_beta,
            lr=gcfg.aepo_kl_lr,
            deadband=gcfg.aepo_kl_deadband,
        )
    else:
        _v12_18_kl_controller = None
    return _v12_18_kl_controller


def _v12_18_effective_beta_kl(gcfg: StageAGrpoConfig) -> float:
    """F2 (cat2, 2026-12-23): controller-aware effective KL beta for gating decisions.

    Returns the dynamic controller's current beta when ``aepo_dynamic_kl`` is on and the
    controller exists, else the raw ``gcfg.beta_kl``. Callers MUST gate reference-log-prob
    computation on this value (not the raw config beta) so ref log-probs exist whenever the
    controller wants a non-zero beta — previously the caller gated on raw ``beta_kl`` while the
    callee gated on the controller beta, which crashed with
    ``ValueError: ref_log_probs must be provided when beta_kl > 0.0`` once the controller was
    wired (probe-reproduced). Bit-identical to the raw beta when dynamic KL is off.
    """
    if bool(getattr(gcfg, "aepo_dynamic_kl", False)) and _v12_18_kl_controller is not None:
        return float(_v12_18_kl_controller.beta)
    return float(gcfg.beta_kl)

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


@dataclass
class StageAGrpoConfig:
    """Hyperparameters matching Phase 2 Grounding RLVR blueprint."""

    group_size: int = 8
    chained_group_size: int = 4
    chained_batch_frac: float = 0.25
    tau: float = 1.4
    sub_sigma: float = 0.15
    sub_lp_weight: float = 0.1  # Audit #2 P1-4: balance lp_u vs lp_m (was 14.7x dominant at 1.0)
    clip_eps: float = 0.2
    beta_kl: float = 0.02
    r_scale_px: float = 25.0
    stage1_dense_weight: float = 0.35
    stage1_dense_scale_frac: float = 0.15
    # Phase-2 v9 GUI-G2 continuous Gaussian spatial reward (arXiv:2507.15846)
    use_gui_g2_reward: bool = True
    gui_g2_alpha: float = 0.5
    gui_g2_hit_bonus: float = 0.5
    gui_g2_min_sigma_norm_s1: float = 45.0
    gui_g2_min_sigma_norm_s2: float = 15.0
    # Phase-2 v9 InfiGUI-G1 Adaptive Entropy Policy Optimization (AEPO, arXiv:2508.05731)
    use_aepo: bool = True
    aepo_target_entropy_frac: float = 0.20
    aepo_entropy_coef: float = 0.02
    aepo_max_entropy_coef: float = 0.08
    aepo_neg_adv_boost: float = 0.25
    tile_loss_weight: float = 0.5
    tile_margin: float = 1.0
    sft_anchor_weight: float = 0.15
    present_bce_weight: float = 0.5
    simcc_aux_weight: float = 0.1
    innerzoom_aux_weight: float = 0.0  # P0-7 fix: v11 Bug #3 default 0.15 doubled GRPO loss with 1-hot CE
    teacher_kd_lambda: float = 0.0
    teacher_kd_temp: float = 1.5
    log_every: int = 10
    tiny_px_threshold: float = 25.0
    tiny_icon_mult: float = 3.0
    # v12_17 tiny-icon IoU reward shaper (cat5, 2026-12-23)
    # Replaces stage-2/3 r_hit + r_dist with scale-invariant continuous shaping.
    # Default OFF — enable via use_tiny_iou_shaper=True in the GRPO config.
    use_tiny_iou_shaper: bool = False
    tiny_iou_gate_to_tiny: bool = False  # if True, blend: R = R_legacy*(1-tiny) + R_shaper*tiny
    tiny_iou_config: TinyRewardConfig | None = None  # None = use shaper defaults
    # v12_18 AEPO advantage normalizer + asymmetric clip + dynamic KL (cat5, 2026-12-23)
    # Hardens the GRPO loss stack: scale-aware degenerate detection, exact
    # re-centering, asymmetric clip (wider eps_neg for faster unlearning of
    # bad actions), and a dynamic KL controller replacing fixed beta_kl.
    # Default OFF — enable via use_aepo_adv_norm=True in the GRPO config.
    use_aepo_adv_norm: bool = False
    aepo_eps_pos: float = 0.20       # clip range for A >= 0 (matches legacy clip_eps)
    aepo_eps_neg: float = 0.30       # clip range for A < 0 (wider -> faster unlearning)
    aepo_dynamic_kl: bool = False    # if True, use DynamicKLController instead of fixed beta_kl
    aepo_target_kl: float = 0.04     # dynamic KL controller target (canonical v12.AEPOConfig)
    aepo_kl_min_beta: float = 0.005  # dynamic KL controller lower bound (canonical v12.AEPOConfig)
    aepo_kl_max_beta: float = 0.25   # dynamic KL controller upper bound (canonical v12.AEPOConfig)
    aepo_kl_lr: float = 0.5          # dynamic KL controller log-space gain
    aepo_kl_deadband: float = 0.25   # dynamic KL controller deadband (relative error)
    aepo_zero_var_tol: float = 1e-6  # scale-aware degenerate group tolerance
    aepo_config: AEPOConfig | None = None  # None = build from fields above
    lr_llm: float = 5e-5
    vision_lr_mult: float = 0.2  # -> 1e-5
    lr_head_mult: float = 2.0  # -> 1e-4
    weight_decay: float = 0.0
    ema_decay: float = 0.0
    grad_clip: float = 1.0
    opt_steps: int = 400
    ppo_epochs: int = 1
    mfu_floor: float = STRICT_MFU_FLOOR


def make_grpo_ref_key(
    image_sha256: str,
    stage: str,
    instruction_or_ids: str | Sequence[int] | torch.Tensor,
) -> str:
    """Deterministic canonical key for offline GRPO ref logits & difficulty filtering.

    Strings always delegate to `stage_a_data.make_canonical_ref_key` so
    `precompute_offline_ref_logits`, `OfflineRefLogitTable.filter_packs`, and
    `ThreadedMultiqueryPrefetcher._offline_ref_keys` share ONE exact key schema.
    """
    if isinstance(instruction_or_ids, str):
        return make_canonical_ref_key(image_sha256, stage, instruction_or_ids)
    if isinstance(instruction_or_ids, torch.Tensor):
        payload = instruction_or_ids.detach().cpu().numpy().tobytes()
    else:
        payload = ",".join(str(int(x)) for x in instruction_or_ids).encode("utf-8")
    dig = hashlib.blake2b(payload, digest_size=8).hexdigest()
    return f"{str(image_sha256)}:{str(stage)}:{dig}"


class OfflineRefLogitTable:
    """Compact FP16 offline GRPO reference table (works identically on TPU V5E1/V6E1, CUDA, CPU).

    Stores per-query FP16 `ref_pointer_logits` [N, P], FP16 `ref_subpatch_xy` [N, 2],
    `p_hit` [N], and `d_box_px` [N] so Phase 2 GRPO can:
      (a) pre-filter saturated easy (p_hit > 0.95) and impossible outlier queries before training
      (b) completely eliminate the live frozen ref model copy (3.57 GiB HBM + ~25% FLOPs).
    """

    def __init__(
        self,
        keys: Sequence[str],
        ref_pointer_logits: torch.Tensor,
        ref_subpatch_xy: torch.Tensor,
        p_hit: torch.Tensor,
        d_box_px: torch.Tensor,
        stage: str = "stage1",
        meta: dict[str, Any] | None = None,
    ) -> None:
        n = len(keys)
        if int(ref_pointer_logits.shape[0]) != n or int(ref_subpatch_xy.shape[0]) != n:
            raise ValueError("OfflineRefLogitTable key count does not match logit rows")
        if int(p_hit.shape[0]) != n or int(d_box_px.shape[0]) != n:
            raise ValueError("OfflineRefLogitTable key count does not match difficulty rows")
        self.keys: list[str] = [str(k) for k in keys]
        self.index: dict[str, int] = {k: i for i, k in enumerate(self.keys)}
        self.ref_pointer_logits = ref_pointer_logits.detach().cpu().to(torch.float16).contiguous()
        self.ref_subpatch_xy = ref_subpatch_xy.detach().cpu().to(torch.float16).contiguous()
        self.p_hit = p_hit.detach().cpu().to(torch.float32).contiguous()
        self.d_box_px = d_box_px.detach().cpu().to(torch.float32).contiguous()
        self.stage = str(stage)
        self.meta: dict[str, Any] = dict(meta or {})

    def __len__(self) -> int:
        return len(self.keys)

    def nbytes(self) -> int:
        return int(
            self.ref_pointer_logits.numel() * self.ref_pointer_logits.element_size()
            + self.ref_subpatch_xy.numel() * self.ref_subpatch_xy.element_size()
            + self.p_hit.numel() * self.p_hit.element_size()
            + self.d_box_px.numel() * self.d_box_px.element_size()
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format": "grpo_offline_ref_v1",
                "stage": self.stage,
                "keys": self.keys,
                "ref_pointer_logits": self.ref_pointer_logits,
                "ref_subpatch_xy": self.ref_subpatch_xy,
                "p_hit": self.p_hit,
                "d_box_px": self.d_box_px,
                "meta": self.meta,
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path, map_device: str | torch.device = "cpu") -> "OfflineRefLogitTable":
        blob = torch.load(Path(path), map_location=map_device, weights_only=False)
        if not isinstance(blob, dict) or blob.get("format") != "grpo_offline_ref_v1":
            raise ValueError(f"unsupported offline ref table format in {path}")
        return cls(
            keys=blob["keys"],
            ref_pointer_logits=blob["ref_pointer_logits"],
            ref_subpatch_xy=blob["ref_subpatch_xy"],
            p_hit=blob["p_hit"],
            d_box_px=blob["d_box_px"],
            stage=str(blob.get("stage", "stage1")),
            meta=dict(blob.get("meta", {})),
        )

    def lookup_batch(
        self,
        keys: Sequence[str | tuple[Any, ...] | None] | None,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not keys:
            return None
        idxs: list[int] = []
        valid_rows: list[bool] = []
        n_valid = 0
        for k in keys:
            if k is None:
                idxs.append(0)
                valid_rows.append(False)
                continue
            if isinstance(k, tuple) and len(k) == 3:
                dig = k[2].hex() if isinstance(k[2], (bytes, bytearray)) else str(k[2])
                norm_k = f"{k[0]}:{k[1]}:{dig}"
            else:
                norm_k = str(k)
            idx = self.index.get(norm_k)
            if idx is None:
                return None
            idxs.append(idx)
            valid_rows.append(True)
            n_valid += 1
        if n_valid == 0:
            return None
        idx_t = torch.tensor(idxs, dtype=torch.long)
        # Never serve ref logits in lower precision than stored; compute_grpo_log_probs upcasts to fp32.
        serve_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        ptr = self.ref_pointer_logits.index_select(0, idx_t).to(device=device, dtype=serve_dtype, non_blocking=True)
        sub = self.ref_subpatch_xy.index_select(0, idx_t).to(device=device, dtype=serve_dtype, non_blocking=True)
        if n_valid < len(keys):
            vm = torch.tensor(valid_rows, device=device, dtype=torch.bool).unsqueeze(1)
            ptr = torch.where(vm, ptr, torch.zeros_like(ptr))
            sub = torch.where(vm, sub, torch.zeros_like(sub))
        return ptr, sub

    def filter_packs(
        self,
        packs: Sequence[MultiQueryPack],
        *,
        stage: str | None = None,
        min_p_hit: float = 0.0,
        max_p_hit: float = 0.95,
        max_impossible_d_err_px: float = 500.0,
        drop_unscored: bool = False,
    ) -> tuple[list[MultiQueryPack], dict[str, Any]]:
        """Pre-filter saturated easy (p_hit > max_p_hit) and impossible outlier queries."""
        st = self.stage if stage is None else str(stage)
        filtered: list[MultiQueryPack] = []
        kept = 0
        dropped_easy = 0
        dropped_impossible = 0
        dropped_too_hard = 0
        unscored_kept = 0
        unscored_dropped = 0
        for p in packs:
            kept_q: list[dict[str, Any]] = []
            for q in p.queries:
                key = make_grpo_ref_key(p.image_sha256, st, q["instruction"])
                idx = self.index.get(key)
                if idx is None:
                    if drop_unscored:
                        unscored_dropped += 1
                    else:
                        kept_q.append(q)
                        unscored_kept += 1
                        kept += 1
                    continue
                ph = float(self.p_hit[idx].item())
                de = float(self.d_box_px[idx].item())
                if ph > float(max_p_hit):
                    dropped_easy += 1
                    continue
                if ph <= 0.0 and de > float(max_impossible_d_err_px):
                    dropped_impossible += 1
                    continue
                if float(min_p_hit) > 0.0 and ph < float(min_p_hit):
                    dropped_too_hard += 1
                    continue
                kept_q.append(q)
                kept += 1
            if kept_q:
                filtered.append(
                    MultiQueryPack(
                        image_sha256=p.image_sha256,
                        jpeg_bytes=p.jpeg_bytes,
                        orig_w=p.orig_w,
                        orig_h=p.orig_h,
                        queries=kept_q,
                        source_name=p.source_name,
                        filename=p.filename,
                    )
                )
        return filtered, {
            "stage": st,
            "input_packs": len(packs),
            "output_packs": len(filtered),
            "kept_queries": kept,
            "dropped_easy": dropped_easy,
            "dropped_impossible": dropped_impossible,
            "dropped_too_hard": dropped_too_hard,
            "unscored_kept": unscored_kept,
            "unscored_dropped": unscored_dropped,
        }


def precompute_offline_ref_logits(
    forward_fn: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
    batches: Iterable[dict[str, Any]],
    *,
    stage: str,
    grid_h: int,
    grid_w: int,
    group_size: int = 8,
    tau: float = 1.4,
    sub_sigma: float = 0.15,
    out_path: str | Path | None = None,
    seed: int = 0,
) -> tuple[OfflineRefLogitTable, dict[str, Any]]:
    """One-pass no_grad precompute helper recording FP16 ref logits + difficulty (p_hit, d_box_px).

    Each batch dict must provide:
      - 'keys': Sequence[str] of length B (e.g. from make_grpo_ref_key)
      - 'target_bbox_norm1000': Tensor [B, 4]
      - optional 'orig_wh': Tensor [B, 2]
      - optional 'sample_weight': Tensor [B] (rows <= 0 skipped)
    """
    t0 = time.perf_counter()
    keys_all: list[str] = []
    ptr_rows: list[torch.Tensor] = []
    sub_rows: list[torch.Tensor] = []
    phit_rows: list[torch.Tensor] = []
    derr_rows: list[torch.Tensor] = []
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    with torch.no_grad():
        for batch in batches:
            if "keys" in batch:
                keys = batch["keys"]
            elif "image_sha256s" in batch and "instructions" in batch:
                keys = [
                    make_canonical_ref_key(sha, stage, inst) if str(inst).strip() else None
                    for sha, inst in zip(batch["image_sha256s"], batch["instructions"])
                ]
            else:
                raise KeyError("precompute_offline_ref_logits batch must provide 'keys' or ('image_sha256s', 'instructions')")
            pred = forward_fn(batch)
            ptr = pred["pointer_logits"].detach()
            sub = pred["subpatch_xy"].detach()
            if ptr.device.type != "cpu":
                ptr_cpu = ptr.cpu()
                sub_cpu = sub.cpu()
            else:
                ptr_cpu = ptr
                sub_cpu = sub
            bbox = batch["target_bbox_norm1000"].detach().cpu()
            owh = batch["orig_wh"].detach().cpu() if batch.get("orig_wh") is not None else None
            sw = batch["sample_weight"].detach().cpu() if batch.get("sample_weight") is not None else None

            sampled = sample_grpo_actions(
                pointer_logits=ptr_cpu,
                subpatch_xy=sub_cpu,
                grid_h=grid_h,
                grid_w=grid_w,
                group_size=group_size,
                tau=tau,
                sub_sigma=sub_sigma,
                generator=gen,
                compute_log_probs=False,
            )
            rew = compute_grpo_rewards(
                coords_norm1000=sampled["coords_norm1000"],
                target_bbox_norm1000=bbox,
                stage=stage,
                orig_wh=owh,
            )
            # Normalize r_hit to [0, 1] hit probability (stage1 scales r_hit by 0.5).
            hit_scale = 2.0 if is_stage1_preset(stage) else 1.0
            p_hit_b = (rew["r_hit"].float() * hit_scale).clamp(0.0, 1.0).mean(dim=-1)
            d_box_b = rew["d_box_px"].float().min(dim=-1).values

            for i, k in enumerate(keys):
                if sw is not None and float(sw[i].item()) <= 0.0:
                    continue
                if k is None:
                    continue
                keys_all.append(str(k))
                ptr_rows.append(ptr_cpu[i].to(torch.float16).contiguous())
                sub_rows.append(sub_cpu[i].to(torch.float16).contiguous())
                phit_rows.append(p_hit_b[i : i + 1])
                derr_rows.append(d_box_b[i : i + 1])

    if not keys_all:
        raise RuntimeError("precompute_offline_ref_logits produced 0 rows")

    table = OfflineRefLogitTable(
        keys=keys_all,
        ref_pointer_logits=torch.stack(ptr_rows, dim=0),
        ref_subpatch_xy=torch.stack(sub_rows, dim=0),
        p_hit=torch.cat(phit_rows, dim=0),
        d_box_px=torch.cat(derr_rows, dim=0),
        stage=stage,
        meta={
            "group_size": int(group_size),
            "tau": float(tau),
            "sub_sigma": float(sub_sigma),
            "grid_h": int(grid_h),
            "grid_w": int(grid_w),
        },
    )
    if out_path is not None:
        table.save(out_path)
    stats = {
        "entries": len(table),
        "size_mb": round(table.nbytes() / float(1024 * 1024), 3),
        "mean_p_hit": round(float(table.p_hit.mean().item()), 4),
        "frac_easy_gt_095": round(float((table.p_hit > 0.95).float().mean().item()), 4),
        "frac_zero_hit": round(float((table.p_hit <= 0.0).float().mean().item()), 4),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    return table, stats


def filter_bbox_only_packs(
    packs: Sequence[MultiQueryPack],
    tiny_px_threshold: float = 30.0,
    tiny_icon_mult: float = 3.0,
) -> tuple[list[MultiQueryPack], list[float]]:
    """Keep strictly bbox-annotated desktop packs (EXCLUDES point-only rows like uground).

    Returns (filtered_packs, sampling_weights) oversampling `< tiny_px_threshold` icons
    by `tiny_icon_mult` (default 3.0x).
    """
    filtered: list[MultiQueryPack] = []
    weights: list[float] = []
    for p in packs:
        bbox_queries: list[dict[str, Any]] = []
        for q in p.queries:
            if bool(q.get("is_point_only", False)):
                continue
            src_q = str(q.get("source_name") or p.source_name or "").strip().lower()
            if src_q in ("uground", "aguvis_omniact"):
                continue
            bx = q.get("bbox_norm1000")
            if not isinstance(bx, (list, tuple)) or len(bx) != 4:
                continue
            try:
                bx_f = [float(v) for v in bx]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in bx_f):
                continue
            if bx_f[2] <= bx_f[0] or bx_f[3] <= bx_f[1]:
                continue
            bbox_queries.append(q)
        if not bbox_queries:
            continue
        fp = MultiQueryPack(
            image_sha256=p.image_sha256,
            jpeg_bytes=p.jpeg_bytes,
            orig_w=p.orig_w,
            orig_h=p.orig_h,
            source_name=p.source_name,
            queries=bbox_queries,
        )
        filtered.append(fp)
        ow = float(max(1, int(p.orig_w)))
        oh = float(max(1, int(p.orig_h)))
        has_tiny = False
        for q in bbox_queries:
            bx = q["bbox_norm1000"]
            bw_px = (float(bx[2]) - float(bx[0])) / 1000.0 * ow
            bh_px = (float(bx[3]) - float(bx[1])) / 1000.0 * oh
            if min(bw_px, bh_px) < float(tiny_px_threshold):
                has_tiny = True
                break
        weights.append(float(tiny_icon_mult) if has_tiny else 1.0)
    return filtered, weights


def _normal_log_prob(x: torch.Tensor, mean: torch.Tensor, sigma: float) -> torch.Tensor:
    inv_sig = 1.0 / max(float(sigma), 1e-6)
    z = (x - mean) * inv_sig
    return -0.5 * (z * z) - math.log(max(float(sigma), 1e-6)) - _LOG_SQRT_2PI


def _censored_normal_log_prob(u_clamped: torch.Tensor, mean: torch.Tensor, sigma: float) -> torch.Tensor:
    """Exact log-density/mass of a Gaussian censored (clamped) to [0, 1].

    Interior (0 < u < 1) uses the Normal density; boundary point masses at u=0 and u=1
    use exact log-CDF `log Phi((0 - mu)/sigma)` and `log(1 - Phi((1 - mu)/sigma)) = log Phi((mu - 1)/sigma)`.
    """
    sig = max(float(sigma), 1e-6)
    inv_sig = 1.0 / sig
    interior = _normal_log_prob(u_clamped, mean, sig)
    low_mass = torch.special.log_ndtr((0.0 - mean) * inv_sig)
    high_mass = torch.special.log_ndtr((mean - 1.0) * inv_sig)
    return torch.where(u_clamped <= 0.0, low_mass, torch.where(u_clamped >= 1.0, high_mass, interior))


def compute_grpo_log_probs(
    pointer_logits: torch.Tensor,
    subpatch_xy: torch.Tensor,
    sampled_m: torch.Tensor,
    sampled_u: torch.Tensor,
    tau: float = 1.0,
    sub_sigma: float = 0.12,
    sub_lp_weight: float = 0.1,
) -> torch.Tensor:
    """Compute exact joint log-prob [B, G] = log_softmax(logits/tau)[m] + sub_lp_weight * log p_censored_normal(u | mu, sigma).

    Args:
        pointer_logits: [B, P]
        subpatch_xy:    [B, 2] in [0, 1]
        sampled_m:      [B, G] long patch indices
        sampled_u:      [B, G, 2] executed sub-patch offsets in [0, 1] (clamped before scoring)
        sub_lp_weight:  Audit #2 P1-4 balance factor preventing lp_u from dominating lp_m by 14.7x.
    """
    t = max(float(tau), 1e-4)
    log_p_patch = F.log_softmax(pointer_logits.float() / t, dim=-1)  # [B, P]
    lp_m = log_p_patch.gather(dim=1, index=sampled_m.long())  # [B, G]
    mu_u = subpatch_xy.float().unsqueeze(1)  # [B, 1, 2]
    u_exec = sampled_u.float().clamp(0.0, 1.0)
    lp_u = _censored_normal_log_prob(u_exec, mu_u, sigma=sub_sigma).sum(dim=-1)  # [B, G]
    return lp_m + float(sub_lp_weight) * lp_u


def sample_grpo_actions(
    pointer_logits: torch.Tensor,
    subpatch_xy: torch.Tensor,
    grid_h: int,
    grid_w: int,
    group_size: int = 8,
    tau: float = 1.0,
    sub_sigma: float = 0.12,
    generator: torch.Generator | None = None,
    compute_log_probs: bool = True,
    sub_lp_weight: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Static-shape single-pass GRPO sampling via Gumbel-max + Normal subpatch perturbation.

    Returns dict with:
      - coords_norm1000: [B, G, 2] clamped to [0, 1000]
      - sampled_m:       [B, G] long patch indices
      - sampled_u:       [B, G, 2] raw Normal subpatch samples (for exact log-prob)
      - log_probs:       [B, G] exact joint log-prob under current policy
    """
    b, p = pointer_logits.shape
    g = max(1, int(group_size))
    gh, gw = int(grid_h), int(grid_w)
    if gh * gw != p:
        raise ValueError(f"grid_h*grid_w ({gh}*{gw}={gh*gw}) != pointer_logits dim P ({p})")
    dev = pointer_logits.device
    t = max(float(tau), 1e-4)

    # Static-shape Gumbel-max Categorical sampling (zero host sync on XLA/V6E1!).
    u_unif = torch.rand((b, g, p), device=dev, dtype=torch.float32, generator=generator).clamp(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u_unif))
    scaled_logits = (pointer_logits.float() / t).unsqueeze(1)  # [B, 1, P]
    sampled_m = (scaled_logits + gumbel).argmax(dim=-1)  # [B, G]

    # Sample continuous subpatch offsets around query-conditioned subpatch_xy.
    mu_u = subpatch_xy.float().unsqueeze(1).expand(b, g, 2)
    eps_u = torch.randn((b, g, 2), device=dev, dtype=torch.float32, generator=generator)
    sampled_u = mu_u + float(sub_sigma) * eps_u
    u_clamped = sampled_u.clamp(0.0, 1.0)

    gy = (sampled_m // gw).float()
    gx = (sampled_m % gw).float()
    px = ((gx + u_clamped[..., 0]) / float(gw)) * 1000.0
    py = ((gy + u_clamped[..., 1]) / float(gh)) * 1000.0
    coords = torch.stack([px, py], dim=-1).clamp(0.0, 1000.0)

    out: dict[str, torch.Tensor] = {
        "coords_norm1000": coords,
        "sampled_m": sampled_m,
        "sampled_u": u_clamped,
    }
    if compute_log_probs:
        out["log_probs"] = compute_grpo_log_probs(
            pointer_logits,
            subpatch_xy,
            sampled_m,
            u_clamped,
            tau=t,
            sub_sigma=sub_sigma,
            sub_lp_weight=sub_lp_weight,
        )
    return out


def compute_gui_g2_gaussian_reward(
    coords_norm1000: torch.Tensor,
    target_bbox_norm1000: torch.Tensor,
    alpha: float = 0.5,
    min_sigma_norm: float = 15.0,
) -> torch.Tensor:
    """GUI-G2 continuous 2D Gaussian spatial reward (arXiv:2507.15846) in (0, 1].

    Centered on the target bbox with bbox-proportional sigma = max(alpha * side, min_sigma_norm),
    guaranteeing dense, non-zero gradient and reward variance even on <25px ScreenSpot-Pro icons.
    """
    px = coords_norm1000[..., 0].float()
    py = coords_norm1000[..., 1].float()
    bx = target_bbox_norm1000.float()
    cx = 0.5 * (bx[:, 0:1] + bx[:, 2:3])
    cy = 0.5 * (bx[:, 1:2] + bx[:, 3:4])
    bw = (bx[:, 2:3] - bx[:, 0:1]).clamp_min(1e-3)
    bh = (bx[:, 3:4] - bx[:, 1:2]).clamp_min(1e-3)
    sig_x = (float(alpha) * bw).clamp_min(float(min_sigma_norm))
    sig_y = (float(alpha) * bh).clamp_min(float(min_sigma_norm))
    z2 = ((px - cx) / sig_x).square() + ((py - cy) / sig_y).square()
    return torch.exp(-0.5 * z2.clamp(max=200.0))


def compute_grpo_rewards(
    coords_norm1000: torch.Tensor,
    target_bbox_norm1000: torch.Tensor,
    stage: str = "stage2",
    orig_wh: torch.Tensor | None = None,
    r_scale_px: float = 25.0,
    mid_max_w: int = MID_ZOOM_MAX_W,
    mid_max_h: int = MID_ZOOM_MAX_H,
    fine_w: int = STAGE2_IMAGE_W,
    fine_h: int = STAGE2_IMAGE_H,
    stage1_dense_weight: float = 0.35,
    stage1_dense_scale_frac: float = 0.15,
    use_gui_g2_reward: bool = False,
    gui_g2_alpha: float = 0.5,
    gui_g2_hit_bonus: float = 0.5,
    gui_g2_min_sigma_norm_s1: float = 45.0,
    gui_g2_min_sigma_norm_s2: float = 15.0,
    use_tiny_iou_shaper: bool = False,
    tiny_iou_gate_to_tiny: bool = False,
    tiny_iou_config: TinyRewardConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exact verifiable geometric GRPO rewards [B, G] from GT bbox.

    Supports all Stage-1 presets via is_stage1_preset(stage) (incl. stage1_m1008)
    and optional GUI-G2 continuous bbox-proportional Gaussian spatial reward (arXiv:2507.15846).
    """
    px = coords_norm1000[..., 0].float()  # [B, G]
    py = coords_norm1000[..., 1].float()  # [B, G]
    bx = target_bbox_norm1000.float()  # [B, 4]
    x0 = bx[:, 0:1]
    y0 = bx[:, 1:2]
    x1 = bx[:, 2:3]
    y1 = bx[:, 3:4]

    inside = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
    r_hit_raw = inside.to(torch.float32)
    is_s1 = is_stage1_preset(stage)

    if orig_wh is not None:
        ow = orig_wh[:, 0:1].float().clamp_min(1.0)
        oh = orig_wh[:, 1:2].float().clamp_min(1.0)
    else:
        ow = torch.full_like(x0, float(fine_w if not is_s1 else mid_max_w))
        oh = torch.full_like(y0, float(fine_h if not is_s1 else mid_max_h))

    # Nearest point inside GT bbox -> exact Euclidean distance in native pixels (0 when inside).
    nx = torch.minimum(torch.maximum(px, x0), x1)
    ny = torch.minimum(torch.maximum(py, y0), y1)
    dx_px = (px - nx) * (ow / 1000.0)
    dy_px = (py - ny) * (oh / 1000.0)
    d_box_px = torch.sqrt(dx_px * dx_px + dy_px * dy_px + 1e-8) * (~inside).to(torch.float32)
    r_dist = 0.25 * torch.exp(-d_box_px / max(float(r_scale_px), 1e-3))

    r_gauss = compute_gui_g2_gaussian_reward(
        coords_norm1000=coords_norm1000,
        target_bbox_norm1000=target_bbox_norm1000,
        alpha=gui_g2_alpha,
        min_sigma_norm=gui_g2_min_sigma_norm_s1 if is_s1 else gui_g2_min_sigma_norm_s2,
    )

    if is_s1:
        tcx = 0.5 * (x0 + x1)
        tcy = 0.5 * (y0 + y1)
        mid_half_x = (0.35 * torch.minimum(ow, torch.full_like(ow, float(mid_max_w))) / ow * 1000.0).clamp(min=80.0, max=260.0)
        mid_half_y = (0.35 * torch.minimum(oh, torch.full_like(oh, float(mid_max_h))) / oh * 1000.0).clamp(min=80.0, max=260.0)
        cap_mid = ((px - tcx).abs() <= mid_half_x) & ((py - tcy).abs() <= mid_half_y)

        fine_half_x = (0.35 * torch.minimum(ow, torch.full_like(ow, float(fine_w))) / ow * 1000.0).clamp(min=45.0, max=160.0)
        fine_half_y = (0.35 * torch.minimum(oh, torch.full_like(oh, float(fine_h))) / oh * 1000.0).clamp(min=45.0, max=160.0)
        cap_fine = ((px - tcx).abs() <= fine_half_x) & ((py - tcy).abs() <= fine_half_y)

        dense_scale = (float(stage1_dense_scale_frac) * torch.maximum(ow, oh)).clamp_min(1.0)
        r_dense_s1 = float(stage1_dense_weight) * torch.exp(-d_box_px / dense_scale)

        r_cap_mid = 0.5 * cap_mid.to(torch.float32)
        r_cap_fine = 0.3 * cap_fine.to(torch.float32)
        r_hit = 0.5 * r_hit_raw
        if use_gui_g2_reward:
            reward = 0.8 * r_cap_mid + 0.8 * r_cap_fine + r_hit + 0.4 * r_gauss + r_dense_s1
        else:
            reward = r_cap_mid + r_cap_fine + r_hit + r_dense_s1
        # v12 P0-6 (F6 + P1-2b fix): normalize TinyIconRewardShaper to [0, 1] and preserve
        # Stage-1 crop-capture rewards (r_cap_mid/r_cap_fine) on exact [0, 1.89] legacy scale!
        r_tiny_shaper_s1: torch.Tensor | None = None
        if use_tiny_iou_shaper:
            _shaper_s1 = TinyIconRewardShaper(config=tiny_iou_config)
            _shaped_s1 = _shaper_s1.reward(
                pred_xy=coords_norm1000,
                gt_box=target_bbox_norm1000,
                orig_wh=orig_wh,
            )
            _sc1 = _shaper_s1.config
            _max_tiny_s1 = max(
                float(_sc1.w_inside + _sc1.w_gauss + _sc1.w_l2 + _sc1.w_diou + _sc1.lifeline_weight),
                1e-6,
            )
            r_tiny_shaper_s1 = _shaped_s1["reward"]
            _r_tiny_norm_s1 = r_tiny_shaper_s1 / _max_tiny_s1
            _s1_shaped_reward = 0.8 * r_cap_mid + 0.8 * r_cap_fine + 1.25 * _r_tiny_norm_s1
            if tiny_iou_gate_to_tiny and orig_wh is not None:
                _is_tiny_s1 = _shaped_s1["is_tiny"].float()
                while _is_tiny_s1.dim() < reward.dim():
                    _is_tiny_s1 = _is_tiny_s1.unsqueeze(-1)
                reward = reward * (1.0 - _is_tiny_s1) + _s1_shaped_reward * _is_tiny_s1
            else:
                reward = _s1_shaped_reward
        out_s1: dict[str, Any] = {
            "reward": reward,
            "r_hit": r_hit,
            "r_cap_mid": r_cap_mid,
            "r_cap_fine": r_cap_fine,
            "r_dense_s1": r_dense_s1,
            "r_gauss": r_gauss,
            "d_box_px": d_box_px,
        }
        if r_tiny_shaper_s1 is not None:
            out_s1["r_tiny_shaper"] = r_tiny_shaper_s1
        return out_s1

    r_hit = r_hit_raw
    if use_gui_g2_reward:
        hb = float(min(max(gui_g2_hit_bonus, 0.0), 1.0))
        reward = hb * r_hit + (1.0 - hb) * r_gauss + r_dist
    else:
        reward = r_hit + r_dist

    # --- v12_17 tiny-iou reward shaper (cat5, 2026-12-23) ---
    # When enabled, replace the stage-2/3 reward with scale-invariant
    # continuous shaping. The always-on lifeline term guarantees non-zero
    # group variance on all-miss groups (hard-zero-collapse protection).
    r_tiny_shaper: torch.Tensor | None = None
    if use_tiny_iou_shaper:
        _shaper = TinyIconRewardShaper(config=tiny_iou_config)
        _shaped = _shaper.reward(
            pred_xy=coords_norm1000,
            gt_box=target_bbox_norm1000,
            orig_wh=orig_wh,
        )
        r_tiny_shaper = _shaped["reward"]
        if tiny_iou_gate_to_tiny and orig_wh is not None:
            # Blend: legacy for large boxes, shaper for tiny icons only.
            _is_tiny = _shaped["is_tiny"].float()
            while _is_tiny.dim() < reward.dim():
                _is_tiny = _is_tiny.unsqueeze(-1)
            reward = reward * (1.0 - _is_tiny) + r_tiny_shaper * _is_tiny
        else:
            # Global application (safe: scale invariance verified, SNR 1.003).
            reward = r_tiny_shaper

    return {
        "reward": reward,
        "r_hit": r_hit,
        "r_dist": r_dist,
        "r_gauss": r_gauss,
        "d_box_px": d_box_px,
        "r_tiny_shaper": r_tiny_shaper,
    }


def compute_tile_routing_loss(
    present_logits_t: torch.Tensor,
    tile_contains_gt_t: torch.Tensor,
    tau: float = 1.0,
    margin: float = 1.0,
    generator: torch.Generator | None = None,
    tile_valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Contrastive listwise softmax CE + pairwise margin tile-router loss on [B, T] tiles.

    Supports any fixed sibling tile group size `T >= 2` (default static `T=4` for XLA).
    Padded slots indicated by `tile_valid_mask == 0` are masked via `-1e4` before softmax
    and excluded from pairwise margins, variance checks, and top-1 accuracy.
    Groups where all valid tiles contain GT or none contain GT are cleanly masked.
    """
    logits = present_logits_t.float()  # [B, T] or [T]
    gt_mask = tile_contains_gt_t.to(dtype=torch.float32)  # [B, T] or [T]
    if logits.ndim == 1 and gt_mask.ndim == 1 and logits.shape == gt_mask.shape and logits.shape[0] >= 2:
        logits = logits.unsqueeze(0)
        gt_mask = gt_mask.unsqueeze(0)
    if logits.shape != gt_mask.shape or logits.ndim != 2 or logits.shape[-1] < 2:
        raise ValueError(f"expected [B, T>=2] tile logits & gt_mask, got {logits.shape} vs {gt_mask.shape}")

    if tile_valid_mask is not None:
        v_mask = tile_valid_mask.to(device=logits.device, dtype=torch.float32)
        if v_mask.ndim == 1 and v_mask.shape[0] == logits.shape[-1] and logits.shape[0] == 1:
            v_mask = v_mask.unsqueeze(0)
        if v_mask.shape != logits.shape:
            raise ValueError(f"tile_valid_mask shape {v_mask.shape} != logits shape {logits.shape}")
        v_bool = v_mask > 0.5
        v_mask = v_bool.to(torch.float32)
    else:
        v_bool = torch.ones_like(logits, dtype=torch.bool)
        v_mask = torch.ones_like(logits, dtype=torch.float32)

    gt_mask = gt_mask * v_mask
    masked_logits = torch.where(v_bool, logits, logits.new_full((), -1e4))

    t = max(float(tau), 1e-4)
    log_p = F.log_softmax(masked_logits / t, dim=-1)  # [B, T]
    p = log_p.exp() * v_mask
    rewards_all = (gt_mask * 2.0 - 1.0) * v_mask  # +1 if valid & contains GT, -1 if valid & neg, 0 if pad

    # Exact expectation over valid sibling tiles (zero-variance analytical gradient!).
    v_sum = v_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    r_mean = (rewards_all * v_mask).sum(dim=-1, keepdim=True) / v_sum
    r_var = (((rewards_all - r_mean) ** 2) * v_mask).sum(dim=-1, keepdim=True) / v_sum
    r_std = torch.sqrt(r_var + 1e-8)
    pos_bool = (gt_mask > 0.5) & v_bool
    neg_bool = (gt_mask <= 0.5) & v_bool
    has_var = (pos_bool.any(dim=-1) & neg_bool.any(dim=-1)).to(torch.float32)
    adv_all = (((rewards_all - r_mean) / (r_std + 1e-4)) * v_mask).detach()

    expected_loss = -(p * adv_all).sum(dim=-1)
    # Listwise softmax CE over all valid positive GT-containing tiles.
    pos_prob = (p * gt_mask).sum(dim=-1).clamp_min(1e-6)
    listwise_nll = -torch.log(pos_prob)

    # Explicit pairwise margin loss: push every valid pos tile logit >= valid neg tile logit + margin.
    pair_mask = (pos_bool.unsqueeze(2) & neg_bool.unsqueeze(1)).to(torch.float32)  # [B, T, T]
    diff = logits.unsqueeze(2) - logits.unsqueeze(1)  # [B, T, T]
    pair_hinge = F.relu(float(margin) - diff) * pair_mask
    pair_loss = pair_hinge.sum(dim=(1, 2)) / pair_mask.sum(dim=(1, 2)).clamp_min(1.0)

    per_loss = 0.25 * expected_loss + 0.45 * listwise_nll + 0.30 * pair_loss
    denom = has_var.sum().clamp_min(1.0)
    loss = (per_loss * has_var).sum() / denom

    with torch.no_grad():
        top1_tile = masked_logits.argmax(dim=-1, keepdim=True)
        top1_hit = gt_mask.gather(dim=-1, index=top1_tile).squeeze(-1)
        top1_acc = (top1_hit * has_var).sum() / denom
    return loss, {
        "tile_rl_loss": loss.detach(),
        "tile_listwise_nll": ((listwise_nll * has_var).sum() / denom).detach(),
        "tile_pair_margin": ((pair_loss * has_var).sum() / denom).detach(),
        "tile_top1_acc": top1_acc.detach(),
        "tile_active_frac": has_var.mean().detach(),
    }


def compute_grpo_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor | None,
    rewards: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    beta_kl: float = 0.02,
    policy_logits: torch.Tensor | None = None,
    policy_tau: float = 1.0,
    use_aepo: bool = False,
    aepo_target_entropy_frac: float = 0.20,
    aepo_entropy_coef: float = 0.02,
    aepo_max_entropy_coef: float = 0.08,
    aepo_neg_adv_boost: float = 0.25,
    use_aepo_adv_norm: bool = False,
    aepo_eps_pos: float = 0.20,
    aepo_eps_neg: float = 0.30,
    aepo_dynamic_kl: bool = False,
    aepo_target_kl: float = 0.04,
    aepo_kl_min_beta: float = 0.005,
    aepo_kl_max_beta: float = 0.25,
    aepo_kl_lr: float = 0.5,
    aepo_kl_deadband: float = 0.25,
    aepo_zero_var_tol: float = 1e-6,
    aepo_config: AEPOConfig | None = None,
    aepo_kl_controller: DynamicKLController | None = None,
    skip_kl: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute clipped GRPO surrogate + optional frozen-ref k3 KL + InfiGUI-G1 AEPO entropy control.

    When beta_kl == 0.0, ref_log_probs may be None and KL computation is completely skipped.
    When use_aepo=True and policy_logits is provided, applies Adaptive Entropy Policy Optimization
    (arXiv:2508.05731): adaptive entropy bonus when normalized entropy drops below target, plus
    asymmetric negative-advantage exploration boost on overconfident wrong patches.
    """
    new_lp = new_log_probs.float()
    old_lp = old_log_probs.detach().float()
    rew = rewards.detach().float()
    if not torch.isfinite(new_lp).all():
        raise ValueError("compute_grpo_loss received non-finite new_log_probs")
    if not torch.isfinite(old_lp).all():
        raise ValueError("compute_grpo_loss received non-finite old_log_probs")

    rew_finite_row = torch.isfinite(rew).all(dim=-1)  # [B]
    rew_safe = torch.where(torch.isfinite(rew), rew, torch.zeros_like(rew))

    # F13 + F19 fix: compute policy entropy ONCE when either legacy use_aepo or
    # standalone use_aepo_adv_norm is enabled (eliminates redundant log_softmax calls
    # and allows use_aepo_adv_norm to apply entropy-weighted boost/clipping standalone).
    _pol_ent_per: torch.Tensor | None = None
    _pol_ent_norm: torch.Tensor | None = None
    if (use_aepo or use_aepo_adv_norm) and policy_logits is not None:
        _t_pol = max(float(policy_tau), 1e-4)
        _log_p = F.log_softmax(policy_logits.float() / _t_pol, dim=-1)
        _p_pol = _log_p.exp()
        _pol_ent_per = -(_p_pol * _log_p).sum(dim=-1)  # [B]
        _max_ent = math.log(max(int(policy_logits.shape[-1]), 2))
        _pol_ent_norm = (_pol_ent_per / _max_ent).clamp(0.0, 1.0)  # [B]

    # --- v12_18 AEPO advantage normalizer (cat5, 2026-12-23) ---
    _aepo_adv_info: dict[str, torch.Tensor] | None = None
    _aepo_cfg: AEPOConfig | None = None
    if use_aepo_adv_norm:
        # Build config from individual fields if not provided.
        _aepo_cfg = aepo_config or AEPOConfig(
            clip_eps_pos=float(aepo_eps_pos),
            clip_eps_neg=float(aepo_eps_neg),
            zero_var_tol=float(aepo_zero_var_tol),
            target_kl=float(aepo_target_kl),
            init_beta_kl=float(beta_kl),
            min_beta_kl=float(aepo_kl_min_beta),
            max_beta_kl=float(aepo_kl_max_beta),
            kl_lr=float(aepo_kl_lr),
            kl_deadband=float(aepo_kl_deadband),
            neg_adv_boost=float(aepo_neg_adv_boost),
            target_entropy_frac=float(aepo_target_entropy_frac),
            entropy_coef=float(aepo_entropy_coef),
            max_entropy_coef=float(aepo_max_entropy_coef),
        )
        valid_bool = (valid_mask.float() > 0.0) & rew_finite_row if valid_mask is not None else rew_finite_row
        # P1-2b fix: pass valid_bool (including rew_finite_row) so NaN-corrupted rollout rows stay inactive!
        adv, _aepo_adv_info = aepo_normalize_advantages(
            rew_safe,
            valid_mask=valid_bool.to(torch.float32),
            adv_eps=_aepo_cfg.adv_eps,
            zero_var_tol=_aepo_cfg.zero_var_tol,
            entropy_norm=_pol_ent_norm,
            neg_adv_boost=_aepo_cfg.neg_adv_boost,
            sanitize=_aepo_cfg.sanitize_rewards,
        )
        active_g = _aepo_adv_info["active_mask"]  # [B] float
        r_mean = _aepo_adv_info["group_mean"].unsqueeze(-1)  # [B, 1]
        r_std = _aepo_adv_info["group_std"].unsqueeze(-1)    # [B, 1]
    else:
        # Legacy path (bit-identical to pre-patch behavior).
        r_mean = rew_safe.mean(dim=-1, keepdim=True)
        r_std = rew_safe.std(dim=-1, unbiased=False, keepdim=True)
        non_zero_var = ((r_std.squeeze(-1) > 0.0) & rew_finite_row).to(torch.float32)  # [B]
        if valid_mask is not None:
            valid_bool = (valid_mask.float() > 0.0) & rew_finite_row
            active_g = non_zero_var * valid_bool.to(torch.float32)
        else:
            valid_bool = rew_finite_row
            active_g = non_zero_var
        adv = ((rew_safe - r_mean) / (r_std + 1e-4)).detach()  # [B, G]

    aepo_ent_loss = new_lp.new_zeros(())
    ent_norm_mean = new_lp.new_zeros(())
    # P1-2b (F13 complete): enable entropy bonus when use_aepo OR standalone use_aepo_adv_norm is active.
    if (use_aepo or use_aepo_adv_norm) and _pol_ent_per is not None and _pol_ent_norm is not None:
        ent_per = _pol_ent_per
        ent_norm = _pol_ent_norm
        if valid_mask is not None:
            v_ent = (valid_mask.float() > 0.0).to(torch.float32)
        else:
            v_ent = torch.ones_like(active_g)
        v_denom = v_ent.sum().clamp_min(1.0)
        ent_norm_mean = ((ent_norm * v_ent).sum() / v_denom).detach()
        tgt_h = max(float(aepo_target_entropy_frac), 1e-4)
        deficit = F.relu(tgt_h - ent_norm.detach()) / tgt_h
        eff_coef = (float(aepo_entropy_coef) * (1.0 + 2.0 * deficit)).clamp(0.0, float(aepo_max_entropy_coef))
        aepo_ent_loss = (-(eff_coef * ent_per) * v_ent).sum() / v_denom
        # FIX 1 (cat5, 2026-12-23): when use_aepo_adv_norm=True, the neg-adv
        # boost was already applied by aepo_normalize_advantages in Section D.
        # Skip the legacy adv modification to avoid double-applying the boost.
        # The entropy bonus loss above is still computed normally.
        if float(aepo_neg_adv_boost) > 0.0 and not use_aepo_adv_norm:
            neg_scale = 1.0 + float(aepo_neg_adv_boost) * (1.0 - ent_norm.detach()).unsqueeze(-1)
            adv = torch.where(adv < 0.0, adv * neg_scale, adv)

    # --- v12_18 asymmetric clip surrogate (cat5, 2026-12-23) ---
    if use_aepo_adv_norm and _aepo_cfg is not None:
        # Entropy-widened eps_neg on low-entropy rows (F13 fix: works standalone without legacy use_aepo).
        if _aepo_cfg.entropy_weighted_clip and _pol_ent_norm is not None:
            _eps_neg = (
                float(_aepo_cfg.clip_eps_neg)
                * (1.0 + float(_aepo_cfg.neg_adv_boost) * (1.0 - _pol_ent_norm.detach()))
            ).unsqueeze(-1)  # [B, 1]
        else:
            _eps_neg = float(_aepo_cfg.clip_eps_neg)
        pg_loss, _aepo_clip_info = asymmetric_clip_surrogate(
            new_lp,
            old_lp,
            adv,
            eps_pos=float(_aepo_cfg.clip_eps_pos),
            eps_neg=_eps_neg,
            ratio_clamp=_aepo_cfg.ratio_clamp,
            row_mask=active_g,
        )
        clip_frac = _aepo_clip_info["clip_frac"]
    else:
        # Legacy symmetric clip path (bit-identical to pre-patch behavior).
        log_ratio_raw = new_lp - old_lp
        log_ratio = log_ratio_raw + (log_ratio_raw.clamp(-10.0, 10.0) - log_ratio_raw).detach()
        ratio = torch.exp(log_ratio)
        surr1 = ratio * adv
        surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
        pg_loss_per = -torch.minimum(surr1, surr2)
        clipped_per = ((ratio - 1.0).abs() > float(clip_eps)).to(torch.float32)

        pg_denom = active_g.sum().clamp_min(1.0)
        active_b = active_g > 0.0
        pg_loss = torch.where(active_b, pg_loss_per.mean(dim=-1), torch.zeros_like(active_g)).sum() / pg_denom
        clip_frac = torch.where(active_b, clipped_per.mean(dim=-1), torch.zeros_like(active_g)).sum() / pg_denom

    # --- v12_18 dynamic KL controller: effective beta (cat5, 2026-12-23) ---
    # FIX 2: compute the effective beta BEFORE the KL block so the KL
    # computation gate below uses the controller's beta, not the raw
    # beta_kl parameter. This ensures KL is computed whenever the
    # controller wants a non-zero beta, even if beta_kl=0 was passed.
    # P0-4 fix: honor explicit skip_kl=True (e.g. OfflineRefLogitTable miss) BEFORE consulting
    # aepo_kl_controller.beta so uncached stage2/zoom batches never crash with ValueError!
    _effective_beta_kl = 0.0 if skip_kl else float(beta_kl)
    if aepo_dynamic_kl and not skip_kl:
        # F2 (cat2): fail closed instead of silently falling back to the fixed beta — a dynamic-KL
        # run without a controller would otherwise train with no adaptation and no warning.
        if aepo_kl_controller is None:
            raise ValueError(
                "aepo_dynamic_kl=True but no KL controller was provided; call "
                "_v12_18_init_kl_controller(gcfg) once at training start"
            )
        _effective_beta_kl = aepo_kl_controller.beta

    # FIX 2 (cat5, 2026-12-23): gate on _effective_beta_kl (computed above),
    # not the raw beta_kl parameter. When the dynamic KL controller is active,
    # _effective_beta_kl comes from the controller and may be non-zero even
    # when beta_kl=0 was passed.
    if _effective_beta_kl == 0.0:
        kl_loss = new_lp.new_zeros(())
        total = pg_loss + aepo_ent_loss
    else:
        if ref_log_probs is None:
            raise ValueError("ref_log_probs must be provided when beta_kl > 0.0")
        ref_lp = ref_log_probs.detach().float()
        if not torch.isfinite(ref_lp).all():
            raise ValueError("compute_grpo_loss received non-finite ref_log_probs")
        # Non-negative Schulman k3 KL estimator: KL(pi || pi_ref) >= 0, zero grad on ref_lp.
        # Straight-through clamp bounds value while preserving corrective pull-back gradient beyond 10 nats.
        log_diff_raw = ref_lp - new_lp
        log_diff = log_diff_raw + (log_diff_raw.clamp(-10.0, 10.0) - log_diff_raw).detach()
        kl_per = torch.exp(log_diff) - log_diff - 1.0
        # Keep KL active on valid samples even when reward variance is 0, PG only on active_g.
        valid_f = valid_bool.to(torch.float32)
        kl_denom = valid_f.sum().clamp_min(1.0)
        kl_loss = torch.where(valid_bool, kl_per.mean(dim=-1), torch.zeros_like(valid_f)).sum() / kl_denom
        total = pg_loss + _effective_beta_kl * kl_loss + aepo_ent_loss

    parts = {
        "grpo_total": total.detach(),
        "grpo_pg": pg_loss.detach(),
        "grpo_kl": kl_loss.detach(),
        "grpo_aepo_ent": aepo_ent_loss.detach(),
        "grpo_entropy_norm": ent_norm_mean,
        "grpo_clip_frac": clip_frac.detach(),
        "grpo_mean_reward": rew_safe.mean().detach(),
        "grpo_active_frac": active_g.mean().detach(),
    }
    # Follow-up (cat2): expose the effective KL beta for progress-log visibility when the dynamic
    # controller is active. Added ONLY in that case so the flags-off parts dict is unchanged
    # (bit-identical off-path preserved).
    if aepo_dynamic_kl and aepo_kl_controller is not None:
        parts["grpo_kl_beta"] = new_lp.new_tensor(float(aepo_kl_controller.beta))
    if skip_kl:
        parts["grpo_kl_skipped"] = new_lp.new_tensor(1.0)
    return total, parts


def compute_chained_rollout_rewards(
    gt_bbox_norm1000: Sequence[float],
    stage1_tile_box_px: Sequence[int] | None,
    stage1_xy_orig_norm1000: Sequence[float],
    stage2_xy_orig_norm1000: Sequence[float],
    stage3_xy_orig_norm1000: Sequence[float],
    orig_w: int,
    orig_h: int,
    r_scale_px: float = 25.0,
) -> dict[str, float]:
    """End-to-end credit assignment for chained 2x2 -> mid-2x -> fine-1:1 rollouts."""
    gx0, gy0, gx1, gy1 = [float(v) for v in gt_bbox_norm1000]
    ow, oh = float(max(orig_w, 1)), float(max(orig_h, 1))
    s3x, s3y = float(stage3_xy_orig_norm1000[0]), float(stage3_xy_orig_norm1000[1])
    e2e_hit = 1.0 if (gx0 <= s3x <= gx1 and gy0 <= s3y <= gy1) else 0.0
    nx = min(max(s3x, gx0), gx1)
    ny = min(max(s3y, gy0), gy1)
    d_px = math.sqrt(((s3x - nx) * ow / 1000.0) ** 2 + ((s3y - ny) * oh / 1000.0) ** 2)
    e2e_dist = 0.25 * math.exp(-d_px / max(float(r_scale_px), 1e-3))

    tile_hit = 1.0
    if stage1_tile_box_px is not None:
        tx0, ty0, tx1, ty1 = [float(v) for v in stage1_tile_box_px]
        bx0, by0 = gx0 / 1000.0 * ow, gy0 / 1000.0 * oh
        bx1, by1 = gx1 / 1000.0 * ow, gy1 / 1000.0 * oh
        tile_hit = 1.0 if (bx1 > tx0 and bx0 < tx1 and by1 > ty0 and by0 < ty1) else -1.0

    e2e_reward = e2e_hit + e2e_dist
    return {
        "e2e_hit": e2e_hit,
        "e2e_dist_px": d_px,
        "e2e_reward": e2e_reward,
        "tile_reward": tile_hit,
        "stage1_reward": 0.5 * e2e_reward + (0.25 if tile_hit > 0 else -0.25),
        "stage2_reward": 0.75 * e2e_reward,
        "stage3_reward": e2e_reward,
    }


def compute_chained_rollout_rewards_tensor(
    gt_bbox_norm1000: torch.Tensor,
    stage1_xy_orig_norm1000: torch.Tensor,
    stage3_xy_orig_norm1000: torch.Tensor,
    orig_wh: torch.Tensor | None = None,
    stage1_tile_boxes_px: torch.Tensor | None = None,
    stage2_xy_orig_norm1000: torch.Tensor | None = None,
    r_scale_px: float = 25.0,
) -> dict[str, torch.Tensor]:
    """Fully vectorized on-device end-to-end credit assignment (zero host sync / Python loops).

    Shapes:
      - gt_bbox_norm1000:        [B, 4]
      - stage1_xy_orig_norm1000: [B, G, 2]
      - stage3_xy_orig_norm1000: [B, G, 2] or [B, 2]
      - orig_wh:                 [B, 2] or None
      - stage1_tile_boxes_px:    [B, 4] or None (invalid/absent rows have x1 <= x0 or y1 <= y0)
    """
    bx = gt_bbox_norm1000.float()
    b_sz, g_sz = stage1_xy_orig_norm1000.shape[0], stage1_xy_orig_norm1000.shape[1]
    x0 = bx[:, 0:1]
    y0 = bx[:, 1:2]
    x1 = bx[:, 2:3]
    y1 = bx[:, 3:4]

    if orig_wh is not None:
        ow = orig_wh[:, 0:1].float().clamp_min(1.0)
        oh = orig_wh[:, 1:2].float().clamp_min(1.0)
    else:
        ow = torch.full((b_sz, 1), float(MID_ZOOM_MAX_W), device=bx.device, dtype=torch.float32)
        oh = torch.full((b_sz, 1), float(MID_ZOOM_MAX_H), device=bx.device, dtype=torch.float32)

    s3 = stage3_xy_orig_norm1000.float()
    if s3.ndim == 2:
        s3 = s3.unsqueeze(1).expand(b_sz, g_sz, 2)
    s3x = s3[..., 0]
    s3y = s3[..., 1]

    e2e_hit = ((s3x >= x0) & (s3x <= x1) & (s3y >= y0) & (s3y <= y1)).to(torch.float32)
    nx = torch.minimum(torch.maximum(s3x, x0), x1)
    ny = torch.minimum(torch.maximum(s3y, y0), y1)
    d_px = torch.sqrt(((s3x - nx) * (ow / 1000.0)) ** 2 + ((s3y - ny) * (oh / 1000.0)) ** 2 + 1e-8) * (1.0 - e2e_hit)
    e2e_dist = 0.25 * torch.exp(-d_px / max(float(r_scale_px), 1e-3))
    e2e_reward = e2e_hit + e2e_dist

    if stage1_tile_boxes_px is not None:
        tb = stage1_tile_boxes_px.to(device=bx.device, dtype=torch.float32)
        bx0 = x0 / 1000.0 * ow
        by0 = y0 / 1000.0 * oh
        bx1 = x1 / 1000.0 * ow
        by1 = y1 / 1000.0 * oh
        has_tb = (tb[:, 2:3] > tb[:, 0:1]) & (tb[:, 3:4] > tb[:, 1:2])
        overlaps = (bx1 > tb[:, 0:1]) & (bx0 < tb[:, 2:3]) & (by1 > tb[:, 1:2]) & (by0 < tb[:, 3:4])
        tile_hit = torch.where(has_tb, torch.where(overlaps, torch.ones_like(e2e_hit), -torch.ones_like(e2e_hit)), torch.zeros_like(e2e_hit))
        tile_bonus = torch.where(has_tb, torch.where(overlaps, e2e_hit.new_full((), 0.25), e2e_hit.new_full((), -0.25)), torch.zeros_like(e2e_hit))
    else:
        tile_hit = torch.zeros_like(e2e_hit)
        tile_bonus = torch.zeros_like(e2e_hit)

    return {
        "e2e_hit": e2e_hit,
        "e2e_dist_px": d_px,
        "e2e_reward": e2e_reward,
        "tile_reward": tile_hit,
        "stage1_reward": 0.5 * e2e_reward + tile_bonus,
        "stage2_reward": 0.75 * e2e_reward,
        "stage3_reward": e2e_reward,
    }


def _compute_sft_focal_ce_anchor(
    pointer_logits: torch.Tensor,
    target_heatmap: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Lightweight single-pass focal cross-entropy anchor on pointer logits (no extra fwd pass)."""
    log_p = F.log_softmax(pointer_logits.float(), dim=-1)
    p = log_p.exp().clamp(min=1e-6, max=1.0)
    tgt = target_heatmap.float().clamp_min(0.0)
    tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    focal = (1.0 - p).pow(float(gamma))
    per_row = -(tgt * focal * log_p).sum(dim=-1)
    if valid_mask is not None:
        w = valid_mask.float().clamp_min(0.0)
        return (per_row * w).sum() / w.sum().clamp_min(1.0)
    return per_row.mean()


def run_stage_a_grpo_step(
    pred: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    ref_pointer_logits: torch.Tensor | None,
    ref_subpatch_xy: torch.Tensor | None,
    grid_h: int,
    grid_w: int,
    stage: str = "stage2",
    cfg: StageAGrpoConfig | None = None,
    generator: torch.Generator | None = None,
    simcc_head: nn.Module | None = None,
    simcc_logits: tuple[torch.Tensor, torch.Tensor] | None = None,
    present_logits_4: torch.Tensor | None = None,
    tile_contains_gt_4: torch.Tensor | None = None,
    tile_present_logits: torch.Tensor | None = None,
    tile_contains_gt: torch.Tensor | None = None,
    tile_valid_mask: torch.Tensor | None = None,
    chained_tile_boxes_px: torch.Tensor | Sequence[Sequence[int] | None] | None = None,
    chained_s2_xy_norm1000: torch.Tensor | None = None,
    chained_s3_xy_norm1000: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    pre_sampled_m: torch.Tensor | None = None,
    pre_sampled_u: torch.Tensor | None = None,
    pre_coords_norm1000: torch.Tensor | None = None,
    rollout_out: dict[str, torch.Tensor] | None = None,
    skip_kl: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute one static-shape single-pass RLVR v2 GRPO loss step against frozen ref outputs.

    Wires LIVE (zero dead code, zero per-step device sync):
      - Continuous dense distance shaping in Stage-1 (`+ 0.35 * exp(-d_px / (0.15 * max(W, H)))`)
      - `compute_chained_rollout_rewards` for chained tile->mid->fine rollouts (`chained_batch_frac`)
      - `compute_tile_routing_loss` for grouped sibling-tile batches (`tile_loss_weight`)
      - Lightweight focal-CE SFT anchor (`sft_anchor_weight`)
      - Anchored SimCC aux KL loss and `present_bce`
      - Optional `beta_kl == 0.0` (skips ref log-prob computation completely)
      - Optional multi-step clipped PPO reuse via `old_log_probs` / `pre_sampled_*` / `rollout_out`
    """
    gcfg = cfg or StageAGrpoConfig()
    ptr_logits = pred["pointer_logits"]
    sub_xy = pred["subpatch_xy"]

    if pre_sampled_m is not None and pre_sampled_u is not None and pre_coords_norm1000 is not None:
        sampled = {
            "sampled_m": pre_sampled_m,
            "sampled_u": pre_sampled_u,
            "coords_norm1000": pre_coords_norm1000,
        }
    else:
        sampled = sample_grpo_actions(
            pointer_logits=ptr_logits.detach(),
            subpatch_xy=sub_xy.detach(),
            grid_h=grid_h,
            grid_w=grid_w,
            group_size=gcfg.group_size,
            tau=gcfg.tau,
            sub_sigma=gcfg.sub_sigma,
            generator=generator,
            compute_log_probs=False,
        )
    new_lp = compute_grpo_log_probs(
        ptr_logits,
        sub_xy,
        sampled["sampled_m"],
        sampled["sampled_u"],
        tau=gcfg.tau,
        sub_sigma=gcfg.sub_sigma,
        sub_lp_weight=gcfg.sub_lp_weight,
    )
    old_lp = old_log_probs.detach() if old_log_probs is not None else new_lp.detach()
    if rollout_out is not None:
        rollout_out["sampled_m"] = sampled["sampled_m"].detach()
        rollout_out["sampled_u"] = sampled["sampled_u"].detach()
        rollout_out["coords_norm1000"] = sampled["coords_norm1000"].detach()
        rollout_out["old_log_probs"] = old_lp.detach()
    # F2 (cat2): gate ref-log-prob computation on the controller-aware effective beta so the
    # ref log-probs exist whenever the dynamic controller wants a non-zero beta (was: raw
    # gcfg.beta_kl only, which mismatched the callee's controller-based gate and crashed).
    _eff_beta_raw = _v12_18_effective_beta_kl(gcfg)
    eff_beta_kl = 0.0 if (skip_kl or _eff_beta_raw == 0.0) else _eff_beta_raw
    with torch.no_grad():
        if eff_beta_kl == 0.0:
            ref_lp: torch.Tensor | None = None
        else:
            if ref_pointer_logits is None or ref_subpatch_xy is None:
                raise ValueError("ref_pointer_logits and ref_subpatch_xy are required when beta_kl > 0.0")
            ref_lp = compute_grpo_log_probs(
                ref_pointer_logits,
                ref_subpatch_xy,
                sampled["sampled_m"],
                sampled["sampled_u"],
                tau=gcfg.tau,
                sub_sigma=gcfg.sub_sigma,
                sub_lp_weight=gcfg.sub_lp_weight,
            )
        rew_out = compute_grpo_rewards(
            coords_norm1000=sampled["coords_norm1000"],
            target_bbox_norm1000=batch["target_bbox_norm1000"],
            stage=stage,
            orig_wh=batch.get("orig_wh"),
            r_scale_px=gcfg.r_scale_px,
            stage1_dense_weight=gcfg.stage1_dense_weight,
            stage1_dense_scale_frac=gcfg.stage1_dense_scale_frac,
            use_gui_g2_reward=gcfg.use_gui_g2_reward,
            gui_g2_alpha=gcfg.gui_g2_alpha,
            gui_g2_hit_bonus=gcfg.gui_g2_hit_bonus,
            gui_g2_min_sigma_norm_s1=gcfg.gui_g2_min_sigma_norm_s1,
            gui_g2_min_sigma_norm_s2=gcfg.gui_g2_min_sigma_norm_s2,
            use_tiny_iou_shaper=gcfg.use_tiny_iou_shaper,
            tiny_iou_gate_to_tiny=gcfg.tiny_iou_gate_to_tiny,
            tiny_iou_config=gcfg.tiny_iou_config,
        )
        eff_rewards = rew_out["reward"]
        chained_frac_t = torch.zeros((), device=ptr_logits.device, dtype=torch.float32)
        # v12 P0-6 (F7 fix): never mix legacy-scale chained rewards 50/50 into shaper-scale rewards.
        eff_chained_frac = 0.0 if gcfg.use_tiny_iou_shaper else float(gcfg.chained_batch_frac)
        if eff_chained_frac > 0.0:
            # Fully vectorized on-device per-rollout [B, G, 2] chained reward (ZERO host syncs!).
            b_sz = int(eff_rewards.shape[0])
            n_chain = int(round(float(b_sz) * min(1.0, eff_chained_frac))) if b_sz > 0 else 0
            if n_chain > 0:
                tb_tensor: torch.Tensor | None = None
                if isinstance(chained_tile_boxes_px, torch.Tensor):
                    tb_tensor = chained_tile_boxes_px.to(device=eff_rewards.device, dtype=torch.float32)
                elif chained_tile_boxes_px is not None:
                    tb_rows = [
                        [float(v) for v in tb] if (tb is not None and len(tb) == 4) else [0.0, 0.0, 0.0, 0.0]
                        for tb in chained_tile_boxes_px
                    ]
                    if len(tb_rows) < b_sz:
                        tb_rows.extend([[0.0, 0.0, 0.0, 0.0]] * (b_sz - len(tb_rows)))
                    tb_tensor = torch.tensor(tb_rows[:b_sz], device=eff_rewards.device, dtype=torch.float32)
                elif "tile_boxes_px" in batch and isinstance(batch["tile_boxes_px"], torch.Tensor):
                    tb_tensor = batch["tile_boxes_px"].to(device=eff_rewards.device, dtype=torch.float32)
                # Use explicit chained_s3_xy_norm1000 when supplied; otherwise use per-rollout
                # sampled [B, G, 2] coordinates so every rollout receives distinct e2e credit
                # (never broadcast a single [B, 2] argmax that cancels inside group norm!).
                s3_per_rollout = (
                    chained_s3_xy_norm1000.to(device=eff_rewards.device, dtype=torch.float32)
                    if chained_s3_xy_norm1000 is not None
                    else sampled["coords_norm1000"]
                )
                cr = compute_chained_rollout_rewards_tensor(
                    gt_bbox_norm1000=batch["target_bbox_norm1000"],
                    stage1_xy_orig_norm1000=sampled["coords_norm1000"],
                    stage2_xy_orig_norm1000=chained_s2_xy_norm1000,
                    stage3_xy_orig_norm1000=s3_per_rollout,
                    orig_wh=batch.get("orig_wh"),
                    stage1_tile_boxes_px=tb_tensor,
                    r_scale_px=gcfg.r_scale_px,
                )
                key = "stage1_reward" if is_stage1_preset(stage) else ("stage2_reward" if stage == "stage2" else "stage3_reward")
                chain_mask = (torch.arange(b_sz, device=eff_rewards.device) < n_chain).unsqueeze(1).to(eff_rewards.dtype)
                eff_rewards = eff_rewards * (1.0 - 0.5 * chain_mask) + cr[key].to(eff_rewards.dtype) * (0.5 * chain_mask)
                chained_frac_t = chain_mask.mean().to(torch.float32)

    valid_mask = batch.get("sample_weight")
    if "present_target" in batch:
        pres = (batch["present_target"].float() > 0.5).to(torch.float32)
        valid_mask = pres if valid_mask is None else (valid_mask.float() * pres)
    if "is_point_only" in batch:
        is_bbox = (~batch["is_point_only"].to(dtype=torch.bool)).to(torch.float32)
        valid_mask = is_bbox if valid_mask is None else (valid_mask.float() * is_bbox)

    loss, parts = compute_grpo_loss(
        new_log_probs=new_lp,
        old_log_probs=old_lp,
        ref_log_probs=ref_lp,
        rewards=eff_rewards,
        valid_mask=valid_mask,
        clip_eps=gcfg.clip_eps,
        beta_kl=eff_beta_kl,
        policy_logits=ptr_logits,
        policy_tau=gcfg.tau,
        use_aepo=gcfg.use_aepo,
        aepo_target_entropy_frac=gcfg.aepo_target_entropy_frac,
        aepo_entropy_coef=gcfg.aepo_entropy_coef,
        aepo_max_entropy_coef=gcfg.aepo_max_entropy_coef,
        aepo_neg_adv_boost=gcfg.aepo_neg_adv_boost,
        use_aepo_adv_norm=gcfg.use_aepo_adv_norm,
        aepo_eps_pos=gcfg.aepo_eps_pos,
        aepo_eps_neg=gcfg.aepo_eps_neg,
        aepo_dynamic_kl=gcfg.aepo_dynamic_kl,
        aepo_target_kl=gcfg.aepo_target_kl,
        aepo_kl_min_beta=gcfg.aepo_kl_min_beta,
        aepo_kl_max_beta=gcfg.aepo_kl_max_beta,
        aepo_kl_lr=gcfg.aepo_kl_lr,
        aepo_kl_deadband=gcfg.aepo_kl_deadband,
        aepo_zero_var_tol=gcfg.aepo_zero_var_tol,
        aepo_config=gcfg.aepo_config,
        aepo_kl_controller=_v12_18_kl_controller,
        skip_kl=skip_kl,
    )
    total = loss
    parts["grpo_chained_frac"] = chained_frac_t

    # Present-head BCE on ALL active queries (positive AND hard-negative crops).
    if "present_logit" in pred and "present_target" in batch and float(gcfg.present_bce_weight) > 0.0:
        p_logit = pred["present_logit"].float()
        p_tgt = batch["present_target"].float()
        per_bce = F.binary_cross_entropy_with_logits(p_logit, p_tgt, reduction="none")
        if "sample_weight" in batch:
            w_pres = (batch["sample_weight"].float() > 0.0).to(torch.float32)
        else:
            w_pres = torch.ones_like(per_bce)
        l_pres = (per_bce * w_pres).sum() / w_pres.sum().clamp_min(1.0)
        total = total + float(gcfg.present_bce_weight) * l_pres
        parts["grpo_present_bce"] = l_pres.detach()

    # Optional grouped sibling-tile listwise/pairwise margin routing loss.
    t_gt = tile_contains_gt if tile_contains_gt is not None else (
        tile_contains_gt_4 if tile_contains_gt_4 is not None else batch.get("tile_contains_gt", batch.get("tile_contains_gt_4"))
    )
    t_valid = tile_valid_mask if tile_valid_mask is not None else batch.get("tile_valid_mask")
    if t_gt is not None and float(gcfg.tile_loss_weight) > 0.0:
        t_logits = tile_present_logits if tile_present_logits is not None else present_logits_4
        if t_logits is None and "present_logit" in pred and pred["present_logit"].numel() == t_gt.numel():
            t_logits = pred["present_logit"].reshape(t_gt.shape)
        if t_logits is not None:
            l_tile, tile_parts = compute_tile_routing_loss(
                t_logits, t_gt, tau=gcfg.tau, margin=gcfg.tile_margin, generator=generator, tile_valid_mask=t_valid
            )
            total = total + float(gcfg.tile_loss_weight) * l_tile
            parts.update(tile_parts)

    # Lightweight SFT focal-CE anchor on positive bbox rows (prevents reward hacking / drift).
    if "gaussian_heatmap" in batch and float(gcfg.sft_anchor_weight) > 0.0:
        l_anchor = _compute_sft_focal_ce_anchor(ptr_logits, batch["gaussian_heatmap"], valid_mask=valid_mask, gamma=2.0)
        total = total + float(gcfg.sft_anchor_weight) * l_anchor
        parts["grpo_sft_anchor"] = l_anchor.detach()

    # Stage A v11 InnerZoom deep supervision aux CE at L14 & L18 during GRPO
    iz_mid_logits = pred.get("innerzoom_mid_logits")
    if isinstance(iz_mid_logits, dict) and iz_mid_logits and "pointer_idx" in batch and float(gcfg.innerzoom_aux_weight) > 0.0:
        ptr_idx_t = batch["pointer_idx"].long()
        w_iz = valid_mask.float() if valid_mask is not None else torch.ones_like(ptr_idx_t, dtype=torch.float32)
        iz_denom = w_iz.sum().clamp_min(1.0)
        iz_terms = [
            (F.cross_entropy(iz_mid_logits[l_idx].float(), ptr_idx_t, reduction="none") * w_iz).sum() / iz_denom
            for l_idx in (14, 18)
            if l_idx in iz_mid_logits
        ]
        if iz_terms:
            l_iz = sum(iz_terms) / float(len(iz_terms))
            total = total + float(gcfg.innerzoom_aux_weight) * l_iz
            parts["grpo_innerzoom_aux_ce"] = l_iz.detach()

    # Optional Stage A v11 Teacher Soft-Heatmap KD anchor during GRPO
    teacher_hm = batch.get("teacher_heatmap")
    if teacher_hm is not None and float(gcfg.teacher_kd_lambda) > 0.0:
        tau = max(1e-3, float(gcfg.teacher_kd_temp))
        t_f = teacher_hm.to(device=ptr_logits.device, dtype=torch.float32).clamp_min(0.0)
        t_sum = t_f.sum(dim=-1, keepdim=True)
        has_t = (t_sum.squeeze(-1) > 1e-6).to(torch.float32)
        t_norm = t_f / t_sum.clamp_min(1e-8)
        w_kd = (valid_mask.float() * has_t) if valid_mask is not None else has_t
        kd_denom = w_kd.sum().clamp_min(1.0)
        log_p_tau = F.log_softmax(ptr_logits.float() / tau, dim=-1)
        # P1-2a + R2-P1-4 fix: -inf-mask zero-support teacher entries BEFORE /tau softmax
        # (matching optim_and_losses.py:421) so zero-support patches get exact 0.0 mass!
        t_pos = t_norm > 0.0
        has_any_pos = t_pos.any(dim=-1, keepdim=True)
        t_log = torch.where(
            t_pos,
            torch.log(t_norm.clamp_min(1e-8)),
            torch.full_like(t_norm, float("-inf")),
        )
        t_log_safe = torch.where(has_any_pos, t_log, torch.zeros_like(t_log))
        t_tau = torch.where(t_pos, F.softmax(t_log_safe / tau, dim=-1), torch.zeros_like(t_norm))
        per_kd = F.kl_div(log_p_tau, t_tau, reduction="none").sum(dim=-1) * (tau * tau)
        l_kd = (per_kd * w_kd).sum() / kd_denom
        total = total + float(gcfg.teacher_kd_lambda) * l_kd
        parts["grpo_teacher_kd_kl"] = l_kd.detach()

    # Optional anchored SimCC auxiliary KL loss on positive bbox rows (keeps simcc_head gradients active).
    if (
        simcc_head is not None
        and simcc_logits is not None
        and "target_point_norm1000" in batch
        and float(gcfg.simcc_aux_weight) > 0.0
    ):
        l_simcc, simcc_parts = simcc_head.compute_loss(
            simcc_logits[0],
            simcc_logits[1],
            batch["target_point_norm1000"],
            sample_weight=valid_mask,
        )
        total = total + float(gcfg.simcc_aux_weight) * l_simcc
        parts["grpo_simcc_aux"] = l_simcc.detach()
        parts["grpo_simcc_kl_x"] = simcc_parts["simcc_kl_x"].detach()
        parts["grpo_simcc_kl_y"] = simcc_parts["simcc_kl_y"].detach()

    parts["grpo_total"] = total.detach()
    parts["grpo_mean_hit"] = rew_out["r_hit"].mean().detach()
    return total, parts


def run_stage_a_grpo_training(
    model_forward_fn: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]],
    ref_forward_fn: Callable[[dict[str, torch.Tensor]], tuple[torch.Tensor, torch.Tensor]] | None,
    optimizer: torch.optim.Optimizer,
    batch_iter_fn: Callable[[int], tuple[str, dict[str, torch.Tensor]]],
    trainable_params: Sequence[nn.Parameter],
    grid_hw_by_stage: dict[str, tuple[int, int]],
    cfg: StageAGrpoConfig | None = None,
    device_type: str = "cpu",
    measured_mfu: float | None = None,
) -> dict[str, Any]:
    """Minimal static-shape GRPO trainer loop honoring STRICT_MFU_FLOOR=0.25 on accelerators."""
    gcfg = cfg or StageAGrpoConfig()
    gate = enforce_mfu_gate(gcfg.mfu_floor)
    if device_type in ("tpu", "cuda") and measured_mfu is not None:
        if float(measured_mfu) < gate:
            raise RuntimeError(f"GRPO preflight MFU {measured_mfu:.4f} < strict floor {gate:.4f}")

    t0 = time.perf_counter()
    log_every = max(1, int(gcfg.log_every))
    total_steps = int(gcfg.opt_steps)
    ppo_epochs = max(1, int(gcfg.ppo_epochs))
    _kl_ctrl = _v12_18_init_kl_controller(gcfg) if bool(gcfg.aepo_dynamic_kl) else None
    need_ref = (_v12_18_effective_beta_kl(gcfg) > 0.0) or bool(gcfg.aepo_dynamic_kl)
    if need_ref and ref_forward_fn is None:
        raise ValueError("ref_forward_fn must be provided when beta_kl > 0.0 or aepo_dynamic_kl=True")
    history: list[dict[str, float]] = []
    acc_parts: dict[str, torch.Tensor] = {}
    acc_count = 0
    for step in range(total_steps):
        stage, batch = batch_iter_fn(step)
        gh, gw = grid_hw_by_stage[stage]
        ref_logits: torch.Tensor | None = None
        ref_sub: torch.Tensor | None = None
        if need_ref and ref_forward_fn is not None:
            with torch.no_grad():
                ref_logits, ref_sub = ref_forward_fn(batch)
        rollout_cache: dict[str, torch.Tensor] = {}
        parts: dict[str, torch.Tensor] = {}
        step_kl_sum = 0.0
        step_kl_n = 0
        for ppo_ep in range(ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            pred = model_forward_fn(batch)
            if ppo_ep == 0:
                loss, parts = run_stage_a_grpo_step(
                    pred=pred,
                    batch=batch,
                    ref_pointer_logits=ref_logits,
                    ref_subpatch_xy=ref_sub,
                    grid_h=gh,
                    grid_w=gw,
                    stage=stage,
                    cfg=gcfg,
                    rollout_out=rollout_cache if ppo_epochs > 1 else None,
                )
            else:
                loss, parts = run_stage_a_grpo_step(
                    pred=pred,
                    batch=batch,
                    ref_pointer_logits=ref_logits,
                    ref_subpatch_xy=ref_sub,
                    grid_h=gh,
                    grid_w=gw,
                    stage=stage,
                    cfg=gcfg,
                    old_log_probs=rollout_cache["old_log_probs"],
                    pre_sampled_m=rollout_cache["sampled_m"],
                    pre_sampled_u=rollout_cache["sampled_u"],
                    pre_coords_norm1000=rollout_cache["coords_norm1000"],
                )
            loss.backward()
            if gcfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(list(trainable_params), float(gcfg.grad_clip))
            optimizer.step()
            if "grpo_kl" in parts and "grpo_kl_skipped" not in parts:
                step_kl_sum += float(parts["grpo_kl"].detach().cpu().item())
                step_kl_n += 1
            for k, v in parts.items():
                dv = v.detach().float()
                acc_parts[k] = dv if k not in acc_parts else (acc_parts[k] + dv)
            acc_count += 1
        # R2-P1-4 fix: step the standalone dynamic KL controller on non-skipped observed KL!
        if _kl_ctrl is not None and step_kl_n > 0:
            _kl_ctrl.update(step_kl_sum / float(step_kl_n))
        if ((step + 1) % log_every == 0) or (step + 1 == total_steps):
            denom = float(max(acc_count, 1))
            history.append({k: float((v / denom).cpu().item()) for k, v in acc_parts.items()})
            acc_parts = {}
            acc_count = 0

    return {
        "steps": total_steps,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "final": history[-1] if history else {},
        "history": history,
    }
