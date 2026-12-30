#!/usr/bin/env python3
"""Stage A v2+ core model forward, shared-prefix ShortConv/tree-mask, EMA, warm-start, and optimizer helpers."""

from __future__ import annotations

import inspect
import math
import os
import sys
import time
import types
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from optim_and_losses import (  # noqa: F401,E402
    HardFocusGroundingLoss,
    MuonAdamWHybrid,
    SimCCAuxHead,
    TrueRho1ReferenceScorer,
)
from stage_a.data_types import (  # noqa: F401,E402
    HF_REPOS,
    LFM3_MERGE_SIZE,
    LFM3_PATCH_DIM,
)
from stage_a.geometry import get_stage_a_v2_geometry, is_stage1_preset  # noqa: F401,E402
from stage_a.hbm_preflight import (  # noqa: F401,E402
    _AC_AUTO_LM_HALF_MIN_HBM_GIB,
    _AC_MODE_FRACS,
    _V6E_HBM_SAFE_LIMIT_GIB,
    AC_MODES,
    _infer_hbm_gib_for_ac,
    estimate_v6e_hbm_gib,
    resolve_ac_mode,
)
from stage_a.export import (  # noqa: F401,E402
    build_stripped_cpu_state_dict,
    export_stage_a_v2_bundle,
    strip_orig_mod_prefix,
    verify_exact_reload_parity,
)
from stage_a.prefetch import (  # noqa: F401,E402
    MultiQueryPack,
    ThreadedMultiqueryPrefetcher,
)
from stage_a.data_ingest import _index_osatlas_images, _leakage_index_signature, _load_osatlas_local_records  # noqa: F401,E402
from train_executioner import (  # noqa: F401,E402
    INNERZOOM_AUX_LAYERS,
    INNERZOOM_TAP_LAYERS,
    ExecutionerActionHeads,
    ExecutionerConfig,
    InnerZoomPointerHead,
    MotorHistoryEncoder,
    PEAK_BF16_TFLOPS,
    build_patch_centers_and_step,
    build_stage_a_v2_param_groups,
    capture_mid_layer_hidden_states,
    extract_post_llm_patch_and_last_hidden,
    precompute_static_vision_kwargs,
)

def _sync_device(device: torch.device) -> None:
    """Device-accurate synchronization for honest MFU timing."""
    if device.type == "tpu":
        if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
            torch.accelerator.synchronize()
            return
        if hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
            torch.tpu.synchronize()
            return
    if device.type == "xla":
        try:
            import torch_xla.core.xla_model as xm  # type: ignore
            xm.wait_device_ops()
            return
        except Exception:
            pass
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _cosine_lr(base_lr: float, min_lr: float, step: int, total_steps: int, warmup_steps: int = 20) -> float:
    if step <= warmup_steps:
        return base_lr * (float(step) / float(max(warmup_steps, 1)))
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


class ModelEMA:
    """Lightweight optional EMA weight tracker (on-GPU foreach or CPU-backed).

    Supports:
      - `decay=0.0` as a clean no-op (for short warm-starts / RLVR runs).
      - Warmup bias correction `d_t = min(decay, (1 + t) / (10 + t))` when `warmup=True`
        (default) so step-0 init retention collapses to ~0% within tens of steps.
      - Fast vectorized on-GPU BF16/FP32 updates via `torch._foreach_lerp_` when
        `store_device` matches the module device (eliminating 3.84 GB D2H copy per step!).
    """

    @staticmethod
    def _parse_store_dtype(
        store_dtype: torch.dtype | str | None,
        resolved_device: torch.device,
    ) -> torch.dtype:
        if isinstance(store_dtype, torch.dtype):
            return store_dtype
        if isinstance(store_dtype, str) and store_dtype.strip():
            key = store_dtype.strip().lower()
            if key in ("bf16", "bfloat16"):
                return torch.bfloat16
            if key in ("fp32", "float32", "float"):
                return torch.float32
            if key in ("fp16", "float16", "half"):
                return torch.float16
            raise ValueError(f"unsupported EMA store_dtype {store_dtype!r}")
        # P0-5 fix: ALWAYS default EMA shadow to float32 (even on CUDA!) because BF16 half-ULP
        # (0.00390625) completely freezes _foreach_lerp_ at decay=0.995 for weight deltas < 78.1%!
        return torch.float32

    @staticmethod
    def _resolve_store_device(
        store_device: str | torch.device,
        modules: dict[str, nn.Module],
    ) -> torch.device:
        if isinstance(store_device, torch.device):
            return store_device
        key = str(store_device or "cpu").strip().lower()
        if key in ("auto", "gpu"):
            for mod in modules.values():
                for p in mod.parameters():
                    if p.device.type == "cuda":
                        return p.device
                    break
            return torch.device("cpu")
        return torch.device(key)

    def __init__(
        self,
        modules: dict[str, nn.Module],
        decay: float = 0.998,
        store_device: str | torch.device = "cpu",
        warmup: bool = True,
        store_dtype: torch.dtype | str | None = None,
    ) -> None:
        dec = float(decay)
        if not (0.0 <= dec < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay!r}")
        self.decay = dec
        self.enabled = dec > 0.0
        self.warmup = bool(warmup)
        resolved_dev = self._resolve_store_device(store_device, modules)
        self.store_device: str = str(resolved_dev)
        self._store_device_obj: torch.device = resolved_dev
        self.store_dtype: torch.dtype = self._parse_store_dtype(store_dtype, resolved_dev)
        self.updates = 0
        self.shadow: dict[str, dict[str, torch.Tensor]] = {}
        self._tied_aliases: dict[str, dict[str, str]] = {}
        self._persistent_keys: dict[str, set[str]] = {}
        if not self.enabled:
            return
        for mname, mod in modules.items():
            target = getattr(mod, "_orig_mod", mod)
            persistent_keys = {self._clean_key(k) for k in target.state_dict().keys()}
            self._persistent_keys[mname] = persistent_keys
            sh_m: dict[str, torch.Tensor] = {}
            aliases_m: dict[str, str] = {}
            seen_ptrs: dict[int, str] = {}
            # R2-P2-1 fix: skip frozen (requires_grad=False) params and deduplicate tied weights
            # (e.g. embed_tokens + lm_head) by data_ptr() so we never waste +1.95 GiB VRAM!
            for raw_k, p in target.named_parameters(remove_duplicate=False):
                if (not p.is_floating_point()) or (not p.requires_grad):
                    continue
                k = self._clean_key(raw_k)
                ptr = int(p.data_ptr())
                if ptr in seen_ptrs:
                    aliases_m[k] = seen_ptrs[ptr]
                    continue
                seen_ptrs[ptr] = k
                sh_m[k] = p.detach().to(device=self._store_device_obj, dtype=self.store_dtype).clone()
            # R5-P0-1 fix: skip persistent=False buffers (e.g. LFM3 RoPE inv_freq, SimCC _bins_x/_bins_y)
            # so they are never tracked, never quantized, and never leaked into exported state_dicts.
            for raw_k, b in target.named_buffers(remove_duplicate=False):
                if not b.is_floating_point():
                    continue
                k = self._clean_key(raw_k)
                if k not in persistent_keys:
                    continue
                ptr = int(b.data_ptr())
                if ptr in seen_ptrs:
                    aliases_m[k] = seen_ptrs[ptr]
                    continue
                seen_ptrs[ptr] = k
                sh_m[k] = b.detach().to(device=self._store_device_obj, dtype=self.store_dtype).clone()
            self.shadow[mname] = sh_m
            self._tied_aliases[mname] = aliases_m

    @torch.no_grad()
    def update(self, modules: dict[str, nn.Module]) -> None:
        if not self.enabled:
            return
        t = self.updates
        d = min(self.decay, (1.0 + float(t)) / (10.0 + float(t))) if self.warmup else self.decay
        one_minus_d = 1.0 - d
        self.updates += 1
        target_dev = self._store_device_obj
        target_dtype = self.store_dtype
        for mname, mod in modules.items():
            target = getattr(mod, "_orig_mod", mod)
            persistent_keys = self._persistent_keys.get(mname)
            if persistent_keys is None:
                persistent_keys = {self._clean_key(k) for k in target.state_dict().keys()}
                self._persistent_keys[mname] = persistent_keys
            sh = self.shadow.setdefault(mname, {})
            aliases_m = self._tied_aliases.setdefault(mname, {})
            same_dev_sh: list[torch.Tensor] = []
            same_dev_live: list[torch.Tensor] = []
            seen_ptrs: dict[int, str] = {}
            for raw_k, p in target.named_parameters(remove_duplicate=False):
                if (not p.is_floating_point()) or (not p.requires_grad):
                    continue
                k = self._clean_key(raw_k)
                ptr = int(p.data_ptr())
                if ptr in seen_ptrs:
                    aliases_m[k] = seen_ptrs[ptr]
                    continue
                seen_ptrs[ptr] = k
                vt = p.detach()
                if k not in sh:
                    sh[k] = vt.to(device=target_dev, dtype=target_dtype).clone()
                    continue
                sh_t = sh[k]
                if vt.device == sh_t.device:
                    same_dev_sh.append(sh_t)
                    same_dev_live.append(vt if vt.dtype == sh_t.dtype else vt.to(dtype=sh_t.dtype))
                else:
                    vf = vt.to(device=target_dev, dtype=target_dtype)
                    sh_t.mul_(d).add_(vf, alpha=one_minus_d)
            for raw_k, b in target.named_buffers(remove_duplicate=False):
                if not b.is_floating_point():
                    continue
                k = self._clean_key(raw_k)
                if k not in persistent_keys:
                    continue
                ptr = int(b.data_ptr())
                if ptr in seen_ptrs:
                    aliases_m[k] = seen_ptrs[ptr]
                    continue
                seen_ptrs[ptr] = k
                vt = b.detach()
                if k not in sh:
                    sh[k] = vt.to(device=target_dev, dtype=target_dtype).clone()
                    continue
                sh_t = sh[k]
                if vt.device == sh_t.device:
                    same_dev_sh.append(sh_t)
                    same_dev_live.append(vt if vt.dtype == sh_t.dtype else vt.to(dtype=sh_t.dtype))
                else:
                    vf = vt.to(device=target_dev, dtype=target_dtype)
                    sh_t.mul_(d).add_(vf, alpha=one_minus_d)
            if len(same_dev_sh) >= 2:
                torch._foreach_lerp_(same_dev_sh, same_dev_live, one_minus_d)
            elif len(same_dev_sh) == 1:
                same_dev_sh[0].lerp_(same_dev_live[0], one_minus_d)

    def get_state_dict(self, module_name: str, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        if not self.enabled or module_name not in self.shadow:
            return {}
        persistent_keys = self._persistent_keys.get(module_name)
        out = {
            k: v.detach().cpu().to(dtype=dtype).contiguous()
            for k, v in self.shadow[module_name].items()
            if (persistent_keys is None or k in persistent_keys)
        }
        for alias_k, canon_k in self._tied_aliases.get(module_name, {}).items():
            if persistent_keys is not None and alias_k not in persistent_keys:
                continue
            if canon_k in out and alias_k not in out:
                out[alias_k] = out[canon_k]
        return out

    @staticmethod
    def _clean_key(k: str) -> str:
        while "._orig_mod." in k:
            k = k.replace("._orig_mod.", ".")
        while k.startswith("_orig_mod."):
            k = k[len("_orig_mod.") :]
        return k

    @contextmanager
    def apply_to_modules(self, modules: dict[str, nn.Module]):
        """Temporarily swap EMA shadow weights into live modules, restoring live weights on exit."""
        if not self.enabled:
            yield
            return
        backups: dict[str, dict[str, torch.Tensor]] = {}
        with torch.no_grad():
            for mname, mod in modules.items():
                sh = self.shadow.get(mname)
                if not sh:
                    continue
                target = getattr(mod, "_orig_mod", mod)
                persistent_keys = self._persistent_keys.get(mname)
                if persistent_keys is None:
                    persistent_keys = {self._clean_key(k) for k in target.state_dict().keys()}
                    self._persistent_keys[mname] = persistent_keys
                bkp: dict[str, torch.Tensor] = {}
                swapped_ptrs: set[int] = set()
                for raw_k, p in target.named_parameters(remove_duplicate=False):
                    k = self._clean_key(raw_k)
                    ptr = int(p.data_ptr())
                    if k in sh and ptr not in swapped_ptrs:
                        swapped_ptrs.add(ptr)
                        bkp[raw_k] = p.detach().cpu().clone()
                        p.copy_(sh[k].to(device=p.device, dtype=p.dtype))
                for raw_k, b in target.named_buffers(remove_duplicate=False):
                    k = self._clean_key(raw_k)
                    if k not in persistent_keys:
                        continue
                    ptr = int(b.data_ptr())
                    if k in sh and b.is_floating_point() and ptr not in swapped_ptrs:
                        swapped_ptrs.add(ptr)
                        bkp[raw_k] = b.detach().cpu().clone()
                        b.copy_(sh[k].to(device=b.device, dtype=b.dtype))
                backups[mname] = bkp
        try:
            yield
        finally:
            with torch.no_grad():
                for mname, mod in modules.items():
                    bkp = backups.get(mname)
                    if not bkp:
                        continue
                    target = getattr(mod, "_orig_mod", mod)
                    for raw_k, p in target.named_parameters(remove_duplicate=False):
                        if raw_k in bkp:
                            p.copy_(bkp[raw_k].to(device=p.device, dtype=p.dtype))
                    for raw_k, b in target.named_buffers(remove_duplicate=False):
                        if raw_k in bkp:
                            b.copy_(bkp[raw_k].to(device=b.device, dtype=b.dtype))


def load_warm_start_bundle(
    init_from: str | Path,
    base_model: nn.Module | None,
    action_head: ExecutionerActionHeads,
    simcc_head: SimCCAuxHead | None = None,
    subfolder: str = "merged_strict",
    strict_heads: bool = False,
    motor_hist_enc: MotorHistoryEncoder | None = None,
) -> dict[str, Any]:
    """Warm-start Stage A from a local bundle directory or HF repo (e.g. merged_strict).

    Supports partial head reload (`strict=False`) so trained backbone, pointer/subpatch,
    present_head, and SimCC weights load cleanly while any newly added head layers remain
    freshly initialized.
    """
    try:
        from safetensors.torch import load_file  # type: ignore
    except ImportError:
        import json as _st_json
        import struct as _st_struct

        _ST_DTYPES = {
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "I64": torch.int64,
            "I32": torch.int32,
            "U8": torch.uint8,
        }

        def load_file(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
            raw = Path(path).read_bytes()
            hlen = _st_struct.unpack("<Q", raw[:8])[0]
            hdr = _st_json.loads(raw[8 : 8 + hlen].decode("utf-8"))
            base_off = 8 + hlen
            out: dict[str, torch.Tensor] = {}
            for k, meta in hdr.items():
                if k == "__metadata__":
                    continue
                s0, s1 = meta["data_offsets"]
                dt = _ST_DTYPES[meta["dtype"]]
                buf = bytearray(raw[base_off + s0 : base_off + s1])
                out[k] = torch.frombuffer(buf, dtype=dt).reshape(meta["shape"]).clone()
            return out

    raw_src = str(init_from).strip()
    local_p = Path(raw_src)
    if local_p.exists():
        if subfolder:
            bundle_dir = local_p / subfolder
            if not bundle_dir.is_dir():
                raise FileNotFoundError(f"warm-start subfolder not found: {bundle_dir}")
        else:
            bundle_dir = local_p
    else:
        from huggingface_hub import snapshot_download  # type: ignore

        prefix = f"{subfolder.strip('/')}/" if subfolder else ""
        allow = [
            f"{prefix}action_heads.fp16.safetensors",
            f"{prefix}simcc_aux_head.fp16.pt",
            f"{prefix}head_config.json",
            f"{prefix}merged_lfm3_vl_2b/*",
        ]
        dl_root = Path(snapshot_download(repo_id=raw_src, allow_patterns=allow))
        bundle_dir = (dl_root / subfolder) if subfolder else dl_root

    report: dict[str, Any] = {
        "init_from": raw_src,
        "bundle_dir": str(bundle_dir),
        "backbone_loaded_keys": 0,
        "backbone_missing_keys": [],
        "backbone_unexpected_keys": [],
        "head_loaded_keys": [],
        "head_missing_keys": [],
        "head_unexpected_keys": [],
        "head_shape_skipped_keys": [],
        "motor_loaded_keys": [],
        "motor_missing_keys": [],
        "motor_unexpected_keys": [],
        "simcc_loaded_keys": [],
        "simcc_missing_keys": [],
    }

    # 1. Backbone BF16 safetensors load (merged_lfm3_vl_2b/model*.safetensors) - FAIL CLOSED!
    merged_dir = bundle_dir / "merged_lfm3_vl_2b"
    if base_model is not None:
        if not merged_dir.is_dir():
            raise RuntimeError(f"warm-start missing backbone directory: {merged_dir}")
        st_files = sorted(merged_dir.glob("model*.safetensors"))
        if not st_files:
            raise RuntimeError(f"warm-start missing model*.safetensors in: {merged_dir}")
        target_model = getattr(base_model, "_orig_mod", base_model)
        bb_sd: dict[str, torch.Tensor] = {}
        for stf in st_files:
            bb_sd.update(load_file(str(stf), device="cpu"))
        bb_sd = strip_orig_mod_prefix(bb_sd)
        cur_params = dict(target_model.named_parameters())
        cur_bufs = dict(target_model.named_buffers())
        aligned_bb: dict[str, torch.Tensor] = {}
        for k, v in bb_sd.items():
            if k in cur_params:
                aligned_bb[k] = v.to(dtype=cur_params[k].dtype)
            elif k in cur_bufs:
                aligned_bb[k] = v.to(dtype=cur_bufs[k].dtype)
            else:
                aligned_bb[k] = v
        res_bb = target_model.load_state_dict(aligned_bb, strict=False)
        report["backbone_loaded_keys"] = len(set(aligned_bb) - set(res_bb.unexpected_keys))
        report["backbone_missing_keys"] = list(res_bb.missing_keys)
        report["backbone_unexpected_keys"] = list(res_bb.unexpected_keys)
        if report["backbone_loaded_keys"] == 0:
            raise RuntimeError(f"warm-start loaded 0 backbone keys from {merged_dir} (unexpected={len(res_bb.unexpected_keys)})")

    # 2. Action head partial load (action_heads.fp16.safetensors -> head_step1.*) - FAIL CLOSED!
    heads_path = bundle_dir / "action_heads.fp16.safetensors"
    if not heads_path.is_file():
        raise RuntimeError(f"warm-start missing action_heads.fp16.safetensors at: {heads_path}")
    raw_head = strip_orig_mod_prefix(load_file(str(heads_path), device="cpu"))
    sub_head = {
        (k[len("head_step1.") :] if k.startswith("head_step1.") else k): v
        for k, v in raw_head.items()
        if not k.startswith("motor_hist_enc.")
    }
    cur_hp = dict(action_head.named_parameters())
    aligned_head: dict[str, torch.Tensor] = {}
    shape_skipped: list[str] = []
    for k, v in sub_head.items():
        if k in cur_hp:
            if not strict_heads and tuple(v.shape) != tuple(cur_hp[k].shape):
                # Clean warm-start when expanding pointer_dim/pointer_num_heads (e.g. v5 1x256 -> v6 4x512).
                shape_skipped.append(k)
                continue
            aligned_head[k] = v.to(dtype=cur_hp[k].dtype)
        else:
            aligned_head[k] = v
    res_h = action_head.load_state_dict(aligned_head, strict=bool(strict_heads))
    loaded_h = sorted(set(aligned_head) - set(res_h.unexpected_keys))
    report["head_loaded_keys"] = loaded_h
    report["head_missing_keys"] = list(res_h.missing_keys)
    report["head_unexpected_keys"] = list(res_h.unexpected_keys)
    report["head_shape_skipped_keys"] = sorted(shape_skipped)
    if len(loaded_h) == 0:
        raise RuntimeError(f"warm-start loaded 0 action_head keys from {heads_path} (unexpected={len(res_h.unexpected_keys)})")

    # 2b. Optional motor_hist_enc load from action_heads.fp16.safetensors (preserve across warm-starts).
    sub_motor = {
        k[len("motor_hist_enc.") :]: v
        for k, v in raw_head.items()
        if k.startswith("motor_hist_enc.")
    }
    if motor_hist_enc is not None and sub_motor:
        cur_mp = dict(motor_hist_enc.named_parameters())
        cur_mb = dict(motor_hist_enc.named_buffers())
        aligned_motor: dict[str, torch.Tensor] = {}
        for k, v in sub_motor.items():
            if k in cur_mp:
                aligned_motor[k] = v.to(dtype=cur_mp[k].dtype)
            elif k in cur_mb:
                aligned_motor[k] = v.to(dtype=cur_mb[k].dtype)
            else:
                aligned_motor[k] = v
        res_m = motor_hist_enc.load_state_dict(aligned_motor, strict=bool(strict_heads))
        report["motor_loaded_keys"] = sorted(set(aligned_motor) - set(res_m.unexpected_keys))
        report["motor_missing_keys"] = list(res_m.missing_keys)
        report["motor_unexpected_keys"] = list(res_m.unexpected_keys)

    # 3. SimCC aux head load (simcc_aux_head.fp16.pt)
    simcc_path = bundle_dir / "simcc_aux_head.fp16.pt"
    if simcc_head is not None and simcc_path.is_file():
        raw_simcc = torch.load(simcc_path, map_location="cpu", weights_only=True)
        raw_simcc = strip_orig_mod_prefix(raw_simcc)
        cur_sp = dict(simcc_head.named_parameters())
        aligned_simcc = {
            k: (v.to(dtype=cur_sp[k].dtype) if k in cur_sp else v)
            for k, v in raw_simcc.items()
        }
        res_s = simcc_head.load_state_dict(aligned_simcc, strict=False)
        report["simcc_loaded_keys"] = sorted(set(aligned_simcc) - set(res_s.unexpected_keys))
        report["simcc_missing_keys"] = list(res_s.missing_keys)
        if len(report["simcc_loaded_keys"]) == 0:
            raise RuntimeError(f"warm-start loaded 0 simcc_head keys from {simcc_path}")
    return report


def compute_grounding_step_loss_v4(
    pred: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    loss_fn: HardFocusGroundingLoss,
    grid_h: int,
    grid_w: int,
    action_head: ExecutionerActionHeads | None = None,
    simcc_head: SimCCAuxHead | None = None,
    simcc_logits: tuple[torch.Tensor, torch.Tensor] | None = None,
    ref_losses: torch.Tensor | None = None,
    simcc_weight: float = 0.25,
    ptr2d_weight: float = 0.5,
    ptr2d_kl_weight: float = 1.0,
    ptr2d_coord_l1_weight: float = 2.0,
    present_bce_weight: float = 0.5,
    tile_routing_weight: float = 0.0,
    tile_contains_gt: torch.Tensor | None = None,
    tile_valid_mask: torch.Tensor | None = None,
    tile_present_logits: torch.Tensor | None = None,
    innerzoom_aux_weight: float = 0.15,
    innerzoom_aux_layers: tuple[int, ...] = INNERZOOM_AUX_LAYERS,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute Stage A v4 combined loss with strict negative-crop masking.

    On hard-negative crops (`present_target == 0`):
      - HardFocusGroundingLoss (pointer/subpatch/IoU), SimCC, and 2D Patch-Pointer KL/L1
        receive sample weight 0.0 -> EXACTLY ZERO coord/SimCC loss!
      - Only `present_logit` BCE loss with target 0.0 is applied using base `sample_weight`.
    """
    base_w = batch["sample_weight"].float()
    if "present_target" in batch:
        pres = batch["present_target"].float().clamp(0.0, 1.0)
    else:
        pres = (base_w > 0.0).to(torch.float32)
    pos_w = base_w * pres

    has_pos = (pos_w.sum() > 0.0).to(torch.float32)
    eff_pmask = pred.get("kept_patch_mask")
    if eff_pmask is None:
        eff_pmask = batch.get("patch_mask")
    hf_loss, parts = loss_fn(pred, batch, ref_losses=ref_losses, sample_weight=pos_w, patch_mask=eff_pmask)
    total = hf_loss * has_pos
    out_parts: dict[str, torch.Tensor] = dict(parts)
    out_parts["pos_mask"] = pres
    out_parts["hf_loss"] = hf_loss * has_pos

    if simcc_head is not None and simcc_logits is not None:
        simcc_w = pos_w * parts["rho1_mask"].float()
        simcc_l, _ = simcc_head.compute_loss(
            simcc_logits[0], simcc_logits[1], batch["target_point_norm1000"], sample_weight=simcc_w
        )
        simcc_masked = simcc_l * has_pos
        total = total + float(simcc_weight) * simcc_masked
        out_parts["simcc_loss"] = simcc_masked

    if "present_logit" in pred and float(present_bce_weight) > 0.0:
        # Stage A unified pointer head: train attached present_head BCE cleanly on all valid slots.
        pres_logit = pred["present_logit"].float()
        bce_per = F.binary_cross_entropy_with_logits(pres_logit, pres, reduction="none")
        all_denom = base_w.sum().clamp_min(1.0)
        present_bce_loss = (bce_per * base_w).sum() / all_denom
        total = total + float(present_bce_weight) * present_bce_loss
        out_parts["present_bce"] = present_bce_loss

    # Stage A v11 InnerZoom deep supervision aux CE at L14 & L18
    iz_mid_logits = pred.get("innerzoom_mid_logits")
    if isinstance(iz_mid_logits, dict) and iz_mid_logits and float(innerzoom_aux_weight) > 0.0:
        ptr_idx_t = batch["pointer_idx"].long()
        pos_denom = pos_w.sum().clamp_min(1.0)
        aux_terms: list[torch.Tensor] = []
        for l_idx in innerzoom_aux_layers:
            if l_idx in iz_mid_logits:
                m_ce = F.cross_entropy(iz_mid_logits[l_idx].float(), ptr_idx_t, reduction="none")
                aux_terms.append(((m_ce * pos_w).sum() / pos_denom) * has_pos)
        if aux_terms:
            iz_aux_loss = sum(aux_terms) / float(len(aux_terms))
            total = total + float(innerzoom_aux_weight) * iz_aux_loss
            out_parts["innerzoom_aux_ce"] = iz_aux_loss
    # Stage A v6: live listwise + pairwise margin tile-router loss during SFT.
    t_gt = tile_contains_gt if tile_contains_gt is not None else batch.get("tile_contains_gt")
    t_valid = tile_valid_mask if tile_valid_mask is not None else batch.get("tile_valid_mask")
    t_logits = tile_present_logits
    if t_logits is None and t_gt is not None and "present_logit" in pred and pred["present_logit"].numel() == t_gt.numel():
        t_logits = pred["present_logit"].reshape(t_gt.shape)
    if (
        t_gt is not None
        and t_logits is not None
        and float(tile_routing_weight) > 0.0
    ):
        from stage_a_grpo import compute_tile_routing_loss

        l_tile, tile_parts = compute_tile_routing_loss(t_logits, t_gt, tile_valid_mask=t_valid)
        total = total + float(tile_routing_weight) * l_tile
        out_parts.update(tile_parts)
    return total, out_parts


def apply_lr_scale(
    optimizer: torch.optim.Optimizer,
    base_lrs: list[float],
    lr_scale: float,
) -> list[float]:
    """Non-compounding LR update: always multiplies immutable base_lrs by lr_scale."""
    if len(optimizer.param_groups) != len(base_lrs):
        raise ValueError(f"param_group/base_lrs length mismatch: {len(optimizer.param_groups)} vs {len(base_lrs)}")
    applied: list[float] = []
    for g, blr in zip(optimizer.param_groups, base_lrs):
        new_lr = float(blr) * float(lr_scale)
        g["lr"] = new_lr
        applied.append(new_lr)
    return applied


def _maybe_enable_activation_checkpointing(inner_vl_model: nn.Module, enabled: bool) -> int:
    if not enabled:
        return 0
    count = 0
    for attr in ("language_model", "vision_tower"):
        mod = getattr(inner_vl_model, attr, None)
        if mod is None:
            continue
        if hasattr(mod, "gradient_checkpointing_enable"):
            try:
                mod.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                count += 1
            except TypeError:
                try:
                    mod.gradient_checkpointing_enable()
                    count += 1
                except Exception:
                    pass
            except Exception:
                pass
        # Ensure unfrozen vision_tower / inputs_embeds keep requires_grad through checkpoint boundaries.
        if hasattr(mod, "enable_input_require_grads"):
            try:
                mod.enable_input_require_grads()
            except Exception:
                pass
    if count == 0:
        raise RuntimeError(
            "activation_checkpointing=True requested, but no submodule supported gradient_checkpointing_enable()"
        )
    return count


def _apply_selective_ac_mode(
    inner_vl_model: nn.Module,
    ac_mode: str = "full",
    hbm_gib: float | None = None,
    hw_label: str | None = None,
) -> dict[str, Any]:
    """Apply selective activation checkpointing after _maybe_enable_activation_checkpointing.

    Modes:
      - 'auto':      'lm_half' on >=28 GiB HBM (V6E1/A100/H100), 'full' on 16 GiB (V5E1/L4)
      - 'full':      checkpoint vision_tower + all language_model layers (baseline)
      - 'lm_only':   disable vision_tower AC (+0.4..0.55 GiB HBM; drops 100% vision recompute)
      - 'lm_half':   disable vision_tower AC + checkpoint every 2nd LM layer (i % 2 == 0)
      - 'lm_every3': disable vision_tower AC + checkpoint every 3rd LM layer (i % 3 == 0)
      - 'off':       disable AC on both vision_tower and language_model
    """
    mode = resolve_ac_mode(True, ac_mode, hbm_gib=hbm_gib, hw_label=hw_label)
    lm_mod = getattr(inner_vl_model, "language_model", None)
    vis_mod = getattr(inner_vl_model, "vision_tower", None)

    def _disable_mod(mod: nn.Module | None) -> None:
        if mod is None:
            return
        if hasattr(mod, "gradient_checkpointing_disable"):
            try:
                mod.gradient_checkpointing_disable()
            except Exception:
                pass
        if hasattr(mod, "gradient_checkpointing"):
            try:
                mod.gradient_checkpointing = False
            except Exception:
                pass
        for sub in mod.modules():
            if hasattr(sub, "gradient_checkpointing"):
                try:
                    sub.gradient_checkpointing = False
                except Exception:
                    pass

    vis_on = True
    if mode in ("lm_only", "lm_half", "lm_every3", "off"):
        _disable_mod(vis_mod)
        vis_on = False

    lm_layers = list(getattr(lm_mod, "layers", [])) if lm_mod is not None else []
    n_lm_total = len(lm_layers)
    n_lm_on = 0
    if mode == "off":
        _disable_mod(lm_mod)
    elif mode in ("lm_half", "lm_every3"):
        stride = 2 if mode == "lm_half" else 3
        if lm_mod is not None and lm_layers:
            for idx, layer in enumerate(lm_layers):
                keep = (idx % stride) == 0
                if hasattr(layer, "gradient_checkpointing"):
                    layer.gradient_checkpointing = keep
                if keep:
                    n_lm_on += 1
        elif lm_mod is not None:
            n_lm_on = int(bool(getattr(lm_mod, "gradient_checkpointing", False)))
    else:
        n_lm_on = n_lm_total if n_lm_total > 0 else int(bool(getattr(lm_mod, "gradient_checkpointing", False)))
    return {
        "ac_mode": mode,
        "lm_ckpt_layers": n_lm_on,
        "lm_total_layers": n_lm_total,
        "vis_ckpt_enabled": vis_on,
    }


@dataclass(frozen=True)
class SharedPrefixTreeSpec:
    """Static-shape causal shared-visual-prefix tree packing geometry (XLA-safe)."""

    prefix_len: int
    query_len: int
    pack_k: int
    sliding_window: int | None = 256
    conv_kernel_size: int = 7

    @property
    def total_len(self) -> int:
        return int(self.prefix_len) + int(self.pack_k) * int(self.query_len)


_SHARED_PREFIX_POS_CACHE: dict[tuple[int, int, int, str, torch.dtype], torch.Tensor] = {}
_SHARED_PREFIX_ALLOW_CACHE: dict[tuple[int, int, int, int | None, str], tuple[torch.Tensor, torch.Tensor]] = {}
_SHARED_PREFIX_CACHE_MAX = 32


def build_shared_prefix_position_ids(
    prefix_len: int,
    query_len: int,
    pack_k: int,
    batch_images: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Build shared RoPE position_ids [batch_images, P + K * L_q] (cached per bucket shape).

    Prefix positions are [0..P-1]; every query branch q_i shares identical positions
    [P..P+L_q-1] so RoPE embeddings match independent K=1 forwards exactly.
    """
    dev = torch.device(device)
    key = (int(prefix_len), int(query_len), int(pack_k), str(dev), dtype)
    pos_1d = _SHARED_PREFIX_POS_CACHE.get(key)
    if pos_1d is None:
        p_pos = torch.arange(int(prefix_len), device=dev, dtype=dtype)
        q_pos = torch.arange(int(prefix_len), int(prefix_len) + int(query_len), device=dev, dtype=dtype)
        pos_1d = torch.cat([p_pos, q_pos.repeat(int(pack_k))], dim=0)
        if len(_SHARED_PREFIX_POS_CACHE) >= _SHARED_PREFIX_CACHE_MAX:
            _SHARED_PREFIX_POS_CACHE.clear()
        _SHARED_PREFIX_POS_CACHE[key] = pos_1d
    return pos_1d.unsqueeze(0).expand(int(batch_images), -1)


def build_shared_prefix_attention_mask(
    prefix_len: int,
    query_len: int,
    pack_k: int,
    batch_images: int = 1,
    sliding_window: int | None = None,
    query_attention_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build static 4D additive causal tree mask [batch_images, 1, S_tree, S_tree] (base mask cached).

    Allowed entries hold 0.0; blocked entries hold torch.finfo(dtype).min.
    Rules:
      - Prefix token r < P attends only to prefix token c <= r (and r - c < w if sliding).
      - Query token r in branch i (logical pos P + t) attends ONLY to:
          (a) prefix token c < P (with (P + t) - c < w if sliding)
          (b) query token s <= t in the SAME branch j == i (with t - s < w if sliding)
        NEVER to any query branch j != i.
    """
    p = int(prefix_len)
    lq = int(query_len)
    k = int(pack_k)
    b = int(batch_images)
    s_tree = p + k * lq
    dev = torch.device(device)
    sw = int(sliding_window) if sliding_window is not None else None
    ckey = (p, lq, k, sw, str(dev))
    cached = _SHARED_PREFIX_ALLOW_CACHE.get(ckey)
    if cached is None:
        idx = torch.arange(s_tree, device=dev, dtype=torch.long)
        is_prefix = idx < p
        q_rel = idx - p
        branch = torch.where(is_prefix, torch.full_like(idx, -1), q_rel // max(lq, 1))
        logical_pos = torch.where(is_prefix, idx, p + (q_rel % max(lq, 1)))

        row_is_pref = is_prefix.unsqueeze(1)
        col_is_pref = is_prefix.unsqueeze(0)
        row_branch = branch.unsqueeze(1)
        col_branch = branch.unsqueeze(0)
        row_pos = logical_pos.unsqueeze(1)
        col_pos = logical_pos.unsqueeze(0)

        causal_ok = col_pos <= row_pos
        same_branch_ok = col_is_pref | ((~row_is_pref) & (row_branch == col_branch))
        allow = causal_ok & same_branch_ok
        if sw is not None:
            allow = allow & ((row_pos - col_pos) < sw)
        diag_eye = torch.eye(s_tree, device=dev, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        if len(_SHARED_PREFIX_ALLOW_CACHE) >= _SHARED_PREFIX_CACHE_MAX:
            _SHARED_PREFIX_ALLOW_CACHE.clear()
        _SHARED_PREFIX_ALLOW_CACHE[ckey] = (allow, diag_eye)
    else:
        allow, diag_eye = cached

    allow_4d = allow.unsqueeze(0).unsqueeze(0).expand(b, 1, s_tree, s_tree)
    if query_attention_mask is not None:
        # Optional key-padding mask: [B, K, L_q] or [B*K, S] where 1=valid, 0=pad.
        if query_attention_mask.ndim == 2 and int(query_attention_mask.shape[1]) == p + lq:
            q_km = query_attention_mask.reshape(b, k, p + lq)[:, :, p:].reshape(b, k * lq)
        elif query_attention_mask.ndim == 3:
            q_km = query_attention_mask.reshape(b, k * lq)
        else:
            q_km = query_attention_mask.reshape(b, k * lq)
        prefix_valid = torch.ones((b, p), device=dev, dtype=torch.bool)
        key_valid = torch.cat([prefix_valid, q_km.to(device=dev) > 0], dim=1)  # [B, S_tree]
        allow_4d = allow_4d & key_valid.unsqueeze(1).unsqueeze(2)
        # Keep self-attention valid for every query position so softmax never produces NaN on all-pad rows.
        allow_4d = allow_4d | diag_eye

    neg_val = torch.finfo(dtype).min
    zeros = torch.zeros((), device=dev, dtype=dtype)
    negs = torch.full((), neg_val, device=dev, dtype=dtype)
    return torch.where(allow_4d, zeros, negs)


def shared_prefix_short_conv_apply(
    conv_mod: nn.Conv1d,
    bv: torch.Tensor,
    prefix_len: int,
    query_len: int,
    pack_k: int,
    kernel_size: int | None = None,
) -> torch.Tensor:
    """Exact depthwise ShortConv forward on tree-packed [B, D, P + K * L_q].

    Every query branch q_i receives the exact last (k-1)*dilation tokens of prefix
    at its start and NEVER sees leakage from q_{i-1}. 100% static-shape functional
    ops for XLA/autograd parity with independent K=1 forwards.
    """
    b, d, s_tree = bv.shape
    p = int(prefix_len)
    lq = int(query_len)
    k = int(pack_k)
    if s_tree != p + k * lq:
        raise ValueError(f"expected S_tree={p + k * lq}, got {s_tree}")
    ks = int(conv_mod.kernel_size[0] if kernel_size is None else kernel_size)
    dilation = int(conv_mod.dilation[0])
    pad_len = (ks - 1) * dilation

    bv_orig_dtype = bv.dtype
    bv = bv.to(dtype=conv_mod.weight.dtype)
    bv_prefix = bv[:, :, :p]
    if pad_len == 0:
        out_prefix = F.conv1d(
            bv_prefix,
            conv_mod.weight,
            conv_mod.bias,
            stride=conv_mod.stride,
            padding=0,
            dilation=conv_mod.dilation,
            groups=conv_mod.groups,
        )
        bv_q = bv[:, :, p:].reshape(b, d, k, lq).permute(0, 2, 1, 3).reshape(b * k, d, lq)
        out_q = F.conv1d(
            bv_q,
            conv_mod.weight,
            conv_mod.bias,
            stride=conv_mod.stride,
            padding=0,
            dilation=conv_mod.dilation,
            groups=conv_mod.groups,
        )
    else:
        out_prefix = F.conv1d(
            F.pad(bv_prefix, (pad_len, 0)),
            conv_mod.weight,
            conv_mod.bias,
            stride=conv_mod.stride,
            padding=0,
            dilation=conv_mod.dilation,
            groups=conv_mod.groups,
        )
        if p >= pad_len:
            tail = bv_prefix[:, :, p - pad_len : p]
        else:
            tail = F.pad(bv_prefix, (pad_len - p, 0))
        tail_rep = tail.repeat_interleave(k, dim=0)
        bv_q = bv[:, :, p:].reshape(b, d, k, lq).permute(0, 2, 1, 3).reshape(b * k, d, lq)
        bv_q_padded = torch.cat([tail_rep, bv_q], dim=-1)
        out_q = F.conv1d(
            bv_q_padded,
            conv_mod.weight,
            conv_mod.bias,
            stride=conv_mod.stride,
            padding=0,
            dilation=conv_mod.dilation,
            groups=conv_mod.groups,
        )
    out_q = out_q.reshape(b, k, d, lq).permute(0, 2, 1, 3).reshape(b, d, k * lq)
    return torch.cat([out_prefix, out_q], dim=-1).to(dtype=bv_orig_dtype)


class SharedPrefixConv1dWrapper(nn.Module):
    """Transparent nn.Conv1d wrapper enforcing exact ShortConv tree-prefix boundaries."""

    def __init__(self, inner_conv: nn.Conv1d, spec: SharedPrefixTreeSpec) -> None:
        super().__init__()
        self.inner_conv = inner_conv
        self.spec = spec

    @property
    def weight(self) -> torch.Tensor:
        return self.inner_conv.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.inner_conv.bias

    @property
    def kernel_size(self) -> tuple[int, ...]:
        return self.inner_conv.kernel_size

    @property
    def dilation(self) -> tuple[int, ...]:
        return self.inner_conv.dilation

    @property
    def padding(self) -> tuple[int, ...]:
        return self.inner_conv.padding

    @property
    def stride(self) -> tuple[int, ...]:
        return self.inner_conv.stride

    @property
    def groups(self) -> int:
        return self.inner_conv.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.inner_conv
        s_tree = self.spec.total_len
        pad_len = (int(conv.kernel_size[0]) - 1) * int(conv.dilation[0])
        cur_len = int(x.shape[-1])
        if cur_len == s_tree + pad_len and pad_len > 0:
            # Caller already left-padded by (k-1)*dilation before calling conv(..., padding=0).
            bv = x[..., pad_len:]
            return shared_prefix_short_conv_apply(
                conv, bv, self.spec.prefix_len, self.spec.query_len, self.spec.pack_k
            )
        if cur_len == s_tree:
            out = shared_prefix_short_conv_apply(
                conv, x, self.spec.prefix_len, self.spec.query_len, self.spec.pack_k
            )
            mod_pad = int(conv.padding[0])
            return F.pad(out, (0, mod_pad)) if mod_pad > 0 else out
        return conv(x)


def _shared_prefix_shortconv_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    past_key_values: Any = None,
    attention_mask: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in Lfm3ShortConv.forward override for exact tree-packed prefix boundaries.

    Intercepts BEFORE Lfm3ShortConv touches lfm3_causal_conv1d / causal_conv1d_fn /
    _segmented_conv so BOTH grad and CUDA no_grad (Triton >= 3.3) paths remain exact
    and zero-leak, and stays bound across activation-checkpointing backward recomputes.
    """
    specs: dict[int, SharedPrefixTreeSpec] = getattr(self, "_sp_specs_by_len", {})
    s_cur = int(hidden_states.shape[1])
    # Always honor explicit `seq_idx` (e.g. from visual token pruning) over any stale tree spec!
    spec = specs.get(s_cur) if (past_key_values is None and seq_idx is None) else None
    if spec is None:
        orig_fwd = getattr(self, "_sp_orig_forward")
        if getattr(self, "_sp_orig_accepts_kwargs", False):
            return orig_fwd(
                hidden_states,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                seq_idx=seq_idx,
            )
        return orig_fwd(hidden_states)

    h_in = hidden_states
    mask_2d = attention_mask if (attention_mask is not None and attention_mask.ndim == 2) else None
    if mask_2d is not None:
        h_in = h_in * mask_2d.unsqueeze(-1).to(dtype=h_in.dtype)
    bcx = self.in_proj(h_in).transpose(-1, -2)
    b_gate, c_gate, v = bcx.chunk(3, dim=-2)
    bv = b_gate * v
    if mask_2d is not None:
        bv = bv * mask_2d[:, None, :].to(dtype=bv.dtype)
    conv_k = int(getattr(self, "conv_kernel_size", self.conv.kernel_size[0]))
    conv_out = shared_prefix_short_conv_apply(
        self.conv,
        bv,
        prefix_len=spec.prefix_len,
        query_len=spec.query_len,
        pack_k=spec.pack_k,
        kernel_size=conv_k,
    )
    y = (c_gate * conv_out.to(dtype=c_gate.dtype)).transpose(-1, -2).contiguous()
    return self.out_proj(y)


def install_shared_prefix_short_conv(language_model: nn.Module, spec: SharedPrefixTreeSpec) -> int:
    """Idempotently bind tree-aware forward onto all ShortConv modules (zero state_dict drift).

    Records `spec` keyed by `spec.total_len` so activation checkpointing recomputation
    during backward() (and interleaved Stage-1 / Stage-2 forwards) always executes the
    exact matching tree-isolated ShortConv graph.
    """
    base_lm = getattr(language_model, "_orig_mod", language_model)
    count = 0
    for mod in base_lm.modules():
        conv_child = getattr(mod, "conv", None)
        if (
            isinstance(conv_child, nn.Conv1d)
            and int(conv_child.kernel_size[0]) > 1
            and int(conv_child.groups) == int(conv_child.in_channels)
            and hasattr(mod, "in_proj")
            and hasattr(mod, "out_proj")
        ):
            if not hasattr(mod, "_sp_orig_forward"):
                orig_fwd = mod.forward
                try:
                    sig_params = inspect.signature(orig_fwd).parameters
                    accepts_kw = "attention_mask" in sig_params or "past_key_values" in sig_params
                except (TypeError, ValueError):
                    accepts_kw = False
                mod._sp_orig_forward = orig_fwd
                mod._sp_orig_accepts_kwargs = accepts_kw
                mod._sp_specs_by_len = {}
                mod.forward = types.MethodType(_shared_prefix_shortconv_forward, mod)
            mod._sp_specs_by_len[int(spec.total_len)] = spec
            count += 1
    return count


def clear_shared_prefix_specs(language_model: nn.Module) -> None:
    """Clear registered tree specs on all ShortConv modules (call only AFTER backward completes)."""
    base_lm = getattr(language_model, "_orig_mod", language_model)
    for mod in base_lm.modules():
        if hasattr(mod, "_sp_specs_by_len"):
            mod._sp_specs_by_len.clear()


def uninstall_shared_prefix_short_conv(language_model: nn.Module) -> None:
    """Restore original ShortConv.forward methods (call only AFTER backward completes)."""
    base_lm = getattr(language_model, "_orig_mod", language_model)
    for mod in base_lm.modules():
        if hasattr(mod, "_sp_orig_forward"):
            mod.forward = mod._sp_orig_forward
            delattr(mod, "_sp_orig_forward")
            if hasattr(mod, "_sp_orig_accepts_kwargs"):
                delattr(mod, "_sp_orig_accepts_kwargs")
            if hasattr(mod, "_sp_specs_by_len"):
                delattr(mod, "_sp_specs_by_len")


@contextmanager
def shared_prefix_short_conv_context(language_model: nn.Module, spec: SharedPrefixTreeSpec | None):
    """Ensure persistent tree-aware ShortConv forward is installed for `spec`.

    Intentionally does NOT unwrap on exit so `gradient_checkpointing_enable(use_reentrant=False)`
    recomputation inside `loss.backward()` runs the exact same ShortConv graph and saved tensors.
    """
    if spec is None or int(spec.pack_k) <= 1:
        yield
        return
    install_shared_prefix_short_conv(language_model, spec)
    yield


def forward_k_packed_bundle(
    inner: Any,
    head: ExecutionerActionHeads,
    simcc_head: SimCCAuxHead | None,
    batch: dict[str, torch.Tensor],
    vis_kw: dict[str, Any],
    batch_images: int,
    pack_k: int,
    num_patches: int,
    image_start_idx: int = 2,
    patch_centers_norm: torch.Tensor | None = None,
    patch_step_norm: torch.Tensor | None = None,
    grid_hw: tuple[int, int] | None = None,
    shared_visual_prefix: bool = False,
    freeze_backbone: bool = False,
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor, torch.Tensor]:
    """K-query vision-reuse forward pass (with optional causal shared-visual-prefix tree packing).

    Runs vision_tower + multi_modal_projector ONCE per unique image (batch_images).
    - Default (shared_visual_prefix=False): repeats projected vision tokens across K queries
      before language_model (exact existing behavior).
    - shared_visual_prefix=True (K>=2): packs [prefix(P), q_1(L_q), ..., q_K(L_q)] into ONE
      static sequence with shared RoPE position_ids, static 4D causal tree mask (full and
      sliding window), and exact ShortConv(k=7) prefix-tail boundary handling so outputs and
      gradients match independent K=1 forwards while computing the visual prefix only ONCE.
    - freeze_backbone=True: executes vision_tower + projector + language_model under
      torch.no_grad() and detaches (pt, act_h) so gradients flow only to trainable heads.
    Returns: (pred_dict, simcc_logits_tuple_or_None, patch_tokens, act_hidden).
    """
    b_img = int(batch_images)
    k = int(pack_k)
    bb_ctx = torch.no_grad() if freeze_backbone else nullcontext()
    use_innerzoom = isinstance(getattr(head, "pointer", None), InnerZoomPointerHead)
    iz_tap_layers = head.pointer.tap_layers if use_innerzoom else ()
    mid_layer_states: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None

    with bb_ctx:
        vis_out = inner.vision_tower(
            pixel_values=batch["pixel_values"],
            grid_thw=batch["image_grid_thw"],
            position_ids=vis_kw["image_position_ids"],
            cu_seqlens=vis_kw["image_cu_seqlens"],
            max_seqlen=vis_kw["image_max_seqlen"],
        )
        img_feats_unique = inner.multi_modal_projector(vis_out.last_hidden_state)
        d_model = int(img_feats_unique.shape[-1])
        img_feats_unique = img_feats_unique.reshape(b_img, num_patches, d_model)

        if shared_visual_prefix and k > 1:
            input_ids = batch["input_ids"]
            seq_len = int(input_ids.shape[1])
            prefix_len = int(image_start_idx) + int(num_patches) + 1
            query_len = seq_len - prefix_len
            if query_len <= 0:
                raise ValueError(f"shared_visual_prefix requires seq_len ({seq_len}) > prefix_len ({prefix_len})")

            ids_bk = input_ids.reshape(b_img, k, seq_len)
            prefix_ids = ids_bk[:, 0, :prefix_len]
            query_ids = ids_bk[:, :, prefix_len:].reshape(b_img, k * query_len)

            prefix_embeds_base = inner.language_model.embed_tokens(prefix_ids)
            query_embeds = inner.language_model.embed_tokens(query_ids)
            prefix_embeds = torch.cat(
                [
                    prefix_embeds_base[:, :image_start_idx, :],
                    img_feats_unique.to(dtype=prefix_embeds_base.dtype),
                    prefix_embeds_base[:, image_start_idx + num_patches : prefix_len, :],
                ],
                dim=1,
            )
            embeds_tree = torch.cat([prefix_embeds, query_embeds], dim=1)

            base_lm_obj = getattr(inner.language_model, "_orig_mod", inner.language_model)
            lm_cfg = getattr(base_lm_obj, "config", None)
            attn_impl = str(
                getattr(lm_cfg, "_attn_implementation", "")
                or getattr(lm_cfg, "attn_implementation", "")
                or getattr(base_lm_obj, "_attn_implementation", "")
                or ""
            ).lower()
            if "flash_attention" in attn_impl:
                raise ValueError(
                    f"shared_visual_prefix=True requires sdpa or eager attention for 4D causal tree masks, got {attn_impl!r}"
                )
            sliding_w = getattr(lm_cfg, "sliding_window", 256)
            layer_types = list(getattr(lm_cfg, "layer_types", None) or ())
            has_sliding = ("sliding_attention" in layer_types) and (sliding_w is not None)
            has_conv = "conv" in layer_types
            conv_k = int(getattr(lm_cfg, "conv_L_cache", getattr(lm_cfg, "conv_kernel_size", 7)))

            tree_pos_ids = build_shared_prefix_position_ids(
                prefix_len=prefix_len,
                query_len=query_len,
                pack_k=k,
                batch_images=b_img,
                device=embeds_tree.device,
                dtype=torch.long,
            )
            q_attn_mask = batch.get("attention_mask")
            mask_full = build_shared_prefix_attention_mask(
                prefix_len=prefix_len,
                query_len=query_len,
                pack_k=k,
                batch_images=b_img,
                sliding_window=None,
                query_attention_mask=q_attn_mask,
                device=embeds_tree.device,
                dtype=embeds_tree.dtype,
            )
            if layer_types:
                # Real Lfm3Model skips create_masks_by_layer_type and seq_idx restarts when
                # attention_mask is a dict, and indexes causal_mask_mapping[layer_type] for
                # every layer including "conv" (which expects a 2D [B, S_tree] valid mask).
                tree_mask_dict: dict[str, torch.Tensor] = {}
                if "full_attention" in layer_types:
                    tree_mask_dict["full_attention"] = mask_full
                if has_sliding:
                    tree_mask_dict["sliding_attention"] = build_shared_prefix_attention_mask(
                        prefix_len=prefix_len,
                        query_len=query_len,
                        pack_k=k,
                        batch_images=b_img,
                        sliding_window=int(sliding_w),
                        query_attention_mask=q_attn_mask,
                        device=embeds_tree.device,
                        dtype=embeds_tree.dtype,
                    )
                if has_conv:
                    pref_valid = torch.ones((b_img, prefix_len), device=embeds_tree.device, dtype=torch.long)
                    if q_attn_mask is not None:
                        q_valid = q_attn_mask.reshape(b_img, k, seq_len)[:, :, prefix_len:].reshape(
                            b_img, k * query_len
                        ).to(device=embeds_tree.device, dtype=torch.long)
                    else:
                        q_valid = torch.ones((b_img, k * query_len), device=embeds_tree.device, dtype=torch.long)
                    tree_mask_dict["conv"] = torch.cat([pref_valid, q_valid], dim=1)
                if not tree_mask_dict:
                    tree_mask_dict["full_attention"] = mask_full
                tree_mask: Any = tree_mask_dict
            else:
                tree_mask = mask_full

            spec = SharedPrefixTreeSpec(
                prefix_len=prefix_len,
                query_len=query_len,
                pack_k=k,
                sliding_window=int(sliding_w) if has_sliding else None,
                conv_kernel_size=conv_k,
            )
            tap_ctx = capture_mid_layer_hidden_states(inner.language_model, iz_tap_layers) if use_innerzoom else nullcontext()
            with shared_prefix_short_conv_context(inner.language_model, spec), tap_ctx as captured_mid:
                out = inner.language_model(
                    inputs_embeds=embeds_tree,
                    attention_mask=tree_mask,
                    position_ids=tree_pos_ids,
                    use_cache=False,
                    return_dict=True,
                )
            lh = out.last_hidden_state
            pt_unique = lh[:, image_start_idx : image_start_idx + num_patches, :]
            pt = pt_unique.repeat_interleave(k, dim=0)
            orig_last = batch["last_token_idx"].to(device=lh.device, dtype=torch.long).reshape(b_img, k)
            q_offsets = (torch.arange(k, device=lh.device, dtype=torch.long) * query_len).unsqueeze(0)
            tree_last = torch.where(orig_last >= prefix_len, orig_last + q_offsets, orig_last)
            act_h = lh.gather(dim=1, index=tree_last.unsqueeze(-1).expand(b_img, k, d_model)).reshape(b_img * k, d_model)
            if use_innerzoom and isinstance(captured_mid, dict):
                mid_layer_states = {}
                for l_idx in iz_tap_layers:
                    mlh = captured_mid[l_idx]
                    mpt_u = mlh[:, image_start_idx : image_start_idx + num_patches, :]
                    mpt = mpt_u.repeat_interleave(k, dim=0)
                    mact = mlh.gather(dim=1, index=tree_last.unsqueeze(-1).expand(b_img, k, d_model)).reshape(b_img * k, d_model)
                    mid_layer_states[l_idx] = (mact, mpt)
        else:
            if k == 1:
                img_feats = img_feats_unique
            else:
                img_feats = img_feats_unique.repeat_interleave(k, dim=0)

            embeds_base = inner.language_model.embed_tokens(batch["input_ids"])
            embeds = torch.cat(
                [
                    embeds_base[:, :image_start_idx, :],
                    img_feats.to(dtype=embeds_base.dtype),
                    embeds_base[:, image_start_idx + num_patches :, :],
                ],
                dim=1,
            )
            tap_ctx = capture_mid_layer_hidden_states(inner.language_model, iz_tap_layers) if use_innerzoom else nullcontext()
            with tap_ctx as captured_mid:
                out = inner.language_model(
                    inputs_embeds=embeds,
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                    return_dict=True,
                )
            pt, act_h = extract_post_llm_patch_and_last_hidden(
                out.last_hidden_state,
                batch["last_token_idx"],
                num_patches=num_patches,
                image_start_idx=image_start_idx,
            )
            if use_innerzoom and isinstance(captured_mid, dict):
                mid_layer_states = {}
                for l_idx in iz_tap_layers:
                    mpt, mact = extract_post_llm_patch_and_last_hidden(
                        captured_mid[l_idx],
                        batch["last_token_idx"],
                        num_patches=num_patches,
                        image_start_idx=image_start_idx,
                    )
                    mid_layer_states[l_idx] = (mact, mpt)

    if freeze_backbone:
        pt = pt.detach()
        act_h = act_h.detach()
        if mid_layer_states is not None:
            mid_layer_states = {l_idx: (mact.detach(), mpt.detach()) for l_idx, (mact, mpt) in mid_layer_states.items()}

    pmask = batch.get("patch_mask")
    pred = (
        head(act_h, pt, pmask, mid_layer_states=mid_layer_states)
        if mid_layer_states is not None
        else head(act_h, pt, pmask)
    )

    simcc_logits = None
    if simcc_head is not None:
        if getattr(simcc_head, "accepts_pointer_logits", False):
            simcc_logits = simcc_head(
                act_h.to(dtype=simcc_head.proj.weight.dtype),
                pointer_logits=pred["pointer_logits"],
                grid_hw=grid_hw,
            )
        else:
            simcc_logits = simcc_head(act_h.to(dtype=simcc_head.proj.weight.dtype))
    return pred, simcc_logits, pt, act_h


def apply_stage_a_v2_compile(
    inner_vl_model: nn.Module,
    compile_mode: str = "whole_lm",
    dynamo_cache_size_limit: int = 64,
) -> str:
    """Apply live-V6E1/G4/H100-verified torch.compile wrapping to Stage A v2 VL model.

    Modes:
      - 'whole_lm' (default, verified on V6E1): compile each vision_tower layer and wrap
        language_model as a single OptimizedModule (avoids dynamo KeyError recompiles across
        alternating LFM3 conv/attn layers).
      - 'per_layer': legacy per-layer LM compile (slower ~20.1% micro MFU due to recompiles).
      - 'none': eager mode (no torch.compile).

    Always raises `torch._dynamo.config.cache_size_limit` (>=64 by default) so multi-bucket
    Stage-1/Stage-2 + shared-prefix runs never hit default limit 8 and fall back to eager.
    Always leaves multi_modal_projector eager when vision_tower is trainable to avoid
    TorchTPU split_compiler backward errors.
    """
    mode = str(compile_mode).lower()
    if mode == "none":
        return "none"
    if mode not in ("whole_lm", "per_layer"):
        raise ValueError(f"unsupported compile_mode {compile_mode!r}; expected 'whole_lm', 'per_layer', or 'none'")
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        lim = max(8, int(dynamo_cache_size_limit))
        cur_lim = int(getattr(torch._dynamo.config, "cache_size_limit", 8))
        if cur_lim < lim:
            torch._dynamo.config.cache_size_limit = lim
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            cur_acc = int(getattr(torch._dynamo.config, "accumulated_cache_size_limit", 256))
            if cur_acc < max(256, lim * 4):
                torch._dynamo.config.accumulated_cache_size_limit = max(256, lim * 4)
    for i in range(len(inner_vl_model.vision_tower.layers)):
        inner_vl_model.vision_tower.layers[i] = torch.compile(inner_vl_model.vision_tower.layers[i], dynamic=False)
    if mode == "whole_lm":
        inner_vl_model.language_model = torch.compile(inner_vl_model.language_model, dynamic=False)
    else:
        for i in range(len(inner_vl_model.language_model.layers)):
            inner_vl_model.language_model.layers[i] = torch.compile(inner_vl_model.language_model.layers[i], dynamic=False)
    return mode


def build_v2_optimizer(
    param_groups: list[dict[str, Any]],
    optimizer_name: str,
    device: torch.device,
    momentum: float = 0.95,
    ns_steps: int = 5,
    normuon_beta2: float = 0.95,
    use_bfloat16_moments: bool = True,
    tpu_opt_foreach: bool = False,
    cautious_wd: bool = False,
) -> dict[str, Any]:
    """Build flag-togglable optimizer: 'tpu_muon', 'polar_normuon', or 'sgd'.

    Shallow-copies param_groups so optimizer construction never aliases caller lists.
    Note: tpu_muon uses foreach=False by default (matching existing V6E1 scripts); on V6E1,
    this eager per-param dispatch accounts for ~0.510s/opt_step, amortized via grad_accum>=12.
    """
    opt_key = str(optimizer_name).lower()
    if opt_key not in ("polar_normuon", "tpu_muon", "sgd"):
        raise ValueError(f"unsupported optimizer {optimizer_name!r}; expected polar_normuon, tpu_muon, or sgd")

    groups_copy = [dict(g) for g in param_groups]
    base_lrs = [float(g["lr"]) for g in groups_copy]

    if opt_key == "sgd":
        sgd = torch.optim.SGD(groups_copy, momentum=0.9, nesterov=True)
        return {"kind": "torch_sgd", "optimizer": sgd, "base_lrs": base_lrs}

    if opt_key == "tpu_muon" and device.type == "tpu":
        tpu_opts = getattr(getattr(torch, "tpu", None), "optimizers", None)
        if tpu_opts is not None and hasattr(tpu_opts, "Muon") and hasattr(tpu_opts, "AdamW"):
            muon_sig = inspect.signature(tpu_opts.Muon)
            adam_sig = inspect.signature(tpu_opts.AdamW)
            has_native_cwd = ("cautious_wd" in muon_sig.parameters) and ("cautious_wd" in adam_sig.parameters)
            if cautious_wd and not has_native_cwd:
                raise NotImplementedError(
                    "cautious_wd=True is not natively supported by torch.tpu.optimizers.Muon/AdamW; "
                    "use --optimizer polar_normuon for exact sign-gated Cautious Weight Decay or disable --cautious-wd"
                )
            muon_groups = [g for g in groups_copy if g.get("use_muon", True)]
            adam_groups = [g for g in groups_copy if not g.get("use_muon", True)]
            muon_instances = []
            for g in muon_groups:
                m_kw: dict[str, Any] = {
                    "lr": float(g["lr"]),
                    "weight_decay": float(g["weight_decay"]),
                    "momentum": float(momentum),
                    "nesterov": True,
                    "ns_steps": int(ns_steps),
                    "use_bfloat16_moments": bool(use_bfloat16_moments),
                    "foreach": bool(tpu_opt_foreach),
                }
                if cautious_wd and has_native_cwd:
                    m_kw["cautious_wd"] = True
                opt_m = tpu_opts.Muon(**m_kw)
                muon_instances.append((g["name"], opt_m, g["params"], float(g["lr"])))
            adam_instances = []
            for g in adam_groups:
                a_kw: dict[str, Any] = {
                    "lr": float(g["lr"]),
                    "weight_decay": float(g["weight_decay"]),
                    "use_bfloat16_moments": bool(use_bfloat16_moments),
                    "foreach": bool(tpu_opt_foreach),
                }
                if cautious_wd and has_native_cwd:
                    a_kw["cautious_wd"] = True
                opt_a = tpu_opts.AdamW(**a_kw)
                adam_instances.append((g["name"], opt_a, g["params"], float(g["lr"])))
            return {
                "kind": "tpu_muon_split",
                "muon": muon_instances,
                "adam": adam_instances,
                "base_lrs": base_lrs,
                "cautious_wd": bool(cautious_wd),
            }

    orth_method = "polar_express" if opt_key == "polar_normuon" else "newton_schulz5"
    use_normuon = opt_key == "polar_normuon"
    hybrid = MuonAdamWHybrid(
        groups_copy,
        momentum=float(momentum),
        nesterov=True,
        ns_steps=int(ns_steps),
        orth_method=orth_method,
        use_normuon=use_normuon,
        normuon_beta2=float(normuon_beta2),
        use_bfloat16_moments=bool(use_bfloat16_moments),
        cautious_wd=bool(cautious_wd),
    )
    return {
        "kind": "hybrid",
        "optimizer": hybrid,
        "orth_method": orth_method,
        "use_normuon": use_normuon,
        "cautious_wd": bool(cautious_wd),
        "base_lrs": base_lrs,
    }


def _select_device() -> tuple[torch.device, float, str]:
    import os

    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        accel = torch.accelerator.current_accelerator()
        if accel is not None and str(accel.type) == "tpu":
            tpu_type = os.environ.get("TPU_ACCELERATOR_TYPE", "").lower()
            if "v5e" in tpu_type:
                return torch.device("tpu"), PEAK_BF16_TFLOPS["tpu_v5e"], "tpu_v5e"
            return torch.device("tpu"), PEAK_BF16_TFLOPS["tpu_v6e"], "tpu_v6e"
    if torch.cuda.is_available():
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        name = torch.cuda.get_device_name(0).lower()
        if "h100" in name:
            peak = PEAK_BF16_TFLOPS["h100"]
        elif "pro 6000" in name or "blackwell" in name:
            peak = PEAK_BF16_TFLOPS["rtx_pro_6000"]
        elif "l4" in name:
            peak = PEAK_BF16_TFLOPS["l4"]
        else:
            peak = PEAK_BF16_TFLOPS["a100"]
        return torch.device("cuda"), peak, "cuda"
    return torch.device("cpu"), 1.0, "cpu"


