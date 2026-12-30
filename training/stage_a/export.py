"""Strict BF16 merged checkpoint export, atomic staging, reload parity, and post-export hooks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from optim_and_losses import SimCCAuxHead
from stage_a.geometry import get_stage_a_v2_geometry
from train_executioner import (
    ExecutionerActionHeads,
    ExecutionerConfig,
    MotorHistoryEncoder,
    build_c_compatible_head_config,
)

def strip_orig_mod_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip torch.compile's '._orig_mod.' wrappers from exported state dict keys."""
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        clean_k = k
        while "._orig_mod." in clean_k:
            clean_k = clean_k.replace("._orig_mod.", ".")
        while clean_k.startswith("_orig_mod."):
            clean_k = clean_k[len("_orig_mod.") :]
        out[clean_k] = v
    return out


def build_stripped_cpu_state_dict(
    model: nn.Module,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Detach model state_dict to CPU and strip torch.compile '._orig_mod.' wrappers.

    Never deep-copies the model onto TPU HBM. Handles arbitrarily nested wrappers
    (e.g., whole_lm OptimizedModule plus compiled vision layers) and fails loudly on
    key collisions or any surviving '_orig_mod' marker.
    """
    out: dict[str, torch.Tensor] = {}
    for raw_k, v in model.state_dict().items():
        clean_k = raw_k
        while "._orig_mod." in clean_k:
            clean_k = clean_k.replace("._orig_mod.", ".")
        while clean_k.startswith("_orig_mod."):
            clean_k = clean_k[len("_orig_mod.") :]
        if "_orig_mod" in clean_k:
            raise ValueError(f"failed to strip _orig_mod from key {raw_k!r} -> {clean_k!r}")
        if clean_k in out:
            raise ValueError(f"key collision after stripping _orig_mod: {raw_k!r} -> {clean_k!r}")
        out[clean_k] = v.detach().to(device="cpu", dtype=dtype)
    return out


def verify_exact_reload_parity(
    expected_sd: dict[str, torch.Tensor],
    reloaded_sd: dict[str, torch.Tensor],
    max_tol: float = 0.0,
) -> dict[str, Any]:
    """Strict export reload verification: exact key set, zero _orig_mod, exact tensor parity."""
    bad_orig = [k for k in reloaded_sd if "_orig_mod" in k]
    if bad_orig:
        raise AssertionError(f"reloaded state dict contains _orig_mod keys: {bad_orig[:5]}")
    exp_keys = set(expected_sd.keys())
    rel_keys = set(reloaded_sd.keys())
    if exp_keys != rel_keys:
        missing = sorted(exp_keys - rel_keys)[:5]
        extra = sorted(rel_keys - exp_keys)[:5]
        raise AssertionError(
            f"reload key-set mismatch: expected={len(exp_keys)} reloaded={len(rel_keys)} "
            f"missing={missing} extra={extra}"
        )
    max_diff = 0.0
    for k in sorted(exp_keys):
        ve = expected_sd[k]
        vr = reloaded_sd[k]
        if tuple(ve.shape) != tuple(vr.shape):
            raise AssertionError(f"reload shape mismatch on {k}: {tuple(ve.shape)} vs {tuple(vr.shape)}")
        ve_f = ve.detach().cpu().float()
        vr_f = vr.detach().cpu().float()
        if not bool(torch.isfinite(ve_f).all().item()) or not bool(torch.isfinite(vr_f).all().item()):
            raise AssertionError(
                f"export reload parity FAILED: non-finite tensor values on {k} "
                f"(expected_finite={bool(torch.isfinite(ve_f).all().item())}, "
                f"reloaded_finite={bool(torch.isfinite(vr_f).all().item())})"
            )
        diff_t = (ve_f - vr_f).abs()
        diff = float(diff_t.max().item()) if diff_t.numel() > 0 else 0.0
        if not (diff == diff) or diff == float("inf"):
            raise AssertionError(f"export reload parity FAILED: non-finite diff on {k}: {diff}")
        if diff > max_diff:
            max_diff = diff
    passed = max_diff <= float(max_tol)
    if not passed:
        raise AssertionError(f"export reload parity FAILED: max_abs_diff={max_diff} > tol={max_tol}")
    return {"checked": True, "num_keys": len(exp_keys), "max_abs_diff": max_diff, "passed": True}


def export_stage_a_v2_bundle(
    base_model: Any,
    action_head: ExecutionerActionHeads,
    cfg: ExecutionerConfig,
    out_dir: Path,
    processor: Any | None = None,
    simcc_head: SimCCAuxHead | None = None,
    motor_hist_enc: MotorHistoryEncoder | None = None,
    meta: dict[str, Any] | None = None,
    verify_reload: bool = True,
    reload_fn: Callable[[Path], dict[str, torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Export HF merged_lfm3_vl_2b + action_heads.fp16.safetensors + C-compatible head_config.json.

    - NEVER deep-copies base_model onto TPU HBM: builds stripped_cpu_sd directly on CPU,
      verifying zero '_orig_mod' keys and no key collisions.
    - Unwraps OptimizedModule (_orig_mod) before calling save_pretrained(..., state_dict=stripped_cpu_sd).
    - Strict reload parity: exact key-set equality, zero '_orig_mod' keys, max_abs_diff == 0.0.
    - Always includes motor_hist_enc.* inside action_heads.fp16.safetensors and writes
      integer-only head_config.json compatible with runtime/action_heads.c.
    """
    from safetensors.torch import save_file  # type: ignore
    import uuid

    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir.parent / f".{out_dir.name}.staging_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    merged_dir = stage_dir / "merged_lfm3_vl_2b"
    merged_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Zero TPU HBM deepcopy: detach directly to CPU and strip torch.compile '._orig_mod.' wrappers.
        stripped_cpu_sd = build_stripped_cpu_state_dict(base_model, dtype=torch.bfloat16)
        target_model = getattr(base_model, "_orig_mod", base_model)
        used_hf_save = False
        reload_parity: dict[str, Any] = {"checked": False, "num_keys": len(stripped_cpu_sd), "max_abs_diff": None, "passed": None}

        if hasattr(target_model, "save_pretrained") and hasattr(target_model, "config") and target_model.config is not None:
            target_model.save_pretrained(str(merged_dir), safe_serialization=True, state_dict=stripped_cpu_sd)
            # Copy any trust_remote_code modeling *.py files bundled with the model module directory.
            mod_file = getattr(sys.modules.get(target_model.__class__.__module__), "__file__", None)
            if mod_file:
                src_dir = Path(mod_file).resolve().parent
                for pyf in src_dir.glob("*.py"):
                    dst = merged_dir / pyf.name
                    if not dst.exists():
                        shutil.copy2(pyf, dst)
            if processor is not None:
                processor.save_pretrained(str(merged_dir))
            used_hf_save = True
            if verify_reload:
                if reload_fn is not None:
                    reloaded_sd = reload_fn(merged_dir)
                else:
                    from transformers import AutoModelForImageTextToText  # type: ignore
                    reloaded = AutoModelForImageTextToText.from_pretrained(
                        str(merged_dir), trust_remote_code=True, dtype=torch.bfloat16
                    )
                    reloaded_sd = reloaded.state_dict()
                reload_parity = verify_exact_reload_parity(stripped_cpu_sd, reloaded_sd, max_tol=0.0)
        else:
            # Deduplicate shared-storage (tied) tensors for mock / raw safetensors fallback.
            seen_ptrs: set[int] = set()
            dedup_sd: dict[str, torch.Tensor] = {}
            for k, v in stripped_cpu_sd.items():
                ptr = int(v.data_ptr())
                if ptr in seen_ptrs:
                    continue
                seen_ptrs.add(ptr)
                dedup_sd[k] = v.contiguous()
            save_file(dedup_sd, str(merged_dir / "model.safetensors"))
            if processor is not None:
                processor.save_pretrained(str(merged_dir))
            if verify_reload and reload_fn is not None:
                reloaded_sd = reload_fn(merged_dir)
                reload_parity = verify_exact_reload_parity(stripped_cpu_sd, reloaded_sd, max_tol=0.0)

        # Build unified action_heads.fp16.safetensors WITH motor_hist_enc.* AND head_step1.*
        mh_mod = motor_hist_enc if motor_hist_enc is not None else MotorHistoryEncoder(cfg.motor_hist_dim, cfg.d_model)
        head_sd: dict[str, torch.Tensor] = {}
        for k, v in mh_mod.state_dict().items():
            head_sd[f"motor_hist_enc.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
        for k, v in action_head.state_dict().items():
            head_sd[f"head_step1.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
        head_sd = strip_orig_mod_prefix(head_sd)

        heads_path = stage_dir / "action_heads.fp16.safetensors"
        save_file(head_sd, str(heads_path))
        heads_written_to_disk = heads_path.exists() and heads_path.stat().st_size > 0 and getattr(save_file, "__module__", "").startswith("safetensors")

        c_cfg = build_c_compatible_head_config(cfg)
        cfg_path = stage_dir / "head_config.json"
        cfg_path.write_text(json.dumps(c_cfg, indent=2), encoding="utf-8")

        if simcc_head is not None:
            torch.save({k: v.detach().cpu().to(torch.float16) for k, v in simcc_head.state_dict().items()}, stage_dir / "simcc_aux_head.fp16.pt")

        final_merged_dir = out_dir / "merged_lfm3_vl_2b"
        final_heads_path = out_dir / "action_heads.fp16.safetensors"
        final_cfg_path = out_dir / "head_config.json"
        report = {
            "mode": "stage_a_v2_fullparam_export",
            "used_hf_save_pretrained": used_hf_save,
            "reload_parity": reload_parity,
            "merged_dir": str(final_merged_dir),
            "model_tensors": len(stripped_cpu_sd),
            "action_heads_path": str(final_heads_path),
            "action_head_tensors": len(head_sd),
            "has_motor_hist_enc": any(k.startswith("motor_hist_enc.") for k in head_sd),
            "head_config_path": str(final_cfg_path),
            "meta": meta or {},
        }
        (stage_dir / "merge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        # Atomically promote staged bundle to out_dir (preserving previous bundle on any failure).
        backup_dir: Path | None = None
        if out_dir.exists():
            backup_dir = out_dir.parent / f".{out_dir.name}.backup_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            out_dir.rename(backup_dir)
        try:
            stage_dir.rename(out_dir)
        except BaseException:
            if backup_dir is not None and backup_dir.exists() and not out_dir.exists():
                backup_dir.rename(out_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        if not heads_written_to_disk:
            save_file(head_sd, str(final_heads_path))
        return report
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def run_post_export_hook(cmd: str | None, merged_dir: Path) -> int | None:
    """Run optional reclaim-safe persistence hook immediately after merged_strict export."""
    if not cmd or not str(cmd).strip():
        return None
    env = dict(os.environ)
    env["EXECUTIONER_MERGED_DIR"] = str(merged_dir)
    print(f"[post-export] running hook with EXECUTIONER_MERGED_DIR={merged_dir}: {cmd}", flush=True)
    proc = subprocess.run(str(cmd), shell=True, env=env, check=False)
    print(f"[post-export] hook exited with rc={proc.returncode}", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"post-export hook failed (rc={proc.returncode}): {cmd}")
    return int(proc.returncode)


def _export_from_cpu_dicts(
    base_model: Any,
    base_cpu_sd: dict[str, torch.Tensor],
    head_cpu_sd: dict[str, torch.Tensor],
    ecfg: ExecutionerConfig,
    out_dir: Path,
    processor: Any,
    simcc_cpu_sd: dict[str, torch.Tensor] | None,
    motor_hist_enc: MotorHistoryEncoder,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Export directly from stripped CPU state dicts (zero _orig_mod, zero TPU HBM copy).

    Audit #3 P2-1: writes into a sibling staging directory (<out_dir>.tmp.<pid>) and swaps
    atomically so an interruption mid-write never corrupts an existing merged_strict dir.
    """
    from safetensors.torch import save_file  # type: ignore
    from transformers import AutoModelForImageTextToText  # type: ignore

    bad = [k for k in base_cpu_sd if "_orig_mod" in k]
    if bad:
        raise ValueError(f"base_cpu_sd still contains _orig_mod keys: {bad[:5]}")

    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir.parent / f"{out_dir.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        merged_dir = stage_dir / "merged_lfm3_vl_2b"
        merged_dir.mkdir(parents=True, exist_ok=True)
        target_model = getattr(base_model, "_orig_mod", base_model)
        target_model.save_pretrained(str(merged_dir), safe_serialization=True, state_dict=base_cpu_sd)

        mod_file = getattr(sys.modules.get(target_model.__class__.__module__), "__file__", None)
        if mod_file:
            src_dir = Path(mod_file).resolve().parent
            for pyf in src_dir.glob("*.py"):
                dst = merged_dir / pyf.name
                if not dst.exists():
                    shutil.copy2(pyf, dst)
        if processor is not None:
            processor.save_pretrained(str(merged_dir))

        reloaded = AutoModelForImageTextToText.from_pretrained(
            str(merged_dir), trust_remote_code=True, dtype=torch.bfloat16
        )
        reload_parity = verify_exact_reload_parity(base_cpu_sd, reloaded.state_dict(), max_tol=0.0)
        del reloaded

        head_sd: dict[str, torch.Tensor] = {}
        for k, v in motor_hist_enc.state_dict().items():
            head_sd[f"motor_hist_enc.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
        for k, v in head_cpu_sd.items():
            head_sd[f"head_step1.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
        head_sd = strip_orig_mod_prefix(head_sd)
        heads_path = stage_dir / "action_heads.fp16.safetensors"
        save_file(head_sd, str(heads_path))
        heads_written_to_disk = heads_path.exists() and heads_path.stat().st_size > 0 and getattr(save_file, "__module__", "").startswith("safetensors")

        c_cfg = build_c_compatible_head_config(ecfg)
        cfg_path = stage_dir / "head_config.json"
        cfg_path.write_text(json.dumps(c_cfg, indent=2), encoding="utf-8")
        if simcc_cpu_sd is not None:
            torch.save({k: v.detach().cpu().to(torch.float16) for k, v in simcc_cpu_sd.items()}, stage_dir / "simcc_aux_head.fp16.pt")

        final_merged_dir = out_dir / "merged_lfm3_vl_2b"
        final_heads_path = out_dir / "action_heads.fp16.safetensors"
        final_cfg_path = out_dir / "head_config.json"
        report = {
            "mode": "stage_a_v2_fullparam_export",
            "used_hf_save_pretrained": True,
            "reload_parity": reload_parity,
            "merged_dir": str(final_merged_dir),
            "model_tensors": len(base_cpu_sd),
            "action_heads_path": str(final_heads_path),
            "action_head_tensors": len(head_sd),
            "has_motor_hist_enc": any(k.startswith("motor_hist_enc.") for k in head_sd),
            "head_config_path": str(final_cfg_path),
            "meta": meta,
        }
        (stage_dir / "merge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        backup_dir: Path | None = None
        had_existing = out_dir.exists()
        if had_existing:
            backup_dir = out_dir.parent / f".{out_dir.name}.backup_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            os.replace(str(out_dir), str(backup_dir))
        try:
            os.replace(str(stage_dir), str(out_dir))
        except BaseException:
            if had_existing and backup_dir is not None and backup_dir.exists() and not out_dir.exists():
                os.replace(str(backup_dir), str(out_dir))
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
        return report
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise


