#!/usr/bin/env python3
"""Bit-identical check: patched train_executioner.py with use_uncertainty_cal=0
must produce exactly the same model outputs as the pre-patch backup.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

TRAINING_DIR = Path(__file__).resolve().parent.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

PATCHED = TRAINING_DIR / "train_executioner.py"
BACKUP = TRAINING_DIR / "train_executioner.py.bak_v12_16_pre"


def load_module(path: Path, name: str):
    source = path.read_text()
    mod = type(sys)(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def main() -> int:
    print("loading pre-patch backup...")
    pre = load_module(BACKUP, "train_executioner_pre_v12_16")
    print("loading patched version...")
    post = load_module(PATCHED, "train_executioner_post_v12_16")

    torch.manual_seed(20261223)
    failures = []

    configs = [
        ("base_no_present", 0, 0, 1),
        ("base_with_present", 0, 32, 1),
        ("base_multihead", 0, 0, 4),
        ("innerzoom_no_present", 1, 0, 1),
        ("innerzoom_with_present", 1, 32, 1),
        ("with_subpatch_offset", 0, 0, 1),  # also test v12_14 flag interaction
    ]

    for name, iz_enabled, present_hidden, num_heads in configs:
        kwargs = dict(
            d_model=256,
            pointer_dim=64,
            subpatch_hidden=128,
            present_hidden=present_hidden,
            pointer_num_heads=num_heads,
            innerzoom_enabled=iz_enabled,
        )
        if name == "with_subpatch_offset":
            kwargs["use_subpatch_offset"] = 1
            kwargs["subpatch_offset_hidden"] = 64

        cfg_pre = pre.ExecutionerConfig(**kwargs)
        cfg_post = post.ExecutionerConfig(**kwargs, use_uncertainty_cal=0)

        torch.manual_seed(42)
        model_pre = pre.ExecutionerActionHeads(cfg_pre)
        torch.manual_seed(42)
        model_post = post.ExecutionerActionHeads(cfg_post)

        model_pre.eval()
        model_post.eval()

        sd_pre = model_pre.state_dict()
        sd_post = model_post.state_dict()

        missing = set(sd_pre.keys()) - set(sd_post.keys())
        if missing:
            failures.append(f"{name}: missing keys: {missing}")

        param_diff = 0.0
        for k in sd_pre:
            if k in sd_post:
                d = (sd_pre[k].float() - sd_post[k].float()).abs().max().item()
                param_diff = max(param_diff, d)

        B, P, D = 4, 208, 256
        g = torch.Generator().manual_seed(123)
        act_hidden = torch.randn(B, D, generator=g)
        patch_tokens = torch.randn(B, P, D, generator=g)
        patch_mask = torch.ones(B, P, dtype=torch.bool)

        with torch.no_grad():
            out_pre = model_pre(act_hidden, patch_tokens, patch_mask=patch_mask, grid_hw=(13, 16))
            out_post = model_post(act_hidden, patch_tokens, patch_mask=patch_mask, grid_hw=(13, 16))

        forward_diff = 0.0
        for key in ["pointer_logits", "subpatch_xy", "pointer_attn", "unified_coords_norm1000"]:
            if key in out_pre and key in out_post:
                d = (out_pre[key].float() - out_post[key].float()).abs().max().item()
                forward_diff = max(forward_diff, d)

        # Verify no uncertainty keys in output when flag off
        unc_keys = [k for k in out_post if "p_hit" in k or "uncertainty" in k or "log_expected" in k]
        has_unc_keys = len(unc_keys) > 0

        status = "OK" if param_diff < 1e-10 and forward_diff < 1e-10 and not missing and not has_unc_keys else "DIFF"
        print(f"  [{status}] {name}: param_diff={param_diff:.2e} forward_diff={forward_diff:.2e} missing={len(missing)} unc_keys={len(unc_keys)}")

        if param_diff >= 1e-10 or forward_diff >= 1e-10 or missing or has_unc_keys:
            failures.append(f"{name}: param_diff={param_diff:.2e} forward_diff={forward_diff:.2e} missing={missing} unc_keys={unc_keys}")

    print()
    if failures:
        print(f"FAIL: {len(failures)} difference(s) found")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("PASS: all configurations bit-identical (use_uncertainty_cal=0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
