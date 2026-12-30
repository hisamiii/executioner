#!/usr/bin/env python3
"""Bit-identical check: patched train_executioner.py with use_subpatch_offset=0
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
BACKUP = TRAINING_DIR / "train_executioner.py.bak_v12_14_pre"


def load_module(path: Path, name: str):
    source = path.read_text()
    mod = type(sys)(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def main() -> int:
    print("loading pre-patch backup...")
    pre = load_module(BACKUP, "train_executioner_pre_v12_14")
    print("loading patched version...")
    post = load_module(PATCHED, "train_executioner_post_v12_14")

    torch.manual_seed(20261223)
    failures = []

    # Test configurations: (name, innerzoom_enabled, present_hidden, num_heads)
    configs = [
        ("base_no_present", 0, 0, 1),
        ("base_with_present", 0, 32, 1),
        ("base_multihead", 0, 0, 4),
        ("innerzoom_no_present", 1, 0, 1),
        ("innerzoom_with_present", 1, 32, 1),
    ]

    for name, iz_enabled, present_hidden, num_heads in configs:
        cfg_pre = pre.ExecutionerConfig(
            d_model=256,
            pointer_dim=64,
            subpatch_hidden=128,
            present_hidden=present_hidden,
            pointer_num_heads=num_heads,
            innerzoom_enabled=iz_enabled,
        )
        cfg_post = post.ExecutionerConfig(
            d_model=256,
            pointer_dim=64,
            subpatch_hidden=128,
            present_hidden=present_hidden,
            pointer_num_heads=num_heads,
            innerzoom_enabled=iz_enabled,
            use_subpatch_offset=0,  # flag OFF — must be bit-identical
        )

        torch.manual_seed(42)
        model_pre = pre.ExecutionerActionHeads(cfg_pre)
        torch.manual_seed(42)
        model_post = post.ExecutionerActionHeads(cfg_post)

        model_pre.eval()
        model_post.eval()

        # Compare state dicts (parameter shapes and values)
        sd_pre = model_pre.state_dict()
        sd_post = model_post.state_dict()

        # Check that all pre-patch keys exist in post-patch
        missing = set(sd_pre.keys()) - set(sd_post.keys())
        extra = set(sd_post.keys()) - set(sd_pre.keys())
        if missing:
            failures.append(f"{name}: missing keys in post: {missing}")
        # Extra keys are OK (they're the new subpatch_offset_head params, unused when flag off)

        # Compare common parameter values
        param_diff = 0.0
        for k in sd_pre:
            if k in sd_post:
                d = (sd_pre[k].float() - sd_post[k].float()).abs().max().item()
                param_diff = max(param_diff, d)

        # Forward pass comparison
        B, P, D = 4, 208, 256
        g = torch.Generator().manual_seed(123)
        act_hidden = torch.randn(B, D, generator=g)
        patch_tokens = torch.randn(B, P, D, generator=g)
        patch_mask = torch.ones(B, P, dtype=torch.bool)

        with torch.no_grad():
            out_pre = model_pre(act_hidden, patch_tokens, patch_mask=patch_mask, grid_hw=(13, 16))
            out_post = model_post(act_hidden, patch_tokens, patch_mask=patch_mask, grid_hw=(13, 16))

        # Compare outputs
        forward_diff = 0.0
        for key in ["pointer_logits", "subpatch_xy", "pointer_attn", "unified_coords_norm1000"]:
            if key in out_pre and key in out_post:
                d = (out_pre[key].float() - out_post[key].float()).abs().max().item()
                forward_diff = max(forward_diff, d)

        status = "OK" if param_diff < 1e-10 and forward_diff < 1e-10 and not missing else "DIFF"
        print(f"  [{status}] {name}: param_diff={param_diff:.2e} forward_diff={forward_diff:.2e} missing={len(missing)}")

        if param_diff >= 1e-10 or forward_diff >= 1e-10 or missing:
            failures.append(f"{name}: param_diff={param_diff:.2e} forward_diff={forward_diff:.2e} missing={missing}")

    print()
    if failures:
        print(f"FAIL: {len(failures)} difference(s) found")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("PASS: all configurations bit-identical (use_subpatch_offset=0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
