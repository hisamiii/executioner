#!/usr/bin/env python3
"""Bit-identical check: patched stage_a_grpo.py with use_aepo_adv_norm=False
must produce exactly the same output as the pre-patch backup.

Loads both versions as separate modules and compares compute_grpo_loss outputs
across a battery of test configurations.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

TRAINING_DIR = Path(__file__).resolve().parent.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))
PATCHED = TRAINING_DIR / "stage_a_grpo.py"
BACKUP = TRAINING_DIR / "stage_a_grpo.py.bak_v12_18_pre"


def load_module(path: Path, name: str):
    # Handle non-.py extensions by reading source and exec'ing
    source = path.read_text()
    mod = type(sys)(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(source, str(path), "exec"), mod.__dict__)
    return mod


def main() -> int:
    print("loading pre-patch backup...")
    pre = load_module(BACKUP, "stage_a_grpo_pre")
    print("loading patched version...")
    post = load_module(PATCHED, "stage_a_grpo_post")

    torch.manual_seed(20261223)
    B, G, P = 16, 8, 1008
    failures = []

    configs = [
        # (name, beta_kl, use_aepo, has_policy_logits, has_ref, has_valid_mask)
        ("basic_no_kl", 0.0, False, False, False, False),
        ("with_kl", 0.02, False, False, True, False),
        ("with_aepo", 0.0, True, True, False, False),
        ("with_aepo_and_kl", 0.02, True, True, True, False),
        ("with_valid_mask", 0.02, False, False, True, True),
        ("full_house", 0.02, True, True, True, True),
        ("kl_zero_ref_none", 0.0, False, False, False, True),
    ]

    for name, beta_kl, use_aepo, has_pl, has_ref, has_vm in configs:
        g = torch.Generator().manual_seed(20261223 + hash(name) % 1000)
        new_lp = torch.randn(B, G, generator=g, requires_grad=True)
        old_lp = torch.randn(B, G, generator=g)
        ref_lp = torch.randn(B, G, generator=g) if has_ref else None
        rewards = torch.rand(B, G, generator=g)
        # Add some degenerate groups
        rewards[:4] = 0.5
        valid_mask = (torch.rand(B, generator=g) > 0.2).float() if has_vm else None
        policy_logits = torch.randn(B, P, generator=g) if has_pl else None

        kwargs = dict(
            new_log_probs=new_lp,
            old_log_probs=old_lp,
            ref_log_probs=ref_lp,
            rewards=rewards,
            valid_mask=valid_mask,
            clip_eps=0.2,
            beta_kl=beta_kl,
            policy_logits=policy_logits,
            policy_tau=1.4,
            use_aepo=use_aepo,
            aepo_target_entropy_frac=0.20,
            aepo_entropy_coef=0.02,
            aepo_max_entropy_coef=0.08,
            aepo_neg_adv_boost=0.25,
        )

        # Pre-patch call (no v12_18 kwargs exist)
        try:
            loss_pre, parts_pre = pre.compute_grpo_loss(**kwargs)
        except Exception as e:
            print(f"  [{name}] PRE-PATCH ERROR: {e}")
            failures.append(f"{name}: pre-patch error: {e}")
            continue

        # Post-patch call with use_aepo_adv_norm=False (default)
        kwargs_post = {**kwargs, "use_aepo_adv_norm": False}
        # Clone new_lp for grad comparison
        new_lp_post = new_lp.detach().clone().requires_grad_(True)
        kwargs_post["new_log_probs"] = new_lp_post
        try:
            loss_post, parts_post = post.compute_grpo_loss(**kwargs_post)
        except Exception as e:
            print(f"  [{name}] POST-PATCH ERROR: {e}")
            failures.append(f"{name}: post-patch error: {e}")
            continue

        # Compare loss values
        loss_diff = abs(loss_pre.item() - loss_post.item())
        # Compare all parts
        parts_diff = 0.0
        for k in parts_pre:
            if k in parts_post:
                d = abs(parts_pre[k].item() - parts_post[k].item())
                parts_diff = max(parts_diff, d)
            else:
                failures.append(f"{name}: missing key {k} in post-patch parts")

        # Compare gradients
        loss_pre.backward()
        loss_post.backward()
        grad_diff = (new_lp.grad - new_lp_post.grad).abs().max().item() if new_lp.grad is not None else 0.0

        status = "OK" if loss_diff < 1e-10 and parts_diff < 1e-10 and grad_diff < 1e-10 else "DIFF"
        print(f"  [{status}] {name}: loss_diff={loss_diff:.2e} parts_diff={parts_diff:.2e} grad_diff={grad_diff:.2e}")

        if loss_diff >= 1e-10 or parts_diff >= 1e-10 or grad_diff >= 1e-10:
            failures.append(f"{name}: loss_diff={loss_diff:.2e} parts_diff={parts_diff:.2e} grad_diff={grad_diff:.2e}")

    print()
    if failures:
        print(f"FAIL: {len(failures)} difference(s) found")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("PASS: all configurations bit-identical (flag off)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
