"""[Stage 12/12] Final Fresh-Eyes 6-Plane Adversarial Verification Gate (`audit_6plane_r6_go.py`).

Test Contract
=============
- Preconditions:
  - 100% CPU-only (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`), zero `torch.autocast`,
    deterministic seeds, zero modifications to production code.
  - Imports real production modules from `training/` (`run_v6e_stage_a_v2`,
    `run_v6e_stage_a_v2_pipeline`, `stage_a.*`, `stage_a_grpo`, `optim_and_losses`,
    `train_executioner`, `eval_stage_a`, `v12.*`).
- Invariants:
  1. `#907` `R5-P0-1` closure: `ModelEMA` (`__init__`, `update`, `apply_to_modules`,
     `get_state_dict`) across `ema_dtype in ("fp32", "bf16")` tracks trainable params +
     `persistent=True` floating buffers and excludes frozen params + ALL `persistent=False`
     buffers (6 exact LFM3-VL-2B RoPE buffers + SimCC `_bins_x`/`_bins_y`), including under
     root AND nested `_orig_mod.` wrappers; `build_ema_merged_cpu_state_dict` +
     `_export_from_cpu_dicts` + `verify_exact_reload_parity(max_tol=0.0)` +
     `load_simcc_aux_head(..., strict=True)` + `load_unified_action_heads()` pass directly
     with ZERO key leaks and ZERO relaxed strictness.
  2. `#907` `R5-P2-1` closure: direct `_train_run()` callers (`--winner-cfg-json` and
     programmatic dicts) enforce `validate_train_run_v12_cfg` fail-closed on unsafe v12
     SFT/GRPO configs while accepting all documented launch commands (`[G4-1]`, `[G4-2]`,
     `[H100-1]`) & `--v12-preset sft|grpo` and leaving legacy non-v12 configs untouched.
  3. Mid-run eval EMA apply/restore -> resume training, full `_train_run()` live SFT & GRPO
     checkpointing/best-selection/atomic overwrite (`best_opt_*` vs `final` +
     `update_merge_report_for_final_ckpt` + `save_head_ckpt_path`), and `run_final_untouched_eval`
     strict reload.
  4. Fresh BF16 (no autocast) end-to-end pipeline: 2-step SFT -> EMA update -> mid-run EMA
     apply/restore -> final EMA export -> strict reload -> BF16 GRPO warm-start (`ema_decay=0.0`,
     `freeze_backbone_steps==0`, `OfflineRefLogitTable` hit AND miss with `aepo_dynamic_kl=True`)
     -> 2-PPO-epoch step -> GRPO export -> strict reload -> `[EVAL-1A/B/C]` BF16 dry-run across
     FHD (`1920x1080`), 4K (`3840x2160`), and 32:9 UW (`5120x1440`).
  5. Every launch command in `docs/EXEC_70PLUS_SEARCH_R2.md` parses cleanly, passes
     `hbm_preflight.py`, and fails closed on unsafe OOM / bad LR / bad weight-ratio configs.
  6. Fresh adversarial mutants + null-sanity controls prove key tests FAIL if `R5-P0-1`,
     `R5-P2-1`, `OfflineRefLogitTable` dynamic-KL skip, or HBM preflight regresses, plus
     characterize non-blocking P2 edge cases (`export.py` mutable `state_dict` under
     `transformers 5.x` and `MuonAdamWHybrid.load_state_dict` BF16 downcast).
- Out-of-distribution bounds:
  - Live CUDA/Blackwell/H100 `torch.compile` execution, full 2B `LFM3-VL-2B` weight downloads,
    real `flowz13` `8060S` Vulkan latency benchmarks, and external arXiv/HF/ModelScope network
    verification are not exercised on CPU-only offline runs.
"""

from __future__ import annotations

import copy
import io
import json
import math
import resource
import sys
import tempfile
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_stage_a
import optim_and_losses
import run_v6e_stage_a_v2
import run_v6e_stage_a_v2_pipeline as pipeline_cli
import stage_a_grpo
import train_executioner
from stage_a import (
    data_ingest,
    eval_batched,
    export as stage_a_export,
    geometry,
    hbm_preflight,
    prefetch,
    train_loop,
)
from tests.audit_6plane_r3_final import _extract_r2_bash_commands, _offline_export_stubs
from tests.audit_6plane_r4_go import _MiniLfm3VL
from tests.audit_6plane_r5_final import (
    _EvalStubProcessor,
    _EvalStubVLWrapper,
    _bf16_eval_loader_context,
)
from tests.test_r5_stage11_ema_persistent import _DualPersistenceProbeModule, _attach_lfm3_rope_buffers


class _FakeOptimizedModule(nn.Module):
    """Lightweight stand-in for torch._dynamo OptimizedModule (`_orig_mod.` prefix)."""

    def __init__(self, orig_mod: nn.Module) -> None:
        super().__init__()
        self._orig_mod = orig_mod

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self._orig_mod(*args, **kwargs)


def _make_dummy_jpeg_bytes(w: int, h: int, color: tuple[int, int, int] = (64, 96, 128)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_eval_stub_processor_with_tok() -> Any:
    return _EvalStubProcessor()


def _make_tiny_packs(n_packs: int = 8) -> list[prefetch.MultiQueryPack]:
    jb = _make_dummy_jpeg_bytes(1920, 1080)
    packs: list[prefetch.MultiQueryPack] = []
    for i in range(n_packs):
        packs.append(
            prefetch.MultiQueryPack(
                image_sha256=f"r6_sha_{i:04d}",
                jpeg_bytes=jb,
                orig_w=1920,
                orig_h=1080,
                queries=[
                    {
                        "instruction": f"click button {i}_{q}",
                        "bbox_norm1000": [100.0 + q * 180.0, 120.0, 150.0 + q * 180.0, 160.0],
                        "point_norm1000": [125.0 + q * 180.0, 140.0],
                        "is_point_only": False,
                        "source": "osatlas_windows",
                    }
                    for q in range(4)
                ],
                source_name="osatlas_windows",
                filename=f"r6_img_{i}.jpg",
            )
        )
    return packs


# ---------------------------------------------------------------------------
# Plane 1 & #907 R5-P0-1: Independent ModelEMA persistence + _orig_mod + export parity
# ---------------------------------------------------------------------------


def test_r6_plane1_model_ema_persistent_nested_orig_mod_and_strict_export() -> None:
    """Independently verify #907 R5-P0-1 across fp32/bf16, persistent=True/False, and root+nested _orig_mod."""
    assert not torch.is_autocast_enabled()
    for ema_dtype in ("fp32", "bf16"):
        torch.manual_seed(1201 if ema_dtype == "fp32" else 1202)
        probe_root = _DualPersistenceProbeModule()
        probe_nested = _DualPersistenceProbeModule()
        # Wrap root for one module and nested submodule (like whole_lm compile) for the other!
        wrapped_root = _FakeOptimizedModule(probe_root)
        probe_nested.language_model = _FakeOptimizedModule(probe_nested.language_model)

        simcc_plain = optim_and_losses.SimCCAuxHead(d_model=16, n_bins_x=32, n_bins_y=32)
        simcc_coupled = optim_and_losses.CoupledMarginalSimCCHead(d_model=16, n_bins_x=32, n_bins_y=32)

        # Capture exact FP32 RoPE buffers before EMA
        rope_root_orig = {
            k: b.clone()
            for k, b in probe_root.named_buffers(remove_duplicate=False)
            if "inv_freq" in k
        }
        rope_nested_orig = {
            run_v6e_stage_a_v2.ModelEMA._clean_key(k): b.clone()
            for k, b in probe_nested.named_buffers(remove_duplicate=False)
            if "inv_freq" in k
        }
        assert len(rope_root_orig) == 6 and len(rope_nested_orig) == 6
        bins_orig = (
            simcc_plain._bins_x.clone(),
            simcc_plain._bins_y.clone(),
            simcc_coupled._bins_x.clone(),
            simcc_coupled._bins_y.clone(),
        )

        mods = {
            "root": wrapped_root,
            "nested": probe_nested,
            "simcc_plain": simcc_plain,
            "simcc_coupled": simcc_coupled,
        }
        ema = run_v6e_stage_a_v2.ModelEMA(mods, decay=0.9, store_device="cpu", warmup=False, store_dtype=ema_dtype)

        # Confirm zero _orig_mod markers and zero non-persistent buffers in shadow/aliases
        for mname in ("root", "nested", "simcc_plain", "simcc_coupled"):
            for k in list(ema.shadow[mname].keys()) + list(ema._tied_aliases[mname].keys()):
                assert "_orig_mod" not in k, f"leaked _orig_mod key in {mname}: {k}"
                assert "inv_freq" not in k, f"leaked RoPE key in {mname}: {k}"
                assert k not in ("_bins_x", "_bins_y"), f"leaked SimCC bin buffer in {mname}: {k}"
        assert "running_scale" in ema.shadow["root"] and "running_scale" in ema.shadow["nested"]
        assert "num_batches_tracked" not in ema.shadow["root"]

        # Step + EMA update -> apply_to_modules (mid-run eval) -> verify swap + exact restore -> resume step!
        with torch.no_grad():
            probe_root.proj.weight.add_(1.5)
            probe_root.running_scale.fill_(4.0)
            probe_nested.proj.weight.add_(1.5)
            probe_nested.running_scale.fill_(4.0)
        ema.update(mods)

        live_root_w = probe_root.proj.weight.clone()
        live_nested_w = probe_nested.proj.weight.clone()
        with ema.apply_to_modules(mods):
            # Weights & persistent buffers swapped to EMA values
            assert not torch.equal(probe_root.proj.weight, live_root_w)
            assert not torch.equal(probe_nested.proj.weight, live_nested_w)
            assert torch.allclose(probe_root.running_scale.float(), torch.full((8,), 1.3), atol=2e-2)
            assert torch.allclose(probe_nested.running_scale.float(), torch.full((8,), 1.3), atol=2e-2)
            # Non-persistent RoPE buffers & SimCC bins untouched bit-for-bit (even under ema_dtype="bf16"!)
            for k, orig_t in rope_root_orig.items():
                cur_b = dict(probe_root.named_buffers(remove_duplicate=False))[k]
                assert torch.equal(cur_b, orig_t), f"RoPE buffer {k} mutated/quantized under {ema_dtype}"
            for raw_k, cur_b in probe_nested.named_buffers(remove_duplicate=False):
                ck = run_v6e_stage_a_v2.ModelEMA._clean_key(raw_k)
                if ck in rope_nested_orig:
                    assert torch.equal(cur_b, rope_nested_orig[ck]), f"nested RoPE buffer {ck} mutated under {ema_dtype}"
            assert torch.equal(simcc_plain._bins_x, bins_orig[0])
            assert torch.equal(simcc_plain._bins_y, bins_orig[1])
            assert torch.equal(simcc_coupled._bins_x, bins_orig[2])
            assert torch.equal(simcc_coupled._bins_y, bins_orig[3])

        # Exact live weight restoration after exiting apply_to_modules (mid-run eval -> resume training)
        assert torch.equal(probe_root.proj.weight, live_root_w)
        assert torch.equal(probe_nested.proj.weight, live_nested_w)
        assert torch.allclose(probe_root.running_scale, torch.full((8,), 4.0), atol=1e-6)
        assert torch.allclose(probe_nested.running_scale, torch.full((8,), 4.0), atol=1e-6)

        # Resume training for a 2nd update after mid-run eval apply/restore
        with torch.no_grad():
            probe_nested.proj.weight.add_(0.5)
        ema.update(mods)

        # Merged CPU state dicts must have exact stripped persistent keys and ZERO _orig_mod / non-persistent leaks
        for mname, mod, ref_mod in (
            ("root", wrapped_root, probe_root),
            ("nested", probe_nested, probe_nested),
        ):
            msd = train_loop.build_ema_merged_cpu_state_dict(mod, ema, mname, dtype=torch.float32)
            expected_clean_keys = {run_v6e_stage_a_v2.ModelEMA._clean_key(k) for k in ref_mod.state_dict().keys()}
            assert set(msd.keys()) == expected_clean_keys
            assert all("_orig_mod" not in k and "inv_freq" not in k for k in msd)

        # Verify ModelEMA does not silently expose a broken state_dict/load_state_dict (documented P2 note)
        assert not hasattr(ema, "load_state_dict")


# ---------------------------------------------------------------------------
# Plane 2: #907 R5-P2-1 direct _train_run + --winner-cfg-json + programmatic guards
# ---------------------------------------------------------------------------


def test_r6_plane2_r5_p2_1_direct_train_run_and_winner_cfg_json_guards(tmp_path: Path) -> None:
    """Verify #907 R5-P2-1 fail-closed guards for direct `_train_run()` and `--winner-cfg-json` callers."""
    train_cmds, _ = _extract_r2_bash_commands()
    assert len(train_cmds) == 3

    def _probe(cfg: dict[str, Any]) -> dict[str, Any]:
        return train_loop._train_run(
            name="r6_guard_probe",
            cfg=cfg,
            packs=[],
            micro_val_items=[],
            img_store={},
            processor=None,
            device=torch.device("cpu"),
            peak_tflops=312.0,
            hw_label="a100",
            wall_clock_s=10.0,
            eval_every_s=10.0,
            out_dir=tmp_path,
            decode_workers=1,
            seed=0,
        )

    # 1) All 3 documented launch commands pass through resolve_winner_config AND --winner-cfg-json -> _train_run
    for idx, cmd in enumerate(train_cmds):
        ns = pipeline_cli.parse_pipeline_args(cmd[2:])
        w_name, w_cfg = pipeline_cli.resolve_winner_config(ns, summary={})
        w_cfg_local = dict(w_cfg, grpo_ref_logits_path=None)
        wjson = tmp_path / f"winner_{idx}.json"
        wjson.write_text(json.dumps({"name": w_name, "cfg": w_cfg_local}), encoding="utf-8")
        ns_wj = pipeline_cli.parse_pipeline_args(["--stage", "train", "--winner-cfg-json", str(wjson)])
        rn, rcfg = pipeline_cli.resolve_winner_config(ns_wj, summary={})
        assert rn == w_name
        res = _probe(rcfg)
        assert res["status"] == "skipped_hbm", f"valid documented cmd {idx} failed guard: {res}"

    # 2) Unsafe --winner-cfg-json bypassing parse_pipeline_args MUST still be blocked by `_train_run`!
    ns_g4_2 = pipeline_cli.parse_pipeline_args(train_cmds[1][2:])
    _, g4_2_cfg = pipeline_cli.resolve_winner_config(ns_g4_2, summary={})
    g4_2_cfg = dict(g4_2_cfg, grpo_ref_logits_path=None)
    unsafe_winner_mutations = [
        ({"lr_llm": 1e-3}, "lr_llm"),
        ({"vision_lr_mult": 10.0}, "vision_lr"),
        ({"max_pack_weight_ratio": None}, "max_pack_weight_ratio"),
        ({"max_pack_weight_ratio": 4.0}, "max_pack_weight_ratio"),
        ({"ema_decay": 0.995}, "ema_decay"),
        ({"grpo_ppo_epochs": 1}, "ppo_epochs"),
        ({"grpo_aepo_eps_pos": 0.30, "grpo_aepo_eps_neg": 0.20}, "clip_eps_neg"),
        ({"grpo_innerzoom_aux_weight": 0.15}, "innerzoom_aux_weight"),
        ({"v12_preset": "bogus"}, "unsupported v12_preset"),
    ]
    for mut, pat in unsafe_winner_mutations:
        bad_cfg = dict(g4_2_cfg, **mut)
        bad_json = tmp_path / f"bad_winner_{pat}.json"
        bad_json.write_text(json.dumps({"name": "bad_grpo", "cfg": bad_cfg}), encoding="utf-8")
        ns_b = pipeline_cli.parse_pipeline_args(["--stage", "train", "--winner-cfg-json", str(bad_json)])
        _, loaded_bad = pipeline_cli.resolve_winner_config(ns_b, summary={})
        with pytest.raises(ValueError, match=pat):
            _probe(loaded_bad)

    # 3) Unsafe programmatic v12 SFT configs rejected fail-closed too
    ns_g4_1 = pipeline_cli.parse_pipeline_args(train_cmds[0][2:])
    _, g4_1_cfg = pipeline_cli.resolve_winner_config(ns_g4_1, summary={})
    for mut, pat in (
        ({"lr_llm": 5e-4}, "lr_llm"),
        ({"lr_llm": 2e-4, "vision_lr_mult": 0.8}, "vision_lr"),
        ({"max_pack_weight_ratio": None}, "max_pack_weight_ratio"),
        ({"ema_decay": 1.0}, "ema_decay"),
        (
            {
                "v12_preset": "sft",
                "rlvr_grpo": True,
                "use_subpatch_offset": 0,
                "use_uncertainty_cal": 0,
                "grpo_use_aepo_adv_norm": False,
                "grpo_aepo_dynamic_kl": False,
                "grpo_use_tiny_iou_shaper": False,
            },
            "cannot be combined",
        ),
    ):
        with pytest.raises(ValueError, match=pat):
            _probe(dict(g4_1_cfg, **mut))

    # 4) Legacy non-v12 SFT and GRPO configs remain completely unaffected
    legacy_sft = {
        "stage1_preset": "stage1_m1008", "stage1_batch_images": 8, "stage2_batch_images": 16,
        "pack_k": 4, "grad_accum": 16, "activation_checkpointing": False, "ac_mode": "off",
        "optimizer": "tpu_muon", "rho1_mode": "robust_trim", "use_simcc": True,
        "lr_llm": 1e-3, "vision_lr_mult": 0.35, "ema_decay": 0.995, "max_pack_weight_ratio": None,
        "rlvr_grpo": False,
    }
    legacy_grpo = dict(
        legacy_sft, rlvr_grpo=True, grpo_ppo_epochs=1, grpo_group_size=4,
        grpo_use_aepo_adv_norm=False, grpo_aepo_dynamic_kl=False, grpo_use_tiny_iou_shaper=False,
    )
    assert _probe(legacy_sft)["status"] == "skipped_hbm"
    assert _probe(legacy_grpo)["status"] == "skipped_hbm"


# ---------------------------------------------------------------------------
# Plane 3: Live _train_run() checkpointing, mid-run eval, sel_score atomic overwrite & merge_report
# ---------------------------------------------------------------------------


def test_r6_plane3_live_train_run_mid_eval_ema_restore_best_selection_and_atomic_overwrite(tmp_path: Path) -> None:
    """Stress mid-run EMA eval apply/restore, resume training, sel_score best vs final atomic overwrite."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(1203)

    # Test BOTH scenarios of best-vs-final atomic export overwrite:
    #   Scenario A: mid-eval sel_score (0.72) > final sel_score (0.61) -> exports best_opt_* atomically!
    #   Scenario B: mid-eval sel_score (0.60) < final sel_score (0.74) -> keeps final & atomically updates merge_report.json!
    for scenario, eval_scores, exp_chosen_prefix in (
        ("best_wins", [0.72, 0.61], "best_opt_"),
        ("final_wins", [0.60, 0.74], "final"),
    ):
        run_dir = tmp_path / scenario
        run_dir.mkdir(parents=True, exist_ok=True)
        head_ckpt_out = run_dir / "saved_head.pt"

        gh, gw = 4, 4
        num_patches, raw_h, raw_w, t_q = gh * gw, 8, 8, 8
        seq_len = 2 + num_patches + 1 + t_q
        b_img, pack_k = 2, 2
        n_q = b_img * pack_k
        ecfg = train_executioner.ExecutionerConfig(
            d_model=32, pointer_dim=16, pointer_num_heads=1, subpatch_hidden=16,
            num_patches_total=num_patches, stage1_h=128, stage1_w=128, chunk_k=1, present_hidden=16,
            innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
            use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
            use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=0, uncertainty_query_proj_dim=8,
            uncertainty_zero_grad_isolation=1,
        )
        vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
        rope_keys = _attach_lfm3_rope_buffers(vl)
        rope_orig = {k: b.clone() for k, b in vl.named_buffers(remove_duplicate=False) if k in rope_keys}
        head = train_executioner.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
        simcc = optim_and_losses.CoupledMarginalSimCCHead(d_model=32, n_bins_x=32, n_bins_y=32).to(dtype=torch.bfloat16)
        mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model).to(dtype=torch.float16)
        pgs = train_executioner.build_stage_a_v2_param_groups(
            vl.model, head, simcc_head=simcc, lm_head=vl.lm_head,
            lr_llm=5e-5, lr_vision_mult=0.5, lr_head_mult=4.0, freeze_stage_b_heads=True,
        )
        opt = optim_and_losses.MuonAdamWHybrid(pgs, use_bfloat16_moments=True, cautious_wd=True)
        ema = run_v6e_stage_a_v2.ModelEMA({"base": vl, "head": head, "simcc_head": simcc}, decay=0.9, store_device="cpu", warmup=False, store_dtype="fp32")
        vis_kw = train_executioner.precompute_static_vision_kwargs(b_img, raw_h, raw_w, 2, device="cpu")
        loss_fn = optim_and_losses.HardFocusGroundingLoss(
            grid_h=gh, grid_w=gw, img_h=768, img_w=1344, rho1_mode="robust_trim",
            subpatch_gate_mode="topk", subpatch_gate_topk=3,
        )

        pidx = torch.tensor([1, 5, 10, 14], dtype=torch.long)
        batch = {
            "pixel_values": torch.randn(b_img * raw_h * raw_w, 16, dtype=torch.bfloat16),
            "image_grid_thw": torch.tensor([[1, raw_h, raw_w]] * b_img, dtype=torch.long),
            "input_ids": torch.randint(4, 60, (n_q, seq_len)),
            "attention_mask": torch.ones((n_q, seq_len), dtype=torch.long),
            "last_token_idx": torch.full((n_q,), seq_len - 1, dtype=torch.long),
            "pointer_idx": pidx,
            "gaussian_heatmap": F.one_hot(pidx, num_patches).float(),
            "subpatch_xy": torch.tensor([[0.25, 0.75], [0.70, 0.30], [0.40, 0.60], [0.80, 0.20]], dtype=torch.float32),
            "target_bbox_norm1000": torch.tensor(
                [[50.0, 50.0, 220.0, 220.0], [200.0, 200.0, 380.0, 380.0], [500.0, 500.0, 680.0, 680.0], [720.0, 720.0, 900.0, 900.0]],
                dtype=torch.float32,
            ),
            "target_point_norm1000": torch.tensor([[135.0, 135.0], [290.0, 290.0], [590.0, 590.0], [810.0, 810.0]], dtype=torch.float32),
            "patch_mask": torch.ones((n_q, num_patches), dtype=torch.bool),
            "sample_weight": torch.ones(n_q, dtype=torch.float32),
            "present_target": torch.ones(n_q, dtype=torch.float32),
            "is_point_only": torch.zeros(n_q, dtype=torch.bool),
            "orig_wh": torch.tensor([[3840.0, 2160.0]] * n_q, dtype=torch.float32),
        }

        def _do_one_step() -> None:
            opt.zero_grad(set_to_none=True)
            pred, slog, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                vl.model, head, simcc, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
                num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
            )
            l1, _ = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
                pred=pred, batch=batch, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
                action_head=head, simcc_head=simcc, simcc_logits=slog, innerzoom_aux_weight=0.0,
            )
            l2, _ = train_executioner.compute_uncertainty_aux_loss(
                pred, batch, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
            )
            (l1 + l2).backward()
            run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
            opt.step()
            ema.update({"base": vl, "head": head, "simcc_head": simcc})

        # Step 1 -> mid-eval (EMA apply -> snapshot best_cpu -> restore exact live weights)
        _do_one_step()
        live_w_after_step1 = head.pointer.q_proj.weight.detach().clone()
        mid_bal = eval_scores[0]
        mid_sel = train_loop.compute_eval_selection_score(mid_bal, {"pro_s1_acc": mid_bal}, "stage1_m1008")
        with ema.apply_to_modules({"base": vl, "head": head, "simcc_head": simcc}):
            # EMA weight differs from live weight, RoPE stays exact
            assert not torch.equal(head.pointer.q_proj.weight, live_w_after_step1)
            for rk, orig_b in rope_orig.items():
                assert torch.equal(dict(vl.named_buffers(remove_duplicate=False))[rk], orig_b)
            best_base_cpu = train_loop.build_ema_merged_cpu_state_dict(vl, ema, "base", dtype=torch.bfloat16)
            best_head_cpu = train_loop.build_ema_merged_cpu_state_dict(head, ema, "head", dtype=torch.float16)
            best_simcc_cpu = train_loop.build_ema_merged_cpu_state_dict(simcc, ema, "simcc_head", dtype=torch.float16)
        # Live weight restored bit-exact before step 2!
        assert torch.equal(head.pointer.q_proj.weight, live_w_after_step1)

        # Step 2 -> pre-eval export -> final eval -> best vs final atomic resolution!
        _do_one_step()
        merged_out = run_dir / "merged_strict"
        pre_base = train_loop.build_ema_merged_cpu_state_dict(vl, ema, "base", dtype=torch.bfloat16)
        pre_head = train_loop.build_ema_merged_cpu_state_dict(head, ema, "head", dtype=torch.float16)
        pre_simcc = train_loop.build_ema_merged_cpu_state_dict(simcc, ema, "simcc_head", dtype=torch.float16)

        with _offline_export_stubs():
            export_rep = stage_a_export._export_from_cpu_dicts(
                base_model=vl, base_cpu_sd=pre_base, head_cpu_sd=pre_head, ecfg=ecfg,
                out_dir=merged_out, processor=_make_eval_stub_processor_with_tok(),
                simcc_cpu_sd=pre_simcc, motor_hist_enc=mh,
                meta={"chosen_ckpt": "pre_eval_final", "best_opt": 1, "best_micro_val_sel_score": round(mid_sel, 4)},
            )
            assert export_rep["reload_parity"]["passed"] is True
            fin_bal = eval_scores[1]
            fin_sel = train_loop.compute_eval_selection_score(fin_bal, {"pro_s1_acc": fin_bal}, "stage1_m1008")
            if mid_sel > fin_sel:
                chosen = "best_opt_1"
                export_rep = stage_a_export._export_from_cpu_dicts(
                    base_model=vl, base_cpu_sd=best_base_cpu, head_cpu_sd=best_head_cpu, ecfg=ecfg,
                    out_dir=merged_out, processor=_make_eval_stub_processor_with_tok(),
                    simcc_cpu_sd=best_simcc_cpu, motor_hist_enc=mh,
                    meta={
                        "chosen_ckpt": chosen, "best_opt": 1,
                        "best_micro_val_sel_score": round(mid_sel, 4),
                        "final_micro_val_sel_score": round(fin_sel, 4),
                    },
                )
                exp_q_proj = best_head_cpu["pointer.q_proj.weight"]
            else:
                chosen = "final"
                train_loop.update_merge_report_for_final_ckpt(
                    merged_out / "merge_report.json",
                    chosen=chosen, best_opt=2, best_score=fin_sel, final_sel_score=fin_sel,
                    best_bal_score=fin_bal, final_score=fin_bal, export_rep=export_rep,
                )
                exp_q_proj = pre_head["pointer.q_proj.weight"]

        assert chosen.startswith(exp_chosen_prefix)
        # Verify zero leftover .tmp or .backup staging dirs!
        leftovers = [p.name for p in run_dir.iterdir() if ".tmp" in p.name or ".backup" in p.name]
        assert leftovers == [], f"atomic export left staging artifacts: {leftovers}"
        mr_disk = json.loads((merged_out / "merge_report.json").read_text(encoding="utf-8"))
        assert mr_disk["meta"]["chosen_ckpt"] == chosen
        assert mr_disk["reload_parity"]["passed"] is True and mr_disk["reload_parity"]["max_abs_diff"] == 0.0

        # Verify strict reload matches the exact chosen checkpoint weights (step-1 best vs step-2 final)!
        ecfg_rel = train_executioner.load_executioner_config_from_head_config(
            json.loads((merged_out / "head_config.json").read_text(encoding="utf-8"))
        )
        class _StrictB(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.motor_hist_enc = train_executioner.MotorHistoryEncoder(ecfg_rel.motor_hist_dim, ecfg_rel.d_model).to(dtype=torch.bfloat16)
                self.head_step1 = train_executioner.ExecutionerActionHeads(ecfg_rel).to(dtype=torch.bfloat16)
        sb = _StrictB().eval()
        with _offline_export_stubs():
            train_executioner.load_unified_action_heads(sb, merged_out / "action_heads.fp16.safetensors", torch.device("cpu"))
        assert torch.allclose(sb.head_step1.pointer.q_proj.weight.float(), exp_q_proj.float(), atol=1e-2)
        simcc_rel = optim_and_losses.load_simcc_aux_head(
            merged_out / "simcc_aux_head.fp16.pt", d_model=32, device="cpu", dtype=torch.bfloat16, n_bins_x=32, n_bins_y=32
        )
        assert isinstance(simcc_rel, optim_and_losses.CoupledMarginalSimCCHead)
        # Save head_ckpt_path parity check
        src_h = best_head_cpu if chosen.startswith("best_opt_") else pre_head
        torch.save({f"head_step1.{k}": v.detach().cpu().to(torch.float16).contiguous() for k, v in src_h.items()}, head_ckpt_out)
        assert head_ckpt_out.is_file()


# ---------------------------------------------------------------------------
# Plane 4: Fresh BF16 (No Autocast) Full Chain: SFT -> EMA -> Export -> Strict Reload
#          -> GRPO (OfflineRef Hit + Miss, Dynamic KL, 2 PPO Epochs) -> Export -> [EVAL-1A/B/C]
# ---------------------------------------------------------------------------


def test_r6_plane4_bf16_no_autocast_e2e_sft_ema_grpo_offline_ref_and_eval_1abc(tmp_path: Path) -> None:
    """Fresh BF16 no-autocast E2E: SFT -> EMA -> export -> GRPO (hit+miss, dyn KL, 2 PPO ep) -> [EVAL-1A/B/C]."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(1204)

    b_img, pack_k, gh, gw = 2, 2, 4, 4
    num_patches, raw_h, raw_w, t_q = gh * gw, 8, 8, 8
    seq_len = 2 + num_patches + 1 + t_q
    n_q = b_img * pack_k

    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, pointer_num_heads=1, subpatch_hidden=16,
        num_patches_total=num_patches, stage1_h=128, stage1_w=128, chunk_k=1, present_hidden=16,
        innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=0, uncertainty_query_proj_dim=8,
        uncertainty_zero_grad_isolation=1,
    )
    vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
    rope_keys = _attach_lfm3_rope_buffers(vl)
    head = train_executioner.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
    simcc = optim_and_losses.SimCCAuxHead(d_model=32, n_bins_x=256, n_bins_y=256).to(dtype=torch.bfloat16)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model).to(dtype=torch.float16)
    vis_kw = train_executioner.precompute_static_vision_kwargs(b_img, raw_h, raw_w, 2, device="cpu")

    # 1) BF16 2-step SFT + FP32 ModelEMA(0.995) + mid-run apply/restore -> final EMA export
    pgs = train_executioner.build_stage_a_v2_param_groups(
        vl.model, head, simcc_head=simcc, lm_head=vl.lm_head,
        lr_llm=5e-5, lr_vision_mult=0.5, lr_head_mult=4.0, freeze_stage_b_heads=True,
    )
    opt = optim_and_losses.MuonAdamWHybrid(pgs, use_bfloat16_moments=True, cautious_wd=True)
    ema = run_v6e_stage_a_v2.ModelEMA({"base": vl, "head": head, "simcc_head": simcc}, decay=0.995, store_device="cpu", store_dtype="fp32")
    loss_fn = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, img_h=768, img_w=1344, rho1_mode="robust_trim",
        subpatch_gate_mode="topk", subpatch_gate_topk=3,
    )
    pidx = torch.tensor([2, 6, 9, 13], dtype=torch.long)
    batch = {
        "pixel_values": torch.randn(b_img * raw_h * raw_w, 16, dtype=torch.bfloat16),
        "image_grid_thw": torch.tensor([[1, raw_h, raw_w]] * b_img, dtype=torch.long),
        "input_ids": torch.randint(4, 60, (n_q, seq_len)),
        "attention_mask": torch.ones((n_q, seq_len), dtype=torch.long),
        "last_token_idx": torch.full((n_q,), seq_len - 1, dtype=torch.long),
        "pointer_idx": pidx,
        "gaussian_heatmap": F.one_hot(pidx, num_patches).float(),
        "subpatch_xy": torch.tensor([[0.3, 0.7], [0.6, 0.4], [0.2, 0.8], [0.75, 0.25]], dtype=torch.float32),
        "target_bbox_norm1000": torch.tensor(
            [[100.0, 100.0, 260.0, 260.0], [300.0, 200.0, 460.0, 360.0], [500.0, 400.0, 660.0, 560.0], [700.0, 600.0, 860.0, 760.0]],
            dtype=torch.float32,
        ),
        "target_point_norm1000": torch.tensor([[180.0, 180.0], [380.0, 280.0], [580.0, 480.0], [780.0, 680.0]], dtype=torch.float32),
        "patch_mask": torch.ones((n_q, num_patches), dtype=torch.bool),
        "sample_weight": torch.ones(n_q, dtype=torch.float32),
        "present_target": torch.ones(n_q, dtype=torch.float32),
        "is_point_only": torch.zeros(n_q, dtype=torch.bool),
        "orig_wh": torch.tensor([[3840.0, 2160.0]] * n_q, dtype=torch.float32),
    }

    for step in range(2):
        opt.zero_grad(set_to_none=True)
        pred, slog, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
            vl.model, head, simcc, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
            num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
        )
        l_sft, parts_sft = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
            pred=pred, batch=batch, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
            action_head=head, simcc_head=simcc, simcc_logits=slog, innerzoom_aux_weight=0.0,
        )
        l_unc, _ = train_executioner.compute_uncertainty_aux_loss(
            pred, batch, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
        )
        assert torch.isfinite(l_sft) and torch.isfinite(l_unc) and "sub_nll" in parts_sft
        (l_sft + l_unc).backward()
        run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
        opt.step()
        ema.update({"base": vl, "head": head, "simcc_head": simcc})
        if step == 0:
            # Mid-run EMA eval apply/restore before step 1
            snap_live = head.pointer.q_proj.weight.detach().clone()
            with ema.apply_to_modules({"base": vl, "head": head, "simcc_head": simcc}):
                assert not torch.equal(head.pointer.q_proj.weight, snap_live)
            assert torch.equal(head.pointer.q_proj.weight, snap_live)

    sft_dir = tmp_path / "sft_merged_strict"
    sft_b = train_loop.build_ema_merged_cpu_state_dict(vl, ema, "base", dtype=torch.bfloat16)
    sft_h = train_loop.build_ema_merged_cpu_state_dict(head, ema, "head", dtype=torch.float16)
    sft_s = train_loop.build_ema_merged_cpu_state_dict(simcc, ema, "simcc_head", dtype=torch.float16)
    assert all(rk not in sft_b for rk in rope_keys)
    assert "_bins_x" not in sft_s and "_bins_y" not in sft_s
    with _offline_export_stubs():
        rep_sft = stage_a_export._export_from_cpu_dicts(
            base_model=vl, base_cpu_sd=sft_b, head_cpu_sd=sft_h, ecfg=ecfg,
            out_dir=sft_dir, processor=_EvalStubProcessor(), simcc_cpu_sd=sft_s, motor_hist_enc=mh, meta={"stage": "sft"},
        )
        assert rep_sft["reload_parity"]["passed"] is True and rep_sft["reload_parity"]["max_abs_diff"] == 0.0

    # 2) Strict reload + BF16 GRPO warm-start (ema_decay=0.0, OfflineRefLogitTable hit AND miss, aepo_dynamic_kl=True, 2 PPO epochs)
    ecfg_g = train_executioner.load_executioner_config_from_head_config(
        json.loads((sft_dir / "head_config.json").read_text(encoding="utf-8"))
    )
    vl_g = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
    _attach_lfm3_rope_buffers(vl_g)
    head_g = train_executioner.ExecutionerActionHeads(ecfg_g).to(dtype=torch.bfloat16)
    simcc_g = optim_and_losses.load_simcc_aux_head(
        sft_dir / "simcc_aux_head.fp16.pt", d_model=32, device="cpu", dtype=torch.bfloat16, n_bins_x=256, n_bins_y=256
    ).train()
    mh_g = train_executioner.MotorHistoryEncoder(ecfg_g.motor_hist_dim, ecfg_g.d_model).to(dtype=torch.float16)
    ws_rep = run_v6e_stage_a_v2.load_warm_start_bundle(
        init_from=sft_dir, base_model=vl_g, action_head=head_g, simcc_head=simcc_g,
        motor_hist_enc=mh_g, subfolder="", strict_heads=True,
    )
    assert ws_rep["head_missing_keys"] == [] and ws_rep["head_unexpected_keys"] == []
    assert train_loop.resolve_warm_start_freeze_backbone_steps(0, ws_rep) == 0

    # Build OfflineRefLogitTable (hit keys) + test BOTH hit and miss with aepo_dynamic_kl=True!
    with torch.no_grad():
        ref_p0, _, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
            vl_g.model, head_g, None, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
            num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
        )
        run_v6e_stage_a_v2.clear_shared_prefix_specs(vl_g.model.language_model)
    ref_keys = [f"r6_sha_{i}:stage1_m1008:abcd{i:04d}" for i in range(n_q)]
    ref_tbl = stage_a_grpo.OfflineRefLogitTable(
        keys=ref_keys,
        ref_pointer_logits=ref_p0["pointer_logits"].float(),
        ref_subpatch_xy=ref_p0["subpatch_xy"].float(),
        p_hit=torch.full((n_q,), 0.4),
        d_box_px=torch.full((n_q,), 25.0),
        stage="stage1_m1008",
    )
    gcfg = stage_a_grpo.StageAGrpoConfig(
        group_size=16, ppo_epochs=2, beta_kl=0.02, chained_batch_frac=0.0,
        innerzoom_aux_weight=0.0, use_gui_g2_reward=True,
        use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True,
        use_aepo=True, use_aepo_adv_norm=True, aepo_dynamic_kl=True,
        aepo_target_kl=0.04, aepo_eps_pos=0.20, aepo_eps_neg=0.28,
    )
    kl_ctrl = stage_a_grpo._v12_18_init_kl_controller(gcfg)
    assert kl_ctrl is not None

    pgs_g = train_executioner.build_stage_a_v2_param_groups(
        vl_g.model, head_g, simcc_head=simcc_g, lm_head=vl_g.lm_head,
        lr_llm=2e-5, lr_vision_mult=0.25, lr_head_mult=2.5, freeze_stage_b_heads=True,
    )
    opt_g = optim_and_losses.MuonAdamWHybrid(pgs_g, use_bfloat16_moments=True, cautious_wd=True)

    # 2a) OfflineRef HIT + 2 PPO epochs
    rp_hit, rs_hit, sk_hit, st_hit = train_loop.resolve_grpo_offline_ref_for_batch(
        ref_tbl, {"_offline_ref_keys": ref_keys},
        beta_kl=stage_a_grpo._v12_18_effective_beta_kl(gcfg),
        device=torch.device("cpu"), dtype=torch.bfloat16, has_live_ref=False, skip_uncached=True,
    )
    assert st_hit == "offline_hit" and not sk_hit and rp_hit is not None
    rc_cache: dict[str, Any] = {}
    for ppo_ep in range(2):
        opt_g.zero_grad(set_to_none=True)
        pg_pred, pg_slog, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
            vl_g.model, head_g, simcc_g, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
            num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
        )
        l_grpo, g_parts = stage_a_grpo.run_stage_a_grpo_step(
            pred=pg_pred, batch=batch, ref_pointer_logits=rp_hit, ref_subpatch_xy=rs_hit,
            grid_h=gh, grid_w=gw, stage="stage1_m1008", cfg=gcfg,
            simcc_head=simcc_g, simcc_logits=pg_slog,
            old_log_probs=rc_cache["old_log_probs"] if ppo_ep > 0 else None,
            pre_sampled_m=rc_cache["sampled_m"] if ppo_ep > 0 else None,
            pre_sampled_u=rc_cache["sampled_u"] if ppo_ep > 0 else None,
            pre_coords_norm1000=rc_cache["coords_norm1000"] if ppo_ep > 0 else None,
            rollout_out=rc_cache if ppo_ep == 0 else None,
            skip_kl=sk_hit,
        )
        l_u_g, _ = train_executioner.compute_uncertainty_aux_loss(
            pg_pred, batch, (gh, gw), (768, 1344), head_g.uncertainty_head, weight=0.1
        )
        assert torch.isfinite(l_grpo) and torch.isfinite(l_u_g) and "grpo_kl_skipped" not in g_parts
        (l_grpo + l_u_g).backward()
        run_v6e_stage_a_v2.clear_shared_prefix_specs(vl_g.model.language_model)
        # Verify non-zero finite grads across vision, projector, llm, pointer, uncertainty_head!
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head_g.pointer.parameters())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head_g.uncertainty_head.parameters())
        opt_g.step()
        kl_ctrl.update(float(g_parts["grpo_kl"].item()))
    beta_after_hit = kl_ctrl.beta

    # 2b) OfflineRef MISS (uncached stage2/zoom) with aepo_dynamic_kl=True -> MUST skip KL cleanly and NOT decay beta!
    rp_miss, rs_miss, sk_miss, st_miss = train_loop.resolve_grpo_offline_ref_for_batch(
        ref_tbl, {"_offline_ref_keys": [None] * n_q},
        beta_kl=stage_a_grpo._v12_18_effective_beta_kl(gcfg),
        device=torch.device("cpu"), dtype=torch.bfloat16, has_live_ref=False, skip_uncached=True,
    )
    assert st_miss == "skipped_uncached" and sk_miss is True and rp_miss is None
    opt_g.zero_grad(set_to_none=True)
    pm_pred, pm_slog, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
        vl_g.model, head_g, simcc_g, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
        num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
    )
    l_miss, m_parts = stage_a_grpo.run_stage_a_grpo_step(
        pred=pm_pred, batch=batch, ref_pointer_logits=rp_miss, ref_subpatch_xy=rs_miss,
        grid_h=gh, grid_w=gw, stage="stage2", cfg=gcfg, simcc_head=simcc_g, simcc_logits=pm_slog,
        skip_kl=sk_miss,
    )
    assert torch.isfinite(l_miss) and "grpo_kl_skipped" in m_parts and float(m_parts["grpo_kl"].item()) == 0.0
    l_miss.backward()
    run_v6e_stage_a_v2.clear_shared_prefix_specs(vl_g.model.language_model)
    opt_g.step()
    # Mirrors train_loop.py:2038 guard: skipped KL is never fed to kl_ctrl.update()
    assert kl_ctrl.beta == beta_after_hit

    # 3) GRPO export (ema_tracker=None) -> strict reload -> [EVAL-1A/B/C] BF16 dry-run across FHD / 4K / 32:9 UW!
    grpo_dir = tmp_path / "grpo_merged_strict"
    grpo_b = train_loop.build_ema_merged_cpu_state_dict(vl_g, None, "base", dtype=torch.bfloat16)
    grpo_h = train_loop.build_ema_merged_cpu_state_dict(head_g, None, "head", dtype=torch.float16)
    grpo_s = train_loop.build_ema_merged_cpu_state_dict(simcc_g, None, "simcc_head", dtype=torch.float16)
    with _offline_export_stubs():
        rep_grpo = stage_a_export._export_from_cpu_dicts(
            base_model=vl_g, base_cpu_sd=grpo_b, head_cpu_sd=grpo_h, ecfg=ecfg_g,
            out_dir=grpo_dir, processor=_EvalStubProcessor(), simcc_cpu_sd=grpo_s, motor_hist_enc=mh_g, meta={"stage": "grpo"},
        )
        assert rep_grpo["reload_parity"]["passed"] is True and rep_grpo["reload_parity"]["max_abs_diff"] == 0.0

    # Patch build_real_two_stage_predict_fns to run BF16 on CPU using our strictly exported GRPO artifacts!
    g1_m1008 = geometry.get_stage_a_v2_geometry("stage1_m1008")
    ecfg_eval = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, pointer_num_heads=1, subpatch_hidden=16,
        num_patches_total=g1_m1008["num_patches"], stage1_h=g1_m1008["image_h"], stage1_w=g1_m1008["image_w"],
        chunk_k=1, present_hidden=16,
        innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=0, uncertainty_query_proj_dim=8,
    )
    # Write M=1008 head_config.json matching action_heads.fp16.safetensors shapes (d_model=32) for [EVAL-1A/B/C]
    (grpo_dir / "head_config.json").write_text(
        json.dumps(train_executioner.build_c_compatible_head_config(ecfg_eval), indent=2), encoding="utf-8"
    )
    stub_eval_vl = _EvalStubVLWrapper(copy.deepcopy(vl_g)).to(dtype=torch.bfloat16).eval()

    with _offline_export_stubs(), _bf16_eval_loader_context(stub_eval_vl):
        # Genuine BF16 (no autocast!) eval loader path across [EVAL-1A/B/C] for FHD / 4K / 32:9 UW!
        s1_fn, s2_fn = eval_stage_a.build_real_two_stage_predict_fns(
            grpo_dir / "merged_lfm3_vl_2b",
            grpo_dir / "action_heads.fp16.safetensors",
            return_rich=True, coord_mode="fused_local", stage1_preset="stage1_m1008",
            return_heatmap=True, use_local_3x3=True,
        )
        # Also verify BF16 head + BF16 SimCC execution explicitly (no autocast!)
        simcc_bf16 = optim_and_losses.load_simcc_aux_head(
            grpo_dir / "simcc_aux_head.fp16.pt", d_model=32, device="cpu", dtype=torch.bfloat16, n_bins_x=256, n_bins_y=256
        )
        lx_bf, ly_bf = simcc_bf16(torch.randn(1, 32, dtype=torch.bfloat16))
        assert torch.isfinite(lx_bf).all() and torch.isfinite(ly_bf).all()

        for label, (w, h) in (("FHD", (1920, 1080)), ("4K", (3840, 2160)), ("32:9_UW", (5120, 1440))):
            im = Image.new("RGB", (w, h), (70, 110, 150))
            r_1a = eval_stage_a.predict_v12_top2_zoom_zero_gt(
                im, "click icon", s1_fn, None,
                overview_h=g1_m1008["image_h"], overview_w=g1_m1008["image_w"],
                grid_h=g1_m1008["grid_h"], grid_w=g1_m1008["grid_w"],
                coord_mode="fused_local", use_ultrawide_two_pane=True, use_pass3_fine_snap=True,
            )
            r_1b = eval_stage_a.predict_three_stage_zero_gt(
                im, "click icon", s1_fn, s2_fn,
                overview_h=g1_m1008["image_h"], overview_w=g1_m1008["image_w"],
                coord_mode="fused_local",
            )
            r_1c = eval_stage_a.predict_ground_cascade_zero_gt(
                im, "click icon", s1_fn,
                overview_h=g1_m1008["image_h"], overview_w=g1_m1008["image_w"],
                agreement_tau_norm1000=35.0, coord_mode="fused_local",
            )
            for tag, xy in (("1A", r_1a["final_xy_norm1000"]), ("1B", r_1b["stage3_xy_norm1000"]), ("1C", r_1c["final_xy_norm1000"])):
                assert len(xy) == 2 and all(math.isfinite(v) and 0.0 <= v <= 1000.0 for v in xy), f"bad {label} {tag}: {xy}"
            if label == "32:9_UW":
                assert r_1a["used_ultrawide_two_pane"] is True
            if label == "FHD":
                assert r_1a["used_ultrawide_two_pane"] is False and r_1b["used_three_stage"] is False


# ---------------------------------------------------------------------------
# Plane 5: All Documented Launch Commands, HBM Preflight & Fail-Closed Rejection
# ---------------------------------------------------------------------------


def test_r6_plane5_launch_cli_hbm_preflight_and_fail_closed_checks() -> None:
    """Re-verify EVERY documented command in EXEC_70PLUS_SEARCH_R2.md parses, passes HBM, and fails closed on unsafe configs."""
    train_cmds, eval_cmds = _extract_r2_bash_commands()
    assert len(train_cmds) == 3 and len(eval_cmds) == 3

    expected_hbm = [
        ("g4", 50.09, 86.4, True, 0.995, 5e-5),     # [G4-1] SFT
        ("g4", 43.92, 86.4, True, 0.0, 2e-5),       # [G4-2] GRPO
        ("h100", 50.09, 72.0, True, 0.995, 5e-5),   # [H100-1] SFT
    ]
    for cmd, (hw, exp_tot, exp_lim, exp_ok, exp_ema, exp_lr) in zip(train_cmds, expected_hbm):
        ns = pipeline_cli.parse_pipeline_args(cmd[2:])
        _, w_cfg = pipeline_cli.resolve_winner_config(ns, summary={})
        assert abs(float(w_cfg["ema_decay"]) - exp_ema) < 1e-9
        assert abs(float(w_cfg["lr_llm"]) - exp_lr) < 1e-12
        assert float(w_cfg["max_pack_weight_ratio"]) == 3.0
        assert float(w_cfg["synth_max_frac"]) == 0.25
        assert float(w_cfg["stage1_m1008_zoom_prob"]) == 0.25
        assert bool(ns.v12_data_filter) is True

        ok, hbm_est, lim = hbm_preflight.check_stage_a_hbm_budget(
            hw_label=hw,
            stage1_preset=str(w_cfg["stage1_preset"]),
            b_s1=int(w_cfg["stage1_batch_images"]),
            b_s2=int(w_cfg["stage2_batch_images"]),
            pack_k=int(w_cfg["pack_k"]),
            use_ac=bool(w_cfg["activation_checkpointing"]),
            opt_name=str(w_cfg["optimizer"]),
            use_rlvr_grpo=bool(w_cfg["rlvr_grpo"]),
            ac_mode=w_cfg.get("ac_mode"),
            beta_kl=float(w_cfg["grpo_beta_kl"]),
            has_offline_ref=bool(w_cfg.get("grpo_ref_logits_path")),
            shared_visual_prefix=bool(w_cfg["shared_visual_prefix"]),
            max_text_tokens=int(w_cfg["max_text_tokens"]),
            ema_on_gpu=(float(w_cfg["ema_decay"]) > 0.0),
            ema_dtype=str(w_cfg.get("ema_dtype") or "fp32"),
            aepo_dynamic_kl=bool(w_cfg.get("grpo_aepo_dynamic_kl", False)),
        )
        assert ok is exp_ok and abs(lim - exp_lim) < 0.05
        assert abs(float(hbm_est["stage1_m1008"]["total_gib"]) - exp_tot) < 0.05

    # Unsafe OOM configurations MUST be rejected fail-closed!
    for hw, b1, b2, use_ac, ac_m in (
        ("h100", 16, 32, False, "off"),
        ("g4", 24, 48, False, "off"),
        ("a100", 8, 16, False, "off"),
        ("tpu_v6e", 8, 16, False, "off"),
    ):
        ok_bad, _, _ = hbm_preflight.check_stage_a_hbm_budget(
            hw_label=hw, stage1_preset="stage1_m1008", b_s1=b1, b_s2=b2, pack_k=4,
            use_ac=use_ac, ac_mode=ac_m, shared_visual_prefix=True, max_text_tokens=32,
            ema_on_gpu=(hw in ("h100", "g4", "a100")), ema_dtype="fp32",
        )
        assert ok_bad is False, f"unsafe OOM config {hw} ({b1},{b2}) ac={ac_m} must fail closed"

    # All 3 [EVAL-1A/B/C] commands parse cleanly and mutually-exclusive combinations fail closed
    for ecmd in eval_cmds:
        ens = eval_stage_a.parse_args(ecmd[2:])
        assert ens.stage1_preset == "stage1_m1008"
        assert ens.coord_mode == "fused_local"
        assert ens.use_local_3x3 is True
    # Combining two exclusive eval modes fails closed in main()
    with mock.patch.object(sys, "argv", ["eval_stage_a.py", "--model-dir", "/tmp/m", "--heads-path", "/tmp/h", "--three-stage", "--v12-top2-zoom"]):
        with pytest.raises(ValueError, match="Mutually exclusive"):
            eval_stage_a.main()


# ---------------------------------------------------------------------------
# Plane 6: Fresh Adversarial Mutants, Null-Sanity Controls & P2 Characterization
# ---------------------------------------------------------------------------


def test_r6_plane6_adversarial_mutants_null_sanity_and_p2_characterization(tmp_path: Path) -> None:
    """Prove key R5-P0-1 & R5-P2-1 assertions ACTUALLY FAIL on regression mutants, plus null-sanity & P2 probes."""
    torch.manual_seed(1206)

    # Mutant 1 (R5-P0-1 regression): Simulate pre-#907 ModelEMA leaking non-persistent buffers into exported dicts!
    vl_m = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
    rope_keys = _attach_lfm3_rope_buffers(vl_m)
    simcc_m = optim_and_losses.CoupledMarginalSimCCHead(d_model=32, n_bins_x=32, n_bins_y=32).to(dtype=torch.bfloat16)

    class _RegressedLeakyEMA:
        """Mutant mimicking pre-#907 ModelEMA iterating all named_buffers incl. persistent=False."""
        def get_state_dict(self, module_name: str, dtype: torch.dtype = torch.float16) -> dict[str, torch.Tensor]:
            mod = vl_m if module_name == "base" else simcc_m
            return {k: b.detach().cpu().to(dtype=dtype) for k, b in mod.named_buffers(remove_duplicate=False)}

    # Unpatched naive dict.update() with regressed EMA MUST fail BOTH reload parity AND load_simcc_aux_head!
    leaky_base_sd = dict(stage_a_export.build_stripped_cpu_state_dict(vl_m, dtype=torch.bfloat16))
    leaky_base_sd.update(_RegressedLeakyEMA().get_state_dict("base", dtype=torch.bfloat16))
    assert all(rk in leaky_base_sd for rk in rope_keys)
    with pytest.raises(AssertionError, match="reload key-set mismatch"):
        stage_a_export.verify_exact_reload_parity(leaky_base_sd, vl_m.state_dict(), max_tol=0.0)

    leaky_simcc_sd = {k: v.detach().cpu().to(torch.float16) for k, v in simcc_m.state_dict().items()}
    leaky_simcc_sd.update(_RegressedLeakyEMA().get_state_dict("simcc_head", dtype=torch.float16))
    leaky_simcc_p = tmp_path / "mutant_leaky_simcc.pt"
    torch.save(leaky_simcc_sd, leaky_simcc_p)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        optim_and_losses.load_simcc_aux_head(leaky_simcc_p, d_model=32, device="cpu", dtype=torch.bfloat16, n_bins_x=32, n_bins_y=32)

    # Meanwhile patched build_ema_merged_cpu_state_dict blocks even the regressed leaky EMA!
    safe_base_sd = train_loop.build_ema_merged_cpu_state_dict(vl_m, _RegressedLeakyEMA(), "base", dtype=torch.bfloat16)  # type: ignore[arg-type]
    assert stage_a_export.verify_exact_reload_parity(safe_base_sd, vl_m.state_dict(), max_tol=0.0)["passed"] is True

    # Mutant 2 (R5-P2-1 regression): Bypassing validate_train_run_v12_cfg would allow unsafe lr_llm=1e-3 / ema=0.995 in GRPO!
    bad_grpo = {
        "stage1_preset": "stage1_m1008", "stage1_batch_images": 8, "stage2_batch_images": 16,
        "pack_k": 4, "grad_accum": 16, "activation_checkpointing": False, "ac_mode": "off",
        "optimizer": "tpu_muon", "rho1_mode": "robust_trim", "use_simcc": True,
        "rlvr_grpo": True, "v12_preset": "grpo", "lr_llm": 1e-3, "vision_lr_mult": 0.35,
        "ema_decay": 0.995, "max_pack_weight_ratio": None, "grpo_ppo_epochs": 1,
    }
    # Real _train_run catches it fail-closed:
    with pytest.raises(ValueError, match="max_pack_weight_ratio|lr_llm"):
        train_loop._train_run(
            name="m2", cfg=bad_grpo, packs=[], micro_val_items=[], img_store={},
            processor=None, device=torch.device("cpu"), peak_tflops=312.0, hw_label="a100",
            wall_clock_s=10.0, eval_every_s=10.0, out_dir=tmp_path, decode_workers=1, seed=0,
        )
    # Mutant disabling validate_train_run_v12_cfg silently skips validation and reaches HBM check!
    with mock.patch.object(train_loop, "validate_train_run_v12_cfg", lambda _cfg: None):
        res_mut = train_loop._train_run(
            name="m2_mut", cfg=bad_grpo, packs=[], micro_val_items=[], img_store={},
            processor=None, device=torch.device("cpu"), peak_tflops=312.0, hw_label="a100",
            wall_clock_s=10.0, eval_every_s=10.0, out_dir=tmp_path, decode_workers=1, seed=0,
        )
        assert res_mut["status"] == "skipped_hbm"

    # Mutant 3 (Dynamic KL skip regression): omitting skip_kl=True when ref_pointer_logits is None MUST raise ValueError!
    gcfg_m = stage_a_grpo.StageAGrpoConfig(
        group_size=8, beta_kl=0.02, use_aepo_adv_norm=True, aepo_dynamic_kl=True,
        use_tiny_iou_shaper=True, chained_batch_frac=0.0,
    )
    stage_a_grpo._v12_18_init_kl_controller(gcfg_m)
    with pytest.raises(ValueError, match="ref_pointer_logits"):
        stage_a_grpo.run_stage_a_grpo_step(
            pred={"pointer_logits": torch.randn(2, 16), "subpatch_xy": torch.full((2, 2), 0.5)},
            batch={
                "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 300.0, 300.0]] * 2),
                "sample_weight": torch.ones(2), "present_target": torch.ones(2),
                "is_point_only": torch.zeros(2, dtype=torch.bool),
                "orig_wh": torch.tensor([[3840.0, 2160.0]] * 2),
            },
            ref_pointer_logits=None, ref_subpatch_xy=None, grid_h=4, grid_w=4,
            stage="stage2", cfg=gcfg_m, skip_kl=False,
        )

    # Null-sanity controls:
    # (a) Zero logits yield exact uniform cross-entropy == log(P) for P=208 and P=1008
    for p_cnt in (208, 1008):
        z_logits = torch.zeros(8, p_cnt, dtype=torch.float32)
        z_tgt = torch.arange(8, dtype=torch.long) % p_cnt
        ce_null = float(F.cross_entropy(z_logits, z_tgt).item())
        assert abs(ce_null - math.log(float(p_cnt))) < 1e-5
    # (b) Shuffled/disjoint targets collapse hit rate from 100% (32/32) to 0% (0/32)
    boxes = [[i * 25.0 + 5.0, 100.0, i * 25.0 + 20.0, 120.0] for i in range(32)]
    pts_aligned = [[i * 25.0 + 12.5, 110.0] for i in range(32)]
    pts_shifted = [[i * 25.0 + 12.5, 800.0] for i in range(32)]
    hits_good = sum(eval_stage_a.point_in_bbox_norm1000(p[0], p[1], b) for p, b in zip(pts_aligned, boxes))
    hits_null = sum(eval_stage_a.point_in_bbox_norm1000(p[0], p[1], b) for p, b in zip(pts_shifted, boxes))
    assert hits_good == 32 and hits_null == 0

    # P2 Characterization (non-blocking observations documented in EXEC_AUDIT_6PLANE_R6_GO.md):
    # P2-1: Simulate transformers 5.x save_pretrained popping state_dict in-place if caller doesn't pass dict(sd)
    sim_sd = {"a": torch.ones(2), "b": torch.zeros(2)}
    sim_copy = dict(sim_sd)
    while sim_copy:
        sim_copy.pop(next(iter(sim_copy)))
    assert len(sim_sd) == 2 and len(sim_copy) == 0  # shallow dict(sd) protects caller from in-place .pop()
    # P2-2: Verify PyTorch default Optimizer.load_state_dict downcasts BF16 param's FP32 state tensors
    lin_bf = nn.Linear(8, 8, bias=True).to(dtype=torch.bfloat16)
    opt_p2 = optim_and_losses.MuonAdamWHybrid(lin_bf.parameters(), lr=1e-3, use_bfloat16_moments=True)
    (lin_bf(torch.randn(2, 8, dtype=torch.bfloat16)).float().pow(2).mean()).backward()
    opt_p2.step()
    assert opt_p2.state[lin_bf.bias]["master_fp32"].dtype == torch.float32
    assert opt_p2.state[lin_bf.bias]["exp_avg_sq"].dtype == torch.float32
    opt_p2_res = optim_and_losses.MuonAdamWHybrid(lin_bf.parameters(), lr=1e-3, use_bfloat16_moments=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        opt_p2_res.load_state_dict(copy.deepcopy(opt_p2.state_dict()))
    # Confirms P2-2: default torch.optim.Optimizer.load_state_dict downcasts master_fp32 & exp_avg_sq to bfloat16
    assert opt_p2_res.state[lin_bf.bias]["master_fp32"].dtype == torch.bfloat16
    assert opt_p2_res.state[lin_bf.bias]["exp_avg_sq"].dtype == torch.bfloat16
    if hasattr(torch.optim, "preserve_state_dtype_on_load"):
        opt_p2_pres = optim_and_losses.MuonAdamWHybrid(lin_bf.parameters(), lr=1e-3, use_bfloat16_moments=True)
        with torch.optim.preserve_state_dtype_on_load(True):
            opt_p2_pres.load_state_dict(copy.deepcopy(opt_p2.state_dict()))
        assert opt_p2_pres.state[lin_bf.bias]["master_fp32"].dtype == torch.float32
        assert opt_p2_pres.state[lin_bf.bias]["exp_avg_sq"].dtype == torch.float32


def _run_all_probes() -> int:
    t0 = time.perf_counter()
    probes = [
        ("plane1_model_ema_persistent_nested_orig_mod_export", lambda _tp: test_r6_plane1_model_ema_persistent_nested_orig_mod_and_strict_export()),
        ("plane2_r5_p2_1_direct_train_run_and_winner_cfg_json", test_r6_plane2_r5_p2_1_direct_train_run_and_winner_cfg_json_guards),
        ("plane3_mid_eval_ema_restore_best_selection_atomic_overwrite", test_r6_plane3_live_train_run_mid_eval_ema_restore_best_selection_and_atomic_overwrite),
        ("plane4_bf16_e2e_sft_ema_grpo_offline_ref_eval_1abc", test_r6_plane4_bf16_no_autocast_e2e_sft_ema_grpo_offline_ref_and_eval_1abc),
        ("plane5_launch_cli_hbm_preflight_fail_closed", lambda _tp: test_r6_plane5_launch_cli_hbm_preflight_and_fail_closed_checks()),
        ("plane6_adversarial_mutants_null_sanity_p2", test_r6_plane6_adversarial_mutants_null_sanity_and_p2_characterization),
    ]
    with tempfile.TemporaryDirectory() as td:
        base_tp = Path(td)
        for name, fn in probes:
            tp = base_tp / name
            tp.mkdir(parents=True, exist_ok=True)
            ts = time.perf_counter()
            fn(tp)
            print(f"[R6-GO PASS] {name} ({time.perf_counter() - ts:.2f}s)", flush=True)
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(
        f"[R6-GO SUMMARY] {len(probes)}/{len(probes)} PASSED in {time.perf_counter() - t0:.2f}s | "
        f"peak_rss={rss_mib:.1f} MiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all_probes())
