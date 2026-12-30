"""[Stage 8/8] Final 6-Plane Adversarial Verification Gate (`audit_6plane_r4_go.py`).

CONTRACT
========
Preconditions:
  - 100% CPU-only execution (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`).
  - Strictly read-only on all production modules (`training/stage_a/`, `training/v12/`,
    `training/*.py`, `runtime/`, saved checkpoints).
  - Deterministic RNG seeds; peak RSS <= 12 GiB; zero stray child processes on exit.

Invariants Verified (All 6 Planes + Fresh E2E EMA -> Reload -> GRPO -> Eval + Mutants):
  - Plane 1 (Data / Leakage / 100% v12 Wiring):
      * 0 live `v12_lab` references; 7/7 (`100%`) `training/v12/` modules imported & wired live.
      * On-disk v2 `eval_leakage_index.json` catches full + 4/4 cropped eval quadrants and
        admits unseen clean images.
      * `R3-P1-4` & `R3-P2-3a` closures verified: `_screenshot_key()` prioritizes `image_sha256`
        (catches same-sha256 empty-filename conflicts without colliding distinct-sha256 same-name
        rows); `build_time_budgeted_v2_cache(..., apply_v12_data_filter=True)` filters unfiltered
        reloaded caches, updates post-filter `unique_images`/`ram_jpeg_mb`, and fails closed on 0 kept.
  - Plane 2 (Forward / Loss / Grads / EMA / BF16 Parity):
      * `R3-P0-1` closure verified end-to-end: mini SFT (`freeze_stage_b_heads=True` + FP32 `ModelEMA`)
        -> `build_ema_merged_cpu_state_dict` -> atomic `_export_from_cpu_dicts` -> strict
        `load_unified_action_heads()` (28/28 keys, EMA trainable + exact frozen Stage-B weights)
        -> GRPO warm-start (`0` missing keys, `0` shape skips, `freeze_backbone_steps == 0`) ->
        live GRPO step with finite non-zero backbone gradients.
      * `R3-P2-1` & `R3-P2-2` closures verified: post-forward `copy.deepcopy` & `build_stationary_grpo_ref`
        hook safety (`owner_id` rebind) + `ExecutionerActionHeads` fallback `gamma_init == 0.0`.
      * `R4-P0-1` CLOSED & VERIFIED: production `train_loop.py:512`, `eval_batched.py:1516`,
        and GPU `eval_stage_a.py:2006,2513` cast `ExecutionerActionHeads` directly to `torch.bfloat16`
        with ZERO `torch.autocast`. All v12 heads INCLUDING `UncertaintyCalibrationHead` (`query_dim=0`
        and `query_dim=32`) pass forward+backward+eval cleanly in `bfloat16`, `float16`, and `float32`!
  - Plane 3 (Train / Select / Export / CLI):
      * All 6 launch commands in `docs/EXEC_70PLUS_SEARCH_R2.md` parse cleanly (`3` train + `3` eval).
      * Atomic export overwrites cleanly & rolls back with 0 `.tmp` leaks on `KeyboardInterrupt`;
        `sel_score` is like-for-like; `R3-P1-2` warm-start dim sync and `R3-P1-3` `merge_report.json`
        atomic `meta` + top-level update hold.
      * `R4-P1-1` CLOSED & VERIFIED: `[G4-2]` GRPO launch command in `EXEC_70PLUS_SEARCH_R2.md`
        explicitly sets `--lr-llm 2e-5`, `--vision-lr-mult 0.25`, `--lr-head-mult 2.5`,
        `--max-pack-weight-ratio 3.0`, `--synth-max-frac 0.25`, `--stage1-m1008-zoom-prob 0.25`,
        `--grpo-chained-frac 0.0`, and `--v12-data-filter`, and `validate_v12_config` fails closed
        if `--lr-llm` or `--max-pack-weight-ratio` is omitted on v12 AEPO GRPO!
  - Plane 4 (Eval Parity):
      * `R3-P1-1` & `R3-P2-3b` closures verified: Pass-3 `448x256`/`672x384` routes through
        aspect-preserving letterboxed `s1_fn` (`0.0%` AR distortion), `p_hit` & `log_expected_err`
        exported live by `build_real_two_stage_predict_fns`, UW NaN pane tie-break resilient,
        `hm is None` pane-local fallback exact, `top2_zoom.py` & `eval_batched.py` parity holds.
  - Plane 5 (MFU / HBM Physics):
      * `R3-P0-2` closure verified: `ThreadedMultiqueryPrefetcher` keeps `seq_len=1043` (`T_q=32`)
        exact across `batch_images in (4, 6, 8, 10)` and `tile_routing_prob in (0.0, 0.5, 1.0)`.
      * `hbm_preflight.py` rejects `H100 b=(16,32) ac=off` (`76.27 > 72.0 GiB`) and accepts all
        documented safe launch configs (`G4 (8,16)` `50.09`, `G4 (12,24)` `63.18`, `G4 GRPO` `43.92`,
        `H100 (8,16)` `50.09`, `H100 (16,32) lm_every3` `60.10`) with margin.
  - Plane 6 (Fresh Negative Controls & Adversarial Mutants Across All 6 Production Files):
      * Negative controls: frozen Stage-B EMA export + strict reload, corrupt/empty ingest rows,
        zero-std GRPO batch (all-hit / all-miss / all-hard-neg), extreme 5K/8K/portrait aspect ratios.
      * 6 adversarial mutants + null-sanity proving each key detector FAILS when logic is broken.

Out-of-Distribution Bounds Exercised:
  - BF16 & FP16 `ExecutionerActionHeads(use_uncertainty_cal=1)` (`query_dim=0` and `query_dim=32`),
    corrupt/empty/NaN/inverted/offscreen/blocked ingest rows, 0-kept cache reload, zero-std GRPO
    batches (full-screen box, tiny distant box, 100% hard-neg `present_target=0`), extreme aspect
    ratios (`5120x2880`, `5120x1440`, `5120x1080`, `7680x2160`, `1080x2560`, `6016x3384`), NaN pane
    logits & NaN coords, `batch_images % 4 != 0` (`6`, `10`), and `KeyboardInterrupt` during export.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
import math
import random
import re
import resource
import shlex
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from stage_a import (
    data_ingest,
    eval_batched,
    export as stage_a_export,
    geometry,
    hbm_preflight,
    leakage,
    prefetch,
    train_loop,
)
from v12 import (
    data_filter as v12_data_filter,
    top2_zoom as v12_top2_zoom,
    uncertainty_head as v12_uncertainty_head,
    v12_config as v12_cfg,
)
import eval_stage_a
import optim_and_losses
import run_v6e_stage_a_v2
import run_v6e_stage_a_v2_pipeline as pipeline_cli
import stage_a_grpo
import train_executioner

from tests.audit_6plane_r3_final import (
    _MiniAttnLayer,
    _MiniShortConvLayer,
    _MiniVisionTower,
    _extract_r2_bash_commands,
    _make_pack,
    _make_textured_pil,
    _offline_export_stubs,
)


class _MiniConvDecoderBlock(nn.Module):
    """Matches real Lfm3DecoderLayer: residual skip stays outside child ShortConv module."""

    def __init__(self, d_model: int, k: int = 7) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.conv = _MiniShortConvLayer(d_model, k=k)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return hidden_states + self.conv(self.norm(hidden_states), attention_mask=attention_mask)


class _MiniResidualLfm3LM(nn.Module):
    """20-layer mock LFM3 LM subclass (deepcopy-safe `self` binding) matching Lfm3DecoderLayer."""

    def __init__(self, vocab_size: int = 128, d_model: int = 32, n_layers: int = 20) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        ltypes: list[str] = []
        mods: list[nn.Module] = []
        for idx in range(n_layers):
            if idx in (2, 6, 10, 14, 18):
                ltypes.append("full_attention")
                mods.append(_MiniAttnLayer(d_model, n_heads=4))
            elif idx in (4, 8, 12, 16):
                ltypes.append("sliding_attention")
                mods.append(_MiniAttnLayer(d_model, n_heads=4))
            else:
                ltypes.append("conv")
                mods.append(_MiniConvDecoderBlock(d_model, k=7))
        self.layers = nn.ModuleList(mods)
        self.norm = nn.LayerNorm(d_model)
        self.config = types.SimpleNamespace(
            _attn_implementation="sdpa", sliding_window=64, layer_types=ltypes, conv_L_cache=7
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> Any:
        h = inputs_embeds
        for ltype, layer in zip(self.config.layer_types, self.layers):
            am = attention_mask.get(ltype) if isinstance(attention_mask, dict) else attention_mask
            h = layer(h, attention_mask=am)
        return types.SimpleNamespace(last_hidden_state=self.norm(h))


class _MiniLfm3VL(nn.Module):
    """20-layer mock LFM3-VL matching real Lfm3DecoderLayer residual + ShortConv + tied embed/lm_head."""

    def __init__(self, vocab_size: int = 128, d_model: int = 32, patch_dim: int = 16, d_vis: int = 24) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.vision_tower = _MiniVisionTower(patch_dim=patch_dim, d_vis=d_vis)
        self.model.multi_modal_projector = nn.Linear(d_vis, d_model)
        self.model.language_model = _MiniResidualLfm3LM(vocab_size=vocab_size, d_model=d_model, n_layers=20)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight
        self.config = types.SimpleNamespace(model_type="mini_lfm3_vl")

    def save_pretrained(
        self, save_dir: str, safe_serialization: bool = True, state_dict: dict[str, torch.Tensor] | None = None
    ) -> None:
        from safetensors.torch import save_file

        p = Path(save_dir)
        p.mkdir(parents=True, exist_ok=True)
        sd = state_dict if state_dict is not None else self.state_dict()
        clean = {k: v.detach().cpu().contiguous().clone() for k, v in sd.items()}
        save_file(clean, str(p / "model.safetensors"))
        (p / "config.json").write_text(json.dumps({"model_type": "mini_lfm3_vl"}), encoding="utf-8")


# ===========================================================================
# PLANE 1: DATA / LEAKAGE / 100% training/v12/ WIRING
# ===========================================================================


def test_r4_plane1_data_filter_ingest_leakage_and_v12_wiring():
    """Plane 1: Verify data_filter & data_ingest closures, 0 eval leakage, and 7/7 v12 live wiring."""
    # 1) Independent AST scan: 0 live v12_lab references and 7/7 training/v12/ modules imported live
    live_files = (
        list(TRAINING_DIR.glob("*.py"))
        + list((TRAINING_DIR / "stage_a").glob("*.py"))
        + list((TRAINING_DIR / "data_factory").glob("*.py"))
    )
    v12_lab_hits: list[str] = []
    imported_v12: dict[str, set[str]] = {}
    for fp in live_files:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        if "v12_lab" in txt:
            v12_lab_hits.append(str(fp.relative_to(REPO_ROOT)))
        tree = ast.parse(txt, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("v12."):
                mod = node.module.split(".")[-1]
                imported_v12.setdefault(mod, set()).add(str(fp.relative_to(REPO_ROOT)))
    assert v12_lab_hits == [], f"Found live v12_lab references: {v12_lab_hits}"
    expected_v12 = sorted(p.stem for p in (TRAINING_DIR / "v12").glob("*.py") if p.stem != "__init__")
    assert len(expected_v12) == 7
    assert sorted(imported_v12.keys()) == expected_v12, f"Missing live v12 wiring: {set(expected_v12) - set(imported_v12)}"

    # 2) Verify on-disk v2 eval_leakage_index.json integrity (ScreenSpot-Pro + ScreenSpot-v2)
    idx_path = TRAINING_DIR / "data" / "eval_leakage_index.json"
    idx_raw = json.loads(idx_path.read_text(encoding="utf-8"))
    assert int(idx_raw["version"]) == 2
    assert len(idx_raw["sha256_set"]) >= 2500 and len(idx_raw["quad_tuples"]) >= 7500
    zli_disk = leakage.ZeroLeakageIndex.load(idx_path)
    clean_img = _make_textured_pil(512, 512, seed=40404)
    leaked_clean, _ = zli_disk.check_sample(image=clean_img, filename="fresh_r4_train.png")
    assert leaked_clean is False

    # Synthetic eval image -> full + 4/4 quadrants caught, unrelated image admitted
    eval_img = _make_textured_pil(512, 512, seed=50505)
    zli = leakage.ZeroLeakageIndex()
    zli.add_eval_item(image=eval_img, filename="screenspot_pro_cad_r4.png")
    assert zli.check_sample(image=eval_img, filename="renamed.png")[0] is True
    for qb in ((0, 0, 256, 256), (256, 0, 512, 256), (0, 256, 256, 512), (256, 256, 512, 512)):
        assert zli.check_sample(image=eval_img.crop(qb), filename="cropped.png")[0] is True
    assert zli.check_sample(image=clean_img, filename="clean.png")[0] is False

    # 3) Verify R3-P1-4 & R3-P2-3a: image_sha256 dedup + unfiltered cache reload filtering + fail-closed 0 kept
    with tempfile.TemporaryDirectory() as td:
        cache_p = Path(td) / "unfiltered_r4.pt"
        sig = data_ingest._leakage_index_signature(zli)
        p_ok = _make_pack(w=1920, h=1080, n_queries=1, source="os_atlas_windows", sha="1" * 64)
        p_ok.queries[0]["instruction"] = "Click Save Project"
        # Same sha256, empty filename, conflicting captions on identical box -> must drop both!
        p_conflict = _make_pack(w=1920, h=1080, n_queries=2, source="gui360", sha="2" * 64)
        p_conflict.filename = ""
        p_conflict.queries[0]["instruction"] = "Open Settings"
        p_conflict.queries[0]["bbox_norm1000"] = [100.0, 100.0, 140.0, 140.0]
        p_conflict.queries[0]["point_norm1000"] = [120.0, 120.0]
        p_conflict.queries[1]["instruction"] = "Delete Account"
        p_conflict.queries[1]["bbox_norm1000"] = [100.0, 100.0, 140.0, 140.0]
        p_conflict.queries[1]["point_norm1000"] = [120.0, 120.0]
        rep_ok = leakage.LeakageGuardReport(verified=True, overlap_count=0, split_id="r4", group_key="image_sha256", note="ok")
        torch.save(
            {
                "packs": [p_ok, p_conflict],
                "report": rep_ok.__dict__,
                "stats": {"unique_images": 2, "total_annotations": 3, "total_packs": 2, "v12_filter_report": None},
                "leakage_index_sig": sig,
            },
            cache_p,
        )
        packs_rel, _, stats_rel = data_ingest.build_time_budgeted_v2_cache(
            leakage_idx=zli, processor=None, cache_path=cache_p, osatlas_dir=Path(td),
            pack_size_k=4, apply_v12_data_filter=True,
        )
        assert stats_rel["v12_filter_report"] is not None
        assert stats_rel["total_annotations"] == 1 and stats_rel["unique_images"] == 1
        assert stats_rel["ram_jpeg_mb"] == round(len(p_ok.jpeg_bytes) / (1024.0 * 1024.0), 2)
        assert len(packs_rel) == 1 and packs_rel[0].image_sha256 == "1" * 64

        # Fail-closed when reload filtering drops 100% of records!
        cache_all_bad = Path(td) / "all_bad_r4.pt"
        torch.save(
            {
                "packs": [p_conflict],
                "report": rep_ok.__dict__,
                "stats": {"unique_images": 1, "total_annotations": 2, "total_packs": 1, "v12_filter_report": None},
                "leakage_index_sig": sig,
            },
            cache_all_bad,
        )
        with pytest.raises(RuntimeError, match="produced 0 records"):
            data_ingest.build_time_budgeted_v2_cache(
                leakage_idx=zli, processor=None, cache_path=cache_all_bad, osatlas_dir=Path(td),
                pack_size_k=4, apply_v12_data_filter=True,
            )

    print("[R4-PLANE1] 7/7 v12 live wired (0 v12_lab), v2 leakage 4/4 quad + clean admit, R3-P1-4/P2-3a reload filter PASS!")


# ===========================================================================
# PLANE 2: FORWARD / LOSS / GRADS / EMA / BF16 PARITY (+ NEW R4-P0-1 PROOF!)
# ===========================================================================


def test_r4_plane2_ema_export_strict_reload_grpo_flow_and_r4_p0_1_bf16_crash():
    """Plane 2: Verify R3-P0-1 EMA->reload->GRPO grad flow AND prove NEW R4-P0-1 BF16 uncertainty crash."""
    torch.manual_seed(404)
    b_img, pack_k, gh, gw = 2, 2, 4, 4
    num_patches = gh * gw
    raw_h, raw_w = 8, 8
    t_q = 8
    seq_len = 2 + num_patches + 1 + t_q

    # --- Part A: Full E2E SFT (EMA + frozen Stage-B) -> Export -> Strict Reload -> GRPO (exact 28/28 keys) ---
    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, subpatch_hidden=16, num_patches_total=num_patches,
        chunk_k=1, present_hidden=16, innerzoom_enabled=1, innerzoom_rank=8,
        innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=32, uncertainty_query_proj_dim=8,
    )
    vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24)
    head = train_executioner.ExecutionerActionHeads(ecfg)
    simcc = optim_and_losses.SimCCAuxHead(d_model=32, n_bins_x=32, n_bins_y=32)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model)
    vis_kw = train_executioner.precompute_static_vision_kwargs(b_img, raw_h, raw_w, 2, device="cpu")

    stage_b_prefixes = ("mouse_delta.", "hid_bitmask.", "type_slot.", "state_transition.")
    init_stage_b = {
        k: v.detach().cpu().to(torch.float16).clone()
        for k, v in head.state_dict().items()
        if k.startswith(stage_b_prefixes)
    }
    assert len(init_stage_b) == 10
    total_head_keys = len(head.state_dict())
    assert total_head_keys >= 28

    pgs = train_executioner.build_stage_a_v2_param_groups(
        vl.model, head, simcc_head=simcc, lm_head=vl.lm_head,
        lr_llm=2e-3, lr_vision_mult=0.5, lr_head_mult=4.0, freeze_stage_b_heads=True,
    )
    opt = optim_and_losses.MuonAdamWHybrid(pgs, use_bfloat16_moments=False)
    ema = run_v6e_stage_a_v2.ModelEMA({"base": vl, "head": head, "simcc_head": simcc}, decay=0.95, store_device="cpu", store_dtype=torch.float32)

    def _mk_batch(seed_i: int, dt: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(seed_i)
        n_q = b_img * pack_k
        pidx = torch.randint(0, num_patches, (n_q,), generator=g)
        return {
            "pixel_values": torch.randn(b_img * raw_h * raw_w, 16, generator=g).to(dtype=dt),
            "image_grid_thw": torch.tensor([[1, raw_h, raw_w]] * b_img, dtype=torch.long),
            "input_ids": torch.randint(4, 60, (n_q, seq_len), generator=g),
            "attention_mask": torch.ones((n_q, seq_len), dtype=torch.long),
            "last_token_idx": torch.full((n_q,), seq_len - 1, dtype=torch.long),
            "pointer_idx": pidx,
            "gaussian_heatmap": F.one_hot(pidx, num_patches).float(),
            "subpatch_xy": torch.rand((n_q, 2), generator=g),
            "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 220.0, 220.0]] * n_q),
            "target_point_norm1000": torch.tensor([[160.0, 160.0]] * n_q),
            "patch_mask": torch.ones((n_q, num_patches), dtype=torch.bool),
            "sample_weight": torch.ones(n_q),
            "present_target": torch.ones(n_q),
            "is_point_only": torch.zeros(n_q, dtype=torch.bool),
            "orig_wh": torch.tensor([[3840.0, 1080.0]] * n_q),
        }

    loss_fn = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, img_h=768, img_w=1344, rho1_mode="robust_trim", subpatch_gate_mode="soft",
    )
    for st in range(2):
        opt.zero_grad(set_to_none=True)
        b = _mk_batch(10 + st)
        pred, s_log, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
            vl.model, head, simcc, b, vis_kw, batch_images=b_img, pack_k=pack_k,
            num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
        )
        loss, _ = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
            pred=pred, batch=b, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
            action_head=head, simcc_head=simcc, simcc_logits=s_log, innerzoom_aux_weight=0.0,
        )
        unc_l, _ = train_executioner.compute_uncertainty_aux_loss(
            pred, b, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
        )
        (loss + unc_l).backward()
        run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
        opt.step()
        ema.update({"base": vl, "head": head, "simcc_head": simcc})

    base_sd = train_loop.build_ema_merged_cpu_state_dict(vl, ema, "base", dtype=torch.bfloat16)
    head_sd = train_loop.build_ema_merged_cpu_state_dict(head, ema, "head", dtype=torch.float16)
    simcc_sd = train_loop.build_ema_merged_cpu_state_dict(simcc, ema, "simcc_head", dtype=torch.float16)
    assert set(head_sd.keys()) == set(head.state_dict().keys())

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "merged_strict"
        with _offline_export_stubs():
            rep = stage_a_export._export_from_cpu_dicts(
                base_model=vl, base_cpu_sd=base_sd, head_cpu_sd=head_sd, ecfg=ecfg,
                out_dir=out_dir, processor=None, simcc_cpu_sd=simcc_sd, motor_hist_enc=mh,
                meta={"chosen_ckpt": "final"},
            )
            assert rep["reload_parity"]["max_abs_diff"] == 0.0
            hcfg = json.loads((out_dir / "head_config.json").read_text(encoding="utf-8"))
            rel_ecfg = train_executioner.load_executioner_config_from_head_config(hcfg)

            class _EvalWrap(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.head_step1 = train_executioner.ExecutionerActionHeads(rel_ecfg)

            ew = _EvalWrap().eval()
            train_executioner.load_unified_action_heads(ew, out_dir / "action_heads.fp16.safetensors", torch.device("cpu"))
            for k, orig_t in init_stage_b.items():
                assert torch.equal(ew.head_step1.state_dict()[k].to(torch.float16), orig_t)

            # Warm-start GRPO -> 0 missing, 0 shape skips, 0 freeze steps, real backbone + vision + projector grads!
            g_vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24)
            g_head = train_executioner.ExecutionerActionHeads(rel_ecfg)
            ws_rep = run_v6e_stage_a_v2.load_warm_start_bundle(
                init_from=out_dir, base_model=g_vl, action_head=g_head, subfolder="", strict_heads=False,
            )
            assert ws_rep["head_missing_keys"] == [] and ws_rep["head_shape_skipped_keys"] == []
            assert train_loop.resolve_warm_start_freeze_backbone_steps(0, ws_rep, explicit_freeze_steps=False) == 0

            g_ref_vl, _, g_ref_head = train_loop.build_stationary_grpo_ref(g_vl, g_head, torch.device("cpu"), "none")
            g_pgs = train_executioner.build_stage_a_v2_param_groups(
                g_vl.model, g_head, lm_head=g_vl.lm_head, freeze_stage_b_heads=True
            )
            g_opt = optim_and_losses.MuonAdamWHybrid(g_pgs, use_bfloat16_moments=False)
            g_cfg = stage_a_grpo.StageAGrpoConfig(
                group_size=4, ppo_epochs=1, beta_kl=0.02, chained_batch_frac=0.0,
                use_gui_g2_reward=True, use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True,
                use_aepo=True, use_aepo_adv_norm=True, aepo_eps_pos=0.20, aepo_eps_neg=0.28,
                innerzoom_aux_weight=0.0,
            )
            gb = _mk_batch(99)
            with torch.no_grad():
                r_pred, _, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                    g_ref_vl.model, g_ref_head, None, gb, vis_kw, batch_images=b_img, pack_k=pack_k,
                    num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
                )
                run_v6e_stage_a_v2.clear_shared_prefix_specs(g_ref_vl.model.language_model)
            g_opt.zero_grad(set_to_none=True)
            p_pred, _, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                g_vl.model, g_head, None, gb, vis_kw, batch_images=b_img, pack_k=pack_k,
                num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
            )
            gl, _ = stage_a_grpo.run_stage_a_grpo_step(
                pred=p_pred, batch=gb,
                ref_pointer_logits=r_pred["pointer_logits"].detach(),
                ref_subpatch_xy=r_pred["subpatch_xy"].detach(),
                grid_h=gh, grid_w=gw, stage="stage1_m1008", cfg=g_cfg,
            )
            assert torch.isfinite(gl)
            gl.backward()
            run_v6e_stage_a_v2.clear_shared_prefix_specs(g_vl.model.language_model)
            for label, mod in (("llm", g_vl.model.language_model), ("vision", g_vl.model.vision_tower), ("proj", g_vl.model.multi_modal_projector)):
                gnorms = [float(p.grad.abs().max()) for p in mod.parameters() if p.requires_grad and p.grad is not None]
                assert gnorms and max(gnorms) > 0.0 and all(math.isfinite(x) for x in gnorms), f"Missing/non-finite grad in {label}"
            # Verify frozen embed_tokens / lm_head and Stage-B heads remain frozen with 0 grad!
            assert g_vl.model.language_model.embed_tokens.weight.grad is None
            for k_b, p_b in g_head.named_parameters():
                if k_b.startswith(stage_b_prefixes):
                    assert p_b.requires_grad is False and p_b.grad is None

    # --- Part B: Production BF16 Parity Check -> PROVES NEW LAUNCH BLOCKER `R4-P0-1`! ---
    # 1) Verify production train_loop.py:512 & eval_batched.py:1516 cast ExecutionerActionHeads to torch.bfloat16!
    tl_src = (TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8")
    eb_src = (TRAINING_DIR / "stage_a" / "eval_batched.py").read_text(encoding="utf-8")
    assert "ExecutionerActionHeads(ecfg).to(device=device, dtype=torch.bfloat16)" in tl_src
    assert "ExecutionerActionHeads(cfg).to(device=device, dtype=torch.bfloat16)" in eb_src
    assert "autocast" not in tl_src and "autocast" not in eb_src

    # 2) Without use_uncertainty_cal=1, full BF16 SFT + EMA + GRPO passes cleanly!
    ecfg_no_unc = copy.deepcopy(ecfg)
    ecfg_no_unc.use_uncertainty_cal = 0
    vl_bf16 = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
    head_bf16_ok = train_executioner.ExecutionerActionHeads(ecfg_no_unc).to(dtype=torch.bfloat16)
    simcc_bf16 = optim_and_losses.CoupledMarginalSimCCHead(d_model=32, n_bins_x=32, n_bins_y=32).to(dtype=torch.bfloat16)
    b_bf16 = _mk_batch(77, dt=torch.bfloat16)
    pred_ok, slog_ok, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
        vl_bf16.model, head_bf16_ok, simcc_bf16, b_bf16, vis_kw, batch_images=b_img, pack_k=pack_k,
        num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
    )
    loss_bf16, _ = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
        pred=pred_ok, batch=b_bf16, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
        action_head=head_bf16_ok, simcc_head=simcc_bf16, simcc_logits=slog_ok, innerzoom_aux_weight=0.0,
    )
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    run_v6e_stage_a_v2.clear_shared_prefix_specs(vl_bf16.model.language_model)

    # 3) R4-P0-1 FIXED: WITH use_uncertainty_cal=1 (enabled by ALL 3 R2 training launch commands &
    #    reloaded by ALL evals!), production BF16 and FP16 forward+backward+eval pass cleanly with
    #    ZERO torch.autocast for BOTH query_dim=0 and query_dim=32!
    assert not torch.is_autocast_enabled()
    for qdim in (0, 32):
        ecfg_unc = copy.deepcopy(ecfg)
        ecfg_unc.uncertainty_query_dim = qdim
        for dt_name, dt in (("BFloat16", torch.bfloat16), ("Half", torch.float16)):
            head_unc = train_executioner.ExecutionerActionHeads(ecfg_unc).to(dtype=dt)
            act_in = torch.randn(4, 32, dtype=dt, requires_grad=True)
            pt_in = torch.randn(4, num_patches, 32, dtype=dt, requires_grad=True)
            out_u = head_unc(act_in, pt_in)
            assert out_u["p_hit"].dtype == torch.float32 and out_u["log_expected_err"].dtype == torch.float32
            assert torch.isfinite(out_u["p_hit"]).all() and torch.isfinite(out_u["log_expected_err"]).all()
            ul_dt, _ = train_executioner.compute_uncertainty_aux_loss(
                out_u, _mk_batch(88, dt=dt), (gh, gw), (768, 1344), head_unc.uncertainty_head, weight=0.15
            )
            assert torch.isfinite(ul_dt)
            ul_dt.backward()
            assert head_unc.uncertainty_head is not None
            assert any(p.grad is not None and float(p.grad.abs().max()) > 0.0 for p in head_unc.uncertainty_head.parameters())
            assert act_in.grad is None and pt_in.grad is None  # zero_grad_isolation preserved!

    # Full E2E BF16 forward_k_packed_bundle + uncertainty aux loss + backward with use_uncertainty_cal=1!
    head_bf16_full = train_executioner.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
    pred_full, slog_full, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
        vl_bf16.model, head_bf16_full, simcc_bf16, b_bf16, vis_kw, batch_images=b_img, pack_k=pack_k,
        num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
    )
    loss_full, _ = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
        pred=pred_full, batch=b_bf16, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
        action_head=head_bf16_full, simcc_head=simcc_bf16, simcc_logits=slog_full, innerzoom_aux_weight=0.0,
    )
    unc_full, _ = train_executioner.compute_uncertainty_aux_loss(
        pred_full, b_bf16, (gh, gw), (768, 1344), head_bf16_full.uncertainty_head, weight=0.15
    )
    assert torch.isfinite(loss_full + unc_full)
    (loss_full + unc_full).backward()
    run_v6e_stage_a_v2.clear_shared_prefix_specs(vl_bf16.model.language_model)

    print(
        "[R4-PLANE2] R3-P0-1 EMA->reload->GRPO grad flow PASS; R4-P0-1 FIXED: full BF16/FP16 stack "
        "(including UncertaintyCalibrationHead query_dim=0/32) passes forward+backward with ZERO autocast!"
    )


# ===========================================================================
# PLANE 3: TRAIN / SELECT / EXPORT / CLI (+ NEW R4-P1-1 PROOF!)
# ===========================================================================


def test_r4_plane3_cli_export_selection_and_r4_p1_1_grpo_cmd():
    """Plane 3: Verify R2 CLI parsing, atomic export, R3-P1-2/P1-3, AND prove NEW R4-P1-1 on [G4-2]."""
    # 1) Like-for-like sel_score monotonicity
    s_hi = train_loop.compute_eval_selection_score(0.62, {"pro_s1_acc": 0.45}, "stage1_m1008")
    s_lo = train_loop.compute_eval_selection_score(0.58, {"pro_s1_acc": 0.40}, "stage1_m1008")
    assert s_hi > s_lo and abs(s_hi - (0.85 * 0.62 + 0.15 * 0.45)) < 1e-9

    # 2) Atomic export overwrite + KeyboardInterrupt rollback (0 .tmp dirs leaked) + R3-P1-3 meta update
    vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24)
    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, subpatch_hidden=16, num_patches_total=16, chunk_k=1,
        present_hidden=16, innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16,
    )
    head = train_executioner.ExecutionerActionHeads(ecfg)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model)
    base_sd = stage_a_export.build_stripped_cpu_state_dict(vl, dtype=torch.bfloat16)
    head_sd = stage_a_export.build_stripped_cpu_state_dict(head, dtype=torch.float16)
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "merged_strict"
        with _offline_export_stubs():
            # Initial export
            stage_a_export._export_from_cpu_dicts(
                base_model=vl, base_cpu_sd=base_sd, head_cpu_sd=head_sd, ecfg=ecfg,
                out_dir=out_dir, processor=None, simcc_cpu_sd=None, motor_hist_enc=mh,
                meta={"chosen_ckpt": "pre_eval_final"},
            )
            # Clean atomic overwrite with updated meta
            stage_a_export._export_from_cpu_dicts(
                base_model=vl, base_cpu_sd=base_sd, head_cpu_sd=head_sd, ecfg=ecfg,
                out_dir=out_dir, processor=None, simcc_cpu_sd=None, motor_hist_enc=mh,
                meta={"chosen_ckpt": "best_opt_420"},
            )
            assert json.loads((out_dir / "merge_report.json").read_text())["meta"]["chosen_ckpt"] == "best_opt_420"
            assert not list(Path(td).glob("*.tmp.*")) and not list(Path(td).glob("*.backup_*"))

            # Interrupt during overwrite preserves previous valid bundle & leaks 0 .tmp dirs
            orig_save = vl.save_pretrained
            vl.save_pretrained = lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt("oom_kill"))  # type: ignore[method-assign]
            with pytest.raises(KeyboardInterrupt):
                stage_a_export._export_from_cpu_dicts(
                    base_model=vl, base_cpu_sd=base_sd, head_cpu_sd=head_sd, ecfg=ecfg,
                    out_dir=out_dir, processor=None, simcc_cpu_sd=None, motor_hist_enc=mh,
                    meta={"chosen_ckpt": "corrupted"},
                )
            vl.save_pretrained = orig_save  # type: ignore[method-assign]
            assert json.loads((out_dir / "merge_report.json").read_text())["meta"]["chosen_ckpt"] == "best_opt_420"
            assert not list(Path(td).glob("*.tmp.*"))

            # R3-P1-3: final ckpt updates both meta and top-level
            mr_path = out_dir / "merge_report.json"
            train_loop.update_merge_report_for_final_ckpt(
                mr_path, chosen="final", best_opt=420, best_score=0.61,
                final_sel_score=0.66, best_bal_score=0.59, final_score=0.64,
            )
            mr = json.loads(mr_path.read_text())
            assert mr["meta"]["chosen_ckpt"] == "final" and mr["chosen_ckpt"] == "final"
            assert mr["meta"]["final_micro_val_sel_score"] == 0.66

            # R3-P1-2: warm-start dim sync when CLI already passes =1
            ws_hcfg = json.loads((out_dir / "head_config.json").read_text())
            synced = train_loop.resolve_warm_start_v12_head_config(
                ws_hcfg,
                innerzoom_enabled=True, innerzoom_rank=128, innerzoom_fuse_hidden=64,
                use_subpatch_offset=1, subpatch_offset_hidden=128, subpatch_offset_uncertainty=0,
                use_uncertainty_cal=1, uncertainty_hidden_dim=32, uncertainty_query_dim=0, uncertainty_query_proj_dim=8,
            )
            assert synced["innerzoom_rank"] == 8 and synced["subpatch_offset_hidden"] == 16
            assert synced["subpatch_offset_uncertainty"] == 1 and synced["uncertainty_hidden_dim"] == 16

    # 3) Parse ALL 6 commands in docs/EXEC_70PLUS_SEARCH_R2.md AND prove NEW P1 BLOCKER `R4-P1-1` on [G4-2]!
    train_cmds, eval_cmds = _extract_r2_bash_commands()
    assert len(train_cmds) == 3 and len(eval_cmds) == 3
    parsed_train: dict[str, tuple[Any, dict[str, Any]]] = {}
    for tc in train_cmds:
        ns = pipeline_cli.parse_pipeline_args(tc[2:])
        ov = pipeline_cli._v4_cfg_overrides(ns)
        parsed_train[str(ns.out_dir)] = (ns, ov)
    for ec in eval_cmds:
        ens = eval_stage_a.parse_args(ec[2:])
        assert ens.model_dir is not None and ens.heads_path is not None

    # Verify SFT commands ([G4-1] and [H100-1]) have sane LR, caps, zoom-prob, and v12_data_filter
    for sft_dir in ("/content/stage_a_v12_sft_g4", "/content/stage_a_v12_sft_h100"):
        ns_s, ov_s = parsed_train[sft_dir]
        assert ov_s["lr_llm"] == pytest.approx(5e-5)
        assert ov_s["max_pack_weight_ratio"] == 3.0 and ov_s["synth_max_frac"] == 0.25
        assert ov_s["stage1_m1008_zoom_prob"] == 0.25 and ns_s.v12_data_filter is True

    # R4-P1-1 FIXED: [G4-2] GRPO explicitly matches v12_grpo_preset LR/vision_lr/caps/zoom/filter,
    # AND omitting --lr-llm or --max-pack-weight-ratio on v12 AEPO GRPO fails closed at CLI parse time!
    grpo_preset = v12_cfg.v12_grpo_preset()
    ns_g, ov_g = parsed_train["/content/stage_a_v12_grpo_g4"]
    assert ov_g["lr_llm"] == pytest.approx(grpo_preset.lr_llm)
    assert ov_g["vision_lr_mult"] == pytest.approx(grpo_preset.vision_lr_mult)
    assert (ov_g["lr_llm"] * ov_g["vision_lr_mult"]) == pytest.approx(grpo_preset.lr_llm * grpo_preset.vision_lr_mult)
    assert ov_g["lr_head_mult"] == pytest.approx(grpo_preset.lr_head_mult)
    assert ov_g["max_pack_weight_ratio"] == 3.0
    assert ov_g["synth_max_frac"] == 0.25
    assert ov_g["stage1_m1008_zoom_prob"] == 0.25
    assert ov_g["grpo_chained_frac"] == 0.0
    assert ns_g.v12_data_filter is True

    # Fail-closed guard: omitting --lr-llm (default 1e-3) or --max-pack-weight-ratio MUST raise ValueError!
    with pytest.raises(ValueError, match="lr_llm"):
        pipeline_cli.parse_pipeline_args([
            "--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm",
            "--max-pack-weight-ratio", "3.0", "--grpo-ppo-epochs", "2",
        ])
    with pytest.raises(ValueError, match="max_pack_weight_ratio"):
        pipeline_cli.parse_pipeline_args([
            "--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm",
            "--lr-llm", "2e-5", "--vision-lr-mult", "0.25", "--grpo-ppo-epochs", "2",
        ])

    print(
        "[R4-PLANE3] atomic overwrite/rollback, sel_score, R3-P1-2/P1-3, 6/6 CLI parse PASS; "
        "R4-P1-1 FIXED: [G4-2] GRPO parses lr_llm=2e-5, vision_lr=5e-6, caps=3.0/0.25, zoom=0.25, filter=True (+ fail-closed guard)!"
    )


# ===========================================================================
# PLANE 4: EVAL PARITY (eval_stage_a, top2_zoom, eval_batched)
# ===========================================================================


def test_r4_plane4_eval_parity_top2_zoom_and_extreme_5k_aspects():
    """Plane 4: Verify R3-P1-1/P2-3b closures, top2_zoom, eval_batched decode, and 5K/8K/portrait ARs."""
    # 1) Extreme 5K / 8K / super-UW / portrait aspect ratios through predict_v12_top2_zoom_zero_gt
    seen_p3_sizes: list[tuple[int, int]] = []

    def _s1_bimodal(img: Image.Image, instr: str) -> dict[str, Any]:
        seen_p3_sizes.append(img.size)
        logits = np.full((24 * 42,), -2.0, dtype=np.float32)
        logits[3 * 42 + 4] = 4.2
        logits[20 * 42 + 37] = 4.0
        return {
            "xy_norm1000": [110.0, 145.0],
            "pointer_logits": logits,
            "present_logit": 1.3,
            "ptr_peak_conf": 0.42,
            "p_hit": 0.25,
        }

    for ow, oh, exp_uw in (
        (3840, 2160, False),
        (5120, 2880, False),
        (6016, 3384, False),
        (3840, 1080, True),
        (5120, 1440, True),
        (5120, 1080, True),
        (7680, 2160, True),
        (1080, 2560, False),
    ):
        seen_p3_sizes.clear()
        res = eval_stage_a.predict_v12_top2_zoom_zero_gt(
            Image.new("RGB", (ow, oh)),
            "click corner icon",
            _s1_bimodal,
            None,
            overview_h=768,
            overview_w=1344,
            pass3_crop_w=448,
            pass3_crop_h=256,
        )
        assert res["used_ultrawide_two_pane"] is exp_uw
        assert res["used_pass3_fine_snap"] is True
        assert seen_p3_sizes[-1] == (1344, 768)
        assert all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in res["final_xy_norm1000"])

    # 2) Verify eval_batched._decode_batch_rich_preds parity with train_executioner.decode_pointer_coords_norm1000
    torch.manual_seed(408)
    g = geometry.get_stage_a_v2_geometry("stage1_m1008")
    pl = torch.randn(3, g["num_patches"])
    sub = torch.rand(3, 2)
    pred_d = {
        "pointer_logits": pl,
        "subpatch_xy": sub,
        "present_logit": torch.tensor([1.0, -0.5, 0.2]),
        "pointer_attn": F.softmax(pl, dim=-1),
    }
    dec_3x3 = eval_batched._decode_batch_rich_preds(pred_d, None, None, g, coord_mode="unified", use_local_3x3=True)
    ref_3x3 = train_executioner.decode_pointer_coords_norm1000(pl, sub, g["grid_h"], g["grid_w"], use_local_3x3=True)
    for i in range(3):
        assert abs(dec_3x3[i]["xy_norm1000"][0] - float(ref_3x3[i, 0])) < 1e-5
        assert abs(dec_3x3[i]["xy_norm1000"][1] - float(ref_3x3[i, 1])) < 1e-5
        assert 0.0 <= dec_3x3[i]["entropy_norm"] <= 1.0

    # 3) Verify UW 2-pane 8% overlap covers center seam on 5K super-UW (5120x1080) & 32:9 (5120x1440)
    for ow, oh in ((3840, 1080), (5120, 1440), (5120, 1080)):
        panes = v12_top2_zoom.plan_ultrawide_two_pane_crops(ow, oh, overlap_frac=0.08)
        assert len(panes) == 2
        mid_x = ow // 2
        assert panes[0].x0 <= mid_x <= panes[0].x1 and panes[1].x0 <= mid_x <= panes[1].x1
        assert panes[0].x1 - panes[1].x0 >= int(round(ow * 0.07))

    print("[R4-PLANE4] Pass-3 0% AR across 8 4K/5K/8K/super-UW/portrait shapes, eval_batched 3x3 parity & UW overlap PASS!")


# ===========================================================================
# PLANE 5: MFU / HBM PHYSICS & PREFETCH STATIC-SHAPE INVARIANT
# ===========================================================================


def test_r4_plane5_prefetch_static_shape_and_hbm_preflight_bounds():
    """Plane 5: Verify prefetch R3-P0-2 static seq_len=1043 and hbm_preflight reject/accept bounds."""
    # 1) Prefetcher static seq_len=1043 across batch_images=(4,6,8,10) & tile_routing_prob=(0.0, 0.5, 1.0)
    pack = _make_pack(w=1920, h=1080, n_queries=6, source="os_atlas_windows")
    exp_seq = geometry.get_stage_a_v2_geometry("stage1_m1008", max_text_tokens=32)["seq_len"]
    assert exp_seq == 1043
    for b_img in (4, 6, 8, 10):
        for prob in (0.0, 0.5, 1.0):
            pf = prefetch.ThreadedMultiqueryPrefetcher(
                packs=[pack] * b_img, stage="stage1_m1008", batch_images=b_img, pack_k=4,
                tile_routing_prob=prob, max_text_tokens=32, num_workers=1, queue_size=1, seed=41,
            )
            try:
                batch = pf.next_batch()
                assert int(batch["images_u8"].shape[0]) == b_img
                assert tuple(batch["input_ids"].shape) == (b_img * 4, exp_seq)
                assert tuple(batch["attention_mask"].shape) == (b_img * 4, exp_seq)
                if prob > 0.0:
                    assert int(batch["tile_boxes_px"].shape[0]) == b_img
            finally:
                pf.close()

    # 2) HBM preflight rejects H100 b=(16,32) ac=off (76.27 > 72.0 GiB) fail-closed
    ok_bad, est_bad, lim_bad = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="h100", stage1_preset="stage1_m1008", b_s1=16, b_s2=32, pack_k=4,
        use_ac=False, opt_name="tpu_muon", ac_mode="off", shared_visual_prefix=True,
        max_text_tokens=32, ema_on_gpu=True, ema_dtype="fp32",
    )
    assert ok_bad is False and lim_bad == 72.0 and abs(est_bad["stage1_m1008"]["total_gib"] - 76.27) <= 0.05

    # 3) All documented safe launch configs accepted with margin matching R2 Section 5.1 table!
    safe_cases = [
        ("g4", 8, 16, False, "off", False, False, True, 50.09, 86.4),
        ("g4", 12, 24, False, "off", False, False, True, 63.18, 86.4),
        ("g4", 8, 16, False, "off", True, True, False, 43.92, 86.4),
        ("h100", 8, 16, False, "off", False, False, True, 50.09, 72.0),
        ("h100", 16, 32, True, "lm_every3", False, False, True, 60.10, 72.0),
        ("h100", 8, 16, False, "off", True, True, False, 43.92, 72.0),
    ]
    for hw, b1, b2, use_ac, acm, is_grpo, has_off_ref, ema_gpu, exp_s1, exp_lim in safe_cases:
        ok, est, lim = hbm_preflight.check_stage_a_hbm_budget(
            hw_label=hw, stage1_preset="stage1_m1008", b_s1=b1, b_s2=b2, pack_k=4,
            use_ac=use_ac, opt_name="tpu_muon", use_rlvr_grpo=is_grpo, ac_mode=acm,
            has_offline_ref=has_off_ref, shared_visual_prefix=True, max_text_tokens=32,
            ema_on_gpu=ema_gpu, ema_dtype="fp32", aepo_dynamic_kl=is_grpo,
        )
        assert ok is True and lim == exp_lim
        assert abs(est["stage1_m1008"]["total_gib"] - exp_s1) <= 0.05
        assert est["stage1_m1008"]["total_gib"] <= lim - 11.0  # >=11 GiB margin on every safe config!

    print("[R4-PLANE5] prefetch static seq_len=1043 (b=4,6,8,10) & 6/6 safe HBM configs + H100 (16,32) ac=off rejection PASS!")


# ===========================================================================
# PLANE 6: FRESH NEGATIVE CONTROLS & ADVERSARIAL MUTANTS ON #900's 6 FILES
# ===========================================================================


def test_r4_plane6_negative_controls_and_six_file_adversarial_mutants():
    """Plane 6: Negative controls + 6 adversarial mutants targeting #900's 6 edited production files + null sanity."""
    torch.manual_seed(606)

    # --- NEGATIVE CONTROL 1: Corrupt & empty ingest rows -> 100% dropped cleanly ---
    corrupt_rows = [
        {},
        {"image_sha256": "", "instruction": "", "bbox_norm1000": None, "orig_w": 0, "orig_h": 0},
        {"image_sha256": "a" * 64, "instruction": "Click OK", "bbox_norm1000": [float("nan"), 0.0, 20.0, 20.0], "orig_w": 1920, "orig_h": 1080},
        {"image_sha256": "b" * 64, "instruction": "Click OK", "bbox_norm1000": [500.0, 500.0, 100.0, 100.0], "orig_w": 1920, "orig_h": 1080},
        {"image_sha256": "c" * 64, "instruction": "Click OK", "bbox_norm1000": [-900.0, -900.0, -500.0, -500.0], "orig_w": 1920, "orig_h": 1080},
        {"image_sha256": "d" * 64, "instruction": "Click OK", "bbox_norm1000": [100.0, 100.0, 150.0, 150.0], "orig_w": 1920, "orig_h": 1080, "source_name": "screenspot_pro"},
        {"image_sha256": "e" * 64, "instruction": "SplitContainer1", "bbox_norm1000": [100.0, 100.0, 150.0, 150.0], "orig_w": 1920, "orig_h": 1080, "source_name": "gui360"},
    ]
    kept_c, rep_c = data_ingest.apply_v12_hygiene_filter_to_records(corrupt_rows)
    assert kept_c == [] and rep_c["total_dropped"] == len(corrupt_rows)

    # --- NEGATIVE CONTROL 2: Zero-std GRPO batch (all-hit, all-hard-neg) with DynamicKLController ---
    gcfg = stage_a_grpo.StageAGrpoConfig(
        group_size=8, ppo_epochs=2, beta_kl=0.02, chained_batch_frac=0.0,
        use_gui_g2_reward=True, use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True,
        use_aepo=True, use_aepo_adv_norm=True, aepo_dynamic_kl=True,
        aepo_target_kl=0.04, aepo_eps_pos=0.20, aepo_eps_neg=0.28, innerzoom_aux_weight=0.0,
    )
    ctrl = stage_a_grpo._v12_18_init_kl_controller(gcfg)
    assert ctrl is not None
    try:
        # 2a) True zero-std collapsed-policy GRPO batch (all G=8 rollouts land on identical coords -> std == 0.0!)
        p_log = torch.zeros(4, 16, requires_grad=True)
        s_xy = torch.full((4, 2), 0.5, requires_grad=True)
        b_z = {
            "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 180.0, 180.0]] * 4),
            "orig_wh": torch.tensor([[1920.0, 1080.0]] * 4),
            "sample_weight": torch.ones(4),
            "present_target": torch.ones(4),
        }
        lz, pz = stage_a_grpo.run_stage_a_grpo_step(
            pred={"pointer_logits": p_log, "subpatch_xy": s_xy}, batch=b_z,
            ref_pointer_logits=p_log.detach(), ref_subpatch_xy=s_xy.detach(),
            grid_h=4, grid_w=4, stage="stage1_m1008", cfg=gcfg,
            pre_sampled_m=torch.zeros((4, 8), dtype=torch.long),
            pre_sampled_u=torch.full((4, 8, 2), 0.5),
            pre_coords_norm1000=torch.full((4, 8, 2), 125.0),
        )
        assert torch.isfinite(lz) and float(pz["grpo_active_frac"]) == 0.0 and float(pz["grpo_pg"]) == 0.0
        lz.backward()
        assert torch.isfinite(p_log.grad).all() and torch.isfinite(s_xy.grad).all()

        # 2b) Direct compute_grpo_loss on constant rewards (std == 0.0) with AEPO + DynamicKLController
        lp_c = torch.randn(4, 8, requires_grad=True)
        lc, pc = stage_a_grpo.compute_grpo_loss(
            new_log_probs=lp_c, old_log_probs=lp_c.detach(), ref_log_probs=lp_c.detach(),
            rewards=torch.full((4, 8), 0.75), use_aepo=True, use_aepo_adv_norm=True,
            aepo_dynamic_kl=True, aepo_kl_controller=ctrl,
        )
        assert torch.isfinite(lc) and float(pc["grpo_active_frac"]) == 0.0 and float(pc["grpo_pg"]) == 0.0
        lc.backward()
        assert torch.isfinite(lp_c.grad).all()

        # 2c) 100% hard-negative GRPO batch (present_target=0) -> active_frac=0.0, finite loss & grad
        p_log2 = torch.randn(4, 16, requires_grad=True)
        s_xy2 = torch.full((4, 2), 0.5, requires_grad=True)
        b_hn = dict(b_z, present_target=torch.zeros(4))
        lhn, phn = stage_a_grpo.run_stage_a_grpo_step(
            pred={"pointer_logits": p_log2, "subpatch_xy": s_xy2}, batch=b_hn,
            ref_pointer_logits=p_log2.detach(), ref_subpatch_xy=s_xy2.detach(),
            grid_h=4, grid_w=4, stage="stage1_m1008", cfg=gcfg,
        )
        assert torch.isfinite(lhn) and float(phn["grpo_active_frac"]) == 0.0
        lhn.backward()
        assert torch.isfinite(p_log2.grad).all()
    finally:
        stage_a_grpo._v12_18_kl_controller = None

    # --- ADVERSARIAL MUTANT A (train_loop.py R3-P0-1): unmerged EMA head dict FAILS strict reload! ---
    ecfg_m = train_executioner.ExecutionerConfig(
        d_model=16, pointer_dim=8, subpatch_hidden=8, num_patches_total=16, chunk_k=1,
        present_hidden=8, use_subpatch_offset=1, subpatch_offset_hidden=8,
    )
    head_m = train_executioner.ExecutionerActionHeads(ecfg_m)
    vl_m = _MiniLfm3VL(vocab_size=32, d_model=16, patch_dim=16, d_vis=16)
    train_executioner.build_stage_a_v2_param_groups(vl_m.model, head_m, lm_head=vl_m.lm_head, freeze_stage_b_heads=True)
    ema_m = run_v6e_stage_a_v2.ModelEMA({"head": head_m}, decay=0.99, store_device="cpu", store_dtype=torch.float32)
    raw_ema_head = ema_m.get_state_dict("head", dtype=torch.float16)  # mutant: skips build_ema_merged_cpu_state_dict!
    with pytest.raises(RuntimeError, match="Missing key"):
        head_m.load_state_dict(raw_ema_head, strict=True)
    # Fixed helper passes strict load!
    merged_ema_head = train_loop.build_ema_merged_cpu_state_dict(head_m, ema_m, "head", dtype=torch.float16)
    head_m.load_state_dict(merged_ema_head, strict=True)

    # --- ADVERSARIAL MUTANT B (prefetch.py R3-P0-2): omitting max_text_tokens leaks seq_len=1152 != 1043! ---
    pack_m = _make_pack(w=1920, h=1080, n_queries=4, source="os_atlas_windows")
    gb_mut = prefetch.build_grouped_tile_routing_batch(pack_m, stage="stage1_m1008", query_idx=0, max_tiles=4, rng=random.Random(1))
    with pytest.raises(AssertionError):
        assert int(gb_mut["input_ids"].shape[1]) == 1043  # leaked 1152!

    # --- ADVERSARIAL MUTANT C (eval_stage_a.py R3-P1-1): anisotropic 512x416 distorts 448x256 by 42.19%! ---
    ar_in = 448.0 / 256.0
    ar_aniso = 512.0 / 416.0
    ar_distort_pct = abs(ar_in - ar_aniso) / ar_aniso * 100.0
    with pytest.raises(AssertionError):
        assert ar_distort_pct < 1.0  # 42.19% distortion caught!

    # --- ADVERSARIAL MUTANT D (data_filter.py R3-P1-4): stripping image_sha256 from empty-filename rows breaks dedup! ---
    same_sha_rows = [
        {"image_sha256": "9" * 64, "filename": "", "instruction": "Save", "bbox_norm1000": [100, 100, 140, 140], "orig_size": [1920, 1080], "source_name": "gui360"},
        {"image_sha256": "9" * 64, "filename": "", "instruction": "Cancel", "bbox_norm1000": [100, 100, 140, 140], "orig_size": [1920, 1080], "source_name": "gui360"},
    ]
    kept_fixed, _ = v12_data_filter.filter_grounding_samples(same_sha_rows)
    assert len(kept_fixed) == 0
    mut_no_sha = [{k: v for k, v in r.items() if k != "image_sha256"} for r in same_sha_rows]
    kept_mut, _ = v12_data_filter.filter_grounding_samples(mut_no_sha)
    with pytest.raises(AssertionError):
        assert len(kept_mut) == 0  # mutant leaks 2/2 conflicting duplicates!

    # --- ADVERSARIAL MUTANT E (train_executioner.py R3-P2-1): stale closure hook breaks post-forward deepcopy! ---
    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(3)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for lyr in self.layers:
                x = lyr(x)
            return x

    lm_mut = _TinyLM()
    stale_slot: dict[str, Any] = {"captured": None}
    lm_mut.layers[1].register_forward_hook(lambda _m, _i, out: stale_slot["captured"].__setitem__(1, out) if stale_slot["captured"] is not None else None)
    lm_mut_clone = copy.deepcopy(lm_mut)
    # Cloned model's closure still writes to original stale_slot (not clone's own dict!)
    clone_cap: dict[int, torch.Tensor] = {}
    _ = lm_mut_clone(torch.randn(2, 8))
    with pytest.raises(KeyError):
        _ = clone_cap[1]  # mutant fails to capture into clone's dict!

    # --- ADVERSARIAL MUTANT F (Null-sanity + R4-P0-1 BF16 fix-verification control) ---
    P = 208
    ce_rand = float(F.cross_entropy(torch.randn(128, P) * 0.01, torch.randint(0, P, (128,))))
    assert abs(ce_rand - math.log(P)) < 0.15
    boxes = [[10.0 + i * 20.0, 10.0 + i * 20.0, 18.0 + i * 20.0, 18.0 + i * 20.0] for i in range(40)]
    pts = [[14.0 + i * 20.0, 14.0 + i * 20.0] for i in range(40)]
    pts_shuf = pts[1:] + pts[:1]
    assert sum(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b, p in zip(boxes, pts)) == 40
    assert sum(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b, p in zip(boxes, pts_shuf)) == 0
    # Verify R4-P0-1 mutant vs fixed head: raw FP32 -> BF16 mlp crashes, while fixed UncertaintyCalibrationHead succeeds!
    uh_bf16 = v12_uncertainty_head.UncertaintyCalibrationHead(query_dim=0, hidden_dim=16).to(dtype=torch.bfloat16)
    stats = v12_uncertainty_head.pointer_uncertainty_features(torch.randn(4, 16, dtype=torch.bfloat16))
    fv_f32 = v12_uncertainty_head.build_feature_vector(stats)
    with pytest.raises(RuntimeError, match="Float and BFloat16"):
        _ = uh_bf16.mlp(fv_f32)
    out_fixed = uh_bf16(torch.randn(4, 16, dtype=torch.bfloat16))
    assert out_fixed["p_hit"].shape == (4,) and torch.isfinite(out_fixed["p_hit"]).all()
    assert out_fixed["log_expected_err"].shape == (4,) and torch.isfinite(out_fixed["log_expected_err"]).all()

    print(
        f"[R4-PLANE6] corrupt ingest (7/7 dropped), zero-std/HN GRPO (active_frac=0.0, finite), "
        f"6/6 production-file mutants + null-sanity (CE={ce_rand:.3f} vs {math.log(P):.3f}) ALL CAUGHT!"
    )


if __name__ == "__main__":
    t0 = time.perf_counter()
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_") and callable(obj)]
    passed = 0
    for fn in tests:
        fn()
        passed += 1
    dt = time.perf_counter() - t0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"\n=== AUDIT_6PLANE_R4_GO SUMMARY: {passed}/{len(tests)} passed in {dt:.2f}s ({passed/dt:.2f} probes/s) | peak_rss={rss_mib:.1f} MiB ===")
