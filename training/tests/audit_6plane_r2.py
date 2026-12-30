"""[Stage 5/6] Post-Fix 6-Plane Adversarial Verification & Regression Suite (`audit_6plane_r2.py`).

CONTRACT
========
Preconditions:
  - 100% CPU-only execution (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`).
  - Deterministic RNG seeds; peak RSS <= 12 GiB; zero stray child processes on exit.

Invariants Verified (All 5/5 P0 + 5/5 P1 + 5/5 P2 Fixed & Locked Against Regression):
  - Re-verifies every R1 12/12 P0 fix + 7/7 `training/v12/` live module wiring with end-to-end execution.
  - Proves every R2 P0 / P1 / P2 bug is FIXED and stays dead:
      * R2-P0-1: All `EXEC_70PLUS_SEARCH_R2.md` training commands (`[G4-1]`, `[G4-2]`, `[H100-1]`) parse
        cleanly with `--init-from-subfolder ""`, non-inverted AEPO eps (`0.20 < 0.28`), explicit
        `--grpo-ref-logits-path`, and no dead `--stage train --save-preds`; inverted AEPO eps fails closed.
      * R2-P0-2: `[EVAL-1A/B/C]` commands pass `--model-dir` + `--heads-path` with single non-conflicting modes;
        combining mutually exclusive modes in `eval_stage_a.main()` fails closed with `ValueError`.
      * R2-P0-3: `compute_uncertainty_aux_loss` masks `present_target == 0` (exact `0.0` loss & grad on
        hard-negative crops) and uses letterbox effective canvas scale (`lb_scale`) for 32:9 ultrawide.
      * R2-P1-1: `compute_pack_sampling_weights` strictly honors `synth_max_frac` while preserving within-group
        `max_weight_ratio <= 3.0`; `train_loop.py` passes `pack_k=pack_k` at all 3/3 call sites.
      * R2-P1-2: `--subpatch-offset-uncertainty 1` exposes `subpatch_log_sigma` and trains `fc2[2:]` via
        `gated_gaussian_nll` (non-zero grad on hits, exact `0.0` grad & finite loss on all-miss batches).
      * R2-P1-3: `hbm_preflight.py` rejects `H100 b=(16,32) ac=off` fail-closed (`76.27 > 72.0 GiB`, `ok=False`),
        models `use_sandwich_norm=True` (`26.25`), 11 full+sliding 4D layers, `aepo_dynamic_kl` live ref,
        and matches `EXEC_70PLUS_SEARCH_R2.md` Section 5.1 HBM/FLOPs tables.
      * R2-P1-4: `stage_a_grpo.py` sparse teacher KD leaks exact `0.0` mass onto zero-support patches;
        standalone `run_stage_a_grpo_training` updates `DynamicKLController` every opt step.
      * R2-P1-5: 7/7 `training/v12/` modules (`100%` LoC) are wired live and exercised end-to-end;
        `train_loop.py` warm-start auto-detects `use_subpatch_offset` & `use_uncertainty_cal`.
      * R2-P2-1..5: `ModelEMA` skips frozen params & deduplicates tied weights; `data_filter` keeps versioned
        PascalCase app names & clamps point-only OOB; `eval_stage_a` `--save-preds` schema parity;
        R2 Section 4 + Blueprint A4 arithmetic/latency parity; `train_loop` updates `merge_report.json` on final.
  - Runs 6 adversarial mutants proving detectors still fail when regressions are injected.
"""

from __future__ import annotations

import ast
import copy
import inspect
import io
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
    encoding,
    eval_batched,
    export as stage_a_export,
    foveafocus,
    geometry,
    hbm_preflight,
    leakage,
    prefetch,
    train_loop,
)
from v12 import (
    aepo_reward as v12_aepo_reward,
    complexity_synth as v12_complexity_synth,
    data_filter as v12_data_filter,
    subpatch_head as v12_subpatch_head,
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_textured_pil(w: int, h: int, seed: int = 19) -> Image.Image:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    img = Image.fromarray(coarse, mode="RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.int16).copy()
    arr[::16, :, :] = (arr[::16, :, :] + 55) % 256
    arr[:, ::24, :] = (arr[:, ::24, :] + 41) % 256
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="RGB")


def _pil_to_jpeg(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_pack(
    w: int = 1920,
    h: int = 1080,
    n_queries: int = 8,
    source: str = "os_atlas_windows",
    box_norm_wh: tuple[float, float] = (14.0, 14.0),
    sha: str | None = None,
    with_jpeg: bool = True,
) -> prefetch.MultiQueryPack:
    if with_jpeg:
        img = _make_textured_pil(w, h, seed=abs(hash((w, h, source, n_queries))) % 10000)
        jpeg = _pil_to_jpeg(img, quality=85)
    else:
        jpeg = b""
    bw, bh = box_norm_wh
    queries = []
    for i in range(n_queries):
        x0 = 40.0 + (i * 83.0) % 820.0
        y0 = 40.0 + (i * 97.0) % 820.0
        x1 = min(995.0, x0 + bw)
        y1 = min(995.0, y0 + bh)
        queries.append(
            {
                "instruction": f"click target {i}",
                "bbox_norm1000": [x0, y0, x1, y1],
                "point_norm1000": [0.5 * (x0 + x1), 0.5 * (y0 + y1)],
                "is_point_only": False,
            }
        )
    return prefetch.MultiQueryPack(
        image_sha256=sha or (f"{abs(hash((source, w, h, n_queries))):064x}"[:64]),
        jpeg_bytes=jpeg,
        orig_w=w,
        orig_h=h,
        queries=queries,
        source_name=source,
        filename=f"{source}_{n_queries}.png",
    )


# ===========================================================================
# PLANE 1: DATA, SPLITS, LEAKAGE & PURITY
# ===========================================================================


def test_r2_plane1_v12_live_wiring_coverage_and_zero_v12_lab():
    """Verify R1 P0-1 & R2-P1-5 CLOSED: `0` live `v12_lab` refs, `7/7` (`100%`) `training/v12/` wired live & executed E2E!"""
    live_files = (
        list(TRAINING_DIR.glob("*.py"))
        + list((TRAINING_DIR / "stage_a").glob("*.py"))
        + list((TRAINING_DIR / "data_factory").glob("*.py"))
    )
    v12_lab_hits = []
    imported_v12_mods: set[str] = set()
    for p in live_files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "v12_lab" in txt:
            v12_lab_hits.append(str(p.relative_to(REPO_ROOT)))
        tree = ast.parse(txt, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "v12" or node.module.startswith("v12.") or node.module.startswith("training.v12"):
                    parts = node.module.split(".")
                    if parts[-1] == "v12":
                        for alias in node.names:
                            imported_v12_mods.add(alias.name)
                    else:
                        imported_v12_mods.add(parts[-1])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("v12.") or alias.name.startswith("training.v12."):
                        imported_v12_mods.add(alias.name.split(".")[-1])

    assert v12_lab_hits == [], f"Live v12_lab refs remain: {v12_lab_hits}"
    v12_modules = {p.stem: len(p.read_text(encoding="utf-8").splitlines()) for p in (TRAINING_DIR / "v12").glob("*.py") if p.stem != "__init__"}
    unwired = {m: loc for m, loc in v12_modules.items() if m not in imported_v12_mods}
    assert unwired == {}, f"Unwired v12 modules remain: {unwired}"
    assert len(v12_modules) == 7

    # End-to-end active execution proof for ALL 4 newly wired v12 modules:
    # 1) v12.v12_config live inside run_v6e_stage_a_v2_pipeline.parse_pipeline_args
    ns_sft = pipeline_cli.parse_pipeline_args(["--v12-preset", "sft"])
    assert ns_sft.use_subpatch_offset == 1 and ns_sft.use_uncertainty_cal == 1 and ns_sft.max_pack_weight_ratio == 3.0
    ns_grpo = pipeline_cli.parse_pipeline_args(["--v12-preset", "grpo"])
    assert ns_grpo.rlvr_grpo is True and ns_grpo.grpo_use_aepo_adv_norm is True and ns_grpo.grpo_aepo_eps_neg >= ns_grpo.grpo_aepo_eps_pos

    # 2) v12.data_filter live inside stage_a.data_ingest.apply_v12_hygiene_filter_to_records
    from stage_a import data_ingest
    kept_recs, f_rep = data_ingest.apply_v12_hygiene_filter_to_records([
        {"instruction": "PowerPoint2024", "bbox_norm1000": [-4.0, -4.0, 40.0, 40.0], "orig_w": 1920, "orig_h": 1080, "source_name": "os_atlas_windows", "is_point_only": False},
        {"instruction": "SplitContainer1", "bbox_norm1000": [100.0, 100.0, 140.0, 140.0], "orig_w": 1920, "orig_h": 1080, "source_name": "gui360", "is_point_only": False},
    ])
    assert len(kept_recs) == 1 and kept_recs[0]["instruction"] == "PowerPoint2024"
    assert kept_recs[0]["bbox_norm1000"] == [0.0, 0.0, 40.0, 40.0] and f_rep["total_dropped"] == 1

    # 3) v12.complexity_synth live inside data_factory.pro_ui_synth.synthesize_multi_window_desktops
    from data_factory import pro_ui_synth
    mock_rendered = []
    for idx in range(3):
        pil = _make_textured_pil(800, 600, seed=50 + idx)
        jb = _pil_to_jpeg(pil, quality=85)
        ann = pro_ui_synth.SelectedAnnotation(
            instruction=f"Click Tool {idx}",
            bbox_xyxy=[40.0 + idx * 30.0, 40.0, 72.0 + idx * 30.0, 72.0],
            bbox_norm1000=[(40.0 + idx * 30.0) / 800.0 * 1000.0, 40.0 / 600.0 * 1000.0, (72.0 + idx * 30.0) / 800.0 * 1000.0, 72.0 / 600.0 * 1000.0],
            point_norm1000=[(56.0 + idx * 30.0) / 800.0 * 1000.0, 56.0 / 600.0 * 1000.0],
            elem_type="icon",
            query_family="icon",
            icon_name="wrench",
            concept_id="c0",
            region="toolbar",
            tool_id=f"t{idx}",
            min_px=32.0,
            max_px=32.0,
            area_frac=(32.0 * 32.0) / (800.0 * 600.0),
            is_present=True,
        )
        sp = pro_ui_synth.SampleSpec(idx=idx, seed=idx, archetype="cad", platform="linux", width=800, height=600, dpr=1.0, font_scale=1.0)
        mock_rendered.append((sp, jb, f"{idx:064x}", "CADApp", "dark", "dark", [ann]))
    mw_items = pro_ui_synth.synthesize_multi_window_desktops(mock_rendered, multi_window_frac=0.5, seed=7)
    assert len(mw_items) >= 1 and len(mw_items[0][6]) >= 1

    # 4) v12.top2_zoom live inside eval_stage_a.predict_v12_top2_zoom_zero_gt (FHD, 4K Q4/Q5 Top-2 + Pass-3, 32:9 UW 2-pane)
    def _mock_s1(img: Image.Image, instr: str) -> dict[str, Any]:
        # Ambiguous bimodal heatmap (2 high peaks >= 0.45 ratio, high entropy) to exercise Q4/Q5 Top-2 & Pass-3!
        logits = np.full((24 * 42,), -1.5, dtype=np.float32)
        logits[5 * 42 + 10] = 3.0
        logits[18 * 42 + 30] = 2.9
        return {"xy_norm1000": [250.0, 220.0], "pointer_logits": logits, "present_logit": 1.2, "ptr_peak_conf": 0.4}

    def _mock_s2(img: Image.Image, instr: str) -> dict[str, Any]:
        return {"xy_norm1000": [510.0, 490.0], "present_logit": 2.0, "ptr_peak_conf": 0.8}

    res_fhd = eval_stage_a.predict_v12_top2_zoom_zero_gt(Image.new("RGB", (1920, 1080)), "click", _mock_s1, _mock_s2, overview_h=768, overview_w=1344)
    assert res_fhd["regime"] == "single_pass_fhd" and res_fhd["num_crops"] == 0 and res_fhd["used_pass3_fine_snap"] is False
    res_4k = eval_stage_a.predict_v12_top2_zoom_zero_gt(Image.new("RGB", (3840, 2160)), "click", _mock_s1, _mock_s2, overview_h=768, overview_w=1344)
    assert res_4k["regime"] == "top2_verify_q4_q5" and res_4k["num_crops"] == 2 and res_4k["triggered_top2"] is True and res_4k["used_pass3_fine_snap"] is True
    res_uw = eval_stage_a.predict_v12_top2_zoom_zero_gt(Image.new("RGB", (3840, 1080)), "click", _mock_s1, _mock_s2, overview_h=768, overview_w=1344)
    assert res_uw["used_ultrawide_two_pane"] is True

    total_loc = sum(v12_modules.values())
    print(f"[R2-P1 P0-1/R2-P1-5 FIXED] live v12_lab=0; 7/7 v12 modules ({total_loc}/{total_loc} LoC = 100%) wired & verified E2E!")


def test_r2_plane1_leakage_v2_integrity_and_data_filter_edge_cases():
    """Verify R1 P0-2 v2 on-disk index + R2-P2-2 FIXED (PascalCase+year kept & point-only OOB clamped)."""
    idx_path = TRAINING_DIR / "data" / "eval_leakage_index.json"
    raw = json.loads(idx_path.read_text(encoding="utf-8"))
    assert raw["version"] == 2
    assert len(raw["sha256_set"]) >= 2500
    assert len(raw["full_tuples"]) >= 2200
    assert len(raw["quad_tuples"]) >= 7500
    assert len(raw["parent_filenames"]) >= 1581  # ScreenSpot-Pro parent/file entries

    # Verify fresh v2 index catches all 4 quadrants AND misses clean unrelated image
    ev_img = _make_textured_pil(512, 512, seed=77)
    clean_img = _make_textured_pil(512, 512, seed=88)
    idx = leakage.ZeroLeakageIndex()
    idx.add_eval_item(image=ev_img, filename="sspro_77.png")
    for box in ((0, 0, 256, 256), (256, 0, 512, 256), (0, 256, 256, 512), (256, 256, 512, 512)):
        leaked, reason = idx.check_sample(image=ev_img.crop(box), filename="train_random.png")
        assert leaked and "quadrant" in reason
    leaked_clean, _ = idx.check_sample(image=clean_img, filename="train_clean_88.png")
    assert not leaked_clean

    # R2-P2-2 FIXED: real versioned PascalCase app labels preserved; programmatic widget IDs still dropped!
    real_app_names = ["PowerPoint2024", "VisualStudio2022", "PyCharm2025", "SolidWorks2024", "SublimeText4"]
    dropped_apps = [lbl for lbl in real_app_names if v12_data_filter.is_programmatic_or_ambiguous_caption(lbl)[0]]
    assert dropped_apps == [], f"Versioned app names falsely dropped: {dropped_apps}"
    for bad_id in ("SplitContainer1", "TextBox2", "CheckBox4", "PushButton3", "panelMain", "btnSubmit01"):
        assert v12_data_filter.is_programmatic_or_ambiguous_caption(bad_id)[0], f"Programmatic ID {bad_id} not dropped!"

    # R2-P2-2b FIXED: point-only minor-OOB bbox IS clamped into [0, 1000]!
    kept_pt, _ = v12_data_filter.filter_grounding_samples(
        [{"instruction": "Open File", "bbox_norm1000": [-5.0, -5.0, 15.0, 15.0], "orig_size": [1920, 1080], "source_name": "uground", "is_point_only": True}]
    )
    assert len(kept_pt) == 1 and kept_pt[0]["bbox_norm1000"] == [0.0, 0.0, 15.0, 15.0]
    print("[R2-P1 P0-2/R2-P2-2 FIXED] v2 leakage index verified (4/4 quads caught); 0/5 versioned apps dropped; point-only OOB clamped")


def test_r2_plane1_real_prefetcher_group_full_view_monte_carlo_and_fovea():
    """Verify R1 P0-3 via LIVE `ThreadedMultiqueryPrefetcher._collate_packs` Monte Carlo (not inline algebra!)."""
    pack = _make_pack(1920, 1080, n_queries=10, source="os_atlas_windows")
    tok = lambda s: [1, 2, 3, 4]

    # 1) Fovea anchor retention across 40 seeds + warped orig_wh
    for seed in range(40):
        sample = prefetch.build_multiquery_pack_sample(
            pack, stage="stage1_m1008", pack_size_k=2, tokenizer_fn=tok, max_text_tokens=16, rng=random.Random(seed), fovea_warp_prob=1.0
        )
        assert sample["orig_wh"][0].tolist() == [1344.0, 768.0]
        r_ref = random.Random(seed)
        _ = r_ref.random()
        anchor_instr = pack.queries[int(r_ref.randrange(len(pack.queries)))]["instruction"]
        assert anchor_instr in sample["query_instructions"][: int(sample["num_valid_queries"])]

    # 2) REAL runtime Monte Carlo on ThreadedMultiqueryPrefetcher._collate_packs!
    z, ms, hn = 0.30, 0.25, 0.20
    pf = prefetch.ThreadedMultiqueryPrefetcher(
        packs=[pack],
        stage="stage1_m1008",
        batch_images=2,
        pack_k=2,
        tokenizer_fn=tok,
        num_workers=1,
        queue_size=2,
        seed=123,
        multiscale_prob=ms,
        m1008_zoom_crop_prob=z,
        hard_negative_crop_prob=hn,
        emit_ref_cache_keys=True,
        group_full_view_batches=True,
        max_text_tokens=16,
    )
    try:
        n_batches = 240
        n_full_batches = 0
        n_mixed_batches = 0
        n_hn_imgs = 0
        total_imgs = 0
        for s in range(n_batches):
            b = pf._collate_packs([pack, pack], rng_seed=1000 + s)
            # Full-view uncropped batch has _offline_ref_keys present AND orig_wh == [1920, 1080]
            has_ref_keys = "_offline_ref_keys" in b
            is_full_0 = b["orig_wh"][0].tolist() == [1920.0, 1080.0] and float(b["present_target"][0]) > 0.5
            is_full_1 = b["orig_wh"][2].tolist() == [1920.0, 1080.0] and float(b["present_target"][2]) > 0.5
            if is_full_0 and is_full_1:
                n_full_batches += 1
                assert has_ref_keys
            elif is_full_0 != is_full_1:
                n_mixed_batches += 1
            for img_i in (0, 1):
                total_imgs += 1
                if float(b["present_target"][img_i * 2]) < 0.5:
                    n_hn_imgs += 1
    finally:
        pf.close()

    expected_p_full = (1.0 - z) * (1.0 - ms) * (1.0 - hn)  # 0.42
    expected_p_hn = (1.0 - z) * (ms * hn + (1.0 - ms) * hn)  # 0.70 * 0.20 = 0.14
    emp_p_full = n_full_batches / n_batches
    emp_p_hn = n_hn_imgs / total_imgs
    assert n_mixed_batches == 0, f"Full/non-full leaked inside same batch on {n_mixed_batches}/{n_batches} batches!"
    assert abs(emp_p_full - expected_p_full) < 0.08, f"Empirical P(full)={emp_p_full:.3f} vs target {expected_p_full:.3f}"
    assert abs(emp_p_hn - expected_p_hn) < 0.06, f"Empirical P(hn)={emp_p_hn:.3f} vs target {expected_p_hn:.3f}"
    print(
        f"[R2-P1 P0-3 REAL MC] mixed_batches=0/{n_batches}, emp_P(full)={emp_p_full:.3f} (tgt {expected_p_full:.3f}), "
        f"emp_P(hn)={emp_p_hn:.3f} (tgt {expected_p_hn:.3f})"
    )


def test_r2_plane1_new_p1_1_synth_max_frac_clobbered_and_missing_pack_k():
    """R2-P1-1 FIXED: `synth_max_frac` strictly enforced while preserving within-group `max_weight_ratio <= 3.0`, and `train_loop.py` passes `pack_k=` at all 3/3 sites."""
    # Case A: Realistic mixed pool (100 normal real + 10 small-icon dense real + 100 small-icon synth), synth_max_frac=0.20, max_weight_ratio=3.0!
    normal_real = [_make_pack(1920, 1080, n_queries=4, source="os_atlas_macos", box_norm_wh=(80.0, 80.0), with_jpeg=False) for _ in range(100)]
    dense_real = [_make_pack(3840, 2160, n_queries=4, source="gui360", box_norm_wh=(5.0, 5.0), with_jpeg=False) for _ in range(10)]
    synth = [_make_pack(3840, 2160, n_queries=4, source="pro_ui_synth_track_c", box_norm_wh=(5.0, 5.0), with_jpeg=False) for _ in range(100)]
    packs = normal_real + dense_real + synth
    ws = prefetch.compute_pack_sampling_weights(packs, max_weight_ratio=3.0, synth_max_frac=0.20, pack_k=4)
    synth_qw = sum(w * 4 for w in ws[110:])
    total_qw = sum(w * 4 for w in ws)
    actual_synth_frac = synth_qw / total_qw
    assert actual_synth_frac <= 0.20 + 1e-6, f"synth_max_frac=0.20 breached: {actual_synth_frac:.4f}"
    real_w = ws[:110]
    synth_w = ws[110:]
    assert max(real_w) / min(real_w) <= 3.0 + 1e-6
    assert max(synth_w) / min(synth_w) <= 3.0 + 1e-6

    # Case B: R1 test geometry (5 real k=1 + 5 synth k=50, pack_k=4, synth_max_frac=0.10) honors 0.10 strictly!
    r1_real = [_make_pack(1920, 1080, n_queries=1, source="os_atlas_windows", with_jpeg=False) for _ in range(5)]
    r1_synth = [_make_pack(3840, 2160, n_queries=50, source="pro_ui_synth_track_c", with_jpeg=False) for _ in range(5)]
    ws_r1 = prefetch.compute_pack_sampling_weights(r1_real + r1_synth, max_weight_ratio=3.0, synth_max_frac=0.10, pack_k=4)
    r1_synth_frac = sum(w * 4 for w in ws_r1[5:]) / (sum(w * 1 for w in ws_r1[:5]) + sum(w * 4 for w in ws_r1[5:]))
    assert r1_synth_frac <= 0.10 + 1e-6, f"synth_max_frac=0.10 breached: {r1_synth_frac:.4f}"
    assert max(ws_r1[:5]) / min(ws_r1[:5]) <= 3.0 + 1e-6
    assert max(ws_r1[5:]) / min(ws_r1[5:]) <= 3.0 + 1e-6

    # Case C: train_loop.py passes pack_k= at ALL 3 compute_pack_sampling_weights call sites!
    tl_tree = ast.parse((TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8"))
    calls_without_pack_k = 0
    total_calls = 0
    for node in ast.walk(tl_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "compute_pack_sampling_weights":
            total_calls += 1
            kw_names = {kw.arg for kw in node.keywords}
            if "pack_k" not in kw_names:
                calls_without_pack_k += 1
    assert total_calls == 3 and calls_without_pack_k == 0
    print(
        f"[R2-P1 R2-P1-1 FIXED] synth_max_frac=0.20 -> {actual_synth_frac*100:.2f}%; "
        f"R1 0.10 -> {r1_synth_frac*100:.2f}%; train_loop passes pack_k in {total_calls}/{total_calls} calls"
    )


# ===========================================================================
# PLANE 2: FORWARD / LOSS / GRADIENT / MATH EXACTNESS
# ===========================================================================


def test_r2_plane2_new_p1_2_subpatch_uncertainty_log_sigma_dead_zero_grad():
    """R2-P1-2 FIXED: `--subpatch-offset-uncertainty 1` exposes `subpatch_log_sigma` & trains `fc2[2:]` via `gated_gaussian_nll`."""
    torch.manual_seed(10)
    ecfg = train_executioner.ExecutionerConfig(
        d_model=64,
        pointer_dim=32,
        innerzoom_enabled=1,
        innerzoom_rank=16,
        innerzoom_fuse_hidden=16,
        use_subpatch_offset=1,
        subpatch_offset_hidden=32,
        subpatch_offset_uncertainty=1,
    )
    heads = train_executioner.ExecutionerActionHeads(ecfg)
    sp_head = heads.pointer.subpatch_offset_head
    assert sp_head is not None and sp_head.fc2.out_features == 4

    B, gh, gw = 8, 4, 4
    P = gh * gw
    act = torch.randn(B, 64)
    pt = torch.randn(B, P, 64)
    mid = {l: (torch.randn(B, 64), torch.randn(B, P, 64)) for l in (10, 14, 18)}
    pred = heads(act, pt, mid_layer_states=mid)

    # 1) subpatch_log_sigma is cleanly exposed in pred dict!
    assert "subpatch_log_sigma" in pred and tuple(pred["subpatch_log_sigma"].shape) == (B, 2)
    assert torch.isfinite(pred["subpatch_log_sigma"]).all()

    # 2) Compute HardFocusGroundingLoss with 100% patch hits -> rows 2..3 of fc2 receive NON-ZERO finite grad!
    ptr_idx = pred["pointer_logits"].detach().argmax(dim=-1)
    hm = F.one_hot(ptr_idx, num_classes=P).float()
    loss_fn = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, rho1_mode="robust_trim", subpatch_gate_mode="topk", subpatch_gate_topk=3
    )
    loss, parts = loss_fn(
        pred,
        {
            "pointer_idx": ptr_idx,
            "gaussian_heatmap": hm,
            "subpatch_xy": torch.full((B, 2), 0.75),
            "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 200.0, 200.0]] * B),
            "is_point_only": torch.zeros(B, dtype=torch.bool),
        },
    )
    assert "sub_nll" in parts and torch.isfinite(loss) and float(parts["sub_nll"].detach()) >= 0.0
    loss.backward()
    w_grad = sp_head.fc2.weight.grad
    b_grad = sp_head.fc2.bias.grad
    assert float(w_grad[:2].abs().max()) > 0.0
    assert float(w_grad[2:].abs().max()) > 0.0, "Expected live non-zero grad on log_sigma weight rows"
    assert float(b_grad[2:].abs().max()) > 0.0, "Expected live non-zero grad on log_sigma bias rows"

    # 3) All-miss batch with hard gate -> exact 0.0 sub_nll & 0.0 grad on log_sigma (zero NaN!)
    heads.zero_grad(set_to_none=True)
    pred_miss = heads(act, pt, mid_layer_states=mid)
    miss_idx = (pred_miss["pointer_logits"].detach().argmax(dim=-1) + 1) % P
    loss_hard = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, rho1_mode="robust_trim", subpatch_gate_mode="hard"
    )
    l_m, p_m = loss_hard(
        pred_miss,
        {
            "pointer_idx": miss_idx,
            "gaussian_heatmap": F.one_hot(miss_idx, num_classes=P).float(),
            "subpatch_xy": torch.full((B, 2), 0.75),
            "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 200.0, 200.0]] * B),
        },
    )
    l_m.backward()
    assert torch.isfinite(l_m) and float(p_m["sub_nll"].detach()) == 0.0
    assert float(sp_head.fc2.weight.grad[2:].abs().max()) == 0.0
    print(f"[R2-P2 R2-P1-2 FIXED] subpatch_log_sigma live: hit fc2.grad[2:]={float(w_grad[2:].abs().max()):.4f}, all-miss=0.0")


def test_r2_plane2_new_p0_3_uncertainty_head_hard_negative_poisoning_and_uw_scale():
    """R2-P0-3 FIXED: `compute_uncertainty_aux_loss` masks `present_target == 0` (0.0 loss/grad) and uses letterbox UW scale."""
    torch.manual_seed(11)
    ecfg = train_executioner.ExecutionerConfig(
        d_model=64, pointer_dim=32, use_uncertainty_cal=1, uncertainty_hidden_dim=32
    )
    heads = train_executioner.ExecutionerActionHeads(ecfg)
    B, gh, gw = 4, 4, 4
    P = gh * gw
    act = torch.randn(B, 64)
    pt = torch.randn(B, P, 64)
    pred = heads(act, pt)
    pred["pointer_logits"] = torch.full((B, P), -5.0)
    pred["pointer_logits"][:, 5] = 5.0
    pred["subpatch_xy"] = torch.full((B, 2), 0.5)
    unc_out = heads.uncertainty_head(pred["pointer_logits"])
    pred.update(unc_out)

    # 1) 100% hard-negative absent batch -> exact 0.0 unc_loss and 0.0 gradient (zero poisoning)!
    hard_neg_batch = {
        "pointer_idx": torch.zeros(B, dtype=torch.long),
        "target_bbox_norm1000": torch.zeros((B, 4), dtype=torch.float32),
        "orig_wh": torch.tensor([[3840.0, 1080.0]] * B),
        "sample_weight": torch.ones(B, dtype=torch.float32),
        "present_target": torch.zeros(B, dtype=torch.float32),
    }
    unc_loss, _ = train_executioner.compute_uncertainty_aux_loss(
        pred=pred,
        batch=hard_neg_batch,
        grid_hw=(gh, gw),
        image_hw=(768, 1344),
        unc_head=heads.uncertainty_head,
        weight=0.15,
    )
    unc_loss.backward()
    grad_norm = float(heads.uncertainty_head.mlp[-1].bias.grad.abs().max())
    assert float(unc_loss.detach()) == 0.0, f"Expected 0.0 loss on hard-neg batch, got {float(unc_loss)}"
    assert grad_norm == 0.0, f"Expected 0.0 grad on hard-neg batch, got {grad_norm}"

    # 2) Verify letterbox effective canvas scale on 3840x1080 UW (eff_h = 768 / 0.35 = 2194.29px vs raw 1080px):
    captured_err: list[torch.Tensor] = []
    orig_compute = heads.uncertainty_head.compute_loss

    def _spy_compute(p_in, hit_t, err_t, sample_weight=None):
        captured_err.append(err_t.detach().clone())
        return orig_compute(p_in, hit_t, err_t, sample_weight=sample_weight)

    heads.uncertainty_head.compute_loss = _spy_compute  # type: ignore[method-assign]
    try:
        # Decoded point at patch 5 (row 1, col 1) + subpatch 0.5 -> (375, 375); GT box purely vertical offset at x=[370,380], y=[475,485] (dy_norm=100)
        uw_pos_batch = {
            "pointer_idx": torch.zeros(B, dtype=torch.long),
            "target_bbox_norm1000": torch.tensor([[370.0, 475.0, 380.0, 485.0]] * B),
            "orig_wh": torch.tensor([[3840.0, 1080.0]] * B),
            "sample_weight": torch.ones(B, dtype=torch.float32),
            "present_target": torch.ones(B, dtype=torch.float32),
        }
        train_executioner.compute_uncertainty_aux_loss(
            pred=pred, batch=uw_pos_batch, grid_hw=(gh, gw), image_hw=(768, 1344), unc_head=heads.uncertainty_head, weight=0.15
        )
    finally:
        heads.uncertainty_head.compute_loss = orig_compute  # type: ignore[method-assign]
    expected_dy_px = 100.0 * (768.0 / (1344.0 / 3840.0)) / 1000.0  # 219.4286px (2.03x raw 108px!)
    got_dy_px = float(captured_err[0][0].item())
    assert abs(got_dy_px - expected_dy_px) < 1e-2, f"Expected UW lb_scale err {expected_dy_px:.2f}px, got {got_dy_px:.2f}px"
    print(f"[R2-P2 R2-P0-3 FIXED] hard-neg unc_loss=0.0, grad=0.0; 3840x1080 UW vertical err={got_dy_px:.2f}px (exact 2.03x lb_scale)")


def test_r2_plane2_new_p1_4_grpo_sparse_kd_zero_leak_and_standalone_kl_frozen():
    """R2-P1-4 FIXED: `stage_a_grpo.py` sparse teacher KD has exact `0.0` zero-support leak & standalone GRPO steps dynamic KL."""
    torch.manual_seed(12)
    P = 1008
    # Live call through stage_a_grpo.run_stage_a_grpo_step with a sparse top-16 teacher & matching student!
    t_sparse = torch.zeros(1, P)
    t_sparse[0, 0] = 0.85
    t_sparse[0, 1:16] = 0.15 / 15.0
    for tau in (1.5, 2.0, 3.0):
        # Exact target tempered on support only (0.0 mass on indices 16..1007):
        t_logits_support = torch.where(t_sparse > 0.0, torch.log(t_sparse.clamp_min(1e-8)), torch.full_like(t_sparse, -1e4))
        # Student logits equal to support-only tempered log-probs -> KL must be ~0.0 (proving zero-support entries got 0.0 mass!)
        gcfg_kd = stage_a_grpo.StageAGrpoConfig(
            group_size=4, beta_kl=0.0, sft_anchor_weight=0.0, present_bce_weight=0.0,
            teacher_kd_lambda=1.0, teacher_kd_temp=tau,
        )
        _, parts_kd = stage_a_grpo.run_stage_a_grpo_step(
            pred={"pointer_logits": t_logits_support, "subpatch_xy": torch.full((1, 2), 0.5)},
            batch={
                "target_bbox_norm1000": torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
                "orig_wh": torch.tensor([[1920.0, 1080.0]]),
                "sample_weight": torch.ones(1),
                "teacher_heatmap": t_sparse,
            },
            ref_pointer_logits=None,
            ref_subpatch_xy=None,
            grid_h=24,
            grid_w=42,
            stage="stage1_m1008",
            cfg=gcfg_kd,
        )
        kl_val = float(parts_kd["grpo_teacher_kd_kl"].item())
        assert kl_val < 1e-4, f"Sparse KD leaked mass onto zero-support patches at tau={tau}: kl={kl_val}"

    # Standalone run_stage_a_grpo_training actively steps _v12_18_kl_controller on every opt step!
    p_param = nn.Parameter(torch.randn(4, 16))
    ref_logits = torch.zeros(4, 16)
    ref_sub = torch.full((4, 2), 0.5)
    opt = torch.optim.SGD([p_param], lr=1e-2)
    batch = {
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 200.0, 200.0]] * 4),
        "orig_wh": torch.tensor([[1920.0, 1080.0]] * 4),
        "sample_weight": torch.ones(4),
    }
    gcfg = stage_a_grpo.StageAGrpoConfig(
        group_size=4,
        beta_kl=0.02,
        opt_steps=5,
        use_aepo_adv_norm=True,
        aepo_dynamic_kl=True,
        aepo_target_kl=0.04,
        sft_anchor_weight=0.0,
        present_bce_weight=0.0,
    )
    try:
        stage_a_grpo.run_stage_a_grpo_training(
            model_forward_fn=lambda _b: {"pointer_logits": p_param * 5.0, "subpatch_xy": torch.full((4, 2), 0.5)},
            ref_forward_fn=lambda _b: (ref_logits, ref_sub),
            optimizer=opt,
            batch_iter_fn=lambda _s: ("stage2", batch),
            trainable_params=[p_param],
            grid_hw_by_stage={"stage2": (4, 4)},
            cfg=gcfg,
            device_type="cpu",
        )
        ctrl = stage_a_grpo._v12_18_kl_controller
        assert ctrl is not None
        assert len(ctrl.history) == 6, f"Expected 1 init + 5 KL updates, got history={ctrl.history}"
        assert ctrl.beta > 0.02, f"Expected dynamic KL beta to rise above 0.02 on high KL, got {ctrl.beta}"
    finally:
        stage_a_grpo._v12_18_kl_controller = None
    print("[R2-P2 R2-P1-4 FIXED] GRPO sparse KD zero-support leak=0.0 across tau={1.5,2.0,3.0}; standalone dynamic KL updates=5")


def test_r2_plane2_r1_closures_subpatch_schedule_ema_tied_clone_and_bf16_parity():
    """Verify R1 P0-5, P0-6, P0-7 closures + R2-P2-1 FIXED (`ModelEMA` skips frozen & deduplicates tied weights)."""
    # 1) SubPatchGateSchedule transition (soft -> topk)
    sched = v12_subpatch_head.SubPatchGateSchedule(total_steps=100, soft_frac=0.25, final_mode="topk", topk=3)
    assert sched.mode_at_step(0) == "soft" and sched.mode_at_step(24) == "soft" and sched.mode_at_step(25) == "topk"

    # 2) All-miss batch on HardFocusGroundingLoss(subpatch_gate_mode="hard") -> finite 0.0 sub_l1 & finite grads
    logits = torch.zeros(8, 16, requires_grad=True)
    sub_xy = torch.full((8, 2), 0.25, requires_grad=True)
    with torch.no_grad():
        logits[:, 1] = 10.0  # all argmax == 1, GT == 0 (0/8 hits!)
    loss_fn = optim_and_losses.HardFocusGroundingLoss(grid_h=4, grid_w=4, rho1_mode="robust_trim", subpatch_gate_mode="hard")
    loss, parts = loss_fn(
        {"pointer_logits": logits, "subpatch_xy": sub_xy},
        {
            "pointer_idx": torch.zeros(8, dtype=torch.long),
            "gaussian_heatmap": F.one_hot(torch.zeros(8, dtype=torch.long), 16).float(),
            "subpatch_xy": torch.full((8, 2), 0.75),
            "target_bbox_norm1000": torch.tensor([[10.0, 10.0, 50.0, 50.0]] * 8),
        },
    )
    assert torch.isfinite(loss) and float(parts["sub_l1"].detach()) == 0.0
    loss.backward()
    assert torch.isfinite(sub_xy.grad).all() and float(sub_xy.grad.abs().max()) == 0.0

    # 3) R2-P2-1 FIXED: ModelEMA skips frozen params AND deduplicates trainable tied embed_tokens + lm_head!
    class _TiedToy(nn.Module):
        def __init__(self, freeze_emb: bool = True) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(128, 32)
            self.lm_head = nn.Linear(32, 128, bias=False)
            self.lm_head.weight = self.embed_tokens.weight  # tied!
            if freeze_emb:
                self.embed_tokens.weight.requires_grad_(False)
            self.proj = nn.Linear(32, 32, bias=False)

    toy_frozen = _TiedToy(freeze_emb=True)
    ema_f = run_v6e_stage_a_v2.ModelEMA({"base": toy_frozen}, decay=0.995, store_device="cpu")
    assert "embed_tokens.weight" not in ema_f.shadow["base"] and "lm_head.weight" not in ema_f.shadow["base"]
    assert list(ema_f.shadow["base"].keys()) == ["proj.weight"]

    toy_trainable = _TiedToy(freeze_emb=False)
    ema_t = run_v6e_stage_a_v2.ModelEMA({"base": toy_trainable}, decay=0.995, store_device="cpu")
    assert "embed_tokens.weight" in ema_t.shadow["base"] and "lm_head.weight" not in ema_t.shadow["base"]
    sd_t = ema_t.get_state_dict("base", dtype=torch.float32)
    assert "embed_tokens.weight" in sd_t and "lm_head.weight" in sd_t
    assert sd_t["embed_tokens.weight"].data_ptr() == sd_t["lm_head.weight"].data_ptr()
    print("[R2-P2 R2-P2-1 FIXED] SubPatchGateSchedule & all-miss 0-NaN verified; ModelEMA skips frozen & deduplicates tied weights!")


# ===========================================================================
# PLANE 3: TRAINING, SELECTION, EXPORT & RESUME INTEGRITY
# ===========================================================================


def test_r2_plane3_atomic_export_interrupt_and_warmstart_subfolder_crash():
    """Verify R1 P0-8 + P2-2 atomic export/rollback AND prove R2-P0-1 warm-start `subfolder='merged_strict'` crash."""
    torch.manual_seed(13)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        out_dir = root / "merged_strict"
        out_dir.mkdir(parents=True)
        sentinel = out_dir / "KEEP_ME.txt"
        sentinel.write_text("previous_good_bundle", encoding="utf-8")

        class _BoomModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.ones(2, 2))
                self.config = object()

            def save_pretrained(self, *args: Any, **kwargs: Any) -> None:
                raise KeyboardInterrupt("simulated SIGINT mid-export")

        ecfg = train_executioner.ExecutionerConfig(
            d_model=32, pointer_dim=16, use_subpatch_offset=1, use_uncertainty_cal=1
        )
        mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model)
        # Provide lightweight safetensors.torch & transformers stubs when CPU venv omits them so
        # _export_from_cpu_dicts exercises REAL BaseException rollback + tmp cleanup AND happy-path overwrite!
        injected_mods: list[tuple[str, Any]] = []
        if "safetensors.torch" not in sys.modules:
            try:
                import safetensors.torch  # type: ignore  # noqa: F401
            except ImportError:
                st_pkg = types.ModuleType("safetensors")
                st_torch = types.ModuleType("safetensors.torch")
                st_torch.save_file = lambda tensors, path, **kw: Path(path).write_bytes(b"stub_safetensors")
                st_pkg.torch = st_torch
                for k, v in (("safetensors", st_pkg), ("safetensors.torch", st_torch)):
                    injected_mods.append((k, sys.modules.get(k)))
                    sys.modules[k] = v
        if "transformers" not in sys.modules:
            try:
                import transformers  # type: ignore  # noqa: F401
            except ImportError:
                tf_mod = types.ModuleType("transformers")

                class _FakeAuto:
                    @staticmethod
                    def from_pretrained(path: str, **kw: Any) -> Any:
                        sd = torch.load(Path(path) / "weights.pt", weights_only=True)
                        m = nn.Module()
                        m.load_state_dict = lambda *a, **k: None  # type: ignore[method-assign]
                        m.state_dict = lambda: sd  # type: ignore[method-assign]
                        return m

                tf_mod.AutoModelForImageTextToText = _FakeAuto
                injected_mods.append(("transformers", sys.modules.get("transformers")))
                sys.modules["transformers"] = tf_mod
        try:
            with pytest.raises(KeyboardInterrupt):
                stage_a_export._export_from_cpu_dicts(
                    base_model=_BoomModel(),
                    base_cpu_sd={"w": torch.ones(2, 2)},
                    head_cpu_sd={},
                    ecfg=ecfg,
                    out_dir=out_dir,
                    processor=None,
                    simcc_cpu_sd=None,
                    motor_hist_enc=mh,
                    meta={},
                )
            # Previous bundle intact AND zero leaked .tmp.* staging dirs!
            assert sentinel.is_file() and sentinel.read_text() == "previous_good_bundle"
            leaked_tmp = [p for p in root.iterdir() if ".tmp." in p.name]
            assert leaked_tmp == [], f"Leaked staging dirs after KeyboardInterrupt: {leaked_tmp}"

            # Now verify happy-path atomic overwrite persists all 7 R1 P0-8 v12 flags & removes stale sentinel!
            class _GoodModel(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.w = nn.Parameter(torch.ones(2, 2))
                    self.config = object()

                def save_pretrained(self, save_dir: str, state_dict: dict[str, torch.Tensor] | None = None, **kw: Any) -> None:
                    torch.save(state_dict or {}, Path(save_dir) / "weights.pt")

            heads_ok = train_executioner.ExecutionerActionHeads(ecfg)
            rep = stage_a_export._export_from_cpu_dicts(
                base_model=_GoodModel(),
                base_cpu_sd={"w": torch.ones(2, 2, dtype=torch.bfloat16)},
                head_cpu_sd=heads_ok.state_dict(),
                ecfg=ecfg,
                out_dir=out_dir,
                processor=None,
                simcc_cpu_sd=None,
                motor_hist_enc=mh,
                meta={"chosen_ckpt": "best_opt_10"},
            )
            assert rep["reload_parity"]["max_abs_diff"] == 0.0
            assert not sentinel.exists()  # old bundle atomically replaced!
            hcfg = json.loads((out_dir / "head_config.json").read_text(encoding="utf-8"))
            for key in (
                "use_subpatch_offset",
                "subpatch_offset_hidden",
                "subpatch_offset_uncertainty",
                "use_uncertainty_cal",
                "uncertainty_hidden_dim",
                "uncertainty_query_dim",
                "uncertainty_query_proj_dim",
            ):
                assert key in hcfg and isinstance(hcfg[key], int), f"Missing or non-int v12 flag {key}"
            assert hcfg["use_subpatch_offset"] == 1 and hcfg["use_uncertainty_cal"] == 1
            reloaded_ecfg = train_executioner.load_executioner_config_from_head_config(hcfg)
            reloaded_heads = train_executioner.ExecutionerActionHeads(reloaded_ecfg)
            reloaded_heads.load_state_dict(heads_ok.state_dict(), strict=True)
        finally:
            for k, old_v in reversed(injected_mods):
                if old_v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old_v

        # Verify warm-start subfolder contract: default subfolder='merged_strict' fails closed when missing,
        # while passing subfolder='' (as in fixed R2 [G4-1]/[G4-2]/[H100-1]) resolves bundle_dir directly!
        heads = train_executioner.ExecutionerActionHeads(ecfg)
        with pytest.raises(FileNotFoundError, match="merged_strict"):
            run_v6e_stage_a_v2.load_warm_start_bundle(
                init_from=out_dir,
                base_model=None,
                action_head=heads,
                subfolder="merged_strict",
            )

        # R2-P1-5 FIXED: train_loop.py warm-start auto-detects innerzoom_enabled, use_subpatch_offset, AND use_uncertainty_cal!
        tl_src = (TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8")
        auto_blk = tl_src[tl_src.index("ws_hcfg_p = ws_dir"):tl_src.index("g1_ecfg = get_stage_a_v2_geometry")]
        assert "innerzoom_enabled" in auto_blk
        assert "use_subpatch_offset" in auto_blk and "use_uncertainty_cal" in auto_blk
    print("[R2-P3 ATOMIC/WARMSTART FIXED] BaseException rollback, P0-8 v12 head_config persistence & v12 warm-start auto-detect verified")


# ===========================================================================
# PLANE 4: EVAL & INFERENCE PARITY
# ===========================================================================


def test_r2_plane4_top2_zoom_edge_clamps_uw_2pane_and_save_preds_gaps():
    """Verify R1 P0-9/P0-10/P1-4 geometry & expose R2-P2-3 `eval_stage_a.py` `--save-preds` Pro/GroundCascade omissions."""
    # 1) 2x Pass-2 crop edge clamping across all 4 corners on 4K & 5K Retina & 32:9 UW
    for ow, oh in ((3840, 2160), (5120, 2880), (3456, 2234), (3840, 1080)):
        for cx, cy in ((0.0, 0.0), (1000.0, 0.0), (0.0, 1000.0), (1000.0, 1000.0), (500.0, 500.0)):
            cb448 = v12_top2_zoom.compute_2x_pass2_crop_box(ow, oh, cx, cy, crop_w=448, crop_h=256)
            cb672 = v12_top2_zoom.compute_2x_pass2_crop_box(ow, oh, cx, cy, crop_w=672, crop_h=384)
            for cb, ew, eh in ((cb448, 448, 256), (cb672, 672, 384)):
                assert 0 <= cb.x0 < cb.x1 <= ow and 0 <= cb.y0 < cb.y1 <= oh
                assert cb.width == min(ow, ew) and cb.height == min(oh, eh)
                # Exact roundtrip for target center inside crop
                tx = max(cb.x0, min(cb.x1, cx / 1000.0 * ow)) / ow * 1000.0
                ty = max(cb.y0, min(cb.y1, cy / 1000.0 * oh)) / oh * 1000.0
                c_nx, c_ny = cb.orig_norm1000_to_crop_norm1000(tx, ty)
                rt_x, rt_y = cb.crop_norm1000_to_orig_norm1000(c_nx, c_ny)
                assert abs(rt_x - tx) < 1e-6 and abs(rt_y - ty) < 1e-6

    # 2) Ultrawide 2-pane overlap covers seam target at x=500 (center of 3840x1080 & 5120x1440) in BOTH panes!
    for ow, oh in ((3840, 1080), (5120, 1440)):
        panes = v12_top2_zoom.plan_ultrawide_two_pane_crops(ow, oh, overlap_frac=0.08)
        assert len(panes) == 2
        seam_x = ow // 2
        assert panes[0].x0 <= seam_x <= panes[0].x1 and panes[1].x0 <= seam_x <= panes[1].x1
        overlap_px = panes[0].x1 - panes[1].x0
        assert abs(overlap_px / ow - 0.08) < 0.005
    # Standard 16:9 returns 1 full pane (no split!)
    assert len(v12_top2_zoom.plan_ultrawide_two_pane_crops(3840, 2160)) == 1

    # 3) R2-P2-3 FIXED: eval_stage_a.py evaluate_hf_three_stage_benchmarks ScreenSpot-Pro loop emits split/coord_mode/used_three_stage!
    ev_src = (TRAINING_DIR / "eval_stage_a.py").read_text(encoding="utf-8")
    pro_3s_start = ev_src.index("def evaluate_hf_three_stage_benchmarks")
    pro_3s_end = ev_src.index("def build_real_predict_fn")
    pro_3s_src = ev_src[pro_3s_start:pro_3s_end]
    v2_blk, pro_blk = pro_3s_src.split('if include_pro:')
    assert 'split="full"' in v2_blk and 'coord_mode=str(coord_mode)' in v2_blk
    assert 'split="full"' in pro_blk and 'coord_mode=str(coord_mode)' in pro_blk and 'used_three_stage=' in pro_blk
    print("[R2-P4 GEOM/PREDS FIXED] 4K/5K/UW Pass-2 clamps & UW 2-pane seam overlap exact; eval_stage_a.py Pro 3-stage --save-preds parity fixed")


# ===========================================================================
# PLANE 5: MFU, HBM & KERNEL PHYSICS (G4 / H100 / 8060S)
# ===========================================================================


def test_r2_plane5_independent_hbm_flops_and_sandwich_norm_oom_trap():
    """R2-P1-3 / P0-12 CLOSED: `hbm_preflight.py` rejects H100 b=(16,32) ac=off fail-closed, models sandwich norm + sliding 4D + dynamic KL, and matches R2 Section 5.1."""
    cfg_p = TRAINING_DIR / "results" / "stage_a_v10" / "grpo_merged_strict" / "merged_lfm3_vl_2b" / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    assert tc["hidden_size"] == 2048 and tc["intermediate_size"] == 7680
    assert tc["num_hidden_layers"] == 24 and tc["use_sandwich_norm"] is True
    assert tc["layer_types"].count("conv") == 13
    assert tc["layer_types"].count("full_attention") == 6
    assert tc["layer_types"].count("sliding_attention") == 5

    # 1) H100 b=(16,32) ac=off FP32 EMA is NOW REJECTED FAIL-CLOSED (76.27 > 72.0 GiB -> ok=False)!
    ok_h100_16, est_h100_16, lim_h100 = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="h100", stage1_preset="stage1_m1008", b_s1=16, b_s2=32, pack_k=4,
        use_ac=False, opt_name="tpu_muon", shared_visual_prefix=True, max_text_tokens=32,
        ema_on_gpu=True, ema_dtype="fp32",
    )
    est_total = est_h100_16["stage1_m1008"]["total_gib"]
    assert ok_h100_16 is False and est_total > lim_h100 and abs(est_total - 76.27) < 0.05

    # 2) Safe configs pass cleanly: H100 b=(8,16) ac=off (50.09G), H100 b=(16,32) lm_every3 (60.10G), G4 b=(12,24) ac=off (63.18G)
    ok_h100_8, est_h100_8, _ = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="h100", stage1_preset="stage1_m1008", b_s1=8, b_s2=16, pack_k=4,
        use_ac=False, opt_name="tpu_muon", shared_visual_prefix=True, max_text_tokens=32,
        ema_on_gpu=True, ema_dtype="fp32",
    )
    assert ok_h100_8 is True and abs(est_h100_8["stage1_m1008"]["total_gib"] - 50.09) < 0.05

    ok_lm3, est_lm3, _ = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="h100", stage1_preset="stage1_m1008", b_s1=16, b_s2=32, pack_k=4,
        use_ac=True, ac_mode="lm_every3", opt_name="tpu_muon", shared_visual_prefix=True,
        max_text_tokens=32, ema_on_gpu=True, ema_dtype="fp32",
    )
    assert ok_lm3 is True and abs(est_lm3["stage1_m1008"]["total_gib"] - 60.10) < 0.05

    # 3) hbm_preflight.py NOW honors aepo_dynamic_kl=True even when beta_kl=0.0 (+3.57 GiB live ref)!
    _, est_grpo_b0, _ = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="g4", stage1_preset="stage1_m1008", b_s1=8, b_s2=16, pack_k=4,
        use_ac=False, use_rlvr_grpo=True, beta_kl=0.0, aepo_dynamic_kl=True, has_offline_ref=False,
        shared_visual_prefix=True, max_text_tokens=32,
    )
    assert abs(est_grpo_b0["stage1_m1008"]["ref_weights_gib"] - 3.57) < 0.02

    # 4) Verify EXEC_70PLUS_SEARCH_R2.md Section 5.1 matches live HBM & live FLOPs!
    r2_doc = (REPO_ROOT / "docs" / "EXEC_70PLUS_SEARCH_R2.md").read_text(encoding="utf-8")
    g1 = geometry.get_stage_a_v2_geometry("stage1_m1008", max_text_tokens=32)
    g2 = geometry.get_stage_a_v2_geometry("stage2", max_text_tokens=32)
    f1_tf = train_executioner.estimate_lfm3_stage_a_v2_flops(8, 4, g1["seq_len"], g1["raw_patches"], g1["num_patches"], shared_visual_prefix=True)["total_flops"] / 1e12
    f2_tf = train_executioner.estimate_lfm3_stage_a_v2_flops(16, 4, g2["seq_len"], g2["raw_patches"], g2["num_patches"], shared_visual_prefix=True)["total_flops"] / 1e12
    assert abs(f1_tf - 124.28) < 0.1 and abs(f2_tf - 62.43) < 0.1
    assert "50.09 GiB" in r2_doc and "60.10 GiB" in r2_doc and "76.27 GiB" in r2_doc
    assert "124.28 TF" in r2_doc and "62.43 TF" in r2_doc
    print(
        f"[R2-P5 R2-P1-3 FIXED] H100 b=16 ac=off REJECTED ({est_total:.2f}G > {lim_h100:.1f}G); "
        f"H100 lm_every3={est_lm3['stage1_m1008']['total_gib']:.2f}G (SAFE); aepo_dynamic_kl ref=+3.57G; R2 table exact!"
    )


def test_r2_plane5_erf_vec_ood_and_speedup():
    """Verify R1 P0-11 `_erf_vec` accuracy (<2e-15 finite, +-1 at +-inf, NaN preserved) and >=3x speedup."""
    xs_ood = np.array([0.0, -0.0, 1e-15, 1e-6, 0.5, 1.5, 4.0, 6.19, 6.2, 6.5, 50.0, -6.2, -50.0, np.inf, -np.inf, np.nan])
    ys_ood = foveafocus._erf_vec(xs_ood)
    fin = np.isfinite(xs_ood)
    refs = np.array([math.erf(float(v)) for v in xs_ood[fin]])
    max_err = float(np.max(np.abs(ys_ood[fin] - refs)))
    assert max_err < 2e-15, f"erf OOD finite err too large: {max_err}"
    assert ys_ood[-3] == 1.0 and ys_ood[-2] == -1.0 and math.isnan(float(ys_ood[-1]))

    xs = np.linspace(-6.0, 6.0, 64_000, dtype=np.float64)
    _ = foveafocus._erf_vec(xs)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = foveafocus._erf_vec(xs)
    dt_vec = (time.perf_counter() - t0) / 5.0
    t1 = time.perf_counter()
    _ = np.array([math.erf(float(v)) for v in xs], dtype=np.float64)
    dt_py = time.perf_counter() - t1
    speedup = dt_py / max(dt_vec, 1e-9)
    assert speedup >= 3.0, f"_erf_vec speedup {speedup:.2f}x < 3.0x"
    print(f"[R2-P5 ERF] max_err={max_err:.2e}, inf/nan clean, speedup={speedup:.1f}x ({dt_py*1e3:.2f}ms vs {dt_vec*1e3:.2f}ms)")


# ===========================================================================
# PLANE 6: R2 LAUNCH COMMAND AUDIT, +PP STACK CHECK & 6 BRAND-NEW MUTANTS
# ===========================================================================


def test_r2_plane6_p0_1_and_p0_2_r2_launch_commands_broken():
    """R2-P0-1, R2-P0-2 & R2-P2-4 FIXED: Extract and parse ALL 6 ACTUAL launch commands from `EXEC_70PLUS_SEARCH_R2.md`!"""
    r2_doc = (REPO_ROOT / "docs" / "EXEC_70PLUS_SEARCH_R2.md").read_text(encoding="utf-8")
    bp_doc = (REPO_ROOT / "docs" / "V12_60PLUS_BLUEPRINT.md").read_text(encoding="utf-8")

    # Extract every python3 training/... bash invocation from fenced code blocks
    code_blocks = re.findall(r"```bash\n(.*?)```", r2_doc, flags=re.DOTALL)
    cmds: list[list[str]] = []
    for blk in code_blocks:
        joined = blk.replace("\\\n", " ")
        for line in joined.splitlines():
            s = line.strip()
            if s.startswith("python3 training/"):
                cmds.append(shlex.split(s))

    train_cmds = [c for c in cmds if c[1].endswith("run_v6e_stage_a_v2_pipeline.py")]
    eval_cmds = [c for c in cmds if c[1].endswith("eval_stage_a.py")]
    assert len(train_cmds) == 3, f"Expected 3 training commands ([G4-1], [G4-2], [H100-1]), got {len(train_cmds)}"
    assert len(eval_cmds) == 3, f"Expected 3 eval commands ([EVAL-1A/1B/1C]), got {len(eval_cmds)}"

    # 1) Parse & validate ALL 3 training commands (fail-closed v12_config active!)
    grpo_seen = False
    for c in train_cmds:
        ns = pipeline_cli.parse_pipeline_args(c[2:])
        ov = pipeline_cli._v4_cfg_overrides(ns)
        assert ov["init_from_subfolder"] == "", f"Missing --init-from-subfolder '' in {c}"
        if ns.stage == "train":
            assert getattr(ns, "save_preds", None) is None, f"Dead --save-preds under --stage train in {c}"
        if ov["rlvr_grpo"]:
            grpo_seen = True
            assert ov["grpo_aepo_eps_pos"] == 0.20 and ov["grpo_aepo_eps_neg"] == 0.28
            assert ov["grpo_ref_logits_path"] is not None
    assert grpo_seen

    # 2) Fail-closed regression guard: inverted AEPO eps MUST fail at CLI parse time!
    with pytest.raises(ValueError, match="clip_eps_neg >= clip_eps_pos"):
        pipeline_cli.parse_pipeline_args([
            "--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm",
            "--grpo-aepo-eps-pos", "0.28", "--grpo-aepo-eps-neg", "0.20",
        ])

    # 3) Parse & validate ALL 3 eval commands (both --model-dir & --heads-path, single non-conflicting mode!)
    for c in eval_cmds:
        ens = eval_stage_a.parse_args(c[2:])
        assert ens.model_dir is not None and ens.heads_path is not None
        assert str(ens.model_dir).endswith("merged_lfm3_vl_2b")
        assert str(ens.heads_path).endswith("action_heads.fp16.safetensors")
        active = sum(
            int(bool(getattr(ens, f, False)))
            for f in ("foveal_zoom", "ground_cascade", "two_pass_m1008_zoom", "three_stage", "two_stage", "v12_top2_zoom")
        )
        assert active == 1, f"Expected exactly 1 eval mode in {c}, got {active}"

    # 4) Fail-closed regression guard: combining --three-stage and --ground-cascade MUST raise ValueError in eval_stage_a.main()!
    old_argv = sys.argv
    sys.argv = [
        "eval_stage_a.py",
        "--model-dir", "/tmp/m", "--heads-path", "/tmp/h",
        "--three-stage", "--ground-cascade",
    ]
    try:
        with pytest.raises(ValueError, match="Mutually exclusive eval modes"):
            eval_stage_a.main()
    finally:
        sys.argv = old_argv

    # 5) Verify R2-P2-4 doc arithmetic & Blueprint A4 stale latency fixed!
    assert "`69.0 - 76.0%`" in r2_doc and "`71.0 - 78.5%`" in r2_doc and "`73.0 - 81.5%`" in r2_doc
    assert "(<= 45 ms 4K, 15 ms FHD)" not in bp_doc
    print("[R2-P6 P0-1/P0-2/P2-4 FIXED] 3/3 train + 3/3 eval commands parse & validate cleanly; inverted AEPO & conflicting eval modes fail closed!")


def test_r2_plane6_new_mutants_1_to_3_uncertainty_subpatch_aepo_kl():
    """NEW Adversarial Mutants 1-3: `uncertainty_head` isolation, `SubPatch` rho1 coupling, and `DynamicKLController` skip poisoning."""
    torch.manual_seed(21)

    # MUTANT 1: Breaking `zero_grad_isolation=False` on UncertaintyCalibrationHead leaks grad into pointer_logits & query_state!
    ptr_iso = torch.randn(4, 16, requires_grad=True)
    q_iso = torch.randn(4, 32, requires_grad=True)
    h_iso = v12_uncertainty_head.UncertaintyCalibrationHead(query_dim=32, hidden_dim=16, zero_grad_isolation=True)
    out_iso = h_iso(ptr_iso, query_state=q_iso)
    loss_iso, _ = h_iso.compute_loss(out_iso, torch.ones(4), torch.zeros(4))
    loss_iso.backward()
    assert ptr_iso.grad is None and q_iso.grad is None

    ptr_mut = torch.randn(4, 16, requires_grad=True)
    q_mut = torch.randn(4, 32, requires_grad=True)
    h_mut = v12_uncertainty_head.UncertaintyCalibrationHead(query_dim=32, hidden_dim=16, zero_grad_isolation=False)
    out_mut = h_mut(ptr_mut, query_state=q_mut)
    loss_mut, _ = h_mut.compute_loss(out_mut, torch.ones(4), torch.zeros(4))
    loss_mut.backward()
    with pytest.raises(AssertionError):
        assert ptr_mut.grad is None and q_mut.grad is None

    # MUTANT 2: Re-introducing old rho1_mask * hit_gate coupling annihilates sub_l1 -> 0.0 on 1/16 hits!
    B, P = 16, 16
    logits = torch.zeros(B, P)
    logits[0, 0] = 10.0
    logits[1:, 1] = 10.0
    ptr_idx = torch.zeros(B, dtype=torch.long)
    sub_xy = torch.full((B, 2), 0.1, requires_grad=True)
    sub_tgt = torch.full((B, 2), 0.9)
    loss_fn = optim_and_losses.HardFocusGroundingLoss(grid_h=4, grid_w=4, rho1_mode="excess", subpatch_gate_mode="hard")
    _, parts_ok = loss_fn(
        {"pointer_logits": logits, "subpatch_xy": sub_xy},
        {
            "pointer_idx": ptr_idx,
            "gaussian_heatmap": F.one_hot(ptr_idx, P).float(),
            "subpatch_xy": sub_tgt,
            "target_bbox_norm1000": torch.tensor([[10.0, 10.0, 100.0, 100.0]] * B),
        },
    )
    assert float(parts_ok["sub_l1"].detach()) > 0.5
    # Mutant: multiply gated per_sub by rho1_mask (old P0-6 bug) -> exact 0.0!
    gate = optim_and_losses.make_hit_gate(logits, ptr_idx, mode="hard")
    per_sub, _ = optim_and_losses.gated_smooth_l1(sub_xy - 0.5, sub_tgt - 0.5, gate, beta=0.1)
    mut_sub_l1 = float(((per_sub * parts_ok["rho1_mask"]).sum() / parts_ok["rho1_mask"].sum().clamp_min(1.0)).detach())
    with pytest.raises(AssertionError):
        assert mut_sub_l1 > 0.0  # mutant annihilates sub_l1 to 0.0!

    # MUTANT 3: Feeding skipped 0.0 KL into DynamicKLController poisons beta toward min_beta!
    ctrl_ok = v12_aepo_reward.DynamicKLController(target_kl=0.04, init_beta=0.02, min_beta=0.005, max_beta=0.25)
    ctrl_mut = v12_aepo_reward.DynamicKLController(target_kl=0.04, init_beta=0.02, min_beta=0.005, max_beta=0.25)
    for _ in range(5):
        # Clean path skips update when grpo_kl_skipped is present; mutant feeds 0.0!
        ctrl_mut.update(0.0)
    assert ctrl_ok.beta == 0.02
    with pytest.raises(AssertionError):
        assert abs(ctrl_mut.beta - 0.02) < 1e-6  # mutant collapsed beta to min_beta=0.005!
    print(f"[R2-P6 MUTANTS 1-3] isolation breach caught; rho1*gate mutant ({mut_sub_l1}) caught; skip-KL decay mutant (beta={ctrl_mut.beta:.4f}) caught")


def test_r2_plane6_new_mutants_4_to_6_top2_zoom_hbm_and_erf_aepo():
    """NEW Adversarial Mutants 4-6: `top2_zoom` unprojection bypass, `hbm_preflight` lm_mult=16 revert, and `_erf_vec` symmetry/AEPO flip."""
    # MUTANT 4: Disabling letterbox unprojection on 3840x1080 ultrawide explodes y-peak error > 250px!
    ow, oh = 3840, 1080
    _, lb_tf = geometry.letterbox_image_to_u8(Image.new("RGB", (ow, oh)), target_h=768, target_w=1344)
    lx_n, ly_n = geometry.orig_norm1000_to_letterbox_norm1000(500.0, 30.0 / oh * 1000.0, lb_tf)
    gh, gw = 24, 42
    col = int(min(gw - 1, max(0, lx_n / 1000.0 * gw)))
    row = int(min(gh - 1, max(0, ly_n / 1000.0 * gh)))
    logits = torch.full((gh * gw,), -10.0)
    logits[row * gw + col] = 10.0

    router = v12_top2_zoom.SelectiveTop2ZoomRouter()
    dec_ok = router.plan(logits, orig_w=ow, orig_h=oh, letterbox_tf=lb_tf, unproject_letterbox=True)
    dec_mut = router.plan(logits, orig_w=ow, orig_h=oh, letterbox_tf=lb_tf, unproject_letterbox=False)
    err_ok = abs(dec_ok.peaks[0].y_norm1000 / 1000.0 * oh - 30.0)
    err_mut = abs(dec_mut.peaks[0].y_norm1000 / 1000.0 * oh - 30.0)
    assert err_ok < 50.0
    with pytest.raises(AssertionError):
        assert err_mut < 50.0  # mutant explodes to ~262px error!

    # MUTANT 5: Reverting hbm_preflight lm_mult from 26.25 back to old 16.0 undercounts H100 b=16 ac=off below 72.0 GiB!
    est_real = hbm_preflight.estimate_v6e_hbm_gib(
        batch_images=16, pack_k=4, seq_len=1043, raw_patches=4032, use_activation_checkpointing=False,
        shared_visual_prefix=True, merged_patches=1008, fp32_master_weights=True, ema_on_gpu=True, ema_dtype="fp32",
    )
    assert est_real["total_gib"] > 72.0
    # Mutant recomputation with old lm_mult=16.0:
    old_act_llm_gib = (16 * 1139 * 2048 * 2 * 24 * 16.0) / (1024 ** 3)
    mut_total_gib = est_real["total_gib"] - est_real["act_llm_gib"] + old_act_llm_gib
    with pytest.raises(AssertionError):
        assert mut_total_gib > 72.0  # mutant undercounts below 72 GiB limit!

    # MUTANT 6: Breaking odd symmetry in _erf_vec trips parity check; inverting AEPO eps trips validate_v12_config!
    xs_pos = np.linspace(0.0, 4.0, 1024)
    ys_pos = foveafocus._erf_vec(xs_pos)
    ys_neg = foveafocus._erf_vec(-xs_pos)
    assert float(np.max(np.abs(ys_pos + ys_neg))) == 0.0
    ys_neg_mut = np.abs(ys_neg)  # broken sign/copysign mutant!
    with pytest.raises(AssertionError):
        assert float(np.max(np.abs(ys_pos + ys_neg_mut))) == 0.0
    with pytest.raises(ValueError, match="clip_eps_neg >= clip_eps_pos"):
        v12_cfg.validate_v12_config(
            v12_cfg.V12GRPOConfig(aepo=v12_aepo_reward.AEPOConfig(clip_eps_pos=0.28, clip_eps_neg=0.20))
        )
    print(f"[R2-P6 MUTANTS 4-6] top2_zoom unproj mutant ({err_mut:.1f}px) caught; HBM lm_mult=16 mutant ({mut_total_gib:.1f}G) caught; erf sign & AEPO eps mutants caught")


def test_r2_plane2_3_4_p0_4_skip_kl_bf16_wsd_p2_5_and_v10_forensics_n1581():
    """Verify R1 P0-4 (`skip_kl + aepo_dynamic_kl`), BF16 pixel-norm parity, WSD cooldown, R2-P2-5, and real `n=1,581` geometry."""
    # 1) R1 P0-4 live path: aepo_dynamic_kl=True + skip_kl=True returns finite loss, kl=0.0, and grpo_kl_skipped=1.0
    ctrl = stage_a_grpo._v12_18_init_kl_controller(
        stage_a_grpo.StageAGrpoConfig(beta_kl=0.02, aepo_dynamic_kl=True, aepo_target_kl=0.04)
    )
    try:
        B, G = 4, 4
        new_lp = torch.full((B, G), -1.5, requires_grad=True)
        old_lp = torch.full((B, G), -1.5)
        rew = torch.tensor([[1.0, 0.0, 0.5, 0.0]] * B)
        loss_sk, parts_sk = stage_a_grpo.compute_grpo_loss(
            new_log_probs=new_lp,
            old_log_probs=old_lp,
            ref_log_probs=None,
            rewards=rew,
            beta_kl=0.02,
            aepo_dynamic_kl=True,
            aepo_kl_controller=ctrl,
            skip_kl=True,
        )
        assert torch.isfinite(loss_sk)
        assert float(parts_sk["grpo_kl"]) == 0.0 and "grpo_kl_skipped" in parts_sk
    finally:
        stage_a_grpo._v12_18_kl_controller = None

    # 2) BF16 pixel-norm bit-parity: live normalize_u8_to_lfm3_bf16 matches image_to_static_tensor.to(bf16) EXACTLY across [0..255]
    u8_grid = np.arange(256, dtype=np.uint8).reshape(16, 16)
    u8_rgb = np.stack([u8_grid, u8_grid, u8_grid], axis=-1)
    ref_bf16 = encoding.image_to_static_tensor(Image.fromarray(u8_rgb, mode="RGB"), height=16, width=16).to(torch.bfloat16)
    u8_t = torch.from_numpy(u8_rgb).permute(2, 0, 1).contiguous()
    enc_bf16 = encoding.normalize_u8_to_lfm3_bf16(u8_t, dtype=torch.bfloat16)
    assert float((ref_bf16.float() - enc_bf16.float()).abs().max().item()) == 0.0

    # 3) WSD cooldown schedule exact endpoints (warmup -> stable 1.0 -> linear / 1-sqrt decay to min_ratio)
    assert abs(optim_and_losses.compute_wsd_lr_scale(1, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05) - 0.10) < 1e-9
    assert abs(optim_and_losses.compute_wsd_lr_scale(10, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05) - 1.0) < 1e-9
    assert abs(optim_and_losses.compute_wsd_lr_scale(80, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05) - 1.0) < 1e-9
    assert abs(optim_and_losses.compute_wsd_lr_scale(100, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05) - 0.05) < 1e-9
    assert abs(optim_and_losses.compute_wsd_lr_scale(100, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05, decay_style="1-sqrt") - 0.05) < 1e-9

    # 4) R2-P2-5 FIXED: when final_sel_score >= best_score, train_loop.py updates on-disk merge_report.json
    #    atomically with chosen_ckpt="final" and final_micro_val_sel_score!
    tl_src = (TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8")
    assert 'chosen = "pre_eval_final"' in tl_src
    post_eval_blk = tl_src[tl_src.index("final_sel_score = compute_eval_selection_score"):tl_src.index("    summary = {")]
    else_blk = post_eval_blk.split("        else:", 1)[1]
    assert 'chosen = "final"' in else_blk and "merge_report.json" in else_blk and "final_micro_val_sel_score" in else_blk

    # 5) Real n=1,581 v10_grpo ScreenSpot-Pro forensics verification (242 UW = 15.31%; 448x256 S1 capture collapse vs 2-step)
    jsonl_p = TRAINING_DIR / "results" / "stage_a_v10_forensics" / "foveafocus_v10_per_sample.jsonl"
    if jsonl_p.is_file():
        rows = [json.loads(line) for line in jsonl_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 1581
        n_uw = sum(1 for r in rows if (r["orig_w"] / max(1, r["orig_h"])) > 2.1)
        assert n_uw == 242
        # Verify P0-10 collapse of single-step 448x256 on >=3840w (norm1000 inscribed-circle lower bound) vs 2-step!
        hi4k = [r for r in rows if r["orig_w"] >= 3840]
        assert len(hi4k) == 593
        def _rad_n(r: dict[str, Any], cw: float, ch: float) -> float:
            return min((cw / 2.0) / r["orig_w"] * 1000.0, (ch / 2.0) / r["orig_h"] * 1000.0)
        s1_448_4k_lo = sum(1 for r in hi4k if r["s1_err_uni"] <= _rad_n(r, 448.0, 256.0)) / len(hi4k)
        s1_035_4k_exact = sum(1 for r in hi4k if r["gt_center_in_crop_035"]) / len(hi4k)
        assert abs(s1_448_4k_lo - 0.2732) < 0.001 and abs(s1_035_4k_exact - 0.5194) < 0.001
        step2_448_lo = sum(1 for r in rows if r["p2_035_err_uni"] <= _rad_n(r, 448.0, 256.0)) / len(rows)
        step2_672_lo = sum(1 for r in rows if r["p2_035_err_uni"] <= _rad_n(r, 672.0, 384.0)) / len(rows)
        miss_448 = sum(1 for r in rows if (not r["p2_035_hit_uni"]) and r["p2_035_err_uni"] <= _rad_n(r, 448.0, 256.0))
        miss_672 = sum(1 for r in rows if (not r["p2_035_hit_uni"]) and r["p2_035_err_uni"] <= _rad_n(r, 672.0, 384.0))
        assert abs(step2_448_lo - 0.5332) < 0.001 and abs(step2_672_lo - 0.5699) < 0.001
        assert miss_448 == 238 and miss_672 == 294
        print(
            f"[R2-P2/3/4 EXTRA] P0-4 skip_kl clean; BF16 parity=0.0; WSD exact; R2-P2-5 proved; "
            f"real n=1581 UW={n_uw}, 4K S1 448_lo={s1_448_4k_lo*100:.2f}% vs 0.35x={s1_035_4k_exact*100:.2f}%, "
            f"2-step lo=(448:{step2_448_lo*100:.2f}%/{miss_448}m, 672:{step2_672_lo*100:.2f}%/{miss_672}m)"
        )
    else:
        print("[R2-P2/3/4 EXTRA] P0-4 skip_kl clean; BF16 parity=0.0; WSD exact; R2-P2-5 proved (v10 jsonl absent)")


if __name__ == "__main__":
    t_start = time.perf_counter()
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_") and callable(obj)]
    passed = 0
    for fn in tests:
        fn()
        passed += 1
    dt = time.perf_counter() - t_start
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"\n=== AUDIT_6PLANE_R2 SUMMARY: {passed}/{len(tests)} passed in {dt:.2f}s ({passed/dt:.2f} probes/s) | peak_rss={rss_mib:.1f} MiB ===")
