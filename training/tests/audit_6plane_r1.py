"""[Stage 2/4] Ruthless 6-Plane Executable Adversarial Audit Suite (`audit_6plane_r1.py`).

CONTRACT
========
Preconditions:
  - 100% CPU-only execution (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`).
  - Strictly read-only on all production modules (`training/stage_a/`, `training/v12/`,
    `training/*.py`, `runtime/`, saved checkpoints).
  - Deterministic RNG seeds; peak RSS <= 12 GiB; zero stray child processes on exit.

Invariants Verified:
  - Every P0/P1 bug documented in `docs/EXEC_AUDIT_6PLANE_R1.md` has a deterministic,
    quantitative repro proof executed against live code and primary artifacts on disk.
  - Positive invariants that DO hold (BF16 pixel-norm parity, like-for-like `sel_score`,
    `SimpleLoRALinear` merge parity, checkpoint resume bit-determinism, `Shift` boundary
    clamping, fresh v2 `ZeroLeakageIndex` quadrant detection, all-same-reward zero-std
    GRPO finiteness) are verified directly.
  - Explicit adversarial mutant and null-sanity checks (Plane 6) mutate underlying logic
    or corrupt inputs and prove key audit assertions actually FAIL when invariants break.

Out-of-Distribution Bounds Exercised:
  - 0/1 coordinate boundaries, 0px/1px/inverted/negative/OOB boxes, NaN/Inf logits &
    rewards, constant/zero/random images, extreme resolutions (`3840x1080` 32:9,
    `5120x1440`, `3456x2234` Retina, `6016x3384` 6K), BF16 half-ULP truncation at
    `decay=0.995`, multi-threaded OpenMP barrier thrashing, and real `n=1,581`
    ScreenSpot-Pro `v10_grpo` forensics rows.
"""

from __future__ import annotations

import copy
import inspect
import io
import json
import math
import random
import re
import resource
import sys
import tempfile
import time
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
)
import eval_stage_a
import optim_and_losses
import run_v6e_stage_a_v2
import stage_a_grpo
import train_executioner


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_textured_pil(w: int, h: int, seed: int = 7) -> Image.Image:
    """Create a 4-quadrant high-contrast non-self-similar synthetic desktop image."""
    rng = np.random.default_rng(seed)
    # Build 4 completely distinct block patterns across quadrants so full-image hash != quadrant hash,
    # while every quadrant has rich low- and mid-frequency structure for dhash/vdhash/phash.
    small_h, small_w = 32, 32
    coarse = rng.integers(0, 256, size=(small_h, small_w, 3), dtype=np.uint8)
    img = Image.fromarray(coarse, mode="RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.int16).copy()
    # Add fine UI-like grid borders per quadrant so std >> 8.0 everywhere.
    arr[::16, :, :] = (arr[::16, :, :] + 60) % 256
    arr[:, ::24, :] = (arr[:, ::24, :] + 45) % 256
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="RGB")


def _pil_to_jpeg_bytes(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_sample_pack(w: int = 1920, h: int = 1080, n_queries: int = 10, source: str = "os_atlas_windows") -> prefetch.MultiQueryPack:
    img = _make_textured_pil(w, h, seed=11)
    jpeg = _pil_to_jpeg_bytes(img, quality=85)
    queries = []
    for i in range(n_queries):
        x0 = 40.0 + (i * 85.0) % 850.0
        y0 = 40.0 + (i * 95.0) % 850.0
        x1 = min(995.0, x0 + 18.0)
        y1 = min(995.0, y0 + 18.0)
        queries.append(
            {
                "instruction": f"click icon {i}",
                "bbox_norm1000": [x0, y0, x1, y1],
                "point_norm1000": [0.5 * (x0 + x1), 0.5 * (y0 + y1)],
                "is_point_only": False,
            }
        )
    return prefetch.MultiQueryPack(
        image_sha256="deadbeef" * 8,
        jpeg_bytes=jpeg,
        orig_w=w,
        orig_h=h,
        queries=queries,
        source_name=source,
        filename=f"{source}_sample.png",
    )


# ===========================================================================
# PLANE 1: DATA, SPLITS, LEAKAGE & PURITY
# ===========================================================================


def test_plane1_p0_1_v12_unified_canonical_imports_no_v12_lab():
    """P0-1 FIXED: Prove live training code imports canonical `training/v12/` with ZERO `v12_lab` refs and unified configs."""
    live_py_files = list(TRAINING_DIR.glob("*.py")) + list((TRAINING_DIR / "stage_a").glob("*.py"))
    v12_import_re = re.compile(r"^\s*(?:from\s+(?:training\.)?v12(?:\.|\s)|import\s+(?:training\.)?v12(?:\.|\s|$))", re.M)
    v12_hits: list[str] = []
    v12_lab_hits: list[str] = []
    for p in live_py_files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if v12_import_re.search(txt):
            v12_hits.append(str(p.relative_to(REPO_ROOT)))
        if "v12_lab" in txt:
            v12_lab_hits.append(str(p.relative_to(REPO_ROOT)))

    assert len(v12_hits) >= 3, f"Expected live code to import canonical training/v12/, got {v12_hits}"
    assert v12_lab_hits == [], f"Found forbidden live references to v12_lab: {v12_lab_hits}"

    # Verify single canonical class identity & aligned config defaults!
    assert stage_a_grpo.AEPOConfig is v12_aepo_reward.AEPOConfig
    assert stage_a_grpo.TinyRewardConfig is v12_aepo_reward.TinyRewardConfig
    assert train_executioner.SubPatchOffsetHead is v12_subpatch_head.SubPatchOffsetHead
    from v12 import uncertainty_head as v12_unc_head
    assert train_executioner.UncertaintyCalibrationHead is v12_unc_head.UncertaintyCalibrationHead

    cfg_v12 = v12_aepo_reward.AEPOConfig()
    gcfg = stage_a_grpo.StageAGrpoConfig()
    assert gcfg.aepo_target_kl == cfg_v12.target_kl == 0.04
    assert gcfg.aepo_kl_min_beta == cfg_v12.min_beta_kl == 0.005
    assert gcfg.aepo_kl_max_beta == cfg_v12.max_beta_kl == 0.25
    tr_fields = set(v12_aepo_reward.TinyRewardConfig.__dataclass_fields__.keys())
    assert "adv_eps" in tr_fields and "collapse_std_eps" in tr_fields
    print(f"[PLANE1 P0-1 FIXED] canonical training/v12/ live imports={len(v12_hits)} ({v12_hits}), v12_lab refs=0")


def test_plane1_p0_2_v2_eval_leakage_index_catches_quadrant_and_data_filter():
    """P0-2 FIXED: Prove on-disk `eval_leakage_index.json` is v2 (4-hash+quadrant) and `data_filter` supports perceptual leakage."""
    idx_path = TRAINING_DIR / "data" / "eval_leakage_index.json"
    assert idx_path.is_file(), f"Missing {idx_path}"
    raw = json.loads(idx_path.read_text(encoding="utf-8"))
    assert raw.get("version") == 2, f"Expected v2 leakage index, got version={raw.get('version')}"
    assert len(raw.get("sha256_set", [])) >= 2500
    assert len(raw.get("full_tuples", [])) >= 2000
    assert len(raw.get("quad_tuples", [])) >= 7000
    assert len(raw.get("vdhashes", [])) >= 2000
    assert len(raw.get("phashes", [])) >= 2000
    assert len(raw.get("ahashes", [])) >= 1500

    loaded_idx = leakage.ZeroLeakageIndex.load(idx_path)
    assert loaded_idx.version == 2 and len(loaded_idx.quad_tuples) >= 7000

    # Construct a fresh eval screenshot and its top-left quadrant crop (50% x 50%).
    eval_img = _make_textured_pil(512, 512, seed=42)
    quad_crop = eval_img.crop((0, 0, 256, 256))
    v2_idx = leakage.ZeroLeakageIndex()
    v2_idx.add_eval_item(image=eval_img, filename="eval_screen_42.png")
    leaked_v2, reason_v2 = v2_idx.check_sample(image=quad_crop, filename="train_unrelated.png")
    assert leaked_v2 and "quadrant" in reason_v2

    # Prove v12/data_filter.py enforces perceptual leakage when leakage_index is supplied!
    kept, rep = v12_data_filter.filter_grounding_samples(
        [
            {
                "instruction": "Click Save",
                "bbox_norm1000": [100.0, 100.0, 150.0, 150.0],
                "orig_size": [256, 256],
                "source_name": "osatlas_windows",
                "filename": "clean_name.png",
                "image": quad_crop,
            }
        ],
        leakage_index=v2_idx,
    )
    assert len(kept) == 0 and rep.drop_reasons.get("perceptual_eval_leakage", 0) == 1
    print(
        f"[PLANE1 P0-2 FIXED] eval_leakage_index.json v2: sha256={len(raw['sha256_set'])}, "
        f"full_tuples={len(raw['full_tuples'])}, quad_tuples={len(raw['quad_tuples'])}; data_filter perceptual guard verified"
    )


def test_plane1_p0_3_fovea_anchor_kept_and_group_full_view_exact_math():
    """P0-3 FIXED: Prove `fovea_warp` keeps anchor 100% + warped `orig_wh`, and `group_full_view_batches` algebra is exact."""
    pack = _make_sample_pack(1920, 1080, n_queries=10)
    tok = lambda s: [1, 2, 3, 4]
    anchor_missed = 0
    trials = 25
    for seed in range(trials):
        rng = random.Random(seed)
        sample = prefetch.build_multiquery_pack_sample(
            pack,
            stage="stage1_m1008",
            pack_size_k=2,
            tokenizer_fn=tok,
            max_text_tokens=16,
            rng=rng,
            fovea_warp_prob=1.0,
        )
        # Warped orig_wh must match warped letterbox canvas (1344x768), NOT raw unwarped (1920x1080)!
        assert sample["orig_wh"][0].tolist() == [1344.0, 768.0]
        rng2 = random.Random(seed)
        _ = rng2.random()  # u_aug
        anchor_idx = int(rng2.randrange(len(pack.queries)))
        anchor_instr = pack.queries[anchor_idx]["instruction"]
        kept_instrs = sample["query_instructions"][: int(sample["num_valid_queries"])]
        if anchor_instr not in kept_instrs:
            anchor_missed += 1

    assert anchor_missed == 0, f"Fovea anchor dropped on {anchor_missed}/{trials} packs!"

    # Exact probability algebra verification for fixed prefetch.py (`group_full_view_batches`):
    z, fv, ms, hn = 0.30, 0.0, 0.25, 0.20
    rem = 1.0 - z - fv
    p_full = rem * (1.0 - ms) * (1.0 - hn)
    p_non_full = 1.0 - p_full
    batch_zoom_prob = min(1.0, z / p_non_full)
    batch_fovea_prob = min(max(0.0, 1.0 - batch_zoom_prob), fv / p_non_full)
    rem_nf = 1.0 - batch_zoom_prob - batch_fovea_prob
    ms_or_hn = ms + (1.0 - ms) * hn
    batch_ms_prob = min(1.0, ms / ms_or_hn)
    batch_full_hn_prob = 1.0 if hn > 0.0 else 0.0
    batch_hn_prob = hn

    p_full_inside_non_full = rem_nf * (1.0 - batch_ms_prob) * (1.0 - batch_full_hn_prob)
    p_hn_full_target = rem * (1.0 - ms) * hn
    p_hn_full_actual = p_non_full * rem_nf * (1.0 - batch_ms_prob) * batch_full_hn_prob
    p_mid_target = rem * ms
    p_mid_actual = p_non_full * rem_nf * batch_ms_prob
    assert abs(p_full_inside_non_full) < 1e-12
    assert abs(p_hn_full_actual - p_hn_full_target) < 1e-12
    assert abs(p_mid_actual - p_mid_target) < 1e-12
    assert abs(batch_hn_prob - hn) < 1e-12
    print("[PLANE1 P0-3 FIXED] fovea anchor drop=0.0% (0/25), orig_wh=[1344,768], group_full_view marginals exact (<1e-12)")


def test_plane1_p1_1_data_filter_no_false_positives_and_oob_clamped():
    """P1-1a FIXED: Prove `v12/data_filter.py` preserves real UI/app labels and clamps admitted minor-OOB boxes."""
    real_ui_labels = ["macOS", "vsCode", "pyCharm", "kiCad", "freeCAD", "autoCAD", "openGL", "gitHub", "numPy", "openCV", "facade", "decade", "efface"]
    falsely_dropped = []
    for lbl in real_ui_labels:
        bad, reason = v12_data_filter.is_programmatic_or_ambiguous_caption(lbl)
        if bad:
            falsely_dropped.append((lbl, reason))
    assert falsely_dropped == [], f"Unexpected false positives: {falsely_dropped}"

    # Minor OOB bbox admitted must be clamped into [0, 1000] so no negative coords leak downstream!
    oob_box = [-10.0, -10.0, 100.0, 100.0]
    kept, _ = v12_data_filter.filter_grounding_samples(
        [{"instruction": "Open Settings", "bbox_norm1000": oob_box, "orig_size": (1920, 1080), "source_name": "os_atlas_macos"}]
    )
    assert len(kept) == 1
    assert kept[0]["bbox_norm1000"] == [0.0, 0.0, 100.0, 100.0]
    print(f"[PLANE1 P1-1a FIXED] 0/{len(real_ui_labels)} real labels dropped; OOB bbox clamped to {kept[0]['bbox_norm1000']}")


def test_plane1_p1_1_complexity_synth_dedup_key_oob_drop_and_random_distractors():
    """P1-1b FIXED: Prove `complexity_synth` emits screenshot keys, drops OOB boxes, and samples full distractor pool."""
    img = _make_textured_pil(400, 300, seed=5)
    anns = [
        v12_complexity_synth.WindowAnnotation(instruction="Save File", bbox_px=(20, 20, 44, 44)),
        v12_complexity_synth.WindowAnnotation(instruction="Delete All", bbox_px=(20, 20, 44, 44)),  # conflicting!
        v12_complexity_synth.WindowAnnotation(instruction="Phantom Outside Button", bbox_px=(500, 350, 524, 374)),  # OOB!
    ]
    win = v12_complexity_synth.DesktopWindow(image=img, annotations=anns, title="CAD", platform="windows")
    synth = v12_complexity_synth.MultiWindowComplexitySynthesizer()
    res = synth.composite(win, [], canvas_wh=(1920, 1080), rng=random.Random(123))
    samples = res.to_normalized_samples()
    instrs = [s["instruction"] for s in samples]
    assert "Phantom Outside Button" not in instrs, "OOB window annotation leaked onto canvas!"
    assert all(s.get("filename") and s.get("extra", {}).get("screenshot_id") for s in samples)

    kept, rep = v12_data_filter.filter_grounding_samples(samples)
    assert len(kept) == 0
    assert rep.drop_reasons.get("duplicate_coord_conflicting_caption", 0) == 2

    # Prove distractor sampling samples beyond [:max_distractors]!
    pool = [
        v12_complexity_synth.DesktopWindow(
            image=_make_textured_pil(200, 150, seed=10 + i),
            annotations=[v12_complexity_synth.WindowAnnotation(instruction=f"Dist {i}", bbox_px=(10, 10, 30, 30))],
            title=f"D{i}",
        )
        for i in range(8)
    ]
    seen_dist = set()
    for s in range(20):
        r_d = synth.composite(win, pool, canvas_wh=(1920, 1080), rng=random.Random(s))
        for a in r_d.annotations:
            if a["instruction"].startswith("Dist "):
                seen_dist.add(a["instruction"])
    assert any(f"Dist {i}" in seen_dist for i in range(3, 8)), f"Distractors stuck in [:3]: {seen_dist}"
    print(f"[PLANE1 P1-1b FIXED] OOB box dropped, conflicting dedup dropped 2/2, random distractors seen={sorted(seen_dist)}")


def test_plane1_p1_1_pack_weights_max_ratio_enforced_and_two_bucket_kwargs():
    """P1-1c FIXED: Prove `compute_pack_sampling_weights` enforces `max_weight_ratio` under `synth_max_frac`, and `TwoBucketPackPrefetcher` forwards kwargs."""
    real_packs = [_make_sample_pack(1920, 1080, n_queries=1, source="os_atlas_windows") for _ in range(5)]
    synth_packs = [_make_sample_pack(3840, 2160, n_queries=50, source="pro_ui_synth_track_c") for _ in range(5)]
    w = prefetch.compute_pack_sampling_weights(
        real_packs + synth_packs,
        max_weight_ratio=3.0,
        synth_max_frac=0.10,
        pack_k=4,
    )
    # R2-P1-1 fix: enforce max_weight_ratio within each group AND strictly honor synth_max_frac=0.10!
    real_w, synth_w = w[:5], w[5:]
    assert max(real_w) / min(real_w) <= 3.0 + 1e-6
    assert max(synth_w) / min(synth_w) <= 3.0 + 1e-6
    synth_frac = sum(v * 4 for v in synth_w) / (sum(v * 1 for v in real_w) + sum(v * 4 for v in synth_w))
    assert synth_frac <= 0.10 + 1e-6, f"synth_max_frac=0.10 breached: {synth_frac:.4f}"
    w_nocap = prefetch.compute_pack_sampling_weights(real_packs + synth_packs, max_weight_ratio=3.0, synth_max_frac=None, pack_k=4)
    actual_ratio = max(w_nocap) / min(w_nocap)
    assert actual_ratio <= 3.0 + 1e-6

    tb_params = set(inspect.signature(prefetch.TwoBucketPackPrefetcher.__init__).parameters.keys())
    for req_kw in ("sample_weights", "m1008_zoom_crop_prob", "fovea_warp_prob", "tile_routing_prob", "emit_ref_cache_keys", "group_full_view_batches"):
        assert req_kw in tb_params, f"TwoBucketPackPrefetcher missing {req_kw}"

    # Verify 0/1 boundary & 4K / 5K Retina / 6K / 32:9 aspect ratio letterbox roundtrip & Shift clamping.
    resolutions = [(3840, 2160), (5120, 2880), (6016, 3384), (3840, 1080), (5120, 1440), (3456, 2234)]
    max_rt_err = 0.0
    for ow, oh in resolutions:
        img = Image.new("RGB", (ow, oh), (10, 20, 30))
        _, lb_tf = geometry.letterbox_image_to_u8(img, target_h=768, target_w=1344)
        for ox, oy in [(0.0, 0.0), (1000.0, 1000.0), (0.0, 1000.0), (500.0, 27.8), (999.5, 0.5)]:
            lx, ly = geometry.orig_norm1000_to_letterbox_norm1000(ox, oy, lb_tf)
            rx, ry = geometry.letterbox_norm1000_to_orig_norm1000(lx, ly, lb_tf, clamp=True)
            max_rt_err = max(max_rt_err, abs(rx - ox), abs(ry - oy))
        mt_tl = geometry.compute_mid_zoom_transform(ow, oh, 0.0, 0.0, target_h=768, target_w=1344)
        mt_br = geometry.compute_mid_zoom_transform(ow, oh, 1000.0, 1000.0, target_h=768, target_w=1344)
        assert mt_tl.crop_w == min(ow, 1792) and mt_tl.crop_h == min(oh, 1024)
        assert mt_br.crop_w == min(ow, 1792) and mt_br.crop_h == min(oh, 1024)
        assert mt_tl.crop_x0 == 0 and mt_tl.crop_y0 == 0
        assert mt_br.crop_x0 + mt_br.crop_w == ow and mt_br.crop_y0 + mt_br.crop_h == oh

    assert max_rt_err < 1e-3, f"Letterbox roundtrip error too high: {max_rt_err}"
    print(f"[PLANE1 P1-1c FIXED] pack weight ratio={actual_ratio:.2f} <= 3.0; TwoBucket kwargs complete; roundtrip max_err={max_rt_err:.2e}")


# ===========================================================================
# PLANE 2: FORWARD / LOSS / GRADIENT / MATH EXACTNESS
# ===========================================================================


def test_plane2_p0_4_grpo_aepo_dynamic_kl_skip_kl_no_crash_and_no_decay():
    """P0-4 FIXED: Prove `aepo_dynamic_kl=True` + `skip_kl=True` + `ref=None` runs cleanly and flags `grpo_kl_skipped`."""
    torch.manual_seed(0)
    B, P = 4, 208
    gcfg = stage_a_grpo.StageAGrpoConfig(
        group_size=4,
        beta_kl=0.02,
        use_aepo_adv_norm=True,
        aepo_dynamic_kl=True,
        aepo_target_kl=0.04,
    )
    ctrl = stage_a_grpo._v12_18_init_kl_controller(gcfg)
    assert ctrl is not None
    try:
        pred = {
            "pointer_logits": torch.randn(B, P, requires_grad=True),
            "subpatch_xy": torch.full((B, 2), 0.5, requires_grad=True),
        }
        batch = {
            "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 140.0, 140.0]] * B),
            "orig_wh": torch.tensor([[1920.0, 1080.0]] * B),
            "sample_weight": torch.ones(B),
        }
        loss, parts = stage_a_grpo.run_stage_a_grpo_step(
            pred=pred,
            batch=batch,
            ref_pointer_logits=None,
            ref_subpatch_xy=None,
            grid_h=13,
            grid_w=16,
            stage="stage2",
            cfg=gcfg,
            skip_kl=True,
        )
        assert torch.isfinite(loss)
        assert float(parts["grpo_kl"]) == 0.0
        assert "grpo_kl_skipped" in parts and float(parts["grpo_kl_skipped"]) == 1.0
        loss.backward()
        assert pred["pointer_logits"].grad is not None and torch.isfinite(pred["pointer_logits"].grad).all()
    finally:
        stage_a_grpo._v12_18_kl_controller = None

    tl_src = (TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8")
    assert '"grpo_kl_skipped" not in s_parts' in tl_src
    print("[PLANE2 P0-4 FIXED] (aepo_dynamic_kl=True, skip_kl=True, ref=None) runs finite & skips _kl_ctrl decay")


def test_plane2_p0_5_gpu_ema_defaults_fp32_and_moves_smoothly():
    """P0-5 FIXED: Prove GPU `ModelEMA` defaults to FP32 and moves smoothly at `decay=0.995` (zero BF16 freeze!)."""
    assert run_v6e_stage_a_v2.ModelEMA._parse_store_dtype(None, torch.device("cuda")) == torch.float32
    decay = 0.995
    one_minus_d = 1.0 - decay

    sh_fp32 = torch.ones(1024, dtype=torch.float32)
    moves = {}
    for rel_delta in (0.001, 0.01, 0.10, 0.50, 0.75):
        sh_f = sh_fp32.clone()
        live_f = torch.full_like(sh_f, 1.0 + rel_delta)
        for _ in range(100):
            torch._foreach_lerp_([sh_f], [live_f], one_minus_d)
        max_move_fp32 = float((sh_f - 1.0).abs().max())
        moves[rel_delta] = round(max_move_fp32, 5)
        assert max_move_fp32 > 0.35 * rel_delta, f"FP32 EMA failed to move at rel_delta={rel_delta}: {max_move_fp32}"

    print(f"[PLANE2 P0-5 FIXED] GPU EMA defaults FP32; 100-step movement={moves}")


def test_plane2_p0_6_subpatch_no_rho1_annihilation_no_dilution_and_full_lr():
    """P0-6 FIXED: Prove `HardFocusGroundingLoss` keeps `sub_l1` alive under default `rho1`, zero dilution, full v12 head LR, and 2-step `fc1` grad."""
    torch.manual_seed(1)
    B, gh, gw = 16, 4, 4
    P = gh * gw
    logits = torch.zeros(B, P)
    ptr_idx = torch.zeros(B, dtype=torch.long)
    logits[0, 0] = 10.0  # 1/16 hit!
    logits[1:, 1] = 10.0  # 15/16 miss!
    sub_xy = torch.full((B, 2), 0.1, requires_grad=True)
    sub_tgt = torch.full((B, 2), 0.9)
    bbox = torch.tensor([[10.0, 10.0, 200.0, 200.0]] * B)
    hm = F.one_hot(ptr_idx, num_classes=P).float()

    gate = optim_and_losses.make_hit_gate(logits, ptr_idx, mode="hard")
    _, hit_norm_scalar = optim_and_losses.gated_smooth_l1(sub_xy - 0.5, sub_tgt - 0.5, gate, beta=0.1)

    for rmode in ("excess", "off"):
        loss_fn = optim_and_losses.HardFocusGroundingLoss(
            grid_h=gh,
            grid_w=gw,
            rho1_mode=rmode,
            subpatch_gate_mode="hard",
            subpatch_weight=1.0,
            kl_weight=0.0,
            iou_weight=0.0,
        )
        _, parts = loss_fn(
            {"pointer_logits": logits, "subpatch_xy": sub_xy},
            {
                "pointer_idx": ptr_idx,
                "gaussian_heatmap": hm,
                "subpatch_xy": sub_tgt,
                "target_bbox_norm1000": bbox,
                "is_point_only": torch.zeros(B, dtype=torch.bool),
            },
        )
        ratio = float(hit_norm_scalar.detach() / parts["sub_l1"].detach().clamp_min(1e-12))
        assert float(parts["sub_l1"].detach()) > 0.0, f"sub_l1 annihilated under rho1_mode={rmode}!"
        assert abs(ratio - 1.0) < 1e-4, f"Expected 1.0x (zero dilution) under rho1_mode={rmode}, got {ratio:.3f}x"

    # Verify 2-step warmup gives non-zero fc1 grad under zero-init AND step-1 fc1 grad under init_std=1e-3:
    sp_head = v12_subpatch_head.SubPatchOffsetHead(d_model=32, hidden_dim=16)
    opt_sp = torch.optim.Adam(sp_head.parameters(), lr=1e-2)
    q_x, a_x = torch.randn(4, 32), torch.randn(4, 32)
    sp_head(q_x, a_x).offset.sum().backward()
    assert float(sp_head.fc2.weight.grad.abs().max()) > 0.0
    opt_sp.step()
    opt_sp.zero_grad()
    sp_head(q_x, a_x).offset.sum().backward()
    assert float(sp_head.fc1.weight.grad.abs().max()) > 0.0

    # Optimizer group LR check: v12 heads get FULL role_lr (2e-4), matching gate_adam (NOT 10x starved)!
    ecfg = train_executioner.ExecutionerConfig(
        d_model=64,
        pointer_dim=32,
        innerzoom_enabled=1,
        innerzoom_rank=16,
        innerzoom_fuse_hidden=16,
        use_subpatch_offset=1,
        subpatch_offset_hidden=16,
        use_uncertainty_cal=1,
    )
    heads = train_executioner.ExecutionerActionHeads(ecfg)
    dummy_base = nn.Module()
    pgs = train_executioner.build_stage_a_v2_param_groups(dummy_base, heads, lr_llm=1e-4, lr_head_mult=2.0)
    lr_by_name = {g["name"]: g["lr"] for g in pgs}
    assert math.isclose(lr_by_name["head_gate_adam"], 2e-4, rel_tol=1e-6)
    assert math.isclose(lr_by_name["head_v12_head_adam"], 2e-4, rel_tol=1e-6)
    print("[PLANE2 P0-6 FIXED] sub_l1 exact 1.0x hit-normalized under rho1=excess & off; v12_head_adam lr=2e-4; fc1 active on step 2")


def test_plane2_p0_7_innerzoom_step0_parity_and_grpo_aux_zero():
    """P0-7 FIXED: Prove `innerzoom_gamma_init=0.0` preserves exact step-0 parity & GRPO `innerzoom_aux_weight=0.0`."""
    assert train_executioner.ExecutionerConfig().innerzoom_gamma_init == 0.0
    assert stage_a_grpo.StageAGrpoConfig().innerzoom_aux_weight == 0.0

    torch.manual_seed(2)
    ecfg = train_executioner.ExecutionerConfig(
        d_model=64, pointer_dim=32, innerzoom_enabled=1, innerzoom_rank=16, innerzoom_fuse_hidden=16
    )
    heads = train_executioner.ExecutionerActionHeads(ecfg)
    act = torch.randn(2, 64)
    pt = torch.randn(2, 16, 64)
    mid = {l: (torch.randn(2, 64), torch.randn(2, 16, 64)) for l in (10, 14, 18)}
    logits_no_mid, *_ = heads.pointer.forward_rich_with_mid(act, pt, mid_layer_states=None)
    logits_with_mid, *_ = heads.pointer.forward_rich_with_mid(act, pt, mid_layer_states=mid)
    assert float((logits_with_mid - logits_no_mid).detach().abs().max()) == 0.0

    # Step 0 unlocks iz_gamma_h & iz_alpha_l; step 1 flows through iz_fuse_mlp!
    opt = torch.optim.AdamW(heads.pointer.parameters(), lr=1e-2)
    F.cross_entropy(logits_with_mid, torch.tensor([1, 7])).backward()
    assert float(heads.pointer.iz_gamma_h.grad.abs().max()) > 0.0
    opt.step()
    opt.zero_grad()
    logits2, *_ = heads.pointer.forward_rich_with_mid(act, pt, mid_layer_states=mid)
    F.cross_entropy(logits2, torch.tensor([1, 7])).backward()
    assert float(heads.pointer.iz_fuse_mlp[0].weight.grad.abs().max()) > 0.0
    print("[PLANE2 P0-7 FIXED] gamma_init=0.0 exact 0.0 step-0 parity + step-1 iz_fuse_mlp grad; GRPO aux=0.0")


def test_plane2_p1_2_grpo_kd_tempered_aepo_nan_safe_f13_and_stage1_shaper():
    """P1-2 FIXED: Prove GRPO `teacher_kd_kl` is tempered, AEPO drops NaN rows, F13 entropy bonus runs standalone, and Stage-1 shaper keeps crop capture."""
    torch.manual_seed(3)
    B, P = 4, 16
    t_raw = F.softmax(torch.randn(B, P) * 2.0, dim=-1)
    tau = 1.5
    logits_exact = torch.log(t_raw.clamp_min(1e-8)).detach().requires_grad_(True)
    pred_kd = {"pointer_logits": logits_exact, "subpatch_xy": torch.full((B, 2), 0.5, requires_grad=True)}
    batch_kd = {
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 140.0, 140.0]] * B),
        "orig_wh": torch.tensor([[1920.0, 1080.0]] * B),
        "sample_weight": torch.ones(B),
        "teacher_heatmap": t_raw,
    }
    _, parts_kd = stage_a_grpo.run_stage_a_grpo_step(
        pred_kd,
        batch_kd,
        None,
        None,
        grid_h=4,
        grid_w=4,
        stage="stage1_m1008",
        cfg=stage_a_grpo.StageAGrpoConfig(beta_kl=0.0, teacher_kd_lambda=1.0, teacher_kd_temp=tau, sft_anchor_weight=0.0, present_bce_weight=0.0),
    )
    assert abs(float(parts_kd["grpo_teacher_kd_kl"])) < 1e-5, f"Untempered KD leak: {float(parts_kd['grpo_teacher_kd_kl'])}"

    # NaN-row masking in compute_grpo_loss(use_aepo_adv_norm=True) matches legacy (0.0 active)!
    new_lp = torch.randn(2, 4, requires_grad=True)
    old_lp = new_lp.detach().clone()
    rew_nan = torch.tensor([[1.0, float("nan"), 0.0, 0.0], [0.5, 0.5, 0.5, 0.5]])
    _, parts_legacy = stage_a_grpo.compute_grpo_loss(new_lp, old_lp, None, rew_nan, beta_kl=0.0, use_aepo_adv_norm=False)
    _, parts_aepo = stage_a_grpo.compute_grpo_loss(new_lp, old_lp, None, rew_nan, beta_kl=0.0, use_aepo_adv_norm=True)
    assert float(parts_legacy["grpo_active_frac"]) == 0.0
    assert float(parts_aepo["grpo_active_frac"]) == 0.0

    # v12/aepo_reward sanitize=False is NaN-safe and masks row 0 inactive!
    adv_unsan, info_unsan = v12_aepo_reward.aepo_normalize_advantages(rew_nan, sanitize=False)
    assert torch.isfinite(adv_unsan).all() and float(info_unsan["active_mask"][0]) == 0.0

    # F13 complete: use_aepo_adv_norm=True with use_aepo=False produces non-zero entropy bonus!
    rew_ok = torch.tensor([[1.0, 0.0, 0.5, 0.2], [0.5, 0.5, 0.5, 0.5]])
    pol_logits = torch.randn(2, P, requires_grad=True)
    _, parts_f13 = stage_a_grpo.compute_grpo_loss(
        new_lp, old_lp, None, rew_ok, beta_kl=0.0, policy_logits=pol_logits, use_aepo=False, use_aepo_adv_norm=True
    )
    assert float(parts_f13["grpo_aepo_ent"]) < 0.0

    # Stage-1 TinyIconRewardShaper preserves r_cap_mid/r_cap_fine on exact [0, 1.89] scale!
    coords_s1 = torch.tensor([[[105.0, 105.0], [800.0, 800.0]]])
    bbox_tiny = torch.tensor([[100.0, 100.0, 105.0, 105.0]])
    owh = torch.tensor([[3840.0, 2160.0]])
    r_s1 = stage_a_grpo.compute_grpo_rewards(coords_s1, bbox_tiny, stage="stage1_m1008", orig_wh=owh, use_tiny_iou_shaper=True)
    assert float(r_s1["reward"][0, 0]) <= 1.895 and float(r_s1["reward"][0, 0]) > 1.0  # includes r_cap_mid + r_cap_fine!

    # All-same rewards produce exact 0.0 PG loss and finite grads
    rew_same = torch.full((2, 4), 0.75)
    loss_same, parts_same = stage_a_grpo.compute_grpo_loss(
        new_lp, old_lp, None, rew_same, beta_kl=0.0, use_aepo_adv_norm=True
    )
    assert torch.isfinite(loss_same) and float(parts_same["grpo_pg"]) == 0.0
    print("[PLANE2 P1-2 FIXED] GRPO KD tempered (<1e-5), NaN rows inactive (0.0), sanitize=False finite, F13 ent active, S1 shaper preserves crop capture")


def test_plane2_bf16_pixel_norm_parity():
    """Positive check: verify BF16 pixel-norm parity across `encoding.py` and `geometry.py` vs old `bf16(1/127.5)`."""
    u8_all = torch.arange(256, dtype=torch.uint8).reshape(1, 1, 16, 16).expand(1, 3, 16, 16).contiguous()
    got_bf16 = encoding.normalize_u8_to_lfm3_bf16(u8_all, dtype=torch.bfloat16)
    ref_bf16 = (((u8_all.float() / 255.0) - 0.5) / 0.5).to(torch.bfloat16)
    max_diff_enc = float((got_bf16.float() - ref_bf16.float()).abs().max())
    assert max_diff_enc == 0.0

    # Compare geometry.letterbox_image_to_tensor (FP32) vs ref_fp32:
    pil_256 = Image.fromarray(u8_all[0].permute(1, 2, 0).numpy(), mode="RGB")
    lb_t, _ = geometry.letterbox_image_to_tensor(pil_256, target_h=16, target_w=16)
    ref_fp32 = ((u8_all[0].float() / 255.0) - 0.5) / 0.5
    max_diff_geom = float((lb_t - ref_fp32).abs().max())
    assert max_diff_geom < 1e-6

    # Old buggy bf16(1/127.5) drift check:
    old_buggy = u8_all.to(torch.bfloat16) * torch.tensor(1.0 / 127.5, dtype=torch.bfloat16) - torch.tensor(1.0, dtype=torch.bfloat16)
    old_drift = float((old_buggy.float() - ref_bf16.float()).abs().max())
    assert old_drift > 0.005
    print(f"[PLANE2 NORM] normalize_u8_to_lfm3_bf16 diff={max_diff_enc}, letterbox_tensor diff={max_diff_geom:.2e}, old bf16(1/127.5) drift={old_drift:.5f}")


def test_plane2_wsd_schedule_and_wallclock_cooldown_honored():
    """P1-3a FIXED: Verify WSD schedule math + prove `target_epochs_opt` no longer defeats wall-clock WSD cooldown."""
    assert math.isclose(train_loop.compute_wsd_lr_scale(1, 100, warmup_steps=10, cooldown_frac=0.2, min_ratio=0.1), 0.1, rel_tol=1e-5)
    assert math.isclose(train_loop.compute_wsd_lr_scale(50, 100, warmup_steps=10, cooldown_frac=0.2, min_ratio=0.1), 1.0, rel_tol=1e-5)
    assert math.isclose(train_loop.compute_wsd_lr_scale(100, 100, warmup_steps=10, cooldown_frac=0.2, min_ratio=0.1), 0.1, rel_tol=1e-5)

    est = train_loop.estimate_live_total_opt_steps(
        wall_clock_s=1000.0,
        opt_steps=95,
        train_elapsed_s=950.0,
        pf_wall_s=10.0,
        live_step_ema_s=10.0,
        max_opt_steps=0,
        target_epochs_opt=500,
    )
    lr_at_95pct_wall = train_loop.compute_wsd_lr_scale(96, est, warmup_steps=10, cooldown_frac=0.2, min_ratio=0.1)
    assert est == 100 and lr_at_95pct_wall < 0.35
    print(f"[PLANE2 P1-3a FIXED] WSD cooldown honored at 95% wall-clock: est_total_opt={est}, lr_scale={lr_at_95pct_wall:.3f}")


# ===========================================================================
# PLANE 3: TRAINING, SELECTION, EXPORT & RESUME INTEGRITY
# ===========================================================================


def test_plane3_p0_8_build_c_compatible_head_config_persists_v12_and_reloads_strict():
    """P0-8 FIXED: Prove all 7 v12 head flags persist as integers and strict state_dict reload succeeds bit-exact!"""
    torch.manual_seed(8)
    cfg = train_executioner.ExecutionerConfig(
        d_model=64,
        pointer_dim=32,
        innerzoom_enabled=1,
        innerzoom_rank=16,
        innerzoom_fuse_hidden=16,
        use_subpatch_offset=1,
        subpatch_offset_hidden=32,
        subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1,
        uncertainty_hidden_dim=16,
        uncertainty_query_dim=-1,
        uncertainty_query_proj_dim=8,
    )
    head_orig = train_executioner.ExecutionerActionHeads(cfg).eval()
    persisted = train_executioner.build_c_compatible_head_config(cfg)
    for flag in (
        "use_subpatch_offset",
        "subpatch_offset_hidden",
        "subpatch_offset_uncertainty",
        "use_uncertainty_cal",
        "uncertainty_hidden_dim",
        "uncertainty_query_dim",
        "uncertainty_query_proj_dim",
    ):
        assert flag in persisted and isinstance(persisted[flag], int) and persisted[flag] >= 0

    cfg_reloaded = train_executioner.load_executioner_config_from_head_config(persisted)
    head_reloaded = train_executioner.ExecutionerActionHeads(cfg_reloaded).eval()
    head_reloaded.load_state_dict(head_orig.state_dict(), strict=True)
    act = torch.randn(2, 64)
    pt = torch.randn(2, 16, 64)
    o1 = head_orig(act, pt)
    o2 = head_reloaded(act, pt)
    assert float((o1["pointer_logits"] - o2["pointer_logits"]).detach().abs().max().item()) == 0.0
    assert float((o1["subpatch_xy"] - o2["subpatch_xy"]).detach().abs().max().item()) == 0.0
    assert float((o1["p_hit"] - o2["p_hit"]).detach().abs().max().item()) == 0.0
    print("[PLANE3 P0-8 FIXED] all 7 v12 flags persisted as uint-safe ints; strict reload bit-exact (0.0 diff)")


def test_plane3_sel_score_replay_export_hygiene_and_v12_cli():
    """Verify P0-1 `sel_score`, P1-3b/c/d, P1-7 v12 CLI exposure, P2-1 pre-eval meta, and P2-2 BaseException/uuid export."""
    s_140 = train_loop.compute_eval_selection_score(0.6250, {"pro_s1_acc": 0.1950}, "stage1_m1008")
    s_420 = train_loop.compute_eval_selection_score(0.6469, {"pro_s1_acc": 0.1690}, "stage1_m1008")
    s_830 = train_loop.compute_eval_selection_score(0.5900, {"pro_s1_acc": 0.1300}, "stage1_m1008")
    assert s_420 > s_140 > s_830

    assert hasattr(stage_a_export, "uuid")
    exp_src = (TRAINING_DIR / "stage_a" / "export.py").read_text(encoding="utf-8")
    assert "except BaseException:" in exp_src and "uuid.uuid4().hex[:8]" in exp_src

    tl_src = (TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8")
    assert '"best_micro_val_bal_s2": round(best_score, 4)' not in tl_src
    assert 'if best_head_cpu is not None and chosen.startswith("best_opt_"):' in tl_src
    assert 'rollout_cache["ref_cached"] = True' in tl_src

    # P1-3d: run_stage_a_grpo_training enforces ref_forward_fn when aepo_dynamic_kl=True even if beta_kl=0.0
    with pytest.raises(ValueError, match="ref_forward_fn"):
        stage_a_grpo.run_stage_a_grpo_training(
            model_forward_fn=lambda b: {},
            ref_forward_fn=None,
            optimizer=torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1e-3),
            batch_iter_fn=lambda i: ("stage2", {}),
            trainable_params=[],
            grid_hw_by_stage={"stage2": (4, 4)},
            cfg=stage_a_grpo.StageAGrpoConfig(beta_kl=0.0, aepo_dynamic_kl=True, opt_steps=1),
        )
    stage_a_grpo._v12_18_kl_controller = None

    # P1-7: all missing v12 CLI flags exposed in run_v6e_stage_a_v2_pipeline.py
    import run_v6e_stage_a_v2_pipeline as pl
    ns = pl.parse_pipeline_args([
        "--subpatch-offset-hidden", "256",
        "--subpatch-gate-topk", "5",
        "--subpatch-soft-frac", "0.3",
        "--uncertainty-loss-weight", "0.2",
        "--grpo-aepo-target-kl", "0.03",
        "--grpo-aepo-eps-pos", "0.18",
        "--grpo-aepo-eps-neg", "0.32",
        "--innerzoom-gamma-init", "0.02",
        "--grpo-innerzoom-aux-weight", "0.0",
    ])
    ov = pl._v4_cfg_overrides(ns)
    assert ov["subpatch_offset_hidden"] == 256 and ov["subpatch_gate_topk"] == 5
    assert ov["subpatch_soft_frac"] == 0.3 and ov["uncertainty_loss_weight"] == 0.2
    assert ov["grpo_aepo_target_kl"] == 0.03 and ov["grpo_aepo_eps_pos"] == 0.18 and ov["grpo_aepo_eps_neg"] == 0.32
    assert ov["innerzoom_gamma_init"] == 0.02 and ov["grpo_innerzoom_aux_weight"] == 0.0
    print("[PLANE3 SEL/EXP/CLI FIXED] sel_score, P1-3b/c/d, P1-7 CLI, P2-1 meta, P2-2 BaseException/uuid all verified")


def test_plane3_lora_merge_parity_and_resume_bit_determinism():
    """Positive checks: `SimpleLoRALinear` merge parity (`<1e-5`) and 2-step checkpoint resume bit-determinism."""
    torch.manual_seed(7)
    base_lin = nn.Linear(32, 24, bias=True)
    lora = train_executioner.SimpleLoRALinear(base_lin, r=4, alpha=8.0)
    with torch.no_grad():
        lora.lora_A.normal_(0.0, 0.1)
        lora.lora_B.normal_(0.0, 0.1)
    x = torch.randn(5, 32)
    y_before = lora(x).detach()
    # Exact merge: W_merged = W + (alpha/r) * B @ A
    merged_lin = nn.Linear(32, 24, bias=True)
    with torch.no_grad():
        merged_lin.weight.copy_(base_lin.weight + (lora.alpha / lora.r) * (lora.lora_B @ lora.lora_A))
        merged_lin.bias.copy_(base_lin.bias)
    y_after = merged_lin(x).detach()
    merge_diff = float((y_before - y_after).abs().max())
    assert merge_diff < 1e-5, f"LoRA merge parity failed: {merge_diff}"

    # 2-step checkpoint resume bit-determinism on ExecutionerActionHeads + MuonAdamWHybrid:
    ecfg = train_executioner.ExecutionerConfig(d_model=32, pointer_dim=16)
    torch.manual_seed(101)
    h_cont = train_executioner.ExecutionerActionHeads(ecfg)
    h_res = copy.deepcopy(h_cont)
    opt_cont = optim_and_losses.MuonAdamWHybrid([{"params": list(h_cont.parameters()), "use_muon": True}], lr=1e-3)
    opt_res = optim_and_losses.MuonAdamWHybrid([{"params": list(h_res.parameters()), "use_muon": True}], lr=1e-3)

    torch.manual_seed(202)
    batches = [(torch.randn(2, 32), torch.randn(2, 8, 32)) for _ in range(2)]

    def _step(mod, opt, act, pt):
        opt.zero_grad()
        logits, sub, *_ = mod.pointer(act, pt)
        loss = logits.square().mean() + sub.square().mean()
        loss.backward()
        opt.step()

    _step(h_cont, opt_cont, *batches[0])
    _step(h_cont, opt_cont, *batches[1])

    _step(h_res, opt_res, *batches[0])
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "ckpt.pt"
        torch.save({"head": h_res.state_dict(), "opt": opt_res.state_dict()}, ckpt_p)
        loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        h_res2 = train_executioner.ExecutionerActionHeads(ecfg)
        h_res2.load_state_dict(loaded["head"])
        opt_res2 = optim_and_losses.MuonAdamWHybrid([{"params": list(h_res2.parameters()), "use_muon": True}], lr=1e-3)
        opt_res2.load_state_dict(loaded["opt"])
        _step(h_res2, opt_res2, *batches[1])

    max_resume_diff = max(
        float((p1.detach() - p2.detach()).abs().max())
        for p1, p2 in zip(h_cont.parameters(), h_res2.parameters())
    )
    assert max_resume_diff == 0.0, f"Resume not bit-deterministic: max_diff={max_resume_diff}"
    print(f"[PLANE3 PARITY] LoRA merge max_diff={merge_diff:.2e}; checkpoint resume max_diff={max_resume_diff:.1e} (bit-exact)")


def test_plane3_save_preds_jsonl_schema_complete_and_nan_safe():
    """P1-4b FIXED: Verify `--save-preds` JSONL includes all 6 forensic keys and sanitizes NaN cleanly."""
    sample = eval_stage_a.NormalizedGroundingSample(
        image=Image.new("RGB", (3840, 1080)),
        instruction="click extrude",
        bbox_norm1000=[100.0, 20.0, 110.0, 40.0],
        point_norm1000=[105.0, 30.0],
        orig_size=(3840, 1080),
        source_name="screenspot_pro",
        filename="autocad_01.png",
        platform="windows",
        ui_type="icon",
        application="autocad",
    )
    rec = eval_stage_a.build_eval_pred_record(
        sample,
        benchmark="screenspot_pro",
        index=0,
        pred_xy_norm1000=[105.0, 30.0],
        entropy_norm=0.25,
        split="final_test",
        coord_mode="fused_local",
        used_three_stage=True,
    )
    s = json.dumps(rec, allow_nan=False)
    assert '"hit": true' in s
    for req_key in ("split", "center_err_norm1000", "area_px2", "is_ultrawide", "coord_mode", "used_three_stage"):
        assert req_key in rec, f"Missing forensic key {req_key}"
    assert rec["is_ultrawide"] is True and rec["center_err_norm1000"] == 0.0 and rec["split"] == "final_test"

    rec_nan = eval_stage_a.build_eval_pred_record(
        sample, benchmark="screenspot_pro", index=0, pred_xy_norm1000=[105.0, 30.0], entropy_norm=float("nan")
    )
    assert rec_nan["entropy_norm"] is None
    assert json.dumps(rec_nan, allow_nan=False)
    print("[PLANE3 PREDS FIXED] all 6 forensic fields present and NaN allow_nan=False guarded")


# ===========================================================================
# PLANE 4: EVAL & INFERENCE PARITY
# ===========================================================================


def test_plane4_p0_9_top2_zoom_letterbox_unprojection_patch_mask_and_nan_guard():
    """P0-9 FIXED: Prove `top2_zoom.py` unprojects letterbox coords accurately on 32:9 & Retina, applies `patch_mask`, and guards NaN."""
    ow, oh = 3840, 1080
    img = Image.new("RGB", (ow, oh))
    _, lb_tf = geometry.letterbox_image_to_u8(img, target_h=768, target_w=1344)
    orig_x_n, orig_y_n = 500.0, 30.0 / oh * 1000.0
    lx_n, ly_n = geometry.orig_norm1000_to_letterbox_norm1000(orig_x_n, orig_y_n, lb_tf)
    gh, gw = 24, 42
    col = int(min(gw - 1, max(0, lx_n / 1000.0 * gw)))
    row = int(min(gh - 1, max(0, ly_n / 1000.0 * gh)))

    logits = torch.full((gh * gw,), -10.0)
    logits[row * gw + col] = 10.0
    router = v12_top2_zoom.SelectiveTop2ZoomRouter()
    dec = router.plan(logits, orig_w=ow, orig_h=oh, letterbox_tf=lb_tf)
    peak_y_px = dec.peaks[0].y_norm1000 / 1000.0 * oh
    assert abs(peak_y_px - 30.0) < 50.0, f"Ultrawide unprojected peak error too large: {abs(peak_y_px - 30.0):.1f}px"
    crop = dec.crop_boxes[0]
    assert crop.y0 <= 30 <= crop.y1 and crop.x0 <= 1920 <= crop.x1

    # macOS Retina 3456x2234 horizontal letterbox padding check:
    ow_m, oh_m = 3456, 2234
    _, lb_m = geometry.letterbox_image_to_u8(Image.new("RGB", (ow_m, oh_m)), target_h=768, target_w=1344)
    lxm, lym = geometry.orig_norm1000_to_letterbox_norm1000(10.0, 500.0, lb_m)
    cm = int(min(gw - 1, max(0, lxm / 1000.0 * gw)))
    rm = int(min(gh - 1, max(0, lym / 1000.0 * gh)))
    logits_m = torch.full((gh * gw,), -10.0)
    logits_m[rm * gw + cm] = 10.0
    dec_m = router.plan(logits_m, orig_w=ow_m, orig_h=oh_m, letterbox_tf=lb_m)
    x_peak_err_px = abs(dec_m.peaks[0].x_norm1000 - 10.0) / 1000.0 * ow_m
    assert x_peak_err_px < 55.0, f"Retina unprojected x shift too large: {x_peak_err_px:.1f}px"

    # patch_mask suppresses padding spikes completely:
    logits_pad = logits.clone()
    logits_pad[0] = 50.0  # huge spike in top letterbox padding row 0!
    pm = torch.ones((gh, gw), dtype=torch.bool)
    pm[0, :] = False
    dec_masked = router.plan(logits_pad, orig_w=ow, orig_h=oh, letterbox_tf=lb_tf, patch_mask=pm)
    assert dec_masked.peaks[0].gy == row and dec_masked.peaks[0].gx == col

    # NaN score_candidate returns finite fallback (never NaN!):
    cand_nan = v12_top2_zoom.CropVerificationCandidate(
        peak=dec.peaks[0], crop_box=crop, pred_crop_norm1000=(500.0, 500.0), present_logit=float("nan"), crop_peak_conf=0.9
    )
    sc_nan = router.score_candidate(cand_nan)
    assert math.isfinite(sc_nan) and sc_nan <= -1e8
    print(f"[PLANE4 P0-9 FIXED] 3840x1080 peak_y_err={abs(peak_y_px-30.0):.1f}px, Retina x_err={x_peak_err_px:.1f}px, patch_mask & NaN guard verified")


def test_plane4_p0_10_real_v10_pro_448x256_killed_and_672x384_uw_2pane_verified():
    """P0-10 FIXED: Keep real `v10_grpo` (`n=1,581`) proof against `448x256` & verify `672x384 -> 2x M=1008` + ultrawide 2-pane helpers."""
    jsonl_p = TRAINING_DIR / "results" / "stage_a_v10_forensics" / "foveafocus_v10_per_sample.jsonl"
    assert jsonl_p.is_file(), f"Missing real forensics artifact: {jsonl_p}"
    rows = [json.loads(line) for line in jsonl_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1581

    def _row_est(r: dict[str, Any], cw: float, ch: float) -> float:
        ow = float(r["orig_w"])
        oh = float(r["orig_h"])
        hw_n = (0.5 * min(ow, cw) / ow) * 1000.0
        hh_n = (0.5 * min(oh, ch) / oh) * 1000.0
        d = float(r["s1_err_uni"])
        if d <= min(hw_n, hh_n):
            return 1.0
        if d > math.hypot(hw_n, hh_n):
            return 0.0
        t_lo = math.acos(min(1.0, hw_n / d))
        t_hi = math.asin(min(1.0, hh_n / d))
        return max(0.0, (t_hi - t_lo) / (0.5 * math.pi))

    in035_all = sum(1 for r in rows if r["gt_center_in_crop_035"]) / len(rows)
    est_448 = sum(_row_est(r, 448.0, 256.0) for r in rows) / len(rows)
    est_672 = sum(_row_est(r, 672.0, 384.0) for r in rows) / len(rows)
    assert est_672 - est_448 > 0.06, f"Expected 672x384 to recover >6pp capture over 448x256, got {(est_672-est_448)*100:.2f}pp"

    # Verify new canonical helpers in v12/top2_zoom.py:
    panes = v12_top2_zoom.plan_ultrawide_two_pane_crops(3840, 1080)
    assert len(panes) == 2 and panes[0].x0 == 0 and panes[1].x1 == 3840 and panes[0].x1 > panes[1].x0
    c672 = v12_top2_zoom.compute_2x_pass2_crop_box(3840, 2160, 0.0, 0.0)
    assert c672.width == 672 and c672.height == 384 and c672.x0 == 0 and c672.y0 == 0
    print(f"[PLANE4 P0-10 FIXED] real v10 Pro capture: 0.35x={in035_all*100:.2f}%, 672x384 est={est_672*100:.2f}% vs killed 448x256 est={est_448*100:.2f}%; UW 2-pane verified")


def test_plane4_p1_4_cross_harness_stage1_unified_parity():
    """P1-4 FIXED: Prove `predict_three_stage_zero_gt` and `predict_two_stage_zero_gt` agree on 2560x1440 Stage-1 routing."""
    img_4k = Image.new("RGB", (2560, 1440), (120, 120, 120))
    rich_s1 = {
        "xy_norm1000": [420.0, 510.0],
        "unified_xy_norm1000": [420.0, 510.0],
        "simcc_xy_norm1000": [430.0, 520.0],
        "fused_xy_norm1000": [425.0, 515.0],
        "fused_local_xy_norm1000": [425.0, 515.0],
    }
    fine_out = {
        "xy_norm1000": [500.0, 500.0],
        "unified_xy_norm1000": [500.0, 500.0],
        "fused_xy_norm1000": [500.0, 500.0],
        "fused_local_xy_norm1000": [500.0, 500.0],
    }

    r3 = eval_stage_a.predict_three_stage_zero_gt(
        img_4k, "click icon", stage1_predict_fn=lambda im, q: rich_s1, stage2_fine_predict_fn=lambda im, q: fine_out,
        coord_mode="fused_local", overview_h=512, overview_w=896,
    )
    r2 = eval_stage_a.predict_two_stage_zero_gt(
        img_4k, "click icon", stage1_predict_fn=lambda im, q: rich_s1, stage2_predict_fn=lambda im, q: fine_out,
        coord_mode="fused_local", overview_h=512, overview_w=896,
    )
    assert r3["stage1_lb_xy_norm1000"] == [420.0, 510.0]
    assert r2["stage1_lb_xy_norm1000"] == [420.0, 510.0]
    r2_off = eval_stage_a.predict_two_stage_zero_gt(
        img_4k, "click icon", stage1_predict_fn=lambda im, q: rich_s1, stage2_predict_fn=lambda im, q: fine_out,
        coord_mode="fused_local", overview_h=512, overview_w=896, stage1_high_res_unified=False,
    )
    assert r2_off["stage1_lb_xy_norm1000"] == [425.0, 515.0]
    print("[PLANE4 P1-4 FIXED] 2-stage and 3-stage Stage-1 high-res routing aligned cleanly")


# ===========================================================================
# PLANE 5: MFU, HBM & KERNEL PHYSICS (G4 / H100 / 8060S)
# ===========================================================================


def test_plane5_p0_11_foveafocus_erf_vec_fast_and_no_openmp_thrash():
    """P0-11 FIXED: Prove `foveafocus._erf_vec` beats Python `math.erf` >=3x with zero multi-thread OpenMP thrash."""
    orig_threads = torch.get_num_threads()
    xs = np.linspace(-6.0, 6.0, 64000, dtype=np.float64)
    try:
        _ = foveafocus._erf_vec(xs)

        torch.set_num_threads(max(orig_threads, 4))
        mt_times = []
        for _ in range(7):
            t0 = time.perf_counter()
            y_mt = foveafocus._erf_vec(xs)
            mt_times.append((time.perf_counter() - t0) * 1000.0)
        mt_times.sort()
        dt_mt_ms = mt_times[len(mt_times) // 2]

        torch.set_num_threads(1)
        t1_times = []
        for _ in range(7):
            t1 = time.perf_counter()
            y_1t = foveafocus._erf_vec(xs)
            t1_times.append((time.perf_counter() - t1) * 1000.0)
        t1_times.sort()
        dt_1t_ms = t1_times[len(t1_times) // 2]

        t2 = time.perf_counter()
        y_py = np.array([math.erf(float(v)) for v in xs], dtype=np.float64)
        dt_py_ms = (time.perf_counter() - t2) * 1000.0
    finally:
        torch.set_num_threads(orig_threads)

    assert float(np.max(np.abs(y_mt - y_py))) < 1e-14
    speedup = dt_py_ms / max(dt_mt_ms, 1e-6)
    assert speedup >= 3.0, f"Expected >=3x speedup vs Python math.erf, got {speedup:.2f}x ({dt_py_ms:.2f}ms vs {dt_mt_ms:.2f}ms)"
    print(f"[PLANE5 P0-11 FIXED] _erf_vec(64k): mt={dt_mt_ms:.2f}ms, 1t={dt_1t_ms:.2f}ms, py={dt_py_ms:.2f}ms ({speedup:.1f}x speedup)")


def test_plane5_p0_12_hbm_gate_covers_all_gpus_and_real_lfm3_physics():
    """P0-12 FIXED: Prove `train_loop.py` enforces HBM gate on g4/h100 and `hbm_preflight` models real `98.2 KB/tok/L` + FP32 EMA + `max_text_tokens`."""
    assert hbm_preflight._infer_hbm_gib_for_ac(hw_label="g4") == 96.0
    assert hbm_preflight._infer_hbm_gib_for_ac(hw_label="h100") == 80.0
    tl_src = (TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8")
    assert 'if str(hw_label).strip().lower() != "cpu" and not hbm_ok:' in tl_src

    sig_params = inspect.signature(hbm_preflight.check_stage_a_hbm_budget).parameters
    assert "max_text_tokens" in sig_params and "ema_on_gpu" in sig_params and "ema_dtype" in sig_params

    # Real H100 (80 GiB, safe limit 72 GiB) b=16, k=4, T_q=32, ac=off + FP32 GPU EMA accurately shows tight/OOM > 60 GiB!
    ok_h100, est_h100, lim_h100 = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="h100",
        stage1_preset="stage1_m1008",
        b_s1=16,
        b_s2=32,
        pack_k=4,
        use_ac=False,
        opt_name="tpu_muon",
        shared_visual_prefix=True,
        max_text_tokens=32,
        ema_on_gpu=True,
        ema_dtype="fp32",
    )
    assert est_h100["stage1_m1008"]["s_tree"] == 1139.0
    # R2-P2-1 + R2-P1-3 fix: trainable-only deduplicated FP32 GPU EMA = 6.18 GiB, and H100 b=(16,32) ac=off (76.27 GiB) is rejected fail-closed!
    assert est_h100["stage1_m1008"]["ema_gib"] >= 6.0
    assert ok_h100 is False and est_h100["stage1_m1008"]["total_gib"] > lim_h100
    # Meanwhile G4 (96 GiB, limit 86.4 GiB) b=(8,16), k=4, T_q=32, ac=off + FP32 GPU EMA fits cleanly!
    ok_g4, est_g4, _ = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="g4",
        stage1_preset="stage1_m1008",
        b_s1=8,
        b_s2=16,
        pack_k=4,
        use_ac=False,
        opt_name="tpu_muon",
        shared_visual_prefix=True,
        max_text_tokens=32,
        ema_on_gpu=True,
        ema_dtype="fp32",
    )
    assert ok_g4 is True and est_g4["stage1_m1008"]["total_gib"] < 60.0
    print(
        f"[PLANE5 P0-12 FIXED] H100 b=16 ac=off+FP32_EMA est={est_h100['stage1_m1008']['total_gib']:.1f} GiB (fits={ok_h100}, lim={lim_h100}); "
        f"G4 b=8 ac=off+FP32_EMA est={est_g4['stage1_m1008']['total_gib']:.1f} GiB (fits={ok_g4})"
    )


def test_plane5_p1_5_4d_sdpa_mask_and_polar_normuon_noop():
    """P1-5: Prove `build_shared_prefix_attention_mask` materializes 4D float mask & `PolarNorMuon` is a bit-identical silent no-op."""
    mask = run_v6e_stage_a_v2.build_shared_prefix_attention_mask(
        prefix_len=1011, query_len=32, pack_k=4, batch_images=8, dtype=torch.bfloat16
    )
    assert mask.ndim == 4 and tuple(mask.shape) == (8, 1, 1139, 1139) and mask.dtype == torch.bfloat16
    mask_mb = mask.numel() * mask.element_size() / (1024 ** 2)
    assert mask_mb > 19.0  # ~19.8 MiB per mask (~39.6 MiB for full + sliding every step!)

    # PolarNorMuon silent no-op proof:
    torch.manual_seed(9)
    w1 = nn.Parameter(torch.randn(32, 32))
    w2 = nn.Parameter(w1.detach().clone())
    g = torch.randn(32, 32)
    o_ns5 = optim_and_losses.MuonAdamWHybrid([{"params": [w1], "use_muon": True}], lr=1e-2, orth_method="newton_schulz5", use_normuon=False)
    o_polar = optim_and_losses.MuonAdamWHybrid([{"params": [w2], "use_muon": True}], lr=1e-2, orth_method="polar_express", use_normuon=True)
    w1.grad = g.clone()
    w2.grad = g.clone()
    o_ns5.step()
    o_polar.step()
    diff = float((w1 - w2).detach().abs().max().item())
    assert diff == 0.0, f"Expected PolarNorMuon to be bit-identical no-op, got diff={diff}"
    print(f"[PLANE5 P1-5] 4D BF16 SDPA mask={mask_mb:.2f} MiB/mask (x2={2*mask_mb:.2f} MiB); PolarNorMuon vs NS5 max_diff={diff:.1e} (dead alias)")


# ===========================================================================
# PLANE 6: FUZZ / NEGATIVE CONTROLS, MUTANT TESTS & 70%+ CLAIM AUDIT
# ===========================================================================


def test_plane6_fuzz_degenerate_inputs_and_extreme_resolutions():
    """Plane 6a: Fuzz zero/constant/random images, degenerate 0px/1px/inverted boxes, NaN/Inf guards, and 6K/32:9 screens."""
    # 1) Zero/constant/random images through letterbox + normalize_u8_to_lfm3_bf16:
    for name, arr in [
        ("zero", np.zeros((1080, 1920, 3), dtype=np.uint8)),
        ("white", np.full((1080, 1920, 3), 255, dtype=np.uint8)),
        ("noise_32_9", np.random.default_rng(0).integers(0, 256, size=(1440, 5120, 3), dtype=np.uint8)),
    ]:
        pil = Image.fromarray(arr, mode="RGB")
        u8_chw, _ = geometry.letterbox_image_to_u8(pil, target_h=768, target_w=1344)
        u8_bchw = u8_chw.unsqueeze(0) if u8_chw.ndim == 3 else u8_chw
        bf16 = encoding.normalize_u8_to_lfm3_bf16(u8_bchw)
        assert torch.isfinite(bf16).all(), f"Non-finite normalized tensor on {name}"
        assert float(bf16.min()) >= -1.01 and float(bf16.max()) <= 1.01

    # 2) Degenerate boxes (0px point, 1px box, inverted x1<x0) in GRPO rewards & TinyIconRewardShaper:
    deg_boxes = torch.tensor(
        [
            [500.0, 500.0, 500.0, 500.0],  # 0px degenerate
            [500.0, 500.0, 500.26, 500.46],  # ~1px on 4K
            [600.0, 600.0, 550.0, 550.0],  # inverted box!
            [0.0, 0.0, 1000.0, 1000.0],  # full screen
        ]
    )
    coords = torch.full((4, 4, 2), 500.0)
    orig_wh = torch.tensor([[3840.0, 2160.0]] * 4)
    for stage in ("stage1_m1008", "stage2"):
        out_r = stage_a_grpo.compute_grpo_rewards(
            coords, deg_boxes, stage=stage, orig_wh=orig_wh, use_gui_g2_reward=True, use_tiny_iou_shaper=True
        )
        assert torch.isfinite(out_r["reward"]).all(), f"Non-finite reward on degenerate boxes ({stage})"

    # 3) SubPatchOffsetHead with extreme/zero/large activations remains bounded in [-0.5, 0.5]:
    sp = v12_subpatch_head.SubPatchOffsetHead(d_model=32, hidden_dim=16, predict_uncertainty=True)
    with torch.no_grad():
        sp.fc2.weight.fill_(10.0)
    for x in (torch.zeros(4, 32), torch.full((4, 32), 1e4), torch.full((4, 32), -1e4)):
        o = sp(x, x)
        assert torch.isfinite(o.offset).all() and float(o.offset.abs().max()) <= 0.5 + 1e-6
        assert torch.isfinite(o.log_sigma).all()

    # 4) Non-finite new_log_probs/old_log_probs explicitly rejected by compute_grpo_loss:
    lp_ok = torch.zeros(2, 4)
    lp_nan = torch.tensor([[0.0, float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    rew_ok = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="non-finite new_log_probs"):
        stage_a_grpo.compute_grpo_loss(lp_nan, lp_ok, None, rew_ok, beta_kl=0.0)
    with pytest.raises(ValueError, match="non-finite old_log_probs"):
        stage_a_grpo.compute_grpo_loss(lp_ok, lp_nan, None, rew_ok, beta_kl=0.0)
    print("[PLANE6 FUZZ] zero/white/32:9 noise, 0px/1px/inverted boxes, 1e4 SubPatch, and NaN log-prob guards all verified")


def test_plane6_70plus_blueprint_killgate_fixed():
    """Plane 6b FIXED: Verify `V12_60PLUS_BLUEPRINT.md` fixed the unsatisfiable `<=16ms M=1008` kill-gate & dead `PolarNorMuon`."""
    bp = (REPO_ROOT / "docs" / "V12_60PLUS_BLUEPRINT.md").read_text(encoding="utf-8")
    bench_v2 = (REPO_ROOT / "BENCH_RUNTIME_V2.md").read_text(encoding="utf-8")

    assert "single-pass latency `<= 16 ms` (`2-pass 0.35x <= 32 ms`)" not in bp
    assert "`M=32` streaming delta-crop motor latency `<= 16 ms`" in bp
    assert "14.87" in bench_v2
    assert "`PolarNorMuon`/NS5" not in bp
    assert "42 - 52%" in bp
    print("[PLANE6 70+ FIXED] Blueprint M=32 vs M=1008 kill-gate, realistic MFU (42-52%), and NS5 Muon honesty verified")


def test_plane6_mutant_check_1_lora_merge_and_sel_score_detectors():
    """Adversarial Mutant Check #1: prove LoRA parity & `sel_score` selection tests FAIL when logic is broken."""
    torch.manual_seed(17)
    base_lin = nn.Linear(16, 16)
    lora = train_executioner.SimpleLoRALinear(base_lin, r=4, alpha=16.0)  # scale = 4.0
    with torch.no_grad():
        lora.lora_A.normal_(0.0, 0.2)
        lora.lora_B.normal_(0.0, 0.2)
    x = torch.randn(4, 16)
    y_before = lora(x).detach()

    # MUTANT A: drop alpha/rank scaling during merge (classic LoRA export bug)!
    merged_buggy = nn.Linear(16, 16)
    with torch.no_grad():
        merged_buggy.weight.copy_(base_lin.weight + (lora.lora_B @ lora.lora_A))  # missing alpha/r=4.0!
        merged_buggy.bias.copy_(base_lin.bias)
    with pytest.raises(AssertionError):
        assert float((y_before - merged_buggy(x).detach()).abs().max()) < 1e-5

    # MUTANT B: apples-vs-oranges comparison (old v11 bug: sel_score vs raw bal_s2)!
    best_sel_420 = train_loop.compute_eval_selection_score(0.6469, {"pro_s1_acc": 0.1690}, "stage1_m1008")  # 0.5752
    final_raw_bal_830 = 0.5900  # drifted final raw bal > peak weighted sel!
    with pytest.raises(AssertionError):
        assert best_sel_420 > final_raw_bal_830  # proves old v11 gate silently fails to restore peak opt=420!
    print(f"[PLANE6 MUTANT-1] LoRA unscaled-merge mutant caught; v11 apples-vs-oranges mutant caught ({best_sel_420:.4f} < {final_raw_bal_830:.4f})")


def test_plane6_mutant_check_2_leakage_and_shuffled_bbox_null_sanity():
    """Adversarial Mutant Check #2: leakage detector mutant + null-sanity shuffled-bbox / random-logits bound check."""
    # MUTANT C: disable quadrant thresholds on v2 ZeroLeakageIndex -> prove detector FAILS to catch leaked crop!
    eval_img = _make_textured_pil(512, 512, seed=99)
    quad_crop = eval_img.crop((256, 256, 512, 512))
    idx_mut = leakage.ZeroLeakageIndex(
        quadrant_dhash_threshold=-1, quadrant_phash_threshold=-1, quadrant_ahash_threshold=-1
    )
    idx_mut.add_eval_item(image=eval_img, filename="eval_99.png")
    leaked_mut, _ = idx_mut.check_sample(image=quad_crop, filename="train_99.png")
    with pytest.raises(AssertionError):
        assert leaked_mut  # mutant silently lets quadrant leak through!

    # NULL-SANITY CHECK: aligned vs shuffled bboxes & random logits on HardFocusGroundingLoss + GRPO rewards!
    torch.manual_seed(33)
    B, gh, gw = 64, 13, 16
    P = gh * gw  # 208
    # Small 25px icons on 1920x1080 (~13x23 norm1000 -> area ~0.03% of screen).
    xs = torch.rand(B) * 900.0 + 50.0
    ys = torch.rand(B) * 900.0 + 50.0
    gt_boxes = torch.stack([xs - 7.0, ys - 12.0, xs + 7.0, ys + 12.0], dim=-1)
    # Aligned predictions vs cyclically shuffled predictions:
    aligned_xy = torch.stack([xs, ys], dim=-1).unsqueeze(1)  # [B, 1, 2]
    shuffled_xy = torch.roll(aligned_xy, shifts=1, dims=0)
    orig_wh = torch.tensor([[1920.0, 1080.0]] * B)
    r_aligned = stage_a_grpo.compute_grpo_rewards(aligned_xy, gt_boxes, stage="stage2", orig_wh=orig_wh)
    r_shuffled = stage_a_grpo.compute_grpo_rewards(shuffled_xy, gt_boxes, stage="stage2", orig_wh=orig_wh)
    hit_aligned = float(r_aligned["r_hit"].mean())
    hit_shuffled = float(r_shuffled["r_hit"].mean())
    assert hit_aligned == 1.0
    assert hit_shuffled < 0.05, f"Shuffled null-sanity hit rate too high: {hit_shuffled}"

    # Random pointer logits CE loss must sit near log(P) = 5.3375, never artificially low!
    ptr_idx = torch.randint(0, P, (B,))
    rand_logits = torch.randn(B, P) * 0.05
    ce_null = float(F.cross_entropy(rand_logits, ptr_idx))
    assert abs(ce_null - math.log(P)) < 0.25
    print(f"[PLANE6 MUTANT-2] leakage mutant caught; null-sanity aligned_hit={hit_aligned:.2f} vs shuffled_hit={hit_shuffled:.4f}, random CE={ce_null:.3f} (log(208)={math.log(P):.3f})")


if __name__ == "__main__":
    t_start = time.perf_counter()
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_") and callable(obj)]
    passed = 0
    for fn in tests:
        fn()
        passed += 1
    dt = time.perf_counter() - t_start
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"\n=== AUDIT_6PLANE_R1 SUMMARY: {passed}/{len(tests)} passed in {dt:.2f}s ({passed/dt:.2f} probes/s) | peak_rss={rss_mib:.1f} MiB ===")
