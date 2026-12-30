"""Comprehensive CPU-only unit tests for modular Executioner Stage A v12 components.

Covers:
  - training/v12/data_filter.py (UIA/AT-SPI hygiene, bbox sanity, teacher filter,
    clean-rate audit, capped max_pack_weight_ratio <= 3.0 balanced sampling mix)
  - training/v12/complexity_synth.py (POINTS-GUI-G multi-window desktop synthesis,
    bit-exact affine bbox transforms, pixel-level alignment, exact occlusion drops)
  - training/v12/subpatch_head.py (v12_14 gated SubPatchOffsetHead: zero-init parity,
    zero-grad on missed patches, soft->hard annealing, exact synthetic convergence,
    local 3x3 decode, head_adam parameter routing)
  - training/v12/aepo_reward.py (v12_17 tiny-icon shaper, GUI-G2 Gaussian point +
    Bhattacharyya coverage, F6/F7 blended stage1+stage2 reward, InfiGUI-G1 AEPO
    multi-answer efficiency, difficulty filtering 0 < pass_rate < 1, v12_18 AEPO
    advantage norm + asymmetric clip + DynamicKLController)
  - training/v12/top2_zoom.py (entropy-gated Q4/Q5 Top-2 peak crop verification,
    FHD 1-pass & Q1-Q3 1-crop speed, ultrawide 16:9 crop, winner selection,
    GroundCascade agreement gate, trigger rates)
  - training/v12/v12_config.py (presets + fail-closed regression invariants)
  - Clean import compatibility (both ``v12`` and ``training.v12`` + ``stage_a``)

Run CPU-only:
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
      training/.venv/bin/python -m pytest training/tests/test_v12_modules.py -v
"""

from __future__ import annotations

import math
import pathlib
import random
import sys

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

_TRAINING_DIR = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _TRAINING_DIR.parent
for _p in (str(_TRAINING_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage_a.data_types as stage_a_dt  # noqa: E402
import training.v12 as pkg_v12  # noqa: E402
import v12  # noqa: E402
from v12 import (  # noqa: E402
    AEPOConfig,
    ComplexitySynthConfig,
    CropVerificationCandidate,
    DataFilterConfig,
    DesktopWindow,
    DynamicKLController,
    MultiWindowComplexitySynthesizer,
    PointerWithSubPatchOffset,
    SelectiveTop2ZoomRouter,
    SubPatchGateSchedule,
    SubPatchOffsetHead,
    TeacherFilterSignal,
    TinyIconRewardShaper,
    TinyRewardConfig,
    Top2ZoomConfig,
    V12SamplingMixConfig,
    WindowAnnotation,
    aepo_grpo_loss,
    aepo_multi_answer_efficiency_reward,
    aepo_normalize_advantages,
    asymmetric_clip_surrogate,
    canvas_px_to_window_px,
    compute_normalized_entropy,
    compute_unoccluded_fraction,
    compute_v12_blended_reward,
    compute_v12_sampling_weights,
    compute_zoom_crop_box,
    decode_local_3x3_subpatch,
    difficulty_filter_mask,
    extract_nms_peaks,
    filter_grounding_samples,
    filter_rollout_groups_by_difficulty,
    gated_gaussian_nll_loss,
    gated_smooth_l1_loss,
    gui_g2_bhattacharyya_coverage_reward,
    gui_g2_combined_reward,
    gui_g2_gaussian_point_reward,
    is_programmatic_or_ambiguous_caption,
    is_v12_head_adam_param,
    k3_kl,
    make_hit_gate,
    offset_to_point,
    point_to_offset,
    sample_balanced_v12_indices,
    summarize_trigger_rates,
    v12_grpo_preset,
    v12_inference_preset,
    v12_pipeline_preset,
    v12_sft_preset,
    validate_v12_config,
    window_px_to_canvas_px,
)


# ===========================================================================
# 1. Clean import compatibility
# ===========================================================================


def test_clean_import_compatibility() -> None:
    """Both ``import v12`` and ``import training.v12`` expose identical public API."""
    assert set(v12.__all__) == set(pkg_v12.__all__)
    assert len(v12.__all__) >= 50
    # Verify NormalizedGroundingSample interop without touching stage_a
    sample = stage_a_dt.NormalizedGroundingSample(
        instruction="Click Export STL button",
        bbox_norm1000=[100.0, 200.0, 140.0, 240.0],
        point_norm1000=[120.0, 220.0],
        orig_size=[2560, 1440],
        source_name="pro_ui_synth_track_c",
        platform="linux",
    )
    kept, report = filter_grounding_samples([sample])
    assert len(kept) == 1
    assert report.clean_rate == 1.0


# ===========================================================================
# 2. Data filtering, teacher verification, audit & balanced mix
# ===========================================================================


def test_programmatic_and_ambiguous_caption_hygiene() -> None:
    bad_captions = [
        "",
        "   ",
        "none",
        "Unknown",
        "a",
        "SplitContainer1",
        "btn_04",
        "QWidget_12",
        "panelMain",
        "ctl00_MainHeader",
        "button 7",
        "550e8400-e29b-41d4-a716-446655440000",
        "0xdeadbeef",
        "//div/button[1]",
        "C:\\Windows\\System32\\cmd.exe",
        "---",
    ]
    for cap in bad_captions:
        is_bad, reason = is_programmatic_or_ambiguous_caption(cap)
        assert is_bad, f"expected bad caption for {cap!r}"
        assert reason != ""

    good_captions = [
        "Save",
        "Ctrl+S",
        "+",
        "-",
        "?",
        "Close active tab",
        "Toggle snap to grid",
        "Layer Opacity Slider",
        "3D Viewport Shading",
    ]
    for cap in good_captions:
        is_bad, reason = is_programmatic_or_ambiguous_caption(cap)
        assert not is_bad, f"false positive drop for {cap!r}: {reason}"


def test_data_filter_pipeline_audit_and_teacher_consistency() -> None:
    # Build synthetic image with a high-contrast icon at [100..140, 100..140] px
    # and a flat blank region at [500..540, 500..540] px on a 1000x1000 screen.
    img = Image.new("RGB", (1000, 1000), (30, 30, 30))
    draw = ImageDraw.Draw(img)
    draw.rectangle([105, 105, 135, 135], fill=(240, 240, 240), outline=(10, 220, 10), width=3)
    draw.line([105, 105, 135, 135], fill=(20, 20, 220), width=3)

    samples = [
        # 0: clean icon on gui360 (teacher agrees -> KEEP)
        {
            "instruction": "Toggle wireframe view",
            "bbox_norm1000": [100.0, 100.0, 140.0, 140.0],
            "orig_size": [1000, 1000],
            "source_name": "gui360",
            "filename": "shot_a.png",
            "image": img,
        },
        # 1: noisy UIA box on blank region where teacher disagrees >200px & p=0.001 -> DROP
        {
            "instruction": "Open settings",
            "bbox_norm1000": [500.0, 500.0, 540.0, 540.0],
            "orig_size": [1000, 1000],
            "source_name": "gui360",
            "filename": "shot_a.png",
            "image": img,
        },
        # 2: hard valid icon where teacher misses >200px, BUT visual edge variance rescues it -> KEEP
        {
            "instruction": "Enable bevel modifier",
            "bbox_norm1000": [100.0, 100.0, 140.0, 140.0],
            "orig_size": [1000, 1000],
            "source_name": "osatlas_windows",
            "filename": "shot_b.png",
            "image": img,
        },
        # 3: degenerate inverted bbox -> DROP
        {
            "instruction": "Export file",
            "bbox_norm1000": [200.0, 100.0, 150.0, 140.0],
            "orig_size": [1920, 1080],
            "source_name": "osatlas_macos",
            "filename": "shot_c.png",
        },
        # 4: clipped >25% offscreen -> DROP
        {
            "instruction": "Zoom in",
            "bbox_norm1000": [-40.0, 100.0, 20.0, 140.0],
            "orig_size": [1920, 1080],
            "source_name": "osatlas_macos",
            "filename": "shot_c.png",
        },
        # 5: trivial oversized Pro-UI box (>15% screen area) -> DROP
        {
            "instruction": "Main canvas panel",
            "bbox_norm1000": [100.0, 100.0, 700.0, 700.0],
            "orig_size": [2560, 1440],
            "source_name": "pro_ui_synth_track_c",
            "filename": "shot_d.png",
        },
        # 6: programmatic UIA caption -> DROP
        {
            "instruction": "SplitContainer1",
            "bbox_norm1000": [200.0, 200.0, 250.0, 250.0],
            "orig_size": [1920, 1080],
            "source_name": "gui360",
            "filename": "shot_e.png",
        },
        # 7 & 8: conflicting captions at identical coords on same screenshot -> DROP BOTH
        {
            "instruction": "Copy selection",
            "bbox_norm1000": [300.0, 300.0, 340.0, 340.0],
            "orig_size": [1920, 1080],
            "source_name": "aria_ui_desktop",
            "filename": "shot_dup.png",
        },
        {
            "instruction": "Delete layer",
            "bbox_norm1000": [301.0, 299.0, 341.0, 339.0],
            "orig_size": [1920, 1080],
            "source_name": "aria_ui_desktop",
            "filename": "shot_dup.png",
        },
        # 9: blocked eval leakage tag -> DROP
        {
            "instruction": "Click menu",
            "bbox_norm1000": [100.0, 100.0, 150.0, 140.0],
            "orig_size": [1920, 1080],
            "source_name": "waveui",
            "raw_source_tag": "screenspot_pro_cad",
            "filename": "leak.png",
        },
    ]

    teacher_signals = {
        0: TeacherFilterSignal(top_k_points_px=((125.0, 118.0),), in_box_prob=0.65),
        1: TeacherFilterSignal(top_k_points_px=((50.0, 50.0), (80.0, 90.0)), in_box_prob=0.001),
        2: TeacherFilterSignal(top_k_points_px=((900.0, 900.0),), in_box_prob=0.002),
    }

    kept, report = filter_grounding_samples(samples, DataFilterConfig(), teacher_signals=teacher_signals)
    assert len(kept) == 2
    assert {s["instruction"] for s in kept} == {"Toggle wireframe view", "Enable bevel modifier"}
    assert report.total_in == 10
    assert report.total_kept == 2
    assert report.total_dropped == 8
    assert abs(report.clean_rate - 0.2) < 1e-9
    assert report.drop_reasons["teacher_inconsistent_uia"] == 1
    assert report.drop_reasons["bbox_degenerate"] == 1
    assert report.drop_reasons["bbox_clipped"] == 1
    assert report.drop_reasons["bbox_too_large"] == 1
    assert report.drop_reasons["caption_programmatic_indexed"] == 1
    assert report.drop_reasons["duplicate_coord_conflicting_caption"] == 2
    assert report.drop_reasons["blocked_source_tag"] == 1
    assert report.per_source["gui360"]["kept"] == 1
    assert report.per_source["gui360"]["total_in"] == 3


def test_v12_sampling_weights_cap_and_macos_upsampling() -> None:
    """Verify max_pack_weight_ratio <= 3.0 even under extreme raw source skew (v11 Bug #2 fix)."""
    samples: list[dict[str, object]] = []
    # Extreme skew like v11: 200 raw gui360 + 200 windows vs only 5 macOS + 5 linux + 20 synth + 20 aguvis
    for _ in range(200):
        samples.append({"source_name": "gui360", "platform": "windows", "is_point_only": False})
    for _ in range(200):
        samples.append({"source_name": "osatlas_windows", "platform": "windows", "is_point_only": False})
    for _ in range(5):
        samples.append({"source_name": "osatlas_macos", "platform": "macos", "is_point_only": False})
    for _ in range(5):
        samples.append({"source_name": "osatlas_linux", "platform": "linux", "is_point_only": False})
    for _ in range(20):
        samples.append({"source_name": "pro_ui_synth_track_c", "platform": "linux", "is_point_only": False})
    for _ in range(20):
        samples.append({"source_name": "aguvis_desktop", "platform": "windows", "is_point_only": True})

    cfg = V12SamplingMixConfig(max_pack_weight_ratio=3.0, macos_upsample_mult=2.0)
    probs, info = compute_v12_sampling_weights(samples, cfg=cfg)
    assert probs.shape == (len(samples),)
    assert abs(float(probs.sum()) - 1.0) < 1e-9
    assert info["weight_ratio"] <= 3.0 + 1e-6

    # macOS individual sample weight must strictly exceed Linux and raw gui360 weights
    w_gui360 = probs[0]
    w_macos = probs[400]
    w_linux = probs[405]
    assert w_macos > w_linux
    assert w_macos > w_gui360

    # GRPO mode must exclude point-only aguvis/uground completely
    grpo_cfg = V12SamplingMixConfig(max_pack_weight_ratio=3.0, grpo_exclude_point_only=True)
    probs_g, info_g = compute_v12_sampling_weights(samples, cfg=grpo_cfg)
    assert info_g["excluded_count"] == 20
    assert np.all(probs_g[-20:] == 0.0)
    assert info_g["weight_ratio"] <= 3.0 + 1e-6

    # Balanced index sampler draws valid indices deterministically
    idx1, _ = sample_balanced_v12_indices(samples, 64, cfg=grpo_cfg, seed=123)
    idx2, _ = sample_balanced_v12_indices(samples, 64, cfg=grpo_cfg, seed=123)
    assert idx1 == idx2
    assert all(i < len(samples) - 20 for i in idx1)

    with pytest.raises(ValueError, match="max_pack_weight_ratio"):
        V12SamplingMixConfig(max_pack_weight_ratio=4.5)


# ===========================================================================
# 3. POINTS-GUI-G multi-window desktop complexity synthesizer
# ===========================================================================


def _make_colored_marker_window(
    width: int,
    height: int,
    markers: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int]]],
    bg: tuple[int, int, int] = (40, 44, 52),
    platform: str = "windows",
) -> DesktopWindow:
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    anns: list[WindowAnnotation] = []
    for label, (x0, y0, x1, y1), rgb in markers:
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=rgb)
        anns.append(
            WindowAnnotation(
                instruction=label,
                bbox_px=(float(x0), float(y0), float(x1), float(y1)),
                ui_type="icon",
                platform=platform,
            )
        )
    return DesktopWindow(image=img, annotations=anns, platform=platform)


def test_complexity_synth_bit_exact_bbox_and_pixel_alignment() -> None:
    """Verify bit-exact affine bbox transform + exact pixel alignment on 4K composite."""
    primary_markers = [
        # Trivial huge box (> 15% of 1000x800 = 120,000 px^2) drawn first as viewport backdrop -> must be dropped!
        ("Huge Viewport", (50, 50, 650, 550), (80, 80, 120)),
        ("Extrude Boss", (120, 80, 160, 120), (255, 0, 0)),
        ("Fillet Edge", (600, 400, 648, 448), (0, 255, 0)),
    ]
    primary = _make_colored_marker_window(1000, 800, primary_markers, bg=(30, 30, 30))
    dist1 = _make_colored_marker_window(
        900, 700, [("Render Preview", (100, 100, 140, 140), (0, 0, 255))], bg=(50, 50, 60)
    )
    dist2 = _make_colored_marker_window(
        800, 600, [("Toggle Timeline", (200, 200, 240, 240), (255, 255, 0))], bg=(60, 40, 40)
    )

    synth = MultiWindowComplexitySynthesizer(
        ComplexitySynthConfig(
            max_trivial_area_frac=0.15,
            min_distractors=2,
            max_distractors=2,
            scale_range=(0.75, 0.90),
            add_os_chrome=True,
            seed=7,
        )
    )
    res = synth.composite(
        primary,
        [dist1, dist2],
        canvas_wh=(3840, 2160),
        platform="macos",
        rng=random.Random(7),
        primary_on_top=True,
    )
    assert (res.canvas_w, res.canvas_h) == (3840, 2160)
    assert res.image.size == (3840, 2160)
    assert len(res.placements) == 3
    assert res.dropped_trivial_count >= 1
    assert all(a["instruction"] != "Huge Viewport" for a in res.annotations)

    # Verify exact affine roundtrip AND exact pixel color at transformed GT center on canvas!
    pl_by_idx = {p.window_idx: p for p in res.placements}
    color_lookup = {"Extrude Boss": (255, 0, 0), "Fillet Edge": (0, 255, 0)}
    primary_anns = [a for a in res.annotations if a["is_primary_window"]]
    assert len(primary_anns) == 2

    arr = np.asarray(res.image)
    for ann in primary_anns:
        pl = pl_by_idx[ann["window_idx"]]
        sx0, sy0, sx1, sy1 = ann["src_bbox_px"]
        cx0, cy0, cx1, cy1 = ann["bbox_px"]
        # Bit-exact forward formula check
        ex0, ey0 = window_px_to_canvas_px(sx0, sy0, pl)
        ex1, ey1 = window_px_to_canvas_px(sx1, sy1, pl)
        assert abs(cx0 - ex0) < 1e-12
        assert abs(cy0 - ey0) < 1e-12
        assert abs(cx1 - ex1) < 1e-12
        assert abs(cy1 - ey1) < 1e-12
        # Bit-exact inverse roundtrip check
        rx0, ry0 = canvas_px_to_window_px(cx0, cy0, pl)
        rx1, ry1 = canvas_px_to_window_px(cx1, cy1, pl)
        assert abs(rx0 - sx0) < 1e-9 and abs(ry0 - sy0) < 1e-9
        assert abs(rx1 - sx1) < 1e-9 and abs(ry1 - sy1) < 1e-9
        # Norm1000 consistency
        bn = ann["bbox_norm1000"]
        assert abs(bn[0] - (cx0 / 3840.0) * 1000.0) < 1e-9
        assert abs(bn[3] - (cy1 / 2160.0) * 1000.0) < 1e-9
        # Pixel center on composited image must match marker RGB!
        mx = int(round(0.5 * (cx0 + cx1)))
        my = int(round(0.5 * (cy0 + cy1)))
        expected_rgb = np.array(color_lookup[ann["instruction"]], dtype=np.int32)
        actual_rgb = arr[my, mx].astype(np.int32)
        assert np.max(np.abs(actual_rgb - expected_rgb)) <= 5

    # Normalized samples flow cleanly through data_filter with 100% clean rate
    norm_rows = res.to_normalized_samples()
    kept, report = filter_grounding_samples(norm_rows)
    assert len(kept) == len(norm_rows)
    assert report.clean_rate == 1.0


def test_exact_occlusion_geometry_and_drop() -> None:
    """Verify exact 2D rectangle occlusion integration with overlapping occluders."""
    box = (0.0, 0.0, 100.0, 100.0)
    # Two overlapping occluders covering left half [0,50]x[0,100] and top half [0,100]x[0,50]
    # Union area = 5000 + 5000 - 2500 = 7500 -> visible = 2500 / 10000 = 0.25 exact!
    vis, center_vis = compute_unoccluded_fraction(
        box,
        [(0.0, 0.0, 50.0, 100.0), (0.0, 0.0, 100.0, 50.0)],
    )
    assert abs(vis - 0.25) < 1e-12
    assert center_vis is False

    # Disjoint occluder -> 100% visible
    vis2, center_vis2 = compute_unoccluded_fraction(box, [(200.0, 200.0, 300.0, 300.0)])
    assert vis2 == 1.0 and center_vis2 is True

    # Full-canvas distractor on top of primary window must drop 100% of primary annotations
    primary = _make_colored_marker_window(
        1000, 800, [("Hidden Icon", (450, 350, 550, 450), (255, 0, 0))]
    )
    cover = _make_colored_marker_window(
        1000, 800, [("Foreground Icon", (100, 100, 140, 140), (0, 255, 0))]
    )
    synth = MultiWindowComplexitySynthesizer(
        ComplexitySynthConfig(
            scale_range=(1.0, 1.0),
            min_distractors=1,
            max_distractors=1,
            add_os_chrome=False,
            allow_partial_overlap=True,
        )
    )
    res = synth.composite(
        primary,
        [cover],
        canvas_wh=(1000, 800),
        rng=random.Random(1),
        primary_on_top=False,
    )
    assert res.dropped_occluded_count == 1
    assert all(not a["is_primary_window"] for a in res.annotations)


# ===========================================================================
# 4. v12_14 Gated SubPatchOffsetHead
# ===========================================================================


def test_subpatch_head_zero_init_bounds_and_zero_grad_on_misses() -> None:
    torch.manual_seed(0)
    head = SubPatchOffsetHead(d_model=64, hidden_dim=32, predict_uncertainty=True)
    q = torch.randn(6, 64, requires_grad=True)
    v = torch.randn(6, 64, requires_grad=True)
    out = head(q, v)
    # Exact center parity at init
    assert torch.allclose(out.offset, torch.zeros(6, 2), atol=1e-7)
    assert out.log_sigma is not None

    # Bounds check under extreme weights
    with torch.no_grad():
        head.fc2.weight.fill_(10.0)
        head.fc2.bias.fill_(20.0)
    out_hi = head(q, v)
    assert float(out_hi.offset.detach().abs().max()) <= 0.5 + 1e-6

    # Reset and verify STRICT zero gradient on missed patches under hard gate!
    head = SubPatchOffsetHead(d_model=32, hidden_dim=32)
    with torch.no_grad():
        nn_w = torch.randn_like(head.fc2.weight) * 0.1
        head.fc2.weight.copy_(nn_w)
    logits = torch.zeros(4, 16)
    logits[0, 5] = 10.0  # hit (gt=5)
    logits[1, 2] = 10.0  # miss (gt=9)
    logits[2, 7] = 10.0  # hit (gt=7)
    logits[3, 1] = 10.0  # miss (gt=12)
    gt_idx = torch.tensor([5, 9, 7, 12], dtype=torch.long)

    gate_hard = make_hit_gate(logits, gt_idx, mode="hard")
    assert torch.equal(gate_hard, torch.tensor([1.0, 0.0, 1.0, 0.0]))

    q_in = torch.randn(4, 32, requires_grad=True)
    v_in = torch.randn(4, 32, requires_grad=True)
    pred = head(q_in, v_in)
    target = torch.tensor([[0.3, -0.2], [0.4, 0.4], [-0.35, 0.25], [-0.4, -0.4]])
    per_sample, loss = gated_smooth_l1_loss(pred.offset, target, gate_hard, beta=0.1)
    assert float(per_sample[1].detach()) == 0.0 and float(per_sample[3].detach()) == 0.0
    loss.backward()
    # Strictly zero gradient on missed rows 1 and 3!
    assert float(q_in.grad[1].abs().max()) == 0.0
    assert float(q_in.grad[3].abs().max()) == 0.0
    assert float(v_in.grad[1].abs().max()) == 0.0
    assert float(v_in.grad[3].abs().max()) == 0.0
    # Non-zero gradient on hit rows 0 and 2!
    assert float(q_in.grad[0].abs().max()) > 0.0
    assert float(q_in.grad[2].abs().max()) > 0.0

    # All-miss batch must return exact 0.0 and zero gradients (never NaN)
    q_miss = torch.randn(3, 32, requires_grad=True)
    v_miss = torch.randn(3, 32, requires_grad=True)
    pred_m = head(q_miss, v_miss)
    _, loss_m = gated_smooth_l1_loss(pred_m.offset, torch.ones(3, 2) * 0.4, torch.zeros(3))
    assert float(loss_m.detach()) == 0.0 and math.isfinite(float(loss_m.detach()))
    loss_m.backward()
    assert float(q_miss.grad.abs().max()) == 0.0


def test_subpatch_gate_schedule_and_synthetic_convergence() -> None:
    """Verify soft->hard schedule + exact sub-patch convergence on synthetic targets."""
    sched = SubPatchGateSchedule(total_steps=100, soft_frac=0.30, final_mode="hard")
    assert sched.mode_at_step(0) == "soft"
    assert sched.mode_at_step(29) == "soft"
    assert sched.mode_at_step(30) == "hard"
    assert sched.mode_at_step(99) == "hard"

    # Synthetic convergence test: 16 hit samples with exact sub-patch offsets in [-0.45, 0.45]^2
    # + 16 missed samples with corrupted garbage targets (must NOT pollute convergence!).
    torch.manual_seed(42)
    head = SubPatchOffsetHead(d_model=32, hidden_dim=64, predict_uncertainty=True)
    opt = torch.optim.Adam(head.parameters(), lr=2e-2)

    q_hit = torch.randn(16, 32)
    v_hit = torch.randn(16, 32)
    tgt_hit = torch.empty(16, 2).uniform_(-0.42, 0.42)

    # Missed batch has identical features as hits but opposite-sign garbage targets!
    q_all = torch.cat([q_hit, q_hit], dim=0)
    v_all = torch.cat([v_hit, v_hit], dim=0)
    tgt_all = torch.cat([tgt_hit, -tgt_hit], dim=0)
    logits = torch.zeros(32, 8)
    gt_idx = torch.zeros(32, dtype=torch.long)
    logits[:16, 0] = 10.0  # hits
    logits[16:, 1] = 10.0  # misses (argmax=1 != gt=0)

    init_err = float((head(q_hit, v_hit).offset.detach() - tgt_hit).abs().mean())
    for step in range(80):
        opt.zero_grad()
        out = head(q_all, v_all)
        gate, _ = sched.gate_at_step(logits, gt_idx, step=35 + step)  # hard phase
        _, l_l1 = gated_smooth_l1_loss(out.offset, tgt_all, gate, beta=0.1)
        _, l_nll = gated_gaussian_nll_loss(out.offset, tgt_all, out.log_sigma, gate)
        (l_l1 + 0.05 * l_nll).backward()
        opt.step()

    final_err = float((head(q_hit, v_hit).offset.detach() - tgt_hit).abs().mean())
    assert init_err > 0.15
    assert final_err < 0.02, f"expected convergence <0.02, got {final_err:.4f}"


def test_subpatch_coords_combiner_3x3_and_param_routing() -> None:
    # Exact inverse point_to_offset <-> offset_to_point
    grid_h, grid_w = 24, 42
    pts = torch.tensor([[0.123, 0.456], [0.876, 0.234], [0.501, 0.991]])
    gx = (pts[:, 0] * grid_w).long().clamp(0, grid_w - 1)
    gy = (pts[:, 1] * grid_h).long().clamp(0, grid_h - 1)
    pidx = gy * grid_w + gx
    off = point_to_offset(pts, pidx, grid_h, grid_w)
    rec = offset_to_point(pidx, off, grid_h, grid_w)
    assert torch.allclose(pts, rec, atol=1e-6)

    # End-to-end PointerWithSubPatchOffset + local 3x3 decode
    comb = PointerWithSubPatchOffset(d_model=32, pointer_dim=16, hidden_dim=32)
    q = torch.randn(3, 32)
    toks = torch.randn(3, 24 * 42, 32)
    out = comb(q, toks, grid_h=24, grid_w=42)
    assert out["point_norm"].shape == (3, 2)
    assert torch.allclose(out["point_norm"], out["center_point_norm"], atol=1e-6)
    p3x3 = decode_local_3x3_subpatch(out["logits"], 24, 42, offset=out["offset"])
    assert p3x3.shape == (3, 2)
    assert float(p3x3.detach().min()) >= 0.0 and float(p3x3.detach().max()) <= 1.0

    # Parameter routing check (Blueprint P0-4 / F4)
    for name, _ in comb.offset_head.named_parameters():
        assert is_v12_head_adam_param("subpatch_offset_head." + name)
    assert is_v12_head_adam_param("head_step1.iz_gamma_h")
    assert is_v12_head_adam_param("head_step1.iz_alpha_l")
    assert not is_v12_head_adam_param("model.layers.14.self_attn.q_proj.weight")


# ===========================================================================
# 5. v12_17 Tiny-Icon Shaper + GUI-G2 + AEPO/KL + Difficulty Filtering
# ===========================================================================


def test_tiny_shaper_scale_invariance_and_no_zero_collapse() -> None:
    # Exact scale invariance when floors = 0: 20px icon vs 400px button at 2x diagonal miss
    cfg = TinyRewardConfig(inside_tau_min_norm=0.0, gauss_sigma_floor_norm=0.0)
    shaper = TinyIconRewardShaper(cfg)
    small_box = torch.tensor([[500.0, 500.0, 510.0, 510.0]])  # 10x10 norm
    large_box = torch.tensor([[500.0, 500.0, 600.0, 600.0]])  # 100x100 norm (10x scale)
    p_small = torch.tensor([[[525.0, 505.0]]])  # 2*bw right of center
    p_large = torch.tensor([[[750.0, 550.0]]])  # 2*bw right of center
    r_s = shaper.reward(p_small, small_box)["reward"]
    r_l = shaper.reward(p_large, large_box)["reward"]
    assert torch.allclose(r_s, r_l, atol=1e-5)

    # All-miss tiny-icon group: default shaper MUST keep std > 0 (no hard-zero collapse!)
    shaper_def = TinyIconRewardShaper()
    gt_tiny = torch.tensor([[500.0, 500.0, 505.0, 508.0]])  # ~19x17px on 4K
    orig_wh = torch.tensor([[3840.0, 2160.0]])
    preds_all_miss = torch.tensor([[[420.0, 460.0], [450.0, 480.0], [580.0, 520.0], [650.0, 600.0]]])
    out = shaper_def.reward(preds_all_miss, gt_tiny, orig_wh=orig_wh)
    assert bool(out["is_tiny"].item()) is True
    assert float(out["reward"].min()) > 0.0
    assert float(out["reward"].std()) > 1e-3


def test_gui_g2_gaussian_point_and_bhattacharyya_coverage() -> None:
    gt_box = torch.tensor([[200.0, 300.0, 260.0, 340.0]])
    # Exact center -> point reward == 1.0
    center = torch.tensor([[[230.0, 320.0]]])
    r_pt = gui_g2_gaussian_point_reward(center, gt_box, alpha=0.5, min_sigma_norm=15.0)
    assert abs(float(r_pt.item()) - 1.0) < 1e-6

    # Identical box -> Bhattacharyya coverage == 1.0 exact
    bc_same = gui_g2_bhattacharyya_coverage_reward(gt_box.unsqueeze(1), gt_box)
    assert abs(float(bc_same.item()) - 1.0) < 1e-6

    # Shifted / disjoint box -> strictly in (0, 1) and monotone decreasing with distance
    near_box = torch.tensor([[[215.0, 305.0, 275.0, 345.0]]])
    far_box = torch.tensor([[[400.0, 300.0, 460.0, 340.0]]])
    bc_near = float(gui_g2_bhattacharyya_coverage_reward(near_box, gt_box).item())
    bc_far = float(gui_g2_bhattacharyya_coverage_reward(far_box, gt_box).item())
    assert 0.0 < bc_far < bc_near < 1.0

    # Combined GUI-G2 reward
    comb = gui_g2_combined_reward(center, gt_box, pred_box=gt_box.unsqueeze(1))
    assert abs(float(comb["reward"].item()) - 1.0) < 1e-6


def test_v12_blended_reward_stage1_and_stage2_f6_f7() -> None:
    """Verify F6 (stage1+stage2 active) and F7 (is_tiny routing without scale mixing)."""
    gt_boxes = torch.tensor([
        [500.0, 500.0, 505.0, 508.0],  # tiny: 19.2 x 17.3 px on 4K
        [200.0, 200.0, 300.0, 260.0],  # non-tiny: 384 x 129.6 px on 4K
    ])
    orig_wh = torch.tensor([[3840.0, 2160.0], [3840.0, 2160.0]])
    preds = torch.tensor([
        [[502.5, 504.0], [560.0, 560.0], [800.0, 800.0]],
        [[250.0, 230.0], [280.0, 250.0], [700.0, 700.0]],
    ])
    out_s1 = compute_v12_blended_reward(preds, gt_boxes, orig_wh, stage="stage1_m1008")
    out_s2 = compute_v12_blended_reward(preds, gt_boxes, orig_wh, stage="stage2")
    assert out_s1["is_tiny"].tolist() == [True, False]
    # Row 0 (tiny) uses r_tiny; Row 1 (non-tiny) uses r_gui_g2
    assert torch.allclose(out_s2["r_dense"][0], out_s2["r_tiny"][0])
    assert torch.allclose(out_s2["r_dense"][1], out_s2["r_gui_g2"][1])
    # Stage-1 crop-capture bonus lifts in-crop misses (pred 1 at +57.5 norm <= 175 half-crop)
    assert float(out_s1["in_crop_035"][0, 1]) == 1.0
    assert float(out_s1["in_crop_035"][0, 2]) == 0.0
    assert float(out_s1["reward"][0, 1]) > float(out_s1["reward"][0, 2])


def test_aepo_multi_answer_efficiency_and_difficulty_filtering() -> None:
    # InfiGUI-G1 eta = U / C
    cand_hits = torch.tensor([
        [1.0, 0.0, 0.0],  # C=1 -> 1.0
        [0.0, 1.0, 0.0],  # C=2 -> 0.5
        [0.0, 0.0, 1.0],  # C=3 -> 1/3
        [0.0, 0.0, 0.0],  # C=2 -> 0.0
        [0.0, 0.0, 1.0],  # C=2 (3rd slot ignored!) -> 0.0
    ])
    counts = torch.tensor([1, 2, 3, 2, 2])
    eta = aepo_multi_answer_efficiency_reward(cand_hits, valid_counts=counts)
    expected = torch.tensor([1.0, 0.5, 1.0 / 3.0, 0.0, 0.0])
    assert torch.allclose(eta, expected, atol=1e-6)

    # POINTS-GUI-G strict 0 < pass_rate < 1 filter
    hits_bg = torch.tensor([
        [0, 0, 0, 0],  # pass_rate=0.0 -> drop
        [1, 0, 0, 0],  # pass_rate=0.25 -> keep
        [1, 1, 0, 0],  # pass_rate=0.50 -> keep
        [1, 1, 1, 1],  # pass_rate=1.0 -> drop
    ], dtype=torch.float32)
    keep, pr, stats = filter_rollout_groups_by_difficulty(hits_bg)
    assert keep.tolist() == [False, True, True, False]
    assert pr.tolist() == [0.0, 0.25, 0.5, 1.0]
    assert abs(stats["keep_frac"] - 0.5) < 1e-6

    # Blueprint learning band [0.05, 0.85] + near-miss rescue d_box_px <= 350px
    keep_bp = difficulty_filter_mask(
        torch.tensor([0.0, 0.0, 0.5, 0.95]),
        min_pass_rate=0.05,
        max_pass_rate=0.85,
        strict_open_interval=False,
        d_box_px=torch.tensor([120.0, 600.0, 50.0, 10.0]),
        rescue_max_dist_px=350.0,
    )
    assert keep_bp.tolist() == [True, False, True, False]


def test_aepo_advantage_norm_asymmetric_clip_and_dynamic_kl() -> None:
    # Degenerate constant rewards + NaN sanitization + exact zero-mean re-centering
    rewards = torch.tensor([
        [1.0, 1.0, 1.0, 1.0],          # constant -> degenerate -> exact 0
        [1000.0, 1000.0, 1000.0, 1000.0],  # large constant -> degenerate -> exact 0
        [0.0, 0.5, 1.0, 0.2],          # active
        [float("nan"), 1.0, 0.0, 0.5], # NaN sanitized -> active
    ])
    ent = torch.tensor([0.5, 0.5, 0.1, 0.8])
    adv, info = aepo_normalize_advantages(rewards, entropy_norm=ent, neg_adv_boost=0.25)
    assert torch.all(adv[0] == 0.0)
    assert torch.all(adv[1] == 0.0)
    assert info["degenerate_mask"].tolist() == [True, True, False, False]
    assert torch.all(torch.isfinite(adv))
    assert float(info["max_abs_group_adv_mean"]) < 1e-6

    # Asymmetric clip lets negative advantage push ratio further down than eps_pos
    old_lp = torch.zeros(1, 2)
    new_lp = torch.tensor([[math.log(0.75), math.log(0.75)]], requires_grad=True)  # ratio = 0.75
    adv_neg = torch.tensor([[-1.0, -1.0]])
    # With eps_neg=0.30, lower bound is 0.70 -> ratio 0.75 is NOT clipped -> non-zero grad
    loss_wide, cinfo_w = asymmetric_clip_surrogate(new_lp, old_lp, adv_neg, eps_pos=0.20, eps_neg=0.30)
    assert float(cinfo_w["clip_frac"]) == 0.0
    loss_wide.backward()
    assert float(new_lp.grad.abs().sum()) > 0.0

    # With symmetric eps_neg=0.20, lower bound is 0.80 -> ratio 0.75 IS clipped -> zero grad
    new_lp2 = torch.tensor([[math.log(0.75), math.log(0.75)]], requires_grad=True)
    loss_sym, cinfo_s = asymmetric_clip_surrogate(new_lp2, old_lp, adv_neg, eps_pos=0.20, eps_neg=0.20)
    assert float(cinfo_s["clip_frac"]) == 1.0
    loss_sym.backward()
    assert float(new_lp2.grad.abs().sum()) == 0.0

    # DynamicKLController: increases on high KL, decreases on low KL, deadband holds, NaN safe
    ctrl = DynamicKLController(target_kl=0.04, init_beta=0.02, min_beta=0.005, max_beta=0.25)
    b0 = ctrl.beta
    assert ctrl.update(0.042) == b0  # inside 25% deadband
    b_hi = ctrl.update(0.12)
    assert b_hi > b0
    assert ctrl.update(float("nan")) == b_hi
    b_lo = ctrl.update(0.001)
    assert b_lo < b_hi
    for _ in range(50):
        ctrl.update(10.0)
    assert ctrl.beta == 0.25

    # Full aepo_grpo_loss backward + non-negative k3_kl
    torch.manual_seed(0)
    logits = torch.randn(4, 16, requires_grad=True)
    new_lp_full = torch.log_softmax(logits, dim=-1)[:, :4]
    old_lp_full = new_lp_full.detach() + 0.05
    ref_lp_full = new_lp_full.detach() - 0.05
    rew_full = torch.tensor([
        [0.1, 0.4, 0.9, 0.2],
        [0.5, 0.5, 0.5, 0.5],
        [0.0, 0.8, 0.3, 0.1],
        [0.2, 0.6, 0.9, 0.7],
    ])
    assert float(k3_kl(new_lp_full, ref_lp_full).detach().min()) >= -1e-7
    total, metrics = aepo_grpo_loss(
        new_lp_full,
        old_lp_full,
        rew_full,
        ref_log_probs=ref_lp_full,
        policy_logits=logits,
        beta_kl=0.02,
        cfg=AEPOConfig(),
    )
    total.backward()
    assert math.isfinite(float(total.detach()))
    assert float(metrics["active_frac"]) == 0.75
    assert float(logits.grad.abs().sum()) > 0.0


# ===========================================================================
# 6. Entropy-gated selective Q4/Q5 Top-2 peak zoom + v12_config presets
# ===========================================================================


def _make_heatmap_logits(
    peaks: list[tuple[int, int, float]],
    base: float = 0.0,
    grid_h: int = 24,
    grid_w: int = 42,
) -> np.ndarray:
    arr = np.full((grid_h, grid_w), float(base), dtype=np.float64)
    for gy, gx, val in peaks:
        arr[gy, gx] = float(val)
    return arr


def test_top2_zoom_entropy_gating_trigger_rates_and_winner_selection() -> None:
    router = SelectiveTop2ZoomRouter(Top2ZoomConfig())

    # 1) FHD screen (1920x1080) -> single pass fast (0 crops) even if high entropy!
    bimodal_hi_ent = _make_heatmap_logits([(5, 10, 4.5), (18, 32, 4.3)], base=0.0)
    d_fhd = router.plan(bimodal_hi_ent, 1920, 1080)
    assert d_fhd.regime == "single_pass_fhd" and d_fhd.num_crops == 0 and not d_fhd.triggered_top2

    # 2) Sharp confident Q1-Q3 4K screen -> 1 crop fast!
    sharp_q1 = _make_heatmap_logits([(10, 20, 14.0)], base=0.0)
    d_q1 = router.plan(sharp_q1, 3840, 2160)
    assert d_q1.entropy_norm < 0.10
    assert d_q1.regime == "single_crop_q1_q3" and d_q1.num_crops == 1 and not d_q1.triggered_top2

    # 3) High-entropy multi-cluster Q4/Q5 4K screen -> Top-2 peak crop verification!
    d_q5 = router.plan(bimodal_hi_ent, 3840, 2160)
    assert d_q5.entropy_norm > 0.45
    assert d_q5.regime == "top2_verify_q4_q5"
    assert d_q5.num_crops == 2 and d_q5.triggered_top2 is True
    assert d_q5.peak2_rel_conf >= 0.45
    # Verify NMS radius r=2 separation between peaks
    p0, p1 = d_q5.peaks
    assert max(abs(p0.gy - p1.gy), abs(p0.gx - p1.gx)) > 2

    # 4) High-entropy unimodal 4K screen (Peak 2 weak: conf2/conf1 < 0.45) -> stays 1 crop!
    unimodal_hi_ent = _make_heatmap_logits([(10, 20, 5.2), (20, 35, 2.0)], base=0.0)
    d_uni = router.plan(unimodal_hi_ent, 3840, 2160)
    assert d_uni.entropy_norm > 0.45
    assert d_uni.regime == "single_crop_unimodal" and d_uni.num_crops == 1

    # 5) Calibrated p_hit < 0.40 triggers Top-2 even at moderate entropy when Peak 2 is strong
    mid_ent_bimodal = _make_heatmap_logits([(4, 8, 9.0), (19, 34, 8.8)], base=0.0)
    d_phit = router.plan(mid_ent_bimodal, 3840, 2160, p_hit=0.25)
    assert d_phit.entropy_norm <= 0.45
    assert d_phit.regime == "top2_verify_q4_q5" and d_phit.triggered_top2 is True

    # 6) Ultrawide 32:9 (3840x1080) uses aspect-matched 16:9 crop instead of squashed 2.6:1
    uw_crop = compute_zoom_crop_box(3840, 1080, 500.0, 500.0)
    uw_ar = uw_crop.width / float(uw_crop.height)
    assert abs(uw_ar - (16.0 / 9.0)) < 0.05
    # Exact bijective crop <-> orig coord roundtrip
    ox, oy = uw_crop.crop_norm1000_to_orig_norm1000(325.0, 675.0)
    cx, cy = uw_crop.orig_norm1000_to_crop_norm1000(ox, oy)
    assert abs(cx - 325.0) < 1e-9 and abs(cy - 675.0) < 1e-9

    # 7) Winner selection picks Peak #2 when present_logit confirms target is in Crop #2
    cands = [
        CropVerificationCandidate(
            peak=d_q5.peaks[0],
            crop_box=d_q5.crop_boxes[0],
            pred_crop_norm1000=(500.0, 500.0),
            present_logit=-1.5,
        ),
        CropVerificationCandidate(
            peak=d_q5.peaks[1],
            crop_box=d_q5.crop_boxes[1],
            pred_crop_norm1000=(480.0, 520.0),
            present_logit=+2.4,
        ),
    ]
    ver = router.select_winner(cands, pass1_orig_norm1000=(d_q5.peaks[0].x_norm1000, d_q5.peaks[0].y_norm1000))
    assert ver.winner_idx == 1
    assert ver.escalate_fine_snap is True  # Peak 2 is far from Peak 1 -> exceeds 14.3 norm1000

    # 8) Batch trigger rates across a realistic 65% Q1-Q3 + 35% Q4/Q5 4K workload
    batch_logits = [sharp_q1] * 13 + [bimodal_hi_ent] * 7
    batch_wh = [(3840, 2160)] * 20
    decisions = router.plan_batch(batch_logits, batch_wh)
    summary = summarize_trigger_rates(decisions)
    assert abs(summary["single_crop_rate"] - 0.65) < 1e-9
    assert abs(summary["top2_trigger_rate"] - 0.35) < 1e-9
    assert abs(summary["avg_total_passes"] - 2.35) < 1e-9


def test_v12_config_presets_and_fail_closed_invariants() -> None:
    preset = v12_pipeline_preset()
    d = preset.to_dict()
    assert d["name"] == "stage_a_v12_60plus"
    assert preset.sft.sampling_mix.max_pack_weight_ratio == 3.0
    assert preset.grpo.ema_decay == 0.0
    assert preset.grpo.grpo_chained_frac == 0.0
    assert preset.grpo.tiny_iou_on_stage1 is True
    assert preset.grpo.ppo_epochs == 2
    assert preset.grpo.group_size == 16
    assert preset.inference.use_local_3x3 is True

    # Fail-closed checks against every v11 / F6 / F7 regression
    with pytest.raises(ValueError, match="freeze_backbone_steps"):
        v12_sft_preset(freeze_backbone_steps=0)
    with pytest.raises(ValueError, match="hard_neg_prob"):
        v12_sft_preset(hard_neg_prob=0.0)
    with pytest.raises(ValueError, match="shared_visual_prefix"):
        v12_sft_preset(shared_visual_prefix=False)
    with pytest.raises(ValueError, match="ema_decay"):
        v12_grpo_preset(ema_decay=0.995)
    with pytest.raises(ValueError, match="innerzoom_aux_weight"):
        v12_grpo_preset(innerzoom_aux_weight=0.15)
    with pytest.raises(ValueError, match="F7"):
        v12_grpo_preset(grpo_chained_frac=0.25)
    with pytest.raises(ValueError, match="F6"):
        v12_grpo_preset(tiny_iou_on_stage1=False)
    with pytest.raises(ValueError, match="ppo_epochs"):
        v12_grpo_preset(ppo_epochs=1)
    with pytest.raises(ValueError, match="entropy_thresh"):
        v12_inference_preset(top2_zoom=Top2ZoomConfig(entropy_thresh=1.5))

    # Direct validate_v12_config sanity
    validate_v12_config(v12_sft_preset())
    validate_v12_config(v12_grpo_preset())
    validate_v12_config(v12_inference_preset())
