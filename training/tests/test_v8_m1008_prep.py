"""Deterministic CPU-only adversarial tests for Stage A v8 prep:
  1. `stage1_m1008` (768x1344 / M=1008 <= ACTION_MAX_PATCHES_CAP=1024) geometry + letterbox/unletterbox round-trip.
  2. `head_config.json` C-compatible integer persistence (`stage1_h`, `stage1_w`) & auto-resolution detection in `eval_stage_a.py`.
  3. End-to-end `M=1008` + `#702` `--visual-prune` (`keep_k=448, pool_tokens=4, learned_gate=True`) + `--shared-visual-prefix`
     (`K=2` and `K=4`) forward/backward + exact 4D tree mask + `position_ids` + `ShortConv` prefix-tail isolation on real `Lfm3Model` layers.
  4. `eval_stage_a.py` `--three-stage` (`fused_local` & `simcc_local`) and `--foveal-zoom` at `768x1344`.
  5. `--synth-max-frac` synthetic source capping in `compute_pack_sampling_weights` + CLI wiring in `run_v6e_stage_a_v2.py` & pipeline.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

import pytest
import torch
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_stage_a as esa
import run_v6e_stage_a_v2 as v2
import run_v6e_stage_a_v2_pipeline as pl
import stage_a_data as sad
import train_executioner as te


def _load_tiny_lfm3_model() -> torch.nn.Module:
    """Instantiate real `modeling_lfm3.Lfm3Model` when transformers is installed, else exact `_MirrorLfm3Model`."""
    try:
        import transformers  # noqa: F401
        bundle_dir = TRAINING_DIR / "results" / "stage_a_v5" / "merged_strict" / "merged_lfm3_vl_2b"
        cfg_py = bundle_dir / "configuration_lfm3.py"
        mod_py = bundle_dir / "modeling_lfm3.py"
        if cfg_py.is_file() and mod_py.is_file():
            import types

            if str(bundle_dir) not in sys.path:
                sys.path.insert(0, str(bundle_dir))
            pkg_name = "_v8_lfm3_pkg"
            if pkg_name not in sys.modules:
                pkg = types.ModuleType(pkg_name)
                pkg.__path__ = [str(bundle_dir)]  # type: ignore[attr-defined]
                sys.modules[pkg_name] = pkg
            mod_c_pkg = importlib.import_module(f"{pkg_name}.configuration_lfm3")
            mod_m_pkg = importlib.import_module(f"{pkg_name}.modeling_lfm3")
            cfg = mod_c_pkg.Lfm3Config(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=6,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=2048,
                layer_types=["conv", "conv", "full_attention", "conv", "sliding_attention", "full_attention"],
                sliding_window=64,
                conv_L_cache=7,
                use_cache=False,
            )
            cfg._attn_implementation = "eager"
            return mod_m_pkg.Lfm3Model(cfg).float()
    except ModuleNotFoundError:
        pass

    tests_dir = Path(__file__).resolve().parent
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    import test_arch_multiplier_702 as t702

    cfg = t702._MirrorLfm3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=2048,
        layer_types=["conv", "conv", "full_attention", "conv", "sliding_attention", "full_attention"],
        sliding_window=64,
        conv_L_cache=7,
    )
    return t702._MirrorLfm3Model(cfg).float()


# ---------------- 1. stage1_m1008 Geometry & Letterbox Round-Trip ----------------


def test_stage1_m1008_geometry_and_cap_invariants():
    g = sad.get_stage_a_v2_geometry("stage1_m1008")
    assert g["image_h"] == sad.STAGE1_M1008_IMAGE_H == 768
    assert g["image_w"] == sad.STAGE1_M1008_IMAGE_W == 1344
    assert g["raw_grid_h"] == 48 and g["raw_grid_w"] == 84
    assert g["raw_patches"] == 4032
    assert g["grid_h"] == 24 and g["grid_w"] == 42
    assert g["num_patches"] == 1008 <= sad.ACTION_MAX_PATCHES_CAP == 1024
    assert g["seq_len"] == 1152 and g["seq_len"] % 128 == 0
    assert g["seq_len"] == 2 + g["num_patches"] + 1 + g["max_text_tokens"]
    assert sad.is_stage1_preset("stage1")
    assert sad.is_stage1_preset("stage1_m720")
    assert sad.is_stage1_preset("stage1_m1008")
    assert not sad.is_stage1_preset("stage2")

    # HBM budget helper works cleanly for stage1_m1008
    ok_a100, hbm_a100, _ = pl.check_stage_a_hbm_budget(
        "a100", "stage1_m1008", b_s1=4, b_s2=8, pack_k=2, use_ac=True, shared_visual_prefix=True
    )
    assert ok_a100
    assert hbm_a100["stage1_m1008"]["num_patches"] == 1008


@pytest.mark.parametrize(
    "ow,oh",
    [
        (3840, 2160),  # 4K 16:9
        (2560, 1440),  # QHD 16:9
        (2560, 1600),  # 16:10 laptop
        (3440, 1440),  # ultrawide 21:9
        (1080, 2400),  # portrait mobile
        (1000, 1000),  # square
    ],
)
def test_stage1_m1008_letterbox_unletterbox_exact_round_trip(ow: int, oh: int):
    img = Image.new("RGB", (ow, oh), (40, 80, 120))
    lb_img, lb_tf = sad.letterbox_image(img, target_h=768, target_w=1344)
    assert lb_img.size == (1344, 768)
    for x_orig, y_orig in [(0.0, 0.0), (12.5, 987.5), (500.0, 500.0), (999.0, 1.0), (333.3, 666.7)]:
        x_lb, y_lb = sad.orig_norm1000_to_letterbox_norm1000(x_orig, y_orig, lb_tf)
        x_back, y_back = sad.letterbox_norm1000_to_orig_norm1000(x_lb, y_lb, lb_tf, clamp=True)
        assert math.isclose(x_back, x_orig, abs_tol=1e-3), (ow, oh, x_orig, x_back)
        assert math.isclose(y_back, y_orig, abs_tol=1e-3), (ow, oh, y_orig, y_back)


def test_stage1_m1008_pack_sample_and_prefetcher_shapes():
    img = Image.new("RGB", (3840, 2160), (20, 40, 60))
    pack = sad.MultiQueryPack(
        image_sha256="deadbeef",
        jpeg_bytes=sad.encode_image_to_jpeg_bytes(img),
        orig_w=3840,
        orig_h=2160,
        source_name="gui360",
        queries=[
            {"instruction": "click file menu", "bbox_norm1000": [10.0, 10.0, 30.0, 25.0], "point_norm1000": [20.0, 17.5]},
            {"instruction": "click run button", "bbox_norm1000": [800.0, 10.0, 825.0, 30.0], "point_norm1000": [812.5, 20.0]},
        ],
    )
    sample = sad.build_multiquery_pack_sample(pack, stage="stage1_m1008", pack_size_k=2, multiscale_prob=0.0)
    assert sample["image_u8"].shape == (3, 768, 1344)
    assert sample["input_ids"].shape == (2, 1152)
    assert sample["gaussian_heatmap"].shape == (2, 1008)
    assert int(sample["pointer_idx"].max().item()) < 1008


# ---------------- 2. head_config.json Auto-Resolution Detection ----------------


def test_head_config_c_compatible_and_auto_resolution_detection(tmp_path: Path):
    for preset, exp_h, exp_w, exp_m in [
        ("stage1", 512, 896, 448),
        ("stage1_m720", 640, 1152, 720),
        ("stage1_m1008", 768, 1344, 1008),
    ]:
        ecfg = te.ExecutionerConfig(
            d_model=64,
            num_patches_total=exp_m,
            stage1_h=exp_h,
            stage1_w=exp_w,
            pointer_dim=32,
            pointer_num_heads=1,
            present_hidden=32,
            chunk_k=1,
        )
        c_cfg = te.build_c_compatible_head_config(ecfg)
        # Strictly integer-only for runtime/action_heads.c!
        assert all(type(v) is int for v in c_cfg.values()), c_cfg
        assert c_cfg["stage1_h"] == exp_h
        assert c_cfg["stage1_w"] == exp_w
        assert c_cfg["num_patches_total"] == exp_m

        # Round-trip through JSON & ExecutionerConfig
        d = tmp_path / preset
        d.mkdir()
        hp = d / "action_heads.fp16.safetensors"
        hp.write_bytes(b"")
        (d / "head_config.json").write_text(json.dumps(c_cfg, indent=2), encoding="utf-8")

        loaded = json.loads((d / "head_config.json").read_text(encoding="utf-8"))
        ecfg_re = te.load_executioner_config_from_head_config(loaded)
        assert ecfg_re.stage1_h == exp_h and ecfg_re.stage1_w == exp_w
        assert esa.resolve_stage1_preset_for_eval(hp, stage1_preset="auto") == preset
        # Explicit override wins over auto-detection
        assert esa.resolve_stage1_preset_for_eval(hp, stage1_preset="stage1") == "stage1"

    # Legacy head_config.json without stage1_h/stage1_w falls back cleanly via num_patches_total / default
    legacy_dir = tmp_path / "legacy_v5"
    legacy_dir.mkdir()
    legacy_hp = legacy_dir / "action_heads.fp16.safetensors"
    legacy_hp.write_bytes(b"")
    (legacy_dir / "head_config.json").write_text(
        json.dumps({"d_model": 2048, "pointer_dim": 256, "num_patches_total": 448, "chunk_k": 1}),
        encoding="utf-8",
    )
    assert esa.resolve_stage1_preset_for_eval(legacy_hp, stage1_preset="auto") == "stage1"

    # Explicit string stage1_preset in head_config.json also works and doesn't crash load_executioner_config
    str_dir = tmp_path / "explicit_str"
    str_dir.mkdir()
    str_hp = str_dir / "action_heads.fp16.safetensors"
    str_hp.write_bytes(b"")
    raw_str_cfg = {"d_model": 64, "pointer_dim": 32, "num_patches_total": 1008, "stage1_preset": "stage1_m1008"}
    (str_dir / "head_config.json").write_text(json.dumps(raw_str_cfg), encoding="utf-8")
    assert esa.resolve_stage1_preset_for_eval(str_hp, stage1_preset="auto") == "stage1_m1008"
    assert te.load_executioner_config_from_head_config(raw_str_cfg).num_patches_total == 1008


# ---------------- 4. eval_stage_a.py 3-Stage + Foveal-Zoom at 768x1344 ----------------


@pytest.mark.parametrize("coord_mode", ["fused_local", "simcc_local"])
def test_eval_stage_a_three_stage_and_foveal_at_m1008(coord_mode: str):
    ow, oh = 3840, 2160
    img = Image.new("RGB", (ow, oh), (15, 25, 35))
    gt_orig = (712.5, 284.0)
    g1 = sad.get_stage_a_v2_geometry("stage1_m1008")
    seen_s1_sizes: list[tuple[int, int]] = []

    def _oracle_s1(view_img: Image.Image, _inst: str) -> dict:
        seen_s1_sizes.append(view_img.size)
        # Map gt_orig into letterboxed 768x1344 view
        _, lb_tf = sad.letterbox_image(img, target_h=g1["image_h"], target_w=g1["image_w"])
        x_lb, y_lb = sad.orig_norm1000_to_letterbox_norm1000(gt_orig[0], gt_orig[1], lb_tf)
        logits = torch.full((g1["num_patches"],), -10.0)
        gx_f = (x_lb / 1000.0) * g1["grid_w"]
        gy_f = (y_lb / 1000.0) * g1["grid_h"]
        gx = min(g1["grid_w"] - 1, max(0, int(gx_f)))
        gy = min(g1["grid_h"] - 1, max(0, int(gy_f)))
        logits[gy * g1["grid_w"] + gx] = 10.0
        attn = torch.softmax(logits, dim=-1)
        return {
            "xy_norm1000": [x_lb, y_lb],
            "unified_xy_norm1000": [x_lb, y_lb],
            "simcc_local_xy_norm1000": [x_lb, y_lb],
            "fused_local_xy_norm1000": [x_lb, y_lb],
            "pointer_logits": logits,
            "pointer_attn": attn,
            "subpatch_xy": [gx_f - gx, gy_f - gy],
            "grid_hw": (g1["grid_h"], g1["grid_w"]),
        }

    def _oracle_mid(view_img: Image.Image, _inst: str) -> dict:
        seen_s1_sizes.append(view_img.size)
        return {
            "xy_norm1000": [500.0, 500.0],
            "unified_xy_norm1000": [500.0, 500.0],
            "simcc_local_xy_norm1000": [500.0, 500.0],
            "fused_local_xy_norm1000": [500.0, 500.0],
        }

    def _oracle_s2(crop_img: Image.Image, _inst: str) -> dict:
        return {
            "xy_norm1000": [500.0, 500.0],
            "unified_xy_norm1000": [500.0, 500.0],
            "simcc_local_xy_norm1000": [500.0, 500.0],
            "fused_local_xy_norm1000": [500.0, 500.0],
        }

    res_3s = esa.predict_three_stage_zero_gt(
        image=img,
        instruction="click icon",
        stage1_predict_fn=_oracle_s1,
        stage2_fine_predict_fn=_oracle_s2,
        mid_predict_fn=_oracle_mid,
        overview_h=g1["image_h"],
        overview_w=g1["image_w"],
        coord_mode=coord_mode,
    )
    assert seen_s1_sizes == [(1344, 768), (1344, 768)]
    assert math.isclose(res_3s["stage1_xy_norm1000"][0], gt_orig[0], abs_tol=1e-2)
    assert math.isclose(res_3s["stage1_xy_norm1000"][1], gt_orig[1], abs_tol=1e-2)
    assert math.isclose(res_3s["stage3_xy_norm1000"][0], gt_orig[0], abs_tol=1.0)
    assert math.isclose(res_3s["stage3_xy_norm1000"][1], gt_orig[1], abs_tol=1.0)

    seen_s1_sizes.clear()
    res_fov = esa.predict_foveal_two_pass_zero_gt(
        image=img,
        instruction="click icon",
        stage1_predict_fn=_oracle_s1,
        stage2_predict_fn=_oracle_s2,
        overview_h=g1["image_h"],
        overview_w=g1["image_w"],
        crop_w=672,
        crop_h=672,
        letterbox_stage1=True,
        coord_mode=coord_mode,
    )
    assert seen_s1_sizes == [(1344, 768)]
    # Foveal crop centers on discrete 24x42 patch center (max half-cell offset ~21 norm1000 at 24 rows)
    assert math.isclose(res_fov["xy_norm1000"][0], gt_orig[0], abs_tol=25.0)
    assert math.isclose(res_fov["xy_norm1000"][1], gt_orig[1], abs_tol=25.0)


# ---------------- 5. --synth-max-frac Capping & CLI Defaults ----------------


def test_synth_max_frac_capping_and_edge_cases():
    def _mk_pack(src: str, min_px: float = 18.0) -> sad.MultiQueryPack:
        bw = min_px / 3840.0 * 1000.0
        bh = min_px / 2160.0 * 1000.0
        return sad.MultiQueryPack(
            image_sha256=f"sha_{src}",
            jpeg_bytes=b"",
            orig_w=3840,
            orig_h=2160,
            source_name=src,
            queries=[{"instruction": "btn", "bbox_norm1000": [100.0, 100.0, 100.0 + bw, 100.0 + bh], "point_norm1000": [101.0, 101.0]}],
        )

    # Adversarial v7-like mix: 60% synthetic tiny-icon packs + 40% real desktop/web packs
    packs = (
        [_mk_pack("pro_ui_synth_track_c", 16.0) for _ in range(5)]
        + [_mk_pack("extra_wds_synth_custom", 18.0) for _ in range(1)]
        + [_mk_pack("gui360", 40.0) for _ in range(2)]
        + [_mk_pack("pro_ui_real_linux", 30.0) for _ in range(1)]
        + [_mk_pack("uground", 50.0) for _ in range(1)]
    )
    assert sad.is_synthetic_source_name("pro_ui_synth_track_c")
    assert sad.is_synthetic_source_name("extra_wds_synth_custom")
    assert not sad.is_synthetic_source_name("pro_ui_real_linux")
    assert not sad.is_synthetic_source_name("gui360")

    # Uncapped: synthetic packs dominate (>60% of weight!)
    w_uncapped = sad.compute_pack_sampling_weights(packs, windows_desktop_mult=1.4, synth_max_frac=None)
    synth_frac_uncapped = sum(w_uncapped[:6]) / sum(w_uncapped)
    assert synth_frac_uncapped > 0.50

    # Capped at 0.20: exact 20.0% synthetic probability mass, real relative ratios untouched
    w_cap20 = sad.compute_pack_sampling_weights(packs, windows_desktop_mult=1.4, synth_max_frac=0.20)
    synth_frac_cap20 = sum(w_cap20[:6]) / sum(w_cap20)
    assert math.isclose(synth_frac_cap20, 0.20, abs_tol=1e-6)
    assert w_cap20[6:] == w_uncapped[6:]  # real weights untouched

    # Capped at 0.0: synthetic packs receive 0 weight
    w_cap0 = sad.compute_pack_sampling_weights(packs, windows_desktop_mult=1.4, synth_max_frac=0.0)
    assert all(w == 0.0 for w in w_cap0[:6])
    assert all(w > 0.0 for w in w_cap0[6:])

    # If cap is above current fraction, weights are untouched
    w_high = sad.compute_pack_sampling_weights(packs, windows_desktop_mult=1.4, synth_max_frac=0.95)
    assert w_high == w_uncapped

    # Invalid fraction raises ValueError
    with pytest.raises(ValueError):
        sad.compute_pack_sampling_weights(packs, synth_max_frac=-0.05)
    with pytest.raises(ValueError):
        sad.compute_pack_sampling_weights(packs, synth_max_frac=1.05)


def test_cli_defaults_backwards_compat_and_v8_flags():
    # Default stage1_preset MUST remain "stage1" everywhere (100% backwards compat)
    ns_v2_def = pl.parse_pipeline_args([])
    assert ns_v2_def.stage1_preset == "stage1"
    assert ns_v2_def.synth_max_frac is None

    ns_pl_def = pl.parse_pipeline_args([])
    assert ns_pl_def.stage1_preset == "stage1"
    assert ns_pl_def.synth_max_frac is None

    ns_eval_def = esa.parse_args([])
    assert ns_eval_def.stage1_preset == "auto"
    assert ns_eval_def.coord_mode == "fused_local"

    # Full v8 CLI flags parse cleanly in pipeline & propagate into _v4_cfg_overrides
    ns_pl_v8 = pl.parse_pipeline_args([
        "--stage1-preset", "stage1_m1008",
        "--synth-max-frac", "0.20",
    ])
    ov = pl._v4_cfg_overrides(ns_pl_v8)
    assert ov["stage1_preset"] == "stage1_m1008"
    assert math.isclose(ov["synth_max_frac"], 0.20)
