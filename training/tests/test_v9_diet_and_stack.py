"""Deterministic CPU verification suite for Executioner Stage A v9 diet, Audit #1-#3 fixes,
#727 compute multiplier stack, and Phase-2 GUI-G2 GRPO + InfiGUI-G1 AEPO.

100% CPU-only, zero GPU/Colab/runtime/final_test touches.
"""

from __future__ import annotations

import ast
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parent.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_stage_a as esa
import optim_and_losses as oal
import run_v6e_stage_a_v2 as v2
import run_v6e_stage_a_v2_pipeline as pl
import stage_a_data as sad
import stage_a_grpo as grpo
import train_executioner as te


def _make_jpeg_bytes(w: int = 1280, h: int = 720, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
    return sad.encode_image_to_jpeg_bytes(Image.fromarray(arr))


# (a) 0-cycle imports & CLI parity
def test_v9_zero_cycle_dag_and_cli_parity() -> None:
    pkg = TRAINING_DIR / "stage_a"
    mods = {p.stem: p for p in sorted(pkg.glob("*.py")) if p.stem != "__init__"}
    assert len(mods) >= 12
    graph = {m: set() for m in mods}
    for m, p in mods.items():
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("stage_a."):
                dep = node.module.split(".")[1]
                if dep in mods and dep != m:
                    graph[m].add(dep)
    color = {m: 0 for m in mods}
    cycles = []

    def dfs(u: str, path: list[str]) -> None:
        color[u] = 1
        for v in sorted(graph[u]):
            if color[v] == 1:
                cycles.append(path[path.index(v) :] + [v])
            elif color[v] == 0:
                dfs(v, path + [v])
        color[u] = 2

    for m in sorted(mods):
        if color[m] == 0:
            dfs(m, [m])
    assert cycles == [], f"Circular imports detected: {cycles}"

    # CLI defaults (Audit #1 P1-1, P1-5; Audit #3 P1-2; v9 flags)
    ns_def = pl.parse_pipeline_args([])
    assert ns_def.target_epochs == 0.0
    assert math.isclose(ns_def.stage2_offcenter_jitter_frac, 0.42, rel_tol=1e-6)
    assert ns_def.use_present_head is True
    assert ns_def.lr_schedule == "cosine"
    assert ns_def.grpo_use_gui_g2 is True
    assert ns_def.grpo_use_aepo is True
    assert math.isclose(ns_def.grpo_sub_lp_weight, 0.1, rel_tol=1e-6)

    ns_v9 = pl.parse_pipeline_args([
        "--stage1-preset", "stage1_m1008",
        "--max-text-tokens", "32",
        "--lr-schedule", "wsd",
        "--wsd-cooldown-frac", "0.20",
        "--progressive-res-switch-frac", "0.60",
        "--use-coupled-simcc",
        "--gui-g2-weight", "0.15",
        "--cautious-wd",
    ])
    ov = pl._v4_cfg_overrides(ns_v9)
    assert ov["max_text_tokens"] == 32
    assert ov["lr_schedule"] == "wsd"
    assert math.isclose(ov["progressive_res_switch_frac"], 0.60)
    assert ov["use_coupled_simcc"] is True
    assert math.isclose(ov["gui_g2_weight"], 0.15)
    assert ov["cautious_wd"] is True

    ns_eval = esa.parse_args(["--use-local-3x3"])
    assert ns_eval.use_local_3x3 is True
    assert esa.parse_args([]).use_local_3x3 is False


# (b) T_q=32/45 + k=2/8 2-bucket packer shapes, zero query drop, and exact vision SDPA FLOPs
def test_v9_tq_decoupling_two_bucket_packer_and_vision_sdpa_flops() -> None:
    g_old = sad.get_stage_a_v2_geometry("stage1_m1008")
    g_45 = sad.get_stage_a_v2_geometry("stage1_m1008", max_text_tokens=45)
    g_32 = sad.get_stage_a_v2_geometry("stage1_m1008", max_text_tokens=32)
    assert g_old["max_text_tokens"] == 141 and g_old["seq_len"] == 1152
    assert g_45["max_text_tokens"] == 45 and g_45["seq_len"] == 1056
    assert g_32["max_text_tokens"] == 32 and g_32["seq_len"] == 1043

    # Exact vision SDPA FLOPs included (~1.199 TF/img at M=1008, P_raw=4032)
    f_old = te.estimate_lfm3_stage_a_v2_flops(
        batch_images=1, pack_k=4, seq_len=g_old["seq_len"],
        raw_patches_per_img=4032, merged_patches_per_img=1008, shared_visual_prefix=True,
    )
    f_32 = te.estimate_lfm3_stage_a_v2_flops(
        batch_images=1, pack_k=4, seq_len=g_32["seq_len"],
        raw_patches_per_img=4032, merged_patches_per_img=1008, shared_visual_prefix=True,
    )
    assert math.isclose(f_old["vis_sdpa_flops"] / 1e12, 1.19877, rel_tol=1e-3)
    assert f_old["total_flops"] / f_32["total_flops"] > 1.24

    # 2-bucket packer (k=2 sparse / k=8 dense): zero query drop & exact static shapes
    jpeg = _make_jpeg_bytes(640, 360, seed=11)
    packs = [
        sad.MultiQueryPack(
            image_sha256=f"s{i:063d}", jpeg_bytes=jpeg, orig_w=640, orig_h=360, source_name="waveui",
            queries=[{"instruction": f"sparse_{i}_{j}", "bbox_norm1000": [100.0, 100.0, 140.0, 140.0], "point_norm1000": [120.0, 120.0], "is_point_only": False} for j in range(1 + (i % 2))],
        )
        for i in range(6)
    ] + [
        sad.MultiQueryPack(
            image_sha256=f"d{i:063d}", jpeg_bytes=jpeg, orig_w=640, orig_h=360, source_name="osatlas_linux",
            queries=[{"instruction": f"dense_{i}_{j}", "bbox_norm1000": [50.0 + j * 40.0, 50.0, 70.0 + j * 40.0, 70.0], "point_norm1000": [60.0 + j * 40.0, 60.0], "is_point_only": False} for j in range(10)],
        )
        for i in range(4)
    ]
    sp, dp, st = sad.partition_packs_into_two_buckets(packs, sparse_k=2, dense_k=8, split_threshold=2)
    assert st["total_queries_out"] == st["total_queries_in"] == (9 + 40)
    assert all(len(p.queries) <= 2 for p in sp)
    assert all(len(p.queries) <= 8 for p in dp)

    pf = sad.TwoBucketPackPrefetcher(
        packs=packs, stage="stage1_m1008", batch_images_sparse=2, batch_images_dense=2,
        sparse_k=2, dense_k=8, max_text_tokens=32, num_workers=2, queue_size=4, seed=42,
    )
    try:
        seen = set()
        for _ in range(12):
            bname, pk, batch = pf.next_bucket_batch(timeout_s=15.0)
            seen.add(bname)
            assert batch["input_ids"].shape == (2 * pk, 1043)
            assert batch["images_u8"].shape == (2, 3, 768, 1344)
            if len(seen) == 2:
                break
        assert seen == {"sparse", "dense"}
    finally:
        pf.close()


# (c) Progressive M=448 -> M=1008 forward/backward smoke + WSD LR schedule
def test_v9_progressive_res_m448_to_m1008_and_wsd_schedule() -> None:
    # WSD LR bounds
    assert math.isclose(oal.compute_wsd_lr_scale(1, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05), 0.1)
    assert math.isclose(oal.compute_wsd_lr_scale(10, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05), 1.0)
    assert math.isclose(oal.compute_wsd_lr_scale(80, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05), 1.0)
    assert math.isclose(oal.compute_wsd_lr_scale(90, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05), 0.525)
    assert math.isclose(oal.compute_wsd_lr_scale(100, 100, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.05), 0.05)

    # Progressive M=448 (16x28) -> M=1008 (24x42) forward/backward + strict=True handoff
    ecfg = te.ExecutionerConfig(d_model=64, pointer_dim=32, subpatch_hidden=32, present_hidden=32, chunk_k=1)
    head_a = te.ExecutionerActionHeads(ecfg)
    simcc_a = oal.CoupledMarginalSimCCHead(d_model=64, n_bins_x=256, n_bins_y=256)

    for gh, gw in ((16, 28), (24, 42)):
        p = gh * gw
        act_h = torch.randn(2, 64, requires_grad=True)
        pt = torch.randn(2, p, 64, requires_grad=True)
        pred = head_a(act_h, pt, grid_hw=(gh, gw))
        lx, ly = simcc_a(act_h, pointer_logits=pred["pointer_logits"], grid_hw=(gh, gw))
        loss_fn = oal.HardFocusGroundingLoss(grid_h=gh, grid_w=gw, img_h=gh * 32, img_w=gw * 32, gui_g2_weight=0.15)
        targets = {
            "pointer_idx": torch.tensor([gh // 2 * gw + gw // 2, 10], dtype=torch.long),
            "gaussian_heatmap": torch.full((2, p), 1.0 / p),
            "subpatch_xy": torch.tensor([[0.5, 0.5], [0.25, 0.75]]),
            "target_bbox_norm1000": torch.tensor([[490.0, 490.0, 510.0, 510.0], [100.0, 100.0, 120.0, 120.0]]),
            "target_point_norm1000": torch.tensor([[500.0, 500.0], [110.0, 110.0]]),
        }
        loss_hf, parts = loss_fn(pred, targets)
        loss_sc, _ = simcc_a.compute_loss(lx, ly, targets["target_point_norm1000"])
        tot = loss_hf + 0.25 * loss_sc
        tot.backward()
        assert torch.isfinite(tot)
        assert "gui_g2_aux" in parts and torch.isfinite(parts["gui_g2_aux"])
        assert pt.grad is not None and float(pt.grad.abs().max().item()) > 0.0
        head_a.zero_grad(set_to_none=True)
        simcc_a.zero_grad(set_to_none=True)

    # State dict handoff Phase A -> Phase B is 100% strict=True
    head_b = te.ExecutionerActionHeads(ecfg)
    head_b.load_state_dict(head_a.state_dict(), strict=True)


# (d) Coupled 2D-marginal SimCC non-zero visual patch grad vs decoupled 0.0
def test_v9_coupled_marginal_simcc_nonzero_visual_patch_grad() -> None:
    torch.manual_seed(0)
    ecfg = te.ExecutionerConfig(d_model=64, pointer_dim=32, subpatch_hidden=32, present_hidden=32, chunk_k=1)
    head = te.ExecutionerActionHeads(ecfg)
    decoupled = oal.SimCCAuxHead(d_model=64, n_bins_x=256, n_bins_y=256)
    coupled = oal.CoupledMarginalSimCCHead(d_model=64, n_bins_x=256, n_bins_y=256)
    tgt_xy = torch.tensor([[320.0, 140.0], [780.0, 610.0]])

    # Decoupled SimCC has ZERO gradient wrt patch_tokens
    act1 = torch.randn(2, 64, requires_grad=True)
    pt1 = torch.randn(2, 448, 64, requires_grad=True)
    lx1, ly1 = decoupled(act1)
    l1, _ = decoupled.compute_loss(lx1, ly1, tgt_xy)
    l1.backward()
    assert pt1.grad is None

    # Coupled 2D-Marginal SimCC has NON-ZERO finite gradient wrt patch_tokens
    act2 = torch.randn(2, 64, requires_grad=True)
    pt2 = torch.randn(2, 448, 64, requires_grad=True)
    pred2 = head(act2, pt2)
    lx2, ly2 = coupled(act2, pointer_logits=pred2["pointer_logits"], grid_hw=(16, 28))
    l2, _ = coupled.compute_loss(lx2, ly2, tgt_xy)
    l2.backward()
    assert pt2.grad is not None
    gn = float(pt2.grad.norm().item())
    assert math.isfinite(gn) and gn > 0.0


# (e) GUI-G2 Gaussian GRPO + AEPO rollout/advantage/step smoke + zero NaN/underflow + Audit #1-#3 fixes
def test_v9_gui_g2_grpo_aepo_and_audit_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(123)
    # 1. Audit #2 P0-2 + GUI-G2 dense reward on stage1_m1008 4K <25px icon
    coords = torch.tensor([[[100.0, 100.0], [160.0, 140.0], [400.0, 350.0], [800.0, 800.0]]])
    bbox = torch.tensor([[98.0, 98.0, 104.0, 108.0]])  # ~23x22px on 4K
    owh = torch.tensor([[3840.0, 2160.0]])
    rew = grpo.compute_grpo_rewards(
        coords, bbox, stage="stage1_m1008", orig_wh=owh, use_gui_g2_reward=True
    )
    assert "r_cap_mid" in rew and "r_gauss" in rew
    assert float(rew["reward"].std().item()) > 0.1
    assert float(rew["reward"][0, 0].item()) > float(rew["reward"][0, 1].item()) > float(rew["reward"][0, 3].item())

    # 2. Full GUI-G2 + AEPO GRPO step on stage1_m1008 + fp32_master_weights BF16 step (zero underflow)
    ecfg = te.ExecutionerConfig(d_model=32, pointer_dim=16, subpatch_hidden=16, present_hidden=16, chunk_k=1)
    head = te.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
    opt = oal.MuonAdamWHybrid(
        [{"params": list(head.parameters()), "lr": 5e-5, "weight_decay": 0.01, "use_muon": False}],
        cautious_wd=True,
        fp32_master_weights=True,
    )
    act_h = torch.randn(4, 32, dtype=torch.bfloat16)
    pt = torch.randn(4, 1008, 32, dtype=torch.bfloat16)
    pred = head(act_h, pt)
    batch = {
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 120.0, 120.0]] * 4),
        "target_point_norm1000": torch.tensor([[110.0, 110.0]] * 4),
        "orig_wh": torch.tensor([[3840.0, 2160.0]] * 4),
        "sample_weight": torch.ones(4),
        "present_target": torch.ones(4),
        "is_point_only": torch.zeros(4, dtype=torch.bool),
    }
    gcfg = grpo.StageAGrpoConfig(
        group_size=8, use_gui_g2_reward=True, use_aepo=True, sub_lp_weight=0.1, beta_kl=0.02
    )
    loss, parts = grpo.run_stage_a_grpo_step(
        pred=pred,
        ref_pointer_logits=pred["pointer_logits"].detach().clone(),
        ref_subpatch_xy=pred["subpatch_xy"].detach().clone(),
        batch=batch,
        grid_h=24,
        grid_w=42,
        stage="stage1_m1008",
        cfg=gcfg,
    )
    assert torch.isfinite(loss)
    assert float(parts["grpo_chained_frac"].item()) > 0.0
    assert "grpo_entropy_norm" in parts and "grpo_aepo_ent" in parts
    loss.backward()
    opt.step()
    for p in head.parameters():
        assert torch.isfinite(p).all()

    # 3. Audit #1 P1-3: synth_max_frac caps effective QUERY share, not pack share
    jpeg = _make_jpeg_bytes(256, 256, seed=3)
    real_p = sad.MultiQueryPack(
        image_sha256="r" * 64, jpeg_bytes=jpeg, orig_w=256, orig_h=256, source_name="osatlas_linux",
        queries=[{"instruction": "ok", "bbox_norm1000": [10.0, 10.0, 50.0, 50.0], "point_norm1000": [30.0, 30.0], "is_point_only": False}],
    )
    synth_p = sad.MultiQueryPack(
        image_sha256="s" * 64, jpeg_bytes=jpeg, orig_w=256, orig_h=256, source_name="pro_ui_synth_track_c",
        queries=[{"instruction": f"s{i}", "bbox_norm1000": [10.0, 10.0, 50.0, 50.0], "point_norm1000": [30.0, 30.0], "is_point_only": False} for i in range(8)],
    )
    ws = sad.compute_pack_sampling_weights(
        [real_p, synth_p], small_weight_mult=1.0, dense_desktop_mult=1.0, windows_desktop_mult=1.0, synth_max_frac=0.20
    )
    eff_synth_q_frac = (ws[1] * 8.0) / (ws[0] * 1.0 + ws[1] * 8.0)
    assert math.isclose(eff_synth_q_frac, 0.20, rel_tol=1e-5)

    # 4. Audit #1 P1-2 & P2-2: foveal-zoom honors coord_mode and _unpack_stage_pred honors fusion_alpha
    unp = esa._unpack_stage_pred(
        {"unified_xy_norm1000": [100.0, 100.0], "simcc_local_xy_norm1000": [900.0, 900.0], "fused_local_xy_norm1000": [500.0, 500.0]},
        coord_mode="fused_local",
        fusion_alpha=0.1,
    )
    assert math.isclose(unp["xy_norm1000"][0], 820.0, abs_tol=1e-3)

    # 5. Audit #2 P2-1: waveui & uground reject OOB/inverted bboxes
    assert sad.normalize_waveui_row({"bbox": [-100, -50, -10, -5], "resolution": [1920, 1080], "instruction": "x"}) is None
    assert sad.normalize_waveui_row({"bbox": [500, 500, 100, 100], "resolution": [1920, 1080], "instruction": "x"}) is None
    assert sad.normalize_uground_row({"width": 1920, "height": 1080, "conversations": '[{"value":"Description: x"},{"value":"(3500, 2200)"}]'}) is None

    # 6. Audit #2 P1-3: OSWorld-G visual hashing in build_eval_leakage_index_from_hf
    im_osw = Image.fromarray(np.random.default_rng(99).integers(0, 255, size=(512, 512, 3), dtype=np.uint8))
    fake_ds = types.ModuleType("datasets")
    fake_ds.load_dataset = lambda repo, split="test", streaming=True: [{"image": im_osw, "image_path": "osw_ubuntu_0.png"}]
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.list_repo_files = lambda *a, **kw: []
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    stats_osw: dict = {}
    lidx = sad.build_eval_leakage_index_from_hf(
        include_screenspot_v2=False, include_screenspot_pro=False, include_osworld_g=True, stats_out=stats_osw
    )
    assert stats_osw["osworld_g_indexed"] == 1
    assert len(lidx.full_tuples) == 1
    is_leak, _ = lidx.check_sample(image=im_osw, filename="unrelated.png")
    assert is_leak is True


# (f) Real v8 merged_strict warm-start reload parity (read-only!)
def test_v9_real_v8_merged_strict_warmstart_parity() -> None:
    v8_dir = TRAINING_DIR / "results" / "stage_a_v8" / "merged_strict"
    if not (v8_dir / "action_heads.fp16.safetensors").is_file():
        pytest.skip("stage_a_v8/merged_strict not present locally")

    hc = json.loads((v8_dir / "head_config.json").read_text(encoding="utf-8"))
    ecfg = te.load_executioner_config_from_head_config(hc)
    assert ecfg.num_patches_total == 1008
    assert ecfg.pointer_dim == 256
    assert ecfg.present_hidden == 256

    # 1. Exact legacy reload parity
    head_leg = te.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
    simcc_leg = oal.SimCCAuxHead(d_model=ecfg.d_model, n_bins_x=256, n_bins_y=256).to(dtype=torch.bfloat16)
    rep_leg = v2.load_warm_start_bundle(
        init_from=v8_dir, base_model=None, action_head=head_leg, simcc_head=simcc_leg, subfolder="", strict_heads=True
    )
    assert len(rep_leg["head_loaded_keys"]) == 20
    assert rep_leg["head_missing_keys"] == []
    assert rep_leg["simcc_loaded_keys"] == ["proj.bias", "proj.weight"]

    # 2. v9 CoupledMarginalSimCCHead warm-start parity (proj.* loaded, refine_* cleanly zero-init)
    head_v9 = te.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
    simcc_v9 = oal.CoupledMarginalSimCCHead(d_model=ecfg.d_model, n_bins_x=256, n_bins_y=256).to(dtype=torch.bfloat16)
    rep_v9 = v2.load_warm_start_bundle(
        init_from=v8_dir, base_model=None, action_head=head_v9, simcc_head=simcc_v9, subfolder="", strict_heads=False
    )
    assert len(rep_v9["head_loaded_keys"]) == 20
    assert rep_v9["head_missing_keys"] == []
    assert rep_v9["simcc_loaded_keys"] == ["proj.bias", "proj.weight"]
    assert float(simcc_v9.refine_x.weight.abs().max().item()) == 0.0
    assert float(simcc_v9.refine_y.weight.abs().max().item()) == 0.0


# (g) CoupledMarginalSimCCHead reload parity + retired polar_normuon fallback
def test_v9_coupled_simcc_eval_reload_parity_and_polar_fallback(tmp_path: Path) -> None:
    torch.manual_seed(77)
    d_model = 64
    gh, gw = 16, 28
    coupled = oal.CoupledMarginalSimCCHead(d_model=d_model, n_bins_x=256, n_bins_y=256).eval()
    with torch.no_grad():
        coupled.refine_x.weight.normal_(0.0, 0.2)
        coupled.refine_x.bias.normal_(0.0, 0.05)
        coupled.refine_y.weight.normal_(0.0, 0.2)
        coupled.refine_y.bias.normal_(0.0, 0.05)

    simcc_path = tmp_path / "simcc_aux_head.fp16.pt"
    torch.save({k: v.detach().cpu().to(torch.float16) for k, v in coupled.state_dict().items()}, simcc_path)

    # Reload via the shared production loader used by eval_stage_a.py & eval_batched.py
    reloaded = oal.load_simcc_aux_head(
        simcc_path, d_model=d_model, device=torch.device("cpu"), dtype=torch.float32, n_bins_x=256, n_bins_y=256
    )
    assert isinstance(reloaded, oal.CoupledMarginalSimCCHead)
    assert getattr(reloaded, "accepts_pointer_logits", False) is True

    # Compare against fp16-quantized original weights for exact 0.0 prediction parity
    ref_fp16_cast = oal.CoupledMarginalSimCCHead(d_model=d_model, n_bins_x=256, n_bins_y=256).eval()
    ref_fp16_cast.load_state_dict({k: v.to(torch.float16).to(torch.float32) for k, v in coupled.state_dict().items()})

    act_h = torch.randn(3, d_model)
    ptr_logits = torch.randn(3, gh * gw)
    with torch.no_grad():
        lx_ref, ly_ref = ref_fp16_cast(act_h, pointer_logits=ptr_logits, grid_hw=(gh, gw))
        lx_rel, ly_rel = reloaded(act_h, pointer_logits=ptr_logits, grid_hw=(gh, gw))
        xy_ref = ref_fp16_cast.local_window_xy_norm1000(lx_ref, ly_ref, half_window=5)
        xy_rel = reloaded.local_window_xy_norm1000(lx_rel, ly_rel, half_window=5)
    assert float((lx_ref - lx_rel).abs().max().item()) == 0.0
    assert float((ly_ref - ly_rel).abs().max().item()) == 0.0
    assert float((xy_ref - xy_rel).abs().max().item()) == 0.0

    # Legacy plain SimCCAuxHead still reloads as SimCCAuxHead (not CoupledMarginalSimCCHead)
    plain = oal.SimCCAuxHead(d_model=d_model, n_bins_x=256, n_bins_y=256).eval()
    plain_path = tmp_path / "simcc_plain.fp16.pt"
    torch.save({k: v.detach().cpu().to(torch.float16) for k, v in plain.state_dict().items()}, plain_path)
    reloaded_plain = oal.load_simcc_aux_head(
        plain_path, d_model=d_model, device=torch.device("cpu"), dtype=torch.float32, n_bins_x=256, n_bins_y=256
    )
    assert type(reloaded_plain) is oal.SimCCAuxHead
    assert getattr(reloaded_plain, "accepts_pointer_logits", False) is False

    # Retired polar_express / normuon flags fall back cleanly to NS5 with zero NameError
    for batched_muon in (False, True):
        lin = torch.nn.Linear(16, 16, bias=False)
        opt = oal.MuonAdamWHybrid(
            [{"params": [lin.weight], "lr": 1e-3, "weight_decay": 0.01, "use_muon": True}],
            orth_method="polar_express",
            use_normuon=True,
            batched_muon=batched_muon,
        )
        lin(torch.randn(2, 16)).sum().backward()
        opt.step()
        assert torch.isfinite(lin.weight).all()
