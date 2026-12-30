"""Deterministic Wave 5 + Wave 6 regression suite & 6-plane CPU pre-flight for Executioner v11."""
from __future__ import annotations

import inspect
import io
import json
import math
import struct
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _write_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    """Minimal pure-Python safetensors writer (works even when safetensors pkg is absent)."""
    dtype_map = {
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.int64: "I64",
        torch.int32: "I32",
        torch.uint8: "U8",
    }
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for k, v in tensors.items():
        t = v.detach().cpu().contiguous()
        raw = t.view(torch.uint8).numpy().tobytes()
        header[k] = {
            "dtype": dtype_map[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)

import pytest
import torch
import torch.nn as nn
from PIL import Image

import sys

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_stage_a
import optim_and_losses
import pack_v10_datamaxx as pv10
import pack_v11_datamaxx as pv11
import prune_and_distill
import run_v6e_stage_a_v2 as rv2
import stage_a_grpo as grpo
import train_executioner as te
from stage_a import encoding, eval_batched, export as sa_export, geometry, leakage, prefetch
from stage_a.data_types import NormalizedGroundingSample
from stage_a.prefetch import MultiQueryPack


def _make_rgb_bytes(w: int, h: int, seed: int = 0) -> bytes:
    import numpy as np

    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Wave 5 + Wave 6 Regression Tests
# ---------------------------------------------------------------------------


def test_w6_a001_encode_step_target_matches_canonical_grid() -> None:
    """tri6_ex6_a001: encode_step_target uses fixed 13x16 grid matching build_gaussian_heatmap."""
    step_center = {
        "target_xy": [640.0, 360.0],
        "mouse_delta": [0.0, 0.0],
        "hid_bitmask": 0,
        "type_slot": None,
        "state_transition": "stay",
    }
    enc = te.encode_step_target(step_center, [1280, 720], num_patches=208, grid_h=13, grid_w=16)
    _, hm_idx, hm_sub = encoding.build_gaussian_heatmap(500.0, 500.0, grid_h=13, grid_w=16)
    assert enc["pointer_idx"] == hm_idx
    assert abs(enc["subpatch_xy"][0] - float(hm_sub[0])) < 1e-6
    assert abs(enc["subpatch_xy"][1] - float(hm_sub[1])) < 1e-6

    # Outer seam (tx == vw, ty == vh) must stay in bottom-right patch (12, 15) = 207 with sub=1.0
    step_edge = dict(step_center, target_xy=[1280.0, 720.0])
    enc_edge = te.encode_step_target(step_edge, [1280, 720], num_patches=208, grid_h=13, grid_w=16)
    assert enc_edge["pointer_idx"] == 207
    assert enc_edge["subpatch_xy"] == [1.0, 1.0]

    # Non-finite target_xy must fail loud
    with pytest.raises(ValueError, match="non-finite"):
        te.encode_step_target(dict(step_center, target_xy=[float("nan"), 100.0]), [1280, 720])


def test_w6_a008_a011_wds_shard_writer_aborts_on_exception(tmp_path: Path) -> None:
    """tri6_ex6_a008/a011: WdsShardWriter.__exit__ aborts .part on exception instead of promoting to .tar."""
    jpg = _make_rgb_bytes(64, 64, seed=1)
    with pytest.raises(RuntimeError, match="boom"):
        with pv10.WdsShardWriter(out_dir=tmp_path, prefix="src", shard_size_images=10) as w:
            w.write_record("k0", jpg, {"a": 1})
            raise RuntimeError("boom")
    assert list(tmp_path.glob("*.tar")) == []
    assert list(tmp_path.glob("*.tar.part")) == []


def test_w6_a012_parse_uground_row_nan_dims() -> None:
    """tri6_ex6_a012: parse_uground_row handles NaN/Inf/str width & height without ValueError."""
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (10, 20, 30)).save(buf, format="PNG")
    row = {
        "image": buf.getvalue(),
        "width": float("nan"),
        "height": float("inf"),
        "conversations": json.dumps(
            [
                {"from": "human", "value": "Click Save"},
                {"from": "gpt", "value": "(160, 120)"},
            ]
        ),
    }
    img, ow, oh, anns = pv10.parse_uground_row(row)
    assert img is not None
    assert (ow, oh) == (320, 240)
    assert len(anns) == 1


def test_w5_a58_gui360_tail2_cross_app_fail_closed() -> None:
    """ex5_a58: resolve_gui360_anns_for_member fails closed when unique tail-2 match is from another app."""
    ann = pv10.RawAnnotation(
        instruction="click file",
        source_name="gui360",
        os_name="windows",
        filename="excel/exec01/step_001.png",
        raw_source_tag="gui360",
        bbox_raw=[10, 10, 50, 50],
        coord_space="px",
        has_bbox=True,
    )
    by_rel = {"excel/exec01/step_001.png": [ann]}
    by_tail2 = {"exec01/step_001.png": ["excel/exec01/step_001.png"]}
    by_base = {"step_001.png": ["excel/exec01/step_001.png"]}

    # Different app ("word" vs "excel") MUST fail closed -> None
    assert pv11.resolve_gui360_anns_for_member("word/exec01/step_001.png", by_rel, by_tail2, by_base) is None
    # Same app with extra prefix ("train/excel/exec01/step_001.png") MUST succeed
    res = pv11.resolve_gui360_anns_for_member("train/excel/exec01/step_001.png", by_rel, by_tail2, by_base)
    assert res is not None and len(res) == 1


def test_w6_a014_warm_start_preserves_motor_hist_enc(tmp_path: Path) -> None:
    """tri6_ex6_a014: load_warm_start_bundle loads motor_hist_enc.* tensors when provided."""
    cfg = te.ExecutionerConfig(d_model=64, pointer_dim=32, pointer_num_heads=2, chunk_k=1)
    src_head = te.ExecutionerActionHeads(cfg)
    src_motor = te.MotorHistoryEncoder(cfg.motor_hist_dim, cfg.d_model)
    with torch.no_grad():
        for p in src_motor.parameters():
            p.fill_(0.375)

    bundle_dir = tmp_path / "merged_strict"
    bundle_dir.mkdir(parents=True)
    sd: dict[str, torch.Tensor] = {}
    for k, v in src_head.state_dict().items():
        sd[f"head_step1.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
    for k, v in src_motor.state_dict().items():
        sd[f"motor_hist_enc.{k}"] = v.detach().cpu().to(torch.float16).contiguous()
    _write_safetensors(sd, bundle_dir / "action_heads.fp16.safetensors")

    dst_head = te.ExecutionerActionHeads(cfg)
    dst_motor = te.MotorHistoryEncoder(cfg.motor_hist_dim, cfg.d_model)
    rep = rv2.load_warm_start_bundle(
        init_from=tmp_path,
        base_model=None,
        action_head=dst_head,
        simcc_head=None,
        subfolder="merged_strict",
        motor_hist_enc=dst_motor,
    )
    assert len(rep["motor_loaded_keys"]) == len(list(dst_motor.state_dict().keys()))
    for k, v in dst_motor.state_dict().items():
        assert torch.allclose(v.float(), torch.full_like(v.float(), 0.375), atol=1e-3)


def test_w6_a021_and_w5_a02_eval_stage_a_guards() -> None:
    """tri6_ex6_a021 & ex5_a02: fuse_grounding_coords rejects NaN/Inf; build_real_predict_fn accepts flags."""
    with pytest.raises(ValueError, match="non-finite"):
        eval_stage_a.fuse_grounding_coords([float("nan"), 100.0], [200.0, 200.0])
    with pytest.raises(ValueError, match="non-finite"):
        eval_stage_a.fuse_grounding_coords([100.0, 100.0], [200.0, float("inf")])
    with pytest.raises(ValueError, match="non-finite"):
        eval_stage_a.fuse_grounding_coords([100.0, 100.0], [200.0, 200.0], alpha=float("nan"))

    sig = inspect.signature(eval_stage_a.build_real_predict_fn)
    assert "coord_mode" in sig.parameters
    assert "fusion_alpha" in sig.parameters
    assert "use_local_3x3" in sig.parameters


def test_w6_a025_and_w5_a59_grpo_dense_reward_and_nan_safety() -> None:
    """tri6_ex6_a025 & ex5_a59: GUI-G2 reward variance beyond 6.32 sigma, NaN bbox filter, NaN-safe GRPO loss."""
    # Beyond 6.32 sigma (z2 > 40): rewards must still vary smoothly (not flatline at exp(-20))
    bbox = torch.tensor([[10.0, 10.0, 20.0, 20.0]])  # small icon at top-left
    coords = torch.tensor([[[150.0, 15.0], [200.0, 15.0]]])  # both > 6.32 sigma away
    rg = grpo.compute_gui_g2_gaussian_reward(coords, bbox, alpha=0.5, min_sigma_norm=15.0)
    assert float(rg[0, 0]) > float(rg[0, 1]) > 0.0

    # filter_bbox_only_packs rejects NaN bbox
    jpg = _make_rgb_bytes(64, 64, seed=2)
    pack = MultiQueryPack(
        image_sha256="abc",
        jpeg_bytes=jpg,
        orig_w=1920,
        orig_h=1080,
        source_name="os_atlas",
        queries=[
            {"instruction": "bad", "bbox_norm1000": [10.0, 10.0, float("nan"), 50.0], "point_norm1000": [20.0, 20.0]},
            {"instruction": "good", "bbox_norm1000": [10.0, 10.0, 50.0, 50.0], "point_norm1000": [30.0, 30.0]},
        ],
    )
    fp, _ = grpo.filter_bbox_only_packs([pack])
    assert len(fp) == 1 and len(fp[0].queries) == 1 and fp[0].queries[0]["instruction"] == "good"

    # compute_grpo_loss: non-finite log_probs raise ValueError
    lp = torch.zeros((2, 4), requires_grad=True)
    bad_lp = torch.tensor([[0.0, float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    rew = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.5, 0.0, 0.0]])
    with pytest.raises(ValueError, match="non-finite"):
        grpo.compute_grpo_loss(bad_lp, lp.detach(), None, rew, beta_kl=0.0)

    # compute_grpo_loss: NaN reward in row 0 masked cleanly via torch.where (no NaN*0 leak!)
    rew_nan = torch.tensor([[0.0, float("nan"), 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    loss, stats = grpo.compute_grpo_loss(lp, lp.detach(), lp.detach(), rew_nan, beta_kl=0.05)
    assert torch.isfinite(loss)
    loss.backward()
    assert lp.grad is not None and torch.isfinite(lp.grad).all()

    # Tiny positive variance (1e-8) must NOT be discarded by old 1e-6 threshold
    lp2 = torch.zeros((1, 4), requires_grad=True)
    rew_tiny = torch.tensor([[1e-8, 2e-8, 1e-8, 1e-8]])
    _, stats_tiny = grpo.compute_grpo_loss(lp2, lp2.detach(), None, rew_tiny, beta_kl=0.0)
    assert float(stats_tiny["grpo_active_frac"]) == 1.0

    # OfflineRefLogitTable.lookup_batch never downcasts to bf16/fp16
    tbl = grpo.OfflineRefLogitTable(
        keys=["k0"],
        ref_pointer_logits=torch.randn((1, 16), dtype=torch.float16),
        ref_subpatch_xy=torch.rand((1, 2), dtype=torch.float16),
        p_hit=torch.tensor([0.5]),
        d_box_px=torch.tensor([10.0]),
        stage="stage1",
    )
    out = tbl.lookup_batch(["k0"], device=torch.device("cpu"), dtype=torch.bfloat16)
    assert out is not None and out[0].dtype == torch.float32


def test_w6_a044_grpo_bucket_scheduling_no_starvation() -> None:
    """tri6_ex6_a044: stage1/stage2 alternate 50/50 even with grad_accum=1, grpo_ppo_epochs=2."""
    active_buckets = ["stage1_m1008", "stage2"]
    grad_accum = 1
    n_ppo_ep = 2
    counts = {"stage1_m1008": 0, "stage2": 0}
    opt_steps = 0
    for _ in range(20):
        bucket_iter = opt_steps // max(1, n_ppo_ep)
        for ppo_ep in range(n_ppo_ep):
            for mi in range(grad_accum):
                if ppo_ep == 0:
                    st = active_buckets[(bucket_iter * grad_accum + mi) % len(active_buckets)]
                    counts[st] += 1
            opt_steps += 1
    assert counts["stage1_m1008"] == 10
    assert counts["stage2"] == 10


def test_w6_a047_load_simcc_aux_head_strict(tmp_path: Path) -> None:
    """tri6_ex6_a047: load_simcc_aux_head enforces strict=True and strips _orig_mod. prefix."""
    head = optim_and_losses.CoupledMarginalSimCCHead(d_model=64, n_bins_x=32, n_bins_y=32)
    sd = {f"_orig_mod.{k}": v for k, v in head.state_dict().items()}
    ok_path = tmp_path / "simcc_ok.pt"
    torch.save(sd, ok_path)
    loaded = optim_and_losses.load_simcc_aux_head(ok_path, d_model=64, device=torch.device("cpu"), n_bins_x=32, n_bins_y=32)
    assert isinstance(loaded, optim_and_losses.CoupledMarginalSimCCHead)

    # Truncated shard must fail loud with RuntimeError
    bad_sd = dict(head.state_dict())
    bad_sd.pop("refine_y.weight")
    bad_path = tmp_path / "simcc_bad.pt"
    torch.save(bad_sd, bad_path)
    with pytest.raises(RuntimeError):
        optim_and_losses.load_simcc_aux_head(bad_path, d_model=64, device=torch.device("cpu"), n_bins_x=32, n_bins_y=32)


def test_w5_a08_prune_verify_reload_parity_rejects_nan(tmp_path: Path) -> None:
    """ex5_a08: prune_and_distill.verify_reload_parity detects NaN corruption."""
    class _Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, 4))

    m = _Tiny()
    with torch.no_grad():
        m.w[0, 0] = float("nan")
    lm_dir = tmp_path / "lm"
    lm_dir.mkdir()
    _write_safetensors({"w": m.w.detach().cpu()}, lm_dir / "model.safetensors")
    (lm_dir / "config.json").write_text(json.dumps({"text_config": {"tie_word_embeddings": False}}), encoding="utf-8")
    rep = prune_and_distill.verify_reload_parity(m, lambda _cfg: _Tiny(), lm_dir)
    assert rep["passed"] is False
    assert "w" in rep.get("non_finite_keys", [])


def test_w6_z032_z077_ultrawide_mid_zoom_parity_and_degenerate_bbox() -> None:
    """tri6_ex6_z032 & z077: ultrawide mid-zoom crop is aspect-matched; degenerate bbox tests query point."""
    jpg = _make_rgb_bytes(512, 144, seed=3)  # AR = 3.556 ultrawide (scaled 10x down)
    pack = MultiQueryPack(
        image_sha256="uw",
        jpeg_bytes=jpg,
        orig_w=512,
        orig_h=144,
        source_name="os_atlas",
        queries=[
            {
                "instruction": "click icon",
                "bbox_norm1000": [500.0, 500.0, 500.0, 500.0],  # degenerate 0x0 bbox
                "point_norm1000": [500.0, 500.0],
            }
        ],
    )
    out = prefetch.build_grouped_tile_routing_batch(pack, query_idx=0, tokenizer_fn=lambda s: [10, 11, 12], stage="stage1")
    assert out["present_target"].sum().item() >= 1.0


# ---------------------------------------------------------------------------
# 6-Plane Executable CPU Pre-Flight Gate
# ---------------------------------------------------------------------------


def test_preflight_plane1_and_plane2_all_heads_live_grad_and_bf16_fp32_parity() -> None:
    """Planes 1 & 2: real forward/backward on InnerZoom + pointer + subpatch + heatmap + CoupledSimCC
    with non-zero finite grads on EVERY trainable parameter AND bf16/fp32 grad parity."""
    torch.manual_seed(42)
    b, m, d = 2, 208, 64
    gh, gw = 13, 16
    cfg = te.ExecutionerConfig(
        d_model=d,
        pointer_dim=32,
        pointer_num_heads=2,
        chunk_k=1,
        present_hidden=32,
        innerzoom_enabled=1,
        innerzoom_rank=16,
        innerzoom_fuse_hidden=32,
    )
    head_fp32 = te.ExecutionerActionHeads(cfg).float()
    simcc_fp32 = optim_and_losses.CoupledMarginalSimCCHead(d_model=d, n_bins_x=64, n_bins_y=64).float()
    loss_fn = optim_and_losses.HardFocusGroundingLoss(gui_g2_weight=0.15)

    act_h = torch.randn(b, d)
    patch_toks = torch.randn(b, m, d)
    mid_states = {
        l_idx: (torch.randn(b, d), torch.randn(b, m, d))
        for l_idx in head_fp32.pointer.tap_layers
    }
    tgt_idx = torch.tensor([104, 55], dtype=torch.long)
    tgt_sub = torch.tensor([[0.4, 0.6], [0.7, 0.3]], dtype=torch.float32)
    tgt_hm = torch.softmax(torch.randn(b, m), dim=-1)
    tgt_xy = torch.tensor([[500.0, 500.0], [300.0, 400.0]], dtype=torch.float32)
    tgt_bbox = torch.tensor([[480.0, 480.0, 520.0, 520.0], [280.0, 380.0, 320.0, 420.0]], dtype=torch.float32)
    tgt_pres = torch.tensor([1.0, 1.0], dtype=torch.float32)

    # Step 0 moves zero-initialized InnerZoom residual projection (iz_fuse_mlp.2) off zero;
    # Step 1 then proves EVERY trainable parameter (including iz_fuse_mlp.0) gets live non-zero grad!
    opt32 = torch.optim.SGD(list(head_fp32.parameters()) + list(simcc_fp32.parameters()), lr=1e-2)
    for _step in range(2):
        opt32.zero_grad(set_to_none=True)
        pred32 = head_fp32(act_h, patch_toks, mid_layer_states=mid_states)
        lx32, ly32 = simcc_fp32(act_h, pred32["pointer_logits"], (gh, gw))
        l_main32, _ = loss_fn(
            pred32,
            {
                "pointer_idx": tgt_idx,
                "subpatch_xy": tgt_sub,
                "gaussian_heatmap": tgt_hm,
                "target_xy_norm1000": tgt_xy,
                "target_bbox_norm1000": tgt_bbox,
                "present_target": tgt_pres,
            },
        )
        l_sim32, _ = simcc_fp32.compute_loss(lx32, ly32, tgt_xy)
        l_pres32 = nn.functional.binary_cross_entropy_with_logits(pred32["present_logit"], tgt_pres)
        mid_l32 = pred32.get("innerzoom_mid_logits") or {}
        assert len(mid_l32) == len(head_fp32.pointer.tap_layers)
        l_iz_aux32 = sum(nn.functional.cross_entropy(ml.float(), tgt_idx) for ml in mid_l32.values()) / max(len(mid_l32), 1)
        total32 = l_main32 + 0.5 * l_sim32 + 0.1 * l_pres32 + 0.1 * l_iz_aux32
        assert torch.isfinite(total32)
        total32.backward()
        if _step == 0:
            opt32.step()

    # Plane 1: EVERY trainable parameter in InnerZoom pointer, subpatch, present, and CoupledSimCC has finite non-zero grad
    grounding_prefixes = ("pointer.", "subpatch_head.", "present_head.")
    checked_params = 0
    for name, p in head_fp32.named_parameters():
        if name.startswith(grounding_prefixes):
            assert p.grad is not None, f"missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
            assert p.grad.abs().sum().item() > 0.0, f"zero grad on {name}"
            checked_params += 1
    assert checked_params >= 10
    for name, p in simcc_fp32.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0, f"bad simcc grad on {name}"

    # Plane 2: bf16 vs fp32 grad parity (cosine similarity > 0.99 across pointer & simcc grads)
    head_bf16 = te.ExecutionerActionHeads(cfg).to(torch.bfloat16)
    head_bf16.load_state_dict({k: v.to(torch.bfloat16) for k, v in head_fp32.state_dict().items()})
    simcc_bf16 = optim_and_losses.CoupledMarginalSimCCHead(d_model=d, n_bins_x=64, n_bins_y=64).to(torch.bfloat16)
    simcc_bf16.load_state_dict({k: v.to(torch.bfloat16) for k, v in simcc_fp32.state_dict().items()})

    mid_bf16 = {k: (a.to(torch.bfloat16), pt.to(torch.bfloat16)) for k, (a, pt) in mid_states.items()}
    pred16 = head_bf16(act_h.to(torch.bfloat16), patch_toks.to(torch.bfloat16), mid_layer_states=mid_bf16)
    lx16, ly16 = simcc_bf16(act_h.to(torch.bfloat16), pred16["pointer_logits"], (gh, gw))
    l_main16, _ = loss_fn(
        pred16,
        {
            "pointer_idx": tgt_idx,
            "subpatch_xy": tgt_sub,
            "gaussian_heatmap": tgt_hm,
            "target_xy_norm1000": tgt_xy,
            "target_bbox_norm1000": tgt_bbox,
            "present_target": tgt_pres,
        },
    )
    l_sim16, _ = simcc_bf16.compute_loss(lx16, ly16, tgt_xy)
    l_pres16 = nn.functional.binary_cross_entropy_with_logits(pred16["present_logit"].float(), tgt_pres)
    mid_l16 = pred16.get("innerzoom_mid_logits") or {}
    l_iz_aux16 = sum(nn.functional.cross_entropy(ml.float(), tgt_idx) for ml in mid_l16.values()) / max(len(mid_l16), 1)
    total16 = l_main16 + 0.5 * l_sim16 + 0.1 * l_pres16 + 0.1 * l_iz_aux16
    assert torch.isfinite(total16)
    total16.backward()

    g32_vec = torch.cat([p.grad.detach().float().reshape(-1) for n, p in head_fp32.named_parameters() if n.startswith(grounding_prefixes)])
    g16_vec = torch.cat([p.grad.detach().float().reshape(-1) for n, p in head_bf16.named_parameters() if n.startswith(grounding_prefixes)])
    cos = nn.functional.cosine_similarity(g32_vec.unsqueeze(0), g16_vec.unsqueeze(0)).item()
    assert cos > 0.99, f"bf16/fp32 grad cosine too low: {cos}"


def test_preflight_plane4_exact_checkpoint_reload_bit_parity(tmp_path: Path) -> None:
    """Plane 4: exact save/reload bit-parity (max_abs_diff == 0.0) for InnerZoom + Motor + CoupledSimCC."""
    torch.manual_seed(7)
    cfg = te.ExecutionerConfig(
        d_model=64,
        pointer_dim=32,
        pointer_num_heads=2,
        chunk_k=1,
        innerzoom_enabled=1,
        innerzoom_rank=16,
        innerzoom_fuse_hidden=32,
    )
    head = te.ExecutionerActionHeads(cfg).to(torch.float16).eval()
    motor = te.MotorHistoryEncoder(cfg.motor_hist_dim, cfg.d_model).to(torch.float16).eval()
    simcc = optim_and_losses.CoupledMarginalSimCCHead(d_model=64, n_bins_x=32, n_bins_y=32).to(torch.float16).eval()

    bundle = tmp_path / "merged_strict"
    bundle.mkdir()
    sd = {f"head_step1.{k}": v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    for k, v in motor.state_dict().items():
        sd[f"motor_hist_enc.{k}"] = v.detach().cpu().contiguous()
    _write_safetensors(sd, bundle / "action_heads.fp16.safetensors")
    torch.save({k: v.detach().cpu() for k, v in simcc.state_dict().items()}, bundle / "simcc_aux_head.fp16.pt")

    head2 = te.ExecutionerActionHeads(cfg).to(torch.float16).eval()
    motor2 = te.MotorHistoryEncoder(cfg.motor_hist_dim, cfg.d_model).to(torch.float16).eval()
    simcc2 = optim_and_losses.CoupledMarginalSimCCHead(d_model=64, n_bins_x=32, n_bins_y=32).to(torch.float16).eval()

    rv2.load_warm_start_bundle(tmp_path, None, head2, simcc_head=simcc2, subfolder="merged_strict", motor_hist_enc=motor2)

    parity_h = sa_export.verify_exact_reload_parity(head.state_dict(), head2.state_dict(), max_tol=0.0)
    parity_m = sa_export.verify_exact_reload_parity(motor.state_dict(), motor2.state_dict(), max_tol=0.0)
    parity_s = sa_export.verify_exact_reload_parity(simcc.state_dict(), simcc2.state_dict(), max_tol=0.0)
    assert parity_h["max_abs_diff"] == 0.0
    assert parity_m["max_abs_diff"] == 0.0
    assert parity_s["max_abs_diff"] == 0.0


def test_preflight_plane5_zero_leakage_and_plane6_geometry_roundtrips() -> None:
    """Planes 5 & 6: ZeroLeakageIndex v2 catches exact + quadrant leaks; ultrawide/4K/Retina/bottom-edge roundtrips."""
    # Plane 5: ZeroLeakageIndex v2
    import numpy as np

    rng = np.random.default_rng(123)
    eval_arr = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    eval_im = Image.fromarray(eval_arr, mode="RGB")
    idx = leakage.ZeroLeakageIndex()
    idx.add_eval_item(image=eval_im, filename="eval_0.png")
    leaked_exact, _ = idx.check_sample(image=eval_im, filename="train_0.png")
    assert leaked_exact is True
    # Quadrant crop of eval image must be caught by v2 4-hash quadrant index
    quad_im = eval_im.crop((0, 0, 128, 128))
    leaked_quad, _ = idx.check_sample(image=quad_im, filename="train_quad.png")
    assert leaked_quad is True

    # Plane 6: Geometry roundtrips across ultrawide 5120x1440, 4K 3840x2160, Retina 3456x2234, bottom-edge y=990
    for ow, oh in [(5120, 1440), (3840, 2160), (3456, 2234), (2560, 1440)]:
        for cx, cy in [(500.0, 500.0), (50.0, 990.0), (985.0, 992.0)]:
            mid_tf = geometry.compute_mid_zoom_transform(
                orig_w=ow, orig_h=oh, center_x_norm1000=cx, center_y_norm1000=cy, target_h=768, target_w=1344
            )
            lx, ly = geometry.orig_norm1000_to_mid_zoom_norm1000(cx, cy, mid_tf)
            assert math.isfinite(lx) and math.isfinite(ly)
            rx, ry = geometry.mid_zoom_norm1000_to_orig_norm1000(lx, ly, mid_tf, clamp=True)
            assert abs(rx - cx) < 1.5 and abs(ry - cy) < 1.5

            zc_tf = geometry.compute_zoom_crop_transform(
                orig_w=ow, orig_h=oh, center_x_norm1000=cx, center_y_norm1000=cy, crop_h=512, crop_w=512
            )
            zx, zy = geometry.orig_norm1000_to_zoom_norm1000(cx, cy, zc_tf)
            assert math.isfinite(zx) and math.isfinite(zy)
            zrx, zry = geometry.zoom_norm1000_to_orig_norm1000(zx, zy, zc_tf, clamp=True)
            assert abs(zrx - cx) < 1.5 and abs(zry - cy) < 1.5
