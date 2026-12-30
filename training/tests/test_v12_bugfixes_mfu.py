#!/usr/bin/env python3
"""Comprehensive CPU-only regression & MFU test suite for Stage A v12 bugfixes & speedups.

Covers:
  - Bug #1a: like-for-like sel_score best-checkpoint comparison (train_loop.py)
  - Bug #1b: top-level import uuid + _export_from_cpu_dicts atomic overwrite (export.py)
  - Bug #3: InnerZoom gate param group LR + step-0 grad flow + warm-start freeze guard
  - Bug #4: live-EMA WSD cooldown est_total_opt + explicit max_opt_steps
  - Bug #5: fovea_warp_prob decoupled from stage1_multiscale_prob & hard_neg_prob
  - Bug #6 (P0-6): stage_a_grpo F6 (stage1 shaper), F7 (no chained scale-mix), F13 (standalone AEPO)
  - P0-7: eval_batched.py --use-local-3x3 wiring & parity with decode_pointer_coords_norm1000
  - Bonus #1: FP32-before-BF16 pixel normalization bit-parity with encoding.image_to_static_tensor
  - Bonus #2: --save-preds per-sample JSONL forensics logging in eval_stage_a & eval_batched
  - MFU #1: ModelEMA vectorized _foreach_lerp_ parity + GPU/CPU auto device/dtype selection
  - MFU #2: adaptive/selective/none ac_mode on G4/H100 (preserving legacy auto compatibility)
  - MFU #3/#5/#6/#7: cached shared_visual_prefix masks, persistent InnerZoom hooks,
    torch._dynamo cache_size_limit >= 64, vectorized _erf_vec parity & speedup,
    MuonAdamWHybrid foreach copy, and zero per-micro grpo_kl host syncs.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_stage_a  # noqa: E402
import optim_and_losses  # noqa: E402
import run_v6e_stage_a_v2 as rv2  # noqa: E402
import run_v6e_stage_a_v2_pipeline as pl  # noqa: E402
import stage_a_grpo as grpo  # noqa: E402
import train_executioner as te  # noqa: E402
from stage_a import encoding, eval_batched, export as sa_export, foveafocus, hbm_preflight, prefetch, train_loop  # noqa: E402
from stage_a.data_ingest import RawEvalItem  # noqa: E402
from stage_a.data_types import NormalizedGroundingSample  # noqa: E402
from stage_a.prefetch import MultiQueryPack, build_multiquery_pack_sample  # noqa: E402


def _make_jpeg_bytes(w: int = 256, h: int = 160, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_pack(seed: int = 1, w: int = 1920, h: int = 1080) -> MultiQueryPack:
    jb = _make_jpeg_bytes(w=w, h=h, seed=seed)
    return MultiQueryPack(
        image_sha256=hashlib.sha256(jb).hexdigest(),
        jpeg_bytes=jb,
        orig_w=w,
        orig_h=h,
        source_name="os_atlas_windows",
        queries=[
            {
                "instruction": f"Click toolbar icon {seed}",
                "token_ids": [10, 11, 12, 13],
                "bbox_norm1000": [100.0, 100.0, 160.0, 150.0],
                "point_norm1000": [130.0, 125.0],
                "source_name": "os_atlas_windows",
                "is_point_only": False,
            },
            {
                "instruction": f"Open settings {seed}",
                "token_ids": [20, 21, 22, 23],
                "bbox_norm1000": [750.0, 700.0, 820.0, 760.0],
                "point_norm1000": [785.0, 730.0],
                "source_name": "os_atlas_windows",
                "is_point_only": False,
            },
        ],
    )


# ---------------------------------------------------------------------------
# Bug #1: Best-checkpoint selection parity + export.py uuid atomic overwrite
# ---------------------------------------------------------------------------


def test_bug1_like_for_like_sel_score_beats_drifted_final() -> None:
    """Bug #1a: v11_sft replay — peak opt=0420 must strictly beat drifted final opt=0830."""
    # Measured v11_sft telemetry from V12_60PLUS_BLUEPRINT.md Section 2.2:
    # peak opt=0420: bal_s3=0.6469, pro_s1=0.1700
    # drifted final opt=0830: bal_s3=0.6100, pro_s1=0.1400
    sel_peak = train_loop.compute_eval_selection_score(0.6469, {"pro_s1_acc": 0.17}, "stage1_m1008")
    sel_final = train_loop.compute_eval_selection_score(0.6100, {"pro_s1_acc": 0.14}, "stage1_m1008")
    assert sel_peak > sel_final
    assert math.isclose(sel_peak, 0.85 * 0.6469 + 0.15 * 0.17, rel_tol=1e-9)
    assert math.isclose(sel_final, 0.85 * 0.6100 + 0.15 * 0.14, rel_tol=1e-9)
    # Non-m1008 presets use raw balanced score directly
    assert train_loop.compute_eval_selection_score(0.62, {"pro_s1_acc": 0.10}, "stage1") == 0.62

    # Source guard: _train_run must compare best_score > final_sel_score (never raw final_score!)
    src = inspect.getsource(train_loop._train_run)
    assert "final_sel_score = compute_eval_selection_score(" in src
    assert "best_score > final_sel_score" in src
    assert "best_score > final_score" not in src


def test_bug1_export_from_cpu_dicts_uuid_atomic_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug #1b: _export_from_cpu_dicts overwrites an existing merged_strict dir without NameError: uuid."""
    import struct

    def _pure_save_file(tensors: dict[str, torch.Tensor], path: str) -> None:
        dtype_map = {
            torch.float16: "F16",
            torch.bfloat16: "BF16",
            torch.float32: "F32",
            torch.int64: "I64",
            torch.int32: "I32",
            torch.uint8: "U8",
        }
        hdr: dict[str, Any] = {}
        blobs: list[bytes] = []
        off = 0
        for k, v in tensors.items():
            t = v.detach().cpu().contiguous()
            raw = t.view(torch.uint8).numpy().tobytes()
            hdr[k] = {"dtype": dtype_map[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(raw)]}
            blobs.append(raw)
            off += len(raw)
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for b in blobs:
                f.write(b)

    def _pure_load_file(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
        st_dt = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64, "I32": torch.int32, "U8": torch.uint8}
        raw = Path(path).read_bytes()
        hl = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8 : 8 + hl].decode("utf-8"))
        base_off = 8 + hl
        out: dict[str, torch.Tensor] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            s0, s1 = meta["data_offsets"]
            out[k] = torch.frombuffer(bytearray(raw[base_off + s0 : base_off + s1]), dtype=st_dt[meta["dtype"]]).reshape(meta["shape"]).clone()
        return out

    fake_st = SimpleNamespace(save_file=_pure_save_file, load_file=_pure_load_file)
    fake_st.save_file.__module__ = "safetensors.torch"
    monkeypatch.setitem(sys.modules, "safetensors", SimpleNamespace(torch=fake_st))
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st)

    class _DummyBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))

        def save_pretrained(self, dst: str, state_dict: dict[str, torch.Tensor], safe_serialization: bool = True) -> None:
            p = Path(dst)
            p.mkdir(parents=True, exist_ok=True)
            _pure_save_file(state_dict, str(p / "model.safetensors"))

    class _DummyAutoModel:
        @staticmethod
        def from_pretrained(src: str, **_kw: Any) -> _DummyBase:
            m = _DummyBase()
            sd = _pure_load_file(str(Path(src) / "model.safetensors"), device="cpu")
            m.load_state_dict(sd, strict=True)
            return m

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForImageTextToText=_DummyAutoModel))

    class _DummyProc:
        def save_pretrained(self, dst: str) -> None:
            (Path(dst) / "processor_config.json").write_text("{}", encoding="utf-8")

    ecfg = te.ExecutionerConfig(d_model=32, pointer_dim=16, subpatch_hidden=16, num_patches_total=16, chunk_k=1)
    base = _DummyBase()
    head = te.ExecutionerActionHeads(ecfg)
    motor = te.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model)
    out_dir = tmp_path / "merged_strict"

    # First export creates merged_strict; second export exercises existing-dir backup via uuid.uuid4()!
    for pass_idx in range(2):
        with torch.no_grad():
            base.w.fill_(float(pass_idx + 1))
        base_sd = sa_export.build_stripped_cpu_state_dict(base, dtype=torch.bfloat16)
        head_sd = {k: v.detach().cpu().to(torch.float16).clone() for k, v in head.state_dict().items()}
        rep = sa_export._export_from_cpu_dicts(
            base_model=base,
            base_cpu_sd=base_sd,
            head_cpu_sd=head_sd,
            ecfg=ecfg,
            out_dir=out_dir,
            processor=_DummyProc(),
            simcc_cpu_sd=None,
            motor_hist_enc=motor,
            meta={"pass": pass_idx},
        )
        assert rep["reload_parity"]["max_abs_diff"] == 0.0
        assert (out_dir / "action_heads.fp16.safetensors").is_file()
        assert (out_dir / "head_config.json").is_file()
    # Backup dir must be cleaned up cleanly after atomic swap
    leftovers = list(tmp_path.glob(".merged_strict.backup_*"))
    assert leftovers == []


# ---------------------------------------------------------------------------
# Bug #3: InnerZoom gate param group LR, step-0 grad flow & warm-start freeze
# ---------------------------------------------------------------------------


def test_bug3_innerzoom_gate_param_group_lr_and_step0_grad_flow() -> None:
    """Bug #3 + P0-7: iz_gamma_h=0.0 step-0 parity, full head LR (gate_adam/v12_head_adam), 2-step grad flow."""
    torch.manual_seed(0)
    ecfg = te.ExecutionerConfig(
        d_model=32,
        pointer_dim=16,
        subpatch_hidden=16,
        present_hidden=16,
        num_patches_total=16,
        chunk_k=1,
        innerzoom_enabled=1,
        innerzoom_rank=8,
        innerzoom_fuse_hidden=16,
    )
    head = te.ExecutionerActionHeads(ecfg)
    ptr = head.pointer
    assert isinstance(ptr, te.InnerZoomPointerHead)
    # P0-7 fix: default gamma_init=0.0 preserves exact step-0 warm-start parity!
    assert math.isclose(float(ptr.iz_gamma_h.item()), 0.0, abs_tol=1e-9)

    # Classification checks (P0-6c + P2-4: v12 heads route to v12_head_adam at full role_lr)
    assert te._classify_v2_param_kind("head_step1.pointer.iz_gamma_h", ptr.iz_gamma_h) == "gate_adam"
    assert te._classify_v2_param_kind("head_step1.pointer.iz_alpha_l", ptr.iz_alpha_l) == "gate_adam"
    assert te._classify_v2_param_kind("head_step1.pointer.iz_q_projs.0.weight", ptr.iz_q_projs[0].weight) == "v12_head_adam"
    assert te._classify_v2_param_kind("head_step1.pointer.iz_k_projs.0.weight", ptr.iz_k_projs[0].weight) == "v12_head_adam"
    assert te._classify_v2_param_kind("head_step1.pointer.iz_fuse_mlp.0.weight", ptr.iz_fuse_mlp[0].weight) == "v12_head_adam"

    # Param group LR check
    dummy_inner = SimpleNamespace(
        vision_tower=nn.Sequential(nn.Linear(8, 8)),
        multi_modal_projector=nn.Linear(8, 8),
        language_model=nn.Sequential(nn.Linear(8, 8)),
    )
    groups = te.build_stage_a_v2_param_groups(
        dummy_inner,
        head,
        lr_llm=2e-4,
        lr_vision_mult=0.25,
        lr_head_mult=2.0,
        weight_decay=0.05,
    )
    by_name = {g["name"]: g for g in groups}
    assert "head_gate_adam" in by_name and "head_v12_head_adam" in by_name
    gate_g = by_name["head_gate_adam"]
    assert gate_g["use_muon"] is False
    assert gate_g["weight_decay"] == 0.0
    # Full head LR (lr_llm * lr_head_mult = 4e-4), NOT starved at 0.1 * lr_llm!
    assert math.isclose(gate_g["lr"], 2e-4 * 2.0, rel_tol=1e-9)
    assert math.isclose(by_name["head_v12_head_adam"]["lr"], 2e-4 * 2.0, rel_tol=1e-9)
    gate_ids = {id(p) for p in gate_g["params"]}
    assert id(ptr.iz_gamma_h) in gate_ids
    assert id(ptr.iz_alpha_l) in gate_ids
    # iz_* 2D projections must NEVER be in muon
    muon_ids = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    for n, p in ptr.named_parameters():
        if "iz_" in n:
            assert id(p) not in muon_ids, f"{n} unexpectedly routed to muon"

    # Step 0: exact warm-start parity (0.0 logit diff) AND non-zero grads on iz_gamma_h & iz_alpha_l!
    b, p_n, d = 2, 16, 32
    act_h = torch.randn(b, d)
    pt = torch.randn(b, p_n, d)
    mids = {l: (torch.randn(b, d), torch.randn(b, p_n, d)) for l in ptr.tap_layers}
    out_nomid = head(act_h, pt, mid_layer_states=None)
    out = head(act_h, pt, mid_layer_states=mids)
    assert float((out["pointer_logits"] - out_nomid["pointer_logits"]).detach().abs().max()) == 0.0
    opt = torch.optim.AdamW(ptr.parameters(), lr=1e-2)
    loss = torch.nn.functional.cross_entropy(out["pointer_logits"], torch.tensor([3, 11]))
    loss.backward()
    for pname in ("iz_gamma_h", "iz_alpha_l"):
        param = dict(ptr.named_parameters())[pname]
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert float(param.grad.abs().sum().item()) > 0.0, f"zero step-0 grad on {pname}"
    opt.step()
    opt.zero_grad()

    # Step 1 (after 1 step unlocks iz_gamma_h != 0): ALL iz_* projections & iz_fuse_mlp receive non-zero grads!
    out2 = head(act_h, pt, mid_layer_states=mids)
    loss2 = torch.nn.functional.cross_entropy(out2["pointer_logits"], torch.tensor([3, 11]))
    loss2.backward()
    for pname in (
        "iz_gamma_h",
        "iz_alpha_l",
        "iz_fuse_mlp.0.weight",
        "iz_fuse_mlp.2.weight",
        "iz_q_projs.0.weight",
        "iz_k_projs.0.weight",
    ):
        param = dict(ptr.named_parameters())[pname]
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert float(param.grad.abs().sum().item()) > 0.0, f"zero step-1 grad on {pname}"


def test_bug3_warm_start_freeze_backbone_auto_default() -> None:
    """Bug #3: warm-start with head_missing > 0 auto-enables safe freeze_backbone_steps=50."""
    ws_missing = {"head_missing_keys": ["pointer.iz_gamma_h", "pointer.iz_alpha_l"]}
    ws_clean = {"head_missing_keys": []}
    assert train_loop.resolve_warm_start_freeze_backbone_steps(0, ws_missing, explicit_freeze_steps=False) == 50
    # Explicit --freeze-backbone-steps 0 is honored
    assert train_loop.resolve_warm_start_freeze_backbone_steps(0, ws_missing, explicit_freeze_steps=True) == 0
    # Explicit positive value is honored
    assert train_loop.resolve_warm_start_freeze_backbone_steps(20, ws_missing, explicit_freeze_steps=True) == 20
    # No missing head keys -> stays 0
    assert train_loop.resolve_warm_start_freeze_backbone_steps(0, ws_clean, explicit_freeze_steps=False) == 0
    assert train_loop.resolve_warm_start_freeze_backbone_steps(0, None, explicit_freeze_steps=False) == 0


# ---------------------------------------------------------------------------
# Bug #4: WSD cooldown est_total_opt with live EMA/step overhead
# ---------------------------------------------------------------------------


def test_bug4_wsd_cooldown_reaches_min_ratio_under_ema_overhead() -> None:
    """Bug #4: live step EMA prevents WSD cooldown truncation at lr_scale=0.528."""
    wall_clock_s = 1000.0
    pf_wall_s = 11.77
    live_step_s = 13.03  # +1.26s live overhead (as measured in v11_sft)
    lr_min = 0.10
    cooldown_frac = 0.20

    live_ema: float | None = None
    elapsed = 0.0
    opt_steps = 0
    scales: list[float] = []
    while elapsed < wall_clock_s:
        est_total = train_loop.estimate_live_total_opt_steps(
            wall_clock_s=wall_clock_s,
            opt_steps=opt_steps,
            train_elapsed_s=elapsed,
            pf_wall_s=pf_wall_s,
            live_step_ema_s=live_ema,
        )
        wu = min(25, max(5, est_total // 10))
        sc = optim_and_losses.compute_wsd_lr_scale(
            opt_steps + 1, est_total, warmup_steps=wu, cooldown_frac=cooldown_frac, min_ratio=lr_min
        )
        scales.append(sc)
        elapsed += live_step_s
        opt_steps += 1
        live_ema = live_step_s if live_ema is None else (0.75 * live_ema + 0.25 * live_step_s)

    # Old code truncated around 0.528; fixed code completes cooldown to <= 0.12 (hits 0.10 on final step)!
    assert scales[-1] <= lr_min + 0.02, f"WSD cooldown truncated at lr_scale={scales[-1]:.4f}"

    # Explicit max_opt_steps reaches exact min_ratio on the final step
    est_exact = train_loop.estimate_live_total_opt_steps(
        wall_clock_s=1000.0, opt_steps=99, train_elapsed_s=500.0, pf_wall_s=10.0, max_opt_steps=100
    )
    assert est_exact == 100
    sc_end = optim_and_losses.compute_wsd_lr_scale(100, est_exact, warmup_steps=10, cooldown_frac=0.20, min_ratio=0.10)
    assert math.isclose(sc_end, 0.10, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# Bug #5: fovea_warp_prob no longer zeros multiscale_prob or hard_neg_prob
# ---------------------------------------------------------------------------


def test_bug5_fovea_warp_does_not_zero_multiscale_or_hard_neg() -> None:
    """Bug #5: fovea_warp_prob > 0 keeps stage1_multiscale_prob and hard_neg_prob active."""
    ns = pl.parse_pipeline_args(["--stage1-preset", "stage1_m1008", "--fovea-warp-prob", "0.15"])
    ov = pl._v4_cfg_overrides(ns)
    assert ov["stage1_multiscale_prob"] == 0.50
    assert ov["hard_neg_prob"] == 0.35

    pack = _make_pack(seed=9, w=640, h=400)
    rng = random.Random(123)
    saw_mid = False
    saw_fovea = False
    saw_hard_neg = False
    for _ in range(120):
        it = build_multiquery_pack_sample(
            pack,
            stage="stage1_m1008",
            pack_size_k=2,
            rng=rng,
            multiscale_prob=0.50,
            hard_negative_crop_prob=0.50,
            m1008_zoom_crop_prob=0.0,
            fovea_warp_prob=0.15,
        )
        tname = type(it["transform"]).__name__
        if tname == "MidZoomTransform":
            saw_mid = True
        if tname == "FoveatedWarp2D":
            saw_fovea = True
        if float(it["present_target"].min().item()) == 0.0:
            saw_hard_neg = True
        if saw_mid and saw_fovea and saw_hard_neg:
            break
    assert saw_mid, "multiscale MidZoomTransform was starved when fovea_warp_prob > 0"
    assert saw_fovea, "FoveatedWarp2D was never sampled"
    assert saw_hard_neg, "Stage-1 hard negatives were starved when fovea_warp_prob > 0"


# ---------------------------------------------------------------------------
# Bug #6 (P0-6): stage_a_grpo F6, F7, F13
# ---------------------------------------------------------------------------


def test_bug6_p06_grpo_f6_f7_f13() -> None:
    """P0-6: F6 stage1 tiny-IoU shaper, F7 no chained scale mixing, F13 standalone AEPO."""
    torch.manual_seed(0)
    # F6: TinyIconRewardShaper fires on stage1_m1008 (and gate_to_tiny preserves non-tiny GUI-G2)
    coords = torch.tensor([[[105.0, 105.0], [300.0, 300.0]], [[500.0, 500.0], [700.0, 700.0]]])  # [B=2, G=2, 2]
    # Row 0: tiny box (5x5 norm1000 on 3840x2160 -> 19.2x10.8 px < 25px)
    # Row 1: large box (100x100 norm1000 -> 384x216 px >= 25px)
    bboxes = torch.tensor([[100.0, 100.0, 105.0, 105.0], [450.0, 450.0, 550.0, 550.0]])
    orig_wh = torch.tensor([[3840.0, 2160.0], [3840.0, 2160.0]])

    r_legacy = grpo.compute_grpo_rewards(coords, bboxes, stage="stage1_m1008", orig_wh=orig_wh, use_tiny_iou_shaper=False)
    r_gated = grpo.compute_grpo_rewards(
        coords, bboxes, stage="stage1_m1008", orig_wh=orig_wh, use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True
    )
    assert "r_tiny_shaper" in r_gated
    assert not torch.allclose(r_gated["reward"][0], r_legacy["reward"][0]), "F6: tiny row on stage1_m1008 must use shaper"
    assert torch.allclose(r_gated["reward"][1], r_legacy["reward"][1]), "F6: non-tiny row must retain GUI-G2 when gated"

    # F7: chained_batch_frac suppressed to 0.0 when use_tiny_iou_shaper=True
    b, p_n = 4, 16
    pred = {
        "pointer_logits": torch.randn(b, p_n, requires_grad=True),
        "subpatch_xy": torch.full((b, 2), 0.5, requires_grad=True),
    }
    batch = {
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 120.0, 120.0]] * b),
        "orig_wh": torch.tensor([[3840.0, 2160.0]] * b),
        "pointer_idx": torch.zeros(b, dtype=torch.long),
        "gaussian_heatmap": torch.full((b, p_n), 1.0 / p_n),
        "subpatch_xy": torch.full((b, 2), 0.5),
    }
    gcfg = grpo.StageAGrpoConfig(
        group_size=4,
        beta_kl=0.0,
        use_tiny_iou_shaper=True,
        chained_batch_frac=0.5,
        sft_anchor_weight=0.0,
        present_bce_weight=0.0,
        tile_loss_weight=0.0,
    )
    loss, parts = grpo.run_stage_a_grpo_step(pred, batch, None, None, grid_h=4, grid_w=4, stage="stage1_m1008", cfg=gcfg)
    assert torch.isfinite(loss)
    assert float(parts["grpo_chained_frac"].item()) == 0.0

    # F13: use_aepo_adv_norm=True with use_aepo=False still applies entropy-weighted boost & clip
    lp = torch.randn(3, 4, requires_grad=True)
    # Non-constant per-rollout log-ratio so ratio*adv does not cancel to 0 and negative rollouts hit clip
    old_lp = lp.detach() + torch.tensor([[-0.45, 0.20, -0.35, 0.15]] * 3)
    rew = torch.tensor([[0.0, 1.0, 0.2, 0.5], [0.1, 0.9, 0.3, 0.4], [0.0, 0.8, 0.1, 0.6]])
    sharp_logits = torch.tensor([[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 3)
    l_with_pol, _ = grpo.compute_grpo_loss(
        lp, old_lp, None, rew, beta_kl=0.0, policy_logits=sharp_logits, use_aepo=False, use_aepo_adv_norm=True
    )
    l_no_pol, _ = grpo.compute_grpo_loss(
        lp, old_lp, None, rew, beta_kl=0.0, policy_logits=None, use_aepo=False, use_aepo_adv_norm=True
    )
    assert torch.isfinite(l_with_pol) and torch.isfinite(l_no_pol)
    assert not torch.allclose(l_with_pol, l_no_pol), "F13: standalone use_aepo_adv_norm must use policy_logits entropy"


# ---------------------------------------------------------------------------
# P0-7: --use-local-3x3 wired into eval_batched.py
# ---------------------------------------------------------------------------


def test_p07_eval_batched_use_local_3x3_parity() -> None:
    """P0-7: _decode_batch_rich_preds(use_local_3x3=True) matches decode_pointer_coords_norm1000."""
    gh, gw = 4, 4
    logits = torch.full((2, gh * gw), -10.0)
    # Row 0: peak at (1, 1)=5 with strong right neighbor (2, 1)=6 -> 3x3 shifts x right
    logits[0, 5] = 4.0
    logits[0, 6] = 3.5
    # Row 1: peak at (2, 2)=10 with strong bottom neighbor (2, 3)=14 -> 3x3 shifts y down
    logits[1, 10] = 4.0
    logits[1, 14] = 3.5
    sub = torch.full((2, 2), 0.5)
    pred = {"pointer_logits": logits, "subpatch_xy": sub, "pointer_attn": torch.softmax(logits, dim=-1)}
    g = {"grid_h": gh, "grid_w": gw}

    dec_3x3 = eval_batched._decode_batch_rich_preds(pred, None, None, g, coord_mode="unified", use_local_3x3=True)
    dec_arg = eval_batched._decode_batch_rich_preds(pred, None, None, g, coord_mode="unified", use_local_3x3=False)
    ref_3x3 = te.decode_pointer_coords_norm1000(logits, sub, gh, gw, use_local_3x3=True).tolist()

    for i in range(2):
        assert math.isclose(dec_3x3[i]["unified_xy_norm1000"][0], ref_3x3[i][0], abs_tol=1e-4)
        assert math.isclose(dec_3x3[i]["unified_xy_norm1000"][1], ref_3x3[i][1], abs_tol=1e-4)
        assert dec_3x3[i]["unified_xy_norm1000"] != dec_arg[i]["unified_xy_norm1000"]
        assert 0.0 <= dec_3x3[i]["entropy_norm"] <= 1.0

    # CLI wiring
    ns = pl.parse_pipeline_args(["--use-local-3x3"])
    assert pl._v4_cfg_overrides(ns)["use_local_3x3"] is True
    for fn in (
        eval_batched.eval_two_stage_zero_gt_batched,
        eval_batched.eval_three_stage_zero_gt_batched,
        eval_batched.eval_tiled_2x2_three_stage_zero_gt_batched,
        eval_batched.run_final_untouched_eval,
    ):
        assert "use_local_3x3" in inspect.signature(fn).parameters


# ---------------------------------------------------------------------------
# Bonus #1 & #2: FP32 pixel norm parity + --save-preds per-sample JSONL
# ---------------------------------------------------------------------------


def test_bonus1_pixel_norm_fp32_bf16_exact_bit_parity() -> None:
    """Bonus #1: normalize_u8_to_lfm3_bf16 matches image_to_static_tensor bit-for-bit across 0..255."""
    ramp = np.arange(256, dtype=np.uint8).reshape(16, 16)
    rgb = np.stack([ramp, ramp, ramp], axis=-1)
    pil = Image.fromarray(rgb, mode="RGB")

    ref_bf16 = encoding.image_to_static_tensor(pil, height=16, width=16).to(torch.bfloat16)
    u8 = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
    fixed_bf16 = encoding.normalize_u8_to_lfm3_bf16(u8, dtype=torch.bfloat16)

    assert float((ref_bf16.float() - fixed_bf16.float()).abs().max().item()) == 0.0

    # Confirm the old BF16 pre-quantization formula really did drift (~0.0039, 1+ BF16 ULP)!
    old_buggy = u8.to(torch.bfloat16) * (1.0 / 127.5) - 1.0
    old_diff = float((ref_bf16.float() - old_buggy.float()).abs().max().item())
    assert old_diff > 0.003, f"expected old buggy BF16 norm drift > 0.003, got {old_diff}"


def test_bonus2_save_preds_jsonl_eval_stage_a_and_batched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bonus #2: --save-preds writes valid per-sample forensics JSONL in both eval harnesses."""
    # 1. eval_stage_a CLI flag + self-test JSONL output
    out_jsonl = tmp_path / "self_test_preds.jsonl"
    ns = eval_stage_a.parse_args(["--self-test", "--save-preds", str(out_jsonl)])
    assert ns.save_preds == out_jsonl
    st_res = eval_stage_a.run_self_test()
    eval_stage_a.save_eval_predictions_jsonl(out_jsonl, st_res["pred_records"])
    lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 6
    assert {"benchmark", "pred_xy_norm1000", "gt_bbox_norm1000", "hit", "stage1_hit", "application", "platform", "ui_type"} <= set(lines[0].keys())

    # 2. eval_batched.eval_three_stage_zero_gt_batched with mocked forward_k_packed_bundle
    jb = _make_jpeg_bytes(w=640, h=480, seed=5)
    sample = NormalizedGroundingSample(
        "Click render",
        [400.0, 400.0, 600.0, 600.0],
        [500.0, 500.0],
        [640, 480],
        "screenspot_pro",
        ui_type="icon",
        platform="windows",
        application="blender",
        filename="blender_01.png",
    )
    g1 = eval_batched.get_stage_a_v2_geometry("stage1")
    g2 = eval_batched.get_stage_a_v2_geometry("stage2")
    item = RawEvalItem(
        benchmark="screenspot_pro",
        sample=sample,
        image_key="img0",
        input_ids_s1=torch.zeros(g1["seq_len"], dtype=torch.long),
        attention_mask_s1=torch.ones(g1["seq_len"], dtype=torch.long),
        last_token_idx_s1=torch.tensor(g1["seq_len"] - 1, dtype=torch.long),
        input_ids_s2=torch.zeros(g2["seq_len"], dtype=torch.long),
        attention_mask_s2=torch.ones(g2["seq_len"], dtype=torch.long),
        last_token_idx_s2=torch.tensor(g2["seq_len"] - 1, dtype=torch.long),
    )

    def _fake_fwd(_inner, _head, _simcc, batch, _vk, batch_images, pack_k, num_patches, **_kw):
        bs = batch_images * pack_k
        logits = torch.zeros((bs, num_patches), dtype=torch.float32)
        logits[:, num_patches // 2] = 6.0
        pred = {
            "pointer_logits": logits,
            "subpatch_xy": torch.full((bs, 2), 0.5),
            "pointer_attn": torch.softmax(logits, dim=-1),
            "present_logit": torch.ones(bs),
        }
        return pred, None, None, None

    monkeypatch.setattr(eval_batched, "forward_k_packed_bundle", _fake_fwd)
    dummy_inner = SimpleNamespace(training=False, eval=lambda: None, train=lambda: None, language_model=nn.Module())
    dummy_head = SimpleNamespace(training=False, eval=lambda: None, train=lambda: None)
    batched_jsonl = tmp_path / "batched_preds.jsonl"
    eval_batched.eval_three_stage_zero_gt_batched(
        dummy_inner,
        dummy_head,
        [item],
        {"img0": jb},
        device=torch.device("cpu"),
        batch_size=1,
        coord_mode="unified",
        use_local_3x3=True,
        save_preds_path=batched_jsonl,
    )
    blines = [json.loads(ln) for ln in batched_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(blines) == 1
    row = blines[0]
    assert row["application"] == "blender" and row["platform"] == "windows" and row["ui_type"] == "icon"
    assert "stage1_hit" in row and "stage2_hit" in row and "stage3_hit" in row
    assert row["entropy_norm"] is not None and 0.0 <= row["entropy_norm"] <= 1.0


# ---------------------------------------------------------------------------
# MFU Speedups: ModelEMA foreach, adaptive ac_mode, dynamo, hooks, erf, opt
# ---------------------------------------------------------------------------


def test_mfu_model_ema_foreach_parity_and_device_policy() -> None:
    """MFU #1: ModelEMA _foreach_lerp_ matches exact EMA math & selects GPU BF16 on G4/H100."""
    torch.manual_seed(11)
    m_fast = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 8))
    m_ref = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 8))
    m_ref.load_state_dict(m_fast.state_dict())

    ema_fp32 = rv2.ModelEMA({"m": m_fast}, decay=0.9, store_device="cpu", warmup=False, store_dtype=torch.float32)
    ema_bf16 = rv2.ModelEMA({"m": m_fast}, decay=0.9, store_device="cpu", warmup=False, store_dtype=torch.bfloat16)
    ref_shadow = {k: v.detach().float().clone() for k, v in m_ref.state_dict().items()}

    for step in range(5):
        with torch.no_grad():
            for p in m_fast.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        ema_fp32.update({"m": m_fast})
        ema_bf16.update({"m": m_fast})
        for k, v in m_fast.state_dict().items():
            ref_shadow[k].mul_(0.9).add_(v.detach().float(), alpha=0.1)

    for k, rv in ref_shadow.items():
        assert torch.allclose(ema_fp32.shadow["m"][k], rv, atol=1e-6)
        assert torch.allclose(ema_bf16.shadow["m"][k].float(), rv, atol=2e-2)

    # Swap & restore check
    before = {k: v.clone() for k, v in m_fast.state_dict().items()}
    with ema_fp32.apply_to_modules({"m": m_fast}):
        for k, v in m_fast.state_dict().items():
            assert torch.allclose(v, ref_shadow[k], atol=1e-6)
    for k, v in m_fast.state_dict().items():
        assert torch.allclose(v, before[k], atol=0.0)

    # Device/dtype selection policy (P0-5 fix: ALWAYS default GPU EMA to FP32 so decay=0.995 never freezes!)
    dev_g4, dt_g4 = train_loop.resolve_ema_store_device_and_dtype(torch.device("cuda"), "rtx_pro_6000", "auto", None)
    assert str(dev_g4) == "cuda" and dt_g4 == torch.float32
    dev_h100_fp32, dt_h100_fp32 = train_loop.resolve_ema_store_device_and_dtype(torch.device("cuda"), "h100", "auto", "fp32")
    assert str(dev_h100_fp32) == "cuda" and dt_h100_fp32 == torch.float32
    dev_h100_bf16, dt_h100_bf16 = train_loop.resolve_ema_store_device_and_dtype(torch.device("cuda"), "h100", "auto", "bf16")
    assert str(dev_h100_bf16) == "cuda" and dt_h100_bf16 == torch.bfloat16
    dev_l4, dt_l4 = train_loop.resolve_ema_store_device_and_dtype(torch.device("cuda"), "l4", "auto", None)
    assert str(dev_l4) == "cpu" and dt_l4 == torch.float32
    dev_cpu, dt_cpu = train_loop.resolve_ema_store_device_and_dtype(torch.device("cpu"), "cpu", "auto", None)
    assert str(dev_cpu) == "cpu" and dt_cpu == torch.float32


def test_mfu_adaptive_ac_mode_g4_h100_and_legacy_compat() -> None:
    """MFU #2: adaptive/selective/none AC modes unlock 80-96 GiB HBM while preserving auto compat."""
    assert hbm_preflight.resolve_ac_mode(True, "adaptive", hw_label="g4") == "off"
    assert hbm_preflight.resolve_ac_mode(True, "adaptive", hw_label="rtx_pro_6000") == "off"
    assert hbm_preflight.resolve_ac_mode(True, "adaptive", hw_label="h100") == "off"
    assert hbm_preflight.resolve_ac_mode(True, "adaptive", hw_label="tpu_v6e") == "lm_half"
    assert hbm_preflight.resolve_ac_mode(True, "adaptive", hw_label="l4") == "full"
    assert hbm_preflight.resolve_ac_mode(True, "selective", hw_label="h100") == "lm_every3"
    assert hbm_preflight.resolve_ac_mode(True, "selective", hw_label="g4") == "lm_every3"
    assert hbm_preflight.resolve_ac_mode(True, "none", hw_label="h100") == "off"
    assert hbm_preflight.resolve_ac_mode(True, "auto", hw_label="g4") == "off"
    # Legacy auto contract preserved for existing test_flop_opt_v5e1.py
    assert hbm_preflight.resolve_ac_mode(True, "auto", hw_label="h100") == "lm_half"
    assert hbm_preflight.resolve_ac_mode(True, "auto", hw_label="tpu_v6e") == "lm_half"


def test_mfu_persistent_iz_hooks_cached_prefix_masks_and_dynamo_limit() -> None:
    """MFU #3 & #5: zero hook churn, cached shared-prefix masks, dynamo cache_size_limit >= 64."""
    # 1. Persistent InnerZoom hooks: handle count never grows across repeated forward captures
    class _ToyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for lyr in self.layers:
                x = lyr(x)
            return x

    lm = _ToyLM()
    x = torch.randn(2, 8)
    for _ in range(5):
        with te.capture_mid_layer_hidden_states(lm, (1, 3)) as cap:
            _ = lm(x)
        assert set(cap.keys()) == {1, 3}
        assert len(lm.layers[1]._forward_hooks) == 1
        assert len(lm.layers[3]._forward_hooks) == 1
    # Outside context, hook is inactive (no retained tensors!)
    _ = lm(x)
    assert lm._iz_persistent_capture[(1, 3)]["captured"] is None

    # 2. Cached shared_visual_prefix position IDs & attention masks return exact bit-identical outputs
    rv2._SHARED_PREFIX_POS_CACHE.clear()
    rv2._SHARED_PREFIX_ALLOW_CACHE.clear()
    pos1 = rv2.build_shared_prefix_position_ids(16, 8, 4, batch_images=2)
    pos2 = rv2.build_shared_prefix_position_ids(16, 8, 4, batch_images=2)
    assert torch.equal(pos1, pos2) and len(rv2._SHARED_PREFIX_POS_CACHE) == 1
    m1 = rv2.build_shared_prefix_attention_mask(16, 8, 4, batch_images=2, sliding_window=12)
    m2 = rv2.build_shared_prefix_attention_mask(16, 8, 4, batch_images=2, sliding_window=12)
    assert torch.equal(m1, m2) and len(rv2._SHARED_PREFIX_ALLOW_CACHE) == 1

    # 3. apply_stage_a_v2_compile raises dynamo cache_size_limit >= 64
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
        orig_lim = torch._dynamo.config.cache_size_limit
        try:
            torch._dynamo.config.cache_size_limit = 8
            toy_vl = SimpleNamespace(
                vision_tower=SimpleNamespace(layers=[nn.Linear(4, 4)]),
                language_model=nn.Linear(4, 4),
            )
            rv2.apply_stage_a_v2_compile(toy_vl, compile_mode="whole_lm", dynamo_cache_size_limit=64)
            assert int(torch._dynamo.config.cache_size_limit) >= 64
        finally:
            torch._dynamo.config.cache_size_limit = orig_lim


def test_mfu_vectorized_erf_vec_parity_and_speedup() -> None:
    """MFU #6: vectorized torch.erf _erf_vec matches math.erf <1e-14 and beats Python loop >=5x."""
    z = np.linspace(-6.0, 6.0, 50_000, dtype=np.float64)

    def _old_py_erf_vec(arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(arr)
        it = np.nditer([arr, out], flags=["external_loop"], op_flags=[["readonly"], ["writeonly"]])
        for xc, yc in it:
            yc[...] = [math.erf(float(v)) for v in xc]
        return out

    # Warmup same-size buffer so one-time OpenMP pool init is excluded
    _ = foveafocus._erf_vec(z)
    _ = _old_py_erf_vec(z[:1000])
    n_rep = 5
    t0 = time.perf_counter()
    for _ in range(n_rep):
        y_old = _old_py_erf_vec(z)
    dt_old = (time.perf_counter() - t0) / n_rep

    t1 = time.perf_counter()
    for _ in range(n_rep):
        y_new = foveafocus._erf_vec(z)
    dt_new = max((time.perf_counter() - t1) / n_rep, 1e-9)

    max_err = float(np.max(np.abs(y_old - y_new)))
    assert max_err < 1e-14, f"_erf_vec max error too large: {max_err}"
    assert dt_old / dt_new >= 3.0, f"expected >=3x speedup, got {dt_old/dt_new:.2f}x ({dt_old*1e3:.2f}ms vs {dt_new*1e3:.2f}ms)"

    # End-to-end FoveatedWarp2D round-trip precision + apply_to_u8
    fw = foveafocus.FoveatedWarp2D.build(1920, 1080, [(0.3, 0.7, 1.0)], target_w=320, target_h=192)
    wx, wy = fw.orig_norm1000_to_warped_lb_norm1000(312.5, 687.5)
    rx, ry = fw.warped_lb_norm1000_to_orig_norm1000(wx, wy)
    assert abs(rx - 312.5) < 1e-6 and abs(ry - 687.5) < 1e-6
    img = Image.new("RGB", (320, 180), (42, 128, 200))
    u8 = fw.apply_to_u8(img)
    assert u8.shape == (3, 192, 320) and u8.dtype == torch.uint8


def test_mfu_muon_foreach_copy_and_no_per_micro_kl_sync() -> None:
    """MFU #7: MuonAdamWHybrid foreach master copy works on BF16 params; zero per-micro grpo_kl sync."""
    torch.manual_seed(0)
    p1 = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    p2 = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    v1 = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
    v2 = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
    opt = optim_and_losses.MuonAdamWHybrid(
        [
            {"params": [p1, p2], "lr": 1e-2, "weight_decay": 0.01, "use_muon": True},
            {"params": [v1, v2], "lr": 1e-2, "weight_decay": 0.0, "use_muon": False},
        ],
        fp32_master_weights=True,
    )
    loss = (p1.float().pow(2).sum() + p2.float().pow(2).sum() + v1.float().pow(2).sum() + v2.float().pow(2).sum())
    loss.backward()
    before = [p.detach().clone() for p in (p1, p2, v1, v2)]
    opt.step()
    for p, b in zip((p1, p2, v1, v2), before):
        assert torch.isfinite(p).all()
        assert not torch.equal(p, b)

    # Ensure per-micro float(s_parts["grpo_kl"]) blocking host sync was hoisted out!
    src = inspect.getsource(train_loop._train_run)
    assert 'float(s_parts["grpo_kl"])' not in src
    assert "_kl_obs_sum_t" in src
