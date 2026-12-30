"""Stage A v5 + Grounding RLVR (GRPO) unit & regression tests (CPU-only)."""

from __future__ import annotations

import io
import math
import random
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from eval_stage_a import (  # noqa: E402
    _score_tile_candidate,
    predict_tiled_2x2_three_stage_zero_gt,
)
from optim_and_losses import (  # noqa: E402
    HardFocusGroundingLoss,
    MuonAdamWHybrid,
    SimCCAuxHead,
)
from run_v6e_stage_a_v2 import (  # noqa: E402
    ModelEMA,
    compute_grounding_step_loss_v4,
)
from run_v6e_stage_a_v2_pipeline import (  # noqa: E402
    _v4_cfg_overrides,
    ingest_osatlas_windows_via_range_zip,
    parse_pipeline_args,
    resolve_winner_config,
)
from stage_a_data import (  # noqa: E402
    MultiQueryPack,
    VirtualConcatZipReader,
    ZeroLeakageIndex,
    _CrossHostStripAuthRedirect,
    _find_hard_negative_crop_transform,
    build_multiquery_pack_sample,
    encode_image_to_jpeg_bytes,
    normalize_aguvis_omniact_rows,
    normalize_aria_ui_desktop_element,
    normalize_osatlas_element,
)
from stage_a_grpo import (  # noqa: E402
    StageAGrpoConfig,
    compute_chained_rollout_rewards,
    compute_grpo_log_probs,
    compute_grpo_loss,
    compute_grpo_rewards,
    compute_tile_routing_loss,
    filter_bbox_only_packs,
    run_stage_a_grpo_step,
    run_stage_a_grpo_training,
    sample_grpo_actions,
)
from train_executioner import (  # noqa: E402
    ExecutionerActionHeads,
    ExecutionerConfig,
    PointerAttentionHead,
    build_c_compatible_head_config,
    build_stage_a_v2_param_groups,
    decode_pointer_coords_norm1000,
)


def _png_bytes(w: int = 320, h: int = 240, color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _zip_bytes(entries: dict[str, tuple[bytes, int]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, (data, method) in entries.items():
            zf.writestr(zipfile.ZipInfo(name), data, compress_type=method)
    return buf.getvalue()


# ---------------- P0.1: ModelEMA ----------------


def test_p0_1_model_ema_noop_and_warmup_zero_init_retention() -> None:
    bb = nn.Linear(8, 8)
    hd = nn.Linear(8, 4)
    with torch.no_grad():
        bb.weight.fill_(10.0)
        hd.weight.fill_(10.0)

    # ema_decay=0.0 is a clean no-op
    ema_off = ModelEMA({"base": bb, "head": hd}, decay=0.0)
    assert ema_off.enabled is False
    assert ema_off.shadow == {}
    with torch.no_grad():
        bb.weight.fill_(2.0)
    ema_off.update({"base": bb, "head": hd})
    with ema_off.apply_to_modules({"base": bb, "head": hd}):
        assert torch.allclose(bb.weight, torch.full_like(bb.weight, 2.0))

    # Warmup decay d_t = min(0.995, (1+t)/(10+t)): init retention after 184 steps hits ~0.0%
    with torch.no_grad():
        bb.weight.fill_(0.0)  # step-0 init marker
        hd.weight.fill_(0.0)
    ema = ModelEMA({"base": bb, "head": hd}, decay=0.995, store_device="cpu", warmup=True)
    with torch.no_grad():
        bb.weight.fill_(1.0)
        hd.weight.fill_(1.0)
    for _ in range(184):
        ema.update({"base": bb, "head": hd})
    # Without warmup: 0.995^184 = 0.3976 retained (value ~0.6024). With warmup: >0.9999!
    bb_val = float(ema.get_state_dict("base", dtype=torch.float32)["weight"].mean().item())
    hd_val = float(ema.get_state_dict("head", dtype=torch.float32)["weight"].mean().item())
    assert bb_val > 0.9999, f"expected ~0% init retention for backbone, got {1.0 - bb_val:.6f}"
    assert hd_val > 0.9999, f"expected ~0% init retention for head, got {1.0 - hd_val:.6f}"


def test_p0_1_model_ema_apply_restore_backbone_and_exception() -> None:
    bb = nn.Linear(4, 4)
    hd = nn.Linear(4, 2)
    with torch.no_grad():
        bb.weight.fill_(0.0)
        hd.weight.fill_(0.0)
    ema = ModelEMA({"base": bb, "head": hd}, decay=0.99, warmup=True)
    with torch.no_grad():
        bb.weight.fill_(10.0)
        hd.weight.fill_(5.0)
    ema.update({"base": bb, "head": hd})  # d_0 = 1/10 = 0.1 -> 9.0 / 4.5
    with pytest.raises(RuntimeError, match="restore"):
        with ema.apply_to_modules({"base": bb, "head": hd}):
            assert torch.allclose(bb.weight, torch.full_like(bb.weight, 9.0), atol=1e-4)
            assert torch.allclose(hd.weight, torch.full_like(hd.weight, 4.5), atol=1e-4)
            raise RuntimeError("restore")
    assert torch.allclose(bb.weight, torch.full_like(bb.weight, 10.0), atol=1e-5)
    assert torch.allclose(hd.weight, torch.full_like(hd.weight, 5.0), atol=1e-5)


# ---------------- P0.2: Unified Pointer Head + Local-Window Decode ----------------


def test_p0_2_unified_pointer_head_v3_compat_and_strict_reload() -> None:
    torch.manual_seed(7)
    cfg_v3 = ExecutionerConfig(d_model=64, pointer_dim=32, subpatch_hidden=32, chunk_k=1, present_hidden=0, patch_ptr_dim=0)
    h_v3 = ExecutionerActionHeads(cfg_v3)
    v3_sd = h_v3.state_dict()

    cfg_v5 = ExecutionerConfig(d_model=64, pointer_dim=32, subpatch_hidden=32, chunk_k=1, present_hidden=32, patch_ptr_dim=0)
    h_v5 = ExecutionerActionHeads(cfg_v5)
    res = h_v5.load_state_dict(v3_sd, strict=False)
    # ONLY pointer.present_head.* is newly added; q_proj/k_proj/subpatch_mlp load identically!
    assert all(k.startswith("pointer.present_head.") for k in res.missing_keys)
    assert len(res.unexpected_keys) == 0
    assert torch.equal(h_v5.pointer.q_proj.weight, h_v3.pointer.q_proj.weight)
    assert torch.equal(h_v5.pointer.k_proj.weight, h_v3.pointer.k_proj.weight)
    assert torch.equal(h_v5.pointer.subpatch_mlp[0].weight, h_v3.pointer.subpatch_mlp[0].weight)

    # Strict export/reload parity: max_abs_diff == 0.0
    h_v5_reload = ExecutionerActionHeads(cfg_v5)
    h_v5_reload.load_state_dict(h_v5.state_dict(), strict=True)
    for k, v in h_v5.state_dict().items():
        assert float((v - h_v5_reload.state_dict()[k]).abs().max().item()) == 0.0

    # Integer-only C config includes present_hidden
    c_cfg = build_c_compatible_head_config(cfg_v5)
    assert c_cfg["present_hidden"] == 32
    assert all(type(v) is int for v in c_cfg.values())

    # Unified loss trains present_head BCE cleanly even with patch_ptr_2d=None, zero coord loss on present=0
    act_h = torch.randn(2, 64, requires_grad=True)
    pt = torch.randn(2, 20, 64, requires_grad=True)
    pred = h_v5(act_h, pt, grid_hw=(4, 5))
    assert "present_logit" in pred and "unified_coords_norm1000" in pred and "unified_local3x3_coords_norm1000" in pred
    batch = {
        "pointer_idx": torch.tensor([0, 3]),
        "gaussian_heatmap": torch.full((2, 20), 1.0 / 20.0),
        "subpatch_xy": torch.tensor([[0.5, 0.5], [0.2, 0.8]]),
        "target_bbox_norm1000": torch.tensor([[0.0, 0.0, 50.0, 50.0], [10.0, 10.0, 60.0, 60.0]]),
        "target_point_norm1000": torch.tensor([[25.0, 25.0], [35.0, 35.0]]),
        "sample_weight": torch.tensor([1.0, 1.0]),
        "present_target": torch.tensor([0.0, 0.0]),  # all hard negatives
    }
    loss_fn = HardFocusGroundingLoss(grid_h=4, grid_w=5, img_h=400, img_w=500, rho1_mode="off")
    loss, parts = compute_grounding_step_loss_v4(pred, batch, loss_fn, grid_h=4, grid_w=5, action_head=h_v5, present_bce_weight=0.5)
    assert "present_bce" in parts
    assert float(parts["hf_loss"].item()) == 0.0
    loss.backward()
    assert h_v5.pointer.present_head[0].weight.grad is not None
    assert float(h_v5.pointer.present_head[0].weight.grad.abs().sum().item()) > 0.0


def test_p0_2_local_window_decode_eliminates_center_pull() -> None:
    gh, gw = 16, 28
    m = gh * gw
    # Peak at top-left patch (0, 0) with ~65% probability mass, 35% uniform tail noise across screen!
    # log(p_peak / p_other) = log(0.65 / (0.35 / (m - 1)))
    p_other = 0.35 / float(m - 1)
    logits = torch.full((1, m), math.log(p_other))
    logits[0, 0] = math.log(0.65)
    sub = torch.tensor([[0.25, 0.25]])

    # Global expectation center-pull check
    probs = torch.softmax(logits, dim=-1)
    xs = (torch.arange(gw, dtype=torch.float32) + 0.5) / gw * 1000.0
    ys = (torch.arange(gh, dtype=torch.float32) + 0.5) / gh * 1000.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    soft_x = float((probs * gx.reshape(1, -1)).sum().item())
    soft_y = float((probs * gy.reshape(1, -1)).sum().item())
    assert soft_x > 170.0 and soft_y > 170.0  # massive center pull!

    # Unified argmax+subpatch and local 3x3 decode stay right on the top-left icon!
    xy_peak = decode_pointer_coords_norm1000(logits, sub, gh, gw, use_local_3x3=False)[0]
    xy_3x3 = decode_pointer_coords_norm1000(logits, sub, gh, gw, use_local_3x3=True)[0]
    assert float(xy_peak[0].item()) < 30.0 and float(xy_peak[1].item()) < 30.0
    assert float(xy_3x3[0].item()) < 35.0 and float(xy_3x3[1].item()) < 35.0

    # SimCC local +/-5 bin window vs global expectation on noisy corner peak
    scc = SimCCAuxHead(d_model=16, n_bins_x=256, n_bins_y=256)
    p_tail = 0.35 / 255.0
    lx = torch.full((1, 256), math.log(p_tail))
    ly = torch.full((1, 256), math.log(p_tail))
    lx[0, 3] = math.log(0.65)
    ly[0, 5] = math.log(0.65)
    g_xy = scc.expected_xy_norm1000(lx, ly)[0]
    loc_xy = scc.local_window_xy_norm1000(lx, ly, half_window=5)[0]
    assert float(g_xy[0].item()) > 170.0 and float(g_xy[1].item()) > 170.0
    assert float(loc_xy[0].item()) < 25.0 and float(loc_xy[1].item()) < 35.0


# ---------------- P0.3: Hard-Neg Random-First & Symmetric 2x2 Tile Eval ----------------


def test_p0_3_hard_neg_eliminates_corner_shortcut_and_uses_all_k() -> None:
    rng = random.Random(1234)
    at_00 = 0
    interior = 0
    trials = 400
    for _ in range(trials):
        tf = _find_hard_negative_crop_transform(3840, 2160, [800.0, 800.0, 820.0, 820.0], 512, 416, rng=rng)
        assert tf is not None
        if tf.left == 0 and tf.top == 0:
            at_00 += 1
        if tf.left > 0 and tf.top > 0 and tf.right < 3840 and tf.bottom < 2160:
            interior += 1
    assert at_00 / trials < 0.15, f"expected no (0,0) corner bias, got {at_00}/{trials}"
    assert interior / trials > 0.50, f"expected interior hard-neg crops, got {interior}/{trials}"

    # Verify build_multiquery_pack_sample evaluates ALL K pack queries on hard-neg crop!
    img = Image.new("RGB", (1920, 1080), color=(30, 50, 70))
    pack = MultiQueryPack(
        image_sha256="b" * 64,
        jpeg_bytes=encode_image_to_jpeg_bytes(img),
        orig_w=1920,
        orig_h=1080,
        source_name="osatlas_windows",
        queries=[
            {"instruction": "top-left icon", "bbox_norm1000": [10.0, 10.0, 30.0, 30.0], "point_norm1000": [20.0, 20.0], "is_point_only": False},
            {"instruction": "bottom-right icon", "bbox_norm1000": [940.0, 940.0, 960.0, 960.0], "point_norm1000": [950.0, 950.0], "is_point_only": False},
            {"instruction": "bottom-left icon", "bbox_norm1000": [20.0, 940.0, 40.0, 960.0], "point_norm1000": [30.0, 950.0], "is_point_only": False},
        ],
    )
    sample = build_multiquery_pack_sample(
        pack,
        stage="stage2",
        pack_size_k=3,
        rng=random.Random(7),
        hard_negative_crop_prob=1.0,
    )
    assert sample["is_hard_negative"] is True
    assert sample["num_valid_queries"] == 3  # ALL K queries evaluated, not just slot 0!
    assert "is_point_only" in sample and "orig_wh" in sample
    assert float(sample["present_target"].min().item()) == 0.0


def test_p0_3_symmetric_2x2_excludes_full_candidate() -> None:
    img = Image.new("RGB", (3840, 2160), color=(15, 25, 35))
    calls = {"n": 0}

    def fake_s1(_img: Image.Image, _inst: str) -> dict[str, Any]:
        idx = calls["n"]
        calls["n"] += 1
        # Full view (idx=0) has absurdly inflated present_logit=+99.0; q01 (idx=2) wins among symmetric 2x2 tiles!
        if idx == 0:
            return {"xy_norm1000": [500.0, 500.0], "present_logit": 99.0, "ptr_peak_conf": 1.0}
        if idx == 2:
            return {"xy_norm1000": [500.0, 500.0], "present_logit": 1.2, "ptr_peak_conf": 0.9}
        return {"xy_norm1000": [500.0, 500.0], "present_logit": 1.2, "ptr_peak_conf": 0.05}

    res = predict_tiled_2x2_three_stage_zero_gt(
        img,
        "click toolbar",
        fake_s1,
        lambda _i, _q: {"xy_norm1000": [500.0, 500.0]},
        lambda _i, _q: {"xy_norm1000": [500.0, 500.0]},
        tile_frac=0.60,
        coord_mode="unified",
    )
    assert res["winning_tile"] == "q01"
    # Verify exact scoring formula: present_logit + 0.5 * log(ptr_peak_conf)
    assert math.isclose(_score_tile_candidate(1.2, 0.9), 1.2 + 0.5 * math.log(0.9), rel_tol=1e-9)
    assert _score_tile_candidate(1.2, 0.9) > _score_tile_candidate(1.2, 0.05)


# ---------------- P0.4 & P2.10: Param Groups, fp32 exp_avg_sq, CLI Flags ----------------


def test_p0_4_param_groups_conv_lr_head_adam_and_patch_embed() -> None:
    class _Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_tower = nn.ModuleDict({"patch_embed": nn.Linear(8, 8, bias=False)})
            self.language_model = nn.ModuleDict({"short_conv": nn.Conv1d(8, 8, 3, groups=8, bias=False)})

    inner = _Inner()
    cfg = ExecutionerConfig(d_model=16, pointer_dim=8, subpatch_hidden=8, present_hidden=8, chunk_k=1)
    head = ExecutionerActionHeads(cfg)
    simcc = SimCCAuxHead(d_model=16, n_bins_x=32, n_bins_y=32)
    groups = build_stage_a_v2_param_groups(
        inner,
        head,
        simcc_head=simcc,
        lr_llm=2e-4,
        lr_vision_mult=0.15,
        lr_head_mult=2.5,
        freeze_stage_b_heads=True,
    )
    by_name = {g["name"]: g for g in groups}

    # conv_adam at 0.1 * role_lr
    assert math.isclose(by_name["llm_conv_adam"]["lr"], 2e-5, rel_tol=1e-9)
    assert by_name["llm_conv_adam"]["use_muon"] is False

    # vision_tower.patch_embed NOT downgraded to no_decay
    vis_muon_ids = {id(p) for p in by_name["vision_muon"]["params"]}
    assert id(inner.vision_tower["patch_embed"].weight) in vis_muon_ids

    # 2-row output heads (subpatch_mlp, present_head, simcc_head) routed to AdamW, honoring lr_head_mult!
    assert "head_head_adam" in by_name and by_name["head_head_adam"]["use_muon"] is False
    assert math.isclose(by_name["head_head_adam"]["lr"], 2e-4 * 2.5 * 0.1, rel_tol=1e-9)
    head_adam_ids = {id(p) for p in by_name["head_head_adam"]["params"]}
    assert id(head.pointer.subpatch_mlp[2].weight) in head_adam_ids
    assert id(head.pointer.present_head[2].weight) in head_adam_ids
    assert "simcc_head_adam" in by_name and by_name["simcc_head_adam"]["use_muon"] is False
    assert math.isclose(by_name["simcc_head_adam"]["lr"], 2e-4 * 2.5 * 0.1, rel_tol=1e-9)

    # present_head bias honors lr_head_mult too!
    assert math.isclose(by_name["head_no_decay"]["lr"], 2e-4 * 0.1 * 2.5, rel_tol=1e-9)


def test_p2_10_muon_adamw_hybrid_exp_avg_sq_stays_fp32() -> None:
    p = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
    opt = MuonAdamWHybrid([{"params": [p], "lr": 1e-3, "use_muon": False}], use_bfloat16_moments=True)
    # Seed step with large grad then zero grad -> verify exp_avg_sq actually decays under 0.999!
    p.grad = torch.full_like(p, 1.0)
    opt.step()
    v_state = opt.state[p]["exp_avg_sq"]
    assert v_state.dtype == torch.float32
    v1 = float(v_state.mean().item())
    p.grad = torch.zeros_like(p)
    opt.step()
    v2 = float(v_state.mean().item())
    assert v2 < v1, f"bf16 0.999 half-ulp stall detected: v1={v1} v2={v2}"


def test_p0_4_pipeline_v5_cli_flags_and_propagation() -> None:
    dargs = parse_pipeline_args([])
    assert dargs.default_rho1_mode == "robust_trim"
    assert dargs.windows_desktop_mult == 1.4
    assert dargs.include_showui_desktop is True
    assert dargs.coord_mode == "fused_local"

    args = parse_pipeline_args([
        "--lr-llm", "2e-4",
        "--vision-lr-mult", "0.15",
        "--lr-head-mult", "2.5",
        "--freeze-backbone-steps", "20",
        "--default-rho1-mode", "off",
        "--ema-decay", "0.0",
        "--hard-neg-prob", "0.15",
        "--windows-desktop-mult", "1.4",
        "--use-present-head",
        "--no-include-showui-desktop",
        "--rlvr-grpo",
        "--grpo-group-size", "8",
        "--grpo-beta-kl", "0.02",
    ])
    assert args.include_showui_desktop is False
    ov = _v4_cfg_overrides(args)
    for key, val in (
        ("lr_llm", 2e-4),
        ("vision_lr_mult", 0.15),
        ("lr_head_mult", 2.5),
        ("freeze_backbone_steps", 20),
        ("default_rho1_mode", "off"),
        ("ema_decay", 0.0),
        ("hard_neg_prob", 0.15),
        ("windows_desktop_mult", 1.4),
        ("use_present_head", True),
        ("rlvr_grpo", True),
        ("grpo_group_size", 8),
        ("grpo_beta_kl", 0.02),
    ):
        assert ov[key] == val

    # Verify propagation both WITH and WITHOUT --skip-sweep
    _, w_no_skip = resolve_winner_config(args, {"sweep_winner": {"name": "sw", "cfg": {"stage1_batch_images": 12, "stage2_batch_images": 24}}})
    assert w_no_skip["lr_llm"] == 2e-4 and w_no_skip["freeze_backbone_steps"] == 20 and w_no_skip["rlvr_grpo"] is True
    args_skip = parse_pipeline_args(["--skip-sweep", "--lr-llm", "1.5e-4", "--lr-head-mult", "3.0"])
    _, w_skip = resolve_winner_config(args_skip, {"best_batch": {"cfg": {"stage1_batch_images": 12, "stage2_batch_images": 24}}})
    assert w_skip["lr_llm"] == 1.5e-4 and w_skip["lr_head_mult"] == 3.0


# ---------------- P0.5 & P1.6/8/9/11: Auth, Single Range Read, Dataset Fixes ----------------


def test_p0_5_single_range_read_local_file_and_redirect_strip() -> None:
    png = _png_bytes(64, 48, (10, 90, 200))
    raw_zip = _zip_bytes({"a.png": (png, zipfile.ZIP_STORED), "b.png": (png, zipfile.ZIP_DEFLATED)})
    calls = {"n": 0}

    def _range_fn(_part_idx: int, start_b: int, end_b_inc: int) -> bytes:
        calls["n"] += 1
        return raw_zip[start_b : end_b_inc + 1]

    zr = VirtualConcatZipReader([len(raw_zip)], _range_fn)
    zr.load_central_directory()
    calls["n"] = 0
    assert zr.read_member("a.png") == png
    assert calls["n"] == 1, f"expected single combined Range read for stored member, got {calls['n']}"
    calls["n"] = 0
    assert zr.read_member("b.png") == png
    assert calls["n"] == 1, f"expected single combined Range read for deflated member, got {calls['n']}"

    # Cross-host redirect strips Authorization header; same-host keeps it!
    handler = _CrossHostStripAuthRedirect.build_handler()
    orig_req = urllib.request.Request(
        "https://huggingface.co/datasets/x/resolve/main/a.zip",
        headers={"Authorization": "Bear" "er test_value_1"},
    )
    same_host_req = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://huggingface.co/other/a.zip")
    assert same_host_req is not None and same_host_req.get_header("Authorization") == "Bear" "er test_value_1"
    cross_host_req = handler.redirect_request(orig_req, None, 302, "Found", {}, "https://cdn-xet.s3.amazonaws.com/a.zip")
    assert cross_host_req is not None and cross_host_req.get_header("Authorization") is None


def test_p0_5_get_token_fallback_and_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    import time

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "test_value_2")

    seen_auth: list[str | None] = []
    slept: list[float] = []
    calls = {"n": 0}

    class _Resp:
        def __init__(self, status: int, data: bytes, headers: dict[str, str]) -> None:
            self.status = status
            self._data = data
            self.headers = headers

        def getcode(self) -> int:
            return self.status

        def geturl(self) -> str:
            return "https://huggingface.co/ok.zip"

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 15.0) -> _Resp:
        seen_auth.append(req.get_header("Authorization"))
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0.25"}, None)
        return _Resp(200, b"", {"Content-Length": "16"})

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(time, "sleep", lambda s: slept.append(s))
    VirtualConcatZipReader.from_hf_urls(["https://huggingface.co/ok.zip"], max_retries=3, backoff_s=0.1)
    assert all(a == "Bear" "er test_value_2" for a in seen_auth)
    assert slept == [0.25]


def test_p1_6_point_only_weight_and_native_orig_wh_and_target_point() -> None:
    loss_fn = HardFocusGroundingLoss(grid_h=4, grid_w=5, img_h=512, img_w=896, small_target_px=25.0, rho1_mode="off")
    pred = {
        "pointer_logits": torch.zeros(2, 20),
        "subpatch_xy": torch.full((2, 2), 0.5),
    }
    targets = {
        "pointer_idx": torch.tensor([0, 1]),
        "gaussian_heatmap": torch.full((2, 20), 1.0 / 20.0),
        "subpatch_xy": torch.full((2, 2), 0.5),
        # Row 0: point-only zero-area box (uground) -> small_w MUST be 1.0, iou term MUST be 0.0!
        # Row 1: 40x40px button on 4K (10.42 norm1000 wide * 3840 = 40px) -> NOT small on native 4K!
        "target_bbox_norm1000": torch.tensor([[500.0, 500.0, 500.0, 500.0], [100.0, 100.0, 110.42, 118.52]]),
        "target_point_norm1000": torch.tensor([[500.0, 500.0], [105.0, 109.0]]),
        "is_point_only": torch.tensor([True, False]),
        "orig_wh": torch.tensor([[1920.0, 1080.0], [3840.0, 2160.0]]),
    }
    _, parts = loss_fn(pred, targets)
    assert torch.allclose(parts["small_target_weight"], torch.tensor([1.0, 1.0]), atol=1e-5)

    # Row 0 point-only IoU penalty is strictly 0.0 (only center_l1 contributes to iou_aux).
    t_pt_only = {k: v[0:1] for k, v in targets.items()}
    p_pt_only = {k: v[0:1] for k, v in pred.items()}
    _, parts_pt = loss_fn(p_pt_only, t_pt_only)
    assert float(parts_pt["iou_aux"].item()) < 0.05  # zero (1-iou)=1.0 penalty!


def test_p1_8_p1_9_p1_11_osatlas_shuffle_cap_aspect_and_parsers(tmp_path: Path) -> None:
    png = _png_bytes(640, 480)
    raw_zip = _zip_bytes({f"img_{i}.png": (png, zipfile.ZIP_STORED) for i in range(4)})
    zpath = tmp_path / "win.zip"
    zpath.write_bytes(raw_zip)
    zr = VirtualConcatZipReader.from_local_file(zpath)
    anns = [
        {
            "img_filename": f"img_{i}.png",
            "elements": [{"instruction": f"el_{i}_{j}", "bbox": [0.1, 0.1, 0.2, 0.2]} for j in range(30)],
        }
        for i in range(4)
    ]
    recs: list[dict[str, Any]] = []
    stats = ingest_osatlas_windows_via_range_zip(
        ZeroLeakageIndex(),
        lambda _t: [1],
        {},
        recs,
        tmp_path,
        zip_reader=zr,
        annotations_data=anns,
        max_elems_per_image=16,
        seed=99,
    )
    assert stats["kept"] == 4 * 16  # capped at 16/img!

    # Aspect-matched stage1 multiscale crops
    pack = MultiQueryPack(
        image_sha256="c" * 64,
        jpeg_bytes=encode_image_to_jpeg_bytes(Image.new("RGB", (1920, 1080))),
        orig_w=1920,
        orig_h=1080,
        source_name="osatlas_windows",
        queries=[{"instruction": "btn", "bbox_norm1000": [400.0, 400.0, 500.0, 500.0], "point_norm1000": [450.0, 450.0]}],
    )
    s = build_multiquery_pack_sample(pack, stage="stage1", pack_size_k=1, rng=random.Random(3), multiscale_prob=1.0)
    tf = s["transform"]
    sc_w = tf.crop_w / 1920.0
    sc_h = tf.crop_h / 1080.0
    assert abs(sc_w - sc_h) < 0.01
    assert 0.44 <= sc_w <= 0.71

    # Parser guards
    assert normalize_osatlas_element("ok.png", {"instruction": "x", "bbox": [12.0, 10.0, 50.0, 60.0]}, (1920, 1080)) is None
    assert normalize_aria_ui_desktop_element("ok.png", {"name": "offscreen", "position (top-left x&y)": [2500, 100], "size (w&h)": [50, 30]}, 1920, 1080) is None
    multi = normalize_aguvis_omniact_rows(
        {
            "image": "x.png",
            "conversations": [
                {"from": "human", "value": "Click A"},
                {"from": "gpt", "value": "pyautogui.click(x=0.2, y=0.3)"},
                {"from": "human", "value": "Click B"},
                {"from": "gpt", "value": "pyautogui.click(x=9999, y=9999)"},  # invalid scale dropped
                {"from": "human", "value": "Click C"},
                {"from": "gpt", "value": "pyautogui.click(x=500, y=500)"},
            ],
        },
        orig_w=1920,
        orig_h=1080,
    )
    assert [m.instruction for m in multi] == ["Click A", "Click C"]


# ---------------- Phase 2: Grounding RLVR (GRPO) ----------------


def test_phase2_grpo_filter_rewards_kl_and_cpu_step() -> None:
    # 1. filter_bbox_only_packs strictly excludes uground / is_point_only and oversamples tiny icons 3x
    packs = [
        MultiQueryPack(image_sha256="1" * 64, jpeg_bytes=b"x", orig_w=1920, orig_h=1080, source_name="uground", queries=[{"instruction": "pt", "bbox_norm1000": [500.0, 500.0, 500.0, 500.0], "point_norm1000": [500.0, 500.0], "is_point_only": True}]),
        MultiQueryPack(image_sha256="2" * 64, jpeg_bytes=b"x", orig_w=3840, orig_h=2160, source_name="osatlas_windows", queries=[{"instruction": "tiny", "bbox_norm1000": [10.0, 10.0, 15.0, 18.0], "point_norm1000": [12.5, 14.0], "is_point_only": False}]),
        MultiQueryPack(image_sha256="3" * 64, jpeg_bytes=b"x", orig_w=1920, orig_h=1080, source_name="osatlas_linux", queries=[{"instruction": "big", "bbox_norm1000": [100.0, 100.0, 300.0, 300.0], "point_norm1000": [200.0, 200.0], "is_point_only": False}]),
    ]
    fp, fw = filter_bbox_only_packs(packs, tiny_px_threshold=30.0, tiny_icon_mult=3.0)
    assert len(fp) == 2
    assert fw == [3.0, 1.0]

    # 2. Exact rewards: Stage 2/3 & Stage 1
    bbox = torch.tensor([[100.0, 100.0, 120.0, 120.0]])
    coords = torch.tensor([[[110.0, 110.0], [130.0, 110.0], [900.0, 900.0]]])
    orig_wh = torch.tensor([[1000.0, 1000.0]])
    r2 = compute_grpo_rewards(coords, bbox, stage="stage2", orig_wh=orig_wh, r_scale_px=25.0)["reward"][0]
    assert math.isclose(float(r2[0].item()), 1.25, abs_tol=1e-4)  # inside: 1.0 + 0.25*exp(0)
    assert math.isclose(float(r2[1].item()), 0.25 * math.exp(-10.0 / 25.0), abs_tol=1e-4)
    assert float(r2[2].item()) < 1e-6

    r1 = compute_grpo_rewards(coords, bbox, stage="stage1", orig_wh=torch.tensor([[3840.0, 2160.0]]))["reward"][0]
    assert math.isclose(float(r1[0].item()), 1.65, abs_tol=1e-5)  # 0.5 mid + 0.3 fine + 0.5 hit + 0.35 dense(d=0)
    assert float(r1[2].item()) > 0.0 and float(r1[2].item()) < float(r1[0].item())

    # 3. Tile routing loss masks zero-variance groups and rewards GT tile
    t_logits = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    t_gt = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])  # row 1 has zero variance -> masked!
    tl, tparts = compute_tile_routing_loss(t_logits, t_gt)
    tl.backward()
    assert float(tparts["tile_active_frac"].item()) == 0.5
    assert t_logits.grad[0, 1] < 0.0  # gradient pushes GT tile logit UP!
    assert torch.all(t_logits.grad[1] == 0.0)  # zero-variance group masked!

    # 4. GRPO loss: zero KL when new==ref, positive KL when diverged, zero PG grad on zero-variance rewards
    lp_same = torch.tensor([[-1.0, -2.0, -1.5]], requires_grad=True)
    _, parts_same = compute_grpo_loss(lp_same, lp_same.detach(), lp_same.detach(), torch.tensor([[1.0, 1.0, 1.0]]))
    assert float(parts_same["grpo_kl"].item()) == 0.0
    assert float(parts_same["grpo_active_frac"].item()) == 0.0

    lp_div = torch.tensor([[-0.5, -2.5, -1.5]], requires_grad=True)
    loss_div, parts_div = compute_grpo_loss(lp_div, lp_same.detach(), lp_same.detach(), torch.tensor([[1.2, 0.1, 0.0]]))
    assert float(parts_div["grpo_kl"].item()) > 0.0
    loss_div.backward()
    assert lp_div.grad is not None and float(lp_div.grad.abs().sum().item()) > 0.0

    # 5. Chained rollout rewards
    cr = compute_chained_rollout_rewards([100, 100, 120, 120], [0, 0, 1000, 1000], [110, 110], [110, 110], [110, 110], 2000, 1000)
    assert cr["e2e_hit"] == 1.0 and cr["tile_reward"] == 1.0

    # 6. End-to-end CPU GRPO training loop + strict MFU gate enforcement
    torch.manual_seed(0)
    ptr_head = PointerAttentionHead(d_model=16, pointer_dim=8, subpatch_hidden=8)
    ref_head = PointerAttentionHead(d_model=16, pointer_dim=8, subpatch_hidden=8)
    ref_head.load_state_dict(ptr_head.state_dict())
    act_h = torch.randn(2, 16)
    pt = torch.randn(2, 16, 16)
    opt = torch.optim.AdamW(ptr_head.parameters(), lr=1e-3, weight_decay=0.0)
    batch = {
        "target_bbox_norm1000": torch.tensor([[0.0, 0.0, 250.0, 250.0], [750.0, 750.0, 1000.0, 1000.0]]),
        "orig_wh": torch.tensor([[512.0, 416.0], [512.0, 416.0]]),
        "sample_weight": torch.tensor([1.0, 1.0]),
        "present_target": torch.tensor([1.0, 1.0]),
        "is_point_only": torch.tensor([False, False]),
    }

    def _fwd(_b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        l, s, _ = ptr_head(act_h, pt)
        return {"pointer_logits": l, "subpatch_xy": s}

    def _ref_fwd(_b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        l, s, _ = ref_head(act_h, pt)
        return l, s

    res = run_stage_a_grpo_training(
        _fwd,
        _ref_fwd,
        opt,
        lambda _step: ("stage2", batch),
        list(ptr_head.parameters()),
        {"stage2": (4, 4)},
        cfg=StageAGrpoConfig(group_size=8, opt_steps=5),
        device_type="cpu",
    )
    assert res["steps"] == 5 and math.isfinite(res["final"]["grpo_total"])
    assert not torch.equal(ptr_head.q_proj.weight, ref_head.q_proj.weight)

    with pytest.raises(RuntimeError, match="MFU"):
        run_stage_a_grpo_training(
            _fwd,
            _ref_fwd,
            opt,
            lambda _step: ("stage2", batch),
            list(ptr_head.parameters()),
            {"stage2": (4, 4)},
            cfg=StageAGrpoConfig(opt_steps=1),
            device_type="tpu",
            measured_mfu=0.10,
        )


# ---------------- Neon Adversarial Gate #667 Regression Tests ----------------


def test_gate667_p0_1_stationary_grpo_ref_no_optimized_module_or_device_thrash() -> None:
    from run_v6e_stage_a_v2_pipeline import build_stationary_grpo_ref

    class _SubMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(8, 8)
            self.layers = nn.ModuleList([nn.Linear(8, 8)])
            self.gradient_checkpointing = True
            self.gc_disabled = False
            self.disable_req_called = False
            self._require_grads_hook = None
            self.enable_input_require_grads()

        def gradient_checkpointing_disable(self) -> None:
            self.gc_disabled = True
            self.gradient_checkpointing = False

        def enable_input_require_grads(self) -> None:
            def make_inputs_require_grad(_module: nn.Module, _inp: Any, output: Any) -> None:
                if hasattr(output, "requires_grad_"):
                    output.requires_grad_(True)

            self._require_grads_hook = self.register_forward_hook(make_inputs_require_grad)

        def disable_input_require_grads(self) -> None:
            self.disable_req_called = True
            if self._require_grads_hook is not None:
                self._require_grads_hook.remove()
                self._require_grads_hook = None

    class _Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _SubMod()
            self.vision_tower = _SubMod()
            self.gradient_checkpointing = True
            self.gc_disabled = False
            self.to_calls = 0

        def gradient_checkpointing_disable(self) -> None:
            self.gc_disabled = True
            self.gradient_checkpointing = False

        def to(self, *args: Any, **kwargs: Any) -> "_Inner":
            self.to_calls += 1
            return super().to(*args, **kwargs)

    class _Base(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _Inner()

    # 1a-i: Root OptimizedModule CARRYING _orig_mod MUST be rejected (no unwrap bypass!).
    OptimizedModule = type("OptimizedModule", (nn.Module,), {})
    fake_wrapped = OptimizedModule()
    fake_wrapped._orig_mod = _Base()
    fake_wrapped.model = _Inner()
    head = PointerAttentionHead(d_model=8, pointer_dim=8, subpatch_hidden=8)
    with pytest.raises(RuntimeError, match="BEFORE torch.compile"):
        build_stationary_grpo_ref(fake_wrapped, head, device=torch.device("cpu"), compile_mode="none")

    # 1a-ii: Nested submodule OptimizedModule MUST also be rejected!
    nested_wrapped = _Base()
    sub_opt = OptimizedModule()
    sub_opt._orig_mod = nn.Linear(8, 8)
    nested_wrapped.model.vision_tower.layers[0] = sub_opt
    with pytest.raises(RuntimeError, match="BEFORE torch.compile"):
        build_stationary_grpo_ref(nested_wrapped, head, device=torch.device("cpu"), compile_mode="none")

    # 1b: Even if a stray make_inputs_require_grad hook (without _require_grads_hook handle)
    #     and gradient_checkpointing=True exist on language_model / vision_tower, ref strips ALL!
    base = _Base().train()

    def _stray_make_inputs_require_grad(_m: nn.Module, _i: Any, _o: Any) -> None:
        return None

    base.model.language_model.register_forward_hook(_stray_make_inputs_require_grad)
    base.model.vision_tower.register_forward_hook(_stray_make_inputs_require_grad)

    ref_base, ref_inner, ref_head = build_stationary_grpo_ref(base, head, device=torch.device("cpu"), compile_mode="none")
    assert ref_base is not base and ref_head is not head
    assert not ref_base.training and not ref_head.training
    assert ref_inner.gc_disabled is True and ref_inner.gradient_checkpointing is False
    for attr in ("language_model", "vision_tower"):
        sub = getattr(ref_inner, attr)
        assert sub.gradient_checkpointing is False
        assert sub.gc_disabled is True
        assert sub.disable_req_called is True
        assert sub._require_grads_hook is None
        assert len(sub._forward_hooks) == 0
    assert all(not p.requires_grad for p in ref_base.parameters())
    assert all(not p.requires_grad for p in ref_head.parameters())

    # Verify ordering in _make_fresh_v2_bundle + ref_weights_gib HBM accounting in _train_run.
    pipe_src = (
        Path("training/stage_a/train_loop.py").read_text(encoding="utf-8")
        + Path("training/stage_a/hbm_preflight.py").read_text(encoding="utf-8")
    )
    idx_ref = pipe_src.index("build_stationary_grpo_ref(")
    idx_ref_call = pipe_src.index("ref_base, ref_inner, ref_head = build_stationary_grpo_ref(")
    idx_ac_call = pipe_src.index("ckpt_enabled = _maybe_enable_activation_checkpointing(inner, use_ac)")
    assert idx_ref < idx_ref_call < idx_ac_call
    assert 'hbm["ref_weights_gib"] = ref_weights_gib' in pipe_src
    assert 'round((1_918_000_000 * 2.0) / float(1024 ** 3), 2)' in pipe_src

    # Verify ZERO device moves during run_stage_a_grpo_step!
    calls_before = ref_inner.to_calls
    act_h = torch.randn(2, 8)
    pt = torch.randn(2, 16, 8)
    l_pol, s_pol, _ = head(act_h, pt)
    with torch.no_grad():
        l_ref, s_ref, _ = ref_head(act_h, pt)
    batch = {
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 200.0, 200.0], [500.0, 500.0, 600.0, 600.0]]),
        "orig_wh": torch.tensor([[512.0, 416.0], [512.0, 416.0]]),
        "sample_weight": torch.tensor([1.0, 1.0]),
        "present_target": torch.tensor([1.0, 1.0]),
        "is_point_only": torch.tensor([False, False]),
    }
    loss, _ = run_stage_a_grpo_step(
        {"pointer_logits": l_pol, "subpatch_xy": s_pol},
        batch,
        l_ref,
        s_ref,
        grid_h=4,
        grid_w=4,
        stage="stage2",
    )
    loss.backward()
    assert ref_inner.to_calls == calls_before


def test_gate667_p0_2_stage2_and_midcrop_orig_wh_4k_20px_icon() -> None:
    # 4K (3840x2160) image with a 20x20px icon at center (1920, 1080)
    w4k, h4k = 3840, 2160
    x0_px, y0_px, x1_px, y1_px = 1910.0, 1070.0, 1930.0, 1090.0
    bx_4k = [x0_px / w4k * 1000.0, y0_px / h4k * 1000.0, x1_px / w4k * 1000.0, y1_px / h4k * 1000.0]
    pt_4k = [0.5 * (bx_4k[0] + bx_4k[2]), 0.5 * (bx_4k[1] + bx_4k[3])]
    pack = MultiQueryPack(
        image_sha256="d" * 64,
        jpeg_bytes=encode_image_to_jpeg_bytes(Image.new("RGB", (w4k, h4k), (20, 20, 20))),
        orig_w=w4k,
        orig_h=h4k,
        source_name="osatlas_windows",
        queries=[{"instruction": "20px icon", "bbox_norm1000": bx_4k, "point_norm1000": pt_4k, "is_point_only": False}],
    )

    # Stage 1 full view -> [3840, 2160]
    s1_full = build_multiquery_pack_sample(pack, stage="stage1", pack_size_k=1, rng=random.Random(1), multiscale_prob=0.0)
    assert s1_full["orig_wh"][0].tolist() == [3840.0, 2160.0]

    # Stage 1 multiscale mid-crop -> [crop_w, crop_h]
    s1_mid = build_multiquery_pack_sample(pack, stage="stage1", pack_size_k=1, rng=random.Random(1), multiscale_prob=1.0)
    mid_tf = s1_mid["transform"]
    assert s1_mid["orig_wh"][0].tolist() == [float(mid_tf.crop_w), float(mid_tf.crop_h)]

    # Stage 2 1:1 native 512x416 crop -> [512, 416]
    s2 = build_multiquery_pack_sample(pack, stage="stage2", pack_size_k=1, jitter_px=0.0, rng=random.Random(1))
    assert s2["orig_wh"][0].tolist() == [512.0, 416.0]

    # HardFocusGroundingLoss MUST compute true 20x20px -> small_w = sqrt(625/400) = 1.25x (NOT 1.0x!)
    bx_s2 = s2["target_bbox_norm1000"][0:1]
    loss_fn = HardFocusGroundingLoss(grid_h=13, grid_w=16, img_h=416, img_w=512, small_target_px=25.0, rho1_mode="off")
    sw = loss_fn._compute_small_target_weights(bx_s2, orig_wh=s2["orig_wh"][0:1], is_point_only=s2["is_point_only"][0:1])
    assert math.isclose(float(sw[0].item()), 1.25, abs_tol=1e-2)

    # GRPO reward for a 10px horizontal miss -> r_dist = 0.25 * exp(-10/25) = 0.1676 (NOT 75px -> 0.0124!)
    miss_dx_norm = (10.0 / 512.0) * 1000.0
    miss_pt = torch.tensor([[[float(bx_s2[0, 2].item()) + miss_dx_norm, float(s2["target_point_norm1000"][0, 1].item())]]])
    rew = compute_grpo_rewards(miss_pt, bx_s2, stage="stage2", orig_wh=s2["orig_wh"][0:1], r_scale_px=25.0)
    assert math.isclose(float(rew["d_box_px"][0, 0].item()), 10.0, abs_tol=0.1)
    assert math.isclose(float(rew["r_dist"][0, 0].item()), 0.25 * math.exp(-10.0 / 25.0), abs_tol=1e-3)


def test_gate667_p0_3_grpo_present_head_tile_routing_simcc_grads_and_deferred_sync() -> None:
    torch.manual_seed(7)
    cfg = ExecutionerConfig(d_model=16, pointer_dim=8, subpatch_hidden=8, present_hidden=12, chunk_k=1)
    head = ExecutionerActionHeads(cfg)
    ref_head = ExecutionerActionHeads(cfg)
    ref_head.load_state_dict(head.state_dict())
    simcc = SimCCAuxHead(d_model=16, n_bins_x=32, n_bins_y=32)

    act_h = torch.randn(4, 16)
    pt = torch.randn(4, 16, 8 * 2)  # d_model=16
    pmask = torch.ones(4, 16, dtype=torch.bool)
    pred = head(act_h, pt, patch_mask=pmask, grid_hw=(4, 4))
    with torch.no_grad():
        ref_pred = ref_head(act_h, pt, patch_mask=pmask, grid_hw=(4, 4))
    simcc_logits = simcc(act_h)

    batch = {
        "target_bbox_norm1000": torch.tensor([
            [100.0, 100.0, 250.0, 250.0],
            [0.0, 0.0, 0.0, 0.0],
            [600.0, 600.0, 800.0, 800.0],
            [200.0, 200.0, 400.0, 400.0],
        ]),
        "target_point_norm1000": torch.tensor([[175.0, 175.0], [500.0, 500.0], [700.0, 700.0], [300.0, 300.0]]),
        "orig_wh": torch.tensor([[512.0, 416.0]] * 4),
        "sample_weight": torch.tensor([1.0, 1.0, 1.0, 1.0]),
        "present_target": torch.tensor([1.0, 0.0, 1.0, 1.0]),
        "is_point_only": torch.tensor([False, False, False, False]),
        "tile_contains_gt_4": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    }
    loss, parts = run_stage_a_grpo_step(
        pred=pred,
        batch=batch,
        ref_pointer_logits=ref_pred["pointer_logits"],
        ref_subpatch_xy=ref_pred["subpatch_xy"],
        grid_h=4,
        grid_w=4,
        stage="stage2",
        cfg=StageAGrpoConfig(group_size=8, present_bce_weight=0.5, tile_loss_weight=0.25, simcc_aux_weight=0.1),
        simcc_head=simcc,
        simcc_logits=simcc_logits,
    )
    loss.backward()
    assert "grpo_present_bce" in parts and "tile_rl_loss" in parts and "grpo_simcc_aux" in parts
    assert head.pointer.present_head[2].weight.grad is not None
    assert float(head.pointer.present_head[2].weight.grad.abs().sum().item()) > 0.0
    assert simcc.proj.weight.grad is not None
    assert float(simcc.proj.weight.grad.abs().sum().item()) > 0.0
    assert head.pointer.q_proj.weight.grad is not None
    assert float(head.pointer.q_proj.weight.grad.abs().sum().item()) > 0.0

    # Deferred sync: log_every=5 over 5 steps records 1 host-synced summary (not 5 per-step syncs).
    opt = torch.optim.AdamW(list(head.parameters()) + list(simcc.parameters()), lr=1e-4)
    res = run_stage_a_grpo_training(
        lambda _b: head(act_h, pt, patch_mask=pmask, grid_hw=(4, 4)),
        lambda _b: (ref_pred["pointer_logits"], ref_pred["subpatch_xy"]),
        opt,
        lambda _s: ("stage2", batch),
        list(head.parameters()),
        {"stage2": (4, 4)},
        cfg=StageAGrpoConfig(group_size=4, opt_steps=5, log_every=5),
        device_type="cpu",
    )
    assert res["steps"] == 5 and len(res["history"]) == 1


def test_gate667_p1_4_standalone_eval_rich_dict_no_keyerror() -> None:
    from eval_stage_a import predict_three_stage_zero_gt, predict_two_stage_zero_gt

    img = Image.new("RGB", (2400, 1600), (30, 40, 50))

    def _rich_fn(_im: Any, _instr: str) -> dict[str, Any]:
        return {
            "xy_norm1000": [400.0, 500.0],
            "unified_xy_norm1000": [420.0, 510.0],
            "simcc_local_xy_norm1000": [430.0, 520.0],
            "fused_local_xy_norm1000": [425.0, 515.0],
            "present_logit": 1.2,
            "ptr_peak_conf": 0.9,
        }

    r2 = predict_two_stage_zero_gt(img, "click", _rich_fn, _rich_fn, coord_mode="unified")
    assert len(r2["stage1_xy_norm1000"]) == 2 and len(r2["stage2_xy_norm1000"]) == 2
    assert r2["stage1_lb_xy_norm1000"] == [420.0, 510.0]

    # P1-4 cross-harness parity: on high-res (>=2000px), BOTH 2-stage and 3-stage route Stage 1
    # via pure 2D pointer ("unified" = [420, 510]) by default while Stage 2/3 stay in coord_mode!
    r2_fused = predict_two_stage_zero_gt(img, "click", _rich_fn, _rich_fn, coord_mode="fused_local")
    assert r2_fused["stage1_lb_xy_norm1000"] == [420.0, 510.0]
    assert r2_fused["stage2_crop_xy_norm1000"] == [425.0, 515.0]

    r3 = predict_three_stage_zero_gt(img, "click", _rich_fn, _rich_fn, coord_mode="fused_local")
    assert r3["used_three_stage"] is True
    assert r3["stage1_lb_xy_norm1000"] == [420.0, 510.0]
    assert r3["stage2_mid_xy_norm1000"] == [425.0, 515.0]
    assert r3["stage3_crop_xy_norm1000"] == [425.0, 515.0]

    # Explicit opt-out restores fused_local on Stage-1 too:
    r3_optout = predict_three_stage_zero_gt(
        img, "click", _rich_fn, _rich_fn, coord_mode="fused_local", stage1_high_res_unified=False
    )
    assert r3_optout["stage1_lb_xy_norm1000"] == [425.0, 515.0]


def test_gate667_p1_5_cli_overrides_sweep_rho1_tiled_modes_and_standalone_ema() -> None:
    # 1. Explicit CLI overrides WIN over cached summary.json on --stage train,
    #    while non-explicit keys keep cached winner values.
    cached = {
        "sweep_winner": {
            "name": "tpu_muon_robust_trim_simcc",
            "cfg": {
                "stage1_batch_images": 12,
                "stage2_batch_images": 24,
                "rho1_mode": "robust_trim",
                "lr_llm": 1e-3,
                "ema_decay": 0.995,
                "coord_mode": "fused",
                "hard_neg_prob": 0.25,
            },
        }
    }
    args = parse_pipeline_args([
        "--stage", "train",
        "--lr-llm", "2e-4",
        "--ema-decay", "0.0",
        "--default-rho1-mode", "off",
        "--coord-mode", "unified",
    ])
    _, w_cfg = resolve_winner_config(args, cached)
    assert w_cfg["lr_llm"] == 2e-4
    assert w_cfg["ema_decay"] == 0.0
    assert w_cfg["rho1_mode"] == "off"
    assert w_cfg["coord_mode"] == "unified"
    assert w_cfg["hard_neg_prob"] == 0.25  # preserved because not explicitly passed!

    # 2. Verify sweep honors --default-rho1-mode, preflight resets tpu_pg,
    #    full tiled2x2 report includes unified/simcc_local/fused_local, and EMA tracks base.
    pipe_src = (
        Path("training/run_v6e_stage_a_v2_pipeline.py").read_text(encoding="utf-8")
        + Path("training/stage_a/train_loop.py").read_text(encoding="utf-8")
        + Path("training/stage_a/eval_batched.py").read_text(encoding="utf-8")
    )
    assert 'sw_rho1 = str(getattr(args, "default_rho1_mode", "off"))' in pipe_src
    assert 'opt_m.init_param_group(dict(active))' in pipe_src
    assert 'opt_a.init_param_group(dict(active))' in pipe_src
    assert '"unified": [x.get("p_unified", x["p3_tiled"]) for x in sub]' in pipe_src
    assert '"simcc_local": [x.get("p_simcc_local", x["p3_tiled"]) for x in sub]' in pipe_src
    assert '"fused_local": [x.get("p_fused_local", x["p3_tiled"]) for x in sub]' in pipe_src

    tl_src = Path("training/stage_a/train_loop.py").read_text(encoding="utf-8")
    assert 'ema_mods: dict[str, torch.nn.Module] = {"base": base, "head": head}' in tl_src
    assert 'ema_tracker.apply_to_modules(active_ema_mods)' in tl_src
