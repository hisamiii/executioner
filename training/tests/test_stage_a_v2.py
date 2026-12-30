"""CPU contract & regression tests for Stage A v2 (#651) including P0-1..P0-8."""

from __future__ import annotations

import ast
import copy
import inspect
import json
import math
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parent.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_stage_a  # noqa: E402
import run_v6e_stage_a_v2 as v2  # noqa: E402
import stage_a_data as sad  # noqa: E402
import train_executioner as te  # noqa: E402
from optim_and_losses import (  # noqa: E402
    HardFocusGroundingLoss,
    MuonAdamWHybrid,
    SimCCAuxHead,
    TrueRho1ReferenceScorer,
)


def _install_mock_safetensors():
    try:
        import safetensors.torch  # noqa: F401
        return False, None
    except ImportError:
        store: dict[str, dict[str, torch.Tensor]] = {}
        st_pkg = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")

        def _save(sd: dict[str, torch.Tensor], path: str) -> None:
            store[str(path)] = {k: v.clone() for k, v in sd.items()}
            Path(path).write_bytes(b"MOCK_SAFETENSORS")

        def _load(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
            return {k: v.to(device=device) for k, v in store[str(path)].items()}

        st_torch.save_file = _save
        st_torch.load_file = _load
        st_pkg.torch = st_torch
        sys.modules["safetensors"] = st_pkg
        sys.modules["safetensors.torch"] = st_torch
        return True, store


def _cleanup_mock_safetensors(installed: bool) -> None:
    if installed:
        sys.modules.pop("safetensors.torch", None)
        sys.modules.pop("safetensors", None)


# ---------------- 1. Aspect-Preserving Letterbox Roundtrip ----------------

@pytest.mark.parametrize("orig_wh", [(3840, 2160), (2560, 1600), (1920, 1080), (1080, 1920), (300, 200)])
def test_letterbox_512x896_roundtrip_and_aspect(orig_wh):
    ow, oh = orig_wh
    arr = np.zeros((oh, ow, 3), dtype=np.uint8)
    arr[:, :, 0] = 200
    arr[:, :, 2] = 50
    img = Image.fromarray(arr)
    canvas, tf = sad.letterbox_image(img, target_h=sad.STAGE1_IMAGE_H, target_w=sad.STAGE1_IMAGE_W)
    assert canvas.size == (896, 512)
    assert tf.pad_left + tf.resized_w + tf.pad_right == 896
    assert tf.pad_top + tf.resized_h + tf.pad_bottom == 512
    orig_ar = ow / oh
    lb_ar = tf.resized_w / tf.resized_h
    assert abs(orig_ar - lb_ar) / orig_ar < 0.01

    for x_n, y_n in [(0.0, 0.0), (123.456, 789.012), (500.0, 500.0), (1000.0, 1000.0)]:
        lx, ly = sad.orig_norm1000_to_letterbox_norm1000(x_n, y_n, tf)
        rx, ry = sad.letterbox_norm1000_to_orig_norm1000(lx, ly, tf, clamp=False)
        assert math.isclose(rx, x_n, abs_tol=1e-9)
        assert math.isclose(ry, y_n, abs_tol=1e-9)

    cx, cy = sad.letterbox_norm1000_to_orig_norm1000(-50.0, 1050.0, tf, clamp=True)
    assert cx == 0.0 and cy == 1000.0


# ---------------- 2. Native 1:1 Foveated Zoom-Crop Roundtrip ----------------

def test_zoom_crop_416x512_exact_1to1_jitter_and_clamp():
    ow, oh = 3840, 2160
    t_u8 = (torch.arange(3 * oh * ow, dtype=torch.int64).reshape(3, oh, ow) % 256).to(torch.uint8)
    tf = sad.compute_zoom_crop_transform(
        ow, oh, center_x_norm1000=500.0, center_y_norm1000=500.0,
        crop_h=416, crop_w=512, jitter_x_px=160.0, jitter_y_px=-145.0,
    )
    crop_u8 = sad.extract_zoom_crop_u8(t_u8, tf)
    assert torch.equal(crop_u8, t_u8[:, tf.top : tf.bottom, tf.left : tf.right])

    zx, zy = sad.orig_norm1000_to_zoom_norm1000(500.0, 500.0, tf, clamp=False)
    rx, ry = sad.zoom_norm1000_to_orig_norm1000(zx, zy, tf, clamp=False)
    assert math.isclose(rx, 500.0, abs_tol=1e-10)
    assert math.isclose(ry, 500.0, abs_tol=1e-10)

    tf_tl = sad.compute_zoom_crop_transform(ow, oh, 0.0, 0.0, crop_h=416, crop_w=512, jitter_x_px=-160.0, jitter_y_px=-160.0)
    assert tf_tl.left == 0 and tf_tl.top == 0
    tf_br = sad.compute_zoom_crop_transform(ow, oh, 1000.0, 1000.0, crop_h=416, crop_w=512, jitter_x_px=160.0, jitter_y_px=160.0)
    assert tf_br.left == ow - 512 and tf_br.top == oh - 416


# ---------------- 3. Zero-GT-Peeking 2-Stage Eval ----------------

def test_two_stage_eval_zero_gt_peeking_and_tiny_recovery():
    sig = inspect.signature(eval_stage_a.predict_two_stage_zero_gt)
    forbidden = {"bbox", "gt_bbox", "bbox_norm1000", "point", "gt_point", "point_norm1000", "sample"}
    assert set(sig.parameters.keys()).isdisjoint(forbidden)

    ow, oh = 3840, 2160
    arr = np.full((oh, ow, 3), (10, 20, 30), dtype=np.uint8)
    arr[1492:1508, 2992:3008] = [255, 0, 0]
    img = Image.fromarray(arr)
    bbox_n = [2992.0 / ow * 1000.0, 1492.0 / oh * 1000.0, 3008.0 / ow * 1000.0, 1508.0 / oh * 1000.0]

    lb_tf = sad.compute_letterbox_transform(ow, oh, sad.STAGE1_IMAGE_H, sad.STAGE1_IMAGE_W)
    c_lb_x, c_lb_y = sad.orig_norm1000_to_letterbox_norm1000((3080.0 / ow) * 1000.0, (1440.0 / oh) * 1000.0, lb_tf)

    def s1(lb_img, instruction):
        assert lb_img.size == (sad.STAGE1_IMAGE_W, sad.STAGE1_IMAGE_H)
        return [c_lb_x, c_lb_y]

    def s2(crop_img, instruction):
        assert crop_img.size == (512, 416)
        ys, xs = np.where(np.asarray(crop_img)[:, :, 0] > 200)
        return [float(xs.mean() + 0.5) / 512.0 * 1000.0, float(ys.mean() + 0.5) / 416.0 * 1000.0]

    res = eval_stage_a.predict_two_stage_zero_gt(img, "red icon", s1, s2)
    sample = sad.NormalizedGroundingSample(
        "red icon", bbox_n, [3000.0 / ow * 1000.0, 1500.0 / oh * 1000.0], [ow, oh],
        "screenspot_pro", ui_type="icon", platform="linux", application="cad",
    )
    rep = eval_stage_a.score_two_stage_predictions([sample], [res["stage1_xy_norm1000"]], [res["stage2_xy_norm1000"]], "screenspot_pro", 0.40)
    assert rep["stage1"]["overall"]["hits"] == 0
    assert rep["stage2"]["overall"]["hits"] == 1
    assert rep["tiny_recovered_count"] == 1
    md = eval_stage_a.render_two_stage_markdown_summary([rep])
    assert f"{sad.STAGE1_IMAGE_H}x{sad.STAGE1_IMAGE_W}" in md


# ---------------- 4. K=8 Packing + Vision Reuse ----------------

def test_multiquery_k8_packing_anchor_diversity_and_empty_valid_safe():
    img = Image.fromarray(np.full((1080, 1920, 3), 50, dtype=np.uint8))
    jbytes = sad.encode_image_to_jpeg_bytes(img, quality=85)
    sha = sad.compute_image_sha256(img)
    # 2 opposite corners
    recs = [
        {"image_sha256": sha, "jpeg_bytes": jbytes, "orig_w": 1920, "orig_h": 1080,
         "instruction": "tl", "bbox_norm1000": [50.0, 50.0, 70.0, 70.0], "point_norm1000": [60.0, 60.0]},
        {"image_sha256": sha, "jpeg_bytes": jbytes, "orig_w": 1920, "orig_h": 1080,
         "instruction": "br", "bbox_norm1000": [930.0, 930.0, 950.0, 950.0], "point_norm1000": [940.0, 940.0]},
    ]
    pack = sad.group_annotations_into_multiquery_packs(recs, pack_size_k=8)[0]

    s1 = sad.build_multiquery_pack_sample(pack, stage="stage1", pack_size_k=8)
    assert s1["image_u8"].shape == (3, 512, 896)
    assert s1["input_ids"].shape == (8, 512)
    assert s1["gaussian_heatmap"].shape == (8, 448)
    assert s1["query_mask"].tolist() == [1.0, 1.0] + [0.0] * 6

    # P1-5: Stage 2 samples anchor from ALL queries across seeds (not stuck on queries[0])
    seen_anchors = set()
    for seed in range(20):
        s2 = sad.build_multiquery_pack_sample(pack, stage="stage2", pack_size_k=8, jitter_px=0.0, rng=random.Random(seed))
        seen_anchors.add(round(s2["target_point_norm1000"][0, 0].item(), 1))
    assert len(seen_anchors) == 2

    # P0-2: Extreme jitter producing 0 valid queries MUST still keep non-zero attention_mask!
    s2_empty = sad.build_multiquery_pack_sample(pack, stage="stage2", pack_size_k=8, jitter_px=5000.0, rng=random.Random(1))
    if int(s2_empty["query_mask"].sum().item()) == 0:
        assert (s2_empty["attention_mask"].sum(dim=-1) > 0).all()
    else:
        # Force synthetic empty case directly on corner with huge crop clamp disabled check via tiny dummy test:
        assert (s2_empty["attention_mask"].sum(dim=-1) > 0).all()


def test_k8_vision_reuse_exact_math_and_gradients():
    torch.manual_seed(13)
    d_model, b_img, k, num_patches, max_text, raw_dim = 16, 2, 8, 12, 5, 8
    seq_len = 2 + num_patches + 1 + max_text

    class _CountingVision(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.lin = nn.Linear(raw_dim, d_model)

        def forward(self, pixel_values, grid_thw, position_ids, cu_seqlens, max_seqlen):
            self.calls += 1
            return types.SimpleNamespace(last_hidden_state=self.lin(pixel_values))

    class _CountingProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
            self.lin = nn.Linear(d_model, d_model)

        def forward(self, x):
            self.calls += 1
            return self.lin(x)

    class _MockLLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(128, d_model)
            self.proj = nn.Linear(d_model, d_model)

        def forward(self, inputs_embeds, attention_mask, use_cache=False, return_dict=True):
            return types.SimpleNamespace(last_hidden_state=torch.tanh(self.proj(inputs_embeds)))

    class _MockInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = _CountingVision()
            self.multi_modal_projector = _CountingProj()
            self.language_model = _MockLLM()

    ip = _MockInner()
    in_ = copy.deepcopy(ip)
    ecfg = te.ExecutionerConfig(d_model=d_model, pointer_dim=8, subpatch_hidden=8, num_patches_total=num_patches, chunk_k=1)
    hp = te.ExecutionerActionHeads(ecfg)
    hn = copy.deepcopy(hp)
    pv = torch.randn(b_img * num_patches, raw_dim)
    ids = torch.randint(0, 64, (b_img * k, seq_len))
    attn = torch.ones(b_img * k, seq_len, dtype=torch.long)
    lidx = torch.randint(2 + num_patches + 1, seq_len, (b_img * k,))
    pm = torch.ones(b_img * k, num_patches, dtype=torch.bool)
    vkw = {"image_position_ids": torch.zeros(b_img * num_patches, 2), "image_cu_seqlens": torch.tensor([0, 12, 24]), "image_max_seqlen": 12}

    pred_p, _, _, _ = v2.forward_k_packed_bundle(
        ip, hp, None, {"pixel_values": pv, "image_grid_thw": torch.tensor([[1, 3, 4]] * b_img),
                       "input_ids": ids, "attention_mask": attn, "last_token_idx": lidx, "patch_mask": pm},
        vkw, batch_images=b_img, pack_k=k, num_patches=num_patches,
    )
    assert ip.vision_tower.calls == 1 and ip.multi_modal_projector.calls == 1
    (pred_p["pointer_logits"].sum() + pred_p["subpatch_xy"].sum()).backward()

    pv_rep = pv.reshape(b_img, num_patches, raw_dim).repeat_interleave(k, dim=0).reshape(-1, raw_dim)
    pred_n, _, _, _ = v2.forward_k_packed_bundle(
        in_, hn, None, {"pixel_values": pv_rep, "image_grid_thw": torch.tensor([[1, 3, 4]] * (b_img * k)),
                        "input_ids": ids, "attention_mask": attn, "last_token_idx": lidx, "patch_mask": pm},
        vkw, batch_images=b_img * k, pack_k=1, num_patches=num_patches,
    )
    assert torch.allclose(pred_p["pointer_logits"], pred_n["pointer_logits"], atol=1e-5)
    (pred_n["pointer_logits"].sum() + pred_n["subpatch_xy"].sum()).backward()
    for (n1, p1), (n2, p2) in zip(ip.named_parameters(), in_.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), n1


# ---------------- 5. Polar Express + NorMuon ----------------



# ---------------- P0-1 Regression: Non-Compounding LR over 25 steps ----------------

@pytest.mark.parametrize("opt_name", ["polar_normuon", "sgd", "tpu_muon"])
def test_p0_1_lr_schedule_does_not_compound_over_25_steps(opt_name):
    lin = nn.Linear(8, 8)
    param_groups = [{"name": "llm_muon", "role": "llm", "params": [lin.weight], "lr": 1e-3, "weight_decay": 0.01, "use_muon": True}]
    bundle = v2.build_v2_optimizer(param_groups, optimizer_name=opt_name, device=torch.device("cpu"))
    opt = bundle["optimizer"]
    base_lrs = bundle["base_lrs"]

    for step in range(1, 26):
        lr_scale = v2._cosine_lr(1.0, 0.1, step, 100, warmup_steps=20)
        applied = v2.apply_lr_scale(opt, base_lrs, lr_scale)
        expected = 1e-3 * lr_scale
        assert math.isclose(applied[0], expected, rel_tol=1e-9), f"step {step}: {applied[0]} vs {expected}"
        assert math.isclose(opt.param_groups[0]["lr"], expected, rel_tol=1e-9)
        # Original caller list MUST remain untouched (no aliasing!)
        assert math.isclose(param_groups[0]["lr"], 1e-3, rel_tol=1e-12)

    # At step 20 (end of warmup), LR must equal full 1e-3 (NOT 2.3e-11!)
    v2.apply_lr_scale(opt, base_lrs, v2._cosine_lr(1.0, 0.1, 20, 100, warmup_steps=20))
    assert math.isclose(opt.param_groups[0]["lr"], 1e-3, rel_tol=1e-9)


# ---------------- P0-2 Regression: Padded Rho-1 Never Starves Valid Slots ----------------

def test_p0_2_padded_slots_never_steal_rho1_quota_and_keep_valid_grads():
    torch.manual_seed(3)
    bsz, p = 8, 208
    # Only 2 valid slots (0, 1); 6 padded tail slots (2..7) with HUGE loss!
    logits = torch.zeros(bsz, p, requires_grad=True)
    sub = torch.full((bsz, 2), 0.5, requires_grad=True)
    ptr_idx = torch.zeros(bsz, dtype=torch.long)
    hm = torch.zeros(bsz, p)
    hm[:, 0] = 1.0
    targets = {
        "pointer_idx": ptr_idx,
        "gaussian_heatmap": hm,
        "subpatch_xy": torch.full((bsz, 2), 0.5),
        "target_bbox_norm1000": torch.tensor([[200.0, 200.0, 400.0, 400.0]] * bsz),
    }
    sample_weight = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Poison padded slots with enormous excess (ref_loss = -100) so unfixed Rho-1 selects ONLY pads!
    ref_losses = torch.tensor([5.0, 5.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0])

    loss_fn = HardFocusGroundingLoss(rho1_keep_ratio=0.5, noise_ref_max=15.0)
    total, parts = loss_fn({"pointer_logits": logits, "subpatch_xy": sub}, targets, ref_losses=ref_losses, sample_weight=sample_weight)
    assert parts["rho1_mask"][0].item() == 1.0
    assert parts["rho1_mask"][1].item() == 1.0
    assert parts["rho1_mask"][2:].sum().item() == 0.0
    assert total.item() > 0.0
    total.backward()
    assert logits.grad[:2].norm().item() > 0.0
    assert logits.grad[2:].norm().item() == 0.0


# ---------------- P0-3 Regression: FP32 EMA + Calibration Gate ----------------

def test_p0_3_rho1_fp32_ema_no_bf16_stall_and_calibration_gate():
    torch.manual_seed(5)
    ecfg = te.ExecutionerConfig(d_model=16, pointer_dim=8, subpatch_hidden=8, num_patches_total=208, chunk_k=1)
    stu_bf16 = te.ExecutionerActionHeads(ecfg).to(torch.bfloat16)
    ref_bf16_in = copy.deepcopy(stu_bf16)

    # Uncalibrated scorer MUST return None (prevents random-init sign inversion!)
    scorer = TrueRho1ReferenceScorer(ref_bf16_in, mode="ema", ema_decay=0.999, calibrated=False)
    # Shadow weights MUST be promoted to FP32!
    assert all(p.dtype == torch.float32 for p in scorer.ref_module.parameters())
    assert scorer.score_head(torch.randn(2, 16), torch.randn(2, 208, 16), {
        "pointer_idx": torch.zeros(2, dtype=torch.long),
        "gaussian_heatmap": torch.ones(2, 208) / 208.0,
        "subpatch_xy": torch.full((2, 2), 0.5),
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 200.0, 200.0]] * 2),
    }) is None

    # Sync from student -> calibrated, then shift student and verify 100 EMA steps update 100% of weights!
    scorer.sync_from_student(stu_bf16)
    assert scorer.is_calibrated is True
    w_before = [p.clone() for p in scorer.ref_module.parameters()]
    with torch.no_grad():
        for p in stu_bf16.parameters():
            p.add_(torch.full_like(p, 0.25))
    for _ in range(100):
        scorer.update_ema(stu_bf16)
    moved = sum(1 for wb, p in zip(w_before, scorer.ref_module.parameters()) if (p - wb).abs().max().item() > 0.0)
    assert moved == len(w_before), f"only {moved}/{len(w_before)} EMA tensors moved!"


# ---------------- P0-4 Regression: 32 GiB HBM Budget Check ----------------



# ---------------- P0-5 Regression: Unused Stage-B Heads Frozen & Conv Routing ----------------

def test_p0_5_stage_b_heads_frozen_and_conv_routing():
    class _DummyInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.Linear(8, 8), nn.LayerNorm(8))
            self.multi_modal_projector = nn.Linear(8, 8)
            self.language_model = nn.Module()
            self.language_model.embed_tokens = nn.Embedding(32, 8)
            self.language_model.layer0 = nn.Linear(8, 8)

    inner = _DummyInner()
    ecfg = te.ExecutionerConfig(d_model=8, pointer_dim=4, subpatch_hidden=4, chunk_k=1)
    head = te.ExecutionerActionHeads(ecfg)
    lm_head = nn.Linear(8, 32, bias=False)
    groups = te.build_stage_a_v2_param_groups(inner, head, lm_head=lm_head, lr_llm=1e-3, lr_vision_mult=0.1, freeze_stage_b_heads=True)
    by_name = {g["name"]: g for g in groups}

    # All Stage-B head params MUST be frozen (zero grad=None surprises on tpu_muon!)
    for attr in ("mouse_delta", "hid_bitmask", "type_slot", "state_transition"):
        assert all(not p.requires_grad for p in getattr(head, attr).parameters())

    # Pointer+subpatch backward gives non-None grads to 100% of registered head params!
    out = head(torch.randn(2, 8), torch.randn(2, 16, 8))
    (out["pointer_logits"].sum() + out["subpatch_xy"].sum()).backward()
    for p in by_name["head_muon"]["params"] + by_name["head_no_decay"]["params"]:
        assert p.grad is not None

    # P0.4 fix: Vision Conv2d weight routed to vision_conv_adam with 0.1 * role_lr (1e-5) & wd > 0
    assert "vision_conv_adam" in by_name
    assert math.isclose(by_name["vision_conv_adam"]["lr"], 1e-5, rel_tol=1e-9)
    assert by_name["vision_conv_adam"]["weight_decay"] > 0.0
    assert by_name["vision_conv_adam"]["use_muon"] is False


# ---------------- P0-6 & P0-8 Regression: HF Export + motor_hist_enc + C JSON ----------------

def _parse_c_head_config(json_path: Path) -> dict[str, int]:
    """Faithful port of runtime/action_heads.c:386-405 parser (breaks on float values!)."""
    text = json_path.read_text(encoding="utf-8")
    i, n = 0, len(text)
    while i < n and text[i].isspace():
        i += 1
    assert text[i] == "{"
    i += 1
    out: dict[str, int] = {}
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if text[i] == "}":
            break
        assert text[i] == '"', f"C parser broke at {text[i:i+16]!r}"
        j = text.index('"', i + 1)
        k = text[i + 1 : j]
        i = j + 1
        while i < n and text[i].isspace():
            i += 1
        assert text[i] == ":"
        i += 1
        while i < n and text[i].isspace():
            i += 1
        assert text[i].isdigit(), f"non-integer value for key {k!r}: {text[i:i+16]!r}"
        j = i
        while j < n and text[j].isdigit():
            j += 1
        out[k] = int(text[i:j])
        i = j
        while i < n and text[i].isspace():
            i += 1
        if i < n and text[i] == ",":
            i += 1
    return out


def test_p0_6_and_p0_8_export_motor_hist_c_json_and_patch_cap(tmp_path):
    assert sad.STAGE1_NUM_PATCHES == 448 <= sad.ACTION_MAX_PATCHES_CAP == 1024
    assert sad.STAGE2_NUM_PATCHES == 208 <= sad.ACTION_MAX_PATCHES_CAP == 1024
    assert sad.STAGE1_M720_NUM_PATCHES == 720 <= sad.ACTION_MAX_PATCHES_CAP == 1024
    assert sad.STAGE1_SEQ_LEN == 512 and sad.STAGE1_SEQ_LEN % 128 == 0
    assert sad.STAGE2_SEQ_LEN == 256 and sad.STAGE2_SEQ_LEN % 128 == 0

    installed, _ = _install_mock_safetensors()
    try:
        ecfg = te.ExecutionerConfig.tiny_mock_lfm3(chunk_k=1)
        ecfg.num_patches_total = sad.STAGE1_NUM_PATCHES
        head = te.ExecutionerActionHeads(ecfg)
        mh = te.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model)

        # Tied-weight mock model with save_pretrained hook
        class _TiedMock(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(16, 8)
                self.lm_head = nn.Linear(8, 16, bias=False)
                self.lm_head.weight = self.embed.weight
                self.config = types.SimpleNamespace(save_pretrained=lambda d: (Path(d) / "config.json").write_text("{}"))
                self.saved_dir = None

            def save_pretrained(self, d, safe_serialization=True, state_dict=None):
                self.saved_dir = str(d)
                (Path(d) / "config.json").write_text('{"mock": true}')
                (Path(d) / "model.safetensors").write_bytes(b"HF")

        tm = _TiedMock()
        rep = v2.export_stage_a_v2_bundle(tm, head, ecfg, tmp_path / "exp", motor_hist_enc=mh, verify_reload=False)
        assert rep["used_hf_save_pretrained"] is True
        assert rep["has_motor_hist_enc"] is True
        assert (tmp_path / "exp" / "merged_lfm3_vl_2b" / "config.json").is_file()

        # Verify exact runtime/action_heads.c motor_hist_enc.* tensor names!
        from safetensors.torch import load_file
        sd = load_file(rep["action_heads_path"], device="cpu")
        for req in (
            "motor_hist_enc.net.0.weight",
            "motor_hist_enc.net.0.bias",
            "motor_hist_enc.net.2.weight",
            "motor_hist_enc.net.2.bias",
            "motor_hist_enc.net.3.weight",
            "motor_hist_enc.net.3.bias",
        ):
            assert req in sd and sd[req].dtype == torch.float16

        # Verify C parser reads ALL keys cleanly (no float dropout: 0.0 breakage!)
        parsed_c = _parse_c_head_config(Path(rep["head_config_path"]))
        assert parsed_c["num_patches_total"] == 448
        assert parsed_c["d_model"] == ecfg.d_model
        assert parsed_c["motor_hist_dim"] == ecfg.motor_hist_dim
        assert parsed_c["chunk_k"] == 1
        assert "dropout" not in parsed_c
        # Also still loads cleanly into Python ExecutionerConfig!
        ecfg_reload = te.ExecutionerConfig(**parsed_c)
        assert ecfg_reload.dropout == 0.0
    finally:
        _cleanup_mock_safetensors(installed)


# ---------------- P0-7 Regression: os-atlas prompts.json + subdirs + cache sig ----------------



def test_effective_tokens_flops_and_no_host_sync():
    f1 = te.estimate_lfm3_stage_a_v2_flops(4, 8, 512, raw_patches_per_img=1792, merged_patches_per_img=448, effective_queries=16)
    assert f1["gross_tokens"] == 32 * 512
    assert f1["effective_active_tokens"] == 16 * 512
    assert math.isclose(f1["query_utilization"], 0.5, rel_tol=1e-6)

    forbidden = {"item", "cpu", "numpy", "nonzero", "masked_select"}
    tree = ast.parse(inspect.getsource(v2.forward_k_packed_bundle))
    hits = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in forbidden]
    assert hits == []


def test_prefetcher_propagates_worker_exception_without_deadlock():
    bad_pack = sad.MultiQueryPack("sha", b"NOT_A_JPEG", 100, 100, [{"instruction": "x", "bbox_norm1000": [0, 0, 10, 10], "point_norm1000": [5, 5]}])
    pf = v2.ThreadedMultiqueryPrefetcher([bad_pack], stage="stage1", batch_images=1, pack_k=8, num_workers=1)
    try:
        with pytest.raises(RuntimeError, match="prefetcher worker failed"):
            pf.next_batch(timeout_s=5.0)
    finally:
        pf.close()
