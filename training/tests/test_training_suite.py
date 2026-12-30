"""Comprehensive pytest suite for Helix-Desktop Step 1 prep (CPU-only)."""

from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path

import pytest
import torch

TRAINING_DIR = Path(__file__).resolve().parent.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import eval_runner  # noqa: E402
import eval_stage_a  # noqa: E402
import mindustry_gym  # noqa: E402
import schema  # noqa: E402
import stage_a_data as sad  # noqa: E402
import train_executioner as te  # noqa: E402


# ---------------- 1. Schema & Coordinate Conventions ----------------

def test_norm1000_roundtrip():
    x, y = schema.norm1000_to_px(500.0, 250.0, 2560, 1440)
    assert (x, y) == (1280.0, 360.0)
    nx, ny = schema.px_to_norm1000(x, y, 2560, 1440)
    assert pytest.approx(nx, abs=1e-4) == 500.0
    assert pytest.approx(ny, abs=1e-4) == 250.0


def test_align_dirty_bbox_loom_32_token_multiple():
    r = schema.align_dirty_bbox([10, 20, 150, 90], 1280, 720)
    x0, y0, x1, y1 = r["bbox_px"]
    assert x0 % 32 == 0 and y0 % 32 == 0 and x1 % 32 == 0 and y1 % 32 == 0
    assert r["padded_tokens"] % 32 == 0
    assert r["padded_tokens"] >= 32
    assert not r["is_keyframe"]

    big = schema.align_dirty_bbox([0, 0, 1280, 720], 1280, 720)
    assert big["padded_tokens"] == schema.FULL_KEYFRAME_TOKENS
    assert big["is_keyframe"]


def test_hid_bitmask_roundtrip():
    names = ["W", "SHIFT", "LMB", "R"]
    mask = schema.hid_mask_from_names(names)
    assert set(schema.hid_names_from_mask(mask)) == set(names)
    with pytest.raises(ValueError):
        schema.hid_mask_from_names(["BOGUS_KEY"])


def test_teacher_configs_match_shootout():
    assert schema.TEACHER_GROUNDING_CONFIG["model"] == "mistral-5-flash"
    assert schema.TEACHER_GROUNDING_CONFIG["coord_space"] == "norm_0_1000"
    assert schema.TEACHER_GROUNDING_CONFIG["max_tokens"] >= 4096
    assert schema.TEACHER_CHECKLIST_CONFIG["model"] == "deepseek-v4-1-flash-1017"


def test_closed_lab_provenance_rejected():
    bad = {
        "schema_version": "helix-exec-v1",
        "provenance": "closed_lab_distill",
        "viewport": [1280, 720],
        "checklist": [],
        "steps": [{}],
    }
    errs = schema.validate_trajectory(bad)
    assert any("provenance" in e for e in errs)


# ---------------- 2. Generated Sample Shard ----------------

def test_sample_shard_000_valid_and_oracle_passed():
    shard_dir = TRAINING_DIR / "data" / "sample_shard_000"
    manifest_path = shard_dir / "manifest.json"
    jsonl_path = shard_dir / "trajectories.jsonl"
    assert manifest_path.is_file(), "sample_shard_000/manifest.json missing"
    assert jsonl_path.is_file(), "sample_shard_000/trajectories.jsonl missing"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["num_trajectories"] == 20
    assert manifest["validation_error_count"] == 0
    assert manifest["oracle_pass_count"] == 20
    assert manifest["recovery_events"] >= 10
    assert manifest["escalation_events"] >= 5

    trajs = schema.load_jsonl(jsonl_path)
    assert len(trajs) == 20
    for tr in trajs:
        assert tr["oracle_verified"] is True
        assert 15 <= len(tr["steps"]) <= 40
        errs = schema.validate_trajectory(tr, base_dir=shard_dir)
        assert errs == [], f"{tr['task_id']}: {errs}"


# ---------------- 3. Mindustry Oracle & GRPO Reward ----------------

def test_mindustry_oracle_and_throughput():
    prev = {"tick": 0, "core_items": {"copper": 200}, "host_ts": 0.0}
    curr = {
        "tick": 600,
        "core_items": {"copper": 260},
        "game_over": False,
        "wave": 2,
        "enemies": 0,
        "core_hp": 5400,
        "core_max_hp": 6000,
        "turret_count": 2,
        "drill_count": 2,
        "conveyor_count": 5,
        "wall_count": 4,
        "power_produced": 60.0,
        "power_satisfaction": 1.0,
        "buildings_total": 14,
        "tiles": {"87,26": "duo"},
    }
    rates = mindustry_gym.compute_items_per_sec(prev, curr)
    assert pytest.approx(rates["copper"], abs=1e-3) == 6.0

    oracle = {
        "game_over": False,
        "min_wave": 2,
        "min_turrets": 2,
        "min_items_per_sec": {"copper": 1.0},
        "tile_blocks": {"87,26": "duo"},
    }
    ok, _ = mindustry_gym.verify_mindustry_oracle(curr, oracle, prev_state=prev)
    assert ok is True

    rew_fast = mindustry_gym.compute_grpo_reward(True, steps=10, wall_time_s=1.0, escalations=0)
    rew_esc = mindustry_gym.compute_grpo_reward(True, steps=10, wall_time_s=1.0, escalations=2)
    assert rew_fast > rew_esc


# ---------------- 4. 50-Task Eval Suite & Runner ----------------

def test_eval_suite_50_structure_and_self_test():
    suite_path = TRAINING_DIR / "eval_suite_50.json"
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    assert suite["counts"]["total"] == 50
    assert suite["counts"]["desktop_browser"] == 35
    assert suite["counts"]["mindustry"] == 15
    assert suite["counts"]["escalation_traps"] >= 10
    assert len(suite["tasks"]) == 50
    assert eval_runner.run_self_test(suite_path) == 0


# ---------------- 5. Training Harness Invariants ----------------

def test_no_per_step_host_sync_in_train_step_ast():
    """Verify hot training/loss functions never call .item()/.cpu()/.numpy()."""
    for fn in (te.train_step, te.compute_executioner_loss, te.compute_stage_a_grounding_loss):
        src = inspect.getsource(fn)
        tree = ast.parse(src)
        forbidden = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("item", "cpu", "numpy"):
                    forbidden.append(node.func.attr)
        assert forbidden == [], f"{fn.__name__} contains host-sync calls: {forbidden}"


def test_strict_mfu_gate_cannot_be_lowered():
    with pytest.raises(ValueError):
        te.enforce_mfu_gate(te.STRICT_MFU_FLOOR - 0.01)
    assert te.enforce_mfu_gate(te.STRICT_MFU_FLOOR) == te.STRICT_MFU_FLOOR
    assert te.enforce_mfu_gate(0.45) == 0.45
    with pytest.raises(ValueError):
        te.run_training(te.parse_args(["--dry-run", "--min-mfu-pct", "0.10", "--steps", "1"]))


def test_executioner_shapes_forward_backward_chunk_k2():
    cfg = te.ExecutionerConfig.tiny_mock_lfm3(chunk_k=2)
    model = te.HelixExecutionerModel(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ds = te.SyntheticExecutionerDataset(cfg, num_samples=8, prompt_len=32, seed=7)
    batch = {k: torch.stack([ds[i][k] for i in range(4)]) for k in ds[0].keys()}

    preds = model(
        patch_embs=batch["patch_embs"],
        prompt_ids=batch["prompt_ids"],
        motor_hist=batch["motor_hist"],
        patch_mask=batch["patch_mask"],
    )
    assert "step1" in preds and "step2" in preds
    for key in ("step1", "step2"):
        p = preds[key]
        assert p["pointer_logits"].shape == (4, cfg.num_patches_total)
        assert p["pointer_attn"].shape == (4, cfg.num_patches_total)
        assert p["subpatch_xy"].shape == (4, 2)
        assert (p["subpatch_xy"] >= 0.0).all() and (p["subpatch_xy"] <= 1.0).all()
        assert p["mouse_delta"].shape == (4, 2)
        assert p["hid_logits"].shape == (4, 16)
        assert p["type_slot_logits"].shape == (4, 9)
        assert p["transition_logits"].shape == (4, 6)

    # Full forward + backward + optimizer step in bf16 CPU dry-run
    metrics = te.train_step(model, opt, batch, use_bf16=True)
    assert torch.isfinite(metrics["total"])
    for name, param in model.named_parameters():
        assert param.grad is not None, f"missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"


def test_executioner_runs_on_real_sample_shard():
    jsonl_path = TRAINING_DIR / "data" / "sample_shard_000" / "trajectories.jsonl"
    args = te.parse_args([
        "--dry-run",
        "--data-jsonl", str(jsonl_path),
        "--steps", "2",
        "--batch-size", "4",
        "--log-every", "1",
    ])
    rep = te.run_training(args)
    assert rep["dataset_size"] >= 350
    assert rep["mfu_preflight"]["status"] == "skipped_cpu_dry_run"
    assert rep["finite_grad_params"] == len(list(te.HelixExecutionerModel(te.ExecutionerConfig.tiny_mock_lfm3(chunk_k=2)).parameters()))
    assert all(x > 0 for x in rep["losses_logged"])


# ---------------- 6. Stage A Prep, Zero-Leakage, Merge Parity & Eval ----------------

def test_no_stale_helix_desktop_paths_in_training():
    skip_dirs = {".venv", "__pycache__", ".pytest_cache", "data", "logs", "results", ".trash_post_v8"}
    stale_hits = []
    for p in TRAINING_DIR.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.is_file() and p.suffix in {".py", ".md", ".sh", ".json", ".yaml", ".yml", ".sha256"}:
            # Skip this test file itself (contains the literal needle)
            if p.resolve() == Path(__file__).resolve():
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "helix-desktop" in txt:
                stale_hits.append(str(p.relative_to(TRAINING_DIR)))
    assert stale_hits == [], f"stale helix-desktop references found: {stale_hits}"


def test_stage_a_real_hf_schema_normalizers():
    # WaveUI clean row (pixel x0,y0,x1,y1)
    w_ok = sad.normalize_waveui_row({
        "instruction": "share screen",
        "bbox": [1000.0, 900.0, 1200.0, 1080.0],
        "resolution": [2000, 1800],
        "source": "omniact",
        "platform": "desktop",
        "type": "button",
    })
    assert w_ok is not None
    assert pytest.approx(w_ok.bbox_norm1000[0], abs=1e-3) == 500.0
    assert pytest.approx(w_ok.bbox_norm1000[3], abs=1e-3) == 600.0

    # WaveUI contaminated ScreenSpot row MUST be dropped by default!
    w_leak = sad.normalize_waveui_row({
        "instruction": "close",
        "bbox": [10, 10, 50, 50],
        "resolution": [1000, 1000],
        "source": "screenspot",
    })
    assert w_leak is None

    # OS-Atlas normalized [0, 1] bbox
    oa = sad.normalize_osatlas_element(
        "linux_0.png",
        {"instruction": "System", "bbox": [0.9, 0.0, 1.0, 0.05], "data_type": "menu"},
        orig_size=[1920, 1080],
        domain="desktop",
    )
    assert oa is not None and pytest.approx(oa.bbox_norm1000[0], abs=1e-3) == 900.0

    # UGround-V1-Data-Coordinate pixel (x, y) verified live > 1000 case!
    ug = sad.normalize_uground_row({
        "width": 1199,
        "height": 674,
        "conversations": str([
            {"from": "human", "value": "<image>...\nDescription: Settings icon\n            \nAnswer:"},
            {"from": "gpt", "value": "(1048, 39)"},
        ]),
    })
    assert ug is not None and ug.is_point_only
    assert pytest.approx(ug.point_norm1000[0], abs=0.5) == (1048 / 1199) * 1000.0

    # Multimodal-Mind2Web bounding_box_rect "x,y,w,h"
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (1000, 2000), (20, 40, 60)).save(buf, format="PNG")
    m2w = sad.normalize_mind2web_row({
        "screenshot": buf.getvalue(),
        "confirmed_task": "book a car",
        "target_action_reprs": "[li] car -> CLICK",
        "action_uid": "uid-1",
        "website": "example.com",
        "pos_candidates": [json.dumps({
            "tag": "li",
            "attributes": json.dumps({"bounding_box_rect": "200,400,100,200"}),
        })],
    })
    assert m2w is not None
    assert [round(v, 1) for v in m2w.bbox_norm1000] == [200.0, 200.0, 300.0, 300.0]

    # ScreenSpot-v2 (both HongxinLi [0,1] x0y0x1y1 and lmms-lab pixel xywh)
    ss_h = sad.normalize_screenspot_v2_row({
        "file_name": "pc_1.png",
        "bbox": [0.9, 0.1, 0.95, 0.2],
        "instruction": "close",
        "data_type": "icon",
        "data_source": "windows",
    }, variant="hongxinli")
    assert ss_h is not None and pytest.approx(ss_h.bbox_norm1000[0], abs=1e-3) == 900.0

    ss_l = sad.normalize_screenspot_v2_row({
        "img_filename": "pc_1.png",
        "img_size": [1000, 500],
        "bbox": [900, 50, 50, 50],
        "instruction": "close",
        "data_type": "icon",
        "data_source": "windows",
    }, variant="lmms_lab")
    assert ss_l is not None and [round(v, 1) for v in ss_l.bbox_norm1000] == [900.0, 100.0, 950.0, 200.0]

    # ScreenSpot-Pro pixel [x0, y0, x1, y1]
    sp = sad.normalize_screenspot_pro_row({
        "img_filename": "android_studio_mac/s1.png",
        "bbox": [1920, 1080, 1940, 1100],
        "instruction": "zoom",
        "application": "android_studio",
        "platform": "macos",
        "img_size": [3840, 2160],
        "ui_type": "icon",
        "group": "Dev",
        "id": "as_0",
    })
    assert sp is not None and pytest.approx(sp.bbox_norm1000[0], abs=1e-3) == 500.0


def test_zero_leakage_guard_catches_injected_duplicates(tmp_path):
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(123)
    eval_arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    eval_img = Image.fromarray(eval_arr)
    clean_img = Image.fromarray(rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8))

    # Near-duplicate (tiny +/-1 pixel perturbation -> dHash matches!)
    near_arr = np.clip(eval_arr.astype(np.int16) + 1, 0, 255).astype(np.uint8)
    near_img = Image.fromarray(near_arr)

    idx = sad.ZeroLeakageIndex(dhash_threshold=6)
    idx.add_eval_item(image=eval_img, filename="pc_eval_99.png", url="https://example.org/screens/eval99.png")

    # Save/load roundtrip
    idx_file = tmp_path / "idx.json"
    idx.save(idx_file)
    idx2 = sad.ZeroLeakageIndex.load(idx_file)

    s_clean = sad.NormalizedGroundingSample("ok", [100, 100, 200, 200], [150, 150], [64, 64], "waveui", image=clean_img, filename="train_ok.png")
    s_exact = sad.NormalizedGroundingSample("dup", [100, 100, 200, 200], [150, 150], [64, 64], "waveui", image=eval_img, filename="renamed.png")
    s_near = sad.NormalizedGroundingSample("near", [100, 100, 200, 200], [150, 150], [64, 64], "waveui", image=near_img, filename="renamed2.png")
    s_fname = sad.NormalizedGroundingSample("fn", [100, 100, 200, 200], [150, 150], [64, 64], "waveui", image=clean_img, filename="sub/PC_EVAL_99.PNG")
    s_tag = sad.NormalizedGroundingSample("tag", [100, 100, 200, 200], [150, 150], [64, 64], "waveui", image=clean_img, raw_source_tag="ScreenSpot-v2")

    kept, dropped = idx2.filter_samples([s_clean, s_exact, s_near, s_fname, s_tag], strict=False)
    assert len(kept) == 1 and kept[0].filename == "train_ok.png"
    reasons = [d["reason"] for d in dropped]
    assert any("sha256_match" in r for r in reasons)
    assert any("dhash_match" in r for r in reasons)
    assert any("filename_match" in r for r in reasons)
    assert any("blocked_source_tag" in r for r in reasons)

    with pytest.raises(ValueError, match="ZERO-LEAKAGE VIOLATION"):
        idx2.filter_samples([s_clean, s_exact], strict=True)


def test_static_pad_collation_and_stage_a_dry_run(tmp_path):
    samples = sad.make_synthetic_stage_a_samples(num_samples=6, seed=9)
    ds = sad.StageAGroundingDataset(samples, vocab_size=512)
    b = sad.static_pad_collate_fn([ds[0], ds[1], ds[2]], fixed_batch_size=4)
    assert b["pixel_values"].shape == (4, 3, sad.STATIC_IMAGE_H, sad.STATIC_IMAGE_W)
    assert b["gaussian_heatmap"].shape == (4, sad.STATIC_NUM_PATCHES)
    assert b["sample_weight"].tolist() == [1.0, 1.0, 1.0, 0.0]

    args = te.parse_args([
        "--dry-run",
        "--mode", "stage_a",
        "--use-mock-lora",
        "--lora-r", "32",
        "--grad-accum", "2",
        "--steps", "2",
        "--batch-size", "4",
        "--log-every", "1",
        "--save-dir", str(tmp_path / "ckpts"),
        "--save-every", "2",
    ])
    rep = te.run_training(args)
    assert rep["mode"] == "stage_a"
    assert rep["trainable_params"] < rep["total_params"]
    assert all(x > 0 for x in rep["losses_logged"])
    assert (tmp_path / "ckpts" / "latest.json").is_file()



def test_eval_stage_a_scoring_math_and_markdown():
    res = eval_stage_a.run_self_test()
    rep_v2, rep_pro = res["reports"]
    assert rep_v2["benchmark"] == "screenspot_v2"
    assert rep_v2["overall"]["acc"] == 0.75
    assert rep_v2["passed_kill_gate"] is True

    assert rep_pro["benchmark"] == "screenspot_pro"
    assert rep_pro["overall"]["acc"] == 0.50
    assert rep_pro["passed_kill_gate"] is True
    assert rep_pro["tiny_lt25px"]["total"] == 1
    assert rep_pro["tiny_lt25px"]["hits"] == 1
    assert "android_studio" in rep_pro["by_application"]
    assert "blender" in rep_pro["by_application"]
    assert "Tiny icons" in res["markdown"]
    assert "| `android_studio` |" in res["markdown"]


# ---------------- 7. Neon Gate #640 Adversarial Contract Tests ----------------

def test_lfm3_patchify_exact_2d_layout_matches_hf_source():
    # Exact 416x512 -> 26x32=832 raw patches, dim = 3*2*16*16 = 1536
    x = torch.arange(2 * 3 * 416 * 512, dtype=torch.float32).reshape(2, 3, 416, 512)
    flat, gh, gw = sad.lfm3_patchify_tensor(x)
    assert (gh, gw) == (26, 32)
    assert flat.shape == (2, 832, 1536)
    # Reference verbatim from image_processing_lfm3_vl.py:174-196
    ref = (
        x.reshape(2, 3, 13, 2, 16, 16, 2, 16)
        .permute(0, 2, 5, 3, 6, 1, 4, 7)
        .unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)
        .reshape(2, 832, 1536)
    )
    assert torch.equal(flat, ref)
    # Flattened 2D shape passed to Lfm3VlVisionModel.patchifier: (B*832, 1536)
    assert flat.reshape(-1, 1536).shape == (1664, 1536)


def test_lfm3_static_prompt_exact_208_image_tokens_never_truncated():
    built = sad.build_static_lfm3_input_ids(
        text_token_ids=list(range(10, 200)),  # longer than max_text_tokens=64
        num_image_tokens=208,
        max_text_tokens=64,
    )
    ids = built["input_ids"]
    mask = built["image_token_mask"]
    assert ids.shape == (2 + 208 + 1 + 64,)
    assert int((ids == sad.LFM3_IMAGE_TOKEN_ID).sum().item()) == 208
    assert int(mask.sum().item()) == 208
    assert int(built["last_token_idx"].item()) == ids.shape[0] - 1

    # Short prompt: right-padded with <|pad|>, last_token_idx points to final NON-PAD token!
    short = sad.build_static_lfm3_input_ids(text_token_ids=[42, 43, 44], num_image_tokens=208, max_text_tokens=64)
    lidx = int(short["last_token_idx"].item())
    assert int(short["input_ids"][lidx].item()) == 44
    assert int(short["input_ids"][lidx + 1].item()) == sad.LFM3_PAD_TOKEN_ID
    assert int(short["attention_mask"][lidx].item()) == 1
    assert int(short["attention_mask"][lidx + 1].item()) == 0



def test_mfu_nan_rejection_and_honest_flops_accounting():
    with pytest.raises(ValueError, match="finite"):
        te.enforce_mfu_gate(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        te.enforce_mfu_gate(float("inf"))
    with pytest.raises(RuntimeError):
        te.assert_mfu_meets_gate(float("nan"), te.STRICT_MFU_FLOOR)
    with pytest.raises(RuntimeError):
        te.assert_mfu_meets_gate(float("inf"), te.STRICT_MFU_FLOOR)
    with pytest.raises(RuntimeError):
        te.assert_mfu_meets_gate(0.249, te.STRICT_MFU_FLOOR)
    te.assert_mfu_meets_gate(0.25, te.STRICT_MFU_FLOOR)

    bd = te.estimate_lfm3_stage_a_flops(batch_size=16, seq_len=275, n_trainable_lora_and_heads=10_000_000)
    inflated = 6.0 * 1_917_941_760 * (16 * 275)
    assert bd["total_flops"] < inflated
    assert bd["vis_flops"] > 0 and bd["llm_flops"] > 0 and bd["proj_flops"] > 0


def test_lfm3_lora_regex_matches_llm_and_projector_modules():
    import re
    pat = re.compile(te.build_lfm3_lora_regex(include_vision_lora=False, include_projector_lora=True))
    must_match = [
        "model.language_model.layers.0.conv.in_proj",
        "model.language_model.layers.0.conv.out_proj",
        "model.language_model.layers.2.self_attn.q_proj",
        "model.language_model.layers.2.self_attn.gate_proj",
        "model.language_model.layers.2.feed_forward.w1",
        "model.language_model.layers.2.feed_forward.w2",
        "model.language_model.layers.2.feed_forward.w3",
        "model.multi_modal_projector.linear_1",
        "model.multi_modal_projector.linear_2",
    ]
    must_not_match = [
        "model.vision_tower.layers.0.conv.in_proj",
        "model.vision_tower.layers.2.self_attn.q_proj",
        "lm_head",
    ]
    for name in must_match:
        assert pat.match(name), f"LoRA regex MISSED {name}"
    for name in must_not_match:
        assert not pat.match(name), f"LoRA regex WRONGLY matched {name}"


def test_mind2web_tall_viewport_crop_preserves_target_and_aspect():
    from PIL import Image
    import io

    tall = Image.new("RGB", (1280, 5429), (30, 30, 30))
    # Target near bottom of tall page: x=300..420, y=4200..4250
    cropped, remapped, (cw, ch) = sad.viewport_crop_tall_image(tall, [
        (300 / 1280) * 1000, (4200 / 5429) * 1000, (420 / 1280) * 1000, (4250 / 5429) * 1000
    ], seed=7)
    assert cw == 1280 and ch < 1500
    assert (ch / cw) <= 1.2
    # Target bbox stays strictly inside [0, 1000] with realistic vertical span
    assert 0.0 <= remapped[0] < remapped[2] <= 1000.0
    assert 0.0 <= remapped[1] < remapped[3] <= 1000.0
    assert (remapped[3] - remapped[1]) > 20.0  # not crushed to 9 units!

    buf = io.BytesIO()
    tall.save(buf, format="PNG")
    s = sad.normalize_mind2web_row({
        "screenshot": buf.getvalue(),
        "confirmed_task": "click footer button",
        "target_action_reprs": "[button] Go -> CLICK",
        "action_uid": "tall-uid-1",
        "website": "example.com",
        "pos_candidates": [json.dumps({"tag": "button", "attributes": json.dumps({"bounding_box_rect": "300,4200,120,50"})})],
    })
    assert s is not None and s.orig_size[1] < 1500


def test_unrounded_eval_kill_gate_precision():
    # 74995 / 100000 = 0.74995 -> rounds to 0.7500 at 4 decimals, MUST FAIL >= 0.75!
    samples = [sad.NormalizedGroundingSample("t", [0, 0, 100, 100], [50, 50], [1000, 1000], "screenspot_v2") for _ in range(20000)]
    preds = [[50, 50]] * 14999 + [[900, 900]] * 5001  # 14999/20000 = 0.74995
    rep = eval_stage_a.score_predictions(samples, preds, "screenspot_v2", 0.75)
    assert rep["overall"]["acc"] == 0.75
    assert rep["overall"]["acc_exact"] == 14999 / 20000
    assert rep["passed_kill_gate"] is False


def test_screenspot_pro_image_hashing_and_vectorized_dhash(tmp_path):
    import numpy as np
    from PIL import Image

    ann_dir = tmp_path / "annotations"
    img_dir = tmp_path / "images" / "app_x"
    ann_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)

    rng = np.random.default_rng(77)
    arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    img.save(img_dir / "shot_1.png")
    (ann_dir / "app_x.json").write_text(json.dumps([
        {"img_filename": "app_x/shot_1.png", "bbox": [10, 10, 30, 30], "instruction": "ok"}
    ]), encoding="utf-8")

    idx = sad.ZeroLeakageIndex(dhash_threshold=6)
    n = sad.index_screenspot_pro_dir(idx, tmp_path)
    assert n == 1
    assert len(idx.sha256_set) == 1
    assert len(idx.dhashes) == 1

    # Renamed copy of the ScreenSpot-Pro image MUST be caught by SHA256!
    leaked, reason = idx.check_sample(image=img, filename="completely_different.png")
    assert leaked and reason.startswith("sha256_match:")

    # Verify vectorized min_dhash_distance matches naive bitcount
    q = sad.compute_dhash64(Image.fromarray(rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)))
    naive = min(sad.hamming_distance64(q, ref) for ref in idx.dhashes)
    assert idx.min_dhash_distance(q) == naive


def test_unified_action_heads_save_load_roundtrip(tmp_path):
    cfg = te.ExecutionerConfig.tiny_mock_lfm3(chunk_k=1)
    m1 = te.HelixExecutionerModel(cfg)
    info = te.save_unified_action_heads(m1, tmp_path, cfg)
    assert (tmp_path / "head_config.json").is_file()
    m2 = te.HelixExecutionerModel(cfg)
    te.load_unified_action_heads(m2, Path(info["pt_path"]), torch.device("cpu"))
    # FP16 roundtrip tolerance
    for k in m1.head_step1.state_dict():
        assert torch.allclose(m1.head_step1.state_dict()[k], m2.head_step1.state_dict()[k], atol=1e-2)


# ---------------- 8. Neon Re-Gate #641 Surgical Contract Tests ----------------

def test_precompute_static_vision_kwargs_matches_transformers_vision_utils():
    import torch
    b, h, w, m = 3, 26, 32, 2
    kw = te.precompute_static_vision_kwargs(b, raw_grid_h=h, raw_grid_w=w, merge_size=m, device="cpu")
    pos = kw["image_position_ids"]
    cu = kw["image_cu_seqlens"]
    assert kw["image_max_seqlen"] == h * w == 832
    assert pos.shape == (b * 832, 2)
    assert pos.dtype == torch.long
    assert cu.shape == (b + 1,)
    assert cu.dtype == torch.int32
    assert cu.tolist() == [0, 832, 1664, 2496]

    # Exact block-major order check against transformers.vision_utils.get_vision_position_ids
    hpos, wpos = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    bs = (h // m, m, w // m, m)
    ref_single = torch.stack(
        [hpos.reshape(bs).transpose(1, 2).flatten(), wpos.reshape(bs).transpose(1, 2).flatten()],
        dim=-1,
    )
    assert torch.equal(pos[:832], ref_single)
    assert torch.equal(pos[832:1664], ref_single)
    # First 4 entries = top-left 2x2 merge block: (0,0), (0,1), (1,0), (1,1)
    assert pos[:4].tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]

    # Simulate RoPE inv_freq multiplication using precomputed pos_ids (no CPU grid_thw used!)
    inv_freq = torch.linspace(0.01, 1.0, 16)
    freqs = pos[..., None].float() * inv_freq.float()
    assert freqs.shape == (b * 832, 2, 16)
    assert freqs.device == inv_freq.device


def test_no_masked_select_in_extract_post_llm_patch_ast():
    src = inspect.getsource(te.extract_post_llm_patch_and_last_hidden)
    tree = ast.parse(src)
    hits = [
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "masked_select"
    ]
    assert hits == [], f"dynamic masked_select forbidden for TPU XLA: {hits}"

    # Verify static gather index path matches static slice path
    lh = torch.randn(2, 20, 8)
    last_idx = torch.tensor([12, 18])
    pt_slice, ah_slice = te.extract_post_llm_patch_and_last_hidden(lh, last_idx, num_patches=4, image_start_idx=2)
    pidx = torch.tensor([[2, 3, 4, 5], [2, 3, 4, 5]])
    pt_gath, ah_gath = te.extract_post_llm_patch_and_last_hidden(lh, last_idx, num_patches=4, image_patch_indices=pidx)
    assert torch.equal(pt_slice, pt_gath)
    assert torch.equal(ah_slice, ah_gath)



def test_static_pad_collate_partial_is_pickleable_and_eval_has_xla():
    import functools
    import pickle
    fn = functools.partial(sad.static_pad_collate_fn, fixed_batch_size=4)
    blob = pickle.dumps(fn)
    fn2 = pickle.loads(blob)
    assert callable(fn2)
    te_src = (TRAINING_DIR / "train_executioner.py").read_text(encoding="utf-8")
    ev_src = (TRAINING_DIR / "eval_stage_a.py").read_text(encoding="utf-8")
    assert "torch_xla.core.xla_model" in ev_src
    assert "xm.mark_step()" in ev_src
    assert "precompute_static_vision_kwargs" in ev_src
