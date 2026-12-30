#!/usr/bin/env python3
"""Unit tests for Stage A v3 (#655): 3-stage zoom, multi-scale aug, oversampling,
OS-Atlas macOS/Windows + ShowUI-desktop parsers, and pipeline/HF safety flags."""

from __future__ import annotations

import inspect
import io
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from eval_stage_a import (  # noqa: E402
    KILL_GATE_SCREENSPOT_PRO,
    KILL_GATE_SCREENSPOT_V2,
    predict_three_stage_zero_gt,
    render_three_stage_markdown_summary,
    score_three_stage_predictions,
)
from run_v6e_stage_a_v2 import (  # noqa: E402
    ThreadedMultiqueryPrefetcher,
    _load_osatlas_local_records,
)
from run_v6e_stage_a_v2_pipeline import (  # noqa: E402
    RawEvalItem,
    build_cache_manifest,
    eval_three_stage_zero_gt_batched,
    format_local_backup_tarball_notice,
    maybe_download_hf_cache,
    maybe_upload_hf_cache,
    parse_pipeline_args,
    preflight_hf_write_quota_check,
    resolve_winner_config,
    verify_cache_manifest,
)
from stage_a_data import (  # noqa: E402
    HIGH_RES_THREE_STAGE_MIN_DIM,
    MID_ZOOM_MAX_H,
    MID_ZOOM_MAX_W,
    STAGE1_IMAGE_H,
    STAGE1_IMAGE_W,
    STAGE1_NUM_PATCHES,
    STAGE1_SEQ_LEN,
    STAGE2_NUM_PATCHES,
    STAGE2_SEQ_LEN,
    LetterboxTransform,
    MidZoomTransform,
    MultiQueryPack,
    NormalizedGroundingSample,
    ZeroLeakageIndex,
    build_multiquery_pack_sample,
    build_static_lfm3_input_ids,
    compute_image_sha256,
    compute_mid_zoom_transform,
    compute_pack_sampling_weights,
    encode_image_to_jpeg_bytes,
    extract_mid_zoom_pil,
    infer_osatlas_desktop_domain,
    mid_zoom_bbox_norm1000_to_orig_norm1000,
    mid_zoom_norm1000_to_orig_norm1000,
    normalize_osatlas_element,
    normalize_showui_desktop_row,
    orig_bbox_norm1000_to_mid_zoom_norm1000,
    orig_norm1000_to_mid_zoom_norm1000,
    should_use_three_stage,
)


def _make_rgb_image(w: int, h: int, color: tuple[int, int, int] = (40, 80, 120)) -> Image.Image:
    return Image.new("RGB", (w, h), color)


def _make_png_bytes(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    _make_rgb_image(w, h).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize(
    ("orig_w", "orig_h", "center_xy"),
    [
        (3840, 2160, (500.0, 500.0)),
        (3840, 2160, (5.0, 5.0)),
        (3840, 2160, (995.0, 5.0)),
        (3840, 2160, (5.0, 995.0)),
        (3840, 2160, (995.0, 995.0)),
        (2560, 1600, (500.0, 500.0)),
        (2560, 1600, (0.0, 1000.0)),
        (2560, 1600, (1000.0, 0.0)),
        (1920, 1080, (500.0, 500.0)),
    ],
)
def test_mid_zoom_roundtrip_and_boundary_clamping(orig_w: int, orig_h: int, center_xy: tuple[float, float]) -> None:
    tf = compute_mid_zoom_transform(orig_w, orig_h, center_xy[0], center_xy[1])
    assert 0 <= tf.crop_x0 < tf.crop_x1 <= orig_w
    assert 0 <= tf.crop_y0 < tf.crop_y1 <= orig_h
    assert tf.crop_w == min(orig_w, MID_ZOOM_MAX_W)
    assert tf.crop_h == min(orig_h, MID_ZOOM_MAX_H)
    if (orig_w, orig_h) == (3840, 2160):
        # 1792x1024 matches 512x896 exactly (1.75:1 -> zero letterbox pad waste!)
        assert tf.letterbox.pad_left == 0 and tf.letterbox.pad_right == 0
        assert tf.letterbox.pad_top == 0 and tf.letterbox.pad_bottom == 0

    # Test interior point round-trip exactness
    px = ((tf.crop_x0 + 0.37 * tf.crop_w) / orig_w) * 1000.0
    py = ((tf.crop_y0 + 0.63 * tf.crop_h) / orig_h) * 1000.0
    mx, my = orig_norm1000_to_mid_zoom_norm1000(px, py, tf, clamp=False)
    assert 0.0 <= mx <= 1000.0 and 0.0 <= my <= 1000.0
    rx, ry = mid_zoom_norm1000_to_orig_norm1000(mx, my, tf, clamp=True)
    assert abs(rx - px) < 1e-5
    assert abs(ry - py) < 1e-5

    # Test bbox round-trip exactness for fully interior box
    bx = [
        ((tf.crop_x0 + 0.20 * tf.crop_w) / orig_w) * 1000.0,
        ((tf.crop_y0 + 0.25 * tf.crop_h) / orig_h) * 1000.0,
        ((tf.crop_x0 + 0.50 * tf.crop_w) / orig_w) * 1000.0,
        ((tf.crop_y0 + 0.60 * tf.crop_h) / orig_h) * 1000.0,
    ]
    mbx, clipped = orig_bbox_norm1000_to_mid_zoom_norm1000(bx, tf, clamp=True)
    assert not clipped
    rbx = mid_zoom_bbox_norm1000_to_orig_norm1000(mbx, tf, clamp=True)
    for a, b in zip(bx, rbx):
        assert abs(a - b) < 1e-5

    img = _make_rgb_image(orig_w, orig_h)
    mid_img = extract_mid_zoom_pil(img, tf)
    assert mid_img.size == (STAGE1_IMAGE_W, STAGE1_IMAGE_H)


def test_predict_three_stage_zero_gt_highres_vs_fallback() -> None:
    sig = inspect.signature(predict_three_stage_zero_gt)
    params = set(sig.parameters.keys())
    assert "bbox" not in params and "gt_bbox" not in params and "point" not in params

    # High-res 3840x2160 triggers 3-stage
    assert should_use_three_stage(3840, 2160) is True
    assert should_use_three_stage(2560, 1600) is True
    assert should_use_three_stage(1920, 1080) is False
    assert should_use_three_stage(1280, 720) is False

    img_4k = _make_rgb_image(3840, 2160)
    calls: list[str] = []

    def _s1(im: Image.Image, instr: str) -> list[float]:
        assert im.size == (STAGE1_IMAGE_W, STAGE1_IMAGE_H)
        calls.append("s1")
        return [800.0, 200.0]

    def _mid(im: Image.Image, instr: str) -> list[float]:
        assert im.size == (STAGE1_IMAGE_W, STAGE1_IMAGE_H)
        calls.append("mid")
        return [420.0, 580.0]

    def _fine(im: Image.Image, instr: str) -> list[float]:
        assert im.size == (512, 416)
        calls.append("fine")
        return [510.0, 490.0]

    res_4k = predict_three_stage_zero_gt(img_4k, "tiny icon", _s1, _fine, mid_predict_fn=_mid)
    assert res_4k["used_three_stage"] is True
    assert calls == ["s1", "mid", "fine"]
    assert res_4k["mid_zoom"] is not None
    assert res_4k["stage2_xy_norm1000"] != res_4k["stage1_xy_norm1000"]
    for key in ("stage1_xy_norm1000", "stage2_xy_norm1000", "stage3_xy_norm1000"):
        x, y = res_4k[key]
        assert 0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0

    # Normal 1920x1080 uses fast 2-stage fallback (skips mid pass)
    img_1080 = _make_rgb_image(1920, 1080)
    calls.clear()
    res_1080 = predict_three_stage_zero_gt(img_1080, "ok button", _s1, _fine, mid_predict_fn=_mid)
    assert res_1080["used_three_stage"] is False
    assert calls == ["s1", "fine"]
    assert res_1080["mid_zoom"] is None
    assert res_1080["stage2_xy_norm1000"] == res_1080["stage1_xy_norm1000"]


def test_score_and_render_three_stage_predictions() -> None:
    samples = [
        NormalizedGroundingSample("tiny tool", [100, 100, 105, 105], [102.5, 102.5], [3840, 2160], "screenspot_pro", ui_type="icon", platform="windows", application="photoshop"),
        NormalizedGroundingSample("panel tab", [400, 400, 450, 450], [425, 425], [2560, 1600], "screenspot_pro", ui_type="text", platform="macos", application="vscode"),
    ]
    # Sample 0: s1 misses -> s2 hits -> s3 hits (tiny recovered s1->s2!)
    # Sample 1: s1 misses -> s2 misses -> s3 hits (recovered s2->s3!)
    p1 = [[500, 500], [900, 900]]
    p2 = [[102, 103], [900, 900]]
    p3 = [[103, 102], [420, 420]]
    rep = score_three_stage_predictions(samples, p1, p2, p3, "screenspot_pro", KILL_GATE_SCREENSPOT_PRO)
    assert rep["passed_kill_gate"] is True
    assert rep["three_stage_used_count"] == 2
    assert rep["stage1"]["overall"]["hits"] == 0
    assert rep["stage2"]["overall"]["hits"] == 1
    assert rep["stage3"]["overall"]["hits"] == 2
    assert rep["recovered_s1_to_s2"] == 1
    assert rep["recovered_s2_to_s3"] == 1
    assert rep["tiny_recovered_s1_to_s2"] == 1
    md = render_three_stage_markdown_summary([rep])
    assert "Stage 1" in md and "Stage 2" in md and "Stage 3" in md
    assert f">= {HIGH_RES_THREE_STAGE_MIN_DIM}px" in md


def test_eval_three_stage_zero_gt_batched_mixed_res() -> None:
    class _DummyVisionTower(nn.Module):
        def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, **kwargs: Any) -> Any:
            return SimpleNamespace(last_hidden_state=pixel_values[:, :16].float())

    class _DummyProjector(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # 2x2 merge shrinks raw patches by 4x
            return x.reshape(-1, 4, x.shape[-1]).mean(dim=1)

    class _DummyLM(nn.Module):
        def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
            return torch.zeros((*input_ids.shape, 16), dtype=torch.float32)

        def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> Any:
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    class _DummyInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_tower = _DummyVisionTower()
            self.multi_modal_projector = _DummyProjector()
            self.language_model = _DummyLM()

    class _DummyHead(nn.Module):
        def forward(self, act_h: torch.Tensor, patch_toks: torch.Tensor, patch_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
            b, m, _ = patch_toks.shape
            logits = torch.full((b, m), -10.0)
            logits[:, m // 2] = 10.0
            sub = torch.full((b, 2), 0.5)
            return {"pointer_logits": logits, "subpatch_xy": sub}

    b1 = build_static_lfm3_input_ids([16, 17], num_image_tokens=STAGE1_NUM_PATCHES, max_text_tokens=STAGE1_SEQ_LEN - STAGE1_NUM_PATCHES - 3)
    b2 = build_static_lfm3_input_ids([16, 17], num_image_tokens=STAGE2_NUM_PATCHES, max_text_tokens=STAGE2_SEQ_LEN - STAGE2_NUM_PATCHES - 3)
    img_store = {
        "k_4k": _make_png_bytes(3840, 2160),
        "k_1080": _make_png_bytes(1920, 1080),
    }
    items = [
        RawEvalItem(
            benchmark="screenspot_pro",
            sample=NormalizedGroundingSample("mid icon", [400, 400, 600, 600], [500, 500], [3840, 2160], "screenspot_pro", ui_type="icon"),
            image_key="k_4k",
            input_ids_s1=b1["input_ids"],
            attention_mask_s1=b1["attention_mask"],
            last_token_idx_s1=b1["last_token_idx"],
            input_ids_s2=b2["input_ids"],
            attention_mask_s2=b2["attention_mask"],
            last_token_idx_s2=b2["last_token_idx"],
        ),
        RawEvalItem(
            benchmark="screenspot_v2",
            sample=NormalizedGroundingSample("ok", [400, 400, 600, 600], [500, 500], [1920, 1080], "screenspot_v2", ui_type="text"),
            image_key="k_1080",
            input_ids_s1=b1["input_ids"],
            attention_mask_s1=b1["attention_mask"],
            last_token_idx_s1=b1["last_token_idx"],
            input_ids_s2=b2["input_ids"],
            attention_mask_s2=b2["attention_mask"],
            last_token_idx_s2=b2["last_token_idx"],
        ),
    ]
    reps, bal_s3, extra, raw = eval_three_stage_zero_gt_batched(
        _DummyInner(), _DummyHead(), items, img_store, device=torch.device("cpu"), batch_size=2, return_raw_preds=True
    )
    assert len(reps) == 2
    assert extra["three_stage_high_res_count"] == 1
    assert 0.0 <= bal_s3 <= 1.0
    assert len(raw) == 2 and "p3" in raw[0]
    # 1920x1080 row bypassed Mid-2x so p2 == p1 identically!
    assert raw[1]["p2"] == raw[1]["p1"]


def test_multiscale_stage1_crop_aug_coord_accuracy_and_masks() -> None:
    img = _make_rgb_image(2560, 1440)
    jbytes = encode_image_to_jpeg_bytes(img, quality=90)
    pack = MultiQueryPack(
        image_sha256="a" * 64,
        jpeg_bytes=jbytes,
        orig_w=2560,
        orig_h=1440,
        source_name="osatlas_macos",
        queries=[
            {"instruction": "top left tiny", "bbox_norm1000": [10.0, 20.0, 20.0, 35.0], "point_norm1000": [15.0, 27.5], "is_point_only": False},
            {"instruction": "far bottom right", "bbox_norm1000": [960.0, 960.0, 980.0, 985.0], "point_norm1000": [970.0, 972.5], "is_point_only": False},
        ],
    )
    saw_mid = False
    saw_lb = False
    for seed in range(40):
        sample = build_multiquery_pack_sample(
            pack, stage="stage1", pack_size_k=2, rng=random.Random(seed), multiscale_prob=1.0
        )
        tf = sample["transform"]
        assert isinstance(tf, MidZoomTransform)
        assert sample["image_u8"].shape == (3, STAGE1_IMAGE_H, STAGE1_IMAGE_W)
        assert sample["input_ids"].shape == (2, STAGE1_SEQ_LEN)
        assert sample["query_mask"].sum().item() >= 1.0  # anchor always inside crop!
        for slot in range(2):
            if sample["query_mask"][slot].item() > 0.0:
                px, py = sample["target_point_norm1000"][slot].tolist()
                assert 0.0 <= px <= 1000.0 and 0.0 <= py <= 1000.0
                ox, oy = mid_zoom_norm1000_to_orig_norm1000(px, py, tf, clamp=False)
                # Must match one of the original query points closely!
                dists = [abs(ox - q["point_norm1000"][0]) + abs(oy - q["point_norm1000"][1]) for q in pack.queries]
                assert min(dists) < 1e-4

    # Mixed 0.45 probability produces both LetterboxTransform and MidZoomTransform
    for seed in range(60):
        s = build_multiquery_pack_sample(pack, stage="stage1", pack_size_k=2, rng=random.Random(seed), multiscale_prob=0.45)
        if isinstance(s["transform"], MidZoomTransform):
            saw_mid = True
        elif isinstance(s["transform"], LetterboxTransform):
            saw_lb = True
    assert saw_mid and saw_lb


def test_small_element_oversampling_and_prefetcher() -> None:
    img_bytes = encode_image_to_jpeg_bytes(_make_rgb_image(1920, 1080), quality=80)
    big_web = MultiQueryPack(
        image_sha256="b" * 64,
        jpeg_bytes=img_bytes,
        orig_w=1920,
        orig_h=1080,
        source_name="uground",
        queries=[{"instruction": "big card", "bbox_norm1000": [100.0, 100.0, 500.0, 500.0], "point_norm1000": [300.0, 300.0], "is_point_only": False}],
    )
    tiny_desktop = MultiQueryPack(
        image_sha256="c" * 64,
        jpeg_bytes=img_bytes,
        orig_w=3840,
        orig_h=2160,
        source_name="osatlas_windows",
        queries=[{"instruction": "brush icon", "bbox_norm1000": [10.0, 10.0, 15.0, 16.0], "point_norm1000": [12.5, 13.0], "is_point_only": False}],
    )
    w = compute_pack_sampling_weights([big_web, tiny_desktop])
    assert w[1] > w[0] * 4.0  # dense desktop (2.0x) * tiny <35px (2.5x) = 5.0x!

    # Extreme 10:1 weight verifies weighted prefetcher actually draws batches cleanly
    pf = ThreadedMultiqueryPrefetcher(
        packs=[big_web, tiny_desktop],
        stage="stage1",
        batch_images=2,
        pack_k=2,
        num_workers=2,
        queue_size=4,
        seed=7,
        multiscale_prob=0.45,
        sample_weights=w,
    )
    try:
        batch = pf.next_batch(timeout_s=15.0)
        assert batch["images_u8"].shape == (2, 3, STAGE1_IMAGE_H, STAGE1_IMAGE_W)
        assert batch["input_ids"].shape == (4, STAGE1_SEQ_LEN)
    finally:
        pf.close()


def test_osatlas_domains_showui_parser_and_zero_leakage(tmp_path: Path) -> None:
    assert infer_osatlas_desktop_domain("desktop_domain/linux_splited.json") == "linux"
    assert infer_osatlas_desktop_domain("macos_splited.json") == "macos"
    assert infer_osatlas_desktop_domain("windows_splited.json") == "windows"
    assert infer_osatlas_desktop_domain("unknown.json") == "desktop"

    # Build tiny local OS-Atlas dir with macos + windows JSONs and real PNGs
    for dom in ("macos", "windows"):
        sub = tmp_path / f"{dom}_images"
        sub.mkdir()
        img_p = sub / f"{dom}_shot.png"
        _make_rgb_image(1280, 720).save(img_p)
        ann = [{"img_filename": f"{dom}_shot.png", "elements": [{"instruction": f"{dom} ok", "bbox": [0.1, 0.2, 0.2, 0.3], "data_type": "button"}]}]
        (tmp_path / f"{dom}_splited.json").write_text(json.dumps(ann), encoding="utf-8")

    seen: list[NormalizedGroundingSample] = []

    def _accept(s: NormalizedGroundingSample | None, src: str) -> bool:
        if s is not None:
            seen.append(s)
            return True
        return False

    kept, skipped = _load_osatlas_local_records(tmp_path, cap=10, pack_size_k=4, accept_fn=_accept)
    assert kept == 2 and skipped == 0
    assert {s.source_name for s in seen} == {"osatlas_macos", "osatlas_windows"}
    assert {s.platform for s in seen} == {"macos", "windows"}

    # OS-Atlas blocks screenspot/osworld filenames
    assert normalize_osatlas_element("screenspot_pro_01.png", {"instruction": "x", "bbox": [0.1, 0.1, 0.2, 0.2]}) is None
    assert normalize_osatlas_element("osworld_task_02.png", {"instruction": "x", "bbox": [0.1, 0.1, 0.2, 0.2]}) is None

    # ShowUI-desktop RGBA 3360x2100 row parses cleanly; blocked URLs are rejected
    rgba = Image.new("RGBA", (3360, 2100), (10, 20, 30, 255))
    s_show = normalize_showui_desktop_row(
        {
            "image_url": "finder/screen_1.png",
            "image": rgba,
            "instruction": "open downloads",
            "bbox": [0.05, 0.10, 0.15, 0.14],
            "point": [0.10, 0.12],
            "type": "original",
        }
    )
    assert s_show is not None
    assert s_show.source_name == "showui_desktop"
    assert s_show.platform == "macos"
    assert s_show.orig_size == [3360, 2100]
    assert abs(s_show.point_norm1000[0] - 100.0) < 1e-4
    assert normalize_showui_desktop_row({"image_url": "screenspot/s1.png", "image": rgba, "instruction": "x", "bbox": [0.1, 0.1, 0.2, 0.2]}) is None
    assert normalize_showui_desktop_row({"image_url": "osworld/s1.png", "image": rgba, "instruction": "x", "bbox": [0.1, 0.1, 0.2, 0.2]}) is None

    # ZeroLeakageIndex still blocks matching SHA256
    zidx = ZeroLeakageIndex()
    zidx.add_eval_item(image=rgba.convert("RGB"), filename="eval_4k.png")
    leaked, _ = zidx.check_sample(image=rgba.convert("RGB"), filename="harmless.png")
    assert leaked is True


def test_pipeline_v3_cli_skip_sweep_and_hf_train_only_safety(tmp_path: Path) -> None:
    # Backward-compatible defaults vs v3 flags
    args_def = parse_pipeline_args([])
    assert args_def.skip_sweep is False
    assert args_def.upload_train_cache_only is False
    assert args_def.hf_private is True
    assert args_def.three_stage_eval is True
    assert args_def.stage1_multiscale_prob == pytest.approx(0.50)
    assert args_def.oversample_small_elements is True

    args_v3 = parse_pipeline_args([
        "--skip-sweep",
        "--upload-train-cache-only",
        "--hf-public",
        "--full-wall-s", "4200",
    ])
    assert args_v3.skip_sweep is True
    assert args_v3.upload_train_cache_only is True
    assert args_v3.hf_private is False

    w_name, w_cfg = resolve_winner_config(args_v3, {"best_batch": {"cfg": {"stage1_batch_images": 12, "stage2_batch_images": 24}}})
    assert w_name == "tpu_muon_robust_trim_simcc"
    assert w_cfg["optimizer"] == "tpu_muon"
    assert w_cfg["rho1_mode"] == "robust_trim"
    assert w_cfg["use_simcc"] is True
    assert w_cfg["stage1_multiscale_prob"] == pytest.approx(0.50)

    # Train-cache-only manifest + upload/download roundtrip skips eval PNG store!
    ram_p = tmp_path / "train.pt"
    ram_p.write_bytes(b"compressed-jpeg-packs")
    sig = {"digest_sha256": "f" * 64, "dhash_threshold": 4}
    manifest = build_cache_manifest(ram_p, eval_cache_path=None, leakage_sig=sig, pack_k=2, cache_target_rows=100, include_eval_cache=False)
    assert manifest["train_cache_only"] is True
    assert list(manifest["files"].keys()) == ["ram_cache"]
    ok, reason = verify_cache_manifest(manifest, expected_leakage_sig=sig, expected_pack_k=2, file_paths={"ram_cache": ram_p})
    assert ok and reason == "ok"

    store: dict[str, bytes] = {}
    calls: list[str] = []

    class _FakeHfApi:
        def whoami(self) -> dict[str, str]:
            return {"name": "hisamiii"}

        def repo_info(self, repo_id: str, repo_type: str, files_metadata: bool = True) -> Any:
            return SimpleNamespace(siblings=[SimpleNamespace(size=1024)])

        def create_repo(self, repo_id: str, repo_type: str, private: bool = True, exist_ok: bool = True) -> None:
            calls.append(f"create:{private}")

        def upload_file(self, path_or_fileobj: Any, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str = "") -> None:
            calls.append(f"upload:{path_in_repo}")
            if isinstance(path_or_fileobj, (str, Path)):
                store[path_in_repo] = Path(path_or_fileobj).read_bytes()
            else:
                store[path_in_repo] = path_or_fileobj.read()

        def delete_file(self, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str = "") -> None:
            calls.append(f"delete:{path_in_repo}")
            store.pop(path_in_repo, None)

    api = _FakeHfApi()
    pf = preflight_hf_write_quota_check("hisamiii/test-v3", private=False, max_total_gib=1.0, expected_upload_bytes=1024, smoke_upload=True, hf_api=api)
    assert pf["status"] == "ok" and pf["private"] is False and pf["smoke_upload_ok"] is True
    assert "delete:.hf_preflight_smoke.txt" in calls

    with pytest.raises(RuntimeError, match="quota check failed"):
        preflight_hf_write_quota_check("hisamiii/test-v3", max_total_gib=0.00001, expected_upload_bytes=1024 * 1024, hf_api=api)

    up = maybe_upload_hf_cache(
        repo_id="hisamiii/test-v3",
        subdir="cache",
        repo_type="model",
        ram_cache_path=ram_p,
        eval_cache_path=None,
        leakage_sig=sig,
        pack_k=2,
        cache_target_rows=100,
        upload_train_cache_only=True,
        private=False,
        hf_api=api,
    )
    assert up["status"] == "uploaded" and up["train_cache_only"] is True and up["private"] is False
    assert "cache/train.pt" in store and "cache/manifest.json" in store
    assert all("eval" not in k for k in store)

    dl_dir = tmp_path / "dl"
    dl_dir.mkdir()

    def _fake_dl(rel: str) -> Path:
        p = dl_dir / rel.replace("/", "_")
        p.write_bytes(store[rel])
        return p

    dst_ram = tmp_path / "out_train.pt"
    dst_eval = tmp_path / "out_eval.pt"
    dl = maybe_download_hf_cache(
        repo_id="hisamiii/test-v3",
        subdir="cache",
        repo_type="model",
        ram_cache_path=dst_ram,
        eval_cache_path=dst_eval,
        expected_leakage_sig=sig,
        expected_pack_k=2,
        download_fn=_fake_dl,
    )
    assert dl["status"] == "hit"
    assert dst_ram.read_bytes() == b"compressed-jpeg-packs"
    assert not dst_eval.exists()

    notice = format_local_backup_tarball_notice(tmp_path / "artifacts", "disk full")
    assert "tar -czf" in notice and "disk full" in notice
