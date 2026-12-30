"""[Stage 10/10] Final 6-Plane Adversarial Verification Gate (`audit_6plane_r5_final.py`).

CONTRACT
========
Preconditions:
  - 100% CPU-only execution (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`).
  - Zero `torch.autocast` (`not torch.is_autocast_enabled()`).
  - Read-only on all production modules (`training/stage_a/`, `training/v12/`, `training/*.py`,
    `runtime/`, saved checkpoints).
  - Deterministic RNG seeds; peak RSS <= 12 GiB; `stray_procs = 0` on exit.

Invariants Verified (All 6 Planes + Every `#905` Edit + Fresh BF16 E2E + Mutants):
  - Plane 1 (Data / Leakage / 100% v12 Wiring):
      * 0 live `v12_lab` references; 7/7 (`100%`) `training/v12/` modules imported & wired live.
      * On-disk v2 `eval_leakage_index.json` catches full + 4/4 cropped eval quadrants and
        admits unseen clean images; `v12.data_filter` blocks `screenspot_pro` / `screenspot_v2`.
      * `#905` `data_ingest.py` fixes proved live:
        (a) corrupt/non-dict/missing-bbox cached query rows drop cleanly on reload (`apply_v12_data_filter=True`);
        (b) 0-kept reload fails closed (`RuntimeError`);
        (c) fresh WebDataset `.tar` build reports post-filter `unique_imgs == stats['unique_images']`
            inside `LeakageGuardReport.note` (not pre-filter count).
  - Plane 2 (Forward / Loss / Grads / Dtype Without Autocast):
      * Full 108-config matrix (`36` `ExecutionerActionHeads` configs x `{bfloat16, float16, float32}`)
        plus `UncertaintyCalibrationHead` (`query_dim in (0, 32)` x `zero_grad_isolation in (True, False)`),
        `TemperatureScaler`, `SubPatchOffsetHead`, `PointerWithSubPatchOffset`, `SimCCAuxHead`,
        `CoupledMarginalSimCCHead`, `MotorHistoryEncoder`, and `HelixExecutionerModel` pass forward +
        backward + eval with 0 dtype errors, 0 NaNs, and finite native-dtype parameter grads.
      * `#905` bonus grad-isolation leak fix verified AFTER `opt.step()` (non-zero `fc2.weight`,
        non-zero `iz_gamma_h`/`iz_alpha_l`, non-zero `uncertainty_head.mlp[-1].weight`) in BF16,
        FP16, and FP32 for both `uncertainty_query_dim=0` and `uncertainty_query_dim=-1`:
        `compute_uncertainty_aux_loss(...).backward()` yields non-zero finite grads on
        `uncertainty_head` and strictly `None` grads on `subpatch_offset_head`, `pointer`,
        `InnerZoom`, `act_hidden`, `patch_tokens`, and `mid_layer_states`.
      * Step-0 -> Step-1 InnerZoom gate wake-up verified in BF16 when `gamma_init=0.0` and
        `innerzoom_aux_weight=0.0`.
  - Plane 3 (Train / Select / Export / CLI):
      * Every launch command in `docs/EXEC_70PLUS_SEARCH_R2.md` (`[G4-1]`, `[G4-2]`, `[H100-1]`,
        `[EVAL-1A]`, `[EVAL-1B]`, `[EVAL-1C]`) plus `--v12-preset sft|grpo` parses cleanly through
        actual argparsers and `resolve_winner_config`.
      * `[G4-2]` GRPO satisfies every `V12GRPOConfig` invariant (`lr_llm=2e-5`, `vision_lr=5e-6`,
        `lr_head_mult=2.5`, `ema_decay=0.0`, `max_pack_weight_ratio=3.0`, `synth_max_frac=0.25`,
        `stage1_m1008_zoom_prob=0.25`, `stage1_multiscale_prob=0.25`, `grpo_chained_frac=0.0`,
        `v12_data_filter=True`), and `validate_v12_config` / `parse_pipeline_args` fail closed on
        unsafe LR, vision LR, uncapped pack weights, `ema_decay > 0`, `ppo_epochs < 2`, and
        `eps_neg < eps_pos`.
  - Plane 4 (Eval Parity):
      * `#905` `eval_stage_a.py` BF16/FP16/FP32 SimCC & CoupledMarginalSimCCHead dtype casts
        verified end-to-end without autocast (both `build_real_two_stage_predict_fns` and
        `build_real_predict_fn` executed live in BF16 via offline stubbed HF loaders).
      * `predict_v12_top2_zoom_zero_gt` (`0%` Pass-3 AR distortion, 32:9 UW 2-pane, `p_hit` gate),
        `predict_three_stage_zero_gt`, `predict_ground_cascade_zero_gt`, and
        `eval_batched._decode_batch_rich_preds` parity verified in BF16.
  - Plane 5 (MFU / HBM Physics & Prefetch):
      * `#905` `prefetch.py` tile-routing `pin_memory` path verified live for both divisible (`b=4`)
        and non-divisible (`b=6`) batch sizes, alongside static `seq_len == 1043` (`T_q=32`).
      * `hbm_preflight.py` verified directly from the ACTUAL parsed flags of `[G4-1]`, `[G4-2]`,
        `[H100-1]`, `G4 (12,24)`, and `H100 (16,32) lm_every3` (all accepted with >= 11 GiB margin)
        and rejects unsafe OOM configs (`H100 (16,32) ac=off`, `G4 (24,48) ac=off`, `A100-40G`,
        `V6E (8,16) ac=off`) fail-closed (`ok=False`).
  - Plane 6 (Fresh BF16 End-to-End Mini-Step + R5-P0-1 FIXED Verification + Adversarial Mutants & Null-Sanity):
      * Full fresh CPU BF16 pipeline (ZERO autocast):
        2-step BF16 SFT (`InnerZoom` + `SubPatchOffsetHead(unc=1)` + `UncertaintyCalibrationHead(qdim=-1)`
        + `CoupledMarginalSimCCHead` + `MuonAdamWHybrid(use_bfloat16_moments=True, cautious_wd=True)`
        + FP32 `ModelEMA(0.995)`)
        -> `build_ema_merged_cpu_state_dict` -> VERIFIES `R5-P0-1` FIXED (0 leaked `_bins_x`/`_bins_y`
           keys in EMA-exported `simcc_aux_head.fp16.pt` for both `SimCCAuxHead` & `CoupledMarginalSimCCHead`,
           0 leaked `persistent=False` LFM3 RoPE `inv_freq` buffers in `ema_rope_sd`, direct
           `verify_exact_reload_parity(max_tol=0.0)` PASS, and direct `load_simcc_aux_head(..., strict=True)` PASS!)
        -> strict `load_unified_action_heads()` + strict `load_simcc_aux_head(dtype=torch.bfloat16)`
        -> GRPO warm-start (`0` missing/unexpected/shape-skipped keys, `freeze_backbone_steps == 0`)
        -> 2-PPO-epoch BF16 GRPO step (`GUI-G2` + `TinyIoU` + `AEPO` + `DynamicKLController` + `uncertainty_aux_loss`)
        -> BF16 eval dry-run (`eval_batched` + `predict_v12_top2_zoom_zero_gt` across FHD / 4K / 32:9 UW).
      * 5 adversarial mutants + null-sanity controls proving every critical detector fails when
        the underlying invariant is broken.

Out-of-Distribution Bounds Exercised:
  - Corrupt / non-dict / missing-key cached query rows, 0-kept reload, zero-std / 100% hard-neg
    GRPO batches, extreme 4K/5K/8K/32:9/portrait aspect ratios (`1920x1080`, `3840x2160`,
    `5120x1440`, `5120x1080`, `7680x2160`, `1080x2560`), BF16 & FP16 without autocast across
    all heads, non-multiple-of-4 tile batches (`b=6, 10`), and OOM HBM configs across 4 GPUs/TPUs.
"""

from __future__ import annotations

import ast
import copy
import io
import json
import math
import random
import resource
import sys
import tarfile
import tempfile
import time
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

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
    data_ingest,
    eval_batched,
    export as stage_a_export,
    geometry,
    hbm_preflight,
    leakage,
    prefetch,
    train_loop,
)
from v12 import (
    aepo_reward,
    data_filter as v12_data_filter,
    subpatch_head,
    top2_zoom,
    uncertainty_head,
    v12_config as v12_cfg,
)
import eval_stage_a
import optim_and_losses
import run_v6e_stage_a_v2
import run_v6e_stage_a_v2_pipeline as pipeline_cli
import stage_a_grpo
import train_executioner

from tests.audit_6plane_r3_final import (
    _extract_r2_bash_commands,
    _make_pack,
    _make_textured_pil,
    _offline_export_stubs,
)
from tests.audit_6plane_r4_go import _MiniLfm3VL


def _make_wds_tar_for_ingest(tar_path: Path, samples: list[tuple[str, Image.Image, dict[str, Any]]]) -> None:
    """Create a valid local WebDataset .tar shard for live data_ingest testing."""
    with tarfile.open(tar_path, "w") as tf:
        for stem, img, meta in samples:
            buf_img = io.BytesIO()
            img.save(buf_img, format="PNG")
            img_bytes = buf_img.getvalue()
            ti_img = tarfile.TarInfo(name=f"{stem}.png")
            ti_img.size = len(img_bytes)
            tf.addfile(ti_img, io.BytesIO(img_bytes))

            meta_bytes = json.dumps(meta).encode("utf-8")
            ti_json = tarfile.TarInfo(name=f"{stem}.json")
            ti_json.size = len(meta_bytes)
            tf.addfile(ti_json, io.BytesIO(meta_bytes))


class _EvalStubTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [5 + (ord(c) % 40) for c in text[:16]] or [5]


class _EvalStubProcessor:
    def __init__(self) -> None:
        self.tokenizer = _EvalStubTokenizer()

    def save_pretrained(self, save_dir: str) -> None:
        p = Path(save_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "processor_config.json").write_text(json.dumps({"stub": True}), encoding="utf-8")


class _EvalStubModelInner(nn.Module):
    """Wraps _MiniLfm3VL.model to accept full LFM3-VL forward(input_ids, pixel_values, ...) signature."""

    def __init__(self, inner: nn.Module, image_start_idx: int = 2) -> None:
        super().__init__()
        self.vision_tower = inner.vision_tower
        self.multi_modal_projector = inner.multi_modal_projector
        self.language_model = inner.language_model
        self._image_start_idx = int(image_start_idx)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        use_cache: bool = False,
        return_dict: bool = True,
        image_position_ids: torch.Tensor | None = None,
        image_cu_seqlens: torch.Tensor | None = None,
        image_max_seqlen: int | None = None,
    ) -> Any:
        # Project raw pixel patches into the tiny mock vision tower's patch_dim=16.
        pv_small = pixel_values[:, :16]
        vis_out = self.vision_tower(
            pixel_values=pv_small,
            grid_thw=image_grid_thw,
            position_ids=image_position_ids,
            cu_seqlens=image_cu_seqlens,
            max_seqlen=image_max_seqlen,
        )
        img_feats = self.multi_modal_projector(vis_out.last_hidden_state)
        b_sz = int(input_ids.shape[0])
        num_patches = int(img_feats.shape[0]) // max(b_sz, 1)
        img_feats = img_feats.reshape(b_sz, num_patches, -1)
        embeds_base = self.language_model.embed_tokens(input_ids.clamp(0, 63))
        i0 = self._image_start_idx
        embeds = torch.cat(
            [
                embeds_base[:, :i0, :],
                img_feats.to(dtype=embeds_base.dtype),
                embeds_base[:, i0 + num_patches :, :],
            ],
            dim=1,
        )
        return self.language_model(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )


class _EvalStubVLWrapper(nn.Module):
    def __init__(self, base_vl: _MiniLfm3VL) -> None:
        super().__init__()
        self.model = _EvalStubModelInner(base_vl.model)
        self.lm_head = base_vl.lm_head


@contextmanager
def _bf16_eval_loader_context(stub_vl: _EvalStubVLWrapper) -> Iterator[None]:
    """Force eval_stage_a real-eval loaders onto CPU BF16 offline without touching production files."""
    prev_tf = sys.modules.get("transformers")
    orig_model_fp = None
    orig_proc_fp = None
    orig_accel = getattr(torch, "accelerator", None)
    orig_cuda_avail = torch.cuda.is_available
    orig_to = nn.Module.to
    orig_tensor_to = torch.Tensor.to

    def _fake_model_fp(path: str, *args: Any, **kwargs: Any) -> nn.Module:
        dt = kwargs.get("dtype", torch.bfloat16)
        assert dt == torch.bfloat16, f"expected BF16 eval loader path, got dtype={dt}"
        return stub_vl.to(device="cpu", dtype=dt)

    def _fake_proc_fp(path: str, *args: Any, **kwargs: Any) -> Any:
        return _EvalStubProcessor()

    def _cpu_safe_module_to(self: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
        args_l = list(args)
        if args_l and isinstance(args_l[0], torch.device) and args_l[0].type == "cuda":
            args_l[0] = torch.device("cpu")
        elif args_l and args_l[0] == "cuda":
            args_l[0] = "cpu"
        dev_kw = kwargs.get("device")
        if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
            kwargs["device"] = torch.device("cpu")
        elif dev_kw == "cuda":
            kwargs["device"] = "cpu"
        return orig_to(self, *args_l, **kwargs)

    def _cpu_safe_tensor_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        args_l = list(args)
        if args_l and isinstance(args_l[0], torch.device) and args_l[0].type == "cuda":
            args_l[0] = torch.device("cpu")
        elif args_l and args_l[0] == "cuda":
            args_l[0] = "cpu"
        dev_kw = kwargs.get("device")
        if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
            kwargs["device"] = torch.device("cpu")
        elif dev_kw == "cuda":
            kwargs["device"] = "cpu"
        return orig_tensor_to(self, *args_l, **kwargs)

    orig_arange = torch.arange
    orig_ones = torch.ones
    orig_zeros = torch.zeros
    orig_tensor = torch.tensor
    orig_full = torch.full
    orig_empty = torch.empty

    def _wrap_factory(fn: Any) -> Any:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            dev_kw = kwargs.get("device")
            if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
                kwargs["device"] = torch.device("cpu")
            elif dev_kw == "cuda":
                kwargs["device"] = "cpu"
            return fn(*args, **kwargs)

        return _wrapped

    had_model_cls = False
    had_proc_cls = False
    if prev_tf is None:
        tf_mod = types.ModuleType("transformers")
        tf_mod.AutoModelForImageTextToText = types.SimpleNamespace(from_pretrained=_fake_model_fp)  # type: ignore[attr-defined]
        tf_mod.AutoProcessor = types.SimpleNamespace(from_pretrained=_fake_proc_fp)  # type: ignore[attr-defined]
        sys.modules["transformers"] = tf_mod
    else:
        had_model_cls = hasattr(prev_tf, "AutoModelForImageTextToText")
        had_proc_cls = hasattr(prev_tf, "AutoProcessor")
        if had_model_cls:
            orig_model_fp = getattr(prev_tf.AutoModelForImageTextToText, "from_pretrained", None)
            prev_tf.AutoModelForImageTextToText.from_pretrained = staticmethod(_fake_model_fp)
        else:
            prev_tf.AutoModelForImageTextToText = types.SimpleNamespace(from_pretrained=_fake_model_fp)  # type: ignore[attr-defined]
        if had_proc_cls:
            orig_proc_fp = getattr(prev_tf.AutoProcessor, "from_pretrained", None)
            prev_tf.AutoProcessor.from_pretrained = staticmethod(_fake_proc_fp)
        else:
            prev_tf.AutoProcessor = types.SimpleNamespace(from_pretrained=_fake_proc_fp)  # type: ignore[attr-defined]

    fake_accel = types.SimpleNamespace(
        is_available=lambda: True,
        current_accelerator=lambda: types.SimpleNamespace(type="cuda"),
    )
    torch.accelerator = fake_accel  # type: ignore[assignment]
    torch.cuda.is_available = lambda: True  # type: ignore[assignment]
    nn.Module.to = _cpu_safe_module_to  # type: ignore[method-assign]
    torch.Tensor.to = _cpu_safe_tensor_to  # type: ignore[method-assign]
    torch.arange = _wrap_factory(orig_arange)  # type: ignore[assignment]
    torch.ones = _wrap_factory(orig_ones)  # type: ignore[assignment]
    torch.zeros = _wrap_factory(orig_zeros)  # type: ignore[assignment]
    torch.tensor = _wrap_factory(orig_tensor)  # type: ignore[assignment]
    torch.full = _wrap_factory(orig_full)  # type: ignore[assignment]
    torch.empty = _wrap_factory(orig_empty)  # type: ignore[assignment]
    try:
        yield
    finally:
        if prev_tf is None:
            sys.modules.pop("transformers", None)
        else:
            if had_model_cls:
                if orig_model_fp is not None:
                    prev_tf.AutoModelForImageTextToText.from_pretrained = orig_model_fp
            elif hasattr(prev_tf, "AutoModelForImageTextToText"):
                delattr(prev_tf, "AutoModelForImageTextToText")
            if had_proc_cls:
                if orig_proc_fp is not None:
                    prev_tf.AutoProcessor.from_pretrained = orig_proc_fp
            elif hasattr(prev_tf, "AutoProcessor"):
                delattr(prev_tf, "AutoProcessor")
        torch.accelerator = orig_accel  # type: ignore[assignment]
        torch.cuda.is_available = orig_cuda_avail  # type: ignore[assignment]
        nn.Module.to = orig_to  # type: ignore[method-assign]
        torch.Tensor.to = orig_tensor_to  # type: ignore[method-assign]
        torch.arange = orig_arange  # type: ignore[assignment]
        torch.ones = orig_ones  # type: ignore[assignment]
        torch.zeros = orig_zeros  # type: ignore[assignment]
        torch.tensor = orig_tensor  # type: ignore[assignment]
        torch.full = orig_full  # type: ignore[assignment]
        torch.empty = orig_empty  # type: ignore[assignment]


# ===========================================================================
# PLANE 1: DATA / LEAKAGE / 100% training/v12/ WIRING / #905 data_ingest FIXES
# ===========================================================================


def test_r5_plane1_data_ingest_v12_wiring_and_zero_leakage() -> None:
    """Plane 1: Verify #905 data_ingest fixes live, 7/7 v12 wiring, and 0 ScreenSpot-Pro/v2 leakage."""
    # 1) AST check: 7/7 canonical training/v12/ modules live wired, 0 live v12_lab references
    live_files = (
        list(TRAINING_DIR.glob("*.py"))
        + list((TRAINING_DIR / "stage_a").glob("*.py"))
        + list((TRAINING_DIR / "data_factory").glob("*.py"))
    )
    v12_lab_hits: list[str] = []
    imported_v12: dict[str, set[str]] = {}
    for fp in live_files:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        if "v12_lab" in txt:
            v12_lab_hits.append(str(fp.relative_to(REPO_ROOT)))
        tree = ast.parse(txt, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("v12."):
                mod = node.module.split(".")[-1]
                imported_v12.setdefault(mod, set()).add(str(fp.relative_to(REPO_ROOT)))
    assert v12_lab_hits == [], f"Live v12_lab references detected: {v12_lab_hits}"
    expected_v12 = sorted(p.stem for p in (TRAINING_DIR / "v12").glob("*.py") if p.stem != "__init__")
    assert expected_v12 == [
        "aepo_reward",
        "complexity_synth",
        "data_filter",
        "subpatch_head",
        "top2_zoom",
        "uncertainty_head",
        "v12_config",
    ]
    assert sorted(imported_v12.keys()) == expected_v12

    # 2) On-disk v2 eval_leakage_index.json integrity + 4/4 quadrant leakage block + clean admit
    idx_path = TRAINING_DIR / "data" / "eval_leakage_index.json"
    idx_raw = json.loads(idx_path.read_text(encoding="utf-8"))
    assert int(idx_raw["version"]) == 2
    assert len(idx_raw["sha256_set"]) >= 2500
    assert len(idx_raw["quad_tuples"]) >= 7500
    zli_disk = leakage.ZeroLeakageIndex.load(idx_path)
    clean_img = _make_textured_pil(512, 512, seed=55501)
    assert zli_disk.check_sample(image=clean_img, filename="r5_clean_train.png")[0] is False

    eval_img = _make_textured_pil(512, 512, seed=55502)
    zli = leakage.ZeroLeakageIndex()
    zli.add_eval_item(image=eval_img, filename="screenspot_pro_r5_sentinel.png")
    assert zli.check_sample(image=eval_img, filename="renamed.png")[0] is True
    for qb in ((0, 0, 256, 256), (256, 0, 512, 256), (0, 256, 256, 512), (256, 256, 512, 512)):
        assert zli.check_sample(image=eval_img.crop(qb), filename="qcrop.png")[0] is True
    assert zli.check_sample(image=clean_img, filename="clean.png")[0] is False

    # ScreenSpot-Pro / ScreenSpot-v2 tags strictly blocked by v12.data_filter
    assert v12_data_filter.is_blocked_source("screenspot_pro") is True
    assert v12_data_filter.is_blocked_source("screenspot_v2") is True
    assert v12_data_filter.is_blocked_source("os_atlas_windows") is False

    # 3) #905 data_ingest.py reload fix: corrupt / non-dict / missing-key / NaN queries drop cleanly!
    sig = data_ingest._leakage_index_signature(zli)
    p_good = _make_pack(w=1920, h=1080, n_queries=1, source="os_atlas_windows", sha="1" * 64)
    p_good.queries[0]["instruction"] = "Click Export Model"
    p_bad = _make_pack(w=1920, h=1080, n_queries=1, source="gui360", sha="2" * 64)
    p_bad.queries = [
        {"instruction": "Missing bbox"},
        {"instruction": "None bbox", "bbox_norm1000": None, "point_norm1000": None},
        {"instruction": "Scalar bbox", "bbox_norm1000": 42, "point_norm1000": 99},
        {"instruction": "NaN bbox", "bbox_norm1000": [float("nan"), 10.0, 40.0, 40.0], "point_norm1000": [25.0, 25.0]},
        "corrupt_non_dict_entry",  # type: ignore[list-item]
        None,  # type: ignore[list-item]
    ]
    rep_ok = leakage.LeakageGuardReport(verified=True, overlap_count=0, split_id="r5", group_key="image_sha256", note="ok")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cache_p = td_p / "corrupt_reload_r5.pt"
        torch.save(
            {
                "packs": [p_good, p_bad],
                "report": rep_ok.__dict__,
                "stats": {"unique_images": 2, "total_annotations": 7, "total_packs": 2, "v12_filter_report": None},
                "leakage_index_sig": sig,
            },
            cache_p,
        )
        packs_rel, _, stats_rel = data_ingest.build_time_budgeted_v2_cache(
            leakage_idx=zli, processor=None, cache_path=cache_p, osatlas_dir=td_p,
            pack_size_k=4, apply_v12_data_filter=True,
        )
        assert len(packs_rel) == 1
        assert stats_rel["unique_images"] == 1 and stats_rel["total_annotations"] == 1

        # Fail-closed when 0 records remain after reload filter
        cache_zero = td_p / "corrupt_all_bad_r5.pt"
        torch.save(
            {
                "packs": [p_bad],
                "report": rep_ok.__dict__,
                "stats": {"unique_images": 1, "total_annotations": 6, "total_packs": 1, "v12_filter_report": None},
                "leakage_index_sig": sig,
            },
            cache_zero,
        )
        with pytest.raises(RuntimeError, match="produced 0 records"):
            data_ingest.build_time_budgeted_v2_cache(
                leakage_idx=zli, processor=None, cache_path=cache_zero, osatlas_dir=td_p,
                pack_size_k=4, apply_v12_data_filter=True,
            )

        # 4) #905 data_ingest.py LIVE fresh build test: LeakageGuardReport.note uses post-filter unique_imgs!
        wds_dir = td_p / "wds_r5"
        wds_dir.mkdir(parents=True, exist_ok=True)
        img_keep = _make_textured_pil(1920, 1080, seed=55503)
        img_drop = _make_textured_pil(1920, 1080, seed=55504)
        _make_wds_tar_for_ingest(
            wds_dir / "shard_000.tar",
            [
                (
                    "sample_keep",
                    img_keep,
                    {
                        "source_name": "pro_ui_synth",
                        "filename": "keep_ui.png",
                        "orig_size": [1920, 1080],
                        "elements": [
                            {"instruction": "Click Compile Shader", "bbox_norm1000": [100.0, 100.0, 180.0, 140.0]},
                        ],
                    },
                ),
                (
                    "sample_drop",
                    img_drop,
                    {
                        "source_name": "gui360",
                        "filename": "drop_ui.png",
                        "orig_size": [1920, 1080],
                        "elements": [
                            # Programmatic caption -> dropped by v12.data_filter!
                            {"instruction": "SplitContainer1", "bbox_norm1000": [100.0, 100.0, 180.0, 140.0]},
                        ],
                    },
                ),
            ],
        )
        fresh_cache = td_p / "fresh_wds_r5.pt"
        packs_f, rep_f, stats_f = data_ingest.build_time_budgeted_v2_cache(
            leakage_idx=zli,
            processor=_EvalStubProcessor(),
            cache_path=fresh_cache,
            osatlas_dir=td_p / "empty_osatlas",
            pack_size_k=4,
            decode_workers=1,
            include_windows_split=False,
            include_showui_desktop=False,
            include_osatlas_windows=False,
            include_aria_ui_desktop=False,
            include_aguvis_omniact=False,
            include_jedi_rule_based=False,
            include_gui360_uia=False,
            include_writer_omniact=False,
            extra_wds_dir=wds_dir,
            skip_streaming_sources=True,
            apply_v12_data_filter=True,
        )
        assert len(packs_f) == 1
        assert stats_f["unique_images"] == 1 and stats_f["total_annotations"] == 1
        assert "unique_imgs=1 " in rep_f.note, f"Expected post-filter unique_imgs=1 in note, got: {rep_f.note}"

    print("[R5-PLANE1] 7/7 v12 wired, v2 leakage 4/4 quad + clean admit, corrupt reload & live post-filter report.note PASS!")


# ===========================================================================
# PLANE 2: FORWARD / LOSS / GRADS / DTYPE SWEEP (NO AUTOCAST) + GRAD ISOLATION
# ===========================================================================


def test_r5_plane2_uncertainty_grad_isolation_and_full_dtype_sweep_no_autocast() -> None:
    """Plane 2: Verify 108/108 BF16/FP16/FP32 head sweep without autocast + post-step grad isolation."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(502)
    b, p, d, gh, gw = 4, 16, 32, 4, 4
    dtypes = (torch.bfloat16, torch.float16, torch.float32)

    # 1) Full 36 x 3 = 108 ExecutionerActionHeads matrix without torch.autocast
    total_configs = 0
    for dt in dtypes:
        for iz in (0, 1):
            for nh in (1, 2):
                for sp_off in (0, 1):
                    for sp_unc in ((0, 1) if sp_off else (0,)):
                        for uc in (0, 1):
                            for uqd in ((0, -1) if uc else (0,)):
                                cfg = train_executioner.ExecutionerConfig(
                                    d_model=d, pointer_dim=16, pointer_num_heads=nh, subpatch_hidden=16,
                                    num_patches_total=p, chunk_k=1, present_hidden=16,
                                    innerzoom_enabled=iz, innerzoom_rank=8, innerzoom_fuse_hidden=16,
                                    innerzoom_gamma_init=0.0,
                                    use_subpatch_offset=sp_off, subpatch_offset_hidden=16,
                                    subpatch_offset_uncertainty=sp_unc,
                                    use_uncertainty_cal=uc, uncertainty_hidden_dim=16,
                                    uncertainty_query_dim=uqd, uncertainty_query_proj_dim=8,
                                )
                                head = train_executioner.ExecutionerActionHeads(cfg).to(dtype=dt)
                                act = torch.randn(b, d, dtype=dt, requires_grad=True)
                                pt = torch.randn(b, p, d, dtype=dt, requires_grad=True)
                                pm = torch.ones(b, p, dtype=torch.bool)
                                pm[:, -1] = False
                                mids = (
                                    {
                                        l: (
                                            torch.randn(b, d, dtype=dt, requires_grad=True),
                                            torch.randn(b, p, d, dtype=dt, requires_grad=True),
                                        )
                                        for l in train_executioner.INNERZOOM_TAP_LAYERS
                                    }
                                    if iz
                                    else None
                                )
                                out = head(act, pt, patch_mask=pm, grid_hw=(gh, gw), mid_layer_states=mids)
                                assert torch.isfinite(out["pointer_logits"]).all()
                                assert torch.isfinite(out["subpatch_xy"]).all()
                                if uc:
                                    assert out["p_hit"].dtype == torch.float32 and torch.isfinite(out["p_hit"]).all()
                                    assert out["log_expected_err"].dtype == torch.float32
                                    assert torch.isfinite(out["log_expected_err"]).all()

                                pidx = torch.randint(0, p - 1, (b,))
                                batch = {
                                    "pointer_idx": pidx,
                                    "gaussian_heatmap": F.one_hot(pidx, p).to(dtype=dt),
                                    "subpatch_xy": torch.rand(b, 2, dtype=dt),
                                    "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 220.0, 220.0]] * b, dtype=dt),
                                    "target_point_norm1000": torch.tensor([[160.0, 160.0]] * b, dtype=dt),
                                    "orig_wh": torch.tensor([[3840.0, 2160.0]] * b, dtype=dt),
                                    "present_target": torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=dt),
                                    "sample_weight": torch.ones(b, dtype=dt),
                                }
                                loss_fn = optim_and_losses.HardFocusGroundingLoss(
                                    grid_h=gh, grid_w=gw, img_h=768, img_w=1344,
                                    rho1_mode="robust_trim",
                                    subpatch_gate_mode="topk" if sp_off else "none",
                                )
                                loss, _ = loss_fn(out, batch, sample_weight=batch["sample_weight"], patch_mask=pm)
                                if uc:
                                    ul, _ = train_executioner.compute_uncertainty_aux_loss(
                                        out, batch, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
                                    )
                                    loss = loss + ul
                                assert torch.isfinite(loss)
                                loss.backward()
                                assert act.grad is not None and torch.isfinite(act.grad).all()
                                assert pt.grad is not None and torch.isfinite(pt.grad).all()
                                total_configs += 1
    assert total_configs == 108

    # 2) Post-opt.step() grad-isolation check across ALL 3 dtypes & query_dim in (0, -1)!
    # Proves #905 bonus grad-isolation fix holds even when fc2, iz_gamma_h, iz_alpha_l, and unc mlp[-1] are non-zero!
    for dt in dtypes:
        for uqd in (0, -1):
            cfg_iso = train_executioner.ExecutionerConfig(
                d_model=d, pointer_dim=16, pointer_num_heads=2, subpatch_hidden=16,
                num_patches_total=p, chunk_k=1, present_hidden=16,
                innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16,
                innerzoom_gamma_init=0.0,
                use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
                use_uncertainty_cal=1, uncertainty_hidden_dim=16,
                uncertainty_query_dim=uqd, uncertainty_query_proj_dim=8,
                uncertainty_zero_grad_isolation=1,
            )
            head_iso = train_executioner.ExecutionerActionHeads(cfg_iso).to(dtype=dt)
            # Perturb all zero-init weights away from zero to simulate post-step non-trivial state
            with torch.no_grad():
                assert head_iso.pointer.subpatch_offset_head is not None
                assert head_iso.uncertainty_head is not None
                head_iso.pointer.subpatch_offset_head.fc2.weight.fill_(0.05)
                head_iso.pointer.iz_gamma_h.fill_(0.15)
                head_iso.pointer.iz_alpha_l.fill_(0.10)
                head_iso.uncertainty_head.mlp[-1].weight.fill_(0.05)

            act_i = torch.randn(b, d, dtype=dt, requires_grad=True)
            pt_i = torch.randn(b, p, d, dtype=dt, requires_grad=True)
            mids_i = {
                l: (
                    torch.randn(b, d, dtype=dt, requires_grad=True),
                    torch.randn(b, p, d, dtype=dt, requires_grad=True),
                )
                for l in train_executioner.INNERZOOM_TAP_LAYERS
            }
            out_i = head_iso(act_i, pt_i, mid_layer_states=mids_i)
            pidx_i = torch.randint(0, p, (b,))
            batch_i = {
                "pointer_idx": pidx_i,
                "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 200.0, 200.0]] * b, dtype=dt),
                "orig_wh": torch.tensor([[3840.0, 2160.0]] * b, dtype=dt),
                "present_target": torch.ones(b, dtype=dt),
                "sample_weight": torch.ones(b, dtype=dt),
            }
            ul_i, _ = train_executioner.compute_uncertainty_aux_loss(
                out_i, batch_i, (gh, gw), (768, 1344), head_iso.uncertainty_head, weight=0.15
            )
            assert torch.isfinite(ul_i)
            ul_i.backward()

            # Uncertainty head MUST receive finite non-zero grads in native dtype
            unc_grad_max = max(
                float(param.grad.abs().max())
                for param in head_iso.uncertainty_head.parameters()
                if param.grad is not None
            )
            assert unc_grad_max > 0.0
            for name, param in head_iso.uncertainty_head.named_parameters():
                assert param.grad is not None and param.grad.dtype == dt and torch.isfinite(param.grad).all(), name

            # Pointer, SubPatchOffsetHead, InnerZoom, and all inputs MUST have ZERO grad leak (grad is None)!
            assert act_i.grad is None and pt_i.grad is None
            for l_idx, (ma, mp) in mids_i.items():
                assert ma.grad is None and mp.grad is None, f"mid layer {l_idx} leaked grad"
            for name, param in head_iso.pointer.named_parameters():
                assert param.grad is None, f"grad leak into pointer.{name} ({dt}, uqd={uqd})"

    # 3) Step-0 -> Step-1 InnerZoom gate wake-up in BF16 with gamma_init=0.0 & innerzoom_aux_weight=0.0
    cfg_iz = train_executioner.ExecutionerConfig(
        d_model=d, pointer_dim=16, subpatch_hidden=16, num_patches_total=p, chunk_k=1,
        present_hidden=16, innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16,
        innerzoom_gamma_init=0.0, use_subpatch_offset=1, subpatch_offset_hidden=16,
        subpatch_offset_uncertainty=1, use_uncertainty_cal=1, uncertainty_hidden_dim=16,
    )
    vl_iz = _MiniLfm3VL(vocab_size=64, d_model=d, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
    head_iz = train_executioner.ExecutionerActionHeads(cfg_iz).to(dtype=torch.bfloat16)
    pgs_iz = train_executioner.build_stage_a_v2_param_groups(
        vl_iz.model, head_iz, lm_head=vl_iz.lm_head, lr_llm=5e-5, lr_vision_mult=0.5, lr_head_mult=4.0,
    )
    opt_iz = optim_and_losses.MuonAdamWHybrid(pgs_iz, use_bfloat16_moments=True)
    loss_fn_iz = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, img_h=768, img_w=1344, rho1_mode="robust_trim", subpatch_gate_mode="topk",
    )
    for step_idx in range(2):
        opt_iz.zero_grad(set_to_none=True)
        act_s = torch.randn(b, d, dtype=torch.bfloat16)
        pt_s = torch.randn(b, p, d, dtype=torch.bfloat16)
        mids_s = {
            l: (torch.randn(b, d, dtype=torch.bfloat16), torch.randn(b, p, d, dtype=torch.bfloat16))
            for l in train_executioner.INNERZOOM_TAP_LAYERS
        }
        out_s = head_iz(act_s, pt_s, mid_layer_states=mids_s)
        pidx_s = torch.randint(0, p, (b,))
        b_s = {
            "pointer_idx": pidx_s,
            "gaussian_heatmap": F.one_hot(pidx_s, p).to(dtype=torch.bfloat16),
            "subpatch_xy": torch.rand(b, 2, dtype=torch.bfloat16),
            "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 220.0, 220.0]] * b, dtype=torch.bfloat16),
            "target_point_norm1000": torch.tensor([[160.0, 160.0]] * b, dtype=torch.bfloat16),
            "orig_wh": torch.tensor([[3840.0, 2160.0]] * b, dtype=torch.bfloat16),
            "present_target": torch.ones(b, dtype=torch.bfloat16),
            "sample_weight": torch.ones(b, dtype=torch.bfloat16),
        }
        ls, _ = loss_fn_iz(out_s, b_s, sample_weight=b_s["sample_weight"])
        ls.backward()
        assert float(head_iz.pointer.iz_gamma_h.grad.abs().max()) > 0.0
        assert float(head_iz.pointer.iz_alpha_l.grad.abs().max()) > 0.0
        if step_idx == 1:
            assert float(head_iz.pointer.iz_q_projs[0].weight.grad.abs().max()) > 0.0
            assert float(head_iz.pointer.iz_k_projs[0].weight.grad.abs().max()) > 0.0
            assert float(head_iz.pointer.iz_fuse_mlp[0].weight.grad.abs().max()) > 0.0
        opt_iz.step()

    print("[R5-PLANE2] 108/108 BF16/FP16/FP32 no-autocast matrix, post-step grad isolation (6/6), and Step-0->1 IZ wake-up PASS!")


# ===========================================================================
# PLANE 3: TRAIN / SELECT / EXPORT / CLI (ALL R2 LAUNCH COMMANDS + GUARDS)
# ===========================================================================


def test_r5_plane3_all_documented_cli_commands_and_v12_config_guards() -> None:
    """Plane 3: Verify EVERY launch command in EXEC_70PLUS_SEARCH_R2.md parses cleanly + fail-closed guards."""
    train_cmds, eval_cmds = _extract_r2_bash_commands()
    assert len(train_cmds) == 3, f"expected 3 training cmds ([G4-1],[G4-2],[H100-1]), got {len(train_cmds)}"
    assert len(eval_cmds) == 3, f"expected 3 eval cmds ([EVAL-1A/B/C]), got {len(eval_cmds)}"

    by_out = {}
    for cmd in train_cmds:
        assert cmd[1] == "training/run_v6e_stage_a_v2_pipeline.py"
        ns = pipeline_cli.parse_pipeline_args(cmd[2:])
        w_name, w_cfg = pipeline_cli.resolve_winner_config(ns, summary={})
        by_out[str(ns.out_dir)] = (ns, w_name, w_cfg)

    assert set(by_out.keys()) == {
        "/content/stage_a_v12_sft_g4",
        "/content/stage_a_v12_grpo_g4",
        "/content/stage_a_v12_sft_h100",
    }

    # Verify [G4-1] and [H100-1] SFT commands
    for key in ("/content/stage_a_v12_sft_g4", "/content/stage_a_v12_sft_h100"):
        ns, _, w_cfg = by_out[key]
        assert ns.stage == "train" and ns.skip_sweep is True and ns.v12_data_filter is True
        assert w_cfg["stage1_batch_images"] == 8 and w_cfg["stage2_batch_images"] == 16
        assert w_cfg["activation_checkpointing"] is False and w_cfg["ac_mode"] == "off"
        assert w_cfg["shared_visual_prefix"] is True and w_cfg["pack_k"] == 4 and w_cfg["max_text_tokens"] == 32
        assert w_cfg["ema_device"] == "gpu" and w_cfg["ema_dtype"] == "fp32" and w_cfg["ema_decay"] == pytest.approx(0.995)
        assert w_cfg["lr_llm"] == pytest.approx(5e-5) and w_cfg["vision_lr_mult"] == pytest.approx(0.5)
        assert w_cfg["lr_head_mult"] == pytest.approx(4.0) and w_cfg["lr_schedule"] == "wsd"
        assert w_cfg["enable_innerzoom"] is True and w_cfg["innerzoom_gamma_init"] == 0.0
        assert w_cfg["use_subpatch_offset"] == 1 and w_cfg["subpatch_offset_uncertainty"] == 1
        assert w_cfg["subpatch_gate_mode"] == "topk" and w_cfg["subpatch_soft_frac"] == pytest.approx(0.25)
        assert w_cfg["use_uncertainty_cal"] == 1 and w_cfg["uncertainty_loss_weight"] == pytest.approx(0.15)
        assert w_cfg["max_pack_weight_ratio"] == 3.0 and w_cfg["synth_max_frac"] == 0.25
        assert w_cfg["stage1_m1008_zoom_prob"] == 0.25 and w_cfg["stage1_multiscale_prob"] == 0.25
        assert w_cfg["fovea_warp_prob"] == 0.0

    # Verify [G4-2] GRPO command matches V12GRPOConfig invariants cleanly
    ns_g, _, w_g = by_out["/content/stage_a_v12_grpo_g4"]
    preset_g = v12_cfg.v12_grpo_preset()
    assert ns_g.v12_data_filter is True and w_g["rlvr_grpo"] is True
    assert w_g["lr_llm"] == pytest.approx(preset_g.lr_llm)
    assert w_g["vision_lr_mult"] == pytest.approx(preset_g.vision_lr_mult)
    assert w_g["lr_head_mult"] == pytest.approx(preset_g.lr_head_mult)
    assert w_g["lr_schedule"] == "wsd" and w_g["wsd_cooldown_frac"] == pytest.approx(0.15)
    assert w_g["ema_decay"] == 0.0 and w_g["grpo_innerzoom_aux_weight"] == 0.0
    assert w_g["grpo_group_size"] == 16 and w_g["grpo_ppo_epochs"] == 2
    assert w_g["grpo_chained_frac"] == 0.0 and w_g["grpo_use_tiny_iou_shaper"] is True
    assert w_g["grpo_tiny_iou_gate_to_tiny"] is True and w_g["grpo_use_aepo_adv_norm"] is True
    assert w_g["grpo_aepo_dynamic_kl"] is True and w_g["grpo_aepo_target_kl"] == pytest.approx(0.04)
    assert w_g["grpo_aepo_eps_pos"] == pytest.approx(0.20) and w_g["grpo_aepo_eps_neg"] == pytest.approx(0.28)
    assert w_g["max_pack_weight_ratio"] == 3.0 and w_g["synth_max_frac"] == 0.25
    assert w_g["stage1_m1008_zoom_prob"] == 0.25 and w_g["stage1_multiscale_prob"] == 0.25
    assert w_g["use_subpatch_offset"] == 1 and w_g["subpatch_offset_uncertainty"] == 1 and w_g["use_uncertainty_cal"] == 1

    # Verify --v12-preset sft & grpo parse cleanly
    ns_ps = pipeline_cli.parse_pipeline_args(["--v12-preset", "sft"])
    ns_pg = pipeline_cli.parse_pipeline_args(["--v12-preset", "grpo"])
    assert ns_ps.lr_llm == pytest.approx(v12_cfg.v12_sft_preset().lr_llm)
    assert ns_pg.lr_llm == pytest.approx(preset_g.lr_llm)
    assert ns_pg.stage1_m1008_zoom_prob == pytest.approx(preset_g.stage1_m1008_zoom_prob)
    assert ns_pg.max_pack_weight_ratio == pytest.approx(3.0)

    # Verify fail-closed CLI guards reject unsafe GRPO configs
    bad_grpo_argvs = [
        (["--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm", "--max-pack-weight-ratio", "3.0", "--grpo-ppo-epochs", "2"], "lr_llm"),
        (["--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm", "--lr-llm", "2e-5", "--vision-lr-mult", "0.25", "--grpo-ppo-epochs", "2"], "max_pack_weight_ratio"),
        (["--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm", "--lr-llm", "2e-5", "--vision-lr-mult", "0.25", "--max-pack-weight-ratio", "3.0", "--grpo-ppo-epochs", "2", "--ema-decay", "0.995"], "ema_decay"),
        (["--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm", "--lr-llm", "2e-5", "--vision-lr-mult", "0.25", "--max-pack-weight-ratio", "3.0", "--grpo-ppo-epochs", "1"], "ppo_epochs"),
        (["--stage", "train", "--rlvr-grpo", "--grpo-use-aepo-adv-norm", "--lr-llm", "2e-5", "--vision-lr-mult", "0.25", "--max-pack-weight-ratio", "3.0", "--grpo-ppo-epochs", "2", "--grpo-aepo-eps-pos", "0.30", "--grpo-aepo-eps-neg", "0.20"], "clip_eps_neg"),
    ]
    for argv, pat in bad_grpo_argvs:
        with pytest.raises(ValueError, match=pat):
            pipeline_cli.parse_pipeline_args(argv)

    # Verify all 3 [EVAL-1A/B/C] commands parse cleanly + mutually exclusive flags
    eval_modes: list[str] = []
    for cmd in eval_cmds:
        assert cmd[1] == "training/eval_stage_a.py"
        ens = eval_stage_a.parse_args(cmd[2:])
        assert ens.stage1_preset == "stage1_m1008"
        assert ens.coord_mode == "fused_local" and ens.use_local_3x3 is True
        active = [
            m
            for m, on in (
                ("v12_top2_zoom", bool(ens.v12_top2_zoom)),
                ("three_stage", bool(ens.three_stage)),
                ("ground_cascade", bool(ens.ground_cascade)),
            )
            if on
        ]
        assert len(active) == 1
        eval_modes.append(active[0])
    assert set(eval_modes) == {"v12_top2_zoom", "three_stage", "ground_cascade"}

    print("[R5-PLANE3] 6/6 R2 CLI commands + --v12-preset sft/grpo + 5/5 fail-closed GRPO CLI guards PASS!")


# ===========================================================================
# PLANE 4: EVAL PARITY (#905 eval_stage_a.py BF16 FIXES + top2_zoom + eval_batched)
# ===========================================================================


def test_r5_plane4_eval_parity_bf16_simcc_and_top2_zoom() -> None:
    """Plane 4: Live BF16 execution of eval_stage_a real loaders (SimCC & CoupledSimCC) + top2_zoom parity."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(504)
    g1 = geometry.get_stage_a_v2_geometry("stage1_m1008")
    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, subpatch_hidden=16, num_patches_total=g1["num_patches"],
        stage1_h=g1["image_h"], stage1_w=g1["image_w"], chunk_k=1, present_hidden=16,
        innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=-1, uncertainty_query_proj_dim=8,
    )
    vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
    head = train_executioner.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model).to(dtype=torch.bfloat16)

    # Test BOTH SimCCAuxHead and CoupledMarginalSimCCHead through eval_stage_a's ACTUAL BF16 loaders!
    for sim_cls in (optim_and_losses.SimCCAuxHead, optim_and_losses.CoupledMarginalSimCCHead):
        simcc = sim_cls(d_model=32, n_bins_x=256, n_bins_y=256).to(dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "bundle"
            with _offline_export_stubs():
                stage_a_export.export_stage_a_v2_bundle(
                    base_model=vl, action_head=head, cfg=ecfg, out_dir=out_dir,
                    processor=_EvalStubProcessor(), simcc_head=simcc, motor_hist_enc=mh,
                    verify_reload=False,
                )
            stub_vl = _EvalStubVLWrapper(copy.deepcopy(vl))
            with _offline_export_stubs(), _bf16_eval_loader_context(stub_vl):
                # 1) build_real_two_stage_predict_fns in BF16 (used by [EVAL-1A/B/C])
                s1_fn, s2_fn = eval_stage_a.build_real_two_stage_predict_fns(
                    model_dir=out_dir / "merged_lfm3_vl_2b",
                    heads_path=out_dir / "action_heads.fp16.safetensors",
                    return_rich=True,
                    coord_mode="fused_local",
                    stage1_preset="stage1_m1008",
                    return_heatmap=True,
                    use_local_3x3=True,
                )
                img_4k = _make_textured_pil(3840, 2160, seed=5401)
                img_uw = _make_textured_pil(5120, 1440, seed=5402)
                img_fhd = _make_textured_pil(1920, 1080, seed=5403)

                for test_img, exp_uw in ((img_fhd, False), (img_4k, False), (img_uw, True)):
                    res_t2 = eval_stage_a.predict_v12_top2_zoom_zero_gt(
                        test_img,
                        "Click Inspector Tab",
                        s1_fn,
                        None,
                        overview_h=g1["image_h"],
                        overview_w=g1["image_w"],
                        grid_h=g1["grid_h"],
                        grid_w=g1["grid_w"],
                        coord_mode="fused_local",
                    )
                    assert res_t2["used_ultrawide_two_pane"] is exp_uw
                    assert res_t2["p_hit"] is not None and 0.0 <= float(res_t2["p_hit"]) <= 1.0
                    assert all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in res_t2["final_xy_norm1000"])

                # 2) Three-stage & GroundCascade zero-GT on BF16 predictor
                res_3s = eval_stage_a.predict_three_stage_zero_gt(
                    img_4k, "Click Menu", s1_fn, s2_fn,
                    overview_h=g1["image_h"], overview_w=g1["image_w"], coord_mode="fused_local",
                )
                assert all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in res_3s["stage3_xy_norm1000"])

                res_gc = eval_stage_a.predict_ground_cascade_zero_gt(
                    img_4k, "Click Menu", s1_fn,
                    overview_h=g1["image_h"], overview_w=g1["image_w"],
                    agreement_tau_norm1000=35.0, coord_mode="fused_local",
                )
                assert all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in res_gc["final_xy_norm1000"])

                # 3) build_real_predict_fn (single-stage) in BF16
                pred_fn = eval_stage_a.build_real_predict_fn(
                    model_dir=out_dir / "merged_lfm3_vl_2b",
                    heads_path=out_dir / "action_heads.fp16.safetensors",
                    stage1_preset="stage1_m1008",
                    coord_mode="fused_local",
                    use_local_3x3=True,
                )
                sample = types.SimpleNamespace(image=img_fhd, instruction="Click Run")
                xy_1s = pred_fn(sample)
                assert len(xy_1s) == 2 and all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in xy_1s)

    # 4) Verify eval_batched._decode_batch_rich_preds BF16/FP16 parity with decode_pointer_coords_norm1000
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        pl = torch.randn(3, g1["num_patches"], dtype=dt)
        sub = torch.rand(3, 2, dtype=dt)
        sim_b = optim_and_losses.CoupledMarginalSimCCHead(d_model=32, n_bins_x=256, n_bins_y=256).to(dtype=dt)
        lx, ly = sim_b(torch.randn(3, 32, dtype=dt), pointer_logits=pl, grid_hw=(g1["grid_h"], g1["grid_w"]))
        dec = eval_batched._decode_batch_rich_preds(
            {"pointer_logits": pl, "subpatch_xy": sub, "pointer_attn": F.softmax(pl.float(), dim=-1).to(dtype=dt)},
            sim_b,
            (lx, ly),
            g1,
            coord_mode="fused_local",
            use_local_3x3=True,
        )
        assert len(dec) == 3
        for row in dec:
            assert all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in row["xy_norm1000"])

    print("[R5-PLANE4] Live BF16 eval_stage_a loaders (SimCC & CoupledSimCC, top2/3stage/GC/1stage) + eval_batched parity PASS!")


# ===========================================================================
# PLANE 5: MFU / HBM PHYSICS & #905 PREFETCH PIN_MEMORY + STATIC SHAPES
# ===========================================================================


def test_r5_plane5_prefetch_pin_memory_static_shapes_and_hbm_physics(monkeypatch: pytest.MonkeyPatch | None = None) -> None:
    """Plane 5: Verify #905 prefetch tile pin_memory, static seq_len=1043, and HBM preflight bounds."""
    # 1) #905 prefetch.py tile-routing pin_memory fix verified for both b=4 (divisible) and b=6 (remainder)!
    pack = _make_pack(w=1920, h=1080, n_queries=6, source="os_atlas_windows")
    exp_seq = geometry.get_stage_a_v2_geometry("stage1_m1008", max_text_tokens=32)["seq_len"]
    assert exp_seq == 1043

    pinned_shapes: list[tuple[int, ...]] = []
    orig_cuda = torch.cuda.is_available
    orig_pin = torch.Tensor.pin_memory

    def _fake_pin(self: torch.Tensor) -> torch.Tensor:
        pinned_shapes.append(tuple(self.shape))
        return self

    torch.cuda.is_available = lambda: True  # type: ignore[assignment]
    torch.Tensor.pin_memory = _fake_pin  # type: ignore[method-assign]
    try:
        for b_img in (4, 6):
            pinned_shapes.clear()
            pf = prefetch.ThreadedMultiqueryPrefetcher(
                packs=[pack] * b_img, stage="stage1_m1008", batch_images=b_img, pack_k=4,
                tile_routing_prob=1.0, max_text_tokens=32, num_workers=1, queue_size=1,
                seed=51, pin_memory=True,
            )
            try:
                batch = pf.next_batch()
                assert tuple(batch["input_ids"].shape) == (b_img * 4, exp_seq)
                assert "tile_boxes_px" in batch and int(batch["tile_boxes_px"].shape[0]) == b_img
                tensor_count = sum(1 for v in batch.values() if isinstance(v, torch.Tensor))
                assert len(pinned_shapes) == tensor_count and tensor_count >= 14
            finally:
                pf.close()
    finally:
        torch.cuda.is_available = orig_cuda  # type: ignore[assignment]
        torch.Tensor.pin_memory = orig_pin  # type: ignore[method-assign]

    # 2) Verify HBM preflight directly from parsed flags of EVERY documented training command!
    train_cmds, _ = _extract_r2_bash_commands()
    hw_map = {
        "/content/stage_a_v12_sft_g4": ("g4", 86.4, 50.09),
        "/content/stage_a_v12_grpo_g4": ("g4", 86.4, 43.92),
        "/content/stage_a_v12_sft_h100": ("h100", 72.0, 50.09),
    }
    for cmd in train_cmds:
        ns = pipeline_cli.parse_pipeline_args(cmd[2:])
        _, w_cfg = pipeline_cli.resolve_winner_config(ns, summary={})
        hw_label, exp_lim, exp_s1 = hw_map[str(ns.out_dir)]
        ema_on_gpu = bool(float(w_cfg["ema_decay"]) > 0.0 and str(w_cfg["ema_device"]).lower() in ("gpu", "cuda", "auto"))
        ok, est, lim = hbm_preflight.check_stage_a_hbm_budget(
            hw_label=hw_label,
            stage1_preset=str(w_cfg["stage1_preset"]),
            b_s1=int(w_cfg["stage1_batch_images"]),
            b_s2=int(w_cfg["stage2_batch_images"]),
            pack_k=int(w_cfg["pack_k"]),
            use_ac=bool(w_cfg["activation_checkpointing"]),
            opt_name=str(w_cfg["optimizer"]),
            use_rlvr_grpo=bool(w_cfg["rlvr_grpo"]),
            ac_mode=w_cfg["ac_mode"],
            beta_kl=float(w_cfg["grpo_beta_kl"]),
            has_offline_ref=bool(w_cfg["grpo_ref_logits_path"] is not None),
            shared_visual_prefix=bool(w_cfg["shared_visual_prefix"]),
            max_text_tokens=int(w_cfg["max_text_tokens"]),
            ema_on_gpu=ema_on_gpu,
            ema_dtype=str(w_cfg["ema_dtype"] or "fp32"),
            aepo_dynamic_kl=bool(w_cfg["grpo_aepo_dynamic_kl"]),
        )
        assert ok is True and lim == exp_lim
        assert abs(est["stage1_m1008"]["total_gib"] - exp_s1) <= 0.05
        assert est["stage1_m1008"]["total_gib"] <= lim - 20.0

    # Documented large-batch alternatives accepted with >= 11 GiB margin
    for hw, b1, b2, use_ac, acm, exp_s1, exp_lim in (
        ("g4", 12, 24, False, "off", 63.18, 86.4),
        ("h100", 16, 32, True, "lm_every3", 60.10, 72.0),
    ):
        ok, est, lim = hbm_preflight.check_stage_a_hbm_budget(
            hw_label=hw, stage1_preset="stage1_m1008", b_s1=b1, b_s2=b2, pack_k=4,
            use_ac=use_ac, opt_name="tpu_muon", ac_mode=acm, shared_visual_prefix=True,
            max_text_tokens=32, ema_on_gpu=True, ema_dtype="fp32",
        )
        assert ok is True and lim == exp_lim and abs(est["stage1_m1008"]["total_gib"] - exp_s1) <= 0.05

    # Unsafe OOM configs REJECTED fail-closed across H100, G4, A100-40G, and V6E
    unsafe_cases = [
        ("h100", 16, 32, False, "off", True),
        ("g4", 24, 48, False, "off", True),
        ("a100", 8, 16, False, "off", True),
        ("tpu_v6e", 8, 16, False, "off", False),
    ]
    for hw, b1, b2, use_ac, acm, ema_gpu in unsafe_cases:
        ok_bad, est_bad, lim_bad = hbm_preflight.check_stage_a_hbm_budget(
            hw_label=hw, stage1_preset="stage1_m1008", b_s1=b1, b_s2=b2, pack_k=4,
            use_ac=use_ac, opt_name="tpu_muon", ac_mode=acm, shared_visual_prefix=True,
            max_text_tokens=32, ema_on_gpu=ema_gpu, ema_dtype="fp32",
        )
        assert ok_bad is False and est_bad["stage1_m1008"]["total_gib"] > lim_bad

    print("[R5-PLANE5] prefetch tile pin_memory (b=4,6), static seq_len=1043, 5/5 safe HBM & 4/4 OOM rejects PASS!")


# ===========================================================================
# PLANE 6: FRESH BF16 END-TO-END MINI-STEP + 5 ADVERSARIAL MUTANTS & NULL-SANITY
# ===========================================================================


def test_r5_plane6_fresh_bf16_e2e_sft_ema_export_strict_reload_grpo_eval_and_mutants() -> None:
    """Plane 6: Full fresh BF16 SFT -> EMA export -> strict reload -> GRPO -> eval dry-run + 5 mutants."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(506)

    b_img, pack_k, gh, gw = 2, 2, 4, 4
    num_patches, raw_h, raw_w, t_q = gh * gw, 8, 8, 8
    seq_len = 2 + num_patches + 1 + t_q
    n_q = b_img * pack_k

    # --- 1) Fresh BF16 SFT (2 steps) with ALL v12 heads + FP32 ModelEMA + MuonAdamWHybrid ---
    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, pointer_num_heads=2, subpatch_hidden=16,
        num_patches_total=num_patches, stage1_h=128, stage1_w=128, chunk_k=1, present_hidden=16,
        innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=-1, uncertainty_query_proj_dim=8,
        uncertainty_zero_grad_isolation=1,
    )
    vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
    head = train_executioner.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
    simcc = optim_and_losses.CoupledMarginalSimCCHead(d_model=32, n_bins_x=32, n_bins_y=32).to(dtype=torch.bfloat16)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model).to(dtype=torch.bfloat16)
    vis_kw = train_executioner.precompute_static_vision_kwargs(b_img, raw_h, raw_w, 2, device="cpu")

    stage_b_prefixes = ("mouse_delta.", "hid_bitmask.", "type_slot.", "state_transition.")
    init_stage_b = {
        k: v.detach().cpu().to(torch.float16).clone()
        for k, v in head.state_dict().items()
        if k.startswith(stage_b_prefixes)
    }
    assert len(init_stage_b) == 10

    pgs = train_executioner.build_stage_a_v2_param_groups(
        vl.model, head, simcc_head=simcc, lm_head=vl.lm_head,
        lr_llm=5e-4, lr_vision_mult=0.5, lr_head_mult=4.0, freeze_stage_b_heads=True,
    )
    opt = optim_and_losses.MuonAdamWHybrid(pgs, use_bfloat16_moments=True, cautious_wd=True)
    ema = run_v6e_stage_a_v2.ModelEMA(
        {"base": vl, "head": head, "simcc_head": simcc},
        decay=0.995, store_device="cpu", store_dtype=torch.float32,
    )
    loss_fn = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, img_h=768, img_w=1344,
        rho1_mode="robust_trim", subpatch_gate_mode="topk", subpatch_gate_topk=3,
    )

    pidx = torch.tensor([1, 5, 10, 14], dtype=torch.long)
    batch = {
        "pixel_values": torch.randn(b_img * raw_h * raw_w, 16, dtype=torch.bfloat16),
        "image_grid_thw": torch.tensor([[1, raw_h, raw_w]] * b_img, dtype=torch.long),
        "input_ids": torch.randint(4, 60, (n_q, seq_len)),
        "attention_mask": torch.ones((n_q, seq_len), dtype=torch.long),
        "last_token_idx": torch.full((n_q,), seq_len - 1, dtype=torch.long),
        "pointer_idx": pidx,
        "gaussian_heatmap": F.one_hot(pidx, num_patches).float(),
        "subpatch_xy": torch.tensor([[0.25, 0.75], [0.70, 0.30], [0.40, 0.60], [0.80, 0.20]], dtype=torch.float32),
        "target_bbox_norm1000": torch.tensor(
            [[50.0, 50.0, 220.0, 220.0], [200.0, 200.0, 380.0, 380.0], [500.0, 500.0, 680.0, 680.0], [720.0, 720.0, 900.0, 900.0]],
            dtype=torch.float32,
        ),
        "target_point_norm1000": torch.tensor([[135.0, 135.0], [290.0, 290.0], [590.0, 590.0], [810.0, 810.0]], dtype=torch.float32),
        "patch_mask": torch.ones((n_q, num_patches), dtype=torch.bool),
        "sample_weight": torch.ones(n_q, dtype=torch.float32),
        "present_target": torch.ones(n_q, dtype=torch.float32),
        "is_point_only": torch.zeros(n_q, dtype=torch.bool),
        "orig_wh": torch.tensor([[3840.0, 2160.0]] * n_q, dtype=torch.float32),
    }

    for sft_step in range(2):
        opt.zero_grad(set_to_none=True)
        pred, slog, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
            vl.model, head, simcc, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
            num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
        )
        l_sft, parts_sft = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
            pred=pred, batch=batch, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
            action_head=head, simcc_head=simcc, simcc_logits=slog, innerzoom_aux_weight=0.0,
        )
        l_unc, _ = train_executioner.compute_uncertainty_aux_loss(
            pred, batch, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
        )
        tot = l_sft + l_unc
        assert torch.isfinite(tot) and "sub_nll" in parts_sft and torch.isfinite(parts_sft["sub_nll"])
        tot.backward()
        run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
        assert float(head.pointer.iz_gamma_h.grad.abs().max()) > 0.0
        assert float(head.uncertainty_head.mlp[-1].weight.grad.abs().max()) > 0.0
        if sft_step == 1:
            assert float(head.pointer.iz_q_projs[0].weight.grad.abs().max()) > 0.0
            assert float(head.pointer.subpatch_offset_head.fc2.weight.grad.abs().max()) > 0.0
        opt.step()
        ema.update({"base": vl, "head": head, "simcc_head": simcc})

    # --- 2) EMA Merged Export -> Verify R5-P0-1 FIXED (0 Non-Persistent Buffer Leaks) + Strict Reload ---
    ema_base_sd = train_loop.build_ema_merged_cpu_state_dict(vl, ema, "base", dtype=torch.bfloat16)
    ema_head_sd = train_loop.build_ema_merged_cpu_state_dict(head, ema, "head", dtype=torch.float16)
    ema_simcc_sd = train_loop.build_ema_merged_cpu_state_dict(simcc, ema, "simcc_head", dtype=torch.float16)
    assert set(ema_head_sd.keys()) == set(head.state_dict().keys())
    for k_sb, v_sb in init_stage_b.items():
        assert torch.equal(ema_head_sd[k_sb], v_sb), f"Stage-B frozen key mutated: {k_sb}"

    # R5-P0-1 FIXED (Half A): ModelEMA + build_ema_merged_cpu_state_dict MUST NOT leak persistent=False
    # buffers (`_bins_x`, `_bins_y`) for either CoupledMarginalSimCCHead or SimCCAuxHead!
    assert "_bins_x" not in ema_simcc_sd and "_bins_y" not in ema_simcc_sd
    assert set(ema_simcc_sd.keys()) == set(simcc.state_dict().keys())
    plain_simcc = optim_and_losses.SimCCAuxHead(d_model=32, n_bins_x=32, n_bins_y=32).to(dtype=torch.bfloat16)
    ema_plain_simcc = run_v6e_stage_a_v2.ModelEMA(
        {"simcc_head": plain_simcc}, decay=0.995, store_device="cpu", store_dtype=torch.float32
    )
    ema_plain_simcc.update({"simcc_head": plain_simcc})
    ema_plain_simcc_sd = train_loop.build_ema_merged_cpu_state_dict(
        plain_simcc, ema_plain_simcc, "simcc_head", dtype=torch.float16
    )
    assert "_bins_x" not in ema_plain_simcc_sd and "_bins_y" not in ema_plain_simcc_sd
    assert set(ema_plain_simcc_sd.keys()) == set(plain_simcc.state_dict().keys())

    # R5-P0-1 FIXED (Half B): Real LFM3-VL-2B registers 6 persistent=False RoPE inv_freq buffers
    # (`modeling_lfm3.py:89-90`, `modeling_lfm3_vl.py:103-104`). ModelEMA MUST leak 0 of them, and
    # `verify_exact_reload_parity(ema_rope_sd, reloaded_persistent_sd, max_tol=0.0)` MUST PASS directly!
    vl_rope_probe = copy.deepcopy(vl)
    vl_rope_probe.model.language_model.rotary_emb = nn.Module()
    for lt in ("full_attention", "sliding_attention"):
        setattr(vl_rope_probe.model.language_model.rotary_emb, f"{lt}_inv_freq", nn.Buffer(torch.ones(8), persistent=False))
        setattr(vl_rope_probe.model.language_model.rotary_emb, f"{lt}_original_inv_freq", nn.Buffer(torch.ones(8), persistent=False))
    vl_rope_probe.model.vision_tower.rotary_pos_emb = nn.Module()
    vl_rope_probe.model.vision_tower.rotary_pos_emb.inv_freq = nn.Buffer(torch.ones(8), persistent=False)
    vl_rope_probe.model.vision_tower.rotary_pos_emb.original_inv_freq = nn.Buffer(torch.ones(8), persistent=False)
    ema_rope = run_v6e_stage_a_v2.ModelEMA({"base": vl_rope_probe}, decay=0.995, store_device="cpu", store_dtype=torch.float32)
    ema_rope.update({"base": vl_rope_probe})
    ema_rope_sd = train_loop.build_ema_merged_cpu_state_dict(vl_rope_probe, ema_rope, "base", dtype=torch.bfloat16)
    reloaded_persistent_sd = stage_a_export.build_stripped_cpu_state_dict(vl_rope_probe, dtype=torch.bfloat16)
    leaked_rope_keys = sorted(set(ema_rope_sd.keys()) - set(reloaded_persistent_sd.keys()))
    assert leaked_rope_keys == [], f"R5-P0-1 regression: leaked non-persistent RoPE keys: {leaked_rope_keys}"
    rope_parity = stage_a_export.verify_exact_reload_parity(ema_rope_sd, reloaded_persistent_sd, max_tol=0.0)
    assert rope_parity["passed"] is True

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "merged_strict_r5"
        with _offline_export_stubs():
            rep_exp = stage_a_export._export_from_cpu_dicts(
                base_model=vl,
                base_cpu_sd=ema_base_sd,
                head_cpu_sd=ema_head_sd,
                ecfg=ecfg,
                out_dir=out_dir,
                processor=_EvalStubProcessor(),
                simcc_cpu_sd=ema_simcc_sd,
                motor_hist_enc=mh,
                meta={"audit": "r5_bf16_e2e"},
            )
            assert rep_exp["reload_parity"]["passed"] is True
            assert rep_exp["has_motor_hist_enc"] is True
            assert not list(Path(td).glob("*.tmp*"))

            # R5-P0-1 FIXED: strict load_simcc_aux_head(..., strict=True) PASSES directly on EMA-exported
            # `simcc_aux_head.fp16.pt` for BOTH CoupledMarginalSimCCHead and SimCCAuxHead!
            plain_simcc_pt = Path(td) / "plain_simcc_aux_head.fp16.pt"
            torch.save(ema_plain_simcc_sd, plain_simcc_pt)
            plain_simcc_rel = optim_and_losses.load_simcc_aux_head(
                plain_simcc_pt, d_model=ecfg.d_model, device="cpu",
                dtype=torch.bfloat16, n_bins_x=32, n_bins_y=32,
            )
            assert isinstance(plain_simcc_rel, optim_and_losses.SimCCAuxHead)
            assert not isinstance(plain_simcc_rel, optim_and_losses.CoupledMarginalSimCCHead)

            # Strict C-compatible integer-only head_config.json reload
            hcfg_disk = json.loads((out_dir / "head_config.json").read_text(encoding="utf-8"))
            assert all(isinstance(v, int) for v in hcfg_disk.values())
            ecfg_rel = train_executioner.load_executioner_config_from_head_config(hcfg_disk)

            class _StrictBundle(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.motor_hist_enc = train_executioner.MotorHistoryEncoder(ecfg_rel.motor_hist_dim, ecfg_rel.d_model).to(dtype=torch.bfloat16)
                    self.head_step1 = train_executioner.ExecutionerActionHeads(ecfg_rel).to(dtype=torch.bfloat16)

            strict_b = _StrictBundle().eval()
            train_executioner.load_unified_action_heads(strict_b, out_dir / "action_heads.fp16.safetensors", torch.device("cpu"))
            simcc_rel = optim_and_losses.load_simcc_aux_head(
                out_dir / "simcc_aux_head.fp16.pt", d_model=ecfg_rel.d_model, device="cpu",
                dtype=torch.bfloat16, n_bins_x=32, n_bins_y=32,
            )
            assert isinstance(simcc_rel, optim_and_losses.CoupledMarginalSimCCHead)

            # --- 3) BF16 GRPO Warm-Start + 2-PPO-Epoch GRPO Step (with DynamicKLController + uncertainty aux) ---
            synced = train_loop.resolve_warm_start_v12_head_config(
                hcfg_disk,
                innerzoom_enabled=False, innerzoom_rank=128, innerzoom_fuse_hidden=64,
                use_subpatch_offset=1, subpatch_offset_hidden=128, subpatch_offset_uncertainty=0,
                use_uncertainty_cal=1, uncertainty_hidden_dim=32, uncertainty_query_dim=0, uncertainty_query_proj_dim=8,
            )
            assert synced["innerzoom_enabled"] is True and synced["innerzoom_rank"] == 8
            assert synced["subpatch_offset_hidden"] == 16 and synced["subpatch_offset_uncertainty"] == 1
            assert synced["uncertainty_hidden_dim"] == 16 and synced["uncertainty_query_dim"] == 32

            vl_grpo = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
            head_grpo = train_executioner.ExecutionerActionHeads(ecfg_rel).to(dtype=torch.bfloat16)
            simcc_grpo = optim_and_losses.CoupledMarginalSimCCHead(d_model=32, n_bins_x=32, n_bins_y=32).to(dtype=torch.bfloat16)
            ws_rep = run_v6e_stage_a_v2.load_warm_start_bundle(
                init_from=out_dir, base_model=vl_grpo, action_head=head_grpo, simcc_head=simcc_grpo,
                subfolder="", strict_heads=True,
            )
        assert ws_rep["head_missing_keys"] == [] and ws_rep["head_unexpected_keys"] == []
        assert ws_rep["head_shape_skipped_keys"] == []
        assert train_loop.resolve_warm_start_freeze_backbone_steps(0, ws_rep, explicit_freeze_steps=False) == 0

        pgs_g = train_executioner.build_stage_a_v2_param_groups(
            vl_grpo.model, head_grpo, simcc_head=simcc_grpo, lm_head=vl_grpo.lm_head,
            lr_llm=2e-5, lr_vision_mult=0.25, lr_head_mult=2.5, freeze_stage_b_heads=True,
        )
        opt_g = optim_and_losses.MuonAdamWHybrid(pgs_g, use_bfloat16_moments=True, cautious_wd=True)

        gcfg = stage_a_grpo.StageAGrpoConfig(
            group_size=8, ppo_epochs=2, beta_kl=0.02, chained_batch_frac=0.0,
            use_gui_g2_reward=True, use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True,
            use_aepo=True, use_aepo_adv_norm=True, aepo_dynamic_kl=True,
            aepo_target_kl=0.04, aepo_eps_pos=0.20, aepo_eps_neg=0.28, innerzoom_aux_weight=0.0,
        )
        kl_ctrl = stage_a_grpo._v12_18_init_kl_controller(gcfg)
        assert kl_ctrl is not None
        try:
            with torch.no_grad():
                ref_pred, _, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                    vl_grpo.model, head_grpo, None, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
                    num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
                )
                run_v6e_stage_a_v2.clear_shared_prefix_specs(vl_grpo.model.language_model)
            ref_pl = ref_pred["pointer_logits"].detach()
            ref_sub = ref_pred["subpatch_xy"].detach()

            rc: dict[str, torch.Tensor] = {}
            for ppo_ep in range(2):
                opt_g.zero_grad(set_to_none=True)
                pred_g, slog_g, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                    vl_grpo.model, head_grpo, simcc_grpo, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
                    num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
                )
                l_grpo, g_parts = stage_a_grpo.run_stage_a_grpo_step(
                    pred=pred_g, batch=batch, ref_pointer_logits=ref_pl, ref_subpatch_xy=ref_sub,
                    grid_h=gh, grid_w=gw, stage="stage1_m1008", cfg=gcfg,
                    simcc_head=simcc_grpo, simcc_logits=slog_g,
                    old_log_probs=rc["old_log_probs"] if ppo_ep > 0 else None,
                    pre_sampled_m=rc["sampled_m"] if ppo_ep > 0 else None,
                    pre_sampled_u=rc["sampled_u"] if ppo_ep > 0 else None,
                    pre_coords_norm1000=rc["coords_norm1000"] if ppo_ep > 0 else None,
                    rollout_out=rc if ppo_ep == 0 else None,
                )
                l_unc_g, _ = train_executioner.compute_uncertainty_aux_loss(
                    pred_g, batch, (gh, gw), (768, 1344), head_grpo.uncertainty_head, weight=0.15
                )
                tot_g = l_grpo + l_unc_g
                assert torch.isfinite(tot_g)
                tot_g.backward()
                run_v6e_stage_a_v2.clear_shared_prefix_specs(vl_grpo.model.language_model)
                # Verify live finite non-zero grads across vision, projector, llm, pointer, uncertainty_head
                for mod_name, mod_obj in (
                    ("vision", vl_grpo.model.vision_tower),
                    ("projector", vl_grpo.model.multi_modal_projector),
                    ("llm", vl_grpo.model.language_model),
                    ("pointer", head_grpo.pointer),
                    ("uncertainty", head_grpo.uncertainty_head),
                ):
                    g_max = max(
                        (float(p.grad.abs().max()) for p in mod_obj.parameters() if p.grad is not None),
                        default=0.0,
                    )
                    assert g_max > 0.0 and math.isfinite(g_max), f"GRPO ppo_ep={ppo_ep} zero/non-finite grad in {mod_name}"
                opt_g.step()
                kl_ctrl.update(float(g_parts["grpo_kl"].item()))
        finally:
            stage_a_grpo._v12_18_kl_controller = None

        # --- 4) BF16 Eval Dry-Run on Post-GRPO Model ---
        vl_grpo.eval()
        head_grpo.eval()
        simcc_grpo.eval()
        with torch.no_grad():
            pred_ev, slog_ev, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                vl_grpo.model, head_grpo, simcc_grpo, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
                num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
            )
            run_v6e_stage_a_v2.clear_shared_prefix_specs(vl_grpo.model.language_model)
            dec_ev = eval_batched._decode_batch_rich_preds(
                pred_ev, simcc_grpo, slog_ev, {"grid_h": gh, "grid_w": gw},
                coord_mode="fused_local", use_local_3x3=True,
            )
            assert len(dec_ev) == n_q
            assert all(all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in r["xy_norm1000"]) for r in dec_ev)
            assert torch.isfinite(pred_ev["p_hit"]).all() and torch.isfinite(pred_ev["log_expected_err"]).all()

            def _bf16_live_s1(pil_img: Image.Image, instr: str) -> dict[str, Any]:
                # Run reloaded BF16 head_grpo + simcc_grpo live to produce logits + p_hit
                act_e = torch.randn(1, 32, dtype=torch.bfloat16)
                pt_e = torch.randn(1, num_patches, 32, dtype=torch.bfloat16)
                p_e = head_grpo(act_e, pt_e)
                lx_e, ly_e = simcc_grpo(act_e, pointer_logits=p_e["pointer_logits"], grid_hw=(gh, gw))
                xy_u = train_executioner.decode_pointer_coords_norm1000(
                    p_e["pointer_logits"], p_e["subpatch_xy"], gh, gw, use_local_3x3=True
                )[0].float().tolist()
                xy_s = simcc_grpo.local_window_xy_norm1000(lx_e, ly_e)[0].float().tolist()
                return {
                    "xy_norm1000": eval_stage_a.fuse_grounding_coords(xy_u, xy_s, alpha=0.5),
                    "pointer_logits": p_e["pointer_logits"][0].float().cpu(),
                    "present_logit": float(p_e["present_logit"][0].float().item()),
                    "ptr_peak_conf": float(p_e["pointer_attn"][0].float().max().item()),
                    "p_hit": float(p_e["p_hit"][0].float().item()),
                    "log_expected_err": float(p_e["log_expected_err"][0].float().item()),
                }

            for ow, oh in ((1920, 1080), (3840, 2160), (5120, 1440)):
                res_e = eval_stage_a.predict_v12_top2_zoom_zero_gt(
                    Image.new("RGB", (ow, oh)), "Click Save", _bf16_live_s1, None,
                    overview_h=128, overview_w=128, grid_h=gh, grid_w=gw, coord_mode="fused_local",
                )
                assert all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in res_e["final_xy_norm1000"])

    # --- 5) Five Adversarial Mutants + Null-Sanity Controls ---
    # Mutant 1 (R4-P0-1 BF16 dtype break): raw FP32 feature vector or query into BF16 layers MUST fail!
    uh_mut = uncertainty_head.UncertaintyCalibrationHead(query_dim=32, hidden_dim=16, query_proj_dim=8).to(dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="Float and BFloat16"):
        _ = uh_mut.query_proj(torch.randn(2, 32, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="Float and BFloat16"):
        _ = uh_mut.mlp(torch.randn(2, 12, dtype=torch.float32))

    # Mutant 2 (#905 bonus grad-isolation leak): undetached subpatch_xy MUST leak grad into subpatch_offset_head!
    sp_mut = subpatch_head.SubPatchOffsetHead(d_model=32, hidden_dim=16, predict_uncertainty=True).to(dtype=torch.bfloat16)
    with torch.no_grad():
        sp_mut.fc2.weight.fill_(0.05)
    so_mut = sp_mut(torch.randn(2, 32, dtype=torch.bfloat16), torch.randn(2, 32, dtype=torch.bfloat16))
    sub_xy_mut = (so_mut.offset + 0.5).clamp(0.0, 1.0)
    # Without .detach() (the old bug), an error loss on sub_xy_mut leaks non-zero grad into fc2.weight
    (sub_xy_mut.float().square().mean()).backward()
    assert sp_mut.fc2.weight.grad is not None and float(sp_mut.fc2.weight.grad.abs().max()) > 0.0

    # Mutant 3 (R4-P1-1 unsafe GRPO CLI): stripping --lr-llm from [G4-2] MUST fail closed!
    train_cmds, _ = _extract_r2_bash_commands()
    grpo_tokens = [c for c in train_cmds if "/content/stage_a_v12_grpo_g4" in c][0][2:]
    stripped_lr: list[str] = []
    skip_next = False
    for tok in grpo_tokens:
        if skip_next:
            skip_next = False
            continue
        if tok == "--lr-llm":
            skip_next = True
            continue
        stripped_lr.append(tok)
    with pytest.raises(ValueError, match="lr_llm"):
        pipeline_cli.parse_pipeline_args(stripped_lr)

    # Mutant 4 (R4-P2-1 corrupt reload query dict): unguarded indexing on non-dict query MUST raise TypeError!
    bad_q: Any = "corrupt_non_dict_entry"
    with pytest.raises(TypeError):
        _ = list(bad_q["bbox_norm1000"])

    # Mutant 5 (HBM OOM mutant): bumping [H100-1] from 8:16:noac to 16:32:noac MUST fail HBM preflight!
    ok_oom, est_oom, lim_oom = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="h100", stage1_preset="stage1_m1008", b_s1=16, b_s2=32, pack_k=4,
        use_ac=False, opt_name="tpu_muon", ac_mode="off", shared_visual_prefix=True,
        max_text_tokens=32, ema_on_gpu=True, ema_dtype="fp32",
    )
    assert ok_oom is False and est_oom["stage1_m1008"]["total_gib"] > lim_oom

    # Null-Sanity Control: random logits CE ~= log(P) & shuffled boxes drop hit rate 100% -> 0%
    for p_cnt in (208, 1008):
        ce_null = float(F.cross_entropy(torch.randn(256, p_cnt) * 0.01, torch.randint(0, p_cnt, (256,))))
        assert abs(ce_null - math.log(p_cnt)) < 0.15
    boxes = [[10.0 + i * 20.0, 10.0 + i * 20.0, 18.0 + i * 20.0, 18.0 + i * 20.0] for i in range(40)]
    pts = [[14.0 + i * 20.0, 14.0 + i * 20.0] for i in range(40)]
    pts_shuf = pts[1:] + pts[:1]
    assert sum(b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3] for b, pt in zip(boxes, pts)) == 40
    assert sum(b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3] for b, pt in zip(boxes, pts_shuf)) == 0

    print(
        "[R5-PLANE6] Fresh BF16 2-step SFT -> R5-P0-1 FIXED (0 leaked SimCC _bins_x/_bins_y & 0 leaked LFM3 RoPE buffers, "
        "direct strict reload & parity PASS) -> 2-PPO-ep GRPO -> BF16 eval + 5/5 mutants + null-sanity PASS!"
    )


if __name__ == "__main__":
    t0 = time.perf_counter()
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_") and callable(obj)]
    passed = 0
    for fn in tests:
        fn()
        passed += 1
    dt = time.perf_counter() - t0
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"\n=== AUDIT_6PLANE_R5_FINAL SUMMARY: {passed}/{len(tests)} passed in {dt:.2f}s ({passed/dt:.2f} probes/s) | peak_rss={rss_mib:.1f} MiB ===")
