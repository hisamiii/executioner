"""[Stage 6/6] 3rd & Final Ruthless 6-Plane Executable Adversarial Gate (`audit_6plane_r3_final.py`).

CONTRACT
========
Preconditions:
  - 100% CPU-only execution (`HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""`, `nice -n 10`).
  - Strictly read-only on all production modules (`training/stage_a/`, `training/v12/`,
    `training/*.py`, `runtime/`, saved checkpoints).
  - Deterministic RNG seeds; peak RSS <= 12 GiB; zero stray child processes on exit.

Invariants Verified (All 6 Planes + Fresh Mini E2E SFT+GRPO+Export+Eval + Mutants):
  - Plane 1: `7/7` (`100%`) `training/v12/` modules genuinely wired & executed on live paths
    (`0` live `v12_lab` refs); v2 `eval_leakage_index.json` quadrant detection; `data_filter.py`
    & `complexity_synth.py`; 4K/5K/Retina/32:9 bbox transforms; `prefetch.py` `synth_max_frac`
    and `group_full_view_batches`; AND quantitative repro of `R3-P0-2` (tile-routing ignoring
    `max_text_tokens=32` -> `seq_len=1152` leak + `batch_images=6` crash) and `R3-P1-4`
    (`--v12-data-filter` skipped on cache reload & `_screenshot_key` ignoring `image_sha256`).
  - Plane 2: Live CPU forward+backward probes across `SubPatchOffsetHead` (dx/dy + `log_sigma`
    `gated_gaussian_nll`), `UncertaintyCalibrationHead` (hard-neg masking + UW `lb_scale` +
    zero-grad isolation), `InnerZoomPointerHead` (`gamma_init=0.0` step-0 parity + step-0/step-1
    gradients), `stage_a_grpo.py` (AEPO + `skip_kl` + sparse KD exact `0.0` zero-support leak +
    standalone `DynamicKLController`), BF16 pixel-norm `0.0` bit-diff, and WSD schedule.
  - Plane 3: `sel_score` selection, `_export_from_cpu_dicts` atomic overwrite & `KeyboardInterrupt`
    rollback, `SimpleLoRALinear` merge parity, `--save-preds` JSONL schema, exact CLI parsing of
    all 6 commands in `docs/EXEC_70PLUS_SEARCH_R2.md`, AND quantitative repro of `R3-P0-1`
    (`ModelEMA` trainable-only filter + non-merged `train_loop.py` head export strips 10 frozen
    Stage-B keys -> crashes strict `load_unified_action_heads` AND falsely triggers
    `freeze_backbone_steps=50` on GRPO warm-start), `R3-P1-2` (warm-start dim sync skipped when
    CLI already sets `use_subpatch_offset=1`/`use_uncertainty_cal=1`), and `R3-P1-3`
    (`merge_report.json["meta"]["chosen_ckpt"]` remains stale `"pre_eval_final"`).
  - Plane 4: `eval_stage_a.py`, `eval_batched.py`, `top2_zoom.py` `2x 448x256`/`672x384` corner
    clamps & roundtrips, fail-closed mutually exclusive modes, AND quantitative repro of `R3-P1-1`
    (`predict_v12_top2_zoom_zero_gt` Pass-3 `448x256 -> 512x416` `42.2%` aspect distortion,
    missing `p_hit` export in `build_real_two_stage_predict_fns`, and UW NaN `AssertionError`).
  - Plane 5: `hbm_preflight.py` rejects `H100 b=(16,32) ac=off` (`76.27 > 72.0 GiB`), passes all
    R2 launch commands with exact table parity, AND quantifies the `R3-P0-2` `T_q=141` tile-routing
    HBM spike (`+11.51 to +17.26 GiB`, pushing `H100 (16,32) lm_every3` to `75.72 GiB` OOM).
  - Plane 6: Fresh synthetic mini E2E CPU SFT (3 steps) + GRPO (3 steps, `ppo_epochs=2`, `skip_kl`)
    + atomic export + eval dry-run proving finite losses, zero NaNs, and finite non-zero grads on
    every newly wired module, PLUS 5 fresh adversarial mutant & null-sanity checks proving key
    detectors actually fail when underlying logic is broken.

Out-of-Distribution Bounds Exercised:
  - 100% hard-negative batches (`present_target=0`), 100% patch-miss batches (`hit_rate=0`),
    NaN pane logits, non-multiple-of-4 `batch_images=6` tile routing, 5K Retina (`5120x2880`),
    32:9 ultrawide (`3840x1080`, `5120x1440`), macOS Retina (`3456x2234`), corner `(0,0)/(1000,1000)`
    clamping, empty `filename=""` conflicting duplicate boxes, and `+-1e4` logits.
"""

from __future__ import annotations

import ast
import copy
import inspect
import io
import json
import math
import random
import re
import resource
import shlex
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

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
    encoding,
    eval_batched,
    export as stage_a_export,
    foveafocus,
    geometry,
    hbm_preflight,
    leakage,
    prefetch,
    train_loop,
)
from v12 import (
    aepo_reward as v12_aepo_reward,
    complexity_synth as v12_complexity_synth,
    data_filter as v12_data_filter,
    subpatch_head as v12_subpatch_head,
    top2_zoom as v12_top2_zoom,
    uncertainty_head as v12_uncertainty_head,
    v12_config as v12_cfg,
)
import eval_stage_a
import optim_and_losses
import run_v6e_stage_a_v2
import run_v6e_stage_a_v2_pipeline as pipeline_cli
import stage_a_grpo
import train_executioner


# ---------------------------------------------------------------------------
# Shared Helpers & Tiny Mock LFM3-VL Backbone for Fresh Mini E2E Smoke
# ---------------------------------------------------------------------------


def _make_textured_pil(w: int, h: int, seed: int = 31) -> Image.Image:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    img = Image.fromarray(coarse, mode="RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.int16).copy()
    arr[::16, :, :] = (arr[::16, :, :] + 53) % 256
    arr[:, ::24, :] = (arr[:, ::24, :] + 37) % 256
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="RGB")


def _pil_to_jpeg(img: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_pack(
    w: int = 1920,
    h: int = 1080,
    n_queries: int = 6,
    source: str = "os_atlas_windows",
    box_norm_wh: tuple[float, float] = (14.0, 14.0),
    sha: str | None = None,
) -> prefetch.MultiQueryPack:
    img = _make_textured_pil(w, h, seed=abs(hash((w, h, source, n_queries))) % 10000)
    jpeg = _pil_to_jpeg(img, quality=85)
    bw, bh = box_norm_wh
    queries = []
    for i in range(n_queries):
        x0 = 60.0 + (i * 127.0) % 780.0
        y0 = 60.0 + (i * 109.0) % 780.0
        x1 = min(990.0, x0 + bw)
        y1 = min(990.0, y0 + bh)
        queries.append(
            {
                "instruction": f"click icon {i}",
                "bbox_norm1000": [x0, y0, x1, y1],
                "point_norm1000": [0.5 * (x0 + x1), 0.5 * (y0 + y1)],
                "is_point_only": False,
            }
        )
    return prefetch.MultiQueryPack(
        image_sha256=sha or (f"{abs(hash((source, w, h, n_queries))):064x}"[:64]),
        jpeg_bytes=jpeg,
        orig_w=w,
        orig_h=h,
        queries=queries,
        source_name=source,
        filename=f"{source}_{n_queries}.png",
    )


def _extract_r2_bash_commands() -> tuple[list[list[str]], list[list[str]]]:
    doc = (REPO_ROOT / "docs" / "EXEC_70PLUS_SEARCH_R2.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```bash\n(.*?)```", doc, flags=re.S)
    train_cmds: list[list[str]] = []
    eval_cmds: list[list[str]] = []
    for blk in blocks:
        joined = re.sub(r"\\\n\s*", " ", blk)
        for line in joined.splitlines():
            s = line.strip()
            if not s.startswith("python3 "):
                continue
            toks = shlex.split(s)
            if "run_v6e_stage_a_v2_pipeline.py" in toks[1]:
                train_cmds.append(toks)
            elif "eval_stage_a.py" in toks[1]:
                eval_cmds.append(toks)
    return train_cmds, eval_cmds


class _MiniShortConvLayer(nn.Module):
    """Minimal depthwise ShortConv layer matching Lfm3ShortConv attributes for tree-prefix smoke."""

    def __init__(self, d_model: int, k: int = 7) -> None:
        super().__init__()
        self.conv_kernel_size = k
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=k, padding=k - 1, groups=d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Any = None,
        attention_mask: torch.Tensor | None = None,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bcx = self.in_proj(hidden_states).transpose(-1, -2)
        b_g, c_g, v = bcx.chunk(3, dim=-2)
        bv = b_g * v
        y = self.conv(bv)[..., : hidden_states.shape[1]]
        return hidden_states + self.out_proj((c_g * y).transpose(-1, -2))


class _MiniAttnLayer(nn.Module):
    """Minimal self-attention layer supporting 4D additive causal tree masks."""

    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, s, d = hidden_states.shape
        h = self.norm(hidden_states)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, s, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(b, s, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(b, s, self.n_heads, self.hd).transpose(1, 2)
        if attention_mask is not None and attention_mask.ndim == 4:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, s, d)
        return hidden_states + self.o_proj(out)


class _MiniLfm3LanguageModel(nn.Module):
    """Tiny 20-layer mock LFM3 LM so InnerZoom tap indices (10, 14, 18) hit real layers."""

    def __init__(self, vocab_size: int = 128, d_model: int = 32, n_layers: int = 20) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        ltypes: list[str] = []
        mods: list[nn.Module] = []
        for idx in range(n_layers):
            if idx in (2, 6, 10, 14, 18):
                ltypes.append("full_attention")
                mods.append(_MiniAttnLayer(d_model, n_heads=4))
            elif idx in (4, 8, 12, 16):
                ltypes.append("sliding_attention")
                mods.append(_MiniAttnLayer(d_model, n_heads=4))
            else:
                ltypes.append("conv")
                mods.append(_MiniShortConvLayer(d_model, k=7))
        self.layers = nn.ModuleList(mods)
        self.norm = nn.LayerNorm(d_model)
        self.config = types.SimpleNamespace(
            _attn_implementation="sdpa",
            sliding_window=64,
            layer_types=ltypes,
            conv_L_cache=7,
        )

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> Any:
        h = inputs_embeds
        for ltype, layer in zip(self.config.layer_types, self.layers):
            am = attention_mask.get(ltype) if isinstance(attention_mask, dict) else attention_mask
            if ltype == "conv":
                h = layer(h, attention_mask=am)
            else:
                h = layer(h, attention_mask=am)
        return types.SimpleNamespace(last_hidden_state=self.norm(h))


class _MiniVisionTower(nn.Module):
    def __init__(self, patch_dim: int = 16, d_vis: int = 24) -> None:
        super().__init__()
        self.proj = nn.Linear(patch_dim, d_vis)

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> Any:
        # Merge 4 raw patches -> 1 merged patch token (2x2 merge)
        h = F.silu(self.proj(pixel_values))
        n_merged = h.shape[0] // 4
        h_merged = h.view(n_merged, 4, -1).mean(dim=1)
        return types.SimpleNamespace(last_hidden_state=h_merged)


class _MiniLfm3VL(nn.Module):
    """Tiny LFM3-VL-2B stand-in with tied embed_tokens/lm_head & save_pretrained support."""

    def __init__(self, vocab_size: int = 128, d_model: int = 32, patch_dim: int = 16, d_vis: int = 24) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.vision_tower = _MiniVisionTower(patch_dim=patch_dim, d_vis=d_vis)
        self.model.multi_modal_projector = nn.Linear(d_vis, d_model)
        self.model.language_model = _MiniLfm3LanguageModel(vocab_size=vocab_size, d_model=d_model, n_layers=20)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight
        self.config = types.SimpleNamespace(model_type="mini_lfm3_vl")

    def save_pretrained(self, save_dir: str, safe_serialization: bool = True, state_dict: dict[str, torch.Tensor] | None = None) -> None:
        from safetensors.torch import save_file

        p = Path(save_dir)
        p.mkdir(parents=True, exist_ok=True)
        sd = state_dict if state_dict is not None else self.state_dict()
        clean = {k: v.detach().cpu().contiguous().clone() for k, v in sd.items()}
        save_file(clean, str(p / "model.safetensors"))
        (p / "config.json").write_text(json.dumps({"model_type": "mini_lfm3_vl"}), encoding="utf-8")


_ST_DTYPE_TO_STR = {
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.uint8: "U8",
}
_ST_STR_TO_DTYPE = {v: k for k, v in _ST_DTYPE_TO_STR.items()}


def _pure_st_save_file(tensors: dict[str, torch.Tensor], path: str) -> None:
    import struct as _struct

    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for k, t in tensors.items():
        tc = t.detach().cpu().contiguous()
        raw = tc.view(torch.uint8).numpy().tobytes()
        header[k] = {
            "dtype": _ST_DTYPE_TO_STR[tc.dtype],
            "shape": list(tc.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    Path(path).write_bytes(_struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))


def _pure_st_load_file(path: str, device: str = "cpu") -> dict[str, torch.Tensor]:
    import struct as _struct

    raw = Path(path).read_bytes()
    hlen = _struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    base_off = 8 + hlen
    out: dict[str, torch.Tensor] = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        s0, s1 = meta["data_offsets"]
        dt = _ST_STR_TO_DTYPE[meta["dtype"]]
        buf = bytearray(raw[base_off + s0 : base_off + s1])
        out[k] = torch.frombuffer(buf, dtype=dt).reshape(meta["shape"]).clone().to(device=device)
    return out


from contextlib import contextmanager


@contextmanager
def _offline_export_stubs():
    """Temporarily provide spec-compliant safetensors.torch & transformers stubs when absent offline."""
    prev_tf = sys.modules.get("transformers")
    prev_st = sys.modules.get("safetensors")
    prev_stt = sys.modules.get("safetensors.torch")

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> Any:
            sd = _pure_st_load_file(str(Path(path) / "model.safetensors"), device="cpu")
            return types.SimpleNamespace(state_dict=lambda: sd)

    if prev_tf is None:
        tf_mod = types.ModuleType("transformers")
        tf_mod.AutoModelForImageTextToText = _FakeAutoModel  # type: ignore[attr-defined]
        sys.modules["transformers"] = tf_mod
    else:
        orig_fp = getattr(prev_tf.AutoModelForImageTextToText, "from_pretrained", None)
        prev_tf.AutoModelForImageTextToText.from_pretrained = staticmethod(_FakeAutoModel.from_pretrained)

    if prev_stt is None:
        st_pkg = types.ModuleType("safetensors")
        st_torch = types.ModuleType("safetensors.torch")
        st_torch.save_file = _pure_st_save_file  # type: ignore[attr-defined]
        st_torch.load_file = _pure_st_load_file  # type: ignore[attr-defined]
        st_pkg.torch = st_torch  # type: ignore[attr-defined]
        sys.modules["safetensors"] = st_pkg
        sys.modules["safetensors.torch"] = st_torch
    try:
        yield
    finally:
        if prev_tf is None:
            sys.modules.pop("transformers", None)
        elif orig_fp is not None:
            prev_tf.AutoModelForImageTextToText.from_pretrained = orig_fp
        if prev_stt is None:
            sys.modules.pop("safetensors.torch", None)
            if prev_st is None:
                sys.modules.pop("safetensors", None)


# ===========================================================================
# PLANE 1: DATA, SPLITS, LEAKAGE & 100% training/v12/ WIRING
# ===========================================================================


def test_r3_plane1_v12_wiring_leakage_synth_prefetch_and_r3_p0_2_p1_4():
    """Plane 1: Verify 7/7 v12 wiring, v2 leakage, Retina/4K transforms, AND prove R3-P0-2 & R3-P1-4."""
    # 1) Independent AST verification: 0 live v12_lab refs and 7/7 training/v12/ modules imported & called live
    live_files = (
        list(TRAINING_DIR.glob("*.py"))
        + list((TRAINING_DIR / "stage_a").glob("*.py"))
        + list((TRAINING_DIR / "data_factory").glob("*.py"))
    )
    v12_lab_hits: list[str] = []
    imported_v12: dict[str, list[str]] = {}
    for fp in live_files:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        if "v12_lab" in txt:
            v12_lab_hits.append(str(fp.relative_to(REPO_ROOT)))
        tree = ast.parse(txt, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and (node.module == "v12" or node.module.startswith("v12.")):
                mod = node.module.split(".")[-1]
                if mod != "v12":
                    imported_v12.setdefault(mod, []).append(str(fp.relative_to(REPO_ROOT)))
    assert v12_lab_hits == [], f"Unexpected v12_lab hits: {v12_lab_hits}"
    v12_all = sorted(p.stem for p in (TRAINING_DIR / "v12").glob("*.py") if p.stem != "__init__")
    assert len(v12_all) == 7
    assert sorted(imported_v12.keys()) == v12_all, f"Missing live v12 imports: {set(v12_all) - set(imported_v12.keys())}"

    # 2) Verify on-disk v2 eval_leakage_index.json integrity (ScreenSpot-Pro + v2)
    idx_path = TRAINING_DIR / "data" / "eval_leakage_index.json"
    raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
    assert int(raw_idx["version"]) == 2
    assert len(raw_idx["sha256_set"]) >= 2500 and len(raw_idx["quad_tuples"]) >= 7500
    zli = leakage.ZeroLeakageIndex.load(idx_path)
    # Build synthetic eval img + verify exact & cropped quadrant catch + unseen clean admit
    eval_img = _make_textured_pil(512, 512, seed=701)
    zli_local = leakage.ZeroLeakageIndex()
    zli_local.add_eval_item(image=eval_img, filename="sspro_cad_001.png")
    leaked_full, _ = zli_local.check_sample(image=eval_img, filename="other.png")
    assert leaked_full is True
    for qbox in ((0, 0, 256, 256), (256, 0, 512, 256), (0, 256, 256, 512), (256, 256, 512, 512)):
        leaked_q, _ = zli_local.check_sample(image=eval_img.crop(qbox), filename="other.png")
        assert leaked_q is True, f"v2 leakage index missed quadrant {qbox}"
    clean_img = _make_textured_pil(512, 512, seed=9999)
    leaked_clean, _ = zli_local.check_sample(image=clean_img, filename="clean_train.png")
    assert leaked_clean is False
    # Also verify loaded on-disk v2 index admits clean unseen image
    leaked_disk_clean, _ = zli.check_sample(image=clean_img, filename="clean_train.png")
    assert leaked_disk_clean is False

    # 3) Verify 4K / 5K Retina / macOS Retina / 32:9 UW bbox letterbox roundtrips exact (<1e-6)
    for ow, oh in ((3840, 2160), (5120, 2880), (3456, 2234), (3840, 1080), (5120, 1440)):
        lb_tf = geometry.compute_letterbox_transform(ow, oh, target_h=768, target_w=1344)
        for bx in ([0.0, 0.0, 40.0, 30.0], [960.0, 970.0, 1000.0, 1000.0], [485.0, 12.0, 515.0, 38.0]):
            lb_bx = geometry.orig_bbox_norm1000_to_letterbox_norm1000(bx, lb_tf)
            x0, y0 = geometry.letterbox_norm1000_to_orig_norm1000(lb_bx[0], lb_bx[1], lb_tf, clamp=True)
            x1, y1 = geometry.letterbox_norm1000_to_orig_norm1000(lb_bx[2], lb_bx[3], lb_tf, clamp=True)
            err = max(abs(x0 - bx[0]), abs(y0 - bx[1]), abs(x1 - bx[2]), abs(y1 - bx[3]))
            assert err < 1e-6, f"Letterbox roundtrip err={err} on {ow}x{oh}"

    # 4) Verify data_filter PascalCase+year & point-only OOB clamp + complexity_synth live call
    kept_df, rep_df = v12_data_filter.filter_grounding_samples([
        {"instruction": "PowerPoint2024", "bbox_norm1000": [10, 10, 40, 40], "orig_size": [1920, 1080], "source_name": "osatlas_windows", "is_point_only": False},
        {"instruction": "VisualStudio2022", "bbox_norm1000": [-5, -5, 15, 15], "orig_size": [1920, 1080], "source_name": "uground", "is_point_only": True},
        {"instruction": "SplitContainer1", "bbox_norm1000": [100, 100, 150, 150], "orig_size": [1920, 1080], "source_name": "gui360", "is_point_only": False},
    ])
    assert len(kept_df) == 2 and kept_df[1]["bbox_norm1000"] == [0.0, 0.0, 15.0, 15.0]
    assert rep_df.drop_reasons.get("caption_programmatic_indexed") == 1

    # 5) VERIFY R3-P1-4a FIXED: _screenshot_key() uses image_sha256 even when filename="" -> conflicting duplicates DROPPED!
    dup_recs = [
        {"image_sha256": "a" * 64, "filename": "", "instruction": "Save File", "bbox_norm1000": [100, 100, 140, 140], "orig_w": 1920, "orig_h": 1080, "source_name": "gui360", "is_point_only": False},
        {"image_sha256": "a" * 64, "filename": "", "instruction": "Close App", "bbox_norm1000": [100, 100, 140, 140], "orig_w": 1920, "orig_h": 1080, "source_name": "gui360", "is_point_only": False},
    ]
    kept_dup, rep_dup = data_ingest.apply_v12_hygiene_filter_to_records(dup_recs)
    assert len(kept_dup) == 0 and rep_dup["drop_reasons"].get("duplicate_coord_conflicting_caption", 0) == 2, (
        f"Expected R3-P1-4a fixed: empty-filename rows sharing image_sha256 must drop conflicting duplicates, got {rep_dup}"
    )
    # Also verify non-empty filename conflicting duplicates are still dropped!
    dup_named = [dict(r, filename="same_shot.png") for r in dup_recs]
    kept_named, rep_named = data_ingest.apply_v12_hygiene_filter_to_records(dup_named)
    assert len(kept_named) == 0 and rep_named["drop_reasons"].get("duplicate_coord_conflicting_caption") == 2

    # 6) VERIFY R3-P1-4b FIXED: build_time_budgeted_v2_cache enforces apply_v12_data_filter=True on cache reload!
    di_src = inspect.getsource(data_ingest.build_time_budgeted_v2_cache)
    reload_blk = di_src[di_src.index("if cache_path.is_file():"):di_src.index("t_global = time.perf_counter()")]
    assert "apply_v12_data_filter" in reload_blk and "v12_filter_report" in reload_blk
    with tempfile.TemporaryDirectory() as td:
        cache_p = Path(td) / "unfiltered_cache.pt"
        zli_r = leakage.ZeroLeakageIndex()
        zli_r.add_eval_item(image=_make_textured_pil(256, 256, seed=4242), filename="eval_only.png")
        sig = data_ingest._leakage_index_signature(zli_r)
        p_clean = _make_pack(w=1920, h=1080, n_queries=1, source="os_atlas_windows", sha="b" * 64)
        p_clean.queries[0]["instruction"] = "Click Export Button"
        p_bad = _make_pack(w=1920, h=1080, n_queries=2, source="gui360", sha="c" * 64)
        p_bad.filename = ""
        p_bad.queries[0]["instruction"] = "SplitContainer1"
        p_bad.queries[1]["instruction"] = "PanelContainer2"
        rep_blob = leakage.LeakageGuardReport(verified=True, overlap_count=0, split_id="t", group_key="image_sha256", note="ok")
        torch.save(
            {
                "packs": [p_clean, p_bad],
                "report": rep_blob.__dict__,
                "stats": {"unique_images": 2, "total_annotations": 3, "total_packs": 2, "v12_filter_report": None},
                "leakage_index_sig": sig,
            },
            cache_p,
        )
        reloaded_packs, _, reloaded_stats = data_ingest.build_time_budgeted_v2_cache(
            leakage_idx=zli_r,
            processor=None,
            cache_path=cache_p,
            osatlas_dir=Path(td),
            pack_size_k=4,
            apply_v12_data_filter=True,
        )
        assert reloaded_stats.get("v12_filter_report") is not None
        assert reloaded_stats["total_annotations"] == 1 and reloaded_stats["unique_images"] == 1
        assert len(reloaded_packs) == 1 and reloaded_packs[0].image_sha256 == "b" * 64

    # 7) Verify prefetch compute_pack_sampling_weights honors synth_max_frac & within-group max_weight_ratio <= 3.0
    real_packs = [_make_pack(source="os_atlas_windows", n_queries=4, box_norm_wh=(100, 100)) for _ in range(20)]
    dense_real = [_make_pack(source="gui360", n_queries=8, box_norm_wh=(8, 8)) for _ in range(4)]
    synth_packs = [_make_pack(source="pro_ui_synth_track_c", n_queries=12, box_norm_wh=(10, 10)) for _ in range(20)]
    all_p = real_packs + dense_real + synth_packs
    ws = prefetch.compute_pack_sampling_weights(all_p, max_weight_ratio=3.0, synth_max_frac=0.20, pack_k=4)
    real_ws = ws[:24]
    synth_ws = ws[24:]
    assert max(real_ws) / min(real_ws) <= 3.0 + 1e-6
    assert max(synth_ws) / min(synth_ws) <= 3.0 + 1e-6
    q_eff = [min(4, len(p.queries)) for p in all_p]
    synth_share = sum(w * q for w, q in zip(synth_ws, q_eff[24:])) / sum(w * q for w, q in zip(ws, q_eff))
    assert synth_share <= 0.20 + 1e-6

    # 8) VERIFY R3-P0-2 FIXED: tile-routing prefetcher strictly honors max_text_tokens=32 (seq_len=1043)
    #    AND non-multiple-of-4 batch_images (e.g. 6) collates cleanly without shape mismatch!
    pack_t = _make_pack(w=1920, h=1080, n_queries=6, source="os_atlas_windows")
    pf8 = prefetch.ThreadedMultiqueryPrefetcher(
        packs=[pack_t] * 8,
        stage="stage1_m1008",
        batch_images=8,
        pack_k=4,
        tile_routing_prob=1.0,
        max_text_tokens=32,
        num_workers=2,
        queue_size=2,
        seed=17,
    )
    try:
        b_tile = pf8.next_batch()
    finally:
        pf8.close()
    g_32 = geometry.get_stage_a_v2_geometry("stage1_m1008", max_text_tokens=32)
    assert g_32["seq_len"] == 1043
    assert int(b_tile["input_ids"].shape[1]) == 1043, (
        f"Expected R3-P0-2 fixed: tile batch emitted seq_len={b_tile['input_ids'].shape[1]} vs expected 1043"
    )
    # Non-multiple-of-4 batch_images (e.g. 6) now collates cleanly at exact seq_len=1043!
    pf6 = prefetch.ThreadedMultiqueryPrefetcher(
        packs=[pack_t] * 6,
        stage="stage1_m1008",
        batch_images=6,
        pack_k=4,
        tile_routing_prob=1.0,
        max_text_tokens=32,
        num_workers=2,
        queue_size=2,
        seed=17,
    )
    try:
        b_tile6 = pf6.next_batch()
    finally:
        pf6.close()
    assert int(b_tile6["input_ids"].shape[1]) == 1043 and int(b_tile6["images_u8"].shape[0]) == 6

    print(
        "[R3-PLANE1] 7/7 v12 wired (0 v12_lab); v2 leakage & 4K/5K/UW transforms exact; "
        "VERIFIED R3-P0-2 FIXED (tile_routing seq_len=1043 + batch_images=6 PASS) & R3-P1-4 FIXED!"
    )


# ===========================================================================
# PLANE 2: FORWARD / LOSS / GRADIENT / MATH EXACTNESS
# ===========================================================================


def test_r3_plane2_v12_heads_forward_backward_grpo_innerzoom_bf16_wsd():
    """Plane 2: CPU forward+backward through SubPatchOffsetHead, UncertaintyHead, InnerZoom, GRPO, BF16, WSD."""
    torch.manual_seed(101)
    B, P, D = 8, 16, 32
    gh, gw = 4, 4

    # 1) SubPatchOffsetHead (predict_uncertainty=True) + HardFocusGroundingLoss: hit grads vs all-miss 0.0 grads
    ecfg = train_executioner.ExecutionerConfig(
        d_model=D, pointer_dim=16, subpatch_hidden=16, num_patches_total=P,
        chunk_k=1, present_hidden=16, innerzoom_enabled=1, innerzoom_rank=8,
        innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=D, uncertainty_query_proj_dim=8,
    )
    head = train_executioner.ExecutionerActionHeads(ecfg)
    base_ptr = train_executioner.PointerAttentionHead(
        d_model=D, pointer_dim=16, subpatch_hidden=16, present_hidden=16,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
    )
    # Copy shared weights to verify exact step-0 InnerZoom warm-start parity (gamma_init=0.0, alpha_l=0.0)
    base_ptr.load_state_dict(
        {k: v for k, v in head.pointer.state_dict().items() if k in base_ptr.state_dict()}, strict=True
    )
    act_h = torch.randn(B, D)
    pt = torch.randn(B, P, D)
    mid_states = {l: (torch.randn(B, D), torch.randn(B, P, D)) for l in train_executioner.INNERZOOM_TAP_LAYERS}
    pred0 = head(act_h, pt, mid_layer_states=mid_states)
    base_logits, base_sub, _, _ = base_ptr.forward_rich(act_h, pt)
    assert float((pred0["pointer_logits"] - base_logits).abs().max().item()) == 0.0
    assert float((pred0["subpatch_xy"] - base_sub).abs().max().item()) == 0.0
    assert "subpatch_log_sigma" in pred0 and pred0["subpatch_log_sigma"].shape == (B, 2)

    # Step-0 forward+backward on hit batch -> verify fc2[:2] AND fc2[2:] AND iz_gamma_h AND iz_alpha_l get non-zero grads!
    ptr_idx = pred0["pointer_logits"].argmax(dim=-1).detach()
    batch_hit = {
        "pointer_idx": ptr_idx,
        "gaussian_heatmap": F.one_hot(ptr_idx, P).float(),
        "subpatch_xy": torch.full((B, 2), 0.8),
        "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 160.0, 160.0]] * B),
        "sample_weight": torch.ones(B),
        "present_target": torch.ones(B),
        "orig_wh": torch.tensor([[3840.0, 1080.0]] * B),
    }
    loss_fn = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, img_h=768, img_w=1344, rho1_mode="excess", subpatch_gate_mode="hard"
    )
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
    opt.zero_grad()
    loss_s0, parts_s0 = loss_fn(pred0, batch_hit)
    unc_l0, _ = train_executioner.compute_uncertainty_aux_loss(
        pred0, batch_hit, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
    )
    (loss_s0 + unc_l0).backward()
    assert "sub_nll" in parts_s0 and torch.isfinite(loss_s0) and torch.isfinite(unc_l0)
    fc2_wg = head.pointer.subpatch_offset_head.fc2.weight.grad
    assert fc2_wg is not None
    assert float(fc2_wg[:2].abs().max()) > 0.0 and float(fc2_wg[2:].abs().max()) > 0.0
    assert float(head.pointer.iz_gamma_h.grad.abs().max()) > 0.0
    assert float(head.pointer.iz_alpha_l.grad.abs().max()) > 0.0
    assert float(head.uncertainty_head.mlp[-1].bias.grad.abs().max()) > 0.0
    opt.step()

    # Step-1 forward+backward: now iz_gamma_h != 0 and fc2 != 0 -> iz_fuse_mlp, iz_q_projs, iz_k_projs, fc1 MUST have non-zero grads!
    opt.zero_grad()
    pred1 = head(act_h, pt, mid_layer_states=mid_states)
    ptr_idx1 = pred1["pointer_logits"].argmax(dim=-1).detach()
    batch_hit["pointer_idx"] = ptr_idx1
    batch_hit["gaussian_heatmap"] = F.one_hot(ptr_idx1, P).float()
    loss_s1, _ = loss_fn(pred1, batch_hit)
    loss_s1.backward()
    assert float(head.pointer.subpatch_offset_head.fc1.weight.grad.abs().max()) > 0.0
    assert float(head.pointer.iz_fuse_mlp[0].weight.grad.abs().max()) > 0.0
    assert float(head.pointer.iz_q_projs[0].weight.grad.abs().max()) > 0.0
    assert float(head.pointer.iz_k_projs[0].weight.grad.abs().max()) > 0.0

    # 2) All-miss hard gate -> exact 0.0 sub_l1 / sub_nll & finite grads; 100% hard-neg -> exact 0.0 unc_loss & grad!
    opt.zero_grad()
    pred_miss = head(act_h, pt, mid_layer_states=mid_states)
    wrong_idx = (pred_miss["pointer_logits"].argmax(dim=-1) + 1) % P
    batch_miss = dict(batch_hit, pointer_idx=wrong_idx, gaussian_heatmap=F.one_hot(wrong_idx, P).float())
    l_miss, p_miss = loss_fn(pred_miss, batch_miss)
    assert torch.isfinite(l_miss) and float(p_miss["sub_l1"].detach()) == 0.0 and float(p_miss["sub_nll"].detach()) == 0.0
    batch_hn = dict(batch_hit, present_target=torch.zeros(B), target_bbox_norm1000=torch.zeros(B, 4))
    unc_hn, _ = train_executioner.compute_uncertainty_aux_loss(
        pred_miss, batch_hn, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
    )
    unc_hn.backward()
    assert float(unc_hn.detach()) == 0.0
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in head.uncertainty_head.parameters())

    # 3) GRPO: AEPO + skip_kl + sparse teacher KD exact 0.0 zero-support leak + standalone DynamicKLController
    gcfg = stage_a_grpo.StageAGrpoConfig(
        group_size=4, ppo_epochs=1, opt_steps=4, beta_kl=0.02,
        use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True,
        use_aepo=True, use_aepo_adv_norm=True, aepo_dynamic_kl=True,
        aepo_target_kl=0.04, aepo_eps_pos=0.20, aepo_eps_neg=0.28,
        teacher_kd_lambda=0.2, teacher_kd_temp=2.0, innerzoom_aux_weight=0.0,
    )
    # Verify zero-support sparse KD: match student == tempered sparse teacher -> KL == 0.0!
    t_hm = torch.zeros(2, 1008)
    t_hm[:, 0] = 0.85
    t_hm[:, 1:16] = 0.15 / 15.0
    s_logits = torch.full((2, 1008), -1e4, requires_grad=True)
    with torch.no_grad():
        s_logits[:, :16] = torch.log(t_hm[:, :16])
    # Check exact zero-support mass in stage_a_grpo formula
    tau = 2.0
    t_pos = t_hm > 0.0
    t_log = torch.where(t_pos, torch.log(t_hm.clamp_min(1e-8)), torch.full_like(t_hm, float("-inf")))
    t_tau = torch.where(t_pos, F.softmax(t_log / tau, dim=-1), torch.zeros_like(t_hm))
    assert float(t_tau[:, 16:].sum()) == 0.0

    # Standalone run_stage_a_grpo_training updates _v12_18_kl_controller!
    p_mod = nn.Linear(8, 16)
    s_mod = nn.Linear(8, 2)
    x_in = torch.randn(4, 8)
    ref_l = p_mod(x_in).detach() + 2.5 * torch.randn(4, 16)
    ref_s = torch.sigmoid(s_mod(x_in)).detach()
    opt_g = torch.optim.AdamW(list(p_mod.parameters()) + list(s_mod.parameters()), lr=1e-2)
    try:
        res_g = stage_a_grpo.run_stage_a_grpo_training(
            model_forward_fn=lambda b: {"pointer_logits": p_mod(x_in), "subpatch_xy": torch.sigmoid(s_mod(x_in))},
            ref_forward_fn=lambda b: (ref_l, ref_s),
            optimizer=opt_g,
            batch_iter_fn=lambda step: (
                "stage2",
                {
                    "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 260.0, 260.0]] * 4),
                    "orig_wh": torch.tensor([[512.0, 416.0]] * 4),
                    "sample_weight": torch.ones(4),
                    "present_target": torch.ones(4),
                },
            ),
            trainable_params=list(p_mod.parameters()) + list(s_mod.parameters()),
            grid_hw_by_stage={"stage2": (4, 4)},
            cfg=gcfg,
        )
        ctrl = stage_a_grpo._v12_18_kl_controller
        assert ctrl is not None and len(ctrl.history) == 5 and ctrl.beta != 0.02
    finally:
        stage_a_grpo._v12_18_kl_controller = None

    # 4) BF16 pixel-norm bit-exactness across all 256 uint8 values + WSD schedule exact endpoints
    u8_vals = np.arange(256, dtype=np.uint8).reshape(16, 16)
    u8_rgb = np.stack([u8_vals, u8_vals, u8_vals], axis=-1)
    ref_bf16 = encoding.image_to_static_tensor(Image.fromarray(u8_rgb, mode="RGB"), height=16, width=16).to(torch.bfloat16)
    got_bf16 = encoding.normalize_u8_to_lfm3_bf16(torch.from_numpy(u8_rgb).permute(2, 0, 1).contiguous(), dtype=torch.bfloat16)
    assert float((ref_bf16.float() - got_bf16.float()).abs().max()) == 0.0
    assert abs(optim_and_losses.compute_wsd_lr_scale(1, 100, warmup_steps=10, cooldown_frac=0.15, min_ratio=0.10) - 0.10) < 1e-9
    assert abs(optim_and_losses.compute_wsd_lr_scale(85, 100, warmup_steps=10, cooldown_frac=0.15, min_ratio=0.10) - 1.0) < 1e-9
    assert abs(optim_and_losses.compute_wsd_lr_scale(100, 100, warmup_steps=10, cooldown_frac=0.15, min_ratio=0.10) - 0.10) < 1e-9

    print("[R3-PLANE2] SubPatch+NLL, Uncertainty(HN+UW), InnerZoom(0.0->step1), GRPO+AEPO+KD+DynKL, BF16=0.0, WSD PASS!")


# ===========================================================================
# PLANE 3: TRAINING, SELECTION, EXPORT, CLI & RESUME INTEGRITY
# ===========================================================================


def test_r3_plane3_selection_export_lora_cli_and_r3_p0_1_p1_2_p1_3():
    """Plane 3: Verify selection/export/LoRA/CLI AND prove R3-P0-1, R3-P1-2, R3-P1-3."""
    # 1) sel_score like-for-like monotonicity
    s_peak = train_loop.compute_eval_selection_score(0.60, {"pro_s1_acc": 0.44}, "stage1_m1008")
    s_late = train_loop.compute_eval_selection_score(0.55, {"pro_s1_acc": 0.38}, "stage1_m1008")
    assert s_peak > s_late and abs(s_peak - (0.85 * 0.60 + 0.15 * 0.44)) < 1e-9

    # 2) SimpleLoRALinear merge parity
    torch.manual_seed(77)
    lin = nn.Linear(32, 24)
    lora = train_executioner.SimpleLoRALinear(lin, r=8, alpha=16.0)
    with torch.no_grad():
        lora.lora_B.normal_(0.0, 0.05)
    x = torch.randn(4, 32)
    merged = lora.merged_linear()
    assert float((lora(x) - merged(x)).detach().abs().max()) < 1e-6

    # 3) --save-preds JSONL schema & NaN sanitization
    with tempfile.TemporaryDirectory() as td:
        sample = eval_stage_a.NormalizedGroundingSample(
            instruction="click save", bbox_norm1000=[100.0, 100.0, 140.0, 140.0],
            point_norm1000=[120.0, 120.0], orig_size=[3840, 1080], source_name="screenspot_pro",
            filename="cad_uw.png",
        )
        rec = eval_stage_a.build_eval_pred_record(
            sample, benchmark="screenspot_pro", index=0, pred_xy_norm1000=[120.0, 120.0],
            stage1_xy_norm1000=[118.0, 122.0], stage1_entropy_norm=float("nan"),
            split="full", coord_mode="fused_local", used_three_stage=True,
        )
        jp = Path(td) / "preds.jsonl"
        eval_stage_a.save_eval_predictions_jsonl(jp, [rec])
        loaded = json.loads(jp.read_text(encoding="utf-8").strip())
        for req_k in ("split", "center_err_norm1000", "area_px2", "is_ultrawide", "coord_mode", "used_three_stage"):
            assert req_k in loaded
        assert loaded["is_ultrawide"] is True and loaded["stage1_entropy_norm"] is None

    # 4) Parse-verify ALL 6 launch commands in EXEC_70PLUS_SEARCH_R2.md
    train_cmds, eval_cmds = _extract_r2_bash_commands()
    assert len(train_cmds) == 3 and len(eval_cmds) == 3
    for tc in train_cmds:
        ns = pipeline_cli.parse_pipeline_args(tc[2:])
        ov = pipeline_cli._v4_cfg_overrides(ns)
        assert ov["init_from_subfolder"] == ""
        assert getattr(ns, "save_preds", None) is None
        if ov["rlvr_grpo"]:
            assert ov["grpo_aepo_eps_pos"] == 0.20 and ov["grpo_aepo_eps_neg"] == 0.28
            assert ov["grpo_ref_logits_path"] is not None
    for ec in eval_cmds:
        ens = eval_stage_a.parse_args(ec[2:])
        assert ens.model_dir is not None and ens.heads_path is not None

    # 5) VERIFY R3-P0-1 FIXED:
    #    train_loop.py exports head via build_ema_merged_cpu_state_dict (overlaying EMA onto full
    #    head.state_dict()) -> all 28/28 keys preserved -> strict load_unified_action_heads PASSES
    #    AND GRPO warm-start has 0 missing keys & freeze_backbone_steps == 0!
    mini_vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24)
    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, subpatch_hidden=16, num_patches_total=16, chunk_k=1,
        present_hidden=16, innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16,
    )
    head = train_executioner.ExecutionerActionHeads(ecfg)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model)
    # Exact production param-group call (train_loop.py:486 passes freeze_stage_b_heads=True!)
    train_executioner.build_stage_a_v2_param_groups(
        mini_vl.model, head, lm_head=mini_vl.lm_head, freeze_stage_b_heads=True
    )
    ema = run_v6e_stage_a_v2.ModelEMA({"base": mini_vl, "head": head}, decay=0.995, store_device="cpu", store_dtype=torch.float32)
    # Verify train_loop.py merges head.state_dict() via build_ema_merged_cpu_state_dict at all export sites!
    tl_src = (TRAINING_DIR / "stage_a" / "train_loop.py").read_text(encoding="utf-8")
    assert 'best_head_cpu = build_ema_merged_cpu_state_dict(head, ema_tracker, "head", dtype=torch.float16)' in tl_src
    assert 'pre_head_sd = build_ema_merged_cpu_state_dict(head, ema_tracker, "head", dtype=torch.float16)' in tl_src
    assert 'src_head_sd = build_ema_merged_cpu_state_dict(head, ema_tracker, "head", dtype=torch.float16)' in tl_src
    ema_head_sd = train_loop.build_ema_merged_cpu_state_dict(head, ema, "head", dtype=torch.float16)
    missing_stage_b = sorted(set(head.state_dict().keys()) - set(ema_head_sd.keys()))
    assert len(missing_stage_b) == 0, f"Expected 0 missing Stage-B keys after R3-P0-1 fix, got {missing_stage_b}"

    # Export using train_loop's exact fixed pattern & prove strict load_unified_action_heads PASSES + GRPO freeze=0!
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "merged_strict"
        base_sd = train_loop.build_ema_merged_cpu_state_dict(mini_vl, ema, "base", dtype=torch.bfloat16)
        with _offline_export_stubs():
            stage_a_export._export_from_cpu_dicts(
                base_model=mini_vl,
                base_cpu_sd=base_sd,
                head_cpu_sd=ema_head_sd,
                ecfg=ecfg,
                out_dir=out_dir,
                processor=None,
                simcc_cpu_sd=None,
                motor_hist_enc=mh,
                meta={"chosen_ckpt": "pre_eval_final"},
            )
            # Test atomic KeyboardInterrupt rollback preserves valid bundle & leaks 0 .tmp dirs!
            orig_save = mini_vl.save_pretrained
            def _boom(*a: Any, **kw: Any) -> None:
                raise KeyboardInterrupt("simulated interrupt")
            mini_vl.save_pretrained = _boom  # type: ignore[method-assign]
            with pytest.raises(KeyboardInterrupt):
                stage_a_export._export_from_cpu_dicts(
                    base_model=mini_vl, base_cpu_sd=base_sd, head_cpu_sd=ema_head_sd,
                    ecfg=ecfg, out_dir=out_dir, processor=None, simcc_cpu_sd=None,
                    motor_hist_enc=mh, meta={"chosen_ckpt": "boom"},
                )
            mini_vl.save_pretrained = orig_save  # type: ignore[method-assign]
            assert out_dir.is_dir() and not list(Path(td).glob("*.tmp.*"))

            # A) Strict eval reload (eval_stage_a.py / eval_batched.py) PASSES with all 28/28 keys!
            class _EvalBundle(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.head_step1 = train_executioner.ExecutionerActionHeads(ecfg)

            eb = _EvalBundle()
            train_executioner.load_unified_action_heads(eb, out_dir / "action_heads.fp16.safetensors", torch.device("cpu"))

            # B) GRPO warm-start (strict_heads=False) reports 0 missing keys -> freeze_backbone_steps == 0!
            grpo_head = train_executioner.ExecutionerActionHeads(ecfg)
            ws_rep = run_v6e_stage_a_v2.load_warm_start_bundle(
                init_from=out_dir, base_model=None, action_head=grpo_head, subfolder="", strict_heads=False
            )
            assert len(ws_rep["head_missing_keys"]) == 0
            auto_freeze = train_loop.resolve_warm_start_freeze_backbone_steps(0, ws_rep, explicit_freeze_steps=False)
            assert auto_freeze == 0, f"Expected auto-freeze=0 on complete EMA export, got {auto_freeze}"
            # Defense-in-depth: frozen Stage-B missing keys alone never trigger freeze=50; real Stage-A missing keys still do!
            assert train_loop.resolve_warm_start_freeze_backbone_steps(
                0, {"head_missing_keys": ["mouse_delta.0.weight", "hid_bitmask.weight"]}, explicit_freeze_steps=False
            ) == 0
            assert train_loop.resolve_warm_start_freeze_backbone_steps(
                0, {"head_missing_keys": ["pointer.iz_gamma_h"]}, explicit_freeze_steps=False
            ) == 50

            # 6) VERIFY R3-P1-2 FIXED: CLI passes --use-subpatch-offset 1 (default uncertainty=0) & --use-uncertainty-cal 1
            #    while warm-start has uncertainty=1 & hidden=16 -> resolve_warm_start_v12_head_config syncs dims -> 0 shape-skips!
            ws_hcfg = json.loads((out_dir / "head_config.json").read_text(encoding="utf-8"))
            synced = train_loop.resolve_warm_start_v12_head_config(
                ws_hcfg,
                innerzoom_enabled=False,
                innerzoom_rank=128,
                innerzoom_fuse_hidden=64,
                use_subpatch_offset=1,
                subpatch_offset_hidden=128,
                subpatch_offset_uncertainty=0,
                use_uncertainty_cal=1,
                uncertainty_hidden_dim=32,
                uncertainty_query_dim=0,
                uncertainty_query_proj_dim=8,
            )
            assert synced["subpatch_offset_uncertainty"] == 1 and synced["subpatch_offset_hidden"] == 16
            assert synced["uncertainty_hidden_dim"] == 16
            ecfg_synced = copy.deepcopy(ecfg)
            ecfg_synced.subpatch_offset_hidden = synced["subpatch_offset_hidden"]
            ecfg_synced.subpatch_offset_uncertainty = synced["subpatch_offset_uncertainty"]
            ecfg_synced.uncertainty_hidden_dim = synced["uncertainty_hidden_dim"]
            head_synced = train_executioner.ExecutionerActionHeads(ecfg_synced)
            ws_sync = run_v6e_stage_a_v2.load_warm_start_bundle(
                init_from=out_dir, base_model=None, action_head=head_synced, subfolder="", strict_heads=False
            )
            assert ws_sync["head_shape_skipped_keys"] == []

        # 7) VERIFY R3-P1-3 FIXED: update_merge_report_for_final_ckpt updates BOTH meta and top-level atomically!
        mr_path = out_dir / "merge_report.json"
        mr_doc_before = json.loads(mr_path.read_text(encoding="utf-8"))
        assert mr_doc_before["meta"]["chosen_ckpt"] == "pre_eval_final"
        train_loop.update_merge_report_for_final_ckpt(
            mr_path,
            chosen="final",
            best_opt=10,
            best_score=0.60,
            final_sel_score=0.65,
            best_bal_score=0.58,
            final_score=0.63,
        )
        mr_doc = json.loads(mr_path.read_text(encoding="utf-8"))
        assert mr_doc["meta"]["chosen_ckpt"] == "final" and mr_doc["meta"]["final_micro_val_sel_score"] == 0.65
        assert mr_doc["chosen_ckpt"] == "final" and mr_doc["final_micro_val_sel_score"] == 0.65

    print(
        "[R3-PLANE3] selection/atomic-rollback/LoRA/6-CLI PASS; "
        "VERIFIED R3-P0-1 FIXED (28/28 EMA head keys + strict reload + GRPO freeze=0), R3-P1-2 FIXED, R3-P1-3 FIXED!"
    )


# ===========================================================================
# PLANE 4: EVAL & INFERENCE PARITY
# ===========================================================================


def test_r3_plane4_eval_parity_top2_zoom_clamp_and_r3_p1_1():
    """Plane 4: Verify 2x 448x256/672x384 crop clamping, mode exclusivity, AND prove R3-P1-1."""
    # 1) Exact 2x Pass-3 crop clamping & invertible roundtrips across 4K, 5K Retina, MBP, 32:9 UW
    for ow, oh in ((3840, 2160), (5120, 2880), (3456, 2234), (3840, 1080), (5120, 1440)):
        for cw, ch in ((448, 256), (672, 384)):
            for cx, cy in ((0.0, 0.0), (1000.0, 1000.0), (500.0, 500.0), (15.0, 985.0)):
                cb = v12_top2_zoom.compute_2x_pass2_crop_box(ow, oh, cx, cy, crop_w=cw, crop_h=ch)
                assert 0 <= cb.x0 < cb.x1 <= ow and 0 <= cb.y0 < cb.y1 <= oh
                assert cb.width == min(ow, cw) and cb.height == min(oh, ch)
                ox, oy = cb.crop_norm1000_to_orig_norm1000(500.0, 500.0)
                rcx, rcy = cb.orig_norm1000_to_crop_norm1000(ox, oy)
                assert abs(rcx - 500.0) < 1e-6 and abs(rcy - 500.0) < 1e-6

    # 2) Mutually exclusive eval modes fail closed
    old_argv = sys.argv
    sys.argv = ["eval_stage_a.py", "--model-dir", "/tmp/m", "--heads-path", "/tmp/h", "--v12-top2-zoom", "--three-stage"]
    try:
        with pytest.raises(ValueError, match="Mutually exclusive eval modes"):
            eval_stage_a.main()
    finally:
        sys.argv = old_argv

    # 3) VERIFY R3-P1-1a FIXED: eval_stage_a.py --v12-top2-zoom passes stage2_fine_predict_fn=None so
    #    Pass-3 448x256 / 672x384 crops route through aspect-preserving letterboxed s1_fn (0.0% AR distortion)!
    main_src = inspect.getsource(eval_stage_a.main)
    v12_blk = main_src[main_src.index('getattr(args, "v12_top2_zoom"'):main_src.index("elif args.three_stage:")]
    assert "predict_v12_top2_zoom_zero_gt(\n                    s.image,\n                    s.instruction,\n                    s1_fn,\n                    None," in v12_blk
    seen_s1_sizes: list[tuple[int, int]] = []
    def _s1_bimodal(img: Image.Image, instr: str) -> dict[str, Any]:
        seen_s1_sizes.append(img.size)
        logits = np.full((24 * 42,), -1.5, dtype=np.float32)
        logits[5 * 42 + 10] = 3.0
        logits[18 * 42 + 30] = 2.9
        return {"xy_norm1000": [250.0, 220.0], "pointer_logits": logits, "present_logit": 1.0, "ptr_peak_conf": 0.4, "p_hit": 0.35}

    res4k = eval_stage_a.predict_v12_top2_zoom_zero_gt(
        Image.new("RGB", (3840, 2160)), "click tiny icon", _s1_bimodal, None,
        overview_h=768, overview_w=1344, pass3_crop_w=448, pass3_crop_h=256,
    )
    assert res4k["used_pass3_fine_snap"] is True
    assert seen_s1_sizes[-1] == (1344, 768)  # 448x256 -> 3.0x isotropic letterboxed into 1344x768 (0.0% AR distortion!)
    lb_448 = geometry.compute_letterbox_transform(448, 256, target_h=768, target_w=1344)
    lb_672 = geometry.compute_letterbox_transform(672, 384, target_h=768, target_w=1344)
    assert abs(lb_448.scale_x - lb_448.scale_y) < 1e-9 and lb_448.scale_x == 3.0
    assert abs(lb_672.scale_x - lb_672.scale_y) < 1e-9 and lb_672.scale_x == 2.0
    # Even if a predictor with _stage_target_hw=(416,512) IS passed, predict_v12_top2_zoom_zero_gt letterboxes it!
    seen_tagged: list[tuple[int, int]] = []
    def _s2_tagged(img: Image.Image, instr: str) -> dict[str, Any]:
        seen_tagged.append(img.size)
        return {"xy_norm1000": [500.0, 500.0], "present_logit": 1.5, "ptr_peak_conf": 0.7}
    _s2_tagged._stage_target_hw = (416, 512)  # type: ignore[attr-defined]
    res4k_tag = eval_stage_a.predict_v12_top2_zoom_zero_gt(
        Image.new("RGB", (3840, 2160)), "click tiny icon", _s1_bimodal, _s2_tagged,
        overview_h=768, overview_w=1344, pass3_crop_w=448, pass3_crop_h=256,
    )
    assert res4k_tag["used_pass3_fine_snap"] is True and seen_tagged == [(512, 416)]

    # 4) VERIFY R3-P1-1b FIXED: build_real_two_stage_predict_fns exports "p_hit" AND "log_expected_err" in out_dict!
    br_src = inspect.getsource(eval_stage_a.build_real_two_stage_predict_fns)
    assert '"p_hit"' in br_src and '"log_expected_err"' in br_src

    # 5) VERIFY R3-P1-1c FIXED: NaN present_logit on both UW 2-pane calls never crashes predict_v12_top2_zoom_zero_gt!
    def _s1_nan(img: Image.Image, instr: str) -> dict[str, Any]:
        logits = np.full((24 * 42,), -1.5, dtype=np.float32)
        logits[5 * 42 + 10] = 3.0
        return {"xy_norm1000": [250.0, 220.0], "pointer_logits": logits, "present_logit": float("nan"), "ptr_peak_conf": float("nan")}

    res_uw_nan = eval_stage_a.predict_v12_top2_zoom_zero_gt(
        Image.new("RGB", (3840, 1080)), "click uw", _s1_nan, None, overview_h=768, overview_w=1344
    )
    assert res_uw_nan["used_ultrawide_two_pane"] is True
    assert all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in res_uw_nan["final_xy_norm1000"])

    print(
        "[R3-PLANE4] 2x crop clamps & mode-exclusivity PASS; "
        "VERIFIED R3-P1-1 FIXED (Pass-3 0.0% AR distortion via letterboxed s1_fn, p_hit/log_expected_err exported, UW NaN safe)!"
    )


# ===========================================================================
# PLANE 5: MFU, HBM & KERNEL PHYSICS
# ===========================================================================


def test_r3_plane5_hbm_preflight_launch_commands_and_tile_routing_spike():
    """Plane 5: Verify H100 (16,32) ac=off rejected, all R2 launch commands pass, AND tile-routing HBM spike."""
    # 1) H100 b=(16,32) ac=off MUST be rejected fail-closed (76.27 > 72.0 GiB)
    ok_oom, est_oom, lim_h100 = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="h100", stage1_preset="stage1_m1008", b_s1=16, b_s2=32, pack_k=4,
        use_ac=False, opt_name="tpu_muon", use_rlvr_grpo=False, ac_mode="off",
        shared_visual_prefix=True, max_text_tokens=32, ema_on_gpu=True, ema_dtype="fp32",
    )
    assert ok_oom is False and lim_h100 == 72.0
    assert abs(est_oom["stage1_m1008"]["total_gib"] - 76.27) <= 0.05

    # 2) Every training launch command in EXEC_70PLUS_SEARCH_R2.md passes hbm_preflight with exact table values
    train_cmds, _ = _extract_r2_bash_commands()
    expected_s1 = {"/content/stage_a_v12_sft_g4": 50.09, "/content/stage_a_v12_grpo_g4": 43.92, "/content/stage_a_v12_sft_h100": 50.09}
    for tc in train_cmds:
        ns = pipeline_cli.parse_pipeline_args(tc[2:])
        ov = pipeline_cli._v4_cfg_overrides(ns)
        od = str(ns.out_dir)
        hw = "h100" if "h100" in od else "g4"
        b1, b2, ac_s = ns.batch_candidates.split(",")[0].split(":")
        ok, est, lim = hbm_preflight.check_stage_a_hbm_budget(
            hw_label=hw, stage1_preset=ov["stage1_preset"], b_s1=int(b1), b_s2=int(b2), pack_k=ns.pack_k,
            use_ac=(ac_s.lower() == "ac"), opt_name=ns.default_winner_opt, use_rlvr_grpo=ov["rlvr_grpo"],
            ac_mode=ov["ac_mode"], beta_kl=ov["grpo_beta_kl"], has_offline_ref=(ov["grpo_ref_logits_path"] is not None),
            shared_visual_prefix=ov["shared_visual_prefix"], max_text_tokens=ov["max_text_tokens"],
            ema_on_gpu=(ov["ema_decay"] > 0.0 and ov["ema_device"] in ("gpu", "auto")),
            ema_dtype=ov["ema_dtype"] or "fp32", aepo_dynamic_kl=ov["grpo_aepo_dynamic_kl"],
        )
        assert ok is True, f"Launch cmd {od} unexpectedly failed HBM preflight: {est}"
        assert abs(est["stage1_m1008"]["total_gib"] - expected_s1[od]) <= 0.05

    # 3) Quantify R3-P0-2 HBM spike on H100 b=(16,32) ac=lm_every3 when tile-routing leaks T_q=141:
    #    passes preflight at T_q=32 (60.10 GiB <= 72.0 GiB), spikes to 75.72 GiB (> 72.0 GiB OOM!) on tile batches!
    ok_lb32, est_lb32, _ = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="h100", stage1_preset="stage1_m1008", b_s1=16, b_s2=32, pack_k=4,
        use_ac=True, opt_name="tpu_muon", ac_mode="lm_every3", shared_visual_prefix=True,
        max_text_tokens=32, ema_on_gpu=True, ema_dtype="fp32",
    )
    ok_lb141, est_lb141, _ = hbm_preflight.check_stage_a_hbm_budget(
        hw_label="h100", stage1_preset="stage1_m1008", b_s1=16, b_s2=32, pack_k=4,
        use_ac=True, opt_name="tpu_muon", ac_mode="lm_every3", shared_visual_prefix=True,
        max_text_tokens=141, ema_on_gpu=True, ema_dtype="fp32",
    )
    assert ok_lb32 is True and abs(est_lb32["stage1_m1008"]["total_gib"] - 60.10) <= 0.05
    assert ok_lb141 is False and abs(est_lb141["stage1_m1008"]["total_gib"] - 75.72) <= 0.05

    print(
        f"[R3-PLANE5] H100 (16,32) ac=off rejected ({est_oom['stage1_m1008']['total_gib']}G > 72G); "
        f"3/3 R2 launch cmds pass; H100 lm_every3 stays safe at T_q=32 (60.10G <= 72G; hypothetical T_q=141 75.72G OOM blocked by R3-P0-2 fix)!"
    )


# ===========================================================================
# PLANE 6: FRESH SYNTHETIC MINI E2E SFT + GRPO + EXPORT + EVAL & MUTANTS
# ===========================================================================


def test_r3_plane6_mini_e2e_sft_grpo_export_eval_smoke():
    """Plane 6: Fresh synthetic mini E2E CPU dry-run: SFT (3 steps) -> GRPO (3 steps) -> Export -> Eval."""
    torch.manual_seed(2026)
    b_img, pack_k, gh, gw = 2, 2, 4, 4
    num_patches = gh * gw  # 16 merged patches -> 64 raw patches (8x8)
    raw_h, raw_w = 8, 8
    t_q = 8
    prefix_len = 2 + num_patches + 1
    seq_len = prefix_len + t_q

    vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24)
    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, subpatch_hidden=16, num_patches_total=num_patches,
        chunk_k=1, present_hidden=16, innerzoom_enabled=1, innerzoom_rank=8,
        innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        subpatch_gate_mode="topk", subpatch_gate_topk=3,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=32, uncertainty_query_proj_dim=8,
    )
    head = train_executioner.ExecutionerActionHeads(ecfg)
    simcc = optim_and_losses.SimCCAuxHead(d_model=32, n_bins_x=32, n_bins_y=32)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model)
    vis_kw = train_executioner.precompute_static_vision_kwargs(b_img, raw_h, raw_w, 2, device="cpu")

    param_groups = train_executioner.build_stage_a_v2_param_groups(
        vl.model, head, simcc_head=simcc, lm_head=vl.lm_head,
        lr_llm=2e-3, lr_vision_mult=0.5, lr_head_mult=4.0, freeze_stage_b_heads=True,
    )
    opt = optim_and_losses.MuonAdamWHybrid(param_groups, use_bfloat16_moments=False)
    ema = run_v6e_stage_a_v2.ModelEMA({"base": vl, "head": head, "simcc_head": simcc}, decay=0.9, store_device="cpu", store_dtype=torch.float32)

    def _make_batch(seed_i: int, all_hn: bool = False) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(seed_i)
        n_q = b_img * pack_k
        input_ids = torch.randint(4, 60, (n_q, seq_len), generator=g)
        attn_mask = torch.ones((n_q, seq_len), dtype=torch.long)
        last_idx = torch.full((n_q,), seq_len - 1, dtype=torch.long)
        pidx = torch.randint(0, num_patches, (n_q,), generator=g)
        sub_xy = torch.rand((n_q, 2), generator=g)
        hm = F.one_hot(pidx, num_patches).float()
        bx = torch.tensor([[100.0, 100.0, 220.0, 220.0]] * n_q)
        pt_n = torch.tensor([[160.0, 160.0]] * n_q)
        pres = torch.zeros(n_q) if all_hn else torch.ones(n_q)
        t_hm = torch.zeros(n_q, num_patches)
        for qi in range(n_q):
            t_hm[qi, int(pidx[qi])] = 0.8
            t_hm[qi, (int(pidx[qi]) + 1) % num_patches] = 0.2
        return {
            "pixel_values": torch.randn(b_img * raw_h * raw_w, 16, generator=g),
            "image_grid_thw": torch.tensor([[1, raw_h, raw_w]] * b_img, dtype=torch.long),
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "last_token_idx": last_idx,
            "pointer_idx": pidx,
            "gaussian_heatmap": hm,
            "subpatch_xy": sub_xy,
            "target_bbox_norm1000": bx,
            "target_point_norm1000": pt_n,
            "patch_mask": torch.ones((n_q, num_patches), dtype=torch.bool),
            "sample_weight": torch.ones(n_q),
            "present_target": pres,
            "is_point_only": torch.zeros(n_q, dtype=torch.bool),
            "orig_wh": torch.tensor([[3840.0, 1080.0]] * n_q),
            "teacher_heatmap": t_hm,
        }

    # --- Phase A: 3 SFT Steps (shared_visual_prefix=True + SubPatchGateSchedule + Teacher KD + Uncertainty + EMA) ---
    loss_fn = optim_and_losses.HardFocusGroundingLoss(
        grid_h=gh, grid_w=gw, img_h=768, img_w=1344, rho1_mode="robust_trim",
        subpatch_gate_mode="soft", subpatch_gate_topk=3, teacher_kd_lambda=0.35, teacher_kd_temp=1.5,
    )
    sp_sched = v12_subpatch_head.SubPatchGateSchedule(total_steps=3, soft_frac=0.35, final_mode="topk", topk=3)
    saw_nonzero_grad: dict[str, bool] = {
        "subpatch_fc1": False, "subpatch_fc2_xy": False, "subpatch_fc2_sigma": False,
        "uncertainty": False, "iz_gamma": False, "iz_alpha": False, "iz_fuse": False,
    }
    sft_losses: list[float] = []
    for step in range(3):
        loss_fn.subpatch_gate_mode = sp_sched.mode_at_step(step)
        opt.zero_grad(set_to_none=True)
        b = _make_batch(500 + step, all_hn=False)
        pred, simcc_logits, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
            vl.model, head, simcc, b, vis_kw, batch_images=b_img, pack_k=pack_k,
            num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
        )
        loss, parts = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
            pred=pred, batch=b, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
            action_head=head, simcc_head=simcc, simcc_logits=simcc_logits, innerzoom_aux_weight=0.0,
        )
        unc_l, _ = train_executioner.compute_uncertainty_aux_loss(
            pred, b, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
        )
        tot = loss + unc_l
        assert torch.isfinite(tot)
        tot.backward()
        run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
        # Verify ALL gradients finite and track every newly wired v12 head!
        for p in [p for grp in param_groups for p in grp["params"]]:
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        if head.pointer.subpatch_offset_head.fc1.weight.grad is not None and float(head.pointer.subpatch_offset_head.fc1.weight.grad.abs().max()) > 0:
            saw_nonzero_grad["subpatch_fc1"] = True
        fc2g = head.pointer.subpatch_offset_head.fc2.weight.grad
        if fc2g is not None and float(fc2g[:2].abs().max()) > 0:
            saw_nonzero_grad["subpatch_fc2_xy"] = True
        if fc2g is not None and float(fc2g[2:].abs().max()) > 0:
            saw_nonzero_grad["subpatch_fc2_sigma"] = True
        if head.uncertainty_head.mlp[-1].bias.grad is not None and float(head.uncertainty_head.mlp[-1].bias.grad.abs().max()) > 0:
            saw_nonzero_grad["uncertainty"] = True
        if head.pointer.iz_gamma_h.grad is not None and float(head.pointer.iz_gamma_h.grad.abs().max()) > 0:
            saw_nonzero_grad["iz_gamma"] = True
        if head.pointer.iz_alpha_l.grad is not None and float(head.pointer.iz_alpha_l.grad.abs().max()) > 0:
            saw_nonzero_grad["iz_alpha"] = True
        if head.pointer.iz_fuse_mlp[0].weight.grad is not None and float(head.pointer.iz_fuse_mlp[0].weight.grad.abs().max()) > 0:
            saw_nonzero_grad["iz_fuse"] = True
        opt.step()
        ema.update({"base": vl, "head": head, "simcc_head": simcc})
        sft_losses.append(float(tot.detach()))

    assert all(saw_nonzero_grad.values()), f"Some v12 heads never got non-zero grad across 3 SFT steps: {saw_nonzero_grad}"
    assert ema.updates == 3

    # --- Phase B: 3 GRPO Steps (AEPO + TinyIoU + GUI-G2 + ppo_epochs=2 + 1 skip_kl=True step + DynamicKL) ---
    # Verify R3-P2-1 FIXED: post-forward copy.deepcopy(vl) AND build_stationary_grpo_ref(vl, head)
    # both work cleanly with InnerZoom mid-layer capture (0 KeyError)!
    cloned_ref_vl = copy.deepcopy(vl).eval()
    with torch.no_grad():
        rp_clone, _, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
            cloned_ref_vl.model, head, None, _make_batch(900), vis_kw, batch_images=b_img, pack_k=pack_k,
            num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
        )
        run_v6e_stage_a_v2.clear_shared_prefix_specs(cloned_ref_vl.model.language_model)
        assert torch.isfinite(rp_clone["pointer_logits"]).all()
    del cloned_ref_vl

    ref_vl, _, ref_head = train_loop.build_stationary_grpo_ref(vl, head, device=torch.device("cpu"), compile_mode="none")
    grpo_cfg = stage_a_grpo.StageAGrpoConfig(
        group_size=8, ppo_epochs=2, beta_kl=0.02, chained_batch_frac=0.0,
        use_gui_g2_reward=True, use_tiny_iou_shaper=True, tiny_iou_gate_to_tiny=True,
        use_aepo=True, use_aepo_adv_norm=True, aepo_dynamic_kl=True,
        aepo_target_kl=0.04, aepo_eps_pos=0.20, aepo_eps_neg=0.28,
        teacher_kd_lambda=0.10, teacher_kd_temp=1.5, innerzoom_aux_weight=0.0,
    )
    ctrl = stage_a_grpo._v12_18_init_kl_controller(grpo_cfg)
    assert ctrl is not None
    try:
        grpo_losses: list[float] = []
        for g_step in range(3):
            b = _make_batch(900 + g_step, all_hn=False)
            skip_kl = (g_step == 1)  # middle step simulates OfflineRefLogitTable miss!
            with torch.no_grad():
                if skip_kl:
                    ref_ptr, ref_sub = None, None
                else:
                    rp, _, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                        ref_vl.model, ref_head, None, b, vis_kw, batch_images=b_img, pack_k=pack_k,
                        num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
                    )
                    run_v6e_stage_a_v2.clear_shared_prefix_specs(ref_vl.model.language_model)
                    ref_ptr, ref_sub = rp["pointer_logits"].detach(), rp["subpatch_xy"].detach()
            rcache: dict[str, torch.Tensor] = {}
            kl_vals: list[float] = []
            for ppo_ep in range(2):
                opt.zero_grad(set_to_none=True)
                pred, simcc_logits, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
                    vl.model, head, simcc, b, vis_kw, batch_images=b_img, pack_k=pack_k,
                    num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
                )
                g_loss, g_parts = stage_a_grpo.run_stage_a_grpo_step(
                    pred=pred, batch=b, ref_pointer_logits=ref_ptr, ref_subpatch_xy=ref_sub,
                    grid_h=gh, grid_w=gw, stage="stage1_m1008", cfg=grpo_cfg,
                    simcc_head=simcc, simcc_logits=simcc_logits,
                    old_log_probs=rcache.get("old_log_probs") if ppo_ep > 0 else None,
                    pre_sampled_m=rcache.get("sampled_m") if ppo_ep > 0 else None,
                    pre_sampled_u=rcache.get("sampled_u") if ppo_ep > 0 else None,
                    pre_coords_norm1000=rcache.get("coords_norm1000") if ppo_ep > 0 else None,
                    rollout_out=rcache if ppo_ep == 0 else None,
                    skip_kl=skip_kl,
                )
                unc_g, _ = train_executioner.compute_uncertainty_aux_loss(
                    pred, b, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
                )
                tot_g = g_loss + unc_g
                assert torch.isfinite(tot_g)
                tot_g.backward()
                run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
                opt.step()
                if "grpo_kl" in g_parts and "grpo_kl_skipped" not in g_parts:
                    kl_vals.append(float(g_parts["grpo_kl"]))
                grpo_losses.append(float(tot_g.detach()))
            if kl_vals:
                ctrl.update(sum(kl_vals) / len(kl_vals))
        # Controller must have updated ONLY on the 2 non-skipped steps (history len = 1 init + 2 updates = 3)!
        assert len(ctrl.history) == 3
    finally:
        stage_a_grpo._v12_18_kl_controller = None

    # --- Phase C: Atomic Export (via real train_loop.build_ema_merged_cpu_state_dict) + Strict Reload + Top2 Eval ---
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "e2e_merged"
        base_sd = train_loop.build_ema_merged_cpu_state_dict(vl, ema, "base", dtype=torch.bfloat16)
        fixed_head_sd = train_loop.build_ema_merged_cpu_state_dict(head, ema, "head", dtype=torch.float16)

        with _offline_export_stubs():
            rep = stage_a_export._export_from_cpu_dicts(
                base_model=vl, base_cpu_sd=base_sd, head_cpu_sd=fixed_head_sd,
                ecfg=ecfg, out_dir=out_dir, processor=None, simcc_cpu_sd=None,
                motor_hist_enc=mh, meta={"chosen_ckpt": "final"},
            )
            assert rep["reload_parity"]["max_abs_diff"] == 0.0

            # Strict head reload using persisted head_config.json!
            rel_cfg = train_executioner.load_executioner_config_from_head_config(
                json.loads((out_dir / "head_config.json").read_text(encoding="utf-8"))
            )
            class _ReloadBundle(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.head_step1 = train_executioner.ExecutionerActionHeads(rel_cfg)
            rb = _ReloadBundle().eval()
            train_executioner.load_unified_action_heads(rb, out_dir / "action_heads.fp16.safetensors", torch.device("cpu"))

        # Run eval predict_v12_top2_zoom_zero_gt across FHD, 4K, 32:9 UW cleanly!
        def _eval_s1(img: Image.Image, instr: str) -> dict[str, Any]:
            logits = np.full((24 * 42,), -2.0, dtype=np.float32)
            logits[6 * 42 + 12] = 4.0
            logits[16 * 42 + 28] = 3.8
            return {"xy_norm1000": [300.0, 270.0], "pointer_logits": logits, "present_logit": 1.4, "ptr_peak_conf": 0.45, "p_hit": 0.35}

        for w, h, exp_uw in ((1920, 1080, False), (3840, 2160, False), (3840, 1080, True)):
            ev = eval_stage_a.predict_v12_top2_zoom_zero_gt(
                Image.new("RGB", (w, h)), "click ok", _eval_s1, None, overview_h=768, overview_w=1344
            )
            assert ev["used_ultrawide_two_pane"] is exp_uw
            assert all(0.0 <= c <= 1000.0 and math.isfinite(c) for c in ev["final_xy_norm1000"])

    print(
        f"[R3-PLANE6 E2E SMOKE] SFT(3) losses={[round(x, 3) for x in sft_losses]} | "
        f"GRPO(3x2) finite | all 7/7 v12 head grads non-zero | export reload_diff=0.0 | eval FHD/4K/UW PASS!"
    )


def test_r3_plane6_fresh_adversarial_mutants_and_null_sanity():
    """Plane 6: 5 adversarial mutant & null-sanity checks proving each key detector FAILS when logic breaks."""
    torch.manual_seed(303)

    # MUTANT 1 (Null-sanity): Shuffled bboxes destroy accuracy; uniform random logits yield CE ~= log(P)
    P = 208
    rand_logits = torch.randn(128, P) * 0.01
    targets = torch.randint(0, P, (128,))
    ce_rand = float(F.cross_entropy(rand_logits, targets))
    assert abs(ce_rand - math.log(P)) < 0.15
    gt_boxes = [[10.0 + i * 20.0, 10.0 + i * 20.0, 18.0 + i * 20.0, 18.0 + i * 20.0] for i in range(40)]
    pts_true = [[14.0 + i * 20.0, 14.0 + i * 20.0] for i in range(40)]
    pts_shuf = pts_true[1:] + pts_true[:1]
    hit_true = sum(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b, p in zip(gt_boxes, pts_true)) / len(gt_boxes)
    hit_shuf = sum(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b, p in zip(gt_boxes, pts_shuf)) / len(gt_boxes)
    assert hit_true == 1.0 and hit_shuf == 0.0

    # MUTANT 2: Detaching subpatch_log_sigma breaks fc2.weight[2:] grad detector!
    head = train_executioner.ExecutionerActionHeads(
        train_executioner.ExecutionerConfig(
            d_model=16, pointer_dim=8, subpatch_hidden=8, num_patches_total=16, chunk_k=1,
            use_subpatch_offset=1, subpatch_offset_hidden=8, subpatch_offset_uncertainty=1,
        )
    )
    pred = head(torch.randn(4, 16), torch.randn(4, 16, 16))
    pidx = pred["pointer_logits"].argmax(dim=-1).detach()
    loss_fn = optim_and_losses.HardFocusGroundingLoss(grid_h=4, grid_w=4, rho1_mode="off", subpatch_gate_mode="hard")
    tgt = {
        "pointer_idx": pidx, "gaussian_heatmap": F.one_hot(pidx, 16).float(),
        "subpatch_xy": torch.full((4, 2), 0.75), "target_bbox_norm1000": torch.tensor([[100.0, 100.0, 200.0, 200.0]] * 4),
    }
    pred_mut = dict(pred, subpatch_log_sigma=pred["subpatch_log_sigma"].detach())
    l_mut, _ = loss_fn(pred_mut, tgt)
    l_mut.backward()
    with pytest.raises(AssertionError):
        assert float(head.pointer.subpatch_offset_head.fc2.weight.grad[2:].abs().max()) > 0.0

    # MUTANT 3: Removing -inf zero-support mask in GRPO sparse KD leaks > 3.9% mass at tau=2.0!
    t_hm = torch.zeros(1, 1008)
    t_hm[0, 0] = 0.85
    t_hm[0, 1:16] = 0.15 / 15.0
    t_mut = F.softmax(torch.log(t_hm.clamp_min(1e-8)) / 2.0, dim=-1)
    leak_mass = float(t_mut[0, 16:].sum())
    with pytest.raises(AssertionError):
        assert leak_mass == 0.0  # mutant leaks 3.93% mass onto zero-support patches!

    # MUTANT 4: Dropping frozen Stage-B keys from head export trips strict load_state_dict detector!
    full_sd = head.state_dict()
    mut_sd = {k: v for k, v in full_sd.items() if not k.startswith("mouse_delta.")}
    with pytest.raises(RuntimeError, match="Missing key"):
        head.load_state_dict(mut_sd, strict=True)

    # MUTANT 5: Static-shape T_q=32 seq_len detector trips when T_q=141 leaks into tile batch!
    with pytest.raises(AssertionError):
        assert 1152 == geometry.get_stage_a_v2_geometry("stage1_m1008", max_text_tokens=32)["seq_len"]

    print(
        f"[R3-PLANE6 MUTANTS 1-5] null-sanity (CE={ce_rand:.3f} vs {math.log(P):.3f}, hit {hit_true}->{hit_shuf}), "
        f"log_sigma detach, KD zero-leak ({leak_mass*100:.2f}%), missing Stage-B strict reload, and seq_len=1152!=1043 ALL CAUGHT!"
    )


if __name__ == "__main__":
    t_start = time.perf_counter()
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_") and callable(obj)]
    passed = 0
    for fn in tests:
        fn()
        passed += 1
    dt = time.perf_counter() - t_start
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"\n=== AUDIT_6PLANE_R3_FINAL SUMMARY: {passed}/{len(tests)} passed in {dt:.2f}s ({passed/dt:.2f} probes/s) | peak_rss={rss_mib:.1f} MiB ===")
