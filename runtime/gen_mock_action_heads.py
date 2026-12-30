#!/usr/bin/env python3
"""Generate mock FP16 action_heads.fp16.safetensors + head_config.json + PyTorch reference cases.

Uses training/train_executioner.py and training/merge_and_export.py strictly read-only.
Writes spec-compliant safetensors binary without requiring the pip `safetensors` package.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(".")
sys.path.insert(0, str(ROOT / "training"))

from train_executioner import (  # noqa: E402
    ExecutionerConfig,
    HelixExecutionerModel,
    MOTOR_HIST_DIM,
)
from merge_and_export import extract_executioner_head_state  # noqa: E402


def write_safetensors_fp16(state: dict[str, torch.Tensor], out_path: Path) -> int:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, tensor in state.items():
        t16 = tensor.detach().cpu().to(torch.float16).contiguous()
        raw = t16.view(torch.uint8).numpy().tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": "F16",
            "shape": list(t16.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment per safetensors best practice
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for ch in chunks:
            f.write(ch)
    return out_path.stat().st_size


def load_fp16_roundtripped_model(cfg: ExecutionerConfig) -> HelixExecutionerModel:
    model = HelixExecutionerModel(cfg).eval()
    # Round-trip the action heads & motor_hist_enc through FP16 so PyTorch reference uses the exact exported weights
    with torch.no_grad():
        for mod in (model.motor_hist_enc, model.head_step1):
            for p in mod.parameters():
                p.copy_(p.to(torch.float16).to(torch.float32))
        if model.head_step2 is not None:
            for p in model.head_step2.parameters():
                p.copy_(p.to(torch.float16).to(torch.float32))
    return model


def write_ref_case(
    model: HelixExecutionerModel,
    m_patches: int,
    grid_w: int,
    grid_h: int,
    use_mask: bool,
    seed: int,
    out_path: Path,
) -> None:
    torch.manual_seed(seed)
    d = model.cfg.d_model
    act_h = torch.randn(1, d, dtype=torch.float32) * 0.5
    patch_tok = torch.randn(1, m_patches, d, dtype=torch.float32) * 0.5
    motor_vec = torch.randn(1, MOTOR_HIST_DIM, dtype=torch.float32)
    mask = torch.ones(1, m_patches, dtype=torch.bool)
    if use_mask and m_patches >= 4:
        mask[0, -3:] = False

    with torch.no_grad():
        mh_out = model.motor_hist_enc(motor_vec).squeeze(1).squeeze(0)  # [d]
        out = model.head_step1(act_h, patch_tok, mask if use_mask else None)

    def write_arr(f, t: torch.Tensor) -> None:
        arr = t.detach().cpu().float().numpy().astype(np.float32, copy=False).ravel()
        f.write(arr.tobytes())

    with out_path.open("wb") as f:
        f.write(struct.pack("<IIIII", d, m_patches, grid_w, grid_h, 1 if use_mask else 0))
        write_arr(f, act_h.squeeze(0))
        write_arr(f, patch_tok.squeeze(0))
        write_arr(f, motor_vec.squeeze(0))
        f.write(mask.squeeze(0).to(torch.uint8).numpy().tobytes())
        # Reference outputs
        write_arr(f, mh_out)
        write_arr(f, out["pointer_logits"].squeeze(0))
        write_arr(f, out["pointer_attn"].squeeze(0))
        write_arr(f, out["subpatch_xy"].squeeze(0))
        write_arr(f, out["mouse_delta"].squeeze(0))
        write_arr(f, out["hid_logits"].squeeze(0))
        write_arr(f, out["type_slot_logits"].squeeze(0))
        write_arr(f, out["transition_logits"].squeeze(0))


def main() -> int:
    out_dir = ROOT / "runtime" / "mock_heads"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1337)
    cfg = ExecutionerConfig(
        d_model=2048,
        n_heads=16,
        n_kv_heads=4,
        n_layers=1,  # unused for head-only export
        ffn_dim=2048,
        vocab_size=64,
        num_patches_total=208,
        pointer_dim=256,
        subpatch_hidden=256,
        chunk_k=1,
    )
    model = load_fp16_roundtripped_model(cfg)
    state = extract_executioner_head_state(model)
    st_path = out_dir / "action_heads.fp16.safetensors"
    nbytes = write_safetensors_fp16(state, st_path)
    cfg_path = out_dir / "head_config.json"
    cfg_path.write_text(json.dumps(cfg.__dict__, indent=2) + "\n", encoding="utf-8")

    write_ref_case(model, 32, 8, 4, False, 101, out_dir / "ref_case_m32.bin")
    write_ref_case(model, 32, 8, 4, True, 102, out_dir / "ref_case_m32_masked.bin")
    write_ref_case(model, 64, 8, 8, False, 202, out_dir / "ref_case_m64.bin")
    write_ref_case(model, 208, 16, 13, False, 303, out_dir / "ref_case_m208.bin")

    print(f"wrote {st_path} ({nbytes / (1024*1024):.2f} MiB, {len(state)} tensors)")
    print(f"wrote {cfg_path}")
    print(f"wrote reference parity cases for M=32, M=32(masked), M=64, M=208")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
