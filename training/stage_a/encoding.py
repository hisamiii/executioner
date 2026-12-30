"""Static-shape tensor/patch encoding, Gaussian heatmaps, and Stage A dataset."""

from __future__ import annotations

import functools
import math
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from stage_a.data_types import *  # noqa: F401,F403
from stage_a.data_types import _clamp, _clamp_bbox_norm1000, _decode_bytes_image, _infer_image_wh, _is_blocked_source_tag, _make_sample  # noqa: F401
from stage_a.leakage import ZeroLeakageIndex

def encode_text_hashed(text: str, vocab_size: int = 1024, prompt_len: int = STATIC_PROMPT_LEN) -> torch.Tensor:
    """Deterministic lightweight tokenizer fallback for CPU dry-runs / mock backbone."""
    tokens = text.lower().split()
    ids = torch.zeros(prompt_len, dtype=torch.long)
    for i, tok in enumerate(tokens[:prompt_len]):
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
        ids[i] = 1 + (h % max(vocab_size - 1, 1))
    return ids


def image_to_static_tensor(
    image: Image.Image | None,
    height: int = STATIC_IMAGE_H,
    width: int = STATIC_IMAGE_W,
) -> torch.Tensor:
    """Resize RGB image to exact static [3, H, W] normalized to [-1, 1] (LFM3 mean/std=0.5)."""
    if image is None:
        return torch.zeros(3, height, width, dtype=torch.float32)
    rgb = image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    if not arr.flags.writeable:
        arr = arr.copy()
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def normalize_u8_to_lfm3_bf16(
    u8_images: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Normalize uint8 [..., H, W] pixels to [-1, 1] in FP32 before casting to target dtype.

    Bit-for-bit identical to `image_to_static_tensor(...).to(dtype)` across all 256 uint8
    values, eliminating BF16 pre-quantization of odd integers >=129 and `bf16(1/127.5)` drift.
    """
    return (((u8_images.to(torch.float32) / 255.0) - 0.5) / 0.5).to(dtype=dtype)


def lfm3_patchify_tensor(
    images: torch.Tensor,
    patch_size: int = LFM3_PATCH_SIZE,
    merge_size: int = LFM3_MERGE_SIZE,
    temporal_patch_size: int = LFM3_TEMPORAL_PATCH_SIZE,
) -> tuple[torch.Tensor, int, int]:
    """Exact LFM3-VL patchification matching image_processing_lfm3_vl.py:164-197.

    Accepts [B, C, H, W] and returns:
      - flatten_patches: [B, grid_h * grid_w, C * temporal_patch_size * patch_size * patch_size]
        (for 416x512, patch=16, merge=2, temporal=2 -> [B, 832, 1536])
      - grid_h: raw patch rows (26)
      - grid_w: raw patch cols (32)
    """
    if images.ndim != 4:
        raise ValueError(f"expected 4D [B, C, H, W] tensor, got {tuple(images.shape)}")
    batch_size, channel, resized_height, resized_width = images.shape
    if resized_height % (patch_size * merge_size) != 0 or resized_width % (patch_size * merge_size) != 0:
        raise ValueError(
            f"image size {resized_height}x{resized_width} must be divisible by patch*merge={patch_size * merge_size}"
        )
    grid_h = resized_height // patch_size
    grid_w = resized_width // patch_size
    patches = images.reshape(
        batch_size,
        channel,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    # [batch, grid_h/merge, grid_w/merge, merge, merge, channel, patch, patch]
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flatten_patches = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(
            batch_size,
            grid_h * grid_w,
            channel * temporal_patch_size * patch_size * patch_size,
        )
        .contiguous()
    )
    return flatten_patches, grid_h, grid_w


def build_static_lfm3_input_ids(
    text_token_ids: list[int],
    num_image_tokens: int = STATIC_NUM_PATCHES,
    max_text_tokens: int = STATIC_PROMPT_LEN,
    bos_id: int = LFM3_BOS_TOKEN_ID,
    vision_start_id: int = LFM3_VISION_START_TOKEN_ID,
    image_token_id: int = LFM3_IMAGE_TOKEN_ID,
    vision_end_id: int = LFM3_VISION_END_TOKEN_ID,
    pad_token_id: int = LFM3_PAD_TOKEN_ID,
) -> dict[str, torch.Tensor]:
    """Build static-length LFM3-VL prompt with EXACTLY num_image_tokens <|image|> tokens.

    Layout: [bos, vision_start, <|image|> * 208, vision_end, text_tokens (padded to max_text_tokens)]
    NEVER truncates image tokens. Returns last_token_idx pointing at the final non-pad token.
    """
    trimmed = list(text_token_ids[:max_text_tokens])
    prefix = [bos_id, vision_start_id] + [image_token_id] * num_image_tokens + [vision_end_id]
    n_valid = len(prefix) + len(trimmed)
    pad_count = max_text_tokens - len(trimmed)
    ids = prefix + trimmed + [pad_token_id] * pad_count
    attn = [1] * n_valid + [0] * pad_count
    total_len = len(ids)
    img_start = 2
    img_end = img_start + num_image_tokens
    image_mask = torch.zeros(total_len, dtype=torch.bool)
    image_mask[img_start:img_end] = True
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "image_token_mask": image_mask,
        "last_token_idx": torch.tensor(n_valid - 1, dtype=torch.long),
    }


@functools.lru_cache(maxsize=16)
def _cached_grid_xy(grid_h: int, grid_w: int) -> tuple[torch.Tensor, torch.Tensor]:
    ys = torch.arange(grid_h, dtype=torch.float32) + 0.5
    xs = torch.arange(grid_w, dtype=torch.float32) + 0.5
    return torch.meshgrid(ys, xs, indexing="ij")


def build_gaussian_heatmap(
    cx_norm1000: float,
    cy_norm1000: float,
    grid_h: int = STATIC_GRID_H,
    grid_w: int = STATIC_GRID_W,
    sigma_patches: float = 0.85,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Build normalized flattened Gaussian heatmap [grid_h*grid_w], flat pointer_idx, and subpatch [0,1]."""
    gx = (cx_norm1000 / 1000.0) * grid_w
    gy = (cy_norm1000 / 1000.0) * grid_h
    ix = min(max(int(gx), 0), grid_w - 1)
    iy = min(max(int(gy), 0), grid_h - 1)
    flat_idx = iy * grid_w + ix
    sub_x = _clamp(gx - ix, 0.0, 1.0)
    sub_y = _clamp(gy - iy, 0.0, 1.0)

    yy, xx = _cached_grid_xy(int(grid_h), int(grid_w))
    dist2 = (xx - gx) ** 2 + (yy - gy) ** 2
    denom = max(2.0 * sigma_patches * sigma_patches, 1e-6)
    hm = torch.exp(-dist2 / denom).reshape(-1)
    hm = hm / hm.sum().clamp_min(1e-8)
    return hm, flat_idx, torch.tensor([sub_x, sub_y], dtype=torch.float32)


def encode_grounding_sample(
    sample: NormalizedGroundingSample,
    image_h: int = STATIC_IMAGE_H,
    image_w: int = STATIC_IMAGE_W,
    prompt_len: int = STATIC_PROMPT_LEN,
    vocab_size: int = 1024,
    sigma_patches: float = 0.85,
) -> dict[str, Any]:
    """Encode a NormalizedGroundingSample into static-shape tensors for TPU XLA / CUDA.

    Includes LFM3-VL exact patchified 2D pixel_patches [832, 1536] and image_grid_thw [1, 26, 32]
    in addition to pixel_values [3, H, W] for the mock dry-run backbone.
    """
    grid_h = image_h // MERGED_PATCH_PX
    grid_w = image_w // MERGED_PATCH_PX
    pixel_values = image_to_static_tensor(sample.image, image_h, image_w)
    patches_3d, raw_gh, raw_gw = lfm3_patchify_tensor(pixel_values.unsqueeze(0))
    pixel_patches = patches_3d.squeeze(0)  # [832, 1536]
    image_grid_thw = torch.tensor([1, raw_gh, raw_gw], dtype=torch.long)
    prompt_ids = encode_text_hashed(sample.instruction, vocab_size=vocab_size, prompt_len=prompt_len)
    attention_mask = (prompt_ids != 0).to(torch.long)
    heatmap, ptr_idx, sub_xy = build_gaussian_heatmap(
        sample.point_norm1000[0], sample.point_norm1000[1], grid_h=grid_h, grid_w=grid_w, sigma_patches=sigma_patches
    )
    return {
        "pixel_values": pixel_values,  # [3, H, W] (mock backbone convenience)
        "pixel_patches": pixel_patches,  # [832, 1536] (exact LFM3-VL layout)
        "image_grid_thw": image_grid_thw,  # [3] -> [1, 26, 32]
        "prompt_ids": prompt_ids,  # [prompt_len]
        "attention_mask": attention_mask,  # [prompt_len]
        "pointer_idx": torch.tensor(ptr_idx, dtype=torch.long),  # scalar
        "gaussian_heatmap": heatmap,  # [grid_h * grid_w]
        "subpatch_xy": sub_xy,  # [2] in [0, 1]
        "target_bbox_norm1000": torch.tensor(sample.bbox_norm1000, dtype=torch.float32),  # [4]
        "target_point_norm1000": torch.tensor(sample.point_norm1000, dtype=torch.float32),  # [2]
        "patch_mask": torch.ones(grid_h * grid_w, dtype=torch.bool),  # [P]
        "instruction": sample.instruction,
        "source_name": sample.source_name,
    }


def static_pad_collate_fn(batch: list[dict[str, Any]], fixed_batch_size: int | None = None) -> dict[str, Any]:
    """Collate Stage A grounding items into strictly static-shape batched tensors.

    If fixed_batch_size is set (recommended for TPU XLA), trailing short batches
    are padded by repeating element 0 and marked via sample_weight=0.0 so XLA
    never recompiles for a tail batch shape.
    """
    n = len(batch)
    if n == 0:
        raise ValueError("empty batch passed to static_pad_collate_fn")
    target_b = int(fixed_batch_size) if fixed_batch_size is not None else n
    if n > target_b:
        raise ValueError(f"batch len {n} exceeds fixed_batch_size {target_b}")
    weights = torch.zeros(target_b, dtype=torch.float32)
    weights[:n] = 1.0
    padded = list(batch) + [batch[0]] * (target_b - n)

    tensor_keys = [
        k for k, v in padded[0].items() if isinstance(v, torch.Tensor)
    ]
    out: dict[str, Any] = {k: torch.stack([item[k] for item in padded], dim=0) for k in tensor_keys}
    out["sample_weight"] = weights
    out["source_name"] = [item.get("source_name", "") for item in padded]
    out["instruction"] = [item.get("instruction", "") for item in padded]
    return out


class StageAGroundingDataset(Dataset):
    """Map-style Stage A grounding dataset with optional strict zero-leakage filtering."""

    def __init__(
        self,
        samples: list[NormalizedGroundingSample],
        leakage_index: ZeroLeakageIndex | None = None,
        strict_leakage: bool = True,
        image_h: int = STATIC_IMAGE_H,
        image_w: int = STATIC_IMAGE_W,
        prompt_len: int = STATIC_PROMPT_LEN,
        vocab_size: int = 1024,
        sigma_patches: float = 0.85,
    ) -> None:
        super().__init__()
        if leakage_index is not None:
            samples, dropped = leakage_index.filter_samples(samples, strict=strict_leakage)
            self.dropped_count = len(dropped)
            self.dropped_records = dropped
        else:
            self.dropped_count = 0
            self.dropped_records = []
        self.samples = samples
        self.image_h = image_h
        self.image_w = image_w
        self.prompt_len = prompt_len
        self.vocab_size = vocab_size
        self.sigma_patches = sigma_patches

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return encode_grounding_sample(
            self.samples[idx],
            image_h=self.image_h,
            image_w=self.image_w,
            prompt_len=self.prompt_len,
            vocab_size=self.vocab_size,
            sigma_patches=self.sigma_patches,
        )


