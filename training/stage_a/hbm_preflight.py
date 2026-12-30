"""Stage A HBM/VRAM memory estimation, activation-checkpointing policy, and budget checks."""

from __future__ import annotations

import os
from typing import Any

import torch

from stage_a.geometry import get_stage_a_v2_geometry

_V6E_HBM_SAFE_LIMIT_GIB = 30.0
_A100_HBM_SAFE_LIMIT_GIB = 36.0
_V5E_HBM_SAFE_LIMIT_GIB = 14.5
AC_MODES: tuple[str, ...] = ("auto", "adaptive", "selective", "full", "lm_only", "lm_half", "lm_every3", "off", "none")
_AC_MODE_FRACS: dict[str, tuple[float, float]] = {
    "full": (1.0, 1.0),
    "lm_only": (1.0, 0.0),
    "lm_half": (0.5, 0.0),
    "lm_every3": (1.0 / 3.0, 0.0),
    "off": (0.0, 0.0),
}
_AC_AUTO_LM_HALF_MIN_HBM_GIB = 28.0
_AC_ADAPTIVE_OFF_MIN_HBM_GIB = 75.0
_AC_AUTO_OFF_MIN_HBM_GIB = 90.0

def _infer_hbm_gib_for_ac(hbm_gib: float | None = None, hw_label: str | None = None) -> float | None:
    if hbm_gib is not None:
        return float(hbm_gib)
    if hw_label is not None:
        hl = str(hw_label).strip().lower()
        if "v5e" in hl:
            return 16.0
        if "l4" in hl or "rtx4090" in hl or "4090" in hl:
            return 24.0
        if "v6e" in hl:
            return 32.0
        if "h200" in hl:
            return 141.0
        if "b200" in hl:
            return 192.0
        if "rtx_pro_6000" in hl or "pro 6000" in hl or "blackwell" in hl or hl == "g4":
            return 96.0
        if "h100" in hl:
            return 80.0
        if "a100" in hl:
            return 80.0 if "80" in hl else 40.0
    import os

    tpu_type = os.environ.get("TPU_ACCELERATOR_TYPE", "").lower()
    if tpu_type:
        if "v5e" in tpu_type:
            return 16.0
        if "v6e" in tpu_type:
            return 32.0
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            return float(props.total_memory) / float(1024 ** 3)
        except Exception:
            return None
    return None


def resolve_ac_mode(
    use_activation_checkpointing: bool,
    ac_mode: str | None = None,
    hbm_gib: float | None = None,
    hw_label: str | None = None,
) -> str:
    if not use_activation_checkpointing:
        return "off"
    if ac_mode is None:
        return "full"
    key = str(ac_mode).strip().lower()
    if key == "none":
        return "off"
    if key == "auto":
        inferred = _infer_hbm_gib_for_ac(hbm_gib=hbm_gib, hw_label=hw_label)
        if inferred is not None and inferred >= _AC_AUTO_OFF_MIN_HBM_GIB:
            return "off"
        if inferred is not None and inferred >= _AC_AUTO_LM_HALF_MIN_HBM_GIB:
            return "lm_half"
        return "full"
    if key == "adaptive":
        inferred = _infer_hbm_gib_for_ac(hbm_gib=hbm_gib, hw_label=hw_label)
        if inferred is not None and inferred >= _AC_ADAPTIVE_OFF_MIN_HBM_GIB:
            return "off"
        if inferred is not None and inferred >= 48.0:
            return "lm_every3"
        if inferred is not None and inferred >= _AC_AUTO_LM_HALF_MIN_HBM_GIB:
            return "lm_half"
        return "full"
    if key == "selective":
        inferred = _infer_hbm_gib_for_ac(hbm_gib=hbm_gib, hw_label=hw_label)
        if inferred is not None and inferred >= _AC_ADAPTIVE_OFF_MIN_HBM_GIB:
            return "lm_every3"
        if inferred is not None and inferred >= _AC_AUTO_LM_HALF_MIN_HBM_GIB:
            return "lm_half"
        return "full"
    if key not in _AC_MODE_FRACS:
        raise ValueError(f"unsupported ac_mode {ac_mode!r}; expected one of {AC_MODES}")
    return key


def estimate_v6e_hbm_gib(
    batch_images: int,
    pack_k: int,
    seq_len: int,
    raw_patches: int,
    n_trainable_params: int = 1_658_000_000,
    n_total_params: int = 1_918_000_000,
    use_activation_checkpointing: bool = True,
    use_bfloat16_moments: bool = True,
    optimizer_name: str = "tpu_muon",
    d_model: int = 2048,
    n_layers: int = 24,
    ac_mode: str | None = None,
    hw_label: str | None = None,
    hbm_gib: float | None = None,
    shared_visual_prefix: bool = False,
    merged_patches: int | None = None,
    prefix_len: int | None = None,
    n_full_attn_layers: int = 6,
    n_sliding_attn_layers: int = 5,
    num_heads: int = 16,
    align_multiple: int = 1,
    fp32_master_weights: bool = False,
    ema_on_gpu: bool = False,
    ema_dtype: str = "fp32",
    use_sandwich_norm: bool = True,
    ema_trainable_only: bool = True,
) -> dict[str, float]:
    """Analytical HBM budget estimate for TPU v6e-1 (32 GiB HBM), v5e-1 (16 GiB), and A100/H100/Blackwell.

    Includes BF16 weights, BF16 grads, optional FP32 master weights (+6.18 GiB, Audit #3 P2-4),
    optional GPU ModelEMA (trainable-only deduplicated +6.18 GiB FP32 / +3.09 GiB BF16, P0-5 + R2-P2-1),
    optimizer moments (1 state for Muon/SGD, 2 for AdamW), and real LFM3-VL-2B LLM + vision activations
    (105.0 KiB/tok/L with use_sandwich_norm=True: 4 RMSNorms/L + SwiGLU + 13 ShortConv + 11 Attn;
    and all 11 full+sliding attention layers' 4D score maps under dense 4D causal tree masks, R2-P1-3).
    """
    bytes_gib = float(1024 ** 3)
    weights_gib = (n_total_params * 2.0) / bytes_gib
    master_fp32_gib = ((n_trainable_params * 4.0) / bytes_gib) if fp32_master_weights else 0.0
    grads_gib = (n_trainable_params * 2.0) / bytes_gib
    ema_bytes_per_param = 2.0 if str(ema_dtype).strip().lower() in ("bf16", "bfloat16", "fp16", "float16") else 4.0
    ema_param_count = n_trainable_params if ema_trainable_only else n_total_params
    ema_gib = ((ema_param_count * ema_bytes_per_param) / bytes_gib) if ema_on_gpu else 0.0
    mom_bytes = 2.0 if use_bfloat16_moments else 4.0
    # Muon stores 1 momentum buffer; AdamW stores 2 (for 1D/conv minority).
    opt_mult = 1.1 if optimizer_name in ("tpu_muon", "polar_normuon", "sgd") else 2.0
    opt_gib = (n_trainable_params * mom_bytes * opt_mult) / bytes_gib + master_fp32_gib

    eff_ac_mode = resolve_ac_mode(use_activation_checkpointing, ac_mode, hbm_gib=hbm_gib, hw_label=hw_label)
    lm_ckpt_frac, vis_ckpt_frac = _AC_MODE_FRACS[eff_ac_mode]
    # P0-12 + R2-P1-3 physics fix: real LFM3-VL-2B uncheckpointed activations (d=2048, inter=7680,
    # 13 ShortConv + 6 full_attn + 5 sliding_attn, use_sandwich_norm=True):
    # SwiGLU (d+4*inter)*2B = 64.0 KiB + 4 sandwich RMSNorms (16.0 KiB) + avg(Attn/ShortConv) (25.0 KiB)
    # = 105.0 KiB/tok/L => lm_mult = 26.25 (vs 24.55 without sandwich norms; old 16.0 undercounted by >53%!).
    unckpt_lm_mult = 26.25 if use_sandwich_norm else 24.55
    lm_mult = 1.25 * lm_ckpt_frac + unckpt_lm_mult * (1.0 - lm_ckpt_frac)
    vis_mult = 4.0 * vis_ckpt_frac + 14.0 * (1.0 - vis_ckpt_frac)

    s_tree: int | None = None
    s_tree_eff: int | None = None
    act_attn_4d_gib = 0.0
    if shared_visual_prefix and int(pack_k) > 1:
        if prefix_len is not None:
            p_len = int(prefix_len)
        elif merged_patches is not None:
            p_len = 2 + int(merged_patches) + 1
        else:
            p_len = 2 + (int(raw_patches) // 4) + 1
        q_len = max(1, int(seq_len) - p_len)
        s_tree = p_len + int(pack_k) * q_len
        if int(align_multiple) > 1:
            s_tree_eff = ((s_tree + int(align_multiple) - 1) // int(align_multiple)) * int(align_multiple)
        else:
            s_tree_eff = s_tree
        tokens = float(batch_images) * float(s_tree_eff)
        # 4D causal tree mask (BF16: B * 1 * S_tree^2 * 2B) + uncheckpointed per-head 4D score maps
        # across BOTH full_attention (6) and sliding_attention (5) layers when dense 4D mask is passed.
        mask_4d_bytes = float(batch_images) * (float(s_tree_eff) ** 2) * 2.0
        n_attn_4d_layers = int(n_full_attn_layers) + int(n_sliding_attn_layers)
        scores_4d_bytes = (
            float(batch_images)
            * float(n_attn_4d_layers)
            * float(num_heads)
            * (float(s_tree_eff) ** 2)
            * 2.0
            * (1.0 - lm_ckpt_frac)
        )
        act_attn_4d_gib = (mask_4d_bytes + scores_4d_bytes) / bytes_gib
    else:
        b_seq = float(batch_images * pack_k)
        tokens = b_seq * float(seq_len)

    act_llm_gib = (tokens * float(d_model) * 2.0 * float(n_layers) * lm_mult) / bytes_gib
    act_vis_gib = (float(batch_images * raw_patches) * 1024.0 * 2.0 * vis_mult) / bytes_gib
    overhead_gib = 1.5
    total_gib = weights_gib + grads_gib + opt_gib + ema_gib + act_llm_gib + act_attn_4d_gib + act_vis_gib + overhead_gib
    out = {
        "weights_gib": round(weights_gib, 2),
        "grads_gib": round(grads_gib, 2),
        "opt_gib": round(opt_gib, 2),
        "act_llm_gib": round(act_llm_gib, 2),
        "act_vis_gib": round(act_vis_gib, 2),
        "overhead_gib": round(overhead_gib, 2),
        "total_gib": round(total_gib, 2),
    }
    if ema_gib > 0.0:
        out["ema_gib"] = round(ema_gib, 2)
    if s_tree is not None and s_tree_eff is not None:
        out["s_tree"] = float(s_tree)
        out["s_tree_eff"] = float(s_tree_eff)
        out["act_attn_4d_gib"] = round(act_attn_4d_gib, 4)
        out["shared_visual_prefix"] = 1.0
    return out


def _get_hbm_stats_gib() -> dict[str, float] | None:
    """Best-effort TPU/CUDA HBM usage snapshot."""
    try:
        if hasattr(torch, "tpu"):
            for fn_name in ("memory_stats", "get_memory_info"):
                fn = getattr(torch.tpu, fn_name, None)
                if callable(fn):
                    res = fn()
                    if isinstance(res, dict):
                        return {k: round(float(v) / (1024**3), 3) for k, v in res.items() if isinstance(v, (int, float))}
        if torch.cuda.is_available():
            return {
                "allocated_gib": round(torch.cuda.memory_allocated() / (1024**3), 3),
                "max_allocated_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "reserved_gib": round(torch.cuda.memory_reserved() / (1024**3), 3),
            }
    except Exception:
        pass
    return None



def _resolve_hw_hbm_policy(hw_label: str) -> tuple[float, bool]:
    """Return (safe_limit_gib, is_tpu) for an explicit hw_label; reject unknown labels."""
    hl = str(hw_label or "").strip().lower()
    if hl == "cpu":
        return _A100_HBM_SAFE_LIMIT_GIB, False
    if hl == "cuda":
        if torch.cuda.is_available():
            return round((torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3)) * 0.90, 1), False
        return _A100_HBM_SAFE_LIMIT_GIB, False
    if "v5e" in hl:
        return _V5E_HBM_SAFE_LIMIT_GIB, True
    if "v6e" in hl:
        return _V6E_HBM_SAFE_LIMIT_GIB, True
    if "a100" in hl:
        if torch.cuda.is_available():
            return round((torch.cuda.get_device_properties(0).total_memory / float(1024 ** 3)) * 0.90, 1), False
        return (72.0 if "80" in hl else _A100_HBM_SAFE_LIMIT_GIB), False
    if "l4" in hl or "rtx4090" in hl or "4090" in hl:
        return 21.6, False
    if "h100" in hl:
        return 72.0, False
    if "rtx_pro_6000" in hl or "pro 6000" in hl or "blackwell" in hl or hl == "g4":
        return 86.4, False
    if "h200" in hl:
        return 126.9, False
    if "b200" in hl:
        return 172.8, False
    raise ValueError(
        f"unsupported hw_label {hw_label!r} for HBM preflight; expected one of "
        "tpu_v5e, tpu_v6e, a100, cuda, l4, rtx4090, h100, h200, b200, rtx_pro_6000, g4, cpu"
    )


def check_stage_a_hbm_budget(
    hw_label: str,
    stage1_preset: str,
    b_s1: int,
    b_s2: int,
    pack_k: int,
    use_ac: bool = True,
    opt_name: str = "tpu_muon",
    use_rlvr_grpo: bool = False,
    ac_mode: str | None = None,
    beta_kl: float = 0.02,
    has_offline_ref: bool = False,
    shared_visual_prefix: bool = False,
    align_multiple: int = 1,
    fp32_master_weights: bool | None = None,
    max_text_tokens: int | None = None,
    ema_on_gpu: bool = False,
    ema_dtype: str = "fp32",
    aepo_dynamic_kl: bool = False,
) -> tuple[bool, dict[str, Any], float]:
    """Exact HBM pre-check for TPU (v5e/v6e) and CUDA GPUs (L4/4090/A100/H100/G4/H200/B200)."""
    limit_gib, is_tpu = _resolve_hw_hbm_policy(hw_label)
    use_fp32_master = ((not is_tpu) or opt_name == "polar_normuon") if fp32_master_weights is None else bool(fp32_master_weights)
    # R2-P1-3 fix: honor aepo_dynamic_kl even when beta_kl == 0.0 (matches train_loop.py need_live_grpo_ref!).
    need_live_ref = bool(
        use_rlvr_grpo and (float(beta_kl) > 0.0 or bool(aepo_dynamic_kl)) and (not has_offline_ref)
    )
    ref_weights_gib = round((1_918_000_000 * 2.0) / float(1024 ** 3), 2) if need_live_ref else 0.0
    hbm_est: dict[str, Any] = {}
    ok = True
    eff_ac_mode = resolve_ac_mode(use_ac, ac_mode, hw_label=hw_label)
    for st, b_img in ((stage1_preset, b_s1), ("stage2", b_s2)):
        g = get_stage_a_v2_geometry(st, max_text_tokens=max_text_tokens)
        hbm = estimate_v6e_hbm_gib(
            batch_images=b_img,
            pack_k=pack_k,
            seq_len=g["seq_len"],
            raw_patches=g["raw_patches"],
            use_activation_checkpointing=use_ac,
            use_bfloat16_moments=True,
            optimizer_name=opt_name,
            ac_mode=eff_ac_mode,
            hw_label=hw_label,
            shared_visual_prefix=bool(shared_visual_prefix),
            merged_patches=g["num_patches"],
            align_multiple=int(align_multiple),
            fp32_master_weights=use_fp32_master,
            ema_on_gpu=bool(ema_on_gpu),
            ema_dtype=str(ema_dtype),
        )
        if ac_mode is not None:
            hbm["ac_mode"] = eff_ac_mode
        hbm["limit_gib"] = limit_gib
        hbm["num_patches"] = int(g["num_patches"])
        if ref_weights_gib > 0.0:
            hbm["ref_weights_gib"] = ref_weights_gib
            hbm["total_gib"] = round(float(hbm["total_gib"]) + ref_weights_gib, 2)
        hbm["fits"] = bool(float(hbm["total_gib"]) <= float(limit_gib))
        if not hbm["fits"]:
            ok = False
        hbm_est[st] = hbm
    return ok, hbm_est, limit_gib


