"""v12 Stage A configuration presets and fail-closed regression invariants.

Encodes every verified hyperparameter and P0/F6/F7/F13 fix from
``docs/V12_60PLUS_BLUEPRINT.md`` Sections 3 & 4 so training/eval scripts can
consume a single audited preset without reintroducing any of the 7 v11 regressions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .aepo_reward import AEPOConfig, TinyRewardConfig
from .data_filter import DataFilterConfig, V12SamplingMixConfig
from .top2_zoom import Top2ZoomConfig

__all__ = [
    "V12SFTConfig",
    "V12GRPOConfig",
    "V12InferenceConfig",
    "V12PipelinePreset",
    "v12_sft_preset",
    "v12_grpo_preset",
    "v12_inference_preset",
    "v12_pipeline_preset",
    "validate_v12_config",
]


@dataclass
class V12SFTConfig:
    """Blueprint Section 3 & 4 SFT preset (G4 96 GiB / H100 80 GiB MFU + hygiene)."""

    stage1_preset: str = "stage1_m1008"
    # Optimization & warm-start hygiene (fixes v11 Bug #3 & #4)
    freeze_backbone_steps: int = 50
    lr_llm: float = 8e-5
    vision_lr_mult: float = 0.25
    lr_head_mult: float = 2.5
    cautious_wd: bool = True
    weight_decay: float = 0.05
    wsd_cooldown_frac: float = 0.15
    wsd_min_lr_scale: float = 0.10
    ema_decay: float = 0.995
    ema_on_gpu: bool = True
    ema_dtype: str = "fp32"

    # Architecture & precision heads (Pillar 3)
    use_subpatch_offset: bool = True
    subpatch_hidden_dim: int = 128
    subpatch_soft_frac: float = 0.30
    subpatch_final_gate_mode: str = "topk"
    subpatch_gate_topk: int = 3
    use_innerzoom_sparse: bool = True
    innerzoom_topk: int = 64
    innerzoom_aux_weight: float = 0.05
    innerzoom_init_gamma_h: float = 0.0
    use_uncertainty_cal: bool = True
    uncertainty_aux_weight: float = 0.10

    # Multi-scale & hard-negative augmentation (fixes v11 Bug #5)
    fovea_warp_prob: float = 0.0
    stage1_m1008_zoom_prob: float = 0.30
    stage1_multiscale_prob: float = 0.25
    hard_neg_prob: float = 0.20

    # Offline native-res teacher KD (Pillar 2 / v12_19)
    teacher_kd_enabled: bool = True
    teacher_kd_lambda_start: float = 0.35
    teacher_kd_lambda_end: float = 0.15
    teacher_kd_tau: float = 1.5

    # Compute / MFU stack (Blueprint Section 4)
    shared_visual_prefix: bool = True
    pack_k: int = 4
    max_text_tokens: int = 32
    spatial_pack: bool = True
    ac_mode: str = "off"
    dynamo_cache_size_limit: int = 64

    # Checkpoint selection metric parity (fixes v11 Bug #1)
    selection_metric: str = "bal_s3_plus_s1"
    selection_bal_s3_weight: float = 0.85
    selection_pro_s1_weight: float = 0.15

    # Data hygiene & capped balanced mix (Pillar 1)
    data_filter: DataFilterConfig = field(default_factory=DataFilterConfig)
    sampling_mix: V12SamplingMixConfig = field(default_factory=V12SamplingMixConfig)


@dataclass
class V12GRPOConfig:
    """Blueprint Section 3.4 & 4 GRPO preset (fixes F6, F7, F13, Bug #3, Bug #7)."""

    stage1_preset: str = "stage1_m1008"
    lr_llm: float = 2e-5
    vision_lr_mult: float = 0.25
    lr_head_mult: float = 2.5
    cautious_wd: bool = True
    wsd_min_lr_scale: float = 0.10

    # Rollout & PPO parameters (fixes v10/v11 ppo_epochs=1 dead clip & ema=0.995 lag)
    group_size: int = 16
    ppo_epochs: int = 2
    ema_decay: float = 0.0
    innerzoom_aux_weight: float = 0.0
    need_live_ref: bool = False
    teacher_kd_lambda: float = 0.10

    # Reward & F6/F7 fixes
    grpo_chained_frac: float = 0.0
    use_tiny_iou_shaper: bool = True
    tiny_iou_on_stage1: bool = True
    tiny_iou_gate_to_tiny: bool = True
    use_gui_g2_reward: bool = True
    stage1_crop_bonus_weight: float = 0.5
    tiny_reward: TinyRewardConfig = field(default_factory=TinyRewardConfig)

    # Multi-scale & hard-negative augmentation kept active in GRPO too
    fovea_warp_prob: float = 0.0
    stage1_m1008_zoom_prob: float = 0.30
    stage1_multiscale_prob: float = 0.25
    hard_neg_prob: float = 0.20

    # Difficulty filtering (POINTS-GUI-G + Blueprint Section 3.4 learning band)
    difficulty_min_pass_rate: float = 0.05
    difficulty_max_pass_rate: float = 0.85
    difficulty_rescue_dist_px: float = 350.0

    # AEPO + dynamic KL (fixes F13 standalone without legacy flag)
    use_aepo_adv_norm: bool = True
    aepo_dynamic_kl: bool = True
    aepo: AEPOConfig = field(default_factory=AEPOConfig)

    # Compute / MFU stack
    shared_visual_prefix: bool = True
    pack_k: int = 4
    max_text_tokens: int = 32
    spatial_pack: bool = True
    ac_mode: str = "off"
    dynamo_cache_size_limit: int = 64

    # Bbox-only sampling mix for GRPO (excludes point-only aguvis/uground)
    sampling_mix: V12SamplingMixConfig = field(
        default_factory=lambda: V12SamplingMixConfig(grpo_exclude_point_only=True)
    )


@dataclass
class V12InferenceConfig:
    """Blueprint Section 3.5 fast resolution- & entropy-gated inference preset."""

    use_local_3x3: bool = True
    use_subpatch_offset: bool = True
    fp32_pixel_norm: bool = True
    top2_zoom: Top2ZoomConfig = field(default_factory=Top2ZoomConfig)


@dataclass
class V12PipelinePreset:
    """Complete Stage A v12 pipeline preset (SFT + GRPO + Inference)."""

    name: str = "stage_a_v12_60plus"
    sft: V12SFTConfig = field(default_factory=V12SFTConfig)
    grpo: V12GRPOConfig = field(default_factory=V12GRPOConfig)
    inference: V12InferenceConfig = field(default_factory=V12InferenceConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def v12_sft_preset(**overrides: Any) -> V12SFTConfig:
    cfg = V12SFTConfig(**overrides)
    validate_v12_config(cfg)
    return cfg


def v12_grpo_preset(**overrides: Any) -> V12GRPOConfig:
    cfg = V12GRPOConfig(**overrides)
    validate_v12_config(cfg)
    return cfg


def v12_inference_preset(**overrides: Any) -> V12InferenceConfig:
    cfg = V12InferenceConfig(**overrides)
    validate_v12_config(cfg)
    return cfg


def v12_pipeline_preset() -> V12PipelinePreset:
    preset = V12PipelinePreset()
    validate_v12_config(preset)
    return preset


def validate_v12_config(
    cfg: V12SFTConfig | V12GRPOConfig | V12InferenceConfig | V12PipelinePreset,
) -> None:
    """Fail-closed validator enforcing every v12 P0/F6/F7/F13/v11-regression invariant."""
    if isinstance(cfg, V12PipelinePreset):
        validate_v12_config(cfg.sft)
        validate_v12_config(cfg.grpo)
        validate_v12_config(cfg.inference)
        return

    if isinstance(cfg, V12SFTConfig):
        if cfg.sampling_mix.max_pack_weight_ratio > 3.0:
            raise ValueError("v12 SFT requires max_pack_weight_ratio <= 3.0 (v11 Bug #2)")
        if cfg.freeze_backbone_steps <= 0 and (cfg.use_subpatch_offset or cfg.use_innerzoom_sparse):
            raise ValueError("v12 SFT with new heads requires freeze_backbone_steps > 0 (v11 Bug #3)")
        if cfg.lr_head_mult < 1.5:
            raise ValueError("v12 SFT requires lr_head_mult >= 1.5 so head/InnerZoom gates train")
        if cfg.stage1_multiscale_prob <= 0.0 or cfg.hard_neg_prob <= 0.0:
            raise ValueError(
                "v12 SFT must keep stage1_multiscale_prob > 0 and hard_neg_prob > 0 (v11 Bug #5)"
            )
        if not cfg.shared_visual_prefix or cfg.pack_k < 4:
            raise ValueError("v12 SFT requires shared_visual_prefix=True and pack_k >= 4 (v11 Bug #6)")
        if abs((cfg.selection_bal_s3_weight + cfg.selection_pro_s1_weight) - 1.0) > 1e-6:
            raise ValueError("selection weights must sum to 1.0")
        return

    if isinstance(cfg, V12GRPOConfig):
        if cfg.aepo.clip_eps_neg < cfg.aepo.clip_eps_pos:
            raise ValueError("AEPO asymmetric clipping requires clip_eps_neg >= clip_eps_pos")
        if not (0.0 <= cfg.difficulty_min_pass_rate < cfg.difficulty_max_pass_rate <= 1.0):
            raise ValueError("invalid difficulty pass-rate bounds")
        if not (0.0 < cfg.lr_llm <= 2e-4):
            raise ValueError(
                f"v12 GRPO requires 0 < lr_llm <= 2e-4 (got {cfg.lr_llm}; "
                "pass --lr-llm 2e-5 or --v12-preset grpo)"
            )
        if cfg.vision_lr_mult < 0.0 or (cfg.lr_llm * cfg.vision_lr_mult) > 1e-4:
            raise ValueError(
                f"v12 GRPO requires vision_lr <= 1e-4 (got {cfg.lr_llm * cfg.vision_lr_mult:.2e}; "
                "pass --lr-llm 2e-5 --vision-lr-mult 0.25)"
            )
        if cfg.sampling_mix.max_pack_weight_ratio > 3.0:
            raise ValueError("v12 GRPO requires max_pack_weight_ratio <= 3.0")
        if not cfg.sampling_mix.grpo_exclude_point_only:
            raise ValueError("v12 GRPO must exclude point-only datasets")
        if cfg.ema_decay != 0.0:
            raise ValueError("v12 GRPO requires ema_decay == 0.0 (v11 Bug #7)")
        if cfg.innerzoom_aux_weight != 0.0:
            raise ValueError("v12 GRPO requires innerzoom_aux_weight == 0.0 (v11 Bug #3)")
        if cfg.use_tiny_iou_shaper and cfg.grpo_chained_frac != 0.0:
            raise ValueError("F7 guard: grpo_chained_frac must be 0.0 when tiny_iou_shaper is active")
        if cfg.use_tiny_iou_shaper and not cfg.tiny_iou_on_stage1:
            raise ValueError("F6 guard: tiny_iou_shaper must be enabled on stage1_m1008")
        if cfg.ppo_epochs < 2:
            raise ValueError("v12 GRPO requires ppo_epochs >= 2 so PPO clipping is active")
        if cfg.group_size < 8:
            raise ValueError("v12 GRPO requires group_size >= 8")
        return

    if isinstance(cfg, V12InferenceConfig):
        tz = cfg.top2_zoom
        if not (0.0 < tz.entropy_thresh < 1.0):
            raise ValueError("entropy_thresh must be in (0, 1)")
        if not (0.0 < tz.peak2_rel_conf_thresh <= 1.0):
            raise ValueError("peak2_rel_conf_thresh must be in (0, 1]")
        if tz.high_res_min_dim < 1000:
            raise ValueError("high_res_min_dim too low")
        return

    raise TypeError(f"unsupported v12 config type: {type(cfg).__name__}")
