"""[Stage 11/12] Regression tests closing R5-P0-1 (ModelEMA persistent=False leak) & R5-P2-1 (_train_run v12 guard).

Verifies:
  (a) `ModelEMA` with BOTH `persistent=True` AND `persistent=False` buffers (including all 6 real
      `LFM3-VL-2B` RoPE `inv_freq`/`original_inv_freq` buffers and `SimCCAuxHead` /
      `CoupledMarginalSimCCHead` `_bins_x`/`_bins_y`) across `ema_dtype` in `("fp32", "bf16")`:
      - persistent buffers ARE tracked, EMA-updated, swapped/restored on `apply_to_modules`, and exported;
      - non-persistent (`persistent=False`) buffers are NEVER tracked, NEVER overwritten or BF16-quantized
        on `apply_to_modules`, and NEVER emitted by `get_state_dict()` or `build_ema_merged_cpu_state_dict()`;
      - defense-in-depth rejects manually injected stale/non-persistent keys in `ema.shadow`/`_tied_aliases`.
  (b) Full BF16 SFT (no autocast) -> FP32 `ModelEMA` -> `build_ema_merged_cpu_state_dict` ->
      `_export_from_cpu_dicts` strict `verify_exact_reload_parity(max_tol=0.0)` + strict
      `load_simcc_aux_head(..., strict=True)` (both `SimCCAuxHead` and `CoupledMarginalSimCCHead`) +
      strict `load_unified_action_heads` round-trip.
  (c) `R5-P2-1` direct `_train_run()` fail-closed v12 config guard rejects unsafe v12 GRPO/SFT configs
      (bad `lr_llm`, `vision_lr_mult`, `max_pack_weight_ratio`, `ema_decay`, etc.) while accepting
      valid v12 configs (all documented `[G4-1]`/`[G4-2]`/`[H100-1]` & `--v12-preset sft|grpo` configs)
      and leaving legacy non-v12 configs completely untouched.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from stage_a import export as stage_a_export, train_loop
import optim_and_losses
import run_v6e_stage_a_v2
import run_v6e_stage_a_v2_pipeline as pipeline_cli
import train_executioner

from tests.audit_6plane_r3_final import _extract_r2_bash_commands, _offline_export_stubs
from tests.audit_6plane_r4_go import _MiniLfm3VL
from tests.audit_6plane_r5_final import _EvalStubProcessor


class _DualPersistenceProbeModule(nn.Module):
    """Module combining trainable params, persistent=True buffers, and LFM3-exact persistent=False RoPE buffers."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=True)
        # Persistent floating-point buffer (MUST be tracked & exported by ModelEMA)
        self.register_buffer("running_scale", torch.full((8,), 1.0, dtype=torch.float32), persistent=True)
        # Persistent integer buffer (non-floating, skipped by ModelEMA but preserved by build_ema_merged_cpu_state_dict)
        self.register_buffer("num_batches_tracked", torch.tensor(7, dtype=torch.long), persistent=True)

        # Exact 6 LFM3-VL-2B persistent=False RoPE inv_freq buffers with high-precision FP32 values
        # that would lose precision if ever quantized to BF16!
        base_inv = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16.0))
        self.language_model = nn.Module()
        self.language_model.rotary_emb = nn.Module()
        for lt, scale in (("full_attention", 1.0), ("sliding_attention", 1.1234567)):
            setattr(
                self.language_model.rotary_emb,
                f"{lt}_inv_freq",
                nn.Buffer((base_inv * scale).clone(), persistent=False),
            )
            setattr(
                self.language_model.rotary_emb,
                f"{lt}_original_inv_freq",
                nn.Buffer((base_inv * (scale + 0.0001234)).clone(), persistent=False),
            )
        self.vision_tower = nn.Module()
        self.vision_tower.rotary_pos_emb = nn.Module()
        self.vision_tower.rotary_pos_emb.inv_freq = nn.Buffer((base_inv * 0.9876543).clone(), persistent=False)
        self.vision_tower.rotary_pos_emb.original_inv_freq = nn.Buffer(
            (base_inv * 0.9876543 + 1e-5).clone(), persistent=False
        )


def _attach_lfm3_rope_buffers(vl: nn.Module) -> list[str]:
    """Attach the exact 6 LFM3-VL-2B persistent=False RoPE buffers to a _MiniLfm3VL instance."""
    base_inv = 1.0 / (10000.0 ** (torch.arange(0, 16, 2, dtype=torch.float32) / 16.0))
    vl.model.language_model.rotary_emb = nn.Module()
    keys: list[str] = []
    for lt, scale in (("full_attention", 1.0), ("sliding_attention", 1.1234567)):
        setattr(
            vl.model.language_model.rotary_emb,
            f"{lt}_inv_freq",
            nn.Buffer((base_inv * scale).clone(), persistent=False),
        )
        setattr(
            vl.model.language_model.rotary_emb,
            f"{lt}_original_inv_freq",
            nn.Buffer((base_inv * (scale + 0.0001234)).clone(), persistent=False),
        )
        keys.append(f"model.language_model.rotary_emb.{lt}_inv_freq")
        keys.append(f"model.language_model.rotary_emb.{lt}_original_inv_freq")
    vl.model.vision_tower.rotary_pos_emb = nn.Module()
    vl.model.vision_tower.rotary_pos_emb.inv_freq = nn.Buffer((base_inv * 0.9876543).clone(), persistent=False)
    vl.model.vision_tower.rotary_pos_emb.original_inv_freq = nn.Buffer(
        (base_inv * 0.9876543 + 1e-5).clone(), persistent=False
    )
    keys.append("model.vision_tower.rotary_pos_emb.inv_freq")
    keys.append("model.vision_tower.rotary_pos_emb.original_inv_freq")
    return keys


@pytest.mark.parametrize("ema_dtype", ("fp32", "bf16"))
def test_r5_p0_1_model_ema_persistent_vs_non_persistent_buffers(ema_dtype: str) -> None:
    """(a) Persistent buffers tracked/exported; persistent=False RoPE + SimCC bins never tracked, quantized, or exported."""
    torch.manual_seed(1101)
    probe = _DualPersistenceProbeModule()
    simcc_plain = optim_and_losses.SimCCAuxHead(d_model=16, n_bins_x=32, n_bins_y=32)
    simcc_coupled = optim_and_losses.CoupledMarginalSimCCHead(d_model=16, n_bins_x=32, n_bins_y=32)

    # Record exact bit-level FP32 values of all 6 RoPE buffers + SimCC _bins_x/_bins_y before EMA
    rope_bufs = {
        "language_model.rotary_emb.full_attention_inv_freq": probe.language_model.rotary_emb.full_attention_inv_freq.clone(),
        "language_model.rotary_emb.full_attention_original_inv_freq": probe.language_model.rotary_emb.full_attention_original_inv_freq.clone(),
        "language_model.rotary_emb.sliding_attention_inv_freq": probe.language_model.rotary_emb.sliding_attention_inv_freq.clone(),
        "language_model.rotary_emb.sliding_attention_original_inv_freq": probe.language_model.rotary_emb.sliding_attention_original_inv_freq.clone(),
        "vision_tower.rotary_pos_emb.inv_freq": probe.vision_tower.rotary_pos_emb.inv_freq.clone(),
        "vision_tower.rotary_pos_emb.original_inv_freq": probe.vision_tower.rotary_pos_emb.original_inv_freq.clone(),
    }
    plain_bins_x_orig = simcc_plain._bins_x.clone()
    plain_bins_y_orig = simcc_plain._bins_y.clone()
    coupled_bins_x_orig = simcc_coupled._bins_x.clone()
    coupled_bins_y_orig = simcc_coupled._bins_y.clone()

    # Confirm the RoPE FP32 values really differ from BF16 round-trip so our non-quantization assertion has teeth
    for k, t in rope_bufs.items():
        assert not torch.equal(t, t.to(torch.bfloat16).to(torch.float32)), f"test sentinel {k} must lose bits in BF16"

    mods = {"probe": probe, "simcc_plain": simcc_plain, "simcc_coupled": simcc_coupled}
    ema = run_v6e_stage_a_v2.ModelEMA(
        mods, decay=0.9, store_device="cpu", warmup=False, store_dtype=ema_dtype
    )

    # 1) __init__ shadow keys: persistent buffer tracked, ALL persistent=False buffers excluded!
    assert "running_scale" in ema.shadow["probe"]
    assert "num_batches_tracked" not in ema.shadow["probe"]  # non-floating
    for k in rope_bufs:
        assert k not in ema.shadow["probe"], f"non-persistent RoPE buffer leaked into shadow: {k}"
        assert k not in ema._tied_aliases["probe"]
    for mname in ("simcc_plain", "simcc_coupled"):
        assert "_bins_x" not in ema.shadow[mname] and "_bins_y" not in ema.shadow[mname]
        assert "_bins_x" not in ema._tied_aliases[mname] and "_bins_y" not in ema._tied_aliases[mname]

    # 2) Mutate live params + persistent buffer -> update() updates persistent buffer & still skips non-persistent!
    with torch.no_grad():
        probe.proj.weight.add_(2.0)
        probe.running_scale.fill_(5.0)
    ema.update(mods)

    expected_scale = 0.9 * 1.0 + 0.1 * 5.0  # 1.4
    assert torch.allclose(ema.shadow["probe"]["running_scale"].float(), torch.full((8,), expected_scale), atol=2e-2)
    for k in rope_bufs:
        assert k not in ema.shadow["probe"]
    for mname in ("simcc_plain", "simcc_coupled"):
        assert "_bins_x" not in ema.shadow[mname] and "_bins_y" not in ema.shadow[mname]

    # 3) apply_to_modules: swaps persistent buffer to EMA value, NEVER touches/quantizes RoPE or SimCC bins!
    with ema.apply_to_modules(mods):
        assert torch.allclose(probe.running_scale.float(), torch.full((8,), expected_scale), atol=2e-2)
        # Bit-exact FP32 preservation during apply_to_modules (even when ema_dtype=="bf16"!)
        assert torch.equal(
            probe.language_model.rotary_emb.full_attention_inv_freq,
            rope_bufs["language_model.rotary_emb.full_attention_inv_freq"],
        )
        assert torch.equal(
            probe.language_model.rotary_emb.full_attention_original_inv_freq,
            rope_bufs["language_model.rotary_emb.full_attention_original_inv_freq"],
        )
        assert torch.equal(
            probe.language_model.rotary_emb.sliding_attention_inv_freq,
            rope_bufs["language_model.rotary_emb.sliding_attention_inv_freq"],
        )
        assert torch.equal(
            probe.language_model.rotary_emb.sliding_attention_original_inv_freq,
            rope_bufs["language_model.rotary_emb.sliding_attention_original_inv_freq"],
        )
        assert torch.equal(
            probe.vision_tower.rotary_pos_emb.inv_freq,
            rope_bufs["vision_tower.rotary_pos_emb.inv_freq"],
        )
        assert torch.equal(
            probe.vision_tower.rotary_pos_emb.original_inv_freq,
            rope_bufs["vision_tower.rotary_pos_emb.original_inv_freq"],
        )
        assert torch.equal(simcc_plain._bins_x, plain_bins_x_orig)
        assert torch.equal(simcc_plain._bins_y, plain_bins_y_orig)
        assert torch.equal(simcc_coupled._bins_x, coupled_bins_x_orig)
        assert torch.equal(simcc_coupled._bins_y, coupled_bins_y_orig)

    # Restored live value after exiting context
    assert torch.allclose(probe.running_scale, torch.full((8,), 5.0), atol=1e-6)

    # 4) get_state_dict() & build_ema_merged_cpu_state_dict() emit persistent keys ONLY (exact state_dict match)
    probe_ema_sd = ema.get_state_dict("probe", dtype=torch.float32)
    assert "running_scale" in probe_ema_sd
    assert torch.allclose(probe_ema_sd["running_scale"], torch.full((8,), expected_scale), atol=2e-2)
    for k in rope_bufs:
        assert k not in probe_ema_sd

    merged_probe_sd = train_loop.build_ema_merged_cpu_state_dict(probe, ema, "probe", dtype=torch.float32)
    assert set(merged_probe_sd.keys()) == set(probe.state_dict().keys())
    assert torch.allclose(merged_probe_sd["running_scale"], torch.full((8,), expected_scale), atol=2e-2)
    assert int(merged_probe_sd["num_batches_tracked"].item()) == 7

    for mname, mod in (("simcc_plain", simcc_plain), ("simcc_coupled", simcc_coupled)):
        ema_sd = ema.get_state_dict(mname, dtype=torch.float16)
        assert "_bins_x" not in ema_sd and "_bins_y" not in ema_sd
        merged_sd = train_loop.build_ema_merged_cpu_state_dict(mod, ema, mname, dtype=torch.float16)
        assert set(merged_sd.keys()) == set(mod.state_dict().keys())
        assert "_bins_x" not in merged_sd and "_bins_y" not in merged_sd

    # 5) Defense-in-depth: even if stale/non-persistent keys are manually injected into shadow/aliases,
    #    both ModelEMA.get_state_dict() AND build_ema_merged_cpu_state_dict() block them!
    ema.shadow["probe"]["vision_tower.rotary_pos_emb.inv_freq"] = torch.zeros(8)
    ema._tied_aliases["probe"]["language_model.rotary_emb.full_attention_inv_freq"] = "running_scale"
    ema.shadow["simcc_coupled"]["_bins_x"] = torch.zeros(32)
    assert "vision_tower.rotary_pos_emb.inv_freq" not in ema.get_state_dict("probe", dtype=torch.float32)
    assert "language_model.rotary_emb.full_attention_inv_freq" not in ema.get_state_dict("probe", dtype=torch.float32)
    assert "_bins_x" not in ema.get_state_dict("simcc_coupled", dtype=torch.float16)
    # Also test apply_to_modules skips stale shadow entry for non-persistent buffer
    with ema.apply_to_modules({"probe": probe}):
        assert torch.equal(
            probe.vision_tower.rotary_pos_emb.inv_freq,
            rope_bufs["vision_tower.rotary_pos_emb.inv_freq"],
        )
    # Also test build_ema_merged_cpu_state_dict defense-in-depth with a malicious tracker returning bogus keys
    class _LeakyEMA:
        def get_state_dict(self, module_name: str, dtype: torch.dtype = torch.float16) -> dict[str, torch.Tensor]:
            return {"_bins_x": torch.zeros(32, dtype=dtype), "bogus_extra_key": torch.ones(1, dtype=dtype)}

    safe_sd = train_loop.build_ema_merged_cpu_state_dict(
        simcc_coupled, _LeakyEMA(), "simcc_coupled", dtype=torch.float16  # type: ignore[arg-type]
    )
    assert set(safe_sd.keys()) == set(simcc_coupled.state_dict().keys())
    assert "_bins_x" not in safe_sd and "bogus_extra_key" not in safe_sd


@pytest.mark.parametrize("simcc_cls", (optim_and_losses.SimCCAuxHead, optim_and_losses.CoupledMarginalSimCCHead))
def test_r5_p0_1_bf16_sft_ema_export_strict_reload_parity_roundtrip(simcc_cls: type[nn.Module]) -> None:
    """(b) Full BF16 SFT -> FP32 EMA -> build_ema_merged_cpu_state_dict -> strict export parity + strict head reloads."""
    assert not torch.is_autocast_enabled()
    torch.manual_seed(1102)

    b_img, pack_k, gh, gw = 2, 2, 4, 4
    num_patches, raw_h, raw_w, t_q = gh * gw, 8, 8, 8
    seq_len = 2 + num_patches + 1 + t_q
    n_q = b_img * pack_k

    ecfg = train_executioner.ExecutionerConfig(
        d_model=32, pointer_dim=16, pointer_num_heads=2, subpatch_hidden=16,
        num_patches_total=num_patches, stage1_h=128, stage1_w=128, chunk_k=1, present_hidden=16,
        innerzoom_enabled=1, innerzoom_rank=8, innerzoom_fuse_hidden=16, innerzoom_gamma_init=0.0,
        use_subpatch_offset=1, subpatch_offset_hidden=16, subpatch_offset_uncertainty=1,
        use_uncertainty_cal=1, uncertainty_hidden_dim=16, uncertainty_query_dim=-1, uncertainty_query_proj_dim=8,
        uncertainty_zero_grad_isolation=1,
    )
    vl = _MiniLfm3VL(vocab_size=64, d_model=32, patch_dim=16, d_vis=24).to(dtype=torch.bfloat16)
    rope_keys = _attach_lfm3_rope_buffers(vl)
    head = train_executioner.ExecutionerActionHeads(ecfg).to(dtype=torch.bfloat16)
    simcc = simcc_cls(d_model=32, n_bins_x=32, n_bins_y=32).to(dtype=torch.bfloat16)
    mh = train_executioner.MotorHistoryEncoder(ecfg.motor_hist_dim, ecfg.d_model).to(dtype=torch.bfloat16)
    vis_kw = train_executioner.precompute_static_vision_kwargs(b_img, raw_h, raw_w, 2, device="cpu")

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

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        pred, slog, _, _ = run_v6e_stage_a_v2.forward_k_packed_bundle(
            vl.model, head, simcc, batch, vis_kw, batch_images=b_img, pack_k=pack_k,
            num_patches=num_patches, grid_hw=(gh, gw), shared_visual_prefix=True,
        )
        l_sft, _ = run_v6e_stage_a_v2.compute_grounding_step_loss_v4(
            pred=pred, batch=batch, loss_fn=loss_fn, grid_h=gh, grid_w=gw,
            action_head=head, simcc_head=simcc, simcc_logits=slog, innerzoom_aux_weight=0.0,
        )
        l_unc, _ = train_executioner.compute_uncertainty_aux_loss(
            pred, batch, (gh, gw), (768, 1344), head.uncertainty_head, weight=0.15
        )
        (l_sft + l_unc).backward()
        run_v6e_stage_a_v2.clear_shared_prefix_specs(vl.model.language_model)
        opt.step()
        ema.update({"base": vl, "head": head, "simcc_head": simcc})

    ema_base_sd = train_loop.build_ema_merged_cpu_state_dict(vl, ema, "base", dtype=torch.bfloat16)
    ema_head_sd = train_loop.build_ema_merged_cpu_state_dict(head, ema, "head", dtype=torch.float16)
    ema_simcc_sd = train_loop.build_ema_merged_cpu_state_dict(simcc, ema, "simcc_head", dtype=torch.float16)

    for rk in rope_keys:
        assert rk not in ema_base_sd
    assert "_bins_x" not in ema_simcc_sd and "_bins_y" not in ema_simcc_sd
    assert set(ema_base_sd.keys()) == set(vl.state_dict().keys())
    assert set(ema_head_sd.keys()) == set(head.state_dict().keys())
    assert set(ema_simcc_sd.keys()) == set(simcc.state_dict().keys())

    # Simulate exact HF from_pretrained reload (persistent-only keys) + strict verify_exact_reload_parity(max_tol=0.0)
    reloaded_vl = copy.deepcopy(vl)
    reloaded_vl.load_state_dict(ema_base_sd, strict=True)
    parity = stage_a_export.verify_exact_reload_parity(ema_base_sd, reloaded_vl.state_dict(), max_tol=0.0)
    assert parity["passed"] is True and parity["max_abs_diff"] == 0.0

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "merged_strict_stage11"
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
                meta={"stage": "11_ema_persistent"},
            )
            assert rep_exp["reload_parity"]["passed"] is True
            assert rep_exp["reload_parity"]["max_abs_diff"] == 0.0

            hcfg_disk = json.loads((out_dir / "head_config.json").read_text(encoding="utf-8"))
            ecfg_rel = train_executioner.load_executioner_config_from_head_config(hcfg_disk)

            class _StrictBundle(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.motor_hist_enc = train_executioner.MotorHistoryEncoder(
                        ecfg_rel.motor_hist_dim, ecfg_rel.d_model
                    ).to(dtype=torch.bfloat16)
                    self.head_step1 = train_executioner.ExecutionerActionHeads(ecfg_rel).to(dtype=torch.bfloat16)

            strict_b = _StrictBundle().eval()
            train_executioner.load_unified_action_heads(
                strict_b, out_dir / "action_heads.fp16.safetensors", torch.device("cpu")
            )
            simcc_rel = optim_and_losses.load_simcc_aux_head(
                out_dir / "simcc_aux_head.fp16.pt",
                d_model=ecfg_rel.d_model,
                device="cpu",
                dtype=torch.bfloat16,
                n_bins_x=32,
                n_bins_y=32,
            )
            assert type(simcc_rel) is simcc_cls


def _call_train_run_guard_probe(cfg: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """Call real `_train_run` directly on an HBM-capped `a100` target so valid configs return `skipped_hbm`."""
    return train_loop._train_run(
        name="r5_p2_1_probe",
        cfg=cfg,
        packs=[],
        micro_val_items=[],
        img_store={},
        processor=None,
        device=torch.device("cpu"),
        peak_tflops=312.0,
        hw_label="a100",
        wall_clock_s=10.0,
        eval_every_s=10.0,
        out_dir=tmp_path,
        decode_workers=1,
        seed=0,
    )


def _base_v12_grpo_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "stage1_preset": "stage1_m1008",
        "stage1_batch_images": 8,
        "stage2_batch_images": 16,
        "pack_k": 4,
        "grad_accum": 16,
        "activation_checkpointing": False,
        "ac_mode": "off",
        "optimizer": "tpu_muon",
        "rho1_mode": "robust_trim",
        "use_simcc": True,
        "shared_visual_prefix": True,
        "max_text_tokens": 32,
        "rlvr_grpo": True,
        "v12_preset": "grpo",
        "lr_llm": 2e-5,
        "vision_lr_mult": 0.25,
        "lr_head_mult": 2.5,
        "ema_decay": 0.0,
        "max_pack_weight_ratio": 3.0,
        "grpo_group_size": 16,
        "grpo_ppo_epochs": 2,
        "grpo_chained_frac": 0.0,
        "grpo_innerzoom_aux_weight": 0.0,
        "grpo_use_tiny_iou_shaper": True,
        "grpo_use_aepo_adv_norm": True,
        "grpo_aepo_dynamic_kl": True,
        "grpo_aepo_eps_pos": 0.20,
        "grpo_aepo_eps_neg": 0.28,
        "grpo_min_p_hit": 0.05,
        "grpo_max_p_hit": 0.85,
    }
    cfg.update(overrides)
    return cfg


def _base_v12_sft_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "stage1_preset": "stage1_m1008",
        "stage1_batch_images": 8,
        "stage2_batch_images": 16,
        "pack_k": 4,
        "grad_accum": 16,
        "activation_checkpointing": False,
        "ac_mode": "off",
        "optimizer": "tpu_muon",
        "rho1_mode": "robust_trim",
        "use_simcc": True,
        "shared_visual_prefix": True,
        "max_text_tokens": 32,
        "rlvr_grpo": False,
        "v12_preset": "sft",
        "freeze_backbone_steps": 50,
        "lr_llm": 5e-5,
        "vision_lr_mult": 0.5,
        "lr_head_mult": 4.0,
        "ema_decay": 0.995,
        "max_pack_weight_ratio": 3.0,
        "use_subpatch_offset": 1,
        "use_uncertainty_cal": 1,
        "stage1_multiscale_prob": 0.25,
        "hard_neg_prob": 0.20,
    }
    cfg.update(overrides)
    return cfg


def test_r5_p2_1_train_run_direct_v12_config_guard(tmp_path: Path) -> None:
    """(c) Direct `_train_run` rejects unsafe v12 configs fail-closed, accepts valid v12 & legacy non-v12 configs."""
    # 1) Unsafe v12 GRPO configs rejected fail-closed directly inside `_train_run`
    bad_grpo_cases = [
        (_base_v12_grpo_cfg(lr_llm=1e-3), "lr_llm"),
        ({k: v for k, v in _base_v12_grpo_cfg().items() if k != "lr_llm"}, "lr_llm"),
        (_base_v12_grpo_cfg(lr_llm=2e-4, vision_lr_mult=1.0), "vision_lr"),
        (_base_v12_grpo_cfg(vision_lr_mult=-0.1), "vision_lr"),
        (_base_v12_grpo_cfg(max_pack_weight_ratio=None), "max_pack_weight_ratio"),
        (_base_v12_grpo_cfg(max_pack_weight_ratio=5.0), "max_pack_weight_ratio"),
        (_base_v12_grpo_cfg(ema_decay=0.995), "ema_decay"),
        (_base_v12_grpo_cfg(grpo_ppo_epochs=1), "ppo_epochs"),
        (_base_v12_grpo_cfg(grpo_aepo_eps_pos=0.30, grpo_aepo_eps_neg=0.20), "clip_eps_neg"),
        (_base_v12_grpo_cfg(rlvr_grpo=False), "rlvr_grpo"),
        # Also catches direct callers with v12_preset="none" when v12 GRPO AEPO flags are active
        (_base_v12_grpo_cfg(v12_preset="none", lr_llm=1e-3), "lr_llm"),
        (_base_v12_grpo_cfg(v12_preset="none", ema_decay=0.995), "ema_decay"),
    ]
    for bad_cfg, pat in bad_grpo_cases:
        with pytest.raises(ValueError, match=pat):
            _call_train_run_guard_probe(bad_cfg, tmp_path)

    # 2) Unsafe v12 SFT configs rejected fail-closed directly inside `_train_run`
    bad_sft_cases = [
        (_base_v12_sft_cfg(lr_llm=1e-3), "lr_llm"),
        ({k: v for k, v in _base_v12_sft_cfg().items() if k != "lr_llm"}, "lr_llm"),
        (_base_v12_sft_cfg(lr_llm=2e-4, vision_lr_mult=1.0), "vision_lr"),
        (_base_v12_sft_cfg(max_pack_weight_ratio=None), "max_pack_weight_ratio"),
        (_base_v12_sft_cfg(max_pack_weight_ratio=4.5), "max_pack_weight_ratio"),
        (_base_v12_sft_cfg(ema_decay=1.0), "ema_decay"),
        (_base_v12_sft_cfg(ema_decay=-0.01), "ema_decay"),
        (_base_v12_sft_cfg(lr_head_mult=1.0), "lr_head_mult"),
        (_base_v12_sft_cfg(v12_preset="none", lr_llm=1e-3), "lr_llm"),
        (_base_v12_sft_cfg(v12_preset="none", max_pack_weight_ratio=None), "max_pack_weight_ratio"),
    ]
    for bad_cfg, pat in bad_sft_cases:
        with pytest.raises(ValueError, match=pat):
            _call_train_run_guard_probe(bad_cfg, tmp_path)

    # 3) Valid v12 GRPO & SFT configs accepted directly by `_train_run` (reaches HBM check -> skipped_hbm)
    assert _call_train_run_guard_probe(_base_v12_grpo_cfg(), tmp_path)["status"] == "skipped_hbm"
    assert _call_train_run_guard_probe(_base_v12_sft_cfg(), tmp_path)["status"] == "skipped_hbm"

    # Also verify EVERY documented launch command ([G4-1], [G4-2], [H100-1]) + --v12-preset sft|grpo passes!
    train_cmds, _ = _extract_r2_bash_commands()
    for cmd in train_cmds:
        ns = pipeline_cli.parse_pipeline_args(cmd[2:])
        _, w_cfg = pipeline_cli.resolve_winner_config(ns, summary={})
        # Clear offline ref path so probe doesn't look for /content/... on local CPU box
        w_cfg_probe = dict(w_cfg, grpo_ref_logits_path=None)
        assert _call_train_run_guard_probe(w_cfg_probe, tmp_path)["status"] == "skipped_hbm"

    for preset_name in ("sft", "grpo"):
        ns_p = pipeline_cli.parse_pipeline_args(["--stage", "train", "--skip-sweep", "--batch-candidates", "8:16:noac", "--v12-preset", preset_name])
        _, w_cfg_p = pipeline_cli.resolve_winner_config(ns_p, summary={})
        assert _call_train_run_guard_probe(w_cfg_p, tmp_path)["status"] == "skipped_hbm"

    # 4) Legacy non-v12 configs (SFT and GRPO) remain completely untouched!
    legacy_sft_cfg = {
        "stage1_preset": "stage1_m1008",
        "stage1_batch_images": 8,
        "stage2_batch_images": 16,
        "pack_k": 4,
        "grad_accum": 16,
        "activation_checkpointing": False,
        "ac_mode": "off",
        "optimizer": "tpu_muon",
        "rho1_mode": "robust_trim",
        "use_simcc": True,
        "lr_llm": 1e-3,
        "vision_lr_mult": 0.35,
        "ema_decay": 0.995,
        "max_pack_weight_ratio": None,
        "rlvr_grpo": False,
    }
    legacy_grpo_cfg = dict(
        legacy_sft_cfg,
        rlvr_grpo=True,
        grpo_ppo_epochs=1,
        grpo_group_size=4,
        grpo_use_aepo_adv_norm=False,
        grpo_aepo_dynamic_kl=False,
        grpo_use_tiny_iou_shaper=False,
    )
    assert _call_train_run_guard_probe(legacy_sft_cfg, tmp_path)["status"] == "skipped_hbm"
    assert _call_train_run_guard_probe(legacy_grpo_cfg, tmp_path)["status"] == "skipped_hbm"
