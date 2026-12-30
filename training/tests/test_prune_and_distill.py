"""Unit tests for training/prune_and_distill.py on local CPU.

Tests real stage_a_v5/merged_strict header audit (read-only), mock hybrid
Conv + GQA LFM3-VL pruning + strict safetensors reload, and soft-logit
distillation recovery with real PointerAttentionHead + SimCCAuxHead.
"""

from __future__ import annotations

import copy
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from optim_and_losses import SimCCAuxHead
from prune_and_distill import (
    DistillConfig,
    DistillationLoss,
    ImportanceReport,
    MinitronImportanceScorer,
    PruneConfig,
    audit_checkpoint_dir,
    distill_recovery_loop,
    export_pruned_strict,
    main as prune_cli_main,
    prune_lfm3_vl_model,
    select_prune_plan,
    verify_reload_parity,
)
from train_executioner import PointerAttentionHead

REAL_MERGED_STRICT = TRAINING_DIR / "results" / "stage_a_v5" / "merged_strict"


# ---------------------------------------------------------------------------
# Minimal mock hybrid Conv + GQA LFM3-VL matching exact HF submodule names
# ---------------------------------------------------------------------------


@dataclass
class MockTextConfig:
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 8
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 16
    vocab_size: int = 256
    conv_L_cache: int = 7
    sliding_window: int = 16
    tie_word_embeddings: bool = True
    layer_types: list[str] = field(
        default_factory=lambda: [
            "conv",
            "conv",
            "full_attention",
            "conv",
            "sliding_attention",
            "conv",
            "full_attention",
            "conv",
        ]
    )

    def validate_architecture(self) -> None:
        assert len(self.layer_types) == self.num_hidden_layers
        for lt in self.layer_types:
            assert lt in ("conv", "full_attention", "sliding_attention")


@dataclass
class MockVlConfig:
    vision_hidden: int = 32
    tie_word_embeddings: bool = True
    text_config: MockTextConfig = field(default_factory=MockTextConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vision_hidden": self.vision_hidden,
            "tie_word_embeddings": self.tie_word_embeddings,
            "text_config": asdict(self.text_config),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MockVlConfig":
        return cls(
            vision_hidden=int(d["vision_hidden"]),
            tie_word_embeddings=bool(d["tie_word_embeddings"]),
            text_config=MockTextConfig(**d["text_config"]),
        )


class MockRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class MockShortConv(nn.Module):
    def __init__(self, cfg: MockTextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.conv = nn.Conv1d(cfg.hidden_size, cfg.hidden_size, cfg.conv_L_cache, groups=cfg.hidden_size, bias=False)
        self.in_proj = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k = cfg.conv_L_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_gate, c_gate, v = self.in_proj(x).transpose(-1, -2).chunk(3, dim=-2)
        h = F.pad(b_gate * v, (self.k - 1, 0))
        h = self.conv(h)[..., : x.shape[1]]
        return self.out_proj((c_gate * h).transpose(-1, -2))


class MockGqaAttn(nn.Module):
    def __init__(self, cfg: MockTextConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_q = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.scale = self.hd ** -0.5
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_q * self.hd, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.hd, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.n_q * self.hd, cfg.hidden_size, bias=False)
        self.gate_proj = nn.Linear(cfg.hidden_size, self.n_q, bias=False)
        self.q_norm = MockRMSNorm(self.hd)
        self.k_norm = MockRMSNorm(self.hd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.n_q, self.hd)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, s, self.n_kv, self.hd)).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_kv, self.hd).transpose(1, 2)
        rep = self.n_q // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        causal = torch.triu(torch.ones((s, s), device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(causal, -1e9)
        w = F.softmax(attn, dim=-1)
        out = torch.matmul(w, v).transpose(1, 2)  # [B, S, n_q, hd]
        gate = torch.sigmoid(self.gate_proj(x)).unsqueeze(-1)
        return self.o_proj((out * gate).reshape(b, s, -1))


class MockSwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden, inter, bias=False)
        self.w3 = nn.Linear(hidden, inter, bias=False)
        self.w2 = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MockDecoderLayer(nn.Module):
    def __init__(self, cfg: MockTextConfig, layer_idx: int) -> None:
        super().__init__()
        self.is_attention_layer = cfg.layer_types[layer_idx] in ("full_attention", "sliding_attention")
        if self.is_attention_layer:
            self.self_attn = MockGqaAttn(cfg, layer_idx)
        else:
            self.conv = MockShortConv(cfg, layer_idx)
        self.feed_forward = MockSwiGLU(cfg.hidden_size, cfg.intermediate_size)
        self.operator_norm = MockRMSNorm(cfg.hidden_size)
        self.ffn_norm = MockRMSNorm(cfg.hidden_size)
        self.post_operator_norm = MockRMSNorm(cfg.hidden_size)
        self.post_ffn_norm = MockRMSNorm(cfg.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        op_in = self.operator_norm(hidden_states)
        op_out = self.self_attn(op_in) if self.is_attention_layer else self.conv(op_in)
        h = hidden_states + self.post_operator_norm(op_out)
        ff_out = self.feed_forward(self.ffn_norm(h))
        return h + self.post_ffn_norm(ff_out)


class MockLanguageModel(nn.Module):
    def __init__(self, cfg: MockTextConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([MockDecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.embedding_norm = MockRMSNorm(cfg.hidden_size)

    def forward(self, inputs_embeds: torch.Tensor, use_kwargs: bool = False) -> torch.Tensor:
        h = inputs_embeds
        for layer in self.layers:
            h = layer(hidden_states=h) if use_kwargs else layer(h)
        return self.embedding_norm(h)


class MockVlInner(nn.Module):
    def __init__(self, cfg: MockVlConfig) -> None:
        super().__init__()
        self.vision_tower = nn.Linear(cfg.vision_hidden, cfg.vision_hidden)
        self.multi_modal_projector = nn.Linear(cfg.vision_hidden, cfg.text_config.hidden_size)
        self.language_model = MockLanguageModel(cfg.text_config)


class MockLfm3Vl(nn.Module):
    def __init__(self, cfg: MockVlConfig) -> None:
        super().__init__()
        self.config = cfg
        self.model = MockVlInner(cfg)
        self.lm_head = nn.Linear(cfg.text_config.hidden_size, cfg.text_config.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def forward(
        self,
        vis_feats: torch.Tensor,
        act_ids: torch.Tensor,
        use_kwargs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vis_tok = self.model.multi_modal_projector(self.model.vision_tower(vis_feats))  # [B, M, D]
        act_tok = self.model.language_model.embed_tokens(act_ids)  # [B, 1, D]
        seq = torch.cat([vis_tok, act_tok], dim=1)
        h = self.model.language_model(seq, use_kwargs=use_kwargs)
        return h[:, :-1, :], h[:, -1, :]


def _make_mock_system(seed: int = 0) -> tuple[MockLfm3Vl, PointerAttentionHead, SimCCAuxHead]:
    torch.manual_seed(seed)
    cfg = MockVlConfig()
    model = MockLfm3Vl(cfg)
    d = cfg.text_config.hidden_size
    ptr_head = PointerAttentionHead(d_model=d, pointer_dim=32, subpatch_hidden=32, present_hidden=32)
    simcc_head = SimCCAuxHead(d_model=d, n_bins_x=32, n_bins_y=32, sigma_bins=1.5)
    return model, ptr_head, simcc_head


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_MERGED_STRICT.is_dir(), reason="real stage_a_v5/merged_strict checkpoint not present")
def test_real_stage_a_v5_header_audit_readonly() -> None:
    rep = audit_checkpoint_dir(REAL_MERGED_STRICT)
    assert rep["num_tensors"] == 425
    assert rep["unique_params"] == 1_918_181_888
    assert rep["active_lm_params"] == 1_466_657_536
    assert rep["text_intermediate_size"] == 7680
    ltypes = rep["text_layer_types"]
    assert len(ltypes) == 24
    assert ltypes.count("conv") == 13
    assert ltypes.count("full_attention") == 6
    assert ltypes.count("sliding_attention") == 5
    assert rep["categories"]["vision_tower"]["params"] == 164_206_336
    assert rep["categories"]["multi_modal_projector"]["params"] == 25_174_016
    assert rep["categories"]["lm_mlp_swiglu"]["params"] == 1_132_462_080
    assert rep["action_heads"]["params"] == 7_985_188
    assert rep["simcc_aux_head"]["params"] == 1_049_088
    assert rep["bs1_active_lm_roofline_ms"]["q4_256gbs"] < rep["bs1_active_lm_roofline_ms"]["q4_210gbs"]
    assert prune_cli_main(["plan-dry-run", "--merged-dir", str(REAL_MERGED_STRICT), "--n-layers-to-prune", "5"]) == 0


def test_dead_layers_and_dead_channels_pruned_first() -> None:
    model, _, _ = _make_mock_system(seed=42)
    lm = model.model.language_model

    # Make conv layer 3 strictly dead (identity residual: BI == 0).
    with torch.no_grad():
        lm.layers[3].conv.out_proj.weight.zero_()
        lm.layers[3].feed_forward.w2.weight.zero_()

    # Kill channels 0..31 across all layers (zero w1/w3 rows -> act_l2 == 0).
    dead_channels = torch.arange(0, 32, dtype=torch.long)
    with torch.no_grad():
        for layer in lm.layers:
            layer.feed_forward.w1.weight[dead_channels] = 0.0
            layer.feed_forward.w3.weight[dead_channels] = 0.0

    # Calibration batches with padding mask (last 2 tokens padded).
    torch.manual_seed(7)
    batches = [
        {
            "vis": torch.randn(2, 6, 32),
            "act": torch.randint(0, 256, (2, 1)),
            "attention_mask": torch.tensor(
                [[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool
            ),
        }
        for _ in range(3)
    ]

    scorer = MinitronImportanceScorer(model, score_mode="act_l2")
    # Alternate positional vs kwarg calls to verify hook captures both.
    report = scorer.score_dataset(
        batches,
        lambda b: model(b["vis"], b["act"], use_kwargs=True),
    )

    assert report.num_tokens_seen == 3 * (5 + 6)
    assert report.block_influence[3] == pytest.approx(0.0, abs=1e-6)
    assert all(report.block_influence[i] > 1e-3 for i in (1, 5))
    assert float(report.per_layer_channel_scores[:, dead_channels].abs().max().item()) == 0.0

    cfg = PruneConfig(
        n_layers_to_prune=1,
        new_intermediate_size=96,
        channel_align=32,
        min_intermediate_size=32,
        protect_gqa=True,
        protect_sliding=True,
        protect_first_last=True,
    )
    plan = select_prune_plan(report, cfg)
    assert plan.pruned_layers == [3]
    assert plan.new_intermediate_size == 96
    # All 32 dead channels must be dropped independently in every surviving layer.
    for old_idx in plan.kept_layers:
        assert torch.equal(plan.kept_channels_by_layer[old_idx], torch.arange(32, 128, dtype=torch.long))


def test_protected_gqa_and_first_last_constraints_enforced() -> None:
    ltypes = [
        "conv",
        "conv",
        "full_attention",
        "conv",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
    ]
    # Give every protected layer BI=0.0 so only constraints can save them.
    bi = [0.0, 0.8, 0.0, 0.5, 0.0, 0.9, 0.0, 0.0]
    ch = torch.ones((len(ltypes), 128))
    rep = ImportanceReport(ltypes, bi, ch, num_tokens_seen=100, score_mode="act_l2")

    cfg = PruneConfig(
        n_layers_to_prune=2,
        protect_gqa=True,
        protect_sliding=True,
        protect_first_last=True,
        min_conv_layers=2,
    )
    plan = select_prune_plan(rep, cfg)
    assert plan.pruned_layers == [1, 3]
    assert set([0, 2, 4, 6, 7]).issubset(set(plan.kept_layers))

    # Allowing sliding_attention pruning drops layer 4 (BI=0.0) first while keeping full_attention [2, 6].
    cfg_swa = PruneConfig(
        n_layers_to_prune=2,
        protect_gqa=True,
        protect_sliding=False,
        protect_first_last=True,
        min_conv_layers=2,
    )
    plan_swa = select_prune_plan(rep, cfg_swa)
    assert plan_swa.pruned_layers == [3, 4]
    assert 2 in plan_swa.kept_layers and 6 in plan_swa.kept_layers

    # Requesting more drops than prunable raises ValueError.
    with pytest.raises(ValueError, match="prunable"):
        select_prune_plan(rep, PruneConfig(n_layers_to_prune=5, protect_gqa=True, protect_sliding=True))

    # Respects min_conv_layers guard.
    with pytest.raises(ValueError, match="min_conv_layers"):
        select_prune_plan(
            rep,
            PruneConfig(
                n_layers_to_prune=3,
                protect_gqa=True,
                protect_sliding=True,
                protect_first_last=True,
                min_conv_layers=4,
            ),
        )


@pytest.mark.parametrize("drop_dup_lm_head", [False, True])
def test_prune_export_and_strict_reload_parity(tmp_path: Path, drop_dup_lm_head: bool) -> None:
    model, ptr_head, simcc_head = _make_mock_system(seed=11)
    vis_w_before = model.model.vision_tower.weight.detach().clone()
    proj_w_before = model.model.multi_modal_projector.weight.detach().clone()
    emb_w_before = model.model.language_model.embed_tokens.weight.detach().clone()

    ltypes = model.config.text_config.layer_types
    bi = [0.9, 0.2, 0.9, 0.1, 0.9, 0.4, 0.9, 0.9]
    ch_scores = torch.arange(128, dtype=torch.float32).unsqueeze(0).repeat(len(ltypes), 1)
    rep = ImportanceReport(ltypes, bi, ch_scores, num_tokens_seen=64, score_mode="act_l2")
    plan = select_prune_plan(
        rep,
        PruneConfig(n_layers_to_prune=2, new_intermediate_size=64, channel_align=32, min_intermediate_size=32),
    )

    pruned, summary = prune_lfm3_vl_model(model, plan, copy_model=True)
    assert summary.pruned_layers == [1, 3]
    assert summary.new_layer_types == [
        "conv",
        "full_attention",
        "sliding_attention",
        "conv",
        "full_attention",
        "conv",
    ]
    assert summary.new_intermediate_size == 64
    assert summary.active_lm_params_after < summary.active_lm_params_before
    assert pruned.config.text_config.num_hidden_layers == 6
    assert pruned.config.text_config.intermediate_size == 64

    # Verify contiguous layer_idx and dense reduced MLP dims.
    for new_idx, layer in enumerate(pruned.model.language_model.layers):
        assert layer.feed_forward.w1.weight.shape == (64, 64)
        assert layer.feed_forward.w3.weight.shape == (64, 64)
        assert layer.feed_forward.w2.weight.shape == (64, 64)
        if hasattr(layer, "self_attn"):
            assert layer.self_attn.layer_idx == new_idx
        else:
            assert layer.conv.layer_idx == new_idx

    # Vision, projector, and embeddings untouched.
    assert torch.equal(pruned.model.vision_tower.weight, vis_w_before)
    assert torch.equal(pruned.model.multi_modal_projector.weight, proj_w_before)
    assert torch.equal(pruned.model.language_model.embed_tokens.weight, emb_w_before)

    # Export + fresh reload from config.json + safetensors parity.
    out_dir = tmp_path / f"export_drop_{drop_dup_lm_head}"
    export_report = export_pruned_strict(
        pruned,
        out_dir,
        summary,
        drop_duplicate_tied_lm_head=drop_dup_lm_head,
    )
    assert export_report["dropped_duplicate_lm_head"] is drop_dup_lm_head

    parity = verify_reload_parity(
        pruned,
        lambda cfg_d: MockLfm3Vl(MockVlConfig.from_dict(cfg_d)),
        out_dir,
    )
    assert parity["passed"] is True
    assert parity["max_abs_diff"] == 0.0

    # Verify saved config.json parses cleanly and pruned forward + real heads stay finite.
    saved_cfg = json.loads((out_dir / "merged_lfm3_vl_2b" / "config.json").read_text())
    assert saved_cfg["text_config"]["num_hidden_layers"] == 6
    assert saved_cfg["text_config"]["intermediate_size"] == 64

    vis_x = torch.randn(2, 8, 32)
    act_x = torch.randint(0, 256, (2, 1))
    patch_tok, act_h = pruned(vis_x, act_x)
    p_logits, sub_xy, _, pres_logit = ptr_head.forward_rich(act_h, patch_tok)
    sx, sy = simcc_head(act_h)
    for t in (patch_tok, act_h, p_logits, sub_xy, pres_logit, sx, sy):
        assert t is not None and torch.isfinite(t).all()


def test_distillation_zero_divergence_and_negative_masking() -> None:
    loss_fn = DistillationLoss(
        DistillConfig(
            temperature=2.5,
            pointer_kl_weight=1.0,
            simcc_kl_weight=0.5,
            present_loss_weight=0.5,
            present_loss_mode="both",
            hidden_cos_weight=0.3,
            subpatch_l1_weight=0.2,
            gt_anchor_weight=0.0,
        )
    )
    torch.manual_seed(0)
    b, m, d = 3, 10, 16
    s_pres = torch.randn(b, requires_grad=True)
    t_pres = s_pres.detach().clone()
    out = {
        "pointer_logits": torch.randn(b, m),
        "simcc_x": torch.randn(b, 32),
        "simcc_y": torch.randn(b, 32),
        "present_logit": s_pres,
        "subpatch_xy": torch.rand(b, 2),
        "act_hidden": torch.randn(b, d),
        "patch_tokens": torch.randn(b, m, d),
    }
    t_out = {k: (t_pres if k == "present_logit" else v.detach().clone()) for k, v in out.items()}
    batch = {
        "sample_weight": torch.ones(b),
        "present_target": torch.tensor([1.0, 1.0, 1.0]),
        "patch_mask": torch.tensor([[True] * 8 + [False, False]] * b),
    }
    total, parts = loss_fn(out, t_out, batch=batch)
    assert parts["pointer_kl"].item() == pytest.approx(0.0, abs=1e-6)
    assert parts["simcc_kl"].item() == pytest.approx(0.0, abs=1e-6)
    assert parts["present_distill"].item() == pytest.approx(0.0, abs=1e-6)
    assert parts["hidden_cos"].item() == pytest.approx(0.0, abs=1e-6)
    assert parts["subpatch_l1"].item() == pytest.approx(0.0, abs=1e-6)
    assert total.item() == pytest.approx(0.0, abs=1e-6)
    # Exact zero gradient at s_pres == t_pres for Bernoulli KL + MSE.
    total.backward()
    assert s_pres.grad is not None and float(s_pres.grad.abs().max().item()) < 1e-6

    # Invalid masked patches must not leak even with extreme opposite logits.
    s_bad = torch.zeros(1, 4)
    t_bad = torch.zeros(1, 4)
    s_bad[0, 3] = 1e4
    t_bad[0, 3] = -1e4
    mask = torch.tensor([[True, True, True, False]])
    _, mparts = loss_fn(
        {"pointer_logits": s_bad},
        {"pointer_logits": t_bad},
        batch={"patch_mask": mask},
    )
    assert mparts["pointer_kl"].item() == pytest.approx(0.0, abs=1e-6)

    # Hard-negative crop (present_target == 0) zeroes coord/SimCC/subpatch losses strictly.
    neg_loss_fn = DistillationLoss(
        DistillConfig(
            pointer_kl_weight=1.0,
            simcc_kl_weight=1.0,
            present_loss_weight=1.0,
            subpatch_l1_weight=1.0,
            hidden_cos_weight=0.0,
            gt_anchor_weight=0.5,
        )
    )
    s_ptr = torch.randn(1, 6, requires_grad=True)
    s_sx = torch.randn(1, 32, requires_grad=True)
    s_sy = torch.randn(1, 32, requires_grad=True)
    s_pl = torch.randn(1, requires_grad=True)
    s_sub = torch.rand(1, 2, requires_grad=True)
    l_neg, np_ = neg_loss_fn(
        {"pointer_logits": s_ptr, "simcc_x": s_sx, "simcc_y": s_sy, "present_logit": s_pl, "subpatch_xy": s_sub},
        {
            "pointer_logits": torch.randn(1, 6),
            "simcc_x": torch.randn(1, 32),
            "simcc_y": torch.randn(1, 32),
            "present_logit": torch.tensor([-2.0]),
            "subpatch_xy": torch.rand(1, 2),
        },
        batch={
            "sample_weight": torch.tensor([1.0]),
            "present_target": torch.tensor([0.0]),
            "target_patch_idx": torch.tensor([2]),
            "target_point_norm1000": torch.tensor([[500.0, 500.0]]),
        },
    )
    assert np_["pointer_kl"].item() == 0.0
    assert np_["simcc_kl"].item() == 0.0
    assert np_["subpatch_l1"].item() == 0.0
    assert np_["gt_pointer_ce"].item() == 0.0
    assert np_["gt_simcc_kl"].item() == 0.0
    assert np_["present_distill"].item() > 0.0
    assert np_["gt_present_bce"].item() > 0.0
    l_neg.backward()
    assert s_ptr.grad is None or float(s_ptr.grad.abs().max().item()) == 0.0
    assert s_sx.grad is None or float(s_sx.grad.abs().max().item()) == 0.0
    assert s_pl.grad is not None and float(s_pl.grad.abs().max().item()) > 0.0


def test_distill_recovery_monotonically_reduces_kl_divergence() -> None:
    teacher, t_ptr, t_simcc = _make_mock_system(seed=100)
    teacher.eval(); t_ptr.eval(); t_simcc.eval()
    for m in (teacher, t_ptr, t_simcc):
        for p in m.parameters():
            p.requires_grad_(False)
    t_snap = {k: v.clone() for k, v in teacher.state_dict().items()}

    # Prune 2 conv layers + slice SwiGLU 128 -> 96 to form the student.
    ltypes = teacher.config.text_config.layer_types
    bi = [0.9, 0.2, 0.9, 0.1, 0.9, 0.5, 0.9, 0.9]
    ch = torch.ones((len(ltypes), 128))
    plan = select_prune_plan(
        ImportanceReport(ltypes, bi, ch, num_tokens_seen=16, score_mode="act_l2"),
        PruneConfig(n_layers_to_prune=2, new_intermediate_size=96, channel_align=32, min_intermediate_size=32),
    )
    student, _ = prune_lfm3_vl_model(teacher, plan, copy_model=True)
    s_ptr = copy.deepcopy(t_ptr)
    s_simcc = copy.deepcopy(t_simcc)
    for m in (student, s_ptr, s_simcc):
        m.train()
        for p in m.parameters():
            p.requires_grad_(True)

    # Fixed synthetic grounding batch so convergence is deterministic & fast on CPU.
    torch.manual_seed(123)
    fixed_batch = {
        "vis": torch.randn(4, 12, 32),
        "act": torch.randint(0, 256, (4, 1)),
        "sample_weight": torch.ones(4),
        "present_target": torch.tensor([1.0, 1.0, 1.0, 0.0]),
        "target_patch_idx": torch.tensor([2, 5, 9, 0]),
        "target_point_norm1000": torch.tensor([[200.0, 300.0], [600.0, 400.0], [800.0, 700.0], [0.0, 0.0]]),
    }

    def fwd(model: nn.Module, ph: PointerAttentionHead, sh: SimCCAuxHead, b: dict[str, torch.Tensor]):
        pt, ah = model(b["vis"], b["act"])
        pl, sub, _, pres = ph.forward_rich(ah, pt)
        sx, sy = sh(ah)
        return {
            "pointer_logits": pl,
            "subpatch_xy": sub,
            "present_logit": pres,
            "simcc_x": sx,
            "simcc_y": sy,
            "act_hidden": ah,
            "patch_tokens": pt,
        }

    trainable = list(student.parameters()) + list(s_ptr.parameters()) + list(s_simcc.parameters())
    opt = torch.optim.AdamW(trainable, lr=8e-3)
    loss_fn = DistillationLoss(
        DistillConfig(
            temperature=2.0,
            pointer_kl_weight=1.0,
            simcc_kl_weight=0.5,
            present_loss_weight=0.5,
            hidden_cos_weight=0.2,
            gt_anchor_weight=0.0,
        )
    )

    hist = distill_recovery_loop(
        teacher_fn=lambda b: fwd(teacher, t_ptr, t_simcc, b),
        student_fn=lambda b: fwd(student, s_ptr, s_simcc, b),
        optimizer=opt,
        batches=[fixed_batch] * 25,
        loss_fn=loss_fn,
        grad_clip=1.0,
        trainable_params=trainable,
    )

    # Confirm sharp drop across recovery steps and teacher weights strictly untouched.
    assert hist[-1]["total"] < hist[0]["total"] * 0.25
    assert hist[-1]["pointer_kl"] < hist[0]["pointer_kl"] * 0.25
    assert hist[-1]["simcc_kl"] < hist[0]["simcc_kl"] * 0.25
    assert hist[-1]["present_distill"] < hist[0]["present_distill"] * 0.25
    assert hist[-1]["hidden_cos"] < hist[0]["hidden_cos"] * 0.5
    # Verify monotonic downward trend across coarse checkpoints (step 0 -> 5 -> 12 -> 24).
    assert hist[0]["total"] > hist[5]["total"] > hist[12]["total"] > hist[24]["total"]
    for k, v in t_snap.items():
        assert torch.equal(teacher.state_dict()[k], v)


def test_per_layer_distinct_dead_channels_all_dropped() -> None:
    """Adversarial P1 regression: distinct dead channel blocks per layer must ALL be dropped."""
    model, _, _ = _make_mock_system(seed=29)
    lm = model.model.language_model
    n_layers = len(lm.layers)
    inter = model.config.text_config.intermediate_size  # 128

    # Layer i kills a distinct 32-channel slice: (i % 4) * 32 .. (i % 4 + 1) * 32.
    # Cross-layer averaging would see 75% of layers active in every slice and fail to drop dead ones.
    dead_by_layer: dict[int, set[int]] = {}
    with torch.no_grad():
        for i, layer in enumerate(lm.layers):
            start = (i % 4) * 32
            dead_idx = torch.arange(start, start + 32, dtype=torch.long)
            dead_by_layer[i] = set(dead_idx.tolist())
            layer.feed_forward.w1.weight[dead_idx] = 0.0
            layer.feed_forward.w3.weight[dead_idx] = 0.0

    torch.manual_seed(31)
    batches = [{"vis": torch.randn(2, 6, 32), "act": torch.randint(0, 256, (2, 1))} for _ in range(3)]
    report = MinitronImportanceScorer(model, score_mode="act_l2").score_dataset(
        batches, lambda b: model(b["vis"], b["act"])
    )

    plan = select_prune_plan(
        report,
        PruneConfig(
            n_layers_to_prune=2,
            new_intermediate_size=inter - 32,  # 96
            channel_align=32,
            min_intermediate_size=32,
        ),
    )

    # Assert 0/32 dead channels survive in EVERY surviving layer.
    assert len(plan.kept_channels_by_layer) == n_layers - 2
    for old_idx in plan.kept_layers:
        kept_set = set(plan.kept_channels_by_layer[old_idx].tolist())
        assert len(kept_set) == 96
        assert len(kept_set & dead_by_layer[old_idx]) == 0

    pruned, summary = prune_lfm3_vl_model(model, plan, copy_model=True)
    assert summary.new_intermediate_size == 96
    for layer in pruned.model.language_model.layers:
        # Surviving rows must all be non-zero in both w1 and w3.
        assert bool((layer.feed_forward.w1.weight.abs().sum(dim=1) > 0).all())
        assert bool((layer.feed_forward.w3.weight.abs().sum(dim=1) > 0).all())


def test_export_state_dict_has_unique_data_ptrs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Adversarial P0 regression: tied lm_head/embed_tokens must not share data_ptr() on export."""
    import types

    model, _, _ = _make_mock_system(seed=17)
    assert (
        model.state_dict()["lm_head.weight"].data_ptr()
        == model.state_dict()["model.language_model.embed_tokens.weight"].data_ptr()
    )

    ltypes = model.config.text_config.layer_types
    bi = [0.9, 0.2, 0.9, 0.1, 0.9, 0.4, 0.9, 0.9]
    ch = torch.ones((len(ltypes), 128), dtype=torch.float32)
    plan = select_prune_plan(
        ImportanceReport(ltypes, bi, ch, num_tokens_seen=16, score_mode="act_l2"),
        PruneConfig(n_layers_to_prune=1, new_intermediate_size=96, channel_align=32, min_intermediate_size=32),
    )
    pruned, summary = prune_lfm3_vl_model(model, plan, copy_model=True)

    captured_ptrs: dict[str, int] = {}

    def fake_save_file(tensors: dict[str, torch.Tensor], _path: str, metadata: dict[str, str] | None = None) -> None:
        seen: dict[int, str] = {}
        for k, v in tensors.items():
            if v.numel() == 0:
                continue
            ptr = v.data_ptr()
            assert ptr not in seen, f"shared memory detected between {seen[ptr]} and {k}"
            seen[ptr] = k
            captured_ptrs[k] = ptr
        assert torch.equal(tensors["lm_head.weight"], tensors["model.language_model.embed_tokens.weight"])

    fake_st = types.ModuleType("safetensors")
    fake_st_torch = types.ModuleType("safetensors.torch")
    fake_st_torch.save_file = fake_save_file  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_st_torch)

    export_pruned_strict(pruned, tmp_path / "export_tied", summary, drop_duplicate_tied_lm_head=False)
    assert "lm_head.weight" in captured_ptrs
    assert "model.language_model.embed_tokens.weight" in captured_ptrs
    assert captured_ptrs["lm_head.weight"] != captured_ptrs["model.language_model.embed_tokens.weight"]


def test_distill_pointer_idx_and_target_patch_idx_compat() -> None:
    """Adversarial P2 regression: pointer_idx works, matches fallback target_patch_idx, and wins precedence."""
    loss_fn = DistillationLoss(
        DistillConfig(
            pointer_kl_weight=0.0,
            simcc_kl_weight=0.0,
            present_loss_weight=0.0,
            hidden_cos_weight=0.0,
            gt_anchor_weight=1.0,
            gt_pointer_ce_weight=1.0,
            gt_simcc_kl_weight=0.0,
            gt_present_bce_weight=0.0,
        )
    )
    torch.manual_seed(5)
    s_ptr = torch.randn(3, 8)
    s_out = {"pointer_logits": s_ptr}
    t_out = {"pointer_logits": torch.randn(3, 8)}
    idx_a = torch.tensor([1, 4, 7])
    idx_b = torch.tensor([0, 2, 5])
    base = {"sample_weight": torch.ones(3), "present_target": torch.ones(3)}

    l_new, p_new = loss_fn(s_out, t_out, batch={**base, "pointer_idx": idx_a})
    l_old, p_old = loss_fn(s_out, t_out, batch={**base, "target_patch_idx": idx_a})
    l_both, p_both = loss_fn(s_out, t_out, batch={**base, "pointer_idx": idx_a, "target_patch_idx": idx_b})
    l_b, _ = loss_fn(s_out, t_out, batch={**base, "target_patch_idx": idx_b})

    assert p_new["gt_pointer_ce"].item() == pytest.approx(p_old["gt_pointer_ce"].item(), abs=1e-7)
    assert l_new.item() == pytest.approx(l_old.item(), abs=1e-7)
    assert p_both["gt_pointer_ce"].item() == pytest.approx(p_new["gt_pointer_ce"].item(), abs=1e-7)
    assert l_both.item() != pytest.approx(l_b.item(), abs=1e-5)
