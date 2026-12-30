#!/usr/bin/env python3
"""Deterministic unit tests for the v12_15 pyramidal residual pointer head.

Run with:
    ./training/.venv/bin/python test_module.py

No pytest dependency: plain asserts via a small check() harness with a clear
PASS/FAIL summary; exit code 0 iff every check passed. On completion the script
writes ``metrics.json`` (exact schema required by the job spec) next to itself,
so every reported number is measured by this script.

Coverage:
  1. Output shapes (batched, with/without mask) and drop-in forward() contract.
  2. 2x2 token pooling vs an independent manual reference (masked and unmasked).
  3. Coarse mask derivation and fine->coarse index mapping (exact values).
  4. Bilinear upsample vs an independent float64 manual reference + corner exactness.
  5. Zero-init parity: gate==0 => bit-identical logits/sub_xy/attn vs the FROZEN
     ``train_executioner.PointerAttentionHead`` (read-only import), with mask,
     without mask, with a fully-masked row, and in float64.
  6. Gradient flow: every parameter receives finite, non-zero grads; the
     zero-init gate has non-zero d loss/d gate (it can learn to open).
  7. Mask safety: fully-masked rows never produce NaN and contribute zero loss.
  8. Loss wiring: KL==0 when logits == log(target); CE==0 at confident GT.
  9. Consistency term: non-negative, reduced by cross-scale agreement, and
     differentiable w.r.t. BOTH scales.
 10. Overfit sanity: a few dozen Adam steps on a fixed synthetic batch strictly
     decrease the total loss (gradients are useful end-to-end).
 11. Determinism: same seed => bit-identical params, outputs, and losses.
 12. Parameter count delta vs the base head (exact formula check).
 13. CPU latency benchmark (forward and forward+backward, real D=2048 config and
     a small config) vs the frozen base head.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True  # imports of read-only frozen files must not write .pyc

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE.parent.parent  # .../executioner/training (READ-ONLY)
sys.path.insert(0, str(HERE))

from module import (  # noqa: E402
    COARSE_GRID_HW,
    FINE_GRID_HW,
    PyramidalResidualPointerHead,
    bilinear_upsample_field,
    coarse_mask_from_fine,
    fine_to_coarse_index,
    multiscale_deep_supervision_loss,
    pool_field_2x2,
    pool_tokens_2x2,
)

# ---------------------------------------------------------------------------
# Frozen base-head reference (read-only import; local fallback if unavailable)
# ---------------------------------------------------------------------------

PARITY_REFERENCE = "local_reference (frozen import unavailable)"
_RealBaseHead = None
try:
    sys.path.insert(0, str(TRAINING_DIR))
    from train_executioner import PointerAttentionHead as _RealBaseHead  # noqa: E402

    PARITY_REFERENCE = "train_executioner.PointerAttentionHead (frozen, read-only import)"
except Exception as exc:  # pragma: no cover - environment dependent
    print(f"WARNING: frozen PointerAttentionHead import failed ({exc}); using local reference.")


if _RealBaseHead is None:
    import math

    class _LocalBaseHead(torch.nn.Module):
        """Faithful local re-implementation of the frozen single-head PointerAttentionHead.

        Used ONLY if the read-only import of train_executioner.py is unavailable.
        Mirrors PointerAttentionHead.forward_rich (num_heads=1, present_hidden=0).
        """

        def __init__(self, d_model: int, pointer_dim: int, subpatch_hidden: int) -> None:
            super().__init__()
            self.scale = 1.0 / math.sqrt(float(pointer_dim))
            self.q_proj = torch.nn.Linear(d_model, pointer_dim, bias=False)
            self.k_proj = torch.nn.Linear(d_model, pointer_dim, bias=False)
            self.subpatch_mlp = torch.nn.Sequential(
                torch.nn.Linear(d_model * 2, subpatch_hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(subpatch_hidden, 2),
            )

        def forward_rich(self, act_hidden, patch_tokens, patch_mask=None):
            q = self.q_proj(act_hidden).unsqueeze(1)
            k = self.k_proj(patch_tokens)
            logits = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale
            if patch_mask is not None:
                pm = patch_mask.to(device=logits.device, dtype=torch.bool)
                row_has_any = pm.any(dim=-1, keepdim=True)
                pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
                logits = logits.masked_fill(~pm_safe, -1e9 if logits.dtype == torch.float32 else -1e4)
                attn = F.softmax(logits.float().masked_fill(~pm_safe, float("-inf")), dim=-1)
                attn = torch.where(pm, attn, torch.zeros_like(attn)).to(patch_tokens.dtype)
            else:
                attn = F.softmax(logits.float(), dim=-1).to(patch_tokens.dtype)
            attended = torch.bmm(attn.unsqueeze(1), patch_tokens).squeeze(1)
            sub_xy = torch.sigmoid(self.subpatch_mlp(torch.cat([act_hidden, attended], dim=-1)))
            return logits, sub_xy, attn, None

    _RealBaseHead = _LocalBaseHead


def make_base_head(d_model: int, pointer_dim: int, subpatch_hidden: int) -> torch.nn.Module:
    """Instantiate the reference base head (frozen class when importable)."""
    if PARITY_REFERENCE.startswith("train_executioner"):
        return _RealBaseHead(
            d_model=d_model, pointer_dim=pointer_dim, subpatch_hidden=subpatch_hidden,
            present_hidden=0, num_heads=1,
        )
    return _RealBaseHead(d_model=d_model, pointer_dim=pointer_dim, subpatch_hidden=subpatch_hidden)


# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------

RESULTS: list[tuple[str, bool, str]] = []
KEY_METRICS: dict[str, object] = {}
T0 = time.perf_counter()


def check(name: str, cond: object, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((name, ok, detail))
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}" + (f" | {detail}" if detail else ""), flush=True)
    return ok


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.double() - b.double()).abs().max().item()


def fnum(x: torch.Tensor) -> float:
    """Scalar value of a possibly grad-requiring tensor (detached, no autograd warning)."""
    return float(x.detach())


def make_inputs(B: int, D: int, P: int, seed: int, mask_mode: str = "none"):
    g = torch.Generator().manual_seed(seed)
    act = torch.randn(B, D, generator=g)
    tok = torch.randn(B, P, D, generator=g)
    mask = None
    if mask_mode == "partial":
        mask = torch.rand(B, P, generator=g) > 0.25
        mask[:, 0] = True  # every row keeps >= 1 valid slot
    elif mask_mode == "full_row0":
        mask = torch.rand(B, P, generator=g) > 0.25
        mask[0] = False  # row 0 fully masked
        if B > 1:
            mask[1, 0] = True
    return act, tok, mask


def gaussian_bump_hm(ptr_idx: torch.Tensor, hf: int, wf: int, sigma: float = 1.5) -> torch.Tensor:
    B = ptr_idx.shape[0]
    rs = torch.arange(hf, dtype=torch.float32).view(1, hf, 1).expand(B, hf, wf)
    cs = torch.arange(wf, dtype=torch.float32).view(1, 1, wf).expand(B, hf, wf)
    gr = (ptr_idx // wf).view(B, 1, 1).float()
    gc = (ptr_idx % wf).view(B, 1, 1).float()
    d2 = (rs - gr) ** 2 + (cs - gc) ** 2
    return torch.exp(-d2 / (2.0 * sigma * sigma)).reshape(B, hf * wf)


# ---------------------------------------------------------------------------
# Independent manual references (float64, loop-based)
# ---------------------------------------------------------------------------


def manual_pool_tokens(tok: torch.Tensor, mask, hf: int, wf: int, pool: int = 2) -> tuple[torch.Tensor, torch.Tensor | None]:
    B, P, D = tok.shape
    hc, wc = hf // pool, wf // pool
    out = torch.zeros(B, hc * wc, D, dtype=torch.float64)
    cm = torch.zeros(B, hc * wc, dtype=torch.bool) if mask is not None else None
    td = tok.double()
    for b in range(B):
        for i in range(hc):
            for j in range(wc):
                vals = []
                for a in range(pool):
                    for c in range(pool):
                        p = (i * pool + a) * wf + (j * pool + c)
                        if mask is None or bool(mask[b, p]):
                            vals.append(td[b, p])
                if vals:
                    out[b, i * wc + j] = torch.stack(vals).mean(dim=0)
                    if cm is not None:
                        cm[b, i * wc + j] = True
    return out, cm


def manual_bilinear(coarse: torch.Tensor, hc: int, wc: int, hf: int, wf: int) -> torch.Tensor:
    """Textbook bilinear upsample, align_corners=False semantics with edge clamping."""
    B = coarse.shape[0]
    x = coarse.double().view(B, hc, wc)
    out = torch.zeros(B, hf, wf, dtype=torch.float64)
    for r in range(hf):
        src_r = min(max((r + 0.5) * hc / hf - 0.5, 0.0), hc - 1.0)
        r0 = int(src_r)
        r1 = min(r0 + 1, hc - 1)
        wr = src_r - r0
        for c in range(wf):
            src_c = min(max((c + 0.5) * wc / wf - 0.5, 0.0), wc - 1.0)
            c0 = int(src_c)
            c1 = min(c0 + 1, wc - 1)
            wcf = src_c - c0
            out[:, r, c] = (
                (1 - wr) * (1 - wcf) * x[:, r0, c0]
                + (1 - wr) * wcf * x[:, r0, c1]
                + wr * (1 - wcf) * x[:, r1, c0]
                + wr * wcf * x[:, r1, c1]
            )
    return out.reshape(B, hf * wf)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_shapes() -> None:
    hf, wf = FINE_GRID_HW
    P = hf * wf
    head = PyramidalResidualPointerHead(d_model=64, pointer_dim=16, subpatch_hidden=32)
    for B in (1, 2, 3):
        for mode in ("none", "partial"):
            act, tok, mask = make_inputs(B, 64, P, seed=100 + B, mask_mode=mode)
            out = head.forward_rich(act, tok, mask)
            ok = (
                out["logits"].shape == (B, P)
                and out["raw_logits"].shape == (B, P)
                and out["fine_logits_base"].shape == (B, P)
                and out["coarse_logits"].shape == (B, 252)
                and out["coarse_bias_upsampled"].shape == (B, P)
                and out["attn"].shape == (B, P)
                and out["coarse_attn"].shape == (B, 252)
                and out["sub_xy"].shape == (B, 2)
                and (out["coarse_mask"] is None) == (mask is None)
                and (mask is None or out["coarse_mask"].shape == (B, 252))
            )
            check(f"shapes B={B} mask={mode}", ok)
            logits, sub_xy, attn = head(act, tok, mask)
            check(
                f"drop-in forward() contract B={B} mask={mode}",
                logits.shape == (B, P) and sub_xy.shape == (B, 2) and attn.shape == (B, P)
                and logits.dtype == tok.dtype and attn.dtype == tok.dtype,
            )
            if mask is not None:
                # attention sums to 1 over valid positions per row
                sums = (out["attn"].float() * mask).sum(dim=-1)
                check(f"attn normalized over valid B={B}", torch.allclose(sums, torch.ones_like(sums), atol=1e-4))


def test_pool_tokens() -> None:
    hf, wf = 4, 6  # small grid for the loop reference
    P = hf * wf
    g = torch.Generator().manual_seed(7)
    tok = torch.randn(2, P, 8, generator=g, dtype=torch.float64)
    mask = torch.rand(2, P, generator=g) > 0.3
    mask[:, 0] = True
    pooled, cm = pool_tokens_2x2(tok, mask, (hf, wf))
    ref, ref_cm = manual_pool_tokens(tok, mask, hf, wf)
    err = max_abs(pooled, ref)
    check("pool_tokens_2x2 masked vs manual reference", err < 1e-12, f"max_abs_err={err:.3e}")
    check("pool_tokens_2x2 coarse mask vs manual", cm is not None and torch.equal(cm, ref_cm))
    KEY_METRICS["pool_tokens_max_abs_err"] = err

    pooled_nm, cm_nm = pool_tokens_2x2(tok, None, (hf, wf))
    ref_nm, _ = manual_pool_tokens(tok, None, hf, wf)
    err_nm = max_abs(pooled_nm, ref_nm)
    check("pool_tokens_2x2 unmasked vs manual reference", err_nm < 1e-12 and cm_nm is None, f"max_abs_err={err_nm:.3e}")

    # all-ones mask must equal the unmasked path
    pooled_ones, _ = pool_tokens_2x2(tok, torch.ones(2, P, dtype=torch.bool), (hf, wf))
    check("pool_tokens_2x2 all-ones mask == unmasked", max_abs(pooled_ones, pooled_nm) < 1e-12)

    # real grid shape check
    tok_big = torch.randn(2, 1008, 16, generator=g)
    pooled_big, cm_big = pool_tokens_2x2(tok_big, None, FINE_GRID_HW)
    check("pool_tokens_2x2 real grid 24x42 -> 12x21", pooled_big.shape == (2, 252, 16) and cm_big is None)


def test_coarse_mask_and_index() -> None:
    hf, wf = 4, 6
    P = hf * wf
    mask = torch.zeros(1, P, dtype=torch.bool)
    mask[0, 0] = True   # r0 c0 -> cell (0,0) -> flat 0
    mask[0, 7] = True   # r1 c1 -> cell (0,0) -> flat 0
    mask[0, 5] = True   # r0 c5 -> cell (0,2) -> flat 2
    mask[0, 23] = True  # r3 c5 -> cell (1,2) -> flat 1*3+2 = 5
    cm = coarse_mask_from_fine(mask, (hf, wf))
    expected = torch.zeros(1, 6, dtype=torch.bool)
    expected[0, [0, 2, 5]] = True
    check("coarse_mask_from_fine exact pattern", torch.equal(cm, expected), f"got {cm.tolist()}")

    # fine -> coarse index exact values on the real 24x42 grid
    hf, wf = FINE_GRID_HW
    hc, wc = COARSE_GRID_HW
    cases = {0: 0, 41: 20, 42: 0, 43: 0, 83: 20, 84: 21, 1007: 251, 500: (500 // wf // 2) * wc + (500 % wf // 2)}
    idx = torch.tensor(list(cases.keys()), dtype=torch.long)
    got = fine_to_coarse_index(idx, (hf, wf)).tolist()
    check("fine_to_coarse_index exact values", got == list(cases.values()), f"got {got}")

    all_idx = fine_to_coarse_index(torch.arange(hf * wf), (hf, wf))
    counts = torch.bincount(all_idx, minlength=hc * wc)
    check(
        "fine_to_coarse_index covers grid uniformly (4 fine per coarse)",
        int(all_idx.min()) == 0 and int(all_idx.max()) == hc * wc - 1 and bool((counts == 4).all()),
    )


def test_bilinear_upsample() -> None:
    g = torch.Generator().manual_seed(11)
    # constant field stays constant
    const = torch.full((2, 12 * 21), 3.14)
    up = bilinear_upsample_field(const, COARSE_GRID_HW, FINE_GRID_HW)
    check("bilinear upsample constant field", torch.allclose(up, const.new_full((2, 1008), 3.14), atol=1e-5))

    # independent float64 manual reference on a small grid and on the real grid
    small = torch.randn(2, 3 * 5, generator=g)
    up_small = bilinear_upsample_field(small, (3, 5), (6, 10))
    ref_small = manual_bilinear(small, 3, 5, 6, 10)
    err_small = max_abs(up_small, ref_small)
    check("bilinear upsample vs manual reference (3x5 -> 6x10)", err_small < 1e-5, f"max_abs_err={err_small:.3e}")

    real = torch.randn(2, 252, generator=g)
    up_real = bilinear_upsample_field(real, COARSE_GRID_HW, FINE_GRID_HW)
    ref_real = manual_bilinear(real, 12, 21, 24, 42)
    err_real = max_abs(up_real, ref_real)
    check("bilinear upsample vs manual reference (12x21 -> 24x42)", err_real < 1e-4, f"max_abs_err={err_real:.3e}")
    KEY_METRICS["bilinear_upsample_max_abs_err_vs_manual"] = max(err_small, err_real)

    # corner exactness (edge clamping): fine corners map exactly onto coarse corners
    enc = (
        torch.arange(12, dtype=torch.float32).view(1, 12, 1) * 100
        + torch.arange(21, dtype=torch.float32).view(1, 1, 21)
    ).reshape(1, 252)
    up_enc = bilinear_upsample_field(enc, COARSE_GRID_HW, FINE_GRID_HW).view(1, 24, 42)
    corners_ok = (
        up_enc[0, 0, 0].item() == 0.0
        and up_enc[0, 0, 41].item() == 20.0
        and up_enc[0, 23, 0].item() == 1100.0
        and up_enc[0, 23, 41].item() == 1120.0
    )
    check("bilinear upsample corner exactness (row-major ordering)", corners_ok)

    # dtype preservation
    up64 = bilinear_upsample_field(real.double(), COARSE_GRID_HW, FINE_GRID_HW)
    check("bilinear upsample preserves float64", up64.dtype == torch.float64)


def test_zero_init_parity() -> None:
    hf, wf = FINE_GRID_HW
    P = hf * wf
    KEY_METRICS["parity_reference"] = PARITY_REFERENCE
    worst = {"logits": 0.0, "sub_xy": 0.0, "attn": 0.0}
    for (D, Pd, S, tag) in ((64, 16, 32, "small"), (256, 64, 128, "mid")):
        for mode in ("none", "partial", "full_row0"):
            torch.manual_seed(1234)
            base = make_base_head(D, Pd, S)
            pyr = PyramidalResidualPointerHead(d_model=D, pointer_dim=Pd, subpatch_hidden=S)
            # copy the shared weights: base q/k/subpatch -> pyramidal head
            pyr.q_proj.weight.data.copy_(base.q_proj.weight.data)
            pyr.k_proj.weight.data.copy_(base.k_proj.weight.data)
            pyr.subpatch_mlp.load_state_dict(base.subpatch_mlp.state_dict())
            gate_zero = fnum(pyr.coarse_gate) == 0.0
            act, tok, mask = make_inputs(2, D, P, seed=555, mask_mode=mode)
            base_logits, base_sub, base_attn, _ = base.forward_rich(act, tok, mask)
            out = pyr.forward_rich(act, tok, mask)
            d_logits = max_abs(base_logits, out["logits"])
            d_sub = max_abs(base_sub, out["sub_xy"])
            d_attn = max_abs(base_attn, out["attn"])
            worst["logits"] = max(worst["logits"], d_logits)
            worst["sub_xy"] = max(worst["sub_xy"], d_sub)
            worst["attn"] = max(worst["attn"], d_attn)
            check(
                f"zero-init parity ({tag}, mask={mode}) vs frozen base head",
                gate_zero and d_logits == 0.0 and d_sub == 0.0 and d_attn == 0.0,
                f"gate={fnum(pyr.coarse_gate)} d_logits={d_logits:.3e} d_sub={d_sub:.3e} d_attn={d_attn:.3e}",
            )
            # drop-in forward() tuple must match too
            f_logits, f_sub, f_attn = pyr(act, tok, mask)
            check(
                f"zero-init parity forward() tuple ({tag}, mask={mode})",
                max_abs(base_logits, f_logits) == 0.0 and max_abs(base_sub, f_sub) == 0.0 and max_abs(base_attn, f_attn) == 0.0,
            )

    # float64 parity (exact math path)
    D, Pd, S = 64, 16, 32
    torch.manual_seed(77)
    base = make_base_head(D, Pd, S).double()
    pyr = PyramidalResidualPointerHead(d_model=D, pointer_dim=Pd, subpatch_hidden=S).double()
    pyr.q_proj.weight.data.copy_(base.q_proj.weight.data)
    pyr.k_proj.weight.data.copy_(base.k_proj.weight.data)
    pyr.subpatch_mlp.load_state_dict(base.subpatch_mlp.state_dict())
    act, tok, mask = make_inputs(2, D, P, seed=556, mask_mode="partial")
    act, tok = act.double(), tok.double()
    base_logits, base_sub, base_attn, _ = base.forward_rich(act, tok, mask)
    out = pyr.forward_rich(act, tok, mask)
    d64 = max(max_abs(base_logits, out["logits"]), max_abs(base_sub, out["sub_xy"]), max_abs(base_attn, out["attn"]))
    check("zero-init parity float64", d64 == 0.0, f"max_abs_diff={d64:.3e}")
    worst["logits"] = max(worst["logits"], d64)

    KEY_METRICS["zero_init_parity_max_abs_diff"] = worst
    check("zero-init parity overall (bit-identical)", worst["logits"] == 0.0 and worst["sub_xy"] == 0.0 and worst["attn"] == 0.0)


def test_gradients() -> None:
    hf, wf = FINE_GRID_HW
    P = hf * wf
    D, Pd, S = 64, 16, 32
    torch.manual_seed(2024)
    head = PyramidalResidualPointerHead(d_model=D, pointer_dim=Pd, subpatch_hidden=S)
    act, tok, mask = make_inputs(2, D, P, seed=2025, mask_mode="partial")
    g = torch.Generator().manual_seed(2026)
    ptr = torch.randint(0, P, (2,), generator=g)
    mask[torch.arange(2), ptr] = True  # GT always valid
    hm = gaussian_bump_hm(ptr, hf, wf)

    out = head.forward_rich(act, tok, mask)
    total, parts = multiscale_deep_supervision_loss(
        out["raw_logits"], out["coarse_logits"], ptr, hm, mask, fine_hw=(hf, wf)
    )
    total.backward()

    pointer_params = ["q_proj.weight", "k_proj.weight", "coarse_q_proj.weight", "coarse_k_proj.weight", "coarse_gate"]
    grads = {n: p.grad for n, p in head.named_parameters()}
    computed = {n: g for n, g in grads.items() if g is not None}
    all_finite = len(computed) > 0 and all(bool(torch.isfinite(g).all()) for g in computed.values())
    check("all computed grads finite (no NaN/Inf)", all_finite)
    untouched = sorted(n for n, g in grads.items() if g is None)
    check(
        "pointer loss touches all params except subpatch_mlp (trained by stage-A subpatch loss)",
        len(untouched) > 0 and all(n.startswith("subpatch_mlp") for n in untouched),
        f"untouched={untouched}",
    )
    nonzero = {n: (grads[n] is not None and float(grads[n].abs().sum()) > 0.0) for n in pointer_params}
    check("pointer params (incl. coarse branch + gate) get non-zero grads", all(nonzero.values()), str(nonzero))
    gate_grad = float(grads["coarse_gate"].abs().item())
    check("zero-init gate has non-zero d loss/d gate (can learn to open)", gate_grad > 0.0, f"|dL/dgate|={gate_grad:.6e}")
    KEY_METRICS["gate_grad_abs_at_zero_init"] = gate_grad
    KEY_METRICS["grad_norms_at_init"] = {n: float(grads[n].norm()) for n in pointer_params if grads[n] is not None}

    # sub-patch MLP is trained by the stage-A subpatch loss; verify grads flow when wired
    # (recompute the forward: the first backward already freed the previous graph)
    head.zero_grad()
    out2 = head.forward_rich(act, tok, mask)
    sub_tgt = torch.rand(2, 2, generator=g)
    total2, _ = multiscale_deep_supervision_loss(
        out2["raw_logits"], out2["coarse_logits"], ptr, hm, mask, fine_hw=(hf, wf)
    )
    (total2 + 0.5 * F.smooth_l1_loss(out2["sub_xy"], sub_tgt)).backward()
    sub_grads_ok = all(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0
        for n, p in head.named_parameters()
        if n.startswith("subpatch_mlp")
    )
    check("subpatch_mlp grads flow when subpatch loss is wired (stage-A pattern)", sub_grads_ok)
    all_nonzero = all(
        p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in head.parameters()
    )
    check("ALL params get non-zero grads with full stage-A-style wiring", all_nonzero)


def test_mask_safety() -> None:
    hf, wf = FINE_GRID_HW
    P = hf * wf
    D = 64
    torch.manual_seed(31337)
    head = PyramidalResidualPointerHead(d_model=D, pointer_dim=16, subpatch_hidden=32)
    act, tok, mask = make_inputs(2, D, P, seed=31338, mask_mode="full_row0")
    g = torch.Generator().manual_seed(31339)
    ptr = torch.randint(0, P, (2,), generator=g)
    mask[1, ptr[1]] = True  # row 1 GT valid; row 0 fully masked (GT dropped)
    hm = gaussian_bump_hm(ptr, hf, wf)

    out = head.forward_rich(act, tok, mask)
    finite = all(
        bool(torch.isfinite(out[k].float()).all())
        for k in ("logits", "raw_logits", "coarse_logits", "attn", "coarse_attn", "sub_xy", "coarse_bias_upsampled")
    )
    check("fully-masked row: all outputs finite (no NaN/Inf)", finite)
    check("fully-masked row: fine attn all zero", fnum(out["attn"][0].abs().sum()) == 0.0)
    check("fully-masked row: coarse attn all zero", fnum(out["coarse_attn"][0].abs().sum()) == 0.0)
    attn1 = out["attn"][1].detach().float()
    check(
        "partial row: attn zero at invalid, sums to 1 over valid",
        fnum(attn1[~mask[1]].abs().sum()) == 0.0
        and abs(fnum(attn1[mask[1]].sum()) - 1.0) < 1e-4,
    )

    total, parts = multiscale_deep_supervision_loss(
        out["raw_logits"], out["coarse_logits"], ptr, hm, mask, fine_hw=(hf, wf)
    )
    check("fully-masked row: loss finite", bool(torch.isfinite(total)))
    check("fully-masked row: GT dropped => fine CE row == 0", fnum(parts["per_row_fine_ce"][0]) == 0.0)
    check("fully-masked row: GT dropped => coarse CE row == 0", fnum(parts["per_row_coarse_ce"][0]) == 0.0)
    check("fully-masked row: fine KL row == 0", fnum(parts["per_row_fine_kl"][0]) == 0.0)
    check("fully-masked row: gt_kept flags False", not bool(parts["gt_kept_fine"][0]) and not bool(parts["gt_kept_coarse"][0]))
    total.backward()
    grads_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in head.parameters())
    check("fully-masked row: backward grads finite", grads_finite)


def test_loss_wiring() -> None:
    hf, wf = FINE_GRID_HW
    hc, wc = COARSE_GRID_HW
    P = hf * wf
    B = 2
    g = torch.Generator().manual_seed(4242)

    # (a) KL == 0 when logits == log(normalized target), at both scales
    hm = torch.rand(B, P, generator=g) + 0.1
    hm_norm = hm / hm.sum(dim=-1, keepdim=True)
    fine_logits = torch.log(hm_norm.clamp_min(1e-12))
    hm_c = pool_field_2x2(hm, (hf, wf))
    hm_c_norm = hm_c / hm_c.sum(dim=-1, keepdim=True)
    coarse_logits = torch.log(hm_c_norm.clamp_min(1e-12))
    ptr = torch.randint(0, P, (B,), generator=g)
    total, parts = multiscale_deep_supervision_loss(fine_logits, coarse_logits, ptr, hm, None, fine_hw=(hf, wf))
    fkl = fnum(parts["fine_kl"])
    ckl = fnum(parts["coarse_kl"])
    check("loss wiring: fine KL ~ 0 when logits == log(hm_norm)", abs(fkl) < 1e-5, f"fine_kl={fkl:.3e}")
    check("loss wiring: coarse KL ~ 0 when logits == log(hm_c_norm)", abs(ckl) < 1e-5, f"coarse_kl={ckl:.3e}")
    KEY_METRICS["perfect_match_fine_kl"] = fkl
    KEY_METRICS["perfect_match_coarse_kl"] = ckl

    # (b) CE ~ 0 at a confident GT, both scales
    ptr2 = torch.randint(0, P, (B,), generator=g)
    ptr2_c = fine_to_coarse_index(ptr2, (hf, wf))
    fine2 = torch.zeros(B, P)
    fine2[torch.arange(B), ptr2] = 30.0
    coarse2 = torch.zeros(B, hc * wc)
    coarse2[torch.arange(B), ptr2_c] = 30.0
    hm2 = torch.zeros(B, P)
    hm2[torch.arange(B), ptr2] = 1.0
    total2, parts2 = multiscale_deep_supervision_loss(fine2, coarse2, ptr2, hm2, None, fine_hw=(hf, wf))
    fce = fnum(parts2["fine_ce"])
    cce = fnum(parts2["coarse_ce"])
    check("loss wiring: fine CE ~ 0 at confident GT", fce < 1e-6, f"fine_ce={fce:.3e}")
    check("loss wiring: coarse CE ~ 0 at confident GT cell", cce < 1e-6, f"coarse_ce={cce:.3e}")
    KEY_METRICS["confident_gt_fine_ce"] = fce
    KEY_METRICS["confident_gt_coarse_ce"] = cce


def test_consistency_term() -> None:
    hf, wf = FINE_GRID_HW
    P = hf * wf
    B = 2
    g = torch.Generator().manual_seed(9090)
    fine_logits = torch.randn(B, P, generator=g) * 2.0  # peaked fine distribution
    ptr = torch.randint(0, P, (B,), generator=g)
    hm = gaussian_bump_hm(ptr, hf, wf)

    # random coarse logits
    coarse_rand = torch.randn(B, 252, generator=g)
    _, parts_rand = multiscale_deep_supervision_loss(fine_logits, coarse_rand, ptr, hm, None, fine_hw=(hf, wf))
    cons_rand = fnum(parts_rand["consistency"])

    # agreeing coarse logits: softmax(coarse) == renorm(pool(softmax(fine)))
    p_f = F.softmax(fine_logits.float(), dim=-1)
    pf_c = pool_field_2x2(p_f, (hf, wf))
    pf_c_norm = pf_c / pf_c.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    coarse_agree = torch.log(pf_c_norm.clamp_min(1e-12))
    _, parts_agree = multiscale_deep_supervision_loss(fine_logits, coarse_agree, ptr, hm, None, fine_hw=(hf, wf))
    cons_agree = fnum(parts_agree["consistency"])

    check("consistency term finite and non-negative (random scales)", cons_rand >= 0.0 and cons_rand == cons_rand, f"cons={cons_rand:.6f}")
    check(
        "consistency term reduced by cross-scale agreement",
        0.0 <= cons_agree < cons_rand,
        f"agree={cons_agree:.6f} < rand={cons_rand:.6f}",
    )
    KEY_METRICS["consistency_random_scales"] = cons_rand
    KEY_METRICS["consistency_agreeing_scales"] = cons_agree

    # gradient of the consistency term alone flows to BOTH scales
    head = PyramidalResidualPointerHead(d_model=64, pointer_dim=16, subpatch_hidden=32)
    act, tok, _ = make_inputs(B, 64, P, seed=9091, mask_mode="none")
    out = head.forward_rich(act, tok, None)
    total, parts = multiscale_deep_supervision_loss(
        out["raw_logits"], out["coarse_logits"], ptr, hm, None, fine_hw=(hf, wf)
    )
    head.zero_grad()
    parts["consistency"].backward()
    g_fine = fnum(head.q_proj.weight.grad.abs().sum())
    g_coarse = fnum(head.coarse_q_proj.weight.grad.abs().sum())
    check(
        "consistency term differentiable w.r.t. both scales",
        g_fine > 0.0 and g_coarse > 0.0,
        f"|dL/dq_fine|={g_fine:.3e} |dL/dq_coarse|={g_coarse:.3e}",
    )


def test_overfit_decreases_loss() -> None:
    hf, wf = FINE_GRID_HW
    P = hf * wf
    B, D, Pd, S = 4, 32, 8, 16
    torch.manual_seed(6060)
    head = PyramidalResidualPointerHead(d_model=D, pointer_dim=Pd, subpatch_hidden=S)
    act, tok, mask = make_inputs(B, D, P, seed=6061, mask_mode="partial")
    g = torch.Generator().manual_seed(6062)
    ptr = torch.randint(0, P, (B,), generator=g)
    mask[torch.arange(B), ptr] = True  # GT always valid
    hm = gaussian_bump_hm(ptr, hf, wf)

    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    losses: list[float] = []
    steps = 80
    for _ in range(steps):
        out = head.forward_rich(act, tok, mask)
        total, _ = multiscale_deep_supervision_loss(
            out["raw_logits"], out["coarse_logits"], ptr, hm, mask, fine_hw=(hf, wf)
        )
        opt.zero_grad()
        total.backward()
        opt.step()
        losses.append(fnum(total))
    initial, final = losses[0], losses[-1]
    decrease = (initial - final) / initial
    check(
        f"overfit sanity: {steps} Adam steps strictly decrease total loss",
        final < 0.5 * initial and all(l == l for l in losses),
        f"initial={initial:.4f} final={final:.4f} decrease={decrease * 100:.1f}%",
    )
    KEY_METRICS["overfit_initial_loss"] = initial
    KEY_METRICS["overfit_final_loss"] = final
    KEY_METRICS["overfit_loss_decrease_pct"] = round(decrease * 100.0, 2)
    KEY_METRICS["overfit_gate_value_after_training"] = fnum(head.coarse_gate)


def test_determinism() -> None:
    hf, wf = FINE_GRID_HW
    P = hf * wf
    torch.manual_seed(999)
    h1 = PyramidalResidualPointerHead(d_model=64, pointer_dim=16, subpatch_hidden=32)
    torch.manual_seed(999)
    h2 = PyramidalResidualPointerHead(d_model=64, pointer_dim=16, subpatch_hidden=32)
    same_params = all(torch.equal(a, b) for a, b in zip(h1.parameters(), h2.parameters()))
    check("determinism: same seed => identical init params", same_params)

    act, tok, mask = make_inputs(2, 64, P, seed=1000, mask_mode="partial")
    o1 = h1.forward_rich(act, tok, mask)
    o2 = h2.forward_rich(act, tok, mask)
    same_out = all(torch.equal(o1[k], o2[k]) for k in ("logits", "coarse_logits", "attn", "sub_xy", "coarse_bias_upsampled"))
    check("determinism: same seed => bit-identical outputs", same_out)

    g = torch.Generator().manual_seed(1001)
    ptr = torch.randint(0, P, (2,), generator=g)
    mask[torch.arange(2), ptr] = True
    hm = gaussian_bump_hm(ptr, hf, wf)
    t1, _ = multiscale_deep_supervision_loss(o1["raw_logits"], o1["coarse_logits"], ptr, hm, mask, fine_hw=(hf, wf))
    t2, _ = multiscale_deep_supervision_loss(o1["raw_logits"], o1["coarse_logits"], ptr, hm, mask, fine_hw=(hf, wf))
    check("determinism: repeated loss calls bit-identical", torch.equal(t1, t2))


def test_param_count() -> None:
    D, Pd, S = 2048, 256, 256  # real Stage A config defaults
    base = make_base_head(D, Pd, S)
    pyr = PyramidalResidualPointerHead(d_model=D, pointer_dim=Pd, subpatch_hidden=S)
    n_base = sum(p.numel() for p in base.parameters())
    n_pyr = sum(p.numel() for p in pyr.parameters())
    delta = n_pyr - n_base
    expected = 2 * D * Pd + 1  # coarse_q_proj + coarse_k_proj + gate scalar
    check(
        "param count: delta == 2*D*Pd + 1 (coarse projections + gate)",
        delta == expected,
        f"base={n_base} pyr={n_pyr} delta={delta} expected={expected}",
    )
    KEY_METRICS["base_head_params"] = n_base
    KEY_METRICS["pyramidal_head_params"] = n_pyr
    KEY_METRICS["delta_params"] = delta
    KEY_METRICS["delta_params_pct_of_1_88b_model"] = round(delta / 1.88e9 * 100.0, 5)


def _bench(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000.0)
    return statistics.median(times)


def test_latency() -> None:
    hf, wf = FINE_GRID_HW
    P = hf * wf
    threads = torch.get_num_threads()
    KEY_METRICS["cpu_threads"] = threads

    # real Stage A config: D=2048, Pd=256, sub=256, B=1
    D, Pd, S, B = 2048, 256, 256, 1
    torch.manual_seed(8080)
    head = PyramidalResidualPointerHead(d_model=D, pointer_dim=Pd, subpatch_hidden=S)
    base = make_base_head(D, Pd, S)
    act, tok, mask = make_inputs(B, D, P, seed=8081, mask_mode="partial")
    g = torch.Generator().manual_seed(8082)
    ptr = torch.randint(0, P, (B,), generator=g)
    mask[torch.arange(B), ptr] = True
    hm = gaussian_bump_hm(ptr, hf, wf)

    def fwd_pyr():
        with torch.no_grad():
            head.forward_rich(act, tok, mask)

    def fwd_base():
        with torch.no_grad():
            base.forward_rich(act, tok, mask)

    def fwdbwd_pyr():
        out = head.forward_rich(act, tok, mask)
        total, _ = multiscale_deep_supervision_loss(
            out["raw_logits"], out["coarse_logits"], ptr, hm, mask, fine_hw=(hf, wf)
        )
        head.zero_grad()
        total.backward()

    ms_pyr_fwd = _bench(fwd_pyr, warmup=2, iters=7)
    ms_base_fwd = _bench(fwd_base, warmup=2, iters=7)
    ms_pyr_fwdbwd = _bench(fwdbwd_pyr, warmup=1, iters=5)
    overhead = (ms_pyr_fwd - ms_base_fwd) / ms_base_fwd * 100.0
    check("latency (real config): forward sane (<3000 ms)", 0.0 < ms_pyr_fwd < 3000.0, f"{ms_pyr_fwd:.1f} ms")
    check("latency (real config): fwd+bwd sane (<9000 ms)", 0.0 < ms_pyr_fwdbwd < 9000.0, f"{ms_pyr_fwdbwd:.1f} ms")

    # small config, more iterations for stable numbers: D=256, Pd=64, B=4
    D2, Pd2, S2, B2 = 256, 64, 64, 4
    head2 = PyramidalResidualPointerHead(d_model=D2, pointer_dim=Pd2, subpatch_hidden=S2)
    act2, tok2, mask2 = make_inputs(B2, D2, P, seed=8083, mask_mode="partial")
    ptr2 = torch.randint(0, P, (B2,), generator=g)
    mask2[torch.arange(B2), ptr2] = True
    hm2 = gaussian_bump_hm(ptr2, hf, wf)

    def fwd2():
        with torch.no_grad():
            head2.forward_rich(act2, tok2, mask2)

    def fwdbwd2():
        out = head2.forward_rich(act2, tok2, mask2)
        total, _ = multiscale_deep_supervision_loss(
            out["raw_logits"], out["coarse_logits"], ptr2, hm2, mask2, fine_hw=(hf, wf)
        )
        head2.zero_grad()
        total.backward()

    ms_small_fwd = _bench(fwd2, warmup=3, iters=25)
    ms_small_fwdbwd = _bench(fwdbwd2, warmup=2, iters=12)
    check("latency (small config): forward sane (<1000 ms)", 0.0 < ms_small_fwd < 1000.0, f"{ms_small_fwd:.2f} ms")

    KEY_METRICS["latency"] = {
        "real_config": {"d_model": D, "pointer_dim": Pd, "batch": B, "grid": "24x42->12x21",
                        "forward_ms_median": round(ms_pyr_fwd, 2),
                        "forward_backward_ms_median": round(ms_pyr_fwdbwd, 2),
                        "base_head_forward_ms_median": round(ms_base_fwd, 2),
                        "forward_overhead_vs_base_pct": round(overhead, 2)},
        "small_config": {"d_model": D2, "pointer_dim": Pd2, "batch": B2,
                         "forward_ms_median": round(ms_small_fwd, 2),
                         "forward_backward_ms_median": round(ms_small_fwdbwd, 2)},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

LEAKAGE_CHECK = (
    "Zero GT peeking / zero train-test leakage by construction: "
    "(1) the head and loss consume only in-batch tensors (act_hidden, patch_tokens, patch_mask, ptr_idx, "
    "gaussian_heatmap); every coarse-scale target (coarse ptr_idx, coarse heatmap, coarse mask) is derived "
    "deterministically inside the loss from the fine targets via fixed 2x2 pooling - no external labels, no "
    "dataset statistics, no cross-sample information. "
    "(2) All unit tests run exclusively on seeded synthetic tensors (torch.Generator with fixed seeds); the "
    "read-only ScreenSpot-Pro JSONL (1,581 rows) was inspected for context only and no row is used as "
    "train/eval data. "
    "(3) No train/test split or CV folding is performed in this module, and the head adds no data-dependent "
    "state (pooling/upsampling are fixed linear ops; all learned state is weight parameters), so the strict-CV "
    "properties of the frozen v11 pipeline are preserved. "
    "(4) Frozen reference files (train_executioner.py) were imported read-only with "
    "sys.dont_write_bytecode=True; no file outside the job directory was created or modified."
)

NOTES_STR = (
    "2-level pyramidal residual pointer head: 24x42 fine tokens mean-pooled to 12x21 coarse tokens, scored "
    "with dedicated coarse q/k projections, bilinearly upsampled (align_corners=False) into a fine-grid bias "
    "field, and fused as z = z_fine + coarse_gate * bias with a zero-initialized scalar gate (bit-identical "
    "step-0 parity vs the frozen PointerAttentionHead, verified against the real class). Multi-scale deep "
    "supervision loss = fine CE+KL + 0.5*(coarse CE+KL) + 0.1*symmetric cross-scale consistency KL, with all "
    "coarse targets derived in-batch from the fine targets. See NOTES.md for formulas and the v12 "
    "recommendation; all quantitative results in key_metrics are measured by test_module.py."
)


def main() -> int:
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.manual_seed(0)
    print(f"torch {torch.__version__} | threads={torch.get_num_threads()} | parity reference: {PARITY_REFERENCE}")
    print(f"grid: fine {FINE_GRID_HW} ({FINE_GRID_HW[0] * FINE_GRID_HW[1]} patches) -> coarse {COARSE_GRID_HW} ({COARSE_GRID_HW[0] * COARSE_GRID_HW[1]} cells)")
    print("-" * 100)

    test_shapes()
    test_pool_tokens()
    test_coarse_mask_and_index()
    test_bilinear_upsample()
    test_zero_init_parity()
    test_gradients()
    test_mask_safety()
    test_loss_wiring()
    test_consistency_term()
    test_overfit_decreases_loss()
    test_determinism()
    test_param_count()
    test_latency()

    wall = time.perf_counter() - T0
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = sum(1 for _, ok, _ in RESULTS if not ok)
    exit_code = 0 if failed == 0 else 1

    KEY_METRICS["test_walltime_seconds"] = round(wall, 3)
    KEY_METRICS["torch_version"] = torch.__version__
    KEY_METRICS["device"] = "cpu"

    print("-" * 100)
    print(f"SUMMARY: {passed} passed, {failed} failed, exit={exit_code}, walltime={wall:.2f}s")
    if failed:
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  FAILED: {name} | {detail}")

    metrics = {
        "job_id": "v12_15_head_multiscale_pyr",
        "subcat": "v12_heads_and_grpo",
        "title": "Coarse 12x21 -> fine 24x42 pyramidal residual pointer head",
        "test_exit": int(exit_code),
        "tests_passed": int(passed),
        "tests_failed": int(failed),
        "key_metrics": KEY_METRICS,
        "leakage_check": LEAKAGE_CHECK,
        "notes": NOTES_STR,
    }
    out_path = HERE / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
