"""Core Stage A optimizer, grounding loss, SimCC auxiliary head, and RHO-1 scorer.

Promoted from legacy multiplier_search/candidates.py during post-v8 cleanup.
All hot-path modules avoid host synchronization and dynamic shapes (CUDA + XLA + CPU safe).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- v12_14 canonical sub-patch offset head integration (unified training/v12/) ---
from v12.subpatch_head import (
    LOG_SIGMA_MIN,
    make_hit_gate,
    gated_smooth_l1,
    gated_gaussian_nll,
)

def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Muon polar factor approx).

    Computes an approximation to U @ V.T where G = U @ diag(S) @ V.T.
    BF16/FP32 safe, preserves input shape and dtype, zero host syncs.
    """
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects 2D tensor, got shape {tuple(G.shape)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    # Compute in bfloat16 when input is already bfloat16/float16 for throughput;
    # compute in float32 when input is float32/float64 for numerical fidelity.
    compute_dtype = torch.bfloat16 if orig_dtype in (torch.bfloat16, torch.float16) else torch.float32
    X = G.to(dtype=compute_dtype)

    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.transpose(0, 1)

    norm = X.norm(p="fro").clamp_min(eps)
    X = X / norm

    for _ in range(steps):
        A = X @ X.transpose(0, 1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(0, 1)
    return X.to(dtype=orig_dtype)


def zeropower_via_newtonschulz5_batched(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz via bmm over [K, M, N] (zero host syncs)."""
    if G.ndim != 3:
        raise ValueError(f"zeropower_via_newtonschulz5_batched expects 3D [K, M, N] tensor, got {tuple(G.shape)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    compute_dtype = torch.bfloat16 if orig_dtype in (torch.bfloat16, torch.float16) else torch.float32
    X = G.to(dtype=compute_dtype)

    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2)

    norm = X.flatten(1).norm(p="fro", dim=1).clamp_min(eps).view(-1, 1, 1)
    X = X / norm

    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)

    if transposed:
        X = X.transpose(1, 2)
    return X.to(dtype=orig_dtype)

class MuonAdamWHybrid(torch.optim.Optimizer):
    """Hybrid Muon (2D matrices) + AdamW (1D/bias/norm/excluded) optimizer.

    Features:
      - Orthogonalized Nesterov momentum for 2D matrices via either fixed 5-step
        Newton-Schulz ('newton_schulz5') or Polar Express ('polar_express').
      - Optional NorMuon row-wise/neuron-wise adaptive normalization after orthogonalization.
      - Standard decoupled AdamW for 1D, bias, norm, >2D, or use_muon=False params.
      - Compatible with both raw model.parameters() and build_lora_plus_param_groups().
      - BF16/FP32 safe with ZERO .item() / .cpu() / .numpy() host synchronizations.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        muon_lr_mult: float = 1.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        aspect_scale: bool = True,
        orth_method: str = "newton_schulz5",
        use_normuon: bool = False,
        normuon_beta2: float = 0.95,
        use_bfloat16_moments: bool = False,
        batched_muon: bool = True,
        foreach_adam: bool = True,
        cautious_wd: bool = False,
        fp32_master_weights: bool = True,
    ) -> None:
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"lr must be positive finite, got {lr!r}")
        if muon_lr_mult <= 0.0 or not math.isfinite(muon_lr_mult):
            raise ValueError(f"muon_lr_mult must be positive finite, got {muon_lr_mult!r}")
        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0, 1), got {momentum!r}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas!r}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps!r}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay!r}")
        if orth_method not in ("newton_schulz5", "polar_express"):
            raise ValueError(f"orth_method must be 'newton_schulz5' or 'polar_express', got {orth_method!r}")
        if not (0.0 <= normuon_beta2 < 1.0):
            raise ValueError(f"normuon_beta2 must be in [0, 1), got {normuon_beta2!r}")

        defaults = {
            "lr": float(lr),
            "muon_lr_mult": float(muon_lr_mult),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "aspect_scale": bool(aspect_scale),
            "orth_method": str(orth_method),
            "use_normuon": bool(use_normuon),
            "normuon_beta2": float(normuon_beta2),
            "use_bfloat16_moments": bool(use_bfloat16_moments),
            "batched_muon": bool(batched_muon),
            "foreach_adam": bool(foreach_adam),
            "cautious_wd": bool(cautious_wd),
            "fp32_master_weights": bool(fp32_master_weights),
            "use_muon": True,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            muon_lr_mult = float(group["muon_lr_mult"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            aspect_scale = bool(group["aspect_scale"])
            orth_method = str(group.get("orth_method", "newton_schulz5"))
            use_normuon = bool(group.get("use_normuon", False))
            normuon_beta2 = float(group.get("normuon_beta2", 0.95))
            use_bf16_m = bool(group.get("use_bfloat16_moments", False))
            batched_muon = bool(group.get("batched_muon", True))
            foreach_adam = bool(group.get("foreach_adam", True))
            cautious_wd = bool(group.get("cautious_wd", False))
            fp32_master_weights = bool(group.get("fp32_master_weights", True))
            group_use_muon = bool(group.get("use_muon", True))

            muon_buckets: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]]] = {}
            adam_buckets: dict[tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]] = {}

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                use_master = fp32_master_weights and (p.dtype == torch.bfloat16)
                if use_master:
                    if "master_fp32" not in state:
                        state["master_fp32"] = p.detach().float().clone()
                    w = state["master_fp32"]
                else:
                    w = p

                use_muon = group_use_muon and (p.ndim == 2) and (min(p.size(0), p.size(1)) >= 2)
                if use_muon:
                    if "momentum_buffer" not in state:
                        m_dtype = torch.bfloat16 if (use_bf16_m and p.dtype in (torch.bfloat16, torch.float16)) else torch.float32
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=m_dtype)
                    buf = state["momentum_buffer"]
                    g_cast = grad.to(dtype=buf.dtype)
                    buf.mul_(momentum).add_(g_cast)
                    upd = g_cast.add(buf, alpha=momentum) if nesterov else buf
                    if batched_muon and p.device.type != "xla":
                        bkey = (tuple(upd.shape), upd.dtype, w.dtype, p.dtype, p.device)
                        muon_buckets.setdefault(bkey, []).append((p, w, upd, buf, state))
                    else:
                        # polar_express and normuon were retired in the post-v8 diet; always use NS5.
                        orth = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                        scale = math.sqrt(max(1.0, float(p.size(0)) / float(p.size(1)))) if aspect_scale else 1.0
                        orth_w = orth.to(dtype=w.dtype)
                        if wd != 0.0:
                            if cautious_wd:
                                wd_mask = (orth_w * w >= 0).to(dtype=w.dtype)
                                w.addcmul_(w, wd_mask, value=-lr * muon_lr_mult * wd)
                            else:
                                w.mul_(1.0 - lr * muon_lr_mult * wd)
                        w.add_(orth_w, alpha=-lr * muon_lr_mult * scale)
                        if w is not p:
                            p.copy_(w.to(dtype=p.dtype))
                else:
                    if "step" not in state:
                        state["step"] = 0
                        m_dtype = torch.bfloat16 if (use_bf16_m and p.dtype in (torch.bfloat16, torch.float16)) else torch.float32
                        state["exp_avg"] = torch.zeros_like(p, dtype=m_dtype)
                        # P2.10 fix: ALWAYS keep exp_avg_sq in fp32 (bf16(1.0 * 0.999) == 1.0 causes zero decay stall!).
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    if foreach_adam and p.device.type != "xla":
                        akey = (p.device, w.dtype, p.dtype, exp_avg.dtype, t)
                        adam_buckets.setdefault(akey, []).append((p, w, grad, exp_avg, exp_avg_sq, t))
                    else:
                        g_f = grad.to(dtype=exp_avg.dtype)
                        g_f32 = grad.float()
                        exp_avg.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                        exp_avg_sq.mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)
                        bc1 = 1.0 - (beta1 ** t)
                        bc2 = 1.0 - (beta2 ** t)
                        step_size = lr / bc1
                        denom = (exp_avg_sq.float().sqrt() / math.sqrt(bc2)).add_(eps)
                        upd_w = (exp_avg.float() / denom).to(dtype=w.dtype)
                        if wd != 0.0:
                            if cautious_wd:
                                wd_mask = (upd_w * w >= 0).to(dtype=w.dtype)
                                w.addcmul_(w, wd_mask, value=-lr * wd)
                            else:
                                w.mul_(1.0 - lr * wd)
                        w.add_(upd_w, alpha=-step_size)
                        if w is not p:
                            p.copy_(w.to(dtype=p.dtype))

            # Flush batched Muon shape buckets (single bmm launch per NS step per bucket!).
            for _bkey, items in muon_buckets.items():
                if len(items) == 1:
                    p0, w0, upd0, _buf0, st0 = items[0]
                    orth_list = [zeropower_via_newtonschulz5(upd0, steps=ns_steps)]
                else:
                    stacked = torch.stack([it[2] for it in items], dim=0)
                    orth_batch = zeropower_via_newtonschulz5_batched(stacked, steps=ns_steps)
                    orth_list = list(orth_batch.unbind(0))
                p_list = [it[0] for it in items]
                w_list = [it[1] for it in items]
                m0, n0 = p_list[0].size(0), p_list[0].size(1)
                scale = math.sqrt(max(1.0, float(m0) / float(n0))) if aspect_scale else 1.0
                if False:
                    pass
                else:
                    o_cast = [o.to(dtype=w_list[0].dtype) for o in orth_list]
                    if len(w_list) >= 2:
                        if wd != 0.0:
                            if cautious_wd:
                                wd_masks = [(o * w >= 0).to(dtype=w.dtype) for w, o in zip(w_list, o_cast)]
                                torch._foreach_addcmul_(w_list, w_list, wd_masks, value=-lr * muon_lr_mult * wd)
                            else:
                                torch._foreach_mul_(w_list, 1.0 - lr * muon_lr_mult * wd)
                        torch._foreach_add_(w_list, o_cast, alpha=-lr * muon_lr_mult * scale)
                    else:
                        if wd != 0.0:
                            if cautious_wd:
                                wd_mask = (o_cast[0] * w_list[0] >= 0).to(dtype=w_list[0].dtype)
                                w_list[0].addcmul_(w_list[0], wd_mask, value=-lr * muon_lr_mult * wd)
                            else:
                                w_list[0].mul_(1.0 - lr * muon_lr_mult * wd)
                        w_list[0].add_(o_cast[0], alpha=-lr * muon_lr_mult * scale)
                    copy_dsts: list[torch.Tensor] = []
                    copy_srcs: list[torch.Tensor] = []
                    for p, w in zip(p_list, w_list):
                        if w is not p:
                            copy_dsts.append(p)
                            copy_srcs.append(w if w.dtype == p.dtype else w.to(dtype=p.dtype))
                    if len(copy_dsts) >= 2:
                        torch._foreach_copy_(copy_dsts, copy_srcs)
                    elif len(copy_dsts) == 1:
                        copy_dsts[0].copy_(copy_srcs[0])

            # Flush foreach AdamW buckets (preserves fp32 exp_avg_sq per P2.10 fix!).
            for (_dev, w_dtype, p_dtype, m_dtype, t), items in adam_buckets.items():
                ps = [it[0] for it in items]
                ws = [it[1] for it in items]
                gs = [it[2] for it in items]
                ms = [it[3] for it in items]
                vs = [it[4] for it in items]
                bc1 = 1.0 - (beta1 ** t)
                bc2 = 1.0 - (beta2 ** t)
                step_size = lr / bc1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
                if len(items) >= 2:
                    gs_m = [g.to(dtype=m_dtype) for g in gs] if any(g.dtype != m_dtype for g in gs) else gs
                    gs_f32 = [g.float() for g in gs]
                    torch._foreach_mul_(ms, beta1)
                    torch._foreach_add_(ms, gs_m, alpha=1.0 - beta1)
                    torch._foreach_mul_(vs, beta2)
                    torch._foreach_addcmul_(vs, gs_f32, gs_f32, value=1.0 - beta2)
                    denoms = torch._foreach_sqrt(vs)
                    torch._foreach_mul_(denoms, inv_sqrt_bc2)
                    torch._foreach_add_(denoms, eps)
                    ms_f32 = [m.float() for m in ms] if m_dtype != torch.float32 else ms
                    upds = torch._foreach_div(ms_f32, denoms)
                    upds_w = [u.to(dtype=w_dtype) for u in upds] if w_dtype != torch.float32 else upds
                    if wd != 0.0:
                        if cautious_wd:
                            wd_masks = [(u * w >= 0).to(dtype=w_dtype) for w, u in zip(ws, upds_w)]
                            torch._foreach_addcmul_(ws, ws, wd_masks, value=-lr * wd)
                        else:
                            torch._foreach_mul_(ws, 1.0 - lr * wd)
                    torch._foreach_add_(ws, upds_w, alpha=-step_size)
                    copy_dsts_a: list[torch.Tensor] = []
                    copy_srcs_a: list[torch.Tensor] = []
                    for p, w in zip(ps, ws):
                        if w is not p:
                            copy_dsts_a.append(p)
                            copy_srcs_a.append(w if w.dtype == p.dtype else w.to(dtype=p.dtype))
                    if len(copy_dsts_a) >= 2:
                        torch._foreach_copy_(copy_dsts_a, copy_srcs_a)
                    elif len(copy_dsts_a) == 1:
                        copy_dsts_a[0].copy_(copy_srcs_a[0])
                else:
                    p, w, g, m, v, _ = items[0]
                    g_f = g.to(dtype=m_dtype)
                    g_f32 = g.float()
                    m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)
                    denom = (v.float().sqrt() * inv_sqrt_bc2).add_(eps)
                    upd_w = (m.float() / denom).to(dtype=w_dtype)
                    if wd != 0.0:
                        if cautious_wd:
                            wd_mask = (upd_w * w >= 0).to(dtype=w_dtype)
                            w.addcmul_(w, wd_mask, value=-lr * wd)
                        else:
                            w.mul_(1.0 - lr * wd)
                    w.add_(upd_w, alpha=-step_size)
                    if w is not p:
                        p.copy_(w.to(dtype=p.dtype))

        return loss

def _masked_pointer_log_probs_and_targets(
    logits: torch.Tensor,
    ptr_idx: torch.Tensor,
    hm: torch.Tensor,
    patch_mask: torch.Tensor | None = None,
    teacher_hm: torch.Tensor | None = None,
    teacher_kd_lambda: float = 0.0,
    teacher_kd_temp: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute patch-mask-safe log_probs, probs, renormalized target heatmap, CE, KL, and valid masks.

    Optional drop-in teacher soft-heatmap KD hook (zero overhead when `teacher_hm is None` or
    `teacher_kd_lambda <= 0.0`): blends normalized `hm` with sparse teacher distribution `teacher_hm`
    via `(1 - lambda) * hm + lambda * p_teacher` and adds temperature-scaled KD KL `(tau^2) * KL(p_s(tau) || p_t)`
    on rows where `teacher_hm` has positive mass.
    """
    use_kd = (teacher_hm is not None) and (float(teacher_kd_lambda) > 0.0)
    lam = float(max(0.0, min(1.0, teacher_kd_lambda))) if use_kd else 0.0
    tau = max(1e-3, float(teacher_kd_temp))

    if patch_mask is None:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        hm_f = hm.clamp_min(0.0)
        hm_sum = hm_f.sum(dim=-1, keepdim=True)
        has_hm = hm_sum.squeeze(-1) > 1e-6
        hm_norm = hm_f / hm_sum.clamp_min(1e-8)
        if use_kd and teacher_hm is not None:
            t_f = teacher_hm.to(device=logits.device, dtype=logits.dtype).clamp_min(0.0)
            t_sum = t_f.sum(dim=-1, keepdim=True)
            has_t = t_sum.squeeze(-1) > 1e-6
            t_norm = t_f / t_sum.clamp_min(1e-8)
            blend = torch.where(has_hm.unsqueeze(-1), (1.0 - lam) * hm_norm + lam * t_norm, t_norm)
            hm_target = torch.where(has_t.unsqueeze(-1), blend, hm_norm)
            has_hm = has_hm | has_t
        else:
            hm_target = hm_norm
            has_t = None
            t_norm = None
        per_ce_raw = F.cross_entropy(logits, ptr_idx, reduction="none")
        per_kl = F.kl_div(log_probs, hm_target.clamp_min(1e-8), reduction="none").sum(dim=-1)
        per_kl = torch.where(has_hm, per_kl, torch.zeros_like(per_kl))
        if use_kd and has_t is not None and t_norm is not None:
            log_p_tau = F.log_softmax(logits / tau, dim=-1)
            t_logits = torch.where(t_norm > 0.0, torch.log(t_norm.clamp_min(1e-8)), torch.full_like(t_norm, float("-inf")))
            t_tau = torch.where(has_t.unsqueeze(-1), F.softmax(t_logits / tau, dim=-1), torch.zeros_like(t_norm))
            kd_kl = F.kl_div(log_p_tau, t_tau.clamp_min(1e-8), reduction="none").sum(dim=-1) * (tau * tau)
            per_kl = per_kl + torch.where(has_t, 0.5 * lam * kd_kl, torch.zeros_like(kd_kl))
        gt_kept = torch.ones((logits.shape[0],), device=logits.device, dtype=torch.bool)
        return log_probs, probs, hm_target, per_ce_raw, per_kl, gt_kept

    pm = patch_mask.to(device=logits.device, dtype=torch.bool)
    row_has_any = pm.any(dim=-1, keepdim=True)
    pm_safe = torch.where(row_has_any, pm, torch.ones_like(pm))
    masked_logits = logits.masked_fill(~pm_safe, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    # Replace -inf on dropped slots strictly after masking probs so 0 * (-inf) never produces NaN.
    probs = torch.where(pm, log_probs.exp(), torch.zeros_like(logits))
    log_probs_safe = torch.where(pm, log_probs, torch.zeros_like(log_probs))

    gt_kept = pm.gather(dim=-1, index=ptr_idx.unsqueeze(-1)).squeeze(-1)
    ce_gathered = -log_probs_safe.gather(dim=-1, index=ptr_idx.unsqueeze(-1)).squeeze(-1)
    per_ce_raw = torch.where(gt_kept, ce_gathered, torch.zeros_like(ce_gathered))

    hm_m = torch.where(pm, hm.clamp_min(0.0), torch.zeros_like(hm))
    hm_sum = hm_m.sum(dim=-1, keepdim=True)
    has_hm = hm_sum.squeeze(-1) > 1e-6
    hm_norm = hm_m / hm_sum.clamp_min(1e-8)
    if use_kd and teacher_hm is not None:
        t_m = torch.where(pm, teacher_hm.to(device=logits.device, dtype=logits.dtype).clamp_min(0.0), torch.zeros_like(hm))
        t_sum = t_m.sum(dim=-1, keepdim=True)
        has_t = t_sum.squeeze(-1) > 1e-6
        t_norm = t_m / t_sum.clamp_min(1e-8)
        blend = torch.where(has_hm.unsqueeze(-1), (1.0 - lam) * hm_norm + lam * t_norm, t_norm)
        hm_target = torch.where(has_t.unsqueeze(-1), blend, hm_norm)
        has_hm = has_hm | has_t
    else:
        hm_target = hm_norm
        has_t = None
        t_norm = None
    kl_term = hm_target * (torch.log(hm_target.clamp_min(1e-8)) - log_probs_safe)
    kl_term = torch.where(pm & (hm_target > 0.0), kl_term, torch.zeros_like(kl_term))
    per_kl = torch.where(has_hm, kl_term.sum(dim=-1), torch.zeros_like(per_ce_raw))
    if use_kd and has_t is not None and t_norm is not None:
        log_p_tau = F.log_softmax((logits / tau).masked_fill(~pm_safe, float("-inf")), dim=-1)
        log_p_tau_safe = torch.where(pm, log_p_tau, torch.zeros_like(log_p_tau))
        t_valid = pm & (t_norm > 0.0)
        t_logits = torch.where(t_valid, torch.log(t_norm.clamp_min(1e-8)), torch.full_like(t_norm, float("-inf")))
        t_logits_safe = torch.where(has_t.unsqueeze(-1), t_logits, torch.zeros_like(t_norm))
        t_tau = torch.where(has_t.unsqueeze(-1) & t_valid, F.softmax(t_logits_safe / tau, dim=-1), torch.zeros_like(t_norm))
        kd_term = t_tau * (torch.log(t_tau.clamp_min(1e-8)) - log_p_tau_safe)
        kd_term = torch.where(pm & (t_tau > 0.0), kd_term, torch.zeros_like(kd_term))
        per_kl = per_kl + torch.where(has_t, 0.5 * lam * (tau * tau) * kd_term.sum(dim=-1), torch.zeros_like(per_ce_raw))
    return log_probs_safe, probs, hm_target, per_ce_raw, per_kl, gt_kept


class SparseTeacherHeatmapStore:
    """Drop-in sparse top-K (default 16) teacher soft-heatmap lookup table.

    Loads a `.pt` file or directory of `.pt` shards containing:
      - `keys`: list[str] (matching `make_grpo_ref_key(image_sha256, instruction)`)
      - `indices`: Tensor[N, K] (uint16 / int32 patch indices)
      - `probs`: Tensor[N, K] (fp16 / fp32 probabilities)
      - `num_patches`: int (optional, e.g. 1008)
    Zero overhead when not configured.
    """

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        files = sorted(p.glob("*.pt")) if p.is_dir() else ([p] if p.is_file() else [])
        if not files:
            raise FileNotFoundError(f"SparseTeacherHeatmapStore: no .pt files found at {p}")
        self._table: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.num_patches: int | None = None
        for fp in files:
            blob = torch.load(fp, map_location="cpu", weights_only=False)
            keys = blob["keys"]
            indices = blob["indices"].to(torch.long)
            probs = blob["probs"].to(torch.float32)
            if "num_patches" in blob and self.num_patches is None:
                self.num_patches = int(blob["num_patches"])
            for i, k in enumerate(keys):
                self._table[str(k)] = (indices[i], probs[i])

    def __len__(self) -> int:
        return len(self._table)

    def lookup_dense_batch(
        self,
        keys: Sequence[str | None] | None,
        num_patches: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if not keys:
            return None
        b = len(keys)
        dense: torch.Tensor | None = None
        for i, k in enumerate(keys):
            if not k:
                continue
            hit = self._table.get(str(k))
            if hit is None:
                continue
            if dense is None:
                dense = torch.zeros((b, int(num_patches)), dtype=torch.float32)
            idxs, probs = hit
            valid = (idxs >= 0) & (idxs < int(num_patches)) & (probs > 0.0)
            if bool(valid.any()):
                dense[i].scatter_add_(0, idxs[valid], probs[valid])
        return dense.to(device=device, non_blocking=True) if dense is not None else None

class HardFocusGroundingLoss(nn.Module):
    """Static-shape Stage A grounding loss with Focal + Small-Target + Rho-1 masking.

    Combines:
      1. Focal pointer cross-entropy weighting: (1 - p_t) ** focal_gamma
      2. Small-target inverse-area weighting for boxes smaller than small_target_px
      3. Rho-1 style top-k hard-sample static loss masking via topk + scatter_
         (100% static tensor shapes, ZERO dynamic nonzero/masked_select for XLA).
      4. Gaussian heatmap KL + subpatch L1 + differentiable bbox IoU/center aux
         matching training/train_executioner.py compute_stage_a_grounding_loss().
    """

    def __init__(
        self,
        grid_h: int = 13,
        grid_w: int = 16,
        img_h: int = 416,
        img_w: int = 512,
        focal_gamma: float = 2.0,
        small_target_px: float = 25.0,
        max_small_target_weight: float = 4.0,
        area_power: float = 0.5,
        rho1_keep_ratio: float = 0.6,
        kl_weight: float = 1.0,
        subpatch_weight: float = 0.5,
        iou_weight: float = 0.5,
        detach_weights: bool = True,
        noise_ref_max: float | None = None,
        rho1_mode: str = "excess",
        noise_ref_quantile: float | None = None,
        outlier_mad_mult: float = 3.0,
        gui_g2_weight: float = 0.0,
        gui_g2_alpha: float = 0.5,
        gui_g2_min_sigma_norm: float = 12.0,
        teacher_kd_lambda: float = 0.0,
        teacher_kd_temp: float = 1.5,
        subpatch_gate_mode: str = "none",
        subpatch_gate_topk: int = 3,
    ) -> None:
        super().__init__()
        if not (0.0 < rho1_keep_ratio <= 1.0):
            raise ValueError(f"rho1_keep_ratio must be in (0, 1], got {rho1_keep_ratio!r}")
        if focal_gamma < 0.0:
            raise ValueError(f"focal_gamma must be >= 0, got {focal_gamma!r}")
        if small_target_px <= 0.0:
            raise ValueError(f"small_target_px must be > 0, got {small_target_px!r}")
        if max_small_target_weight < 1.0:
            raise ValueError(f"max_small_target_weight must be >= 1.0, got {max_small_target_weight!r}")
        if noise_ref_max is not None and (not math.isfinite(noise_ref_max) or noise_ref_max <= 0.0):
            raise ValueError(f"noise_ref_max must be positive finite or None, got {noise_ref_max!r}")
        if rho1_mode not in ("excess", "frozen_ref", "robust_trim", "off"):
            raise ValueError(f"rho1_mode must be excess/frozen_ref/robust_trim/off, got {rho1_mode!r}")
        if noise_ref_quantile is not None and not (0.0 < noise_ref_quantile < 1.0):
            raise ValueError(f"noise_ref_quantile must be in (0, 1) or None, got {noise_ref_quantile!r}")
        if outlier_mad_mult <= 0.0 or not math.isfinite(outlier_mad_mult):
            raise ValueError(f"outlier_mad_mult must be positive finite, got {outlier_mad_mult!r}")

        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.img_h = float(img_h)
        self.img_w = float(img_w)
        self.focal_gamma = float(focal_gamma)
        self.small_target_px = float(small_target_px)
        self.max_small_target_weight = float(max_small_target_weight)
        self.area_power = float(area_power)
        self.rho1_keep_ratio = float(rho1_keep_ratio)
        self.kl_weight = float(kl_weight)
        self.subpatch_weight = float(subpatch_weight)
        self.iou_weight = float(iou_weight)
        self.detach_weights = bool(detach_weights)
        self.noise_ref_max = float(noise_ref_max) if noise_ref_max is not None else None
        self.rho1_mode = str(rho1_mode)
        self.noise_ref_quantile = float(noise_ref_quantile) if noise_ref_quantile is not None else None
        self.outlier_mad_mult = float(outlier_mad_mult)
        self.gui_g2_weight = float(gui_g2_weight)
        self.gui_g2_alpha = float(gui_g2_alpha)
        self.gui_g2_min_sigma_norm = float(gui_g2_min_sigma_norm)
        self.teacher_kd_lambda = float(teacher_kd_lambda)
        self.teacher_kd_temp = float(teacher_kd_temp)
        # v12_14 gated subpatch loss config (cat5, 2026-12-23)
        self.subpatch_gate_mode = str(subpatch_gate_mode)
        self.subpatch_gate_topk = int(subpatch_gate_topk)

    def _compute_small_target_weights(
        self,
        bbox_norm1000: torch.Tensor,
        orig_wh: torch.Tensor | None = None,
        is_point_only: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if orig_wh is not None:
            ow = orig_wh[:, 0].float().clamp_min(1.0)
            oh = orig_wh[:, 1].float().clamp_min(1.0)
            # Audit #1 P2-1: when target_bbox_norm1000 is in letterboxed Stage-1 space,
            # scale orig_wh by letterbox aspect ratio so portrait/ultrawide padded axes
            # are not underestimated by 2x-3.9x!
            lb_scale = torch.minimum(self.img_w / ow, self.img_h / oh)
            eff_w = (self.img_w / lb_scale).clamp_min(1.0)
            eff_h = (self.img_h / lb_scale).clamp_min(1.0)
            # Only apply letterbox correction when orig_wh differs meaningfully from canvas
            use_lb = (ow > self.img_w * 1.01) | (oh > self.img_h * 1.01)
            ow_eff = torch.where(use_lb, eff_w, ow)
            oh_eff = torch.where(use_lb, eff_h, oh)
        else:
            ow_eff = self.img_w
            oh_eff = self.img_h
        w_px = (bbox_norm1000[:, 2] - bbox_norm1000[:, 0]).clamp_min(0.0) * (ow_eff / 1000.0)
        h_px = (bbox_norm1000[:, 3] - bbox_norm1000[:, 1]).clamp_min(0.0) * (oh_eff / 1000.0)
        area_px = (w_px * h_px).clamp_min(1.0)
        ref_area = self.small_target_px * self.small_target_px
        inv_area_w = (ref_area / area_px).pow(self.area_power).clamp(1.0, self.max_small_target_weight)
        is_small = torch.minimum(w_px, h_px) < self.small_target_px
        ones = torch.ones_like(inv_area_w)
        sw = torch.where(is_small, inv_area_w, ones)
        if is_point_only is not None:
            pt_mask = is_point_only.to(dtype=torch.bool)
            sw = torch.where(pt_mask, ones, sw)
        return sw

    def _static_masked_median(self, values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Exact static-shape median over valid entries only (no nonzero/masked_select/host sync)."""
        vals = values.float()
        bsz = vals.size(0)
        # Put invalid entries at -1e9 so all valid entries occupy indices [0, n_valid - 1] sorted desc.
        masked = torch.where(valid_mask, vals, torch.full_like(vals, -1e9))
        sorted_desc, _ = torch.sort(masked, dim=0, descending=True)
        n_valid = valid_mask.long().sum().clamp(min=1, max=bsz)
        mid_hi = ((n_valid - 1) // 2).clamp(min=0, max=bsz - 1)
        mid_lo = (n_valid // 2).clamp(min=0, max=bsz - 1)
        return 0.5 * (sorted_desc.gather(0, mid_hi.unsqueeze(0)) + sorted_desc.gather(0, mid_lo.unsqueeze(0))).squeeze(0)

    def _static_masked_quantile(self, values: torch.Tensor, valid_mask: torch.Tensor, q: float) -> torch.Tensor:
        """Exact static-shape upper quantile over valid entries only (descending sort + gather)."""
        vals = values.float()
        bsz = vals.size(0)
        masked = torch.where(valid_mask, vals, torch.full_like(vals, -1e9))
        sorted_desc, _ = torch.sort(masked, dim=0, descending=True)
        n_valid = valid_mask.float().sum().clamp_min(1.0)
        # q=0.90 -> rank from top is ~0.10 * (n_valid - 1)
        rank_from_top = torch.round((1.0 - float(q)) * (n_valid - 1.0)).long().clamp(min=0, max=bsz - 1)
        return sorted_desc.gather(0, rank_from_top.unsqueeze(0)).squeeze(0)

    def _compute_rho1_static_mask(
        self,
        per_sample_loss: torch.Tensor,
        ref_losses: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = per_sample_loss.size(0)
        student_det = per_sample_loss.detach().float()
        valid_b = (sample_weight.detach().float() > 0.0) if sample_weight is not None else torch.ones_like(student_det, dtype=torch.bool)

        if self.rho1_mode == "off":
            return valid_b.to(dtype=student_det.dtype), student_det

        if self.rho1_mode == "robust_trim":
            # Keep ALL normal and hard-clean valid samples; trim only extreme outliers > median + k * MAD_scaled.
            med = self._static_masked_median(student_det, valid_b)
            abs_dev = (student_det - med).abs()
            mad = self._static_masked_median(abs_dev, valid_b)
            sigma = (1.4826 * mad).clamp_min(1e-4)
            thr = med + self.outlier_mad_mult * sigma
            keep = valid_b & (student_det <= thr)
            # Safety floor: never trim the entire batch (keep minimum-loss valid entry if all tied/high).
            has_any = keep.any()
            min_idx = torch.argmin(torch.where(valid_b, student_det, torch.full_like(student_det, 1e9)))
            fallback = torch.zeros_like(student_det)
            fallback.scatter_(0, min_idx.unsqueeze(0), 1.0)
            mask = torch.where(has_any, keep.to(dtype=student_det.dtype), fallback * valid_b.to(dtype=student_det.dtype))
            return mask, (student_det - med)

        if self.rho1_mode == "frozen_ref" and ref_losses is None:
            raise ValueError("rho1_mode='frozen_ref' requires converged frozen ref_losses")

        k = max(1, min(bsz, int(round(bsz * self.rho1_keep_ratio))))
        if ref_losses is not None:
            ref_det = ref_losses.detach().float()
            excess = student_det - ref_det
            noisy_mask = torch.zeros_like(valid_b)
            if self.noise_ref_max is not None:
                noisy_mask = noisy_mask | (ref_det > self.noise_ref_max)
            if self.noise_ref_quantile is not None:
                q_thr = self._static_masked_quantile(ref_det, valid_b, self.noise_ref_quantile)
                noisy_mask = noisy_mask | (ref_det > q_thr)
            score = torch.where(noisy_mask, torch.full_like(excess, -1e9), excess)
        else:
            excess = student_det
            noisy_mask = torch.zeros_like(valid_b)
            score = student_det

        # P0-2 fix: padded tail slots (sample_weight <= 0) must NEVER steal Rho-1 top-k quota!
        score = torch.where(valid_b, score, torch.full_like(score, -1e9))

        if k == bsz:
            mask = torch.ones_like(score)
        else:
            # Static-shape top-k selection + scatter_ into a 0/1 mask (no nonzero/masked_select).
            _, topk_idx = torch.topk(score, k=k, dim=0, largest=True, sorted=False)
            mask = torch.zeros_like(score)
            mask.scatter_(0, topk_idx, 1.0)

        mask = mask * valid_b.to(dtype=mask.dtype) * (~noisy_mask).to(dtype=mask.dtype)
        return mask, excess

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        ref_losses: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits = pred["pointer_logits"].float()  # [B, P]
        sub_xy = pred["subpatch_xy"].float()  # [B, 2]
        ptr_idx = targets["pointer_idx"].long()  # [B]
        hm = targets["gaussian_heatmap"].float()  # [B, P]
        sub_tgt = targets["subpatch_xy"].float()  # [B, 2]
        bbox_tgt = targets["target_bbox_norm1000"].float()  # [B, 4]

        eff_pmask = patch_mask if patch_mask is not None else pred.get("kept_patch_mask")
        teacher_hm = targets.get("teacher_heatmap") if self.teacher_kd_lambda > 0.0 else None
        _, probs, _, per_ce_raw, per_kl, gt_kept = _masked_pointer_log_probs_and_targets(
            logits,
            ptr_idx,
            hm,
            patch_mask=eff_pmask,
            teacher_hm=teacher_hm,
            teacher_kd_lambda=self.teacher_kd_lambda,
            teacher_kd_temp=self.teacher_kd_temp,
        )
        # Gather true-class probability for focal pointer weighting (pure static shape).
        p_t = probs.gather(dim=-1, index=ptr_idx.unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1.0)
        focal_w = (1.0 - p_t).pow(self.focal_gamma)
        if self.detach_weights:
            focal_w = focal_w.detach()

        per_ce = per_ce_raw * focal_w
        # --- v12_14 gated subpatch loss (P0-6 fix: outside rho1_mask, hit-normalized!) ---
        _sub_gate: torch.Tensor | None = None
        if self.subpatch_gate_mode != "none":
            _sub_gate = make_hit_gate(
                logits,
                ptr_idx,
                mode=self.subpatch_gate_mode,
                topk=self.subpatch_gate_topk,
            ).detach()  # [B]
            _pred_offset = sub_xy - 0.5
            _tgt_offset = sub_tgt - 0.5
            _per_sub_sample, _ = gated_smooth_l1(_pred_offset, _tgt_offset, _sub_gate, beta=0.1)
            per_sub = _per_sub_sample  # [B]
        else:
            per_sub = F.l1_loss(sub_xy, sub_tgt, reduction="none").mean(dim=-1)

        ys = (torch.arange(self.grid_h, device=logits.device, dtype=torch.float32) + 0.5) / float(self.grid_h) * 1000.0
        xs = (torch.arange(self.grid_w, device=logits.device, dtype=torch.float32) + 0.5) / float(self.grid_w) * 1000.0
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pred_cx = (probs * xx.reshape(1, -1)).sum(dim=-1)
        pred_cy = (probs * yy.reshape(1, -1)).sum(dim=-1)

        half_w = 500.0 / float(self.grid_w)
        half_h = 500.0 / float(self.grid_h)
        px0, py0 = pred_cx - half_w, pred_cy - half_h
        px1, py1 = pred_cx + half_w, pred_cy + half_h
        tx0, ty0, tx1, ty1 = bbox_tgt[:, 0], bbox_tgt[:, 1], bbox_tgt[:, 2], bbox_tgt[:, 3]
        ix0, iy0 = torch.maximum(px0, tx0), torch.maximum(py0, ty0)
        ix1, iy1 = torch.minimum(px1, tx1), torch.minimum(py1, ty1)
        inter = (ix1 - ix0).clamp_min(0.0) * (iy1 - iy0).clamp_min(0.0)
        area_p = (px1 - px0).clamp_min(0.0) * (py1 - py0).clamp_min(0.0)
        area_t = (tx1 - tx0).clamp_min(0.0) * (ty1 - ty0).clamp_min(0.0)
        iou = inter / (area_p + area_t - inter).clamp_min(1e-6)
        tgt_pt = targets.get("target_point_norm1000")
        if tgt_pt is not None:
            tcx = tgt_pt[:, 0].float().clamp(0.0, 1000.0)
            tcy = tgt_pt[:, 1].float().clamp(0.0, 1000.0)
        else:
            tcx = 0.5 * (tx0 + tx1)
            tcy = 0.5 * (ty0 + ty1)
        center_l1 = (torch.abs(pred_cx - tcx) + torch.abs(pred_cy - tcy)) / 1000.0
        is_pt = targets.get("is_point_only")
        if is_pt is not None:
            pt_mask = is_pt.to(dtype=torch.bool)
            iou_term = torch.where(pt_mask, torch.zeros_like(iou), 1.0 - iou)
        else:
            pt_mask = None
            iou_term = 1.0 - iou
        per_iou = iou_term + center_l1
        per_gui_g2 = gui_g2_gaussian_soft_point_loss(
            pred_xy_norm1000=torch.stack([pred_cx, pred_cy], dim=-1),
            target_bbox_norm1000=bbox_tgt,
            target_point_norm1000=torch.stack([tcx, tcy], dim=-1),
            alpha=self.gui_g2_alpha,
            min_sigma_norm=self.gui_g2_min_sigma_norm,
        )

        per_raw_total = (
            per_ce_raw
            + self.kl_weight * per_kl
            + self.subpatch_weight * per_sub
            + self.iou_weight * per_iou
            + self.gui_g2_weight * per_gui_g2
        )
        # Zero sample weight when GT patch itself was dropped by visual token pruning.
        gt_kept_f = gt_kept.to(dtype=torch.float32)
        eff_sample_w = (sample_weight.float() * gt_kept_f) if sample_weight is not None else gt_kept_f
        small_w = self._compute_small_target_weights(
            bbox_tgt,
            orig_wh=targets.get("orig_wh"),
            is_point_only=pt_mask,
        )
        rho1_mask, rho1_excess = self._compute_rho1_static_mask(
            per_raw_total, ref_losses=ref_losses, sample_weight=eff_sample_w
        )

        combined_w = small_w * rho1_mask * eff_sample_w
        if self.detach_weights:
            combined_w = combined_w.detach()

        denom = combined_w.sum().clamp_min(1.0)
        l_ce = (per_ce * combined_w).sum() / denom
        l_kl = (per_kl * combined_w).sum() / denom
        if _sub_gate is not None:
            # P0-6 fix: compute gated sub-patch loss OUTSIDE rho1_mask (rho1 drops easy hits!)
            # and normalize by hit-weighted gate mass (prevents 1/hit_rate dilution!).
            sub_w = small_w * eff_sample_w
            if self.detach_weights:
                sub_w = sub_w.detach()
            sub_denom = (_sub_gate * sub_w).sum().clamp_min(1.0)
            l_sub = (per_sub * sub_w).sum() / sub_denom
        else:
            l_sub = (per_sub * combined_w).sum() / denom
        # R2-P1-2 fix: train SubPatchOffsetHead log_sigma with gated Gaussian NLL when uncertainty is enabled!
        sub_log_sigma = pred.get("subpatch_log_sigma")
        l_sub_nll: torch.Tensor | None = None
        if sub_log_sigma is not None:
            _nll_gate = _sub_gate if _sub_gate is not None else torch.ones_like(ptr_idx, dtype=torch.float32)
            _per_sub_nll_raw, _ = gated_gaussian_nll(sub_xy - 0.5, sub_tgt - 0.5, sub_log_sigma, _nll_gate)
            _nll_shift = -(0.5 * math.log(2.0 * math.pi) + LOG_SIGMA_MIN)
            _per_sub_nll = _per_sub_nll_raw + _nll_shift * _nll_gate
            _nll_w = small_w * eff_sample_w
            if self.detach_weights:
                _nll_w = _nll_w.detach()
            _nll_denom = (_nll_gate * _nll_w).sum().clamp_min(1.0)
            l_sub_nll = (_per_sub_nll * _nll_w).sum() / _nll_denom
        l_iou = (per_iou * combined_w).sum() / denom
        l_gui_g2 = (per_gui_g2 * combined_w).sum() / denom
        total = (
            l_ce
            + self.kl_weight * l_kl
            + self.subpatch_weight * l_sub
            + (0.1 * self.subpatch_weight * l_sub_nll if l_sub_nll is not None else 0.0)
            + self.iou_weight * l_iou
            + self.gui_g2_weight * l_gui_g2
        )

        out_parts = {
            "total": total,
            "ptr_ce_focal": l_ce,
            "hm_kl": l_kl,
            "sub_l1": l_sub,
            "iou_aux": l_iou,
            "gui_g2_aux": l_gui_g2,
            "rho1_mask": rho1_mask.detach(),
            "rho1_excess": rho1_excess.detach(),
            "per_sample_raw_loss": per_raw_total.detach(),
            "small_target_weight": small_w.detach(),
            "focal_weight": focal_w.detach(),
            "active_fraction": rho1_mask.mean().detach(),
        }
        if l_sub_nll is not None:
            out_parts["sub_nll"] = l_sub_nll
        return total, out_parts

def compute_per_sample_grounding_loss(
    pred: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    grid_h: int = 13,
    grid_w: int = 16,
    kl_weight: float = 1.0,
    subpatch_weight: float = 0.5,
    iou_weight: float = 0.5,
    gui_g2_weight: float = 0.0,
    gui_g2_alpha: float = 0.5,
    gui_g2_min_sigma_norm: float = 15.0,
    patch_mask: torch.Tensor | None = None,
    subpatch_gate_mode: str = "none",
    subpatch_gate_topk: int = 3,
) -> torch.Tensor:
    """Compute detached-compatible per-sample raw grounding loss [B] for Rho-1 reference scoring.

    Mirrors the per-sample raw total in `HardFocusGroundingLoss.forward` (unweighted pointer CE +
    heatmap KL + subpatch L1 + IoU/center aux + optional GUI-G2 soft point loss).
    """
    logits = pred["pointer_logits"].float()  # [B, P]
    sub_xy = pred["subpatch_xy"].float()  # [B, 2]
    ptr_idx = targets["pointer_idx"].long()  # [B]
    hm_raw = targets.get("target_heatmap")
    if hm_raw is None:
        hm_raw = targets["gaussian_heatmap"]
    hm = hm_raw.float()  # [B, P]
    sub_raw = targets.get("subpatch_target")
    if sub_raw is None:
        sub_raw = targets["subpatch_xy"]
    sub_tgt = sub_raw.float()  # [B, 2]
    bbox_tgt = targets["target_bbox_norm1000"].float()  # [B, 4]

    eff_pmask = patch_mask if patch_mask is not None else pred.get("kept_patch_mask")
    _, probs, _, per_ce_raw, per_kl, _ = _masked_pointer_log_probs_and_targets(
        logits,
        ptr_idx,
        hm,
        patch_mask=eff_pmask,
    )
    # --- v12_14 gated subpatch loss (cat5, 2026-12-23) ---
    if subpatch_gate_mode != "none":
        _gate = make_hit_gate(
            logits, ptr_idx,
            mode=subpatch_gate_mode,
            topk=subpatch_gate_topk,
        ).detach()  # [B]
        _pred_offset = sub_xy - 0.5
        _tgt_offset = sub_tgt - 0.5
        per_sub, _ = gated_smooth_l1(_pred_offset, _tgt_offset, _gate, beta=0.1)
    else:
        per_sub = F.l1_loss(sub_xy, sub_tgt, reduction="none").mean(dim=-1)

    ys = (torch.arange(int(grid_h), device=logits.device, dtype=torch.float32) + 0.5) / float(grid_h) * 1000.0
    xs = (torch.arange(int(grid_w), device=logits.device, dtype=torch.float32) + 0.5) / float(grid_w) * 1000.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    pred_cx = (probs * xx.reshape(1, -1)).sum(dim=-1)
    pred_cy = (probs * yy.reshape(1, -1)).sum(dim=-1)

    half_w = 500.0 / float(grid_w)
    half_h = 500.0 / float(grid_h)
    px0, py0 = pred_cx - half_w, pred_cy - half_h
    px1, py1 = pred_cx + half_w, pred_cy + half_h
    tx0, ty0, tx1, ty1 = bbox_tgt[:, 0], bbox_tgt[:, 1], bbox_tgt[:, 2], bbox_tgt[:, 3]
    ix0, iy0 = torch.maximum(px0, tx0), torch.maximum(py0, ty0)
    ix1, iy1 = torch.minimum(px1, tx1), torch.minimum(py1, ty1)
    inter = (ix1 - ix0).clamp_min(0.0) * (iy1 - iy0).clamp_min(0.0)
    area_p = (px1 - px0).clamp_min(0.0) * (py1 - py0).clamp_min(0.0)
    area_t = (tx1 - tx0).clamp_min(0.0) * (ty1 - ty0).clamp_min(0.0)
    iou = inter / (area_p + area_t - inter).clamp_min(1e-6)
    tgt_pt = targets.get("target_point_norm1000")
    if tgt_pt is not None:
        tcx = tgt_pt[:, 0].float().clamp(0.0, 1000.0)
        tcy = tgt_pt[:, 1].float().clamp(0.0, 1000.0)
    else:
        tcx = 0.5 * (tx0 + tx1)
        tcy = 0.5 * (ty0 + ty1)
    center_l1 = (torch.abs(pred_cx - tcx) + torch.abs(pred_cy - tcy)) / 1000.0
    is_pt = targets.get("is_point_only")
    if is_pt is not None:
        pt_mask = is_pt.to(dtype=torch.bool)
        iou_term = torch.where(pt_mask, torch.zeros_like(iou), 1.0 - iou)
    else:
        iou_term = 1.0 - iou
    per_iou = iou_term + center_l1
    per_raw_total = (
        per_ce_raw
        + float(kl_weight) * per_kl
        + float(subpatch_weight) * per_sub
        + float(iou_weight) * per_iou
    )
    if float(gui_g2_weight) > 0.0:
        per_gui_g2 = gui_g2_gaussian_soft_point_loss(
            pred_xy_norm1000=torch.stack([pred_cx, pred_cy], dim=-1),
            target_bbox_norm1000=bbox_tgt,
            target_point_norm1000=torch.stack([tcx, tcy], dim=-1),
            alpha=float(gui_g2_alpha),
            min_sigma_norm=float(gui_g2_min_sigma_norm),
        )
        per_raw_total = per_raw_total + float(gui_g2_weight) * per_gui_g2
    return per_raw_total


class TrueRho1ReferenceScorer(nn.Module):
    """Frozen or slow-EMA reference scorer producing detached [B] ref_losses for Rho-1.

    Always maintains reference parameters in FP32 to prevent BF16 half-ULP quantization
    stalls at high EMA decays (e.g. 0.999 -> delta=0.001 < 0.0039 BF16 half-ULP).
    Supports optional calibration gating so uncalibrated random-init reference heads
    never invert early excess scores (student - ref).
    Uses zero host syncs and static shapes.
    """

    def __init__(
        self,
        ref_module: nn.Module,
        mode: str = "ema",
        ema_decay: float = 0.999,
        calibrated: bool = True,
    ) -> None:
        super().__init__()
        if mode not in ("ema", "frozen"):
            raise ValueError(f"mode must be 'ema' or 'frozen', got {mode!r}")
        if not (0.0 <= ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay!r}")
        self.mode = mode
        self.ema_decay = float(ema_decay)
        self.is_calibrated = bool(calibrated)
        # Force FP32 master weights on the tiny reference head (no BF16 EMA stall!).
        self.ref_module = ref_module.float()
        for p in self.ref_module.parameters():
            p.requires_grad_(False)
        self.ref_module.eval()

    @torch.no_grad()
    def sync_from_student(self, student_module: nn.Module) -> None:
        """Copy student weights into FP32 reference module and mark calibrated."""
        for p_ref, p_stu in zip(self.ref_module.parameters(), student_module.parameters()):
            p_ref.data.copy_(p_stu.data.float())
        self.is_calibrated = True

    @torch.no_grad()
    def update_ema(self, student_module: nn.Module) -> None:
        if self.mode != "ema":
            return
        d = self.ema_decay
        for p_ref, p_stu in zip(self.ref_module.parameters(), student_module.parameters()):
            p_ref.data.mul_(d).add_(p_stu.data.float(), alpha=1.0 - d)

    @torch.no_grad()
    def score_head(
        self,
        act_hidden: torch.Tensor,
        patch_tokens: torch.Tensor,
        targets: dict[str, torch.Tensor],
        grid_h: int = 13,
        grid_w: int = 16,
        patch_mask: torch.Tensor | None = None,
        kl_weight: float = 1.0,
        subpatch_weight: float = 0.5,
        iou_weight: float = 0.5,
    ) -> torch.Tensor | None:
        if not self.is_calibrated:
            return None
        pred_ref = self.ref_module(act_hidden.detach().float(), patch_tokens.detach().float(), patch_mask)
        return compute_per_sample_grounding_loss(
            pred_ref,
            targets,
            grid_h=grid_h,
            grid_w=grid_w,
            kl_weight=kl_weight,
            subpatch_weight=subpatch_weight,
            iou_weight=iou_weight,
            patch_mask=patch_mask,
        )

class SimCCAuxHead(nn.Module):
    """Lightweight 1D marginal X/Y KL auxiliary coordinate head (droppable at inference)."""

    def __init__(
        self,
        d_model: int,
        n_bins_x: int = 256,
        n_bins_y: int = 256,
        sigma_bins: float = 2.0,
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_bins_x < 2 or n_bins_y < 2:
            raise ValueError(f"invalid SimCC dimensions: d_model={d_model}, bins=({n_bins_x}, {n_bins_y})")
        if sigma_bins <= 0.0:
            raise ValueError(f"sigma_bins must be positive, got {sigma_bins!r}")
        self.d_model = int(d_model)
        self.n_bins_x = int(n_bins_x)
        self.n_bins_y = int(n_bins_y)
        self.sigma_bins = float(sigma_bins)
        # Single fused linear projection for minimal latency (< 0.05 ms on GPU).
        self.proj = nn.Linear(self.d_model, self.n_bins_x + self.n_bins_y)
        self.register_buffer("_bins_x", torch.arange(self.n_bins_x, dtype=torch.float32), persistent=False)
        self.register_buffer("_bins_y", torch.arange(self.n_bins_y, dtype=torch.float32), persistent=False)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.proj(hidden)
        return out[:, : self.n_bins_x], out[:, self.n_bins_x :]

    def _gaussian_1d(self, centers_norm1000: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
        n_bins = float(bins.size(0))
        mu = (centers_norm1000.float().clamp(0.0, 1000.0) / 1000.0) * (n_bins - 1.0)
        diff = bins.unsqueeze(0) - mu.unsqueeze(1)
        dist = torch.exp(-0.5 * (diff / self.sigma_bins).pow(2))
        dist = dist / dist.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return dist

    def compute_loss(
        self,
        logits_x: torch.Tensor,
        logits_y: torch.Tensor,
        target_xy_norm1000: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bins_x = self._bins_x.to(device=logits_x.device, dtype=torch.float32)
        bins_y = self._bins_y.to(device=logits_y.device, dtype=torch.float32)
        tgt_x = self._gaussian_1d(target_xy_norm1000[:, 0], bins_x)
        tgt_y = self._gaussian_1d(target_xy_norm1000[:, 1], bins_y)

        log_px = F.log_softmax(logits_x.float(), dim=-1)
        log_py = F.log_softmax(logits_y.float(), dim=-1)
        kl_x = F.kl_div(log_px, tgt_x.clamp_min(1e-8), reduction="none").sum(dim=-1)
        kl_y = F.kl_div(log_py, tgt_y.clamp_min(1e-8), reduction="none").sum(dim=-1)

        if sample_weight is not None:
            w = sample_weight.float()
            denom = w.sum().clamp_min(1.0)
            lx = (kl_x * w).sum() / denom
            ly = (kl_y * w).sum() / denom
        else:
            lx = kl_x.mean()
            ly = kl_y.mean()
        total = 0.5 * (lx + ly)
        return total, {"simcc_kl_x": lx, "simcc_kl_y": ly, "simcc_total": total}

    def expected_xy_norm1000(
        self,
        logits_x: torch.Tensor,
        logits_y: torch.Tensor,
    ) -> torch.Tensor:
        bins_x = self._bins_x.to(device=logits_x.device, dtype=torch.float32)
        bins_y = self._bins_y.to(device=logits_y.device, dtype=torch.float32)
        px = F.softmax(logits_x.float(), dim=-1)
        py = F.softmax(logits_y.float(), dim=-1)
        cx = (px * bins_x.unsqueeze(0)).sum(dim=-1) / float(self.n_bins_x - 1) * 1000.0
        cy = (py * bins_y.unsqueeze(0)).sum(dim=-1) / float(self.n_bins_y - 1) * 1000.0
        return torch.stack([cx, cy], dim=-1)

    @staticmethod
    def _local_window_expectation(logits: torch.Tensor, n_bins: int, half_window: int = 5) -> torch.Tensor:
        hw = max(0, int(half_window))
        lf = logits.float()
        peak = lf.argmax(dim=-1)  # [B]
        offs = torch.arange(-hw, hw + 1, device=lf.device, dtype=torch.long)  # [2*hw+1]
        raw_idx = peak.unsqueeze(1) + offs.unsqueeze(0)  # [B, W]
        valid = (raw_idx >= 0) & (raw_idx < n_bins)
        clamped_idx = raw_idx.clamp(0, n_bins - 1)
        win_logits = lf.gather(dim=1, index=clamped_idx).masked_fill(~valid, -1e9)
        win_probs = F.softmax(win_logits, dim=-1)
        exp_bin = (win_probs * clamped_idx.float()).sum(dim=-1)
        return (exp_bin / float(max(n_bins - 1, 1))) * 1000.0

    def local_window_xy_norm1000(
        self,
        logits_x: torch.Tensor,
        logits_y: torch.Tensor,
        half_window: int = 5,
    ) -> torch.Tensor:
        """Local +/-half_window bin expectation around argmax (ZERO global center-pull)."""
        cx = self._local_window_expectation(logits_x, self.n_bins_x, half_window=half_window)
        cy = self._local_window_expectation(logits_y, self.n_bins_y, half_window=half_window)
        return torch.stack([cx, cy], dim=-1).clamp(0.0, 1000.0)


def compute_wsd_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int = 10,
    cooldown_frac: float = 0.20,
    min_ratio: float = 0.05,
    decay_style: str = "linear",
) -> float:
    """Warmup-Stable-Decay (WSD) LR multiplier in [min_ratio, 1.0] (arXiv:2405.18392, 2410.05192).

    - Warmup:   [1 .. warmup_steps] -> linear ramp 0 -> 1.0
    - Stable:   [warmup_steps .. decay_start] -> constant 1.0 plateau
    - Cooldown: [decay_start .. total_steps] -> linear or 1-sqrt decay 1.0 -> min_ratio
    """
    t = max(1, int(total_steps))
    s = max(1, int(step))
    wu = max(0, min(int(warmup_steps), t))
    if wu > 0 and s <= wu:
        return float(s) / float(wu)
    cd_frac = min(max(float(cooldown_frac), 0.0), 0.95)
    cd_steps = max(1, int(round(t * cd_frac))) if cd_frac > 0.0 else 0
    decay_start = max(wu, t - cd_steps)
    if cd_steps <= 0 or s <= decay_start:
        return 1.0
    prog = min(1.0, max(0.0, float(s - decay_start) / float(max(cd_steps, 1))))
    if decay_style == "1-sqrt":
        factor = 1.0 - math.sqrt(prog)
    else:
        factor = 1.0 - prog
    return float(min_ratio) + (1.0 - float(min_ratio)) * factor


def gui_g2_gaussian_soft_point_loss(
    pred_xy_norm1000: torch.Tensor,
    target_bbox_norm1000: torch.Tensor,
    target_point_norm1000: torch.Tensor | None = None,
    alpha: float = 0.5,
    min_sigma_norm: float = 12.0,
) -> torch.Tensor:
    """Differentiable GUI-G2 adaptive-variance Gaussian overlap + smooth-L1 loss [B] (arXiv:2507.15846).

    Unlike hard 1-patch IoU (whose gradient is ~0 when predicted box doesn't overlap a <25px icon),
    this provides smooth, bbox-proportional spatial gradients everywhere on the screen.
    """
    px = pred_xy_norm1000[:, 0].float()
    py = pred_xy_norm1000[:, 1].float()
    bx = target_bbox_norm1000.float()
    if target_point_norm1000 is not None:
        tcx = target_point_norm1000[:, 0].float().clamp(0.0, 1000.0)
        tcy = target_point_norm1000[:, 1].float().clamp(0.0, 1000.0)
    else:
        tcx = 0.5 * (bx[:, 0] + bx[:, 2])
        tcy = 0.5 * (bx[:, 1] + bx[:, 3])
    bw = (bx[:, 2] - bx[:, 0]).clamp_min(1e-3)
    bh = (bx[:, 3] - bx[:, 1]).clamp_min(1e-3)
    sig_x = (float(alpha) * bw).clamp_min(float(min_sigma_norm))
    sig_y = (float(alpha) * bh).clamp_min(float(min_sigma_norm))
    z2 = ((px - tcx) / sig_x).square() + ((py - tcy) / sig_y).square()
    gauss_overlap = torch.exp(-0.5 * z2.clamp(max=40.0))
    smooth_pt = F.smooth_l1_loss(
        torch.stack([px, py], dim=-1) / 1000.0,
        torch.stack([tcx, tcy], dim=-1) / 1000.0,
        beta=0.02,
        reduction="none",
    ).mean(dim=-1)
    return (1.0 - gauss_overlap) + 0.5 * smooth_pt


class CoupledMarginalSimCCHead(SimCCAuxHead):
    """#727 Spec E-3: Coupled 2D-Marginal SimCC Head (bilinear-init, non-zero visual patch grad!).

    Reshapes pointer_logits [B, P] -> [B, gh, gw], takes exact 2D log-marginals:
      marg_x = logsumexp(p2d, dim=1) [B, gw]
      marg_y = logsumexp(p2d, dim=2) [B, gh]
    Upsamples via fixed linear interpolation to (n_bins_x, n_bins_y), adds a zero-initialized
    1D refinement conv + 0.1 * self.proj(act_hidden) residual.

    Invariants:
      - ||dL_simcc / d(patch_tokens)|| > 0 (fixes decoupled SimCCAuxHead's 0.0 visual patch grad!)
      - Warm-start compatible with v8 simcc_aux_head.fp16.pt (same `self.proj` parameter name/shape;
        new refine_x/refine_y convs are zero-initialized so step-0 alignment has zero lag).
      - Strictly droppable at Loom C runtime (zero `.loom` graph changes).
    """

    accepts_pointer_logits: bool = True

    def __init__(
        self,
        d_model: int,
        n_bins_x: int = 256,
        n_bins_y: int = 256,
        sigma_bins: float = 2.0,
        act_residual_scale: float = 0.1,
    ) -> None:
        super().__init__(d_model=d_model, n_bins_x=n_bins_x, n_bins_y=n_bins_y, sigma_bins=sigma_bins)
        self.act_residual_scale = float(act_residual_scale)
        self.refine_x = nn.Conv1d(1, 1, kernel_size=5, padding=2)
        self.refine_y = nn.Conv1d(1, 1, kernel_size=5, padding=2)
        nn.init.zeros_(self.refine_x.weight)
        nn.init.zeros_(self.refine_x.bias)
        nn.init.zeros_(self.refine_y.weight)
        nn.init.zeros_(self.refine_y.bias)

    def forward(
        self,
        hidden: torch.Tensor,
        pointer_logits: torch.Tensor | None = None,
        grid_hw: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out_act = self.proj(hidden)
        act_x = out_act[:, : self.n_bins_x]
        act_y = out_act[:, self.n_bins_x :]
        if pointer_logits is None or grid_hw is None:
            return act_x, act_y
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
        p2d = pointer_logits.float().reshape(-1, gh, gw)
        marg_x = torch.logsumexp(p2d, dim=1)  # [B, gw]
        marg_y = torch.logsumexp(p2d, dim=2)  # [B, gh]
        # Center marginals to zero mean for numerical stability before upsampling
        marg_x = marg_x - marg_x.mean(dim=-1, keepdim=True)
        marg_y = marg_y - marg_y.mean(dim=-1, keepdim=True)
        up_x = F.interpolate(marg_x.unsqueeze(1), size=self.n_bins_x, mode="linear", align_corners=False)
        up_y = F.interpolate(marg_y.unsqueeze(1), size=self.n_bins_y, mode="linear", align_corners=False)
        w_dtype = self.refine_x.weight.dtype
        ref_x = self.refine_x(up_x.to(dtype=w_dtype)).squeeze(1).float()
        ref_y = self.refine_y(up_y.to(dtype=w_dtype)).squeeze(1).float()
        lx = up_x.squeeze(1) + ref_x + self.act_residual_scale * act_x.float()
        ly = up_y.squeeze(1) + ref_y + self.act_residual_scale * act_y.float()
        return lx.to(dtype=hidden.dtype), ly.to(dtype=hidden.dtype)


def load_simcc_aux_head(
    simcc_path: Any,
    *,
    d_model: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    n_bins_x: int = 256,
    n_bins_y: int = 256,
) -> SimCCAuxHead:
    """Load SimCCAuxHead or CoupledMarginalSimCCHead from a saved state dict.

    Detects CoupledMarginalSimCCHead via `refine_x.weight` so eval loaders never
    silently drop `refine_x`/`refine_y` or disable `accepts_pointer_logits`.
    """
    simcc_sd = torch.load(simcc_path, map_location="cpu", weights_only=True)
    simcc_sd = {
        (k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k): v
        for k, v in simcc_sd.items()
    }
    if "refine_x.weight" in simcc_sd:
        head: SimCCAuxHead = CoupledMarginalSimCCHead(
            d_model=d_model, n_bins_x=n_bins_x, n_bins_y=n_bins_y
        )
    else:
        head = SimCCAuxHead(d_model=d_model, n_bins_x=n_bins_x, n_bins_y=n_bins_y)
    head = head.to(device=device, dtype=dtype).eval()
    head.load_state_dict({k: v.to(dtype=dtype) for k, v in simcc_sd.items()}, strict=True)
    return head

