"""Batched 2-stage, 3-stage, and tiled 2x2 zero-GT Stage A evaluation helpers."""

from __future__ import annotations

import gc
import io
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from eval_stage_a import (
    KILL_GATE_SCREENSPOT_PRO,
    KILL_GATE_SCREENSPOT_V2,
    _score_tile_candidate,
    build_eval_pred_record,
    compute_adaptive_tiles,
    compute_overlapping_2x2_tiles,
    fuse_grounding_coords,
    predict_adaptive_tiled_three_stage_zero_gt,
    predict_tiled_2x2_three_stage_zero_gt,
    render_markdown_summary,
    render_three_stage_markdown_summary,
    render_tiled_three_stage_markdown_summary,
    render_two_stage_markdown_summary,
    save_eval_predictions_jsonl,
    score_predictions,
    score_three_stage_predictions,
    score_tiled_three_stage_predictions,
    score_two_stage_predictions,
    should_use_adaptive_tiling,
)
from optim_and_losses import SimCCAuxHead, load_simcc_aux_head
from run_v6e_stage_a_v2 import (
    _select_device,
    _sync_device,
    clear_shared_prefix_specs,
    forward_k_packed_bundle,
    load_warm_start_bundle,
)
from stage_a.data_ingest import RawEvalItem, _pil_to_u8_chw
from stage_a.data_types import (
    HIGH_RES_THREE_STAGE_MIN_DIM,
    LFM3_MERGE_SIZE,
    LFM3_PATCH_DIM,
    MID_ZOOM_MAX_H,
    MID_ZOOM_MAX_W,
)
from stage_a.encoding import build_static_lfm3_input_ids, lfm3_patchify_tensor, normalize_u8_to_lfm3_bf16
from stage_a.geometry import (
    compute_mid_zoom_transform,
    compute_zoom_crop_transform,
    extract_mid_zoom_pil,
    extract_zoom_crop_pil,
    get_stage_a_v2_geometry,
    infer_stage1_preset_from_head_config,
    is_stage1_preset,
    letterbox_image,
    letterbox_norm1000_to_orig_norm1000,
    mid_zoom_norm1000_to_orig_norm1000,
    should_use_three_stage,
    zoom_norm1000_to_orig_norm1000,
)
from train_executioner import (
    ExecutionerActionHeads,
    ExecutionerConfig,
    MotorHistoryEncoder,
    build_patch_centers_and_step,
    decode_pointer_coords_norm1000,
    load_unified_action_heads,
    precompute_static_vision_kwargs,
)

def _decode_batch_rich_preds(
    pred: dict[str, torch.Tensor],
    simcc_head: SimCCAuxHead | None,
    simcc_logits: tuple[torch.Tensor, torch.Tensor] | None,
    g: dict[str, int],
    coord_mode: str = "unified",
    fusion_alpha: float = 0.5,
    use_local_3x3: bool = False,
) -> list[dict[str, Any]]:
    """Decode batched model predictions with one CPU transfer per tensor (zero per-sample .item() syncs).

    P0.2 + v12 P0-7 fix: decodes `unified` (argmax + query-conditioned subpatch_mlp, or smooth
    local 3x3 expected patch decode when `use_local_3x3=True`), `simcc_local` (local +/-5 bin
    expectation around argmax), and `fused_local` (ZERO global center-pull!), plus normalized
    pointer entropy (`entropy_norm`) for paired forensics.
    """
    bs = int(pred["pointer_logits"].shape[0])
    ptr_logits_f = pred["pointer_logits"].detach().float()
    if use_local_3x3:
        uni_cpu = (
            decode_pointer_coords_norm1000(
                ptr_logits_f,
                pred["subpatch_xy"].detach().float(),
                grid_h=int(g["grid_h"]),
                grid_w=int(g["grid_w"]),
                use_local_3x3=True,
            )
            .cpu()
            .tolist()
        )
        ptr_cpu = None
        sub_cpu = None
    else:
        uni_cpu = None
        ptr_cpu = ptr_logits_f.argmax(dim=-1).cpu().tolist()
        sub_cpu = pred["subpatch_xy"].detach().float().cpu().tolist()
    log_p = torch.nn.functional.log_softmax(ptr_logits_f, dim=-1)
    p_dist = log_p.exp()
    max_ent = math.log(max(int(ptr_logits_f.shape[-1]), 2))
    ent_cpu = ((-(p_dist * log_p).sum(dim=-1)) / max_ent).clamp(0.0, 1.0).cpu().tolist()
    ptr2d_cpu = (
        pred["patch_ptr_2d_coords_norm1000"].detach().float().cpu().tolist()
        if "patch_ptr_2d_coords_norm1000" in pred
        else None
    )
    pres_cpu = (
        pred["present_logit"].detach().float().cpu().tolist()
        if "present_logit" in pred
        else None
    )
    if "pointer_peak_conf" in pred:
        peak_cpu = pred["pointer_peak_conf"].detach().float().cpu().tolist()
    elif "patch_ptr_2d_peak_conf" in pred:
        peak_cpu = pred["patch_ptr_2d_peak_conf"].detach().float().cpu().tolist()
    elif "pointer_attn" in pred:
        peak_cpu = pred["pointer_attn"].detach().float().max(dim=-1).values.cpu().tolist()
    else:
        peak_cpu = None
    simcc_cpu = (
        simcc_head.expected_xy_norm1000(simcc_logits[0], simcc_logits[1]).detach().float().cpu().tolist()
        if (simcc_head is not None and simcc_logits is not None)
        else None
    )
    if simcc_head is not None and simcc_logits is not None:
        if hasattr(simcc_head, "local_window_xy_norm1000"):
            simcc_local_cpu = simcc_head.local_window_xy_norm1000(simcc_logits[0], simcc_logits[1], half_window=5).detach().float().cpu().tolist()
        else:
            simcc_local_cpu = simcc_cpu
    else:
        simcc_local_cpu = None
    gw, gh = float(g["grid_w"]), float(g["grid_h"])
    mode = str(coord_mode or "unified").lower()
    out: list[dict[str, Any]] = []
    for i in range(bs):
        if uni_cpu is not None:
            unified_xy = [float(uni_cpu[i][0]), float(uni_cpu[i][1])]
        else:
            assert ptr_cpu is not None and sub_cpu is not None
            idx_p = int(ptr_cpu[i])
            sx, sy = float(sub_cpu[i][0]), float(sub_cpu[i][1])
            gy = idx_p // g["grid_w"]
            gx = idx_p % g["grid_w"]
            unified_xy = [((gx + sx) / gw) * 1000.0, ((gy + sy) / gh) * 1000.0]
        p2d = [float(ptr2d_cpu[i][0]), float(ptr2d_cpu[i][1])] if ptr2d_cpu is not None else None
        eff_p2d = p2d if p2d is not None else unified_xy
        scc = [float(simcc_cpu[i][0]), float(simcc_cpu[i][1])] if simcc_cpu is not None else None
        scc_loc = [float(simcc_local_cpu[i][0]), float(simcc_local_cpu[i][1])] if simcc_local_cpu is not None else None
        fused_loc = fuse_grounding_coords(unified_xy, scc_loc, alpha=fusion_alpha) if scc_loc is not None else list(unified_xy)
        if mode in ("unified", "pointer", "legacy"):
            chosen = unified_xy
        elif mode == "simcc_local" and scc_loc is not None:
            chosen = scc_loc
        elif mode == "fused_local":
            chosen = fused_loc
        elif mode == "simcc" and scc is not None:
            chosen = scc
        elif mode == "ptr2d":
            chosen = eff_p2d
        elif mode == "fused":
            chosen = fuse_grounding_coords(eff_p2d, scc, alpha=fusion_alpha) if scc is not None else list(eff_p2d)
        else:
            chosen = unified_xy
        pres = float(pres_cpu[i]) if pres_cpu is not None else None
        peak = float(peak_cpu[i]) if peak_cpu is not None else None
        ent = float(ent_cpu[i])
        score = _score_tile_candidate(pres, peak)
        out.append(
            {
                "xy_norm1000": chosen,
                "unified_xy_norm1000": unified_xy,
                "ptr2d_xy_norm1000": p2d if p2d is not None else unified_xy,
                "simcc_local_xy_norm1000": scc_loc,
                "simcc_xy_norm1000": scc,
                "fused_local_xy_norm1000": fused_loc,
                "legacy_xy_norm1000": unified_xy,
                "present_logit": pres,
                "ptr_peak_conf": peak,
                "entropy_norm": ent,
                "score": score,
            }
        )
    return out


def eval_two_stage_zero_gt_batched(
    inner: Any,
    head: ExecutionerActionHeads,
    items: list[RawEvalItem],
    img_store: dict[str, bytes],
    device: torch.device,
    batch_size: int = 8,
    vis_kw_s1: dict[str, Any] | None = None,
    vis_kw_s2: dict[str, Any] | None = None,
    return_raw_preds: bool = False,
    simcc_head: SimCCAuxHead | None = None,
    coord_mode: str = "fused",
    fusion_alpha: float = 0.5,
    stage1_preset: str = "stage1",
    use_local_3x3: bool = False,
    save_preds_path: Path | None = None,
    high_res_threshold: int = HIGH_RES_THREE_STAGE_MIN_DIM,
    stage1_high_res_unified: bool = True,
    split_name: str = "",
) -> Any:
    """Fast batched ZERO-GT-peeking 2-stage eval on RawEvalItem list.

    Stage 1 runs on configured stage1_preset overview (default 512x896, M=448; or stage1_m720 640x1152, M=720).
    Stage 2 crops native 1:1 416x512 STRICTLY around Stage-1 prediction (never GT!).
    Returns (two_stage_reports, balanced_s2_acc, extra_metrics).
    """
    t0 = time.perf_counter()
    was_inner_train = inner.training
    was_head_train = head.training
    was_simcc_train = simcc_head.training if simcc_head is not None else False
    inner.eval()
    head.eval()
    if simcc_head is not None:
        simcc_head.eval()

    g1 = get_stage_a_v2_geometry(stage1_preset)
    g2 = get_stage_a_v2_geometry("stage2")
    bs = max(1, int(batch_size))
    vk1 = vis_kw_s1 if vis_kw_s1 is not None else precompute_static_vision_kwargs(bs, g1["raw_grid_h"], g1["raw_grid_w"], LFM3_MERGE_SIZE, device=device)
    vk2 = vis_kw_s2 if vis_kw_s2 is not None else precompute_static_vision_kwargs(bs, g2["raw_grid_h"], g2["raw_grid_w"], LFM3_MERGE_SIZE, device=device)
    grid1_cpu = torch.tensor([[1, g1["raw_grid_h"], g1["raw_grid_w"]]] * bs, dtype=torch.long)
    grid2_cpu = torch.tensor([[1, g2["raw_grid_h"], g2["raw_grid_w"]]] * bs, dtype=torch.long)
    pm1 = torch.ones((bs, g1["num_patches"]), dtype=torch.bool, device=device)
    pm2 = torch.ones((bs, g2["num_patches"]), dtype=torch.bool, device=device)

    n = len(items)
    p1_orig: list[list[float]] = [[0.0, 0.0]] * n
    p2_orig: list[list[float]] = [[0.0, 0.0]] * n
    s1_ent: list[float | None] = [None] * n
    s2_ent: list[float | None] = [None] * n
    s2_pres: list[float | None] = [None] * n
    s2_peak: list[float | None] = [None] * n
    p2_mode_unified: list[list[float]] = [[0.0, 0.0]] * n
    p2_mode_simcc_local: list[list[float]] = [[0.0, 0.0]] * n
    p2_mode_fused_local: list[list[float]] = [[0.0, 0.0]] * n
    lb_tfs: list[Any] = [None] * n
    zc_tfs: list[Any] = [None] * n
    # Decode each unique image lazily into a small LRU/dict for this eval call
    pil_cache: dict[str, Image.Image] = {}

    def _get_pil(key: str) -> Image.Image:
        im = pil_cache.get(key)
        if im is None:
            with Image.open(io.BytesIO(img_store[key])) as raw:
                im = raw.convert("RGB")
            pil_cache[key] = im
        return im

    def _forward_batch(
        u8_imgs: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        last_idx: torch.Tensor,
        vis_kw: dict[str, Any],
        grid_cpu: torch.Tensor,
        pmask: torch.Tensor,
        g: dict[str, int],
    ) -> list[dict[str, Any]]:
        u8_dev = u8_imgs.to(device, non_blocking=True)
        imgs_bf16 = normalize_u8_to_lfm3_bf16(u8_dev, dtype=torch.bfloat16)
        pv_3d, _, _ = lfm3_patchify_tensor(imgs_bf16)
        b_dict = {
            "pixel_values": pv_3d.reshape(-1, LFM3_PATCH_DIM),
            "image_grid_thw": grid_cpu,
            "input_ids": input_ids.to(device, non_blocking=True),
            "attention_mask": attention_mask.to(device, non_blocking=True),
            "last_token_idx": last_idx.to(device, non_blocking=True),
            "patch_mask": pmask,
        }
        p_centers, p_step = build_patch_centers_and_step(g["grid_h"], g["grid_w"], device=device, dtype=torch.float32)
        clear_shared_prefix_specs(inner.language_model)
        pred, simcc_logits, _, _ = forward_k_packed_bundle(
            inner,
            head,
            simcc_head,
            b_dict,
            vis_kw,
            batch_images=bs,
            pack_k=1,
            num_patches=g["num_patches"],
            patch_centers_norm=p_centers,
            patch_step_norm=p_step,
            grid_hw=(g["grid_h"], g["grid_w"]),
        )
        return _decode_batch_rich_preds(
            pred,
            simcc_head,
            simcc_logits,
            g,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            use_local_3x3=use_local_3x3,
        )

    try:
        # Group Stage 1 pass (batch_size padded static shapes)
        with torch.no_grad():
            for start in range(0, n, bs):
                chunk = items[start : start + bs]
                real_n = len(chunk)
                u8_list = []
                ids_list = []
                mask_list = []
                lidx_list = []
                for j in range(bs):
                    it = chunk[j] if j < real_n else chunk[-1]
                    im = _get_pil(it.image_key)
                    lb_im, lb_tf = letterbox_image(im, target_h=g1["image_h"], target_w=g1["image_w"])
                    if j < real_n:
                        lb_tfs[start + j] = lb_tf
                    u8_list.append(_pil_to_u8_chw(lb_im))
                    ids_list.append(it.input_ids_s1)
                    mask_list.append(it.attention_mask_s1)
                    lidx_list.append(it.last_token_idx_s1)
                rich_lb = _forward_batch(
                    torch.stack(u8_list, 0),
                    torch.stack(ids_list, 0),
                    torch.stack(mask_list, 0),
                    torch.stack(lidx_list, 0),
                    vk1,
                    grid1_cpu,
                    pm1,
                    g1,
                )
                for j in range(real_n):
                    # P1-4 cross-harness parity: align high-res (>=2000px) Stage-1 unified routing across 2-stage & 3-stage!
                    is_hi = should_use_three_stage(
                        int(lb_tfs[start + j].orig_w),
                        int(lb_tfs[start + j].orig_h),
                        threshold_px=high_res_threshold,
                    )
                    xy_lb = (
                        rich_lb[j]["unified_xy_norm1000"]
                        if (stage1_high_res_unified and is_hi)
                        else rich_lb[j]["xy_norm1000"]
                    )
                    x1, y1 = letterbox_norm1000_to_orig_norm1000(xy_lb[0], xy_lb[1], lb_tfs[start + j], clamp=True)
                    p1_orig[start + j] = [x1, y1]
                    s1_ent[start + j] = rich_lb[j].get("entropy_norm")

            # Stage 2 pass: 1:1 native zoom crop centered STRICTLY on p1_orig (ZERO GT!)
            for start in range(0, n, bs):
                chunk = items[start : start + bs]
                real_n = len(chunk)
                u8_list = []
                ids_list = []
                mask_list = []
                lidx_list = []
                for j in range(bs):
                    src_idx = start + j if j < real_n else start + real_n - 1
                    it = items[src_idx]
                    im = _get_pil(it.image_key)
                    x1, y1 = p1_orig[src_idx]
                    zc_tf = compute_zoom_crop_transform(
                        orig_w=im.width,
                        orig_h=im.height,
                        center_x_norm1000=x1,
                        center_y_norm1000=y1,
                        crop_h=g2["image_h"],
                        crop_w=g2["image_w"],
                        jitter_x_px=0.0,
                        jitter_y_px=0.0,
                        clamp_to_bounds=True,
                    )
                    if j < real_n:
                        zc_tfs[start + j] = zc_tf
                    crop_im = extract_zoom_crop_pil(im, zc_tf)
                    u8_list.append(_pil_to_u8_chw(crop_im))
                    ids_list.append(it.input_ids_s2)
                    mask_list.append(it.attention_mask_s2)
                    lidx_list.append(it.last_token_idx_s2)
                rich_c = _forward_batch(
                    torch.stack(u8_list, 0),
                    torch.stack(ids_list, 0),
                    torch.stack(mask_list, 0),
                    torch.stack(lidx_list, 0),
                    vk2,
                    grid2_cpu,
                    pm2,
                    g2,
                )
                for j in range(real_n):
                    ro = rich_c[j]
                    tf_c = zc_tfs[start + j]
                    x2, y2 = zoom_norm1000_to_orig_norm1000(ro["xy_norm1000"][0], ro["xy_norm1000"][1], tf_c, clamp=True)
                    p2_orig[start + j] = [x2, y2]
                    s2_ent[start + j] = ro.get("entropy_norm")
                    s2_pres[start + j] = ro.get("present_logit")
                    s2_peak[start + j] = ro.get("ptr_peak_conf")
                    u_xy = ro.get("unified_xy_norm1000") or ro["xy_norm1000"]
                    p2_mode_unified[start + j] = list(zoom_norm1000_to_orig_norm1000(u_xy[0], u_xy[1], tf_c, clamp=True))
                    sl_xy = ro.get("simcc_local_xy_norm1000")
                    p2_mode_simcc_local[start + j] = list(zoom_norm1000_to_orig_norm1000(sl_xy[0], sl_xy[1], tf_c, clamp=True)) if sl_xy is not None else list(p2_orig[start + j])
                    fl_xy = ro.get("fused_local_xy_norm1000")
                    p2_mode_fused_local[start + j] = list(zoom_norm1000_to_orig_norm1000(fl_xy[0], fl_xy[1], tf_c, clamp=True)) if fl_xy is not None else list(p2_orig[start + j])

    finally:
        pil_cache.clear()
        _sync_device(device)
        if was_inner_train:
            inner.train()
        if was_head_train:
            head.train()
        if simcc_head is not None and was_simcc_train:
            simcc_head.train()

    reports: list[dict[str, Any]] = []
    for bench, gate in (("screenspot_v2", KILL_GATE_SCREENSPOT_V2), ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO)):
        idxs = [i for i, it in enumerate(items) if it.benchmark == bench]
        if not idxs:
            continue
        sub_s = [items[i].sample for i in idxs]
        sub_p1 = [p1_orig[i] for i in idxs]
        sub_p2 = [p2_orig[i] for i in idxs]
        reports.append(score_two_stage_predictions(sub_s, sub_p1, sub_p2, bench, gate))

    by_b = {r["benchmark"]: r for r in reports}
    v2r = by_b.get("screenspot_v2")
    pror = by_b.get("screenspot_pro")
    v2_s1 = float(v2r["stage1"]["overall"]["acc_exact"] or 0.0) if v2r else 0.0
    v2_s2 = float(v2r["stage2"]["overall"]["acc_exact"] or 0.0) if v2r else 0.0
    pro_s1 = float(pror["stage1"]["overall"]["acc_exact"] or 0.0) if pror else 0.0
    pro_s2 = float(pror["stage2"]["overall"]["acc_exact"] or 0.0) if pror else 0.0
    pro_tiny_s1 = float(pror["stage1"]["tiny_lt25px"]["acc_exact"] or 0.0) if pror else 0.0
    pro_tiny_s2 = float(pror["stage2"]["tiny_lt25px"]["acc_exact"] or 0.0) if pror else 0.0
    bal_s1 = 0.5 * (v2_s1 + pro_s1) if (v2r and pror) else (v2_s1 or pro_s1)
    bal_s2 = 0.5 * (v2_s2 + pro_s2) if (v2r and pror) else (v2_s2 or pro_s2)
    mode_cmp_s2: dict[str, dict[str, float]] = {}
    for m_name, m_preds in (("unified", p2_mode_unified), ("simcc_local", p2_mode_simcc_local), ("fused_local", p2_mode_fused_local)):
        m_accs: list[float] = []
        m_entry: dict[str, float] = {}
        for bench, gate, short in (("screenspot_v2", KILL_GATE_SCREENSPOT_V2, "v2"), ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO, "pro")):
            idxs = [i for i, it in enumerate(items) if it.benchmark == bench]
            if not idxs:
                continue
            m_rep = score_predictions([items[i].sample for i in idxs], [m_preds[i] for i in idxs], bench, gate)
            m_acc = float(m_rep["overall"]["acc_exact"] or 0.0)
            m_entry[f"{short}_acc"] = round(m_acc, 4)
            m_entry[f"{short}_err"] = round(float(m_rep["mean_center_err_norm1000"]), 2)
            m_accs.append(m_acc)
        m_entry["bal_acc"] = round(sum(m_accs) / max(len(m_accs), 1), 4)
        mode_cmp_s2[m_name] = m_entry
    extra = {
        "eval_s": round(time.perf_counter() - t0, 2),
        "v2_s1_acc": round(v2_s1, 4),
        "v2_s2_acc": round(v2_s2, 4),
        "v2_s2_err": round(float(v2r["stage2"]["mean_center_err_norm1000"]), 2) if v2r else 0.0,
        "pro_s1_acc": round(pro_s1, 4),
        "pro_s2_acc": round(pro_s2, 4),
        "pro_tiny_s1_acc": round(pro_tiny_s1, 4),
        "pro_tiny_s2_acc": round(pro_tiny_s2, 4),
        "pro_s2_err": round(float(pror["stage2"]["mean_center_err_norm1000"]), 2) if pror else 0.0,
        "bal_s1_acc": round(bal_s1, 4),
        "bal_s2_acc": round(bal_s2, 4),
        "coord_mode_comparison": mode_cmp_s2,
    }
    if save_preds_path is not None:
        save_eval_predictions_jsonl(
            save_preds_path,
            [
                build_eval_pred_record(
                    items[i].sample,
                    benchmark=items[i].benchmark,
                    index=i,
                    pred_xy_norm1000=p2_orig[i],
                    stage1_xy_norm1000=p1_orig[i],
                    stage2_xy_norm1000=p2_orig[i],
                    stage1_entropy_norm=s1_ent[i],
                    stage2_entropy_norm=s2_ent[i],
                    present_logit=s2_pres[i],
                    ptr_peak_conf=s2_peak[i],
                    split=split_name,
                    coord_mode=str(coord_mode),
                    used_three_stage=False,
                )
                for i in range(n)
            ],
        )
    if return_raw_preds:
        raw_preds = [
            {
                "benchmark": items[i].benchmark,
                "sample": items[i].sample,
                "p1": p1_orig[i],
                "p2": p2_orig[i],
                "s1_entropy_norm": s1_ent[i],
                "s2_entropy_norm": s2_ent[i],
                "present_logit": s2_pres[i],
                "ptr_peak_conf": s2_peak[i],
            }
            for i in range(n)
        ]
        return reports, bal_s2, extra, raw_preds
    return reports, bal_s2, extra


def eval_three_stage_zero_gt_batched(
    inner: Any,
    head: ExecutionerActionHeads,
    items: list[RawEvalItem],
    img_store: dict[str, bytes],
    device: torch.device,
    batch_size: int = 8,
    vis_kw_s1: dict[str, Any] | None = None,
    vis_kw_s2: dict[str, Any] | None = None,
    high_res_threshold: int = HIGH_RES_THREE_STAGE_MIN_DIM,
    max_mid_crop_w: int = MID_ZOOM_MAX_W,
    max_mid_crop_h: int = MID_ZOOM_MAX_H,
    return_raw_preds: bool = False,
    simcc_head: SimCCAuxHead | None = None,
    coord_mode: str = "fused",
    fusion_alpha: float = 0.5,
    stage1_preset: str = "stage1",
    use_local_3x3: bool = False,
    save_preds_path: Path | None = None,
    stage1_high_res_unified: bool = True,
    split_name: str = "",
) -> Any:
    """Fast batched ZERO-GT-peeking 3-stage eval on RawEvalItem list.

    - Stage 1 (coarse): full screen -> configured stage1_preset letterbox (default 512x896 M=448; or 640x1152 M=720).
    - Stage 2 (Mid-2x): ONLY on high-res items where max(orig_w, orig_h) >= 2000px,
      crops aspect-matched window min(orig_w, 1792) x min(orig_h, 1024) clamped around
      Stage-1 prediction -> stage1_preset. Normal (<2000px) items bypass Stage 2 directly.
    - Stage 3 (Fine 1:1): native 1:1 416x512 crop centered strictly at Stage-2 prediction
      (never GT!).
    Returns (three_stage_reports, balanced_s3_acc, extra_metrics[, raw_preds]).
    """
    t0 = time.perf_counter()
    was_inner_train = inner.training
    was_head_train = head.training
    was_simcc_train = simcc_head.training if simcc_head is not None else False
    inner.eval()
    head.eval()
    if simcc_head is not None:
        simcc_head.eval()

    g1 = get_stage_a_v2_geometry(stage1_preset)
    g2 = get_stage_a_v2_geometry("stage2")
    bs = max(1, int(batch_size))
    vk1 = vis_kw_s1 if vis_kw_s1 is not None else precompute_static_vision_kwargs(bs, g1["raw_grid_h"], g1["raw_grid_w"], LFM3_MERGE_SIZE, device=device)
    vk2 = vis_kw_s2 if vis_kw_s2 is not None else precompute_static_vision_kwargs(bs, g2["raw_grid_h"], g2["raw_grid_w"], LFM3_MERGE_SIZE, device=device)
    grid1_cpu = torch.tensor([[1, g1["raw_grid_h"], g1["raw_grid_w"]]] * bs, dtype=torch.long)
    grid2_cpu = torch.tensor([[1, g2["raw_grid_h"], g2["raw_grid_w"]]] * bs, dtype=torch.long)
    pm1 = torch.ones((bs, g1["num_patches"]), dtype=torch.bool, device=device)
    pm2 = torch.ones((bs, g2["num_patches"]), dtype=torch.bool, device=device)

    n = len(items)
    p1_orig: list[list[float]] = [[0.0, 0.0]] * n
    p2_orig: list[list[float]] = [[0.0, 0.0]] * n
    p3_orig: list[list[float]] = [[0.0, 0.0]] * n
    s1_ent: list[float | None] = [None] * n
    s2_ent: list[float | None] = [None] * n
    s3_ent: list[float | None] = [None] * n
    s3_pres: list[float | None] = [None] * n
    s3_peak: list[float | None] = [None] * n
    p3_mode_unified: list[list[float]] = [[0.0, 0.0]] * n
    p3_mode_simcc_local: list[list[float]] = [[0.0, 0.0]] * n
    p3_mode_fused_local: list[list[float]] = [[0.0, 0.0]] * n
    lb_tfs: list[Any] = [None] * n
    mid_tfs: list[Any] = [None] * n
    zc_tfs: list[Any] = [None] * n
    pil_cache: dict[str, Image.Image] = {}

    def _get_pil(key: str) -> Image.Image:
        im = pil_cache.get(key)
        if im is None:
            with Image.open(io.BytesIO(img_store[key])) as raw:
                im = raw.convert("RGB")
            pil_cache[key] = im
        return im

    def _forward_batch(
        u8_imgs: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        last_idx: torch.Tensor,
        vis_kw: dict[str, Any],
        grid_cpu: torch.Tensor,
        pmask: torch.Tensor,
        g: dict[str, int],
    ) -> list[dict[str, Any]]:
        u8_dev = u8_imgs.to(device, non_blocking=True)
        imgs_bf16 = normalize_u8_to_lfm3_bf16(u8_dev, dtype=torch.bfloat16)
        pv_3d, _, _ = lfm3_patchify_tensor(imgs_bf16)
        b_dict = {
            "pixel_values": pv_3d.reshape(-1, LFM3_PATCH_DIM),
            "image_grid_thw": grid_cpu,
            "input_ids": input_ids.to(device, non_blocking=True),
            "attention_mask": attention_mask.to(device, non_blocking=True),
            "last_token_idx": last_idx.to(device, non_blocking=True),
            "patch_mask": pmask,
        }
        p_centers, p_step = build_patch_centers_and_step(g["grid_h"], g["grid_w"], device=device, dtype=torch.float32)
        clear_shared_prefix_specs(inner.language_model)
        pred, simcc_logits, _, _ = forward_k_packed_bundle(
            inner,
            head,
            simcc_head,
            b_dict,
            vis_kw,
            batch_images=bs,
            pack_k=1,
            num_patches=g["num_patches"],
            patch_centers_norm=p_centers,
            patch_step_norm=p_step,
            grid_hw=(g["grid_h"], g["grid_w"]),
        )
        return _decode_batch_rich_preds(
            pred,
            simcc_head,
            simcc_logits,
            g,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            use_local_3x3=use_local_3x3,
        )

    try:
        high_res_indices: list[int] = []
        with torch.no_grad():
            # Stage 1: coarse overview (512x896)
            for start in range(0, n, bs):
                chunk = items[start : start + bs]
                real_n = len(chunk)
                u8_list, ids_list, mask_list, lidx_list = [], [], [], []
                for j in range(bs):
                    it = chunk[j] if j < real_n else chunk[-1]
                    im = _get_pil(it.image_key)
                    lb_im, lb_tf = letterbox_image(im, target_h=g1["image_h"], target_w=g1["image_w"])
                    if j < real_n:
                        lb_tfs[start + j] = lb_tf
                        if should_use_three_stage(im.width, im.height, threshold_px=high_res_threshold):
                            high_res_indices.append(start + j)
                    u8_list.append(_pil_to_u8_chw(lb_im))
                    ids_list.append(it.input_ids_s1)
                    mask_list.append(it.attention_mask_s1)
                    lidx_list.append(it.last_token_idx_s1)
                rich_lb = _forward_batch(
                    torch.stack(u8_list, 0),
                    torch.stack(ids_list, 0),
                    torch.stack(mask_list, 0),
                    torch.stack(lidx_list, 0),
                    vk1,
                    grid1_cpu,
                    pm1,
                    g1,
                )
                for j in range(real_n):
                    # v10 forensics (+4.11pp S1 routing): on high-res (>=2000px) screens, route Stage 1 with pure 2D pointer
                    # (unified_xy_norm1000) instead of simcc-blended fused_local to avoid -5.44pp coarse capture drag.
                    is_hi = should_use_three_stage(
                        int(lb_tfs[start + j].orig_w),
                        int(lb_tfs[start + j].orig_h),
                        threshold_px=high_res_threshold,
                    )
                    xy_lb = (
                        rich_lb[j]["unified_xy_norm1000"]
                        if (stage1_high_res_unified and is_hi)
                        else rich_lb[j]["xy_norm1000"]
                    )
                    x1, y1 = letterbox_norm1000_to_orig_norm1000(xy_lb[0], xy_lb[1], lb_tfs[start + j], clamp=True)
                    p1_orig[start + j] = [x1, y1]
                    p2_orig[start + j] = [x1, y1]
                    s1_ent[start + j] = rich_lb[j].get("entropy_norm")

            # Stage 2 (Mid-2x): ONLY high-res items (>= 2000px) run Mid-2x crop -> 512x896
            for start in range(0, len(high_res_indices), bs):
                idx_chunk = high_res_indices[start : start + bs]
                real_n = len(idx_chunk)
                u8_list, ids_list, mask_list, lidx_list = [], [], [], []
                for j in range(bs):
                    src_idx = idx_chunk[j] if j < real_n else idx_chunk[-1]
                    it = items[src_idx]
                    im = _get_pil(it.image_key)
                    x1, y1 = p1_orig[src_idx]
                    mid_tf = compute_mid_zoom_transform(
                        orig_w=im.width,
                        orig_h=im.height,
                        center_x_norm1000=x1,
                        center_y_norm1000=y1,
                        target_h=g1["image_h"],
                        target_w=g1["image_w"],
                        max_crop_w=max_mid_crop_w,
                        max_crop_h=max_mid_crop_h,
                    )
                    if j < real_n:
                        mid_tfs[src_idx] = mid_tf
                    mid_im = extract_mid_zoom_pil(im, mid_tf)
                    u8_list.append(_pil_to_u8_chw(mid_im))
                    ids_list.append(it.input_ids_s1)
                    mask_list.append(it.attention_mask_s1)
                    lidx_list.append(it.last_token_idx_s1)
                rich_mid = _forward_batch(
                    torch.stack(u8_list, 0),
                    torch.stack(ids_list, 0),
                    torch.stack(mask_list, 0),
                    torch.stack(lidx_list, 0),
                    vk1,
                    grid1_cpu,
                    pm1,
                    g1,
                )
                for j in range(real_n):
                    src_idx = idx_chunk[j]
                    xy_mid = rich_mid[j]["xy_norm1000"]
                    x2, y2 = mid_zoom_norm1000_to_orig_norm1000(xy_mid[0], xy_mid[1], mid_tfs[src_idx], clamp=True)
                    p2_orig[src_idx] = [x2, y2]
                    s2_ent[src_idx] = rich_mid[j].get("entropy_norm")

            # Stage 3 (Fine 1:1): native 416x512 crop centered STRICTLY on p2_orig (ZERO GT!)
            for start in range(0, n, bs):
                chunk = items[start : start + bs]
                real_n = len(chunk)
                u8_list, ids_list, mask_list, lidx_list = [], [], [], []
                for j in range(bs):
                    src_idx = start + j if j < real_n else start + real_n - 1
                    it = items[src_idx]
                    im = _get_pil(it.image_key)
                    x2, y2 = p2_orig[src_idx]
                    zc_tf = compute_zoom_crop_transform(
                        orig_w=im.width,
                        orig_h=im.height,
                        center_x_norm1000=x2,
                        center_y_norm1000=y2,
                        crop_h=g2["image_h"],
                        crop_w=g2["image_w"],
                        jitter_x_px=0.0,
                        jitter_y_px=0.0,
                        clamp_to_bounds=True,
                    )
                    if j < real_n:
                        zc_tfs[start + j] = zc_tf
                    crop_im = extract_zoom_crop_pil(im, zc_tf)
                    u8_list.append(_pil_to_u8_chw(crop_im))
                    ids_list.append(it.input_ids_s2)
                    mask_list.append(it.attention_mask_s2)
                    lidx_list.append(it.last_token_idx_s2)
                rich_c = _forward_batch(
                    torch.stack(u8_list, 0),
                    torch.stack(ids_list, 0),
                    torch.stack(mask_list, 0),
                    torch.stack(lidx_list, 0),
                    vk2,
                    grid2_cpu,
                    pm2,
                    g2,
                )
                for j in range(real_n):
                    ro = rich_c[j]
                    tf_c = zc_tfs[start + j]
                    x3, y3 = zoom_norm1000_to_orig_norm1000(ro["xy_norm1000"][0], ro["xy_norm1000"][1], tf_c, clamp=True)
                    p3_orig[start + j] = [x3, y3]
                    s3_ent[start + j] = ro.get("entropy_norm")
                    s3_pres[start + j] = ro.get("present_logit")
                    s3_peak[start + j] = ro.get("ptr_peak_conf")
                    u_xy = ro.get("unified_xy_norm1000") or ro["xy_norm1000"]
                    p3_mode_unified[start + j] = list(zoom_norm1000_to_orig_norm1000(u_xy[0], u_xy[1], tf_c, clamp=True))
                    sl_xy = ro.get("simcc_local_xy_norm1000")
                    p3_mode_simcc_local[start + j] = list(zoom_norm1000_to_orig_norm1000(sl_xy[0], sl_xy[1], tf_c, clamp=True)) if sl_xy is not None else list(p3_orig[start + j])
                    fl_xy = ro.get("fused_local_xy_norm1000")
                    p3_mode_fused_local[start + j] = list(zoom_norm1000_to_orig_norm1000(fl_xy[0], fl_xy[1], tf_c, clamp=True)) if fl_xy is not None else list(p3_orig[start + j])

    finally:
        pil_cache.clear()
        _sync_device(device)
        if was_inner_train:
            inner.train()
        if was_head_train:
            head.train()
        if simcc_head is not None and was_simcc_train:
            simcc_head.train()

    reports: list[dict[str, Any]] = []
    for bench, gate in (("screenspot_v2", KILL_GATE_SCREENSPOT_V2), ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO)):
        idxs = [i for i, it in enumerate(items) if it.benchmark == bench]
        if not idxs:
            continue
        sub_s = [items[i].sample for i in idxs]
        reports.append(
            score_three_stage_predictions(
                sub_s,
                [p1_orig[i] for i in idxs],
                [p2_orig[i] for i in idxs],
                [p3_orig[i] for i in idxs],
                bench,
                gate,
            )
        )

    by_b = {r["benchmark"]: r for r in reports}
    v2r = by_b.get("screenspot_v2")
    pror = by_b.get("screenspot_pro")
    v2_s1 = float(v2r["stage1"]["overall"]["acc_exact"] or 0.0) if v2r else 0.0
    v2_s2 = float(v2r["stage2"]["overall"]["acc_exact"] or 0.0) if v2r else 0.0
    v2_s3 = float(v2r["stage3"]["overall"]["acc_exact"] or 0.0) if v2r else 0.0
    pro_s1 = float(pror["stage1"]["overall"]["acc_exact"] or 0.0) if pror else 0.0
    pro_s2 = float(pror["stage2"]["overall"]["acc_exact"] or 0.0) if pror else 0.0
    pro_s3 = float(pror["stage3"]["overall"]["acc_exact"] or 0.0) if pror else 0.0
    pro_tiny_s1 = float(pror["stage1"]["tiny_lt25px"]["acc_exact"] or 0.0) if pror else 0.0
    pro_tiny_s2 = float(pror["stage2"]["tiny_lt25px"]["acc_exact"] or 0.0) if pror else 0.0
    pro_tiny_s3 = float(pror["stage3"]["tiny_lt25px"]["acc_exact"] or 0.0) if pror else 0.0
    bal_s1 = 0.5 * (v2_s1 + pro_s1) if (v2r and pror) else (v2_s1 or pro_s1)
    bal_s2 = 0.5 * (v2_s2 + pro_s2) if (v2r and pror) else (v2_s2 or pro_s2)
    bal_s3 = 0.5 * (v2_s3 + pro_s3) if (v2r and pror) else (v2_s3 or pro_s3)
    mode_cmp_s3: dict[str, dict[str, float]] = {}
    for m_name, m_preds in (("unified", p3_mode_unified), ("simcc_local", p3_mode_simcc_local), ("fused_local", p3_mode_fused_local)):
        m_accs: list[float] = []
        m_entry: dict[str, float] = {}
        for bench, gate, short in (("screenspot_v2", KILL_GATE_SCREENSPOT_V2, "v2"), ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO, "pro")):
            idxs = [i for i, it in enumerate(items) if it.benchmark == bench]
            if not idxs:
                continue
            m_rep = score_predictions([items[i].sample for i in idxs], [m_preds[i] for i in idxs], bench, gate)
            m_acc = float(m_rep["overall"]["acc_exact"] or 0.0)
            m_entry[f"{short}_acc"] = round(m_acc, 4)
            m_entry[f"{short}_err"] = round(float(m_rep["mean_center_err_norm1000"]), 2)
            m_accs.append(m_acc)
        m_entry["bal_acc"] = round(sum(m_accs) / max(len(m_accs), 1), 4)
        mode_cmp_s3[m_name] = m_entry
    extra = {
        "eval_s": round(time.perf_counter() - t0, 2),
        "three_stage_high_res_count": len(high_res_indices),
        "v2_s1_acc": round(v2_s1, 4),
        "v2_s2_acc": round(v2_s2, 4),
        "v2_s3_acc": round(v2_s3, 4),
        "v2_s2_err": round(float(v2r["stage2"]["mean_center_err_norm1000"]), 2) if v2r else 0.0,
        "v2_s3_err": round(float(v2r["stage3"]["mean_center_err_norm1000"]), 2) if v2r else 0.0,
        "pro_s1_acc": round(pro_s1, 4),
        "pro_s2_acc": round(pro_s2, 4),
        "pro_s3_acc": round(pro_s3, 4),
        "pro_tiny_s1_acc": round(pro_tiny_s1, 4),
        "pro_tiny_s2_acc": round(pro_tiny_s2, 4),
        "pro_tiny_s3_acc": round(pro_tiny_s3, 4),
        "pro_s2_err": round(float(pror["stage2"]["mean_center_err_norm1000"]), 2) if pror else 0.0,
        "pro_s3_err": round(float(pror["stage3"]["mean_center_err_norm1000"]), 2) if pror else 0.0,
        "bal_s1_acc": round(bal_s1, 4),
        "bal_s2_acc": round(bal_s2, 4),
        "bal_s3_acc": round(bal_s3, 4),
        "coord_mode_comparison": mode_cmp_s3,
    }
    if save_preds_path is not None:
        save_eval_predictions_jsonl(
            save_preds_path,
            [
                build_eval_pred_record(
                    items[i].sample,
                    benchmark=items[i].benchmark,
                    index=i,
                    pred_xy_norm1000=p3_orig[i],
                    stage1_xy_norm1000=p1_orig[i],
                    stage2_xy_norm1000=p2_orig[i],
                    stage3_xy_norm1000=p3_orig[i],
                    stage1_entropy_norm=s1_ent[i],
                    stage2_entropy_norm=s2_ent[i],
                    stage3_entropy_norm=s3_ent[i],
                    present_logit=s3_pres[i],
                    ptr_peak_conf=s3_peak[i],
                    split=split_name,
                    coord_mode=str(coord_mode),
                    used_three_stage=bool(i in high_res_indices),
                )
                for i in range(n)
            ],
        )
    if return_raw_preds:
        raw_preds = [
            {
                "benchmark": items[i].benchmark,
                "split": split_name,
                "sample": items[i].sample,
                "p1": p1_orig[i],
                "p2": p2_orig[i],
                "p3": p3_orig[i],
                "used_three_stage": bool(i in high_res_indices),
                "s1_entropy_norm": s1_ent[i],
                "s2_entropy_norm": s2_ent[i],
                "s3_entropy_norm": s3_ent[i],
                "present_logit": s3_pres[i],
                "ptr_peak_conf": s3_peak[i],
            }
            for i in range(n)
        ]
        return reports, bal_s3, extra, raw_preds
    return reports, bal_s3, extra


def eval_tiled_2x2_three_stage_zero_gt_batched(
    inner: Any,
    head: ExecutionerActionHeads,
    items: list[RawEvalItem],
    img_store: dict[str, bytes],
    device: torch.device,
    simcc_head: SimCCAuxHead | None = None,
    batch_size: int = 8,
    tile_frac: float = 0.60,
    coord_mode: str = "fused",
    fusion_alpha: float = 0.5,
    high_res_threshold: int = HIGH_RES_THREE_STAGE_MIN_DIM,
    max_mid_crop_w: int = MID_ZOOM_MAX_W,
    max_mid_crop_h: int = MID_ZOOM_MAX_H,
    use_local_3x3: bool = False,
    untiled_raw_preds: list[dict[str, Any]] | None = None,
    return_raw_preds: bool = False,
    adaptive: bool = False,
    tile_beam_k: int = 1,
    keep_full_candidate: bool = False,
    stage1_preset: str = "stage1",
) -> tuple[list[dict[str, Any]], float, dict[str, Any]] | tuple[list[dict[str, Any]], float, dict[str, Any], list[dict[str, Any]]]:
    """Batched zero-GT 2x2+3-stage eval (static padded batch_size, .eval() safe, zero .item() syncs).

    - Runs Stage-1 (full + 4 overlapping 2x2 tiles on >= high_res_threshold screens) in static
      batches of `batch_size`.
    - Ranks tiles strictly by predicted `present_logit` (falling back to `ptr_peak_conf`),
      with ZERO GT arguments anywhere.
    - Reuses `untiled_raw_preds` when provided instead of redundantly re-running untiled mid+fine.
    - Batches tiled Stage-2 Mid-2x and Stage-3 1:1 fine crops at `batch_size`.
    - Evaluates `coord_mode` consistently in BOTH untiled and tiled paths and reports
      `coord_mode_comparison` on true **Stage-3 final** coordinates (`simcc`, `ptr2d`, `fused`).
    """
    t0 = time.perf_counter()
    was_inner_train = inner.training
    was_head_train = head.training
    was_simcc_train = simcc_head.training if simcc_head is not None else False
    inner.eval()
    head.eval()
    if simcc_head is not None:
        simcc_head.eval()

    g1 = get_stage_a_v2_geometry(stage1_preset)
    g2 = get_stage_a_v2_geometry("stage2")
    bs = max(1, int(batch_size))
    vk1 = precompute_static_vision_kwargs(bs, g1["raw_grid_h"], g1["raw_grid_w"], LFM3_MERGE_SIZE, device=device)
    vk2 = precompute_static_vision_kwargs(bs, g2["raw_grid_h"], g2["raw_grid_w"], LFM3_MERGE_SIZE, device=device)
    grid1_cpu = torch.tensor([[1, g1["raw_grid_h"], g1["raw_grid_w"]]] * bs, dtype=torch.long)
    grid2_cpu = torch.tensor([[1, g2["raw_grid_h"], g2["raw_grid_w"]]] * bs, dtype=torch.long)
    pm1 = torch.ones((bs, g1["num_patches"]), dtype=torch.bool, device=device)
    pm2 = torch.ones((bs, g2["num_patches"]), dtype=torch.bool, device=device)
    pc1, ps1 = build_patch_centers_and_step(g1["grid_h"], g1["grid_w"], device=device, dtype=torch.float32)
    pc2, ps2 = build_patch_centers_and_step(g2["grid_h"], g2["grid_w"], device=device, dtype=torch.float32)

    pil_cache: dict[str, Image.Image] = {}

    def _get_pil(key: str) -> Image.Image:
        im = pil_cache.get(key)
        if im is None:
            with Image.open(io.BytesIO(img_store[key])) as raw_im:
                im = raw_im.convert("RGB")
            pil_cache[key] = im
        return im

    def _forward_batch_rich(
        u8_imgs: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        last_idx: torch.Tensor,
        vk: dict[str, Any],
        grid_cpu: torch.Tensor,
        pm: torch.Tensor,
        pc: torch.Tensor,
        ps: torch.Tensor,
        g: dict[str, int],
    ) -> list[dict[str, Any]]:
        u8_dev = u8_imgs.to(device, non_blocking=True)
        imgs_bf16 = normalize_u8_to_lfm3_bf16(u8_dev, dtype=torch.bfloat16)
        pv_3d, _, _ = lfm3_patchify_tensor(imgs_bf16)
        b_dict = {
            "pixel_values": pv_3d.reshape(-1, LFM3_PATCH_DIM),
            "image_grid_thw": grid_cpu,
            "input_ids": input_ids.to(device, non_blocking=True),
            "attention_mask": attention_mask.to(device, non_blocking=True),
            "last_token_idx": last_idx.to(device, non_blocking=True),
            "patch_mask": pm,
        }
        clear_shared_prefix_specs(inner.language_model)
        pred, simcc_logits, _, _ = forward_k_packed_bundle(
            inner,
            head,
            simcc_head,
            b_dict,
            vk,
            batch_images=bs,
            pack_k=1,
            num_patches=g["num_patches"],
            patch_centers_norm=pc,
            patch_step_norm=ps,
            grid_hw=(g["grid_h"], g["grid_w"]),
        )
        return _decode_batch_rich_preds(
            pred,
            simcc_head,
            simcc_logits,
            g,
            coord_mode=coord_mode,
            fusion_alpha=fusion_alpha,
            use_local_3x3=use_local_3x3,
        )

    def _map_tile_xy(xy: list[float] | None, lb_tf: Any, tile_box: tuple[int, int, int, int] | None, ow: int, oh: int) -> list[float] | None:
        if xy is None:
            return None
        lx, ly = letterbox_norm1000_to_orig_norm1000(xy[0], xy[1], lb_tf, clamp=True)
        if tile_box is None:
            return [lx, ly]
        x0, y0, x1, y1 = tile_box
        tw, th = max(1, x1 - x0), max(1, y1 - y0)
        return [
            max(0.0, min(1000.0, (float(x0) + (lx / 1000.0) * float(tw)) / float(max(ow, 1)) * 1000.0)),
            max(0.0, min(1000.0, (float(y0) + (ly / 1000.0) * float(th)) / float(max(oh, 1)) * 1000.0)),
        ]

    n = len(items)
    tiled_used: list[bool] = [False] * n
    winning_tiles: list[str] = ["full"] * n
    p_full_s1: list[list[float]] = [[500.0, 500.0]] * n
    p_win_s1: list[list[float]] = [[500.0, 500.0]] * n
    p_tiled_s2: list[list[float]] = [[500.0, 500.0]] * n
    p_tiled_s3: list[list[float]] = [[500.0, 500.0]] * n
    p_untiled_s3: list[list[float]] = [[500.0, 500.0]] * n
    p_mode_unified: list[list[float]] = [[500.0, 500.0]] * n
    p_mode_simcc_local: list[list[float]] = [[500.0, 500.0]] * n
    p_mode_fused_local: list[list[float]] = [[500.0, 500.0]] * n
    p_mode_simcc: list[list[float]] = [[500.0, 500.0]] * n
    p_mode_ptr2d: list[list[float]] = [[500.0, 500.0]] * n
    p_mode_fused: list[list[float]] = [[500.0, 500.0]] * n
    high_res_indices: list[int] = []
    img_sizes: list[tuple[int, int]] = [(0, 0)] * n
    stage1_views: list[dict[str, Any]] = []
    candidates_by_item: list[list[dict[str, Any]]] = [[] for _ in range(n)]

    try:
        with torch.no_grad():
            # 1. Build flat Stage-1 view specs (full + adaptive or legacy 2x2 tiles).
            for i, it in enumerate(items):
                im = _get_pil(it.image_key)
                ow, oh = im.size
                img_sizes[i] = (ow, oh)
                if adaptive:
                    tiles = compute_adaptive_tiles(ow, oh, stage1_w=g1["image_w"], stage1_h=g1["image_h"], tile_frac_2x2=tile_frac)
                else:
                    tiles = compute_overlapping_2x2_tiles(ow, oh, tile_frac=tile_frac, min_dim=high_res_threshold)
                use_t = bool(tiles)
                tiled_used[i] = use_t
                if use_t:
                    high_res_indices.append(i)
                stage1_views.append({"item_idx": i, "name": "full", "tile_box": None, "ow": ow, "oh": oh})
                for tile in tiles:
                    tbox = (int(tile["x0"]), int(tile["y0"]), int(tile["x1"]), int(tile["y1"]))
                    stage1_views.append({"item_idx": i, "name": str(tile["name"]), "tile_box": tbox, "ow": ow, "oh": oh})

            # 2. Batched Stage-1 forward across ALL full + tile views!
            for start in range(0, len(stage1_views), bs):
                vchunk = stage1_views[start : start + bs]
                real_n = len(vchunk)
                u8_list, ids_list, mask_list, lidx_list = [], [], [], []
                lb_tfs_chunk: list[Any] = []
                for j in range(bs):
                    vs = vchunk[j] if j < real_n else vchunk[-1]
                    it = items[vs["item_idx"]]
                    im = _get_pil(it.image_key)
                    if vs["tile_box"] is not None:
                        src_im = im.crop(vs["tile_box"])
                    else:
                        src_im = im
                    lb_im, lb_tf = letterbox_image(src_im, target_h=g1["image_h"], target_w=g1["image_w"])
                    if j < real_n:
                        lb_tfs_chunk.append(lb_tf)
                    u8_list.append(_pil_to_u8_chw(lb_im))
                    ids_list.append(it.input_ids_s1)
                    mask_list.append(it.attention_mask_s1)
                    lidx_list.append(it.last_token_idx_s1)
                outs = _forward_batch_rich(
                    torch.stack(u8_list, 0),
                    torch.stack(ids_list, 0),
                    torch.stack(mask_list, 0),
                    torch.stack(lidx_list, 0),
                    vk1,
                    grid1_cpu,
                    pm1,
                    pc1,
                    ps1,
                    g1,
                )
                for j in range(real_n):
                    vs = vchunk[j]
                    lb_tf = lb_tfs_chunk[j]
                    ro = outs[j]
                    # P1-4 cross-harness parity: use unified Stage-1 routing on high-res full views!
                    is_hi_view = vs["tile_box"] is None and should_use_three_stage(
                        int(vs["ow"]), int(vs["oh"]), threshold_px=high_res_threshold
                    )
                    s1_raw_xy = (
                        ro["unified_xy_norm1000"]
                        if (is_hi_view and ro.get("unified_xy_norm1000") is not None)
                        else ro["xy_norm1000"]
                    )
                    orig_xy = _map_tile_xy(s1_raw_xy, lb_tf, vs["tile_box"], vs["ow"], vs["oh"])
                    assert orig_xy is not None
                    candidates_by_item[vs["item_idx"]].append(
                        {
                            "name": vs["name"],
                            "score": float(ro["score"]),
                            "present_logit": ro["present_logit"],
                            "ptr_peak_conf": ro["ptr_peak_conf"],
                            "orig_xy_norm1000": orig_xy,
                            "unified_xy_norm1000": _map_tile_xy(ro.get("unified_xy_norm1000"), lb_tf, vs["tile_box"], vs["ow"], vs["oh"]),
                            "ptr2d_xy_norm1000": _map_tile_xy(ro["ptr2d_xy_norm1000"], lb_tf, vs["tile_box"], vs["ow"], vs["oh"]),
                            "simcc_local_xy_norm1000": _map_tile_xy(ro.get("simcc_local_xy_norm1000"), lb_tf, vs["tile_box"], vs["ow"], vs["oh"]),
                            "simcc_xy_norm1000": _map_tile_xy(ro["simcc_xy_norm1000"], lb_tf, vs["tile_box"], vs["ow"], vs["oh"]),
                            "fused_local_xy_norm1000": _map_tile_xy(ro.get("fused_local_xy_norm1000"), lb_tf, vs["tile_box"], vs["ow"], vs["oh"]),
                        }
                    )

            # 3. Rank candidates (Stage A v6 keeps "full" & routes Top-K into Stage-3 native 1:1 re-scoring).
            beam_k = max(1, int(tile_beam_k))
            beam_slots: list[dict[str, Any]] = []
            for i in range(n):
                cands = candidates_by_item[i]
                full_c = cands[0]
                p_full_s1[i] = list(full_c["orig_xy_norm1000"])
                tile_cands = [c for c in cands if c["name"] != "full"]
                rank_pool = cands if (keep_full_candidate or not tile_cands) else tile_cands
                top_c = sorted(rank_pool, key=lambda c: float(c["score"]), reverse=True)[: min(beam_k, len(rank_pool))]
                winner = top_c[0]
                winning_tiles[i] = str(winner["name"])
                p_win_s1[i] = list(winner["orig_xy_norm1000"])
                p_tiled_s2[i] = list(winner["orig_xy_norm1000"])
                for cand in top_c:
                    beam_slots.append(
                        {
                            "item_idx": i,
                            "name": str(cand["name"]),
                            "s1_score": float(cand["score"]),
                            "s1_xy": list(cand["orig_xy_norm1000"]),
                            "s2_xy": list(cand["orig_xy_norm1000"]),
                            "is_high_res": bool(tiled_used[i]),
                        }
                    )

            # 4. Batched TILED Stage-2 Mid-2x (all high-res beam slots).
            hr_slots = [idx_s for idx_s, sl in enumerate(beam_slots) if sl["is_high_res"]]
            slot_mid_tfs: dict[int, Any] = {}
            for start in range(0, len(hr_slots), bs):
                idx_chunk = hr_slots[start : start + bs]
                real_n = len(idx_chunk)
                u8_list, ids_list, mask_list, lidx_list = [], [], [], []
                for j in range(bs):
                    s_pos = idx_chunk[j] if j < real_n else idx_chunk[-1]
                    sl = beam_slots[s_pos]
                    it = items[sl["item_idx"]]
                    im = _get_pil(it.image_key)
                    xw, yw = sl["s1_xy"]
                    mid_tf = compute_mid_zoom_transform(
                        orig_w=im.width,
                        orig_h=im.height,
                        center_x_norm1000=xw,
                        center_y_norm1000=yw,
                        target_h=g1["image_h"],
                        target_w=g1["image_w"],
                        max_crop_w=max_mid_crop_w,
                        max_crop_h=max_mid_crop_h,
                    )
                    if j < real_n:
                        slot_mid_tfs[s_pos] = mid_tf
                    u8_list.append(_pil_to_u8_chw(extract_mid_zoom_pil(im, mid_tf)))
                    ids_list.append(it.input_ids_s1)
                    mask_list.append(it.attention_mask_s1)
                    lidx_list.append(it.last_token_idx_s1)
                outs = _forward_batch_rich(
                    torch.stack(u8_list, 0),
                    torch.stack(ids_list, 0),
                    torch.stack(mask_list, 0),
                    torch.stack(lidx_list, 0),
                    vk1,
                    grid1_cpu,
                    pm1,
                    pc1,
                    ps1,
                    g1,
                )
                for j in range(real_n):
                    s_pos = idx_chunk[j]
                    mx, my = mid_zoom_norm1000_to_orig_norm1000(outs[j]["xy_norm1000"][0], outs[j]["xy_norm1000"][1], slot_mid_tfs[s_pos], clamp=True)
                    beam_slots[s_pos]["s2_xy"] = [mx, my]
                    if s_pos == hr_slots[0] or beam_slots[s_pos]["name"] == winning_tiles[beam_slots[s_pos]["item_idx"]]:
                        p_tiled_s2[beam_slots[s_pos]["item_idx"]] = [mx, my]

            # 5. Batched TILED Stage-3 Fine 1:1 across all beam slots -> pick winner by native 1:1 score!
            best_slot_key: list[tuple[float, float]] = [(-1e30, -1e30)] * n
            slot_zc_tfs: list[Any] = [None] * len(beam_slots)
            for start in range(0, len(beam_slots), bs):
                idx_chunk = list(range(start, min(start + bs, len(beam_slots))))
                real_n = len(idx_chunk)
                u8_list, ids_list, mask_list, lidx_list = [], [], [], []
                for j in range(bs):
                    s_pos = idx_chunk[j] if j < real_n else idx_chunk[-1]
                    sl = beam_slots[s_pos]
                    it = items[sl["item_idx"]]
                    im = _get_pil(it.image_key)
                    x2, y2 = sl["s2_xy"]
                    zc_tf = compute_zoom_crop_transform(
                        orig_w=im.width,
                        orig_h=im.height,
                        center_x_norm1000=x2,
                        center_y_norm1000=y2,
                        crop_h=g2["image_h"],
                        crop_w=g2["image_w"],
                        jitter_x_px=0.0,
                        jitter_y_px=0.0,
                        clamp_to_bounds=True,
                    )
                    if j < real_n:
                        slot_zc_tfs[s_pos] = zc_tf
                    u8_list.append(_pil_to_u8_chw(extract_zoom_crop_pil(im, zc_tf)))
                    ids_list.append(it.input_ids_s2)
                    mask_list.append(it.attention_mask_s2)
                    lidx_list.append(it.last_token_idx_s2)
                outs = _forward_batch_rich(
                    torch.stack(u8_list, 0),
                    torch.stack(ids_list, 0),
                    torch.stack(mask_list, 0),
                    torch.stack(lidx_list, 0),
                    vk2,
                    grid2_cpu,
                    pm2,
                    pc2,
                    ps2,
                    g2,
                )
                for j in range(real_n):
                    s_pos = idx_chunk[j]
                    sl = beam_slots[s_pos]
                    src_idx = sl["item_idx"]
                    ro = outs[j]
                    has_native = (ro.get("present_logit") is not None) or (ro.get("ptr_peak_conf") is not None)
                    n_score = float(ro["score"]) if has_native else float(sl["s1_score"])
                    cand_key = (n_score, float(sl["s1_score"]))
                    if cand_key <= best_slot_key[src_idx]:
                        continue
                    best_slot_key[src_idx] = cand_key
                    winning_tiles[src_idx] = str(sl["name"])
                    p_win_s1[src_idx] = list(sl["s1_xy"])
                    p_tiled_s2[src_idx] = list(sl["s2_xy"])
                    zc_tf = slot_zc_tfs[s_pos]
                    fx, fy = zoom_norm1000_to_orig_norm1000(ro["xy_norm1000"][0], ro["xy_norm1000"][1], zc_tf, clamp=True)
                    p_tiled_s3[src_idx] = [fx, fy]
                    if ro.get("unified_xy_norm1000") is not None:
                        ux, uy = zoom_norm1000_to_orig_norm1000(ro["unified_xy_norm1000"][0], ro["unified_xy_norm1000"][1], zc_tf, clamp=True)
                        c_uni = [ux, uy]
                    else:
                        c_uni = [fx, fy]
                    if ro.get("simcc_local_xy_norm1000") is not None:
                        slx, sly = zoom_norm1000_to_orig_norm1000(ro["simcc_local_xy_norm1000"][0], ro["simcc_local_xy_norm1000"][1], zc_tf, clamp=True)
                        c_sim_loc = [slx, sly]
                    else:
                        c_sim_loc = [fx, fy]
                    c_fused_loc = fuse_grounding_coords(
                        c_uni,
                        c_sim_loc if ro.get("simcc_local_xy_norm1000") is not None else None,
                        alpha=fusion_alpha,
                    )
                    if ro["simcc_xy_norm1000"] is not None:
                        sx, sy = zoom_norm1000_to_orig_norm1000(ro["simcc_xy_norm1000"][0], ro["simcc_xy_norm1000"][1], zc_tf, clamp=True)
                        c_sim = [sx, sy]
                    else:
                        c_sim = [fx, fy]
                    if ro["ptr2d_xy_norm1000"] is not None:
                        px, py = zoom_norm1000_to_orig_norm1000(ro["ptr2d_xy_norm1000"][0], ro["ptr2d_xy_norm1000"][1], zc_tf, clamp=True)
                        c_ptr = [px, py]
                    else:
                        c_ptr = [fx, fy]
                    p_mode_unified[src_idx] = c_uni
                    p_mode_simcc_local[src_idx] = c_sim_loc
                    p_mode_fused_local[src_idx] = c_fused_loc
                    p_mode_simcc[src_idx] = c_sim
                    p_mode_ptr2d[src_idx] = c_ptr
                    p_mode_fused[src_idx] = fuse_grounding_coords(
                        c_ptr if ro["ptr2d_xy_norm1000"] is not None else None,
                        c_sim if ro["simcc_xy_norm1000"] is not None else None,
                        alpha=fusion_alpha,
                    ) if (ro["ptr2d_xy_norm1000"] is not None or ro["simcc_xy_norm1000"] is not None) else [fx, fy]

            # 6. Untiled Stage-3 baseline: REUSE `untiled_raw_preds` when supplied (zero redundant forward!).
            if untiled_raw_preds is not None and len(untiled_raw_preds) == n:
                for i in range(n):
                    up = untiled_raw_preds[i]
                    if "sample" in up and up["sample"] is not items[i].sample and up["sample"] != items[i].sample:
                        raise ValueError(
                            f"untiled_raw_preds[{i}] does not correspond to items[{i}] "
                            "(positional reuse requires identical item ordering)"
                        )
                    if "p1" in up:
                        p_full_s1[i] = list(up["p1"])
                    p_untiled_s3[i] = list(up.get("p3", up.get("p2", p_full_s1[i])))
            else:
                p_untiled_s2 = [list(x) for x in p_full_s1]
                untiled_mid_tfs: dict[int, Any] = {}
                for start in range(0, len(high_res_indices), bs):
                    idx_chunk = high_res_indices[start : start + bs]
                    real_n = len(idx_chunk)
                    u8_list, ids_list, mask_list, lidx_list = [], [], [], []
                    for j in range(bs):
                        src_idx = idx_chunk[j] if j < real_n else idx_chunk[-1]
                        it = items[src_idx]
                        im = _get_pil(it.image_key)
                        xf, yf = p_full_s1[src_idx]
                        mid_tf = compute_mid_zoom_transform(
                            orig_w=im.width,
                            orig_h=im.height,
                            center_x_norm1000=xf,
                            center_y_norm1000=yf,
                            target_h=g1["image_h"],
                            target_w=g1["image_w"],
                            max_crop_w=max_mid_crop_w,
                            max_crop_h=max_mid_crop_h,
                        )
                        if j < real_n:
                            untiled_mid_tfs[src_idx] = mid_tf
                        u8_list.append(_pil_to_u8_chw(extract_mid_zoom_pil(im, mid_tf)))
                        ids_list.append(it.input_ids_s1)
                        mask_list.append(it.attention_mask_s1)
                        lidx_list.append(it.last_token_idx_s1)
                    outs = _forward_batch_rich(
                        torch.stack(u8_list, 0),
                        torch.stack(ids_list, 0),
                        torch.stack(mask_list, 0),
                        torch.stack(lidx_list, 0),
                        vk1,
                        grid1_cpu,
                        pm1,
                        pc1,
                        ps1,
                        g1,
                    )
                    for j in range(real_n):
                        src_idx = idx_chunk[j]
                        mx, my = mid_zoom_norm1000_to_orig_norm1000(outs[j]["xy_norm1000"][0], outs[j]["xy_norm1000"][1], untiled_mid_tfs[src_idx], clamp=True)
                        p_untiled_s2[src_idx] = [mx, my]
                untiled_zc_tfs: list[Any] = [None] * n
                for start in range(0, n, bs):
                    idx_chunk = list(range(start, min(start + bs, n)))
                    real_n = len(idx_chunk)
                    u8_list, ids_list, mask_list, lidx_list = [], [], [], []
                    for j in range(bs):
                        src_idx = idx_chunk[j] if j < real_n else idx_chunk[-1]
                        it = items[src_idx]
                        im = _get_pil(it.image_key)
                        x2, y2 = p_untiled_s2[src_idx]
                        zc_tf = compute_zoom_crop_transform(
                            orig_w=im.width,
                            orig_h=im.height,
                            center_x_norm1000=x2,
                            center_y_norm1000=y2,
                            crop_h=g2["image_h"],
                            crop_w=g2["image_w"],
                            jitter_x_px=0.0,
                            jitter_y_px=0.0,
                            clamp_to_bounds=True,
                        )
                        if j < real_n:
                            untiled_zc_tfs[src_idx] = zc_tf
                        u8_list.append(_pil_to_u8_chw(extract_zoom_crop_pil(im, zc_tf)))
                        ids_list.append(it.input_ids_s2)
                        mask_list.append(it.attention_mask_s2)
                        lidx_list.append(it.last_token_idx_s2)
                    outs = _forward_batch_rich(
                        torch.stack(u8_list, 0),
                        torch.stack(ids_list, 0),
                        torch.stack(mask_list, 0),
                        torch.stack(lidx_list, 0),
                        vk2,
                        grid2_cpu,
                        pm2,
                        pc2,
                        ps2,
                        g2,
                    )
                    for j in range(real_n):
                        src_idx = idx_chunk[j]
                        ux, uy = zoom_norm1000_to_orig_norm1000(outs[j]["xy_norm1000"][0], outs[j]["xy_norm1000"][1], untiled_zc_tfs[src_idx], clamp=True)
                        p_untiled_s3[src_idx] = [ux, uy]
    finally:
        pil_cache.clear()
        _sync_device(device)
        if was_inner_train:
            inner.train()
        if was_head_train:
            head.train()
        if simcc_head is not None and was_simcc_train:
            simcc_head.train()

    raw_preds: list[dict[str, Any]] = []
    if return_raw_preds:
        for i, it in enumerate(items):
            raw_preds.append(
                {
                    "benchmark": it.benchmark,
                    "sample": it.sample,
                    "p1_full": p_full_s1[i],
                    "p3_untiled": p_untiled_s3[i],
                    "p3_tiled": p_tiled_s3[i],
                    "tiled_used": bool(tiled_used[i]),
                    "winning_tile": winning_tiles[i],
                    "p_unified": p_mode_unified[i],
                    "p_simcc_local": p_mode_simcc_local[i],
                    "p_fused_local": p_mode_fused_local[i],
                    "p_simcc": p_mode_simcc[i],
                    "p_ptr2d": p_mode_ptr2d[i],
                    "p_fused": p_mode_fused[i],
                }
            )

    reports: list[dict[str, Any]] = []
    for bench, gate in (("screenspot_v2", KILL_GATE_SCREENSPOT_V2), ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO)):
        idxs = [i for i, it in enumerate(items) if it.benchmark == bench]
        if not idxs:
            continue
        reports.append(
            score_tiled_three_stage_predictions(
                [items[i].sample for i in idxs],
                [p_full_s1[i] for i in idxs],
                [p_untiled_s3[i] for i in idxs],
                [p_tiled_s3[i] for i in idxs],
                benchmark=bench,
                kill_gate=gate,
                tiled_used_flags=[tiled_used[i] for i in idxs],
                coord_mode_preds={
                    "unified": [p_mode_unified[i] for i in idxs],
                    "simcc_local": [p_mode_simcc_local[i] for i in idxs],
                    "fused_local": [p_mode_fused_local[i] for i in idxs],
                    "simcc": [p_mode_simcc[i] for i in idxs],
                    "ptr2d": [p_mode_ptr2d[i] for i in idxs],
                    "fused": [p_mode_fused[i] for i in idxs],
                },
            )
        )
    accs = [float(r["stage3_tiled_2x2"]["overall"]["acc_exact"] or 0.0) for r in reports]
    bal_tiled = sum(accs) / max(len(accs), 1)
    extra = {
        "eval_s": round(time.perf_counter() - t0, 2),
        "tiled_used_count": sum(1 for f in tiled_used if f),
        "bal_tiled_2x2_acc": round(bal_tiled, 4),
    }
    if return_raw_preds:
        return reports, bal_tiled, extra, raw_preds
    return reports, bal_tiled, extra


def run_final_untouched_eval(
    merged_dir: Path,
    final_test_items: list[RawEvalItem],
    img_store: dict[str, bytes],
    out_dir: Path,
    eval_bs: int = 8,
    micro_val_items: list[RawEvalItem] | None = None,
    use_three_stage_eval: bool = True,
    use_tiled_2x2_eval: bool = False,
    tile_frac: float = 0.60,
    coord_mode: str = "fused_local",
    adaptive_tiling: bool = True,
    tile_beam_k: int = 2,
    keep_full_candidate: bool = True,
    stage1_preset: str = "stage1",
    use_local_3x3: bool = False,
    save_preds_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Reload strict zero-_orig_mod bundle and evaluate untouched final_test ONCE (+ optional full 2,853)."""
    from transformers import AutoModelForImageTextToText  # type: ignore

    device, _, hw_label = _select_device()
    model_path = merged_dir / "merged_lfm3_vl_2b"
    heads_path = merged_dir / "action_heads.fp16.safetensors"
    cfg_path = merged_dir / "head_config.json"

    print(
        f"[final-eval] reloading {model_path} on {hw_label} ({len(final_test_items)} untouched rows, "
        f"3stage={use_three_stage_eval}, tiled2x2={use_tiled_2x2_eval})...",
        flush=True,
    )
    base = AutoModelForImageTextToText.from_pretrained(str(model_path), trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()
    bad_keys = [k for k in base.state_dict() if "_orig_mod" in k]
    assert not bad_keys, f"exported model has _orig_mod keys: {bad_keys[:5]}"

    from train_executioner import load_executioner_config_from_head_config

    head_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = load_executioner_config_from_head_config(head_cfg)
    if str(stage1_preset) == "auto":
        stage1_preset = infer_stage1_preset_from_head_config(head_cfg)

    class _Bundle(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_step1 = ExecutionerActionHeads(cfg).to(device=device, dtype=torch.bfloat16)

    hb = _Bundle().eval()
    load_unified_action_heads(hb, heads_path, device)
    if heads_path.suffix == ".safetensors":
        from safetensors.torch import load_file as _load_st_file  # type: ignore
        _head_keys = set(_load_st_file(str(heads_path), device="cpu").keys())
    else:
        _head_keys = set(torch.load(heads_path, map_location="cpu", weights_only=True).keys())
    if not any(k.startswith("head_step1.") for k in _head_keys):
        raise RuntimeError(
            f"checkpoint shard {heads_path} contains no 'head_step1.' keys; "
            "refusing to evaluate randomly-initialized action heads"
        )
    simcc_head: SimCCAuxHead | None = None
    simcc_path = merged_dir / "simcc_aux_head.fp16.pt"
    if simcc_path.is_file():
        simcc_head = load_simcc_aux_head(
            simcc_path, d_model=cfg.d_model, device=device, dtype=torch.bfloat16, n_bins_x=256, n_bins_y=256
        )
    elif str(coord_mode).lower() in ("simcc", "simcc_local", "fused", "fused_local"):
        raise FileNotFoundError(
            f"coord_mode={coord_mode!r} requires {simcc_path} but it is missing; "
            "refusing to silently degrade to unified coordinates"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    def _maybe_run_tiled(
        ft_items: list[RawEvalItem],
        mv_items: list[RawEvalItem] | None,
        ft_untiled_raw: list[dict[str, Any]] | None = None,
        mv_untiled_raw: list[dict[str, Any]] | None = None,
    ) -> None:
        if not use_tiled_2x2_eval:
            return
        t_reps, t_bal, t_ex, t_raw = eval_tiled_2x2_three_stage_zero_gt_batched(
            base.model,
            hb.head_step1,
            ft_items,
            img_store,
            device=device,
            simcc_head=simcc_head,
            batch_size=eval_bs,
            tile_frac=tile_frac,
            coord_mode=coord_mode,
            untiled_raw_preds=ft_untiled_raw,
            return_raw_preds=True,
            adaptive=adaptive_tiling,
            tile_beam_k=tile_beam_k,
            keep_full_candidate=keep_full_candidate,
            stage1_preset=stage1_preset,
            use_local_3x3=use_local_3x3,
        )
        (out_dir / "eval_untouched_final_test_tiled2x2.json").write_text(json.dumps(t_reps, indent=2), encoding="utf-8")
        t_md = render_tiled_three_stage_markdown_summary(t_reps)
        (out_dir / "eval_untouched_final_test_tiled2x2.md").write_text(t_md, encoding="utf-8")
        print(f"\n[final-eval] UNTOUCHED final_test DONE (2x2+3-stage) | bal={t_bal*100:.2f}% | {t_ex}\n{t_md}", flush=True)
        if mv_items:
            _, _, _, mv_t_raw = eval_tiled_2x2_three_stage_zero_gt_batched(
                base.model,
                hb.head_step1,
                mv_items,
                img_store,
                device=device,
                simcc_head=simcc_head,
                batch_size=eval_bs,
                tile_frac=tile_frac,
                coord_mode=coord_mode,
                untiled_raw_preds=mv_untiled_raw,
                return_raw_preds=True,
                adaptive=adaptive_tiling,
                tile_beam_k=tile_beam_k,
                keep_full_candidate=keep_full_candidate,
                stage1_preset=stage1_preset,
                use_local_3x3=use_local_3x3,
            )
            all_t_raw = t_raw + mv_t_raw
            full_t_reps: list[dict[str, Any]] = []
            for bench, gate in (("screenspot_v2", KILL_GATE_SCREENSPOT_V2), ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO)):
                sub = [x for x in all_t_raw if x["benchmark"] == bench]
                if not sub:
                    continue
                full_t_reps.append(
                    score_tiled_three_stage_predictions(
                        [x["sample"] for x in sub],
                        [x["p1_full"] for x in sub],
                        [x["p3_untiled"] for x in sub],
                        [x["p3_tiled"] for x in sub],
                        benchmark=bench,
                        kill_gate=gate,
                        tiled_used_flags=[x["tiled_used"] for x in sub],
                        coord_mode_preds={
                            "unified": [x.get("p_unified", x["p3_tiled"]) for x in sub],
                            "simcc_local": [x.get("p_simcc_local", x["p3_tiled"]) for x in sub],
                            "fused_local": [x.get("p_fused_local", x["p3_tiled"]) for x in sub],
                            "simcc": [x["p_simcc"] for x in sub],
                            "ptr2d": [x["p_ptr2d"] for x in sub],
                            "fused": [x["p_fused"] for x in sub],
                        },
                    )
                )
            (out_dir / "eval_full_benchmarks_2853_tiled2x2.json").write_text(json.dumps(full_t_reps, indent=2), encoding="utf-8")
            (out_dir / "eval_full_benchmarks_2853_tiled2x2.md").write_text(render_tiled_three_stage_markdown_summary(full_t_reps), encoding="utf-8")
            if save_preds_path is not None:
                tiled_preds_p = Path(save_preds_path).with_name(
                    f"{Path(save_preds_path).stem}_tiled2x2{Path(save_preds_path).suffix}"
                )
                save_eval_predictions_jsonl(
                    tiled_preds_p,
                    [
                        build_eval_pred_record(
                            x["sample"],
                            benchmark=x["benchmark"],
                            index=idx,
                            pred_xy_norm1000=x["p3_tiled"],
                            stage1_xy_norm1000=x["p1_full"],
                            stage3_xy_norm1000=x["p3_tiled"],
                            split=("final_test" if idx < len(t_raw) else "micro_val"),
                            coord_mode=str(coord_mode),
                            used_three_stage=bool(x.get("tiled_used", False)),
                        )
                        for idx, x in enumerate(all_t_raw)
                    ],
                )
        elif save_preds_path is not None:
            tiled_preds_p = Path(save_preds_path).with_name(
                f"{Path(save_preds_path).stem}_tiled2x2{Path(save_preds_path).suffix}"
            )
            save_eval_predictions_jsonl(
                tiled_preds_p,
                [
                    build_eval_pred_record(
                        x["sample"],
                        benchmark=x["benchmark"],
                        index=idx,
                        pred_xy_norm1000=x["p3_tiled"],
                        stage1_xy_norm1000=x["p1_full"],
                        stage3_xy_norm1000=x["p3_tiled"],
                        split="final_test",
                        coord_mode=str(coord_mode),
                        used_three_stage=bool(x.get("tiled_used", False)),
                    )
                    for idx, x in enumerate(t_raw)
                ],
            )

    mv_raw_for_tiled: list[dict[str, Any]] | None = None
    if use_three_stage_eval:
        reports, bal_s3, extra, ft_raw = eval_three_stage_zero_gt_batched(
            base.model,
            hb.head_step1,
            final_test_items,
            img_store,
            device=device,
            batch_size=eval_bs,
            return_raw_preds=True,
            simcc_head=simcc_head,
            coord_mode=coord_mode,
            stage1_preset=stage1_preset,
            use_local_3x3=use_local_3x3,
            save_preds_path=(save_preds_path if (save_preds_path is not None and not micro_val_items) else None),
            split_name="final_test",
        )
        (out_dir / "eval_untouched_final_test_3stage.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        md_3s = render_three_stage_markdown_summary(reports)
        (out_dir / "eval_untouched_final_test_3stage.md").write_text(md_3s, encoding="utf-8")
        (out_dir / "eval_untouched_final_test_s1.md").write_text(render_markdown_summary([r["stage1"] for r in reports]), encoding="utf-8")
        (out_dir / "eval_untouched_final_test_s2.md").write_text(render_markdown_summary([r["stage2"] for r in reports]), encoding="utf-8")
        (out_dir / "eval_untouched_final_test_s3.md").write_text(render_markdown_summary([r["stage3"] for r in reports]), encoding="utf-8")
        print(f"\n[final-eval] UNTOUCHED final_test DONE (3-stage) | bal_s3={bal_s3*100:.2f}% | extra={extra}\n{md_3s}", flush=True)

        if micro_val_items:
            mv_reps, mv_bal, mv_ex, mv_raw = eval_three_stage_zero_gt_batched(
                base.model,
                hb.head_step1,
                micro_val_items,
                img_store,
                device=device,
                batch_size=eval_bs,
                return_raw_preds=True,
                simcc_head=simcc_head,
                coord_mode=coord_mode,
                stage1_preset=stage1_preset,
                use_local_3x3=use_local_3x3,
            )
            mv_raw_for_tiled = mv_raw
            all_raw = ft_raw + mv_raw
            if save_preds_path is not None:
                save_eval_predictions_jsonl(
                    save_preds_path,
                    [
                        build_eval_pred_record(
                            x["sample"],
                            benchmark=x["benchmark"],
                            index=idx,
                            pred_xy_norm1000=x["p3"],
                            stage1_xy_norm1000=x["p1"],
                            stage2_xy_norm1000=x["p2"],
                            stage3_xy_norm1000=x["p3"],
                            stage1_entropy_norm=x.get("s1_entropy_norm"),
                            stage2_entropy_norm=x.get("s2_entropy_norm"),
                            stage3_entropy_norm=x.get("s3_entropy_norm"),
                            present_logit=x.get("present_logit"),
                            ptr_peak_conf=x.get("ptr_peak_conf"),
                            split=("final_test" if idx < len(ft_raw) else "micro_val"),
                            coord_mode=str(coord_mode),
                            used_three_stage=bool(x.get("used_three_stage", True)),
                        )
                        for idx, x in enumerate(all_raw)
                    ],
                )
            full_reports: list[dict[str, Any]] = []
            for bench, gate in (("screenspot_v2", KILL_GATE_SCREENSPOT_V2), ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO)):
                sub = [x for x in all_raw if x["benchmark"] == bench]
                if not sub:
                    continue
                full_reports.append(
                    score_three_stage_predictions(
                        [x["sample"] for x in sub],
                        [x["p1"] for x in sub],
                        [x["p2"] for x in sub],
                        [x["p3"] for x in sub],
                        bench,
                        gate,
                    )
                )
            (out_dir / "eval_full_benchmarks_2853_3stage.json").write_text(json.dumps(full_reports, indent=2), encoding="utf-8")
            full_md = render_three_stage_markdown_summary(full_reports)
            (out_dir / "eval_full_benchmarks_2853_3stage.md").write_text(full_md, encoding="utf-8")
            (out_dir / "eval_full_benchmarks_2853_s1.md").write_text(render_markdown_summary([r["stage1"] for r in full_reports]), encoding="utf-8")
            (out_dir / "eval_full_benchmarks_2853_s2.md").write_text(render_markdown_summary([r["stage2"] for r in full_reports]), encoding="utf-8")
            (out_dir / "eval_full_benchmarks_2853_s3.md").write_text(render_markdown_summary([r["stage3"] for r in full_reports]), encoding="utf-8")
            print(f"\n[final-eval] FULL BENCHMARKS ({len(all_raw)} rows; micro_val bal_s3={mv_bal*100:.2f}% {mv_ex}) DONE\n{full_md}", flush=True)
    else:
        reports, bal_s2, extra, ft_raw = eval_two_stage_zero_gt_batched(
            base.model,
            hb.head_step1,
            final_test_items,
            img_store,
            device=device,
            batch_size=eval_bs,
            return_raw_preds=True,
            simcc_head=simcc_head,
            coord_mode=coord_mode,
            stage1_preset=stage1_preset,
            use_local_3x3=use_local_3x3,
            save_preds_path=(save_preds_path if (save_preds_path is not None and not micro_val_items) else None),
            split_name="final_test",
        )
        (out_dir / "eval_untouched_final_test_2stage.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        md_2s = render_two_stage_markdown_summary(reports)
        (out_dir / "eval_untouched_final_test_2stage.md").write_text(md_2s, encoding="utf-8")
        (out_dir / "eval_untouched_final_test_s1.md").write_text(render_markdown_summary([r["stage1"] for r in reports]), encoding="utf-8")
        (out_dir / "eval_untouched_final_test_s2.md").write_text(render_markdown_summary([r["stage2"] for r in reports]), encoding="utf-8")
        print(f"\n[final-eval] UNTOUCHED final_test DONE | bal_s2={bal_s2*100:.2f}% | extra={extra}\n{md_2s}", flush=True)

        if micro_val_items:
            mv_reps, mv_bal, mv_ex, mv_raw = eval_two_stage_zero_gt_batched(
                base.model,
                hb.head_step1,
                micro_val_items,
                img_store,
                device=device,
                batch_size=eval_bs,
                return_raw_preds=True,
                simcc_head=simcc_head,
                coord_mode=coord_mode,
                stage1_preset=stage1_preset,
                use_local_3x3=use_local_3x3,
            )
            mv_raw_for_tiled = mv_raw
            all_raw = ft_raw + mv_raw
            if save_preds_path is not None:
                save_eval_predictions_jsonl(
                    save_preds_path,
                    [
                        build_eval_pred_record(
                            x["sample"],
                            benchmark=x["benchmark"],
                            index=idx,
                            pred_xy_norm1000=x["p2"],
                            stage1_xy_norm1000=x["p1"],
                            stage2_xy_norm1000=x["p2"],
                            stage1_entropy_norm=x.get("s1_entropy_norm"),
                            stage2_entropy_norm=x.get("s2_entropy_norm"),
                            present_logit=x.get("present_logit"),
                            ptr_peak_conf=x.get("ptr_peak_conf"),
                            split=("final_test" if idx < len(ft_raw) else "micro_val"),
                            coord_mode=str(coord_mode),
                            used_three_stage=False,
                        )
                        for idx, x in enumerate(all_raw)
                    ],
                )
            full_reports = []
            for bench, gate in (("screenspot_v2", KILL_GATE_SCREENSPOT_V2), ("screenspot_pro", KILL_GATE_SCREENSPOT_PRO)):
                sub = [x for x in all_raw if x["benchmark"] == bench]
                if not sub:
                    continue
                full_reports.append(
                    score_two_stage_predictions(
                        [x["sample"] for x in sub],
                        [x["p1"] for x in sub],
                        [x["p2"] for x in sub],
                        bench,
                        gate,
                    )
                )
            (out_dir / "eval_full_benchmarks_2853_2stage.json").write_text(json.dumps(full_reports, indent=2), encoding="utf-8")
            full_md = render_two_stage_markdown_summary(full_reports)
            (out_dir / "eval_full_benchmarks_2853_2stage.md").write_text(full_md, encoding="utf-8")
            (out_dir / "eval_full_benchmarks_2853_s1.md").write_text(render_markdown_summary([r["stage1"] for r in full_reports]), encoding="utf-8")
            (out_dir / "eval_full_benchmarks_2853_s2.md").write_text(render_markdown_summary([r["stage2"] for r in full_reports]), encoding="utf-8")
            print(f"\n[final-eval] FULL BENCHMARKS ({len(all_raw)} rows; micro_val bal_s2={mv_bal*100:.2f}% {mv_ex}) DONE\n{full_md}", flush=True)

    _maybe_run_tiled(final_test_items, micro_val_items, ft_untiled_raw=ft_raw, mv_untiled_raw=mv_raw_for_tiled)

    del base, hb
    gc.collect()
    _sync_device(device)
    return reports


