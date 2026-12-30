#!/usr/bin/env python3
"""Read-only, CPU-only quantitative forensics for Executioner Stage A grounding.

Analyzes saved ScreenSpot-Pro & ScreenSpot-v2 evaluation JSONs, per-sample JSONLs
(v8 and v10_grpo), training logs, data manifests, and action-head safetensors
checkpoints using Python stdlib only (zero GPU/ROCm/torch imports).

Usage:
    HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" nice -n 10 \
        python3 scripts/analyze_pro_failures.py [--json-out PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "training" / "results"

# Official ScreenSpot-Pro 6-category taxonomy across all 26 applications.
APP_TO_CATEGORY: dict[str, str] = {
    "autocad": "CAD",
    "solidworks": "CAD",
    "inventor": "CAD",
    "vivado": "CAD",
    "quartus": "CAD",
    "vscode": "Dev/IDE",
    "android_studio": "Dev/IDE",
    "pycharm": "Dev/IDE",
    "photoshop": "Creative",
    "illustrator": "Creative",
    "premiere": "Creative",
    "blender": "Creative",
    "davinci": "Creative",
    "fruitloops": "Creative",
    "unreal_engine": "Creative",
    "matlab": "Scientific",
    "origin": "Scientific",
    "stata": "Scientific",
    "eviews": "Scientific",
    "word": "Office",
    "excel": "Office",
    "powerpoint": "Office",
    "windows_common": "OS",
    "macos_common": "OS",
    "linux_common": "OS",
    "vmware": "OS",
}

CATEGORIES = ["CAD", "Dev/IDE", "Creative", "Scientific", "Office", "OS"]

EVAL_FILES: list[tuple[str, str]] = [
    ("v5_untouched_3st", "stage_a_v5/eval_untouched_final_test_3stage.json"),
    ("v6_3st", "stage_a_v6/final_test_eval/v6_three_stage.json"),
    ("v7_3st", "stage_a_v7/final_test_eval/v7_three_stage.json"),
    ("v8_pipe_2853", "stage_a_v8/final_test_eval/eval_full_benchmarks_2853_3stage.json"),
    ("v8_std_fused", "stage_a_v8/final_test_eval/v8_three_stage_fused_local.json"),
    ("v10_sft_pipe_2853", "stage_a_v10/final_test_eval/sft_eval_full_benchmarks_2853_3stage.json"),
    ("v10_grpo_pipe_2853", "stage_a_v10/final_test_eval/grpo_eval_full_benchmarks_2853_3stage.json"),
    ("v10_grpo_untouched", "stage_a_v10/final_test_eval/grpo_eval_untouched_final_test_3stage.json"),
    ("v10_grpo_std_fused", "stage_a_v10/final_test_eval/grpo_v10_grpo_three_stage_fused_local.json"),
    ("v10_grpo_local3x3", "stage_a_v10/final_test_eval/grpo_v10_grpo_three_stage_local3x3.json"),
    ("v10_grpo_2pass035", "stage_a_v10/final_test_eval/grpo_v10_grpo_two_pass_m1008_zoom035.json"),
    ("v11_sft_pipe_2853", "stage_a_v11/final_test_eval/sft_eval_full_benchmarks_2853_3stage.json"),
    ("v11_sft_untouched", "stage_a_v11/final_test_eval/sft_eval_untouched_final_test_3stage.json"),
    ("v11_grpo_pipe_2853", "stage_a_v11/final_test_eval/grpo_eval_full_benchmarks_2853_3stage.json"),
    ("v11_grpo_untouched", "stage_a_v11/final_test_eval/grpo_eval_untouched_final_test_3stage.json"),
    ("v11_grpo_std_fused", "stage_a_v11/final_test_eval/grpo_v11_grpo_three_stage_fused_local.json"),
    ("v11_grpo_local3x3", "stage_a_v11/final_test_eval/grpo_v11_grpo_three_stage_local3x3.json"),
    ("v11_grpo_2pass035", "stage_a_v11/final_test_eval/grpo_v11_grpo_two_pass_m1008_zoom035.json"),
    ("v11_grpo_gc_tau25", "stage_a_v11/final_test_eval/grpo_v11_grpo_ground_cascade_tau25.json"),
]


def load_eval_by_benchmark(rel_path: str) -> dict[str, dict[str, Any]]:
    path = RESULTS_DIR / rel_path
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, list):
        return {entry["benchmark"]: entry for entry in raw}
    return raw


def load_jsonl(rel_path: str) -> list[dict[str, Any]]:
    path = RESULTS_DIR / rel_path
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pct(num: int, den: int) -> float:
    return (100.0 * num / den) if den > 0 else 0.0


def load_safetensors_f32(path: Path) -> dict[str, tuple[str, list[int], tuple[float, ...]]]:
    """Pure-stdlib safetensors reader for F16/BF16/F32 tensors (CPU only)."""
    with open(path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        tensors: dict[str, tuple[str, list[int], tuple[float, ...]]] = {}
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = meta["shape"]
            s0, s1 = meta["data_offsets"]
            fh.seek(base + s0)
            raw = fh.read(s1 - s0)
            if dtype == "F16":
                vals = struct.unpack(f"<{(s1 - s0) // 2}e", raw)
            elif dtype == "F32":
                vals = struct.unpack(f"<{(s1 - s0) // 4}f", raw)
            elif dtype == "BF16":
                u16 = struct.unpack(f"<{(s1 - s0) // 2}H", raw)
                vals = tuple(struct.unpack("<f", struct.pack("<I", x << 16))[0] for x in u16)
            else:
                vals = ()
            tensors[key] = (dtype, shape, vals)
        return tensors


def rel_area_bucket(row: dict[str, Any]) -> str:
    frac_pct = 100.0 * float(row["area_px2"]) / float(row["orig_w"] * row["orig_h"])
    if frac_pct < 0.05:
        return "<0.05%"
    if frac_pct < 0.20:
        return "0.05-0.2%"
    if frac_pct < 1.00:
        return "0.2-1.0%"
    return ">1.0%"


def res_bucket(row: dict[str, Any]) -> str:
    w, h = int(row["orig_w"]), int(row["orig_h"])
    if (w / h) > 2.1:
        return "ultrawide_32_9"
    if w >= 5000:
        return "5K_6K"
    if w >= 3800:
        return "4K_16_9"
    if w >= 2500:
        return "2.5K_3.4K"
    return "le_2K"


def approx_px_err(row: dict[str, Any], err_norm1000: float) -> float:
    # norm1000 is Euclidean L2 in independently normalized [0,1000]^2;
    # scale by geometric RMS screen side hypot(W, H) / sqrt(2) for px approximation.
    scale = math.hypot(float(row["orig_w"]), float(row["orig_h"])) / math.sqrt(2.0)
    return (err_norm1000 / 1000.0) * scale


def analyze_scoreboard() -> list[dict[str, Any]]:
    rows = []
    for name, rel in EVAL_FILES:
        if not (RESULTS_DIR / rel).exists():
            continue
        data = load_eval_by_benchmark(rel)
        pro = data.get("screenspot_pro", {})
        v2 = data.get("screenspot_v2", {})

        def get_final(bm: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            for key in ("stage3", "pass2_zoom", "ground_cascade", "stage2", "stage1"):
                if key in bm and isinstance(bm[key], dict) and "overall" in bm[key]:
                    return key, bm[key]
            return "-", {}

        def get_s1(bm: dict[str, Any]) -> dict[str, Any]:
            for key in ("stage1", "stage1_ptr", "stage1_fused"):
                if key in bm and isinstance(bm[key], dict) and "overall" in bm[key]:
                    return bm[key]
            return {}

        p_stage, p_fin = get_final(pro)
        v_stage, v_fin = get_final(v2)
        p_s1 = get_s1(pro)
        p_s2 = pro.get("stage2", {})
        v_s1 = get_s1(v2)
        v_s2 = v2.get("stage2", {})
        rows.append({
            "run": name,
            "file": rel,
            "pro_final_key": p_stage,
            "pro_total": p_fin.get("overall", {}).get("total"),
            "pro_s1": p_s1.get("overall", {}).get("acc"),
            "pro_s2": p_s2.get("overall", {}).get("acc") if isinstance(p_s2, dict) else None,
            "pro_final": p_fin.get("overall", {}).get("acc"),
            "pro_hits": p_fin.get("overall", {}).get("hits"),
            "pro_text": p_fin.get("by_ui_type", {}).get("text", {}).get("acc"),
            "pro_icon": p_fin.get("by_ui_type", {}).get("icon", {}).get("acc"),
            "pro_tiny": p_fin.get("tiny_lt25px", {}).get("acc"),
            "pro_err_s1": p_s1.get("mean_center_err_norm1000"),
            "pro_err_final": p_fin.get("mean_center_err_norm1000"),
            "pro_r12": (pro.get("recovered_s1_to_s2"), pro.get("regressed_s1_to_s2")),
            "pro_r23": (pro.get("recovered_s2_to_s3"), pro.get("regressed_s2_to_s3")),
            "v2_final_key": v_stage,
            "v2_s1": v_s1.get("overall", {}).get("acc"),
            "v2_s2": v_s2.get("overall", {}).get("acc") if isinstance(v_s2, dict) else None,
            "v2_final": v_fin.get("overall", {}).get("acc"),
            "v2_hits": v_fin.get("overall", {}).get("hits"),
            "v2_total": v_fin.get("overall", {}).get("total"),
            "v2_text": v_fin.get("by_ui_type", {}).get("text", {}).get("acc"),
            "v2_icon": v_fin.get("by_ui_type", {}).get("icon", {}).get("acc"),
            "v2_r23": (v2.get("recovered_s2_to_s3"), v2.get("regressed_s2_to_s3")),
        })
    return rows


def analyze_v10_per_sample(
    v10_ps: list[dict[str, Any]],
    v8_ps: list[dict[str, Any]],
    v10_pipe: dict[str, Any],
    v10_3x3: dict[str, Any],
    v11_sft: dict[str, Any],
    v11_grpo: dict[str, Any],
) -> dict[str, Any]:
    n_total = len(v10_ps)
    assert n_total == 1581, f"Expected 1581 ScreenSpot-Pro rows, got {n_total}"
    assert len(v8_ps) == 1581, f"Expected 1581 v8 rows, got {len(v8_ps)}"
    for r in v10_ps:
        assert r["application"] in APP_TO_CATEGORY, f"Unmapped app: {r['application']}"

    # 1. Category breakdown combining 3-stage pipe/3x3 + 0.35x per-sample + v11 deltas
    cat_stats = []
    for cat in CATEGORIES:
        apps = [a for a, c in APP_TO_CATEGORY.items() if c == cat]
        ps = [r for r in v10_ps if APP_TO_CATEGORY[r["application"]] == cat]
        n = len(ps)
        in035 = sum(r["gt_center_in_crop_035"] for r in ps)
        p2_hit = sum(r["p2_035_hit_uni"] for r in ps)
        p2_in = sum(r["p2_035_hit_uni"] and r["gt_center_in_crop_035"] for r in ps)

        def agg_bm(bm: dict[str, Any], stage: str) -> tuple[int, int]:
            h = sum(bm[stage]["by_application"][a]["hits"] for a in apps)
            t = sum(bm[stage]["by_application"][a]["total"] for a in apps)
            return h, t

        h10_s1, _ = agg_bm(v10_pipe, "stage1")
        h10_s2, _ = agg_bm(v10_pipe, "stage2")
        h10_s3, t_cat = agg_bm(v10_pipe, "stage3")
        h10_3x3, _ = agg_bm(v10_3x3, "stage3")
        h11s_s3, _ = agg_bm(v11_sft, "stage3")
        h11g_s1, _ = agg_bm(v11_grpo, "stage1")
        h11g_s2, _ = agg_bm(v11_grpo, "stage2")
        h11g_s3, _ = agg_bm(v11_grpo, "stage3")
        assert t_cat == n

        cat_stats.append({
            "category": cat,
            "n": n,
            "text_n": sum(r["ui_type"] == "text" for r in ps),
            "icon_n": sum(r["ui_type"] == "icon" for r in ps),
            "tiny_n": sum(r["is_tiny_lt25px"] for r in ps),
            "v10_s1_pct": round(pct(h10_s1, n), 2),
            "v10_s2_pct": round(pct(h10_s2, n), 2),
            "v10_s3_hits": h10_s3,
            "v10_s3_misses": n - h10_s3,
            "v10_s3_pct": round(pct(h10_s3, n), 2),
            "v10_3x3_pct": round(pct(h10_3x3, n), 2),
            "v10_035_hits": p2_hit,
            "v10_035_pct": round(pct(p2_hit, n), 2),
            "v10_in035_pct": round(pct(in035, n), 2),
            "v10_cond035_pct": round(pct(p2_in, in035), 2),
            "v10_r1_patch_pct": round(pct(sum(r["r1_patch_nms1"] for r in ps), n), 2),
            "v10_r5_patch_pct": round(pct(sum(r["r5_patch_nms1"] for r in ps), n), 2),
            "v11_sft_s3_pct": round(pct(h11s_s3, n), 2),
            "v11_grpo_s1_pct": round(pct(h11g_s1, n), 2),
            "v11_grpo_s2_pct": round(pct(h11g_s2, n), 2),
            "v11_grpo_s3_hits": h11g_s3,
            "v11_grpo_s3_pct": round(pct(h11g_s3, n), 2),
            "delta_v11g_vs_v10g_pp": round(pct(h11g_s3 - h10_s3, n), 2),
        })

    # 2. Relative bbox area breakdown
    rel_area_stats = []
    for bucket in ["<0.05%", "0.05-0.2%", "0.2-1.0%", ">1.0%"]:
        rs = [r for r in v10_ps if rel_area_bucket(r) == bucket]
        n = len(rs)
        in035 = sum(r["gt_center_in_crop_035"] for r in rs)
        p2 = sum(r["p2_035_hit_uni"] for r in rs)
        p2in = sum(r["p2_035_hit_uni"] and r["gt_center_in_crop_035"] for r in rs)
        rel_area_stats.append({
            "bucket": bucket,
            "n": n,
            "share_pct": round(pct(n, n_total), 2),
            "icon_pct": round(pct(sum(r["ui_type"] == "icon" for r in rs), n), 1),
            "s1_ptr_pct": round(pct(sum(r["s1_hit_unified"] for r in rs), n), 2),
            "r1_patch_pct": round(pct(sum(r["r1_patch_nms1"] for r in rs), n), 2),
            "r5_patch_pct": round(pct(sum(r["r5_patch_nms1"] for r in rs), n), 2),
            "in035_pct": round(pct(in035, n), 2),
            "p2_035_pct": round(pct(p2, n), 2),
            "cond035_pct": round(pct(p2in, in035), 2),
            "misses_035": n - p2,
            "miss_share_pct": round(pct(n - p2, n_total - sum(r["p2_035_hit_uni"] for r in v10_ps)), 2),
            "mean_err_035": round(sum(r["p2_035_err_uni"] for r in rs) / max(n, 1), 1),
        })

    # 3. Screen resolution & ultrawide breakdown
    res_stats = []
    for rb in ["le_2K", "2.5K_3.4K", "4K_16_9", "5K_6K", "ultrawide_32_9"]:
        rs = [r for r in v10_ps if res_bucket(r) == rb]
        n = len(rs)
        in035 = sum(r["gt_center_in_crop_035"] for r in rs)
        p2 = sum(r["p2_035_hit_uni"] for r in rs)
        p2in = sum(r["p2_035_hit_uni"] and r["gt_center_in_crop_035"] for r in rs)
        res_stats.append({
            "bucket": rb,
            "n": n,
            "share_pct": round(pct(n, n_total), 2),
            "s1_ptr_pct": round(pct(sum(r["s1_hit_unified"] for r in rs), n), 2),
            "r1_patch_pct": round(pct(sum(r["r1_patch_nms1"] for r in rs), n), 2),
            "r5_patch_pct": round(pct(sum(r["r5_patch_nms1"] for r in rs), n), 2),
            "in035_pct": round(pct(in035, n), 2),
            "p2_035_pct": round(pct(p2, n), 2),
            "cond035_pct": round(pct(p2in, in035), 2),
            "misses_035": n - p2,
        })

    # Ultrawide-only apps on 3-stage pipeline
    uw_only_apps = ["autocad", "inventor", "solidworks", "illustrator"]
    uw_3st_hits = sum(v10_pipe["stage3"]["by_application"][a]["hits"] for a in uw_only_apps)
    uw_3st_tot = sum(v10_pipe["stage3"]["by_application"][a]["total"] for a in uw_only_apps)
    non_uw_apps = [a for a in APP_TO_CATEGORY if a not in uw_only_apps]
    non_uw_3st_hits = sum(v10_pipe["stage3"]["by_application"][a]["hits"] for a in non_uw_apps)
    non_uw_3st_tot = sum(v10_pipe["stage3"]["by_application"][a]["total"] for a in non_uw_apps)

    # 4. Mutually-exclusive spatial + coarse-vs-fine error taxonomy on v10_grpo 0.35x misses (972/1581)
    misses = [r for r in v10_ps if not r["p2_035_hit_uni"]]
    n_miss = len(misses)
    tax_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "text": 0, "icon": 0, "uw": 0})
    for r in misses:
        if not r["gt_center_in_crop_035"]:
            if r["r5_patch_nms1"]:
                key = "A1_coarse_miss_r5_hit"
            elif r["prox_euclid_25pct_w_ptr"]:
                key = "A2_coarse_miss_near_25pct"
            else:
                key = "A3_coarse_miss_far_gt25pct"
        else:
            if r["s1_hit_unified"]:
                key = "B0_incrop_s1_hit_s2_regressed"
            elif r["p2_035_err_uni"] <= 10.0:
                key = "B1a_incrop_nearmiss_le1pct"
            elif r["p2_035_err_uni"] <= 20.0:
                key = "B1b_incrop_nearmiss_1_2pct"
            elif r["p2_035_err_uni"] <= 50.0:
                key = "B2_incrop_adj_2_5pct"
            else:
                key = "B3_incrop_far_gt5pct"
        tax_counts[key]["total"] += 1
        tax_counts[key][r["ui_type"]] += 1
        if res_bucket(r) == "ultrawide_32_9":
            tax_counts[key]["uw"] += 1

    taxonomy = []
    for key in sorted(tax_counts):
        c = tax_counts[key]
        taxonomy.append({
            "bucket": key,
            "count": c["total"],
            "pct_of_misses": round(pct(c["total"], n_miss), 2),
            "pct_of_all": round(pct(c["total"], n_total), 2),
            "text": c["text"],
            "icon": c["icon"],
            "ultrawide": c["uw"],
        })

    # 5. Spatial distance histograms (norm1000 and approx px)
    def dist_hist(rows_sub: list[dict[str, Any]], key: str) -> dict[str, Any]:
        bins_n = [(0, 10), (10, 20), (20, 35), (35, 50), (50, 100), (100, 200), (200, 500), (500, 10000)]
        bins_px = [(0, 30), (30, 50), (50, 100), (100, 250), (250, 600), (600, 100000)]
        out_n = {f"[{lo},{hi})": sum(lo <= r[key] < hi for r in rows_sub) for lo, hi in bins_n}
        out_px = {f"[{lo},{hi}px)": sum(lo <= approx_px_err(r, r[key]) < hi for r in rows_sub) for lo, hi in bins_px}
        return {"n": len(rows_sub), "norm1000": out_n, "approx_px": out_px}

    # 6. Entropy regime breakdown on misses
    ent_stats = []
    for label, lo, hi in [
        ("confident_H_lt_0.25", -1.0, 0.25),
        ("mid_H_0.25_0.50", 0.25, 0.50),
        ("diffuse_H_ge_0.50", 0.50, 2.0),
    ]:
        grp = [r for r in misses if lo <= r["s1_entropy_norm"] < hi]
        n = len(grp)
        ent_stats.append({
            "regime": label,
            "n": n,
            "pct_of_misses": round(pct(n, n_miss), 2),
            "in035_pct": round(pct(sum(r["gt_center_in_crop_035"] for r in grp), n), 1),
            "near_le20_pct": round(pct(sum(r["p2_035_err_uni"] <= 20.0 for r in grp), n), 1),
            "far_ge200_pct": round(pct(sum(r["p2_035_err_uni"] >= 200.0 for r in grp), n), 1),
            "icon_pct": round(pct(sum(r["ui_type"] == "icon" for r in grp), n), 1),
        })

    # 7. Patch quantization, ranking headroom & paired v8 vs v10_grpo diff
    r1_hits = [r for r in v10_ps if r["r1_patch_nms1"]]
    r1_subpatch_miss = [r for r in r1_hits if not r["s1_hit_unified"]]
    r1_recovered_035 = [r for r in r1_hits if r["p2_035_hit_uni"]]
    r5_hits = [r for r in v10_ps if r["r5_patch_nms1"]]
    oracle_union = sum(r["p2_035_hit_uni"] or r["p2_foveac_hit_uni"] for r in v10_ps)

    paired_v8_v10 = {
        "both_hit_035": sum(a["p2_035_hit"] and b["p2_035_hit_uni"] for a, b in zip(v8_ps, v10_ps)),
        "v10_gained_035": sum((not a["p2_035_hit"]) and b["p2_035_hit_uni"] for a, b in zip(v8_ps, v10_ps)),
        "v8_lost_035": sum(a["p2_035_hit"] and (not b["p2_035_hit_uni"]) for a, b in zip(v8_ps, v10_ps)),
        "both_miss_035": sum((not a["p2_035_hit"]) and (not b["p2_035_hit_uni"]) for a, b in zip(v8_ps, v10_ps)),
        "v8_in035_pct": round(pct(sum(a["gt_center_in_crop_035"] for a in v8_ps), n_total), 2),
        "v8_in050_pct": round(pct(sum(a["gt_center_in_crop_050"] for a in v8_ps), n_total), 2),
        "v8_in416_from_050_pct": round(pct(sum(a["gt_center_in_crop_416x512_from_050"] for a in v8_ps), n_total), 2),
    }

    return {
        "n_total": n_total,
        "p2_035_hits": n_total - n_miss,
        "p2_035_misses": n_miss,
        "categories": cat_stats,
        "relative_area": rel_area_stats,
        "resolution": res_stats,
        "ultrawide_only_3stage": {
            "apps": uw_only_apps,
            "hits": uw_3st_hits,
            "total": uw_3st_tot,
            "acc_pct": round(pct(uw_3st_hits, uw_3st_tot), 2),
            "other_hits": non_uw_3st_hits,
            "other_total": non_uw_3st_tot,
            "other_acc_pct": round(pct(non_uw_3st_hits, non_uw_3st_tot), 2),
        },
        "miss_taxonomy": taxonomy,
        "dist_hist_s1_misses": dist_hist([r for r in v10_ps if not r["s1_hit_unified"]], "s1_err_uni"),
        "dist_hist_035_misses": dist_hist(misses, "p2_035_err_uni"),
        "entropy_regimes": ent_stats,
        "patch_and_ranking": {
            "s1_exact_hits": sum(r["s1_hit_unified"] for r in v10_ps),
            "r1_patch_hits": len(r1_hits),
            "r1_subpatch_misses": len(r1_subpatch_miss),
            "r1_recovered_by_035": len(r1_recovered_035),
            "r3_patch_hits": sum(r["r3_patch_nms1"] for r in v10_ps),
            "r5_patch_hits": len(r5_hits),
            "r5_still_missed_by_035": sum(r["r5_patch_nms1"] and not r["p2_035_hit_uni"] for r in v10_ps),
            "in035_total": sum(r["gt_center_in_crop_035"] for r in v10_ps),
            "in035_hits": sum(r["gt_center_in_crop_035"] and r["p2_035_hit_uni"] for r in v10_ps),
            "out035_edge_hits": sum((not r["gt_center_in_crop_035"]) and r["p2_035_hit_uni"] for r in v10_ps),
            "s1_hit_s2_regressed": sum(r["s1_hit_unified"] and not r["p2_035_hit_uni"] for r in v10_ps),
            "oracle_union_035_foveac_hits": oracle_union,
            "oracle_union_035_foveac_pct": round(pct(oracle_union, n_total), 2),
        },
        "paired_v8_vs_v10": paired_v8_v10,
    }


def analyze_v10_vs_v11() -> dict[str, Any]:
    v10_s_pro = load_eval_by_benchmark("stage_a_v10/final_test_eval/sft_eval_full_benchmarks_2853_3stage.json")["screenspot_pro"]
    v10_g_pro = load_eval_by_benchmark("stage_a_v10/final_test_eval/grpo_eval_full_benchmarks_2853_3stage.json")["screenspot_pro"]
    v11_s_pro = load_eval_by_benchmark("stage_a_v11/final_test_eval/sft_eval_full_benchmarks_2853_3stage.json")["screenspot_pro"]
    v11_g_pro = load_eval_by_benchmark("stage_a_v11/final_test_eval/grpo_eval_full_benchmarks_2853_3stage.json")["screenspot_pro"]

    v10_g_v2 = load_eval_by_benchmark("stage_a_v10/final_test_eval/grpo_eval_full_benchmarks_2853_3stage.json")["screenspot_v2"]
    v11_s_v2 = load_eval_by_benchmark("stage_a_v11/final_test_eval/sft_eval_full_benchmarks_2853_3stage.json")["screenspot_v2"]
    v11_g_v2 = load_eval_by_benchmark("stage_a_v11/final_test_eval/grpo_eval_full_benchmarks_2853_3stage.json")["screenspot_v2"]

    def delta_block(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        s3a, s3b = a["stage3"], b["stage3"]
        return {
            "total_hits": s3b["overall"]["hits"] - s3a["overall"]["hits"],
            "total_pp": round((s3b["overall"]["acc"] - s3a["overall"]["acc"]) * 100, 2),
            "text_hits": s3b["by_ui_type"]["text"]["hits"] - s3a["by_ui_type"]["text"]["hits"],
            "text_pp": round((s3b["by_ui_type"]["text"]["acc"] - s3a["by_ui_type"]["text"]["acc"]) * 100, 2),
            "icon_hits": s3b["by_ui_type"]["icon"]["hits"] - s3a["by_ui_type"]["icon"]["hits"],
            "icon_pp": round((s3b["by_ui_type"]["icon"]["acc"] - s3a["by_ui_type"]["icon"]["acc"]) * 100, 2),
            "tiny_hits": s3b["tiny_lt25px"]["hits"] - s3a["tiny_lt25px"]["hits"],
            "tiny_pp": round((s3b["tiny_lt25px"]["acc"] - s3a["tiny_lt25px"]["acc"]) * 100, 2),
            "macos_hits": s3b["by_platform"]["macos"]["hits"] - s3a["by_platform"]["macos"]["hits"],
            "macos_pp": round((s3b["by_platform"]["macos"]["acc"] - s3a["by_platform"]["macos"]["acc"]) * 100, 2),
            "windows_hits": s3b["by_platform"]["windows"]["hits"] - s3a["by_platform"]["windows"]["hits"],
            "windows_pp": round((s3b["by_platform"]["windows"]["acc"] - s3a["by_platform"]["windows"]["acc"]) * 100, 2),
            "linux_hits": s3b["by_platform"]["linux"]["hits"] - s3a["by_platform"]["linux"]["hits"],
            "linux_pp": round((s3b["by_platform"]["linux"]["acc"] - s3a["by_platform"]["linux"]["acc"]) * 100, 2),
        }

    # Per-app regression table sorted by delta
    app_diffs = []
    for app in sorted(APP_TO_CATEGORY):
        g10 = v10_g_pro["stage3"]["by_application"][app]
        s11 = v11_s_pro["stage3"]["by_application"][app]
        g11 = v11_g_pro["stage3"]["by_application"][app]
        g10_s1 = v10_g_pro["stage1"]["by_application"][app]
        g11_s1 = v11_g_pro["stage1"]["by_application"][app]
        app_diffs.append({
            "app": app,
            "category": APP_TO_CATEGORY[app],
            "n": g10["total"],
            "v10_grpo_s3_pct": round(g10["acc"] * 100, 2),
            "v11_sft_s3_pct": round(s11["acc"] * 100, 2),
            "v11_grpo_s3_pct": round(g11["acc"] * 100, 2),
            "delta_hits": g11["hits"] - g10["hits"],
            "delta_pp": round((g11["acc"] - g10["acc"]) * 100, 2),
            "delta_s1_pp": round((g11_s1["acc"] - g10_s1["acc"]) * 100, 2),
        })
    app_diffs.sort(key=lambda x: x["delta_pp"])

    # Verify best-checkpoint export bug arithmetic from summary JSONs
    summaries = {}
    for tag, rel in [
        ("v10_sft", "stage_a_v10/final_test_eval/sft_summary.json"),
        ("v10_grpo", "stage_a_v10/final_test_eval/grpo_summary.json"),
        ("v11_sft", "stage_a_v11/final_test_eval/sft_summary.json"),
        ("v11_grpo", "stage_a_v11/final_test_eval/grpo_summary.json"),
    ]:
        s = json.load(open(RESULTS_DIR / rel, "r", encoding="utf-8"))
        ft = s["full_train"]
        be = ft.get("micro_val_best_extra", {})
        fe = ft.get("micro_val_final_extra", {})
        bal_best = float(be.get("bal_s3_acc", 0.0))
        pro_s1_best = float(be.get("pro_s1_acc", 0.0))
        recomp_sel = round(0.7 * bal_best + 0.3 * pro_s1_best, 4)
        summaries[tag] = {
            "opt_steps": ft.get("opt_steps"),
            "chosen_ckpt": ft.get("chosen_ckpt"),
            "micro_val_best_opt": ft.get("micro_val_best_opt"),
            "micro_val_best_bal_s2": ft.get("micro_val_best_bal_s2"),
            "micro_val_final_bal_s2": ft.get("micro_val_final_bal_s2"),
            "best_extra_bal_s3": bal_best,
            "best_extra_pro_s1": pro_s1_best,
            "best_extra_pro_s3": float(be.get("pro_s3_acc", 0.0)),
            "final_extra_pro_s3": float(fe.get("pro_s3_acc", 0.0)),
            "recomputed_sel_score": recomp_sel,
            "cfg": {
                k: ft["cfg"].get(k)
                for k in (
                    "lr_llm",
                    "vision_lr_mult",
                    "lr_head_mult",
                    "freeze_backbone_steps",
                    "cautious_wd",
                    "ema_decay",
                    "pack_k",
                    "spatial_pack",
                    "shared_visual_prefix",
                    "progressive_res_switch_frac",
                    "stage1_multiscale_prob",
                    "stage1_m1008_zoom_prob",
                    "fovea_warp_prob",
                    "hard_neg_prob",
                    "gui_g2_weight",
                    "enable_innerzoom",
                    "innerzoom_aux_weight",
                    "teacher_kd_lambda",
                )
            },
        }

    # Pure-stdlib CPU inspection of InnerZoom gate scalars in action_heads.fp16.safetensors
    iz_weights = {}
    for tag, rel in [
        ("v11_sft", "stage_a_v11/sft_merged_strict/merged_strict/action_heads.fp16.safetensors"),
        ("v11_grpo", "stage_a_v11/grpo_merged_strict/merged_strict/action_heads.fp16.safetensors"),
    ]:
        st = load_safetensors_f32(RESULTS_DIR / rel)
        iz_weights[tag] = {
            "iz_alpha_l": [round(x, 6) for x in st["head_step1.pointer.iz_alpha_l"][2]],
            "iz_gamma_h": [round(x, 6) for x in st["head_step1.pointer.iz_gamma_h"][2]],
            "nonfinite_tensors": sum(
                1 for _, _, vals in st.values() if any(not math.isfinite(x) for x in vals)
            ),
            "tensor_count": len(st),
        }

    # Parse peak micro-val from v11_sft_train.log
    v11_sft_log = (RESULTS_DIR / "stage_a_v11/final_test_eval/v11_sft_train.log").read_text(errors="replace")
    eval_curve = []
    pat = re.compile(
        r"EVAL-3S\s+(\S+)\]\s+opt=(\d+).*?v2 s1=([\d.]+)% s2=([\d.]+)% s3=([\d.]+)%.*?pro s1=([\d.]+)% s2=([\d.]+)% s3=([\d.]+)%.*?bal_s3=([\d.]+)%"
    )
    for m in pat.finditer(v11_sft_log):
        bal_s3 = float(m.group(9)) / 100.0
        pro_s1 = float(m.group(6)) / 100.0
        eval_curve.append({
            "tag": m.group(1),
            "opt": int(m.group(2)),
            "v2_s3": float(m.group(5)),
            "pro_s1": float(m.group(6)),
            "pro_s2": float(m.group(7)),
            "pro_s3": float(m.group(8)),
            "bal_s3": float(m.group(9)),
            "sel_score": round((0.7 * bal_s3 + 0.3 * pro_s1) * 100.0, 2),
        })

    return {
        "pro_deltas": {
            "v10_grpo_to_v11_sft": delta_block(v10_g_pro, v11_s_pro),
            "v11_sft_to_v11_grpo": delta_block(v11_s_pro, v11_g_pro),
            "v10_grpo_to_v11_grpo": delta_block(v10_g_pro, v11_g_pro),
        },
        "v2_deltas": {
            "v10_grpo_to_v11_grpo_pp": round((v11_g_v2["stage3"]["overall"]["acc"] - v10_g_v2["stage3"]["overall"]["acc"]) * 100, 2),
            "v10_grpo_to_v11_grpo_text_pp": round((v11_g_v2["stage3"]["by_ui_type"]["text"]["acc"] - v10_g_v2["stage3"]["by_ui_type"]["text"]["acc"]) * 100, 2),
            "v10_grpo_to_v11_grpo_icon_pp": round((v11_g_v2["stage3"]["by_ui_type"]["icon"]["acc"] - v10_g_v2["stage3"]["by_ui_type"]["icon"]["acc"]) * 100, 2),
            "v10_grpo_s2_to_s3_reg": v10_g_v2["regressed_s2_to_s3"],
            "v11_sft_s2_to_s3_reg": v11_s_v2["regressed_s2_to_s3"],
            "v11_grpo_s2_to_s3_reg": v11_g_v2["regressed_s2_to_s3"],
        },
        "app_diffs": app_diffs,
        "summaries": summaries,
        "innerzoom_weights": iz_weights,
        "v11_sft_eval_curve": eval_curve,
    }


def print_report(sb: list[dict[str, Any]], pro: dict[str, Any], diff: dict[str, Any]) -> None:
    print("=== 1. SCOREBOARD (ScreenSpot-Pro & ScreenSpot-v2) ===")
    print(f"{'Run':<20} | {'Pro S1':>7} {'Pro S2':>7} {'Pro Fin':>7} {'Txt':>6} {'Ico':>6} {'Tiny':>6} {'Err':>6} | {'v2 S1':>7} {'v2 Fin':>7}")
    for r in sb:
        f = lambda x: f"{x*100:6.2f}%" if x is not None else "      -"
        ef = lambda x: f"{x:6.1f}" if x is not None else "     -"
        print(f"{r['run']:<20} | {f(r['pro_s1'])} {f(r['pro_s2'])} {f(r['pro_final'])} {f(r['pro_text'])} {f(r['pro_icon'])} {f(r['pro_tiny'])} {ef(r['pro_err_final'])} | {f(r['v2_s1'])} {f(r['v2_final'])}")

    print("\n=== 2. v10_grpo CATEGORY BREAKDOWN (N=1,581) ===")
    print(f"{'Category':<11} {'N':>4} | {'10g S3':>7} {'Miss':>4} {'3x3':>7} {'0.35x':>7} {'in035':>6} {'c035':>6} {'r5_p':>6} | {'11s S3':>7} {'11g S3':>7} {'d11g':>7}")
    for c in pro["categories"]:
        print(
            f"{c['category']:<11} {c['n']:4d} | {c['v10_s3_pct']:6.2f}% {c['v10_s3_misses']:4d} {c['v10_3x3_pct']:6.2f}% "
            f"{c['v10_035_pct']:6.2f}% {c['v10_in035_pct']:5.1f}% {c['v10_cond035_pct']:5.1f}% {c['v10_r5_patch_pct']:5.1f}% | "
            f"{c['v11_sft_s3_pct']:6.2f}% {c['v11_grpo_s3_pct']:6.2f}% {c['delta_v11g_vs_v10g_pp']:+6.2f}"
        )

    print("\n=== 3. RELATIVE BBOX AREA & SCREEN RESOLUTION (v10_grpo 0.35x) ===")
    for b in pro["relative_area"]:
        print(
            f"  Area {b['bucket']:<10} N={b['n']:4d} ({b['share_pct']:5.2f}%) ico={b['icon_pct']:4.1f}% | "
            f"s1={b['s1_ptr_pct']:5.2f}% in035={b['in035_pct']:5.1f}% 035={b['p2_035_pct']:5.2f}% cond={b['cond035_pct']:5.1f}% | "
            f"misses={b['misses_035']:3d} ({b['miss_share_pct']:5.2f}% of misses)"
        )
    for rb in pro["resolution"]:
        print(
            f"  Res  {rb['bucket']:<15} N={rb['n']:4d} ({rb['share_pct']:5.2f}%) | "
            f"s1={rb['s1_ptr_pct']:5.2f}% in035={rb['in035_pct']:5.1f}% 035={rb['p2_035_pct']:5.2f}% cond={rb['cond035_pct']:5.1f}% misses={rb['misses_035']:3d}"
        )
    uw = pro["ultrawide_only_3stage"]
    print(f"  3-stage pipe on 4 ultrawide-only apps ({uw['apps']}): {uw['hits']}/{uw['total']} ({uw['acc_pct']:.2f}%) vs other 22 apps: {uw['other_hits']}/{uw['other_total']} ({uw['other_acc_pct']:.2f}%)")

    print(f"\n=== 4. EXACT MISS TAXONOMY (v10_grpo 0.35x, {pro['p2_035_misses']}/1581 misses = {pct(pro['p2_035_misses'], 1581):.2f}%) ===")
    for t in pro["miss_taxonomy"]:
        print(
            f"  {t['bucket']:<30}: {t['count']:4d} ({t['pct_of_misses']:5.2f}% misses, {t['pct_of_all']:5.2f}% all) | "
            f"text={t['text']:3d} icon={t['icon']:3d} uw={t['ultrawide']:3d}"
        )
    pr = pro["patch_and_ranking"]
    print(
        f"  Patch/Ranking: s1={pr['s1_exact_hits']} ({pct(pr['s1_exact_hits'], 1581):.2f}%), "
        f"r1_patch={pr['r1_patch_hits']} ({pct(pr['r1_patch_hits'], 1581):.2f}%), "
        f"subpatch_miss={pr['r1_subpatch_misses']} ({pct(pr['r1_subpatch_misses'], 1581):.2f}%), "
        f"r5_patch={pr['r5_patch_hits']} ({pct(pr['r5_patch_hits'], 1581):.2f}%), "
        f"oracle_035_U_fovC={pr['oracle_union_035_foveac_hits']} ({pr['oracle_union_035_foveac_pct']:.2f}%)"
    )

    print("\n=== 5. v10_grpo vs v11 REGRESSION SUMMARY ===")
    for label, blk in diff["pro_deltas"].items():
        print(
            f"  {label:<22}: all={blk['total_hits']:+4d} ({blk['total_pp']:+6.2f}pp) | "
            f"txt={blk['text_hits']:+4d} ({blk['text_pp']:+6.2f}pp) ico={blk['icon_hits']:+4d} ({blk['icon_pp']:+6.2f}pp) | "
            f"mac={blk['macos_hits']:+4d} ({blk['macos_pp']:+6.2f}pp) win={blk['windows_hits']:+4d} ({blk['windows_pp']:+6.2f}pp) lin={blk['linux_hits']:+3d}"
        )
    print(f"  ScreenSpot-v2 delta (v10_grpo -> v11_grpo): {diff['v2_deltas']}")
    print("  Best-ckpt bug check:")
    for tag in ("v10_sft", "v10_grpo", "v11_sft", "v11_grpo"):
        s = diff["summaries"][tag]
        print(
            f"    {tag:<9}: chosen={s['chosen_ckpt']:<12} best_opt={s['micro_val_best_opt']} "
            f"best_stored={s['micro_val_best_bal_s2']:.4f} (recomp_sel={s['recomputed_sel_score']:.4f}) "
            f"final_bal={s['micro_val_final_bal_s2']:.4f}"
        )
    print(f"  InnerZoom weights: {diff['innerzoom_weights']}")
    print("  Top 6 worst app regressions (v10_grpo -> v11_grpo):")
    for a in diff["app_diffs"][:6]:
        print(f"    {a['app']:<15} ({a['category']:<10}, N={a['n']:2d}): {a['v10_grpo_s3_pct']:5.1f}% -> {a['v11_grpo_s3_pct']:5.1f}% ({a['delta_pp']:+6.2f}pp, {a['delta_hits']:+3d} hits)")
    print("  Top 4 improved apps (v10_grpo -> v11_grpo):")
    for a in diff["app_diffs"][-4:]:
        print(f"    {a['app']:<15} ({a['category']:<10}, N={a['n']:2d}): {a['v10_grpo_s3_pct']:5.1f}% -> {a['v11_grpo_s3_pct']:5.1f}% ({a['delta_pp']:+6.2f}pp, {a['delta_hits']:+3d} hits)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage A ScreenSpot-Pro failure forensics (CPU read-only).")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional path to dump full structured JSON.")
    args = ap.parse_args()

    sb = analyze_scoreboard()
    v10_ps = load_jsonl("stage_a_v10_forensics/foveafocus_v10_per_sample.jsonl")
    v8_ps = load_jsonl("stage_a_v8_zoom_probe/per_sample.jsonl")
    v10_pipe = load_eval_by_benchmark("stage_a_v10/final_test_eval/grpo_eval_full_benchmarks_2853_3stage.json")["screenspot_pro"]
    v10_3x3 = load_eval_by_benchmark("stage_a_v10/final_test_eval/grpo_v10_grpo_three_stage_local3x3.json")["screenspot_pro"]
    v11_sft = load_eval_by_benchmark("stage_a_v11/final_test_eval/sft_eval_full_benchmarks_2853_3stage.json")["screenspot_pro"]
    v11_grpo = load_eval_by_benchmark("stage_a_v11/final_test_eval/grpo_eval_full_benchmarks_2853_3stage.json")["screenspot_pro"]

    pro = analyze_v10_per_sample(v10_ps, v8_ps, v10_pipe, v10_3x3, v11_sft, v11_grpo)
    diff = analyze_v10_vs_v11()

    print_report(sb, pro, diff)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"scoreboard": sb, "v10_pro_forensics": pro, "v10_vs_v11_diff": diff}
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON summary to {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
