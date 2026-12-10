#!/usr/bin/env python3
"""Run fast controlled sweeps on cached BEV/gallery features:
- Mode 'fov':       Fixed FoV ratios (0.55, 0.70, 0.85, 1.00) + zero-shot adaptive support-mask FoV
- Mode 'rho_sigma': Table S4 rho sweep (0.1..1.0) & Rebuttal sigma_ndc sweep (0.5, 1.0, 2.0)
- Mode 'rotation':  8-angle yaw rotation (0..315 deg), positive-pair score profile, & C4 search
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.datasets.manifests import load_manifest_csv
from tokengeo.eval.metrics import compute_retrieval_metrics
from tokengeo.features.extractor import FrozenDINOBackbone, extract_or_load_features
from tokengeo.matching.core import score_queries_against_gallery


def _load_single_frame_manifest(path: Path):
    rows = load_manifest_csv(path)
    paths = [json.loads(r["image_paths"])[0] for r in rows]
    occ = [r.get("occupied_mask_path") or None for r in rows]
    sup = [r.get("support_mask_path") or None for r in rows]
    labels = [r["location_id"] for r in rows]
    return paths, occ, sup, labels


def run_fov_study(args, backbone: FrozenDINOBackbone) -> Dict:
    q_paths, q_occ, q_sup, q_labels = _load_single_frame_manifest(args.queries)
    g_paths, _, _, g_labels = _load_single_frame_manifest(args.gallery)
    img_size = args.img_size or backbone.default_img_size
    device = torch.device(args.device)

    g_feats = extract_or_load_features(
        backbone, g_paths, cache_dir=args.cache_dir, img_size=img_size,
        crop_black=False, fov_crop=1.0, batch_size=args.batch_size, desc="Gallery (FoV)",
    )

    configs = [
        {"name": "fov_0.55", "fov_crop": 0.55, "adaptive_fov": False},
        {"name": "fov_0.70", "fov_crop": 0.70, "adaptive_fov": False},
        {"name": "fov_0.85", "fov_crop": 0.85, "adaptive_fov": False},
        {"name": "fov_1.00", "fov_crop": 1.00, "adaptive_fov": False},
        {"name": "adaptive_q0.80", "fov_crop": 1.00, "adaptive_fov": True, "adaptive_quantile": 0.80},
        {"name": "adaptive_q0.85", "fov_crop": 1.00, "adaptive_fov": True, "adaptive_quantile": 0.85},
        {"name": "adaptive_q0.90", "fov_crop": 1.00, "adaptive_fov": True, "adaptive_quantile": 0.90},
    ]

    out = {}
    for cfg in configs:
        q_feats = extract_or_load_features(
            backbone, q_paths, cache_dir=args.cache_dir, img_size=img_size,
            crop_black=args.query_crop_black,
            fov_crop=cfg["fov_crop"],
            adaptive_fov=cfg["adaptive_fov"],
            occupied_mask_paths=q_occ,
            support_mask_paths=q_sup,
            adaptive_quantile=cfg.get("adaptive_quantile", 0.85),
            adaptive_min_ratio=0.55,
            batch_size=args.batch_size,
            desc=f"Query {cfg['name']}",
        )
        raw_s = score_queries_against_gallery(
            q_feats["patch_norm"], g_feats["patch_norm"], rho=args.rho, sigma_ndc=args.sigma_ndc,
            device=device, modes=("dense",),
        )
        dtf_s = score_queries_against_gallery(
            q_feats["dtf"], g_feats["dtf"], rho=args.rho, sigma_ndc=args.sigma_ndc,
            device=device, modes=("dense", "rcv", "ndc", "full"),
        )
        entry = {}
        m_raw, _ = compute_retrieval_metrics(raw_s["dense"].numpy(), q_labels, g_labels)
        entry["raw_dense"] = {k: m_raw[k] for k in ("R@1", "R@5", "AP", "hits_at_1", "num_queries")}
        for k in ("dense", "rcv", "ndc", "full"):
            m, _ = compute_retrieval_metrics(dtf_s[k].numpy(), q_labels, g_labels)
            entry[f"dtf_{k}"] = {x: m[x] for x in ("R@1", "R@5", "AP", "hits_at_1", "num_queries")}
        out[cfg["name"]] = entry
        print(f"  [FoV {cfg['name']:15s}] Raw={entry['raw_dense']['R@1']:6.2f} | TokenGeo={entry['dtf_full']['R@1']:6.2f}/{entry['dtf_full']['AP']:6.2f}")
    return out


def run_rho_sigma_sweep(args, backbone: FrozenDINOBackbone) -> Dict:
    q_paths, q_occ, q_sup, q_labels = _load_single_frame_manifest(args.queries)
    g_paths, _, _, g_labels = _load_single_frame_manifest(args.gallery)
    img_size = args.img_size or backbone.default_img_size
    device = torch.device(args.device)

    q_feats = extract_or_load_features(
        backbone, q_paths, cache_dir=args.cache_dir, img_size=img_size,
        crop_black=args.query_crop_black, fov_crop=args.query_fov_crop,
        adaptive_fov=args.query_adaptive_fov, occupied_mask_paths=q_occ, support_mask_paths=q_sup,
        batch_size=args.batch_size, desc="Query (sweep)",
    )
    g_feats = extract_or_load_features(
        backbone, g_paths, cache_dir=args.cache_dir, img_size=img_size,
        crop_black=False, fov_crop=1.0, batch_size=args.batch_size, desc="Gallery (sweep)",
    )

    rho_results = {}
    for rho in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        s = score_queries_against_gallery(
            q_feats["dtf"], g_feats["dtf"], rho=rho, sigma_ndc=1.0, device=device, modes=("full",),
        )
        m, _ = compute_retrieval_metrics(s["full"].numpy(), q_labels, g_labels)
        rho_results[f"{rho:.2f}"] = {k: m[k] for k in ("R@1", "R@5", "R@10", "AP", "hits_at_1")}
        print(f"  [rho={rho:.2f}, sigma=1.0] R@1={m['R@1']:6.2f}% R@5={m['R@5']:6.2f}% R@10={m['R@10']:6.2f}% AP={m['AP']:6.2f}%")

    sigma_results = {}
    for sigma in [0.5, 1.0, 2.0, 3.0]:
        s = score_queries_against_gallery(
            q_feats["dtf"], g_feats["dtf"], rho=0.8, sigma_ndc=sigma, device=device, modes=("full", "ndc"),
        )
        m_full, _ = compute_retrieval_metrics(s["full"].numpy(), q_labels, g_labels)
        m_ndc, _ = compute_retrieval_metrics(s["ndc"].numpy(), q_labels, g_labels)
        sigma_results[f"{sigma:.2f}"] = {
            "dtf_full": {k: m_full[k] for k in ("R@1", "R@5", "AP", "hits_at_1")},
            "dtf_ndc": {k: m_ndc[k] for k in ("R@1", "R@5", "AP", "hits_at_1")},
        }
        print(f"  [sigma={sigma:.2f}, rho=0.8] Full={m_full['R@1']:6.2f}/{m_full['AP']:6.2f} | NDC={m_ndc['R@1']:6.2f}/{m_ndc['AP']:6.2f}")

    return {"rho_sweep": rho_results, "sigma_ndc_sweep": sigma_results}


def run_rotation_study(args, backbone: FrozenDINOBackbone) -> Dict:
    q_paths, q_occ, q_sup, q_labels = _load_single_frame_manifest(args.queries)
    g_paths, _, _, g_labels = _load_single_frame_manifest(args.gallery)
    img_size = args.img_size or backbone.default_img_size
    device = torch.device(args.device)

    g_feats = extract_or_load_features(
        backbone, g_paths, cache_dir=args.cache_dir, img_size=img_size,
        crop_black=False, fov_crop=1.0, batch_size=args.batch_size, desc="Gallery (rot)",
    )
    label_to_gidx = {lbl: idx for idx, lbl in enumerate(g_labels)}
    pos_gidx = [label_to_gidx[lbl] for lbl in q_labels]

    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    per_angle_full: Dict[int, np.ndarray] = {}
    per_angle_raw: Dict[int, np.ndarray] = {}
    per_angle_summary = {}

    for ang in angles:
        q_feats = extract_or_load_features(
            backbone, q_paths, cache_dir=args.cache_dir, img_size=img_size,
            crop_black=args.query_crop_black, fov_crop=args.query_fov_crop,
            adaptive_fov=args.query_adaptive_fov, occupied_mask_paths=q_occ, support_mask_paths=q_sup,
            angle_deg=float(ang), batch_size=args.batch_size, desc=f"Query rot {ang}deg",
        )
        s_full = score_queries_against_gallery(
            q_feats["dtf"], g_feats["dtf"], rho=args.rho, sigma_ndc=args.sigma_ndc, device=device, modes=("full",),
        )["full"].numpy()
        s_raw = score_queries_against_gallery(
            q_feats["patch_norm"], g_feats["patch_norm"], rho=args.rho, sigma_ndc=args.sigma_ndc, device=device, modes=("dense",),
        )["dense"].numpy()
        per_angle_full[ang] = s_full
        per_angle_raw[ang] = s_raw

        m_full, _ = compute_retrieval_metrics(s_full, q_labels, g_labels)
        m_raw, _ = compute_retrieval_metrics(s_raw, q_labels, g_labels)
        pos_scores = np.array([s_full[qi, pos_gidx[qi]] for qi in range(len(q_labels))], dtype=np.float64)
        per_angle_summary[str(ang)] = {
            "dtf_full_R@1": m_full["R@1"],
            "dtf_full_AP": m_full["AP"],
            "raw_dense_R@1": m_raw["R@1"],
            "raw_dense_AP": m_raw["AP"],
            "mean_positive_pair_score": float(pos_scores.mean()),
            "std_positive_pair_score": float(pos_scores.std()),
        }
        print(
            f"  [angle={ang:3d}deg] Full={m_full['R@1']:6.2f}/{m_full['AP']:6.2f} "
            f"| Raw={m_raw['R@1']:6.2f} | pos_score={pos_scores.mean():.5f}"
        )

    # Check how many positive pairs peak at 0 deg across the 8 angles
    pos_stack = np.stack(
        [[per_angle_full[a][qi, pos_gidx[qi]] for a in angles] for qi in range(len(q_labels))], axis=0
    )
    peak_at_0 = int((pos_stack.argmax(axis=1) == 0).sum())

    # C4 cardinal search (max over {0, 90, 180, 270}) and 45-offset C4 search ({45, 135, 225, 315}) and 8-angle search
    c4_cardinal_full = np.maximum.reduce([per_angle_full[a] for a in (0, 90, 180, 270)])
    c4_cardinal_raw = np.maximum.reduce([per_angle_raw[a] for a in (0, 90, 180, 270)])
    c4_offset_full = np.maximum.reduce([per_angle_full[a] for a in (45, 135, 225, 315)])
    c4_offset_raw = np.maximum.reduce([per_angle_raw[a] for a in (45, 135, 225, 315)])
    rot8_full = np.maximum.reduce([per_angle_full[a] for a in angles])

    m_c4_f, _ = compute_retrieval_metrics(c4_cardinal_full, q_labels, g_labels)
    m_c4_r, _ = compute_retrieval_metrics(c4_cardinal_raw, q_labels, g_labels)
    m_o4_f, _ = compute_retrieval_metrics(c4_offset_full, q_labels, g_labels)
    m_o4_r, _ = compute_retrieval_metrics(c4_offset_raw, q_labels, g_labels)
    m_r8_f, _ = compute_retrieval_metrics(rot8_full, q_labels, g_labels)

    return {
        "per_angle": per_angle_summary,
        "positive_pair_peak_at_0deg": {"count": peak_at_0, "total": len(q_labels)},
        "search_protocols": {
            "c4_cardinal_full": {k: m_c4_f[k] for k in ("R@1", "R@5", "AP", "hits_at_1")},
            "c4_cardinal_raw": {k: m_c4_r[k] for k in ("R@1", "R@5", "AP", "hits_at_1")},
            "c4_offset45_full": {k: m_o4_f[k] for k in ("R@1", "R@5", "AP", "hits_at_1")},
            "c4_offset45_raw": {k: m_o4_r[k] for k in ("R@1", "R@5", "AP", "hits_at_1")},
            "rot8_all_full": {k: m_r8_f[k] for k in ("R@1", "R@5", "AP", "hits_at_1")},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fov", "rho_sigma", "rotation"), required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--model-name", choices=FrozenDINOBackbone.SUPPORTED, default="dinov3_vitb16")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--query-crop-black", action="store_true")
    parser.add_argument("--query-fov-crop", type=float, default=1.0)
    parser.add_argument("--query-adaptive-fov", action="store_true")
    parser.add_argument("--rho", type=float, default=0.8)
    parser.add_argument("--sigma-ndc", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    backbone = FrozenDINOBackbone(args.model_name, args.weights, device=args.device)
    if args.mode == "fov":
        res = run_fov_study(args, backbone)
    elif args.mode == "rho_sigma":
        res = run_rho_sigma_sweep(args, backbone)
    else:
        res = run_rotation_study(args, backbone)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"[OK] Saved {args.mode} study -> {args.out_json}")


if __name__ == "__main__":
    main()
