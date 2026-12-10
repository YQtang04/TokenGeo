#!/usr/bin/env python3
"""Universal TokenGeo retrieval evaluator (supports BEV, multi-frame RAW, FoV/adaptive crop,
full 9-condition factorial ablation, bootstrap 95% CI, and SHA256 audit logging).

Memory-safe streaming: automatically chunks large query sets (>1500 frames, e.g. RAW14=9814
or RAW-all=37855) so peak host RAM stays under ~4 GB.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.datasets.manifests import load_manifest_csv
from tokengeo.eval.metrics import compute_retrieval_metrics, paired_bootstrap_ci, sha256_array
from tokengeo.features.extractor import FrozenDINOBackbone, extract_or_load_features
from tokengeo.matching.core import (
    aggregate_sequence_scores,
    compute_global_cosine_scores,
    score_queries_against_gallery,
)


def flatten_manifest(rows: List[Dict]):
    flat_paths: List[str] = []
    flat_occ: List[Optional[str]] = []
    flat_sup: List[Optional[str]] = []
    groups: List[List[int]] = []
    labels: List[str] = []
    for r in rows:
        paths = json.loads(r["image_paths"])
        occ = r.get("occupied_mask_path") or None
        sup = r.get("support_mask_path") or None
        grp = []
        for p in paths:
            grp.append(len(flat_paths))
            flat_paths.append(p)
            flat_occ.append(occ)
            flat_sup.append(sup)
        groups.append(grp)
        labels.append(r["location_id"])
    return flat_paths, flat_occ, flat_sup, groups, labels


def save_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--model-name", choices=FrozenDINOBackbone.SUPPORTED, default="dinov3_vitb16")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--query-crop-black", action="store_true")
    parser.add_argument("--gallery-crop-black", action="store_true")
    parser.add_argument("--query-fov-crop", type=float, default=1.0)
    parser.add_argument("--gallery-fov-crop", type=float, default=1.0)
    parser.add_argument("--query-adaptive-fov", action="store_true")
    parser.add_argument("--gallery-adaptive-fov", action="store_true")
    parser.add_argument("--adaptive-quantile", type=float, default=0.85)
    parser.add_argument("--adaptive-min-ratio", type=float, default=0.55)
    parser.add_argument("--query-angle", type=float, default=0.0)
    parser.add_argument("--angles", default="", help="Optional comma-separated C4/multi-angle search on BEV view (e.g. '0,90,180,270')")
    parser.add_argument("--rotate-side", choices=("query", "gallery"), default="query", help="Which side to rotate when --angles is given")
    parser.add_argument("--rho", type=float, default=0.8)
    parser.add_argument("--sigma-ndc", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gallery-block-size", type=int, default=128)
    parser.add_argument("--query-chunk-size", type=int, default=512)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--save-scores", action="store_true")
    parser.add_argument("--skip-raw-branch", action="store_true", help="Only evaluate DTF branch + globals")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"

    q_rows = load_manifest_csv(args.queries)
    g_rows = load_manifest_csv(args.gallery)
    q_paths, q_occ, q_sup, q_groups, q_labels = flatten_manifest(q_rows)
    g_paths, g_occ, g_sup, g_groups, g_labels = flatten_manifest(g_rows)

    q_is_seq = any(len(g) > 1 for g in q_groups)
    g_is_seq = any(len(g) > 1 for g in g_groups)

    backbone = FrozenDINOBackbone(args.model_name, args.weights, device=args.device)
    img_size = args.img_size or backbone.default_img_size
    device = torch.device(args.device)

    angles = [float(x.strip()) for x in args.angles.split(",") if x.strip()] if args.angles else [float(args.query_angle)]

    modes_all = ["global_patch", "global_cls"]
    if not args.skip_raw_branch:
        modes_all += ["raw_dense", "raw_rcv", "raw_ndc", "raw_full"]
    modes_all += ["dtf_dense", "dtf_rcv", "dtf_ndc", "dtf_full"]

    use_streaming = len(q_paths) > 1500
    n_q_frames = len(q_paths)
    n_g_frames = len(g_paths)

    def eval_single_angle(ang: float) -> Dict[str, torch.Tensor]:
        q_ang = ang if args.rotate_side == "query" else 0.0
        g_ang = ang if args.rotate_side == "gallery" else 0.0
        g_feats = extract_or_load_features(
            backbone,
            g_paths,
            cache_dir=args.cache_dir,
            img_size=img_size,
            crop_black=args.gallery_crop_black,
            fov_crop=args.gallery_fov_crop,
            adaptive_fov=args.gallery_adaptive_fov,
            occupied_mask_paths=g_occ,
            support_mask_paths=g_sup,
            adaptive_quantile=args.adaptive_quantile,
            adaptive_min_ratio=args.adaptive_min_ratio,
            angle_deg=g_ang,
            batch_size=args.batch_size,
            desc=f"Gallery features (rot={g_ang:.0f})",
        )
        mats = {m: torch.empty((n_q_frames, n_g_frames), dtype=torch.float32) for m in modes_all}
        if not use_streaming:
            q_feats = extract_or_load_features(
                backbone,
                q_paths,
                cache_dir=args.cache_dir,
                img_size=img_size,
                crop_black=args.query_crop_black,
                fov_crop=args.query_fov_crop,
                adaptive_fov=args.query_adaptive_fov,
                occupied_mask_paths=q_occ,
                support_mask_paths=q_sup,
                adaptive_quantile=args.adaptive_quantile,
                adaptive_min_ratio=args.adaptive_min_ratio,
                angle_deg=q_ang,
                batch_size=args.batch_size,
                desc=f"Query features (rot={q_ang:.0f})",
            )
            mats["global_patch"] = compute_global_cosine_scores(q_feats["global_patch"], g_feats["global_patch"])
            mats["global_cls"] = compute_global_cosine_scores(q_feats["cls_token"], g_feats["cls_token"])
            if not args.skip_raw_branch:
                raw_s = score_queries_against_gallery(
                    q_feats["patch_norm"], g_feats["patch_norm"], rho=args.rho, sigma_ndc=args.sigma_ndc,
                    gallery_block_size=args.gallery_block_size, device=device,
                )
                for m, mat in raw_s.items():
                    mats[f"raw_{m}"] = mat
            dtf_s = score_queries_against_gallery(
                q_feats["dtf"], g_feats["dtf"], rho=args.rho, sigma_ndc=args.sigma_ndc,
                gallery_block_size=args.gallery_block_size, device=device,
            )
            for m, mat in dtf_s.items():
                mats[f"dtf_{m}"] = mat
        else:
            print(f"[STREAMING] Large query set ({n_q_frames} frames): scoring in chunks of {args.query_chunk_size}")
            for q0 in tqdm(range(0, n_q_frames, args.query_chunk_size), desc="Streaming query chunks"):
                q1 = min(n_q_frames, q0 + args.query_chunk_size)
                q_feats = extract_or_load_features(
                    backbone,
                    q_paths[q0:q1],
                    cache_dir=None,
                    img_size=img_size,
                    crop_black=args.query_crop_black,
                    fov_crop=args.query_fov_crop,
                    adaptive_fov=args.query_adaptive_fov,
                    occupied_mask_paths=q_occ[q0:q1],
                    support_mask_paths=q_sup[q0:q1],
                    adaptive_quantile=args.adaptive_quantile,
                    adaptive_min_ratio=args.adaptive_min_ratio,
                    angle_deg=q_ang,
                    batch_size=args.batch_size,
                    num_workers=2,
                    desc=f"Chunk {q0}:{q1}",
                )
                mats["global_patch"][q0:q1] = compute_global_cosine_scores(
                    q_feats["global_patch"], g_feats["global_patch"]
                )
                mats["global_cls"][q0:q1] = compute_global_cosine_scores(
                    q_feats["cls_token"], g_feats["cls_token"]
                )
                if not args.skip_raw_branch:
                    raw_s = score_queries_against_gallery(
                        q_feats["patch_norm"], g_feats["patch_norm"], rho=args.rho, sigma_ndc=args.sigma_ndc,
                        gallery_block_size=args.gallery_block_size, device=device,
                    )
                    for m, mat in raw_s.items():
                        mats[f"raw_{m}"][q0:q1] = mat
                dtf_s = score_queries_against_gallery(
                    q_feats["dtf"], g_feats["dtf"], rho=args.rho, sigma_ndc=args.sigma_ndc,
                    gallery_block_size=args.gallery_block_size, device=device,
                )
                for m, mat in dtf_s.items():
                    mats[f"dtf_{m}"][q0:q1] = mat
                del q_feats
        return mats

    frame_score_mats: Dict[str, torch.Tensor] = {}
    for ang in angles:
        cur_mats = eval_single_angle(ang)
        if not frame_score_mats:
            frame_score_mats = cur_mats
        else:
            for m in modes_all:
                frame_score_mats[m] = torch.maximum(frame_score_mats[m], cur_mats[m])

    def finalize_matrix(mat: torch.Tensor) -> np.ndarray:
        if q_is_seq or g_is_seq:
            mat = aggregate_sequence_scores(mat, q_groups, g_groups if g_is_seq else None)
        return mat.numpy()

    results = {}
    per_query_all = {}
    for method_name in modes_all:
        mat = finalize_matrix(frame_score_mats[method_name])
        metrics, per_q = compute_retrieval_metrics(mat, q_labels, g_labels)
        metrics["score_sha256"] = sha256_array(mat.astype(np.float32))
        if args.bootstrap_resamples > 0:
            metrics["R@1_ci95"] = paired_bootstrap_ci(
                [r["r1"] for r in per_q], n_resamples=args.bootstrap_resamples
            )
            metrics["AP_ci95"] = paired_bootstrap_ci(
                [r["ap"] for r in per_q], n_resamples=args.bootstrap_resamples
            )
        results[method_name] = metrics
        per_query_all[method_name] = per_q
        save_csv(args.out_dir / f"per_query_{method_name}.csv", per_q)
        if args.save_scores:
            np.save(args.out_dir / f"scores_{method_name}.npy", mat.astype(np.float32))

    paired_gains = {}
    if "dtf_full" in per_query_all and "raw_dense" in per_query_all:
        paired_gains["dtf_full_minus_raw_dense_R@1"] = paired_bootstrap_ci(
            [r["r1"] for r in per_query_all["dtf_full"]],
            [r["r1"] for r in per_query_all["raw_dense"]],
            n_resamples=args.bootstrap_resamples,
        )
        paired_gains["dtf_full_minus_raw_dense_AP"] = paired_bootstrap_ci(
            [r["ap"] for r in per_query_all["dtf_full"]],
            [r["ap"] for r in per_query_all["raw_dense"]],
            n_resamples=args.bootstrap_resamples,
        )

    payload = {
        "config": {
            "queries": str(args.queries),
            "gallery": str(args.gallery),
            "model_name": args.model_name,
            "img_size": img_size,
            "query_crop_black": args.query_crop_black,
            "gallery_crop_black": args.gallery_crop_black,
            "query_fov_crop": args.query_fov_crop,
            "gallery_fov_crop": args.gallery_fov_crop,
            "query_adaptive_fov": args.query_adaptive_fov,
            "gallery_adaptive_fov": args.gallery_adaptive_fov,
            "adaptive_quantile": args.adaptive_quantile,
            "adaptive_min_ratio": args.adaptive_min_ratio,
            "query_angle": args.query_angle,
            "rho": args.rho,
            "sigma_ndc": args.sigma_ndc,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "metrics": results,
        "paired_gains": paired_gains,
    }
    tmp = summary_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(summary_path)

    print(f"\n=== Evaluation Complete ({payload['config']['elapsed_sec']}s) -> {summary_path} ===")
    for name, m in results.items():
        print(f"  {name:14s} | R@1={m['R@1']:6.2f}% ({m['hits_at_1']}/{m['num_queries']}) | R@5={m['R@5']:6.2f}% | AP={m['AP']:6.2f}%")


if __name__ == "__main__":
    main()
