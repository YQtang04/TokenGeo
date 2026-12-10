#!/usr/bin/env python3
"""Prepare and evaluate UAV-VisLoc (Table 4 + pJu8 Q10 metric error distribution).

Implements the exact Game4Loc fixed-gallery tile protocol (256x256 tiles at 2x/4x pyramid levels,
IoU > 0.39 positive, C4 rotation search over {0, 90, 180, 270} degrees), reporting:
  - R@1, R@5, R@10, AP (trapezoid & standard)
  - Dis@1 Mean / Median / P90 / Max (meters)
  - Thresholded accuracy SR@25m / SR@50m / SR@100m / SR@500m
  - Supports both direct single-frame UAV (matching Paper Table 4) and optional VGGT-BEV control.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.baselines.anyloc import encode_vlad, fit_vlad_codebook
from tokengeo.eval.metrics import (
    compute_retrieval_metrics,
    compute_visloc_geo_metrics,
    haversine_meters,
    paired_bootstrap_ci,
    sha256_array,
)
from tokengeo.features.extractor import FrozenDINOBackbone, ImagePathDataset, extract_or_load_features
from tokengeo.matching.core import compute_global_cosine_scores, score_queries_against_gallery
from torch.utils.data import DataLoader
from tqdm import tqdm


def load_csv(path: Path) -> List[Dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def eval_anyloc_visloc(
    backbone: FrozenDINOBackbone,
    q_paths: List[str],
    g_paths: List[str],
    angles: List[float],
    crop_black_q: bool,
    codebook_path: Path | None,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    img_size = backbone.default_img_size
    # Stream gallery last_v in chunks; sample patches for VLAD codebook if not cached
    if codebook_path and codebook_path.is_file():
        centers = np.load(codebook_path)
    else:
        rng = np.random.default_rng(42)
        sample_idx = sorted(rng.choice(len(g_paths), size=min(250, len(g_paths)), replace=False).tolist())
        ds_fit = ImagePathDataset([g_paths[i] for i in sample_idx], img_size=img_size)
        loader_fit = DataLoader(ds_fit, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
        v_chunks = []
        for imgs, _ in tqdm(loader_fit, desc="VisLoc AnyLoc codebook", leave=False):
            v_chunks.append(backbone.forward_features(imgs, return_last_v=True)["last_v"].to(torch.float16).cpu())
        centers = fit_vlad_codebook(torch.cat(v_chunks, dim=0), num_clusters=32, max_patches=100000, seed=42)
        if codebook_path:
            codebook_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(codebook_path, centers)

    def _encode(paths: List[str], crop_black: bool, ang: float, desc: str) -> torch.Tensor:
        ds = ImagePathDataset(paths, img_size=img_size, crop_black=crop_black, fov_crop=1.0, angle_deg=ang)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
        chunks = []
        for imgs, _ in tqdm(loader, desc=desc, leave=False):
            v = backbone.forward_features(imgs, return_last_v=True)["last_v"]
            chunks.append(encode_vlad(v, centers, device=device, batch_size=batch_size).cpu())
        return torch.cat(chunks, dim=0)

    g_vlad = _encode(g_paths, False, 0.0, "VisLoc gallery VLAD")
    sim_max = None
    for ang in angles:
        q_vlad = _encode(q_paths, crop_black_q, ang, f"VisLoc query VLAD rot={ang:.0f}")
        sim_a = compute_global_cosine_scores(q_vlad, g_vlad).numpy()
        sim_max = sim_a if sim_max is None else np.maximum(sim_max, sim_a)
    return sim_max


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-dir", type=Path, required=True, help="Prepared Game4Loc-aligned Site directory")
    parser.add_argument("--query-source", choices=("uav", "bev"), default="uav")
    parser.add_argument("--bev-dir", type=Path, default=None, help="BEV image dir when --query-source bev")
    parser.add_argument("--model-name", choices=FrozenDINOBackbone.SUPPORTED, default="dinov3_vitb16")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--c4-angles", default="0,90,180,270")
    parser.add_argument("--rho", type=float, default=0.8)
    parser.add_argument("--sigma-ndc", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gallery-block-size", type=int, default=128)
    parser.add_argument("--run-anyloc", action="store_true", help="Also evaluate faithful AnyLoc VLAD baseline")
    parser.add_argument("--only-anyloc", action="store_true", help="Evaluate only AnyLoc (skip dense TokenGeo)")
    parser.add_argument("--codebook-path", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    angles = [float(x.strip()) for x in args.c4_angles.split(",") if x.strip()]

    gallery_rows = load_csv(args.protocol_dir / "satellite_gallery.csv")
    query_rows = load_csv(args.protocol_dir / "metadata.csv")
    if not gallery_rows or not query_rows:
        raise RuntimeError(f"Empty gallery/query metadata under {args.protocol_dir}")

    g_paths = [str(Path(r["path"])) for r in gallery_rows]
    g_ids = [r["filename"] for r in gallery_rows]
    g_latlon = [(float(r["center_latitude"]), float(r["center_longitude"])) for r in gallery_rows]

    q_paths: List[str] = []
    q_ids: List[str] = []
    q_latlon: List[tuple[float, float]] = []
    pos_sets: List[set[str]] = []
    for r in query_rows:
        qid = r["query_id"]
        if args.query_source == "bev":
            if args.bev_dir is None:
                raise ValueError("--bev-dir required when --query-source bev")
            p = args.bev_dir / f"{qid}.png"
        else:
            p = Path(r["uav_path"])
        q_paths.append(str(p))
        q_ids.append(qid)
        q_latlon.append((float(r["latitude"]), float(r["longitude"])))
        pos_col = r.get("positive_gallery_names") or r.get("positive_tiles") or ""
        pos_sets.append(set(x for x in pos_col.split("|") if x))

    backbone = FrozenDINOBackbone(args.model_name, args.weights, device=args.device)
    img_size = backbone.default_img_size
    device = torch.device(args.device)

    methods: List[str] = []
    max_scores: Dict[str, np.ndarray] = {}

    if not args.only_anyloc:
        g_feats = extract_or_load_features(
            backbone, g_paths, cache_dir=args.cache_dir, img_size=img_size,
            crop_black=False, fov_crop=1.0, batch_size=args.batch_size, desc="VisLoc gallery",
        )
        dense_methods = ["global_patch", "raw_dense", "raw_rcv", "raw_ndc", "raw_full", "dtf_dense", "dtf_rcv", "dtf_ndc", "dtf_full"]
        methods.extend(dense_methods)
        for ang in angles:
            q_feats = extract_or_load_features(
                backbone, q_paths, cache_dir=args.cache_dir, img_size=img_size,
                crop_black=(args.query_source == "bev"), fov_crop=1.0, angle_deg=ang,
                batch_size=args.batch_size, desc=f"VisLoc query rot={ang:.0f}",
            )
            cur: Dict[str, np.ndarray] = {
                "global_patch": compute_global_cosine_scores(q_feats["global_patch"], g_feats["global_patch"]).numpy(),
            }
            r_s = score_queries_against_gallery(
                q_feats["patch_norm"], g_feats["patch_norm"], rho=args.rho, sigma_ndc=args.sigma_ndc,
                gallery_block_size=args.gallery_block_size, device=device,
            )
            for m, mat in r_s.items():
                cur[f"raw_{m}"] = mat.numpy()
            d_s = score_queries_against_gallery(
                q_feats["dtf"], g_feats["dtf"], rho=args.rho, sigma_ndc=args.sigma_ndc,
                gallery_block_size=args.gallery_block_size, device=device,
            )
            for m, mat in d_s.items():
                cur[f"dtf_{m}"] = mat.numpy()

            for m in dense_methods:
                if m not in max_scores:
                    max_scores[m] = cur[m]
                else:
                    max_scores[m] = np.maximum(max_scores[m], cur[m])

    if args.run_anyloc or args.only_anyloc:
        methods.append("anyloc_vlad")
        max_scores["anyloc_vlad"] = eval_anyloc_visloc(
            backbone, q_paths, g_paths, angles,
            crop_black_q=(args.query_source == "bev"),
            codebook_path=args.codebook_path,
            batch_size=args.batch_size,
            device=device,
        )

    results = {}
    for m in methods:
        mat = max_scores[m]
        ret_m, per_q = compute_retrieval_metrics(
            mat, q_ids, g_ids, positive_sets=pos_sets, gallery_ids=g_ids
        )
        dists = []
        for qi, row in enumerate(per_q):
            gidx = row["top1_gallery_idx"]
            d_m = haversine_meters(q_latlon[qi][0], q_latlon[qi][1], g_latlon[gidx][0], g_latlon[gidx][1])
            row["dis_at_1_m"] = d_m
            dists.append(d_m)
        geo_m = compute_visloc_geo_metrics(dists)
        ret_m.update(geo_m)
        ret_m["score_sha256"] = sha256_array(mat.astype(np.float32))
        ret_m["R@1_ci95"] = paired_bootstrap_ci([r["r1"] for r in per_q], n_resamples=10000)
        results[m] = ret_m
        with (args.out_dir / f"per_query_{m}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_q[0].keys()))
            w.writeheader()
            w.writerows(per_q)

    payload = {
        "protocol_dir": str(args.protocol_dir),
        "query_source": args.query_source,
        "c4_angles": angles,
        "model_name": args.model_name,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "metrics": results,
    }
    out_path = args.out_dir / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== UAV-VisLoc ({args.query_source}, C4={angles}) Complete -> {out_path} ===")
    for m in methods:
        r = results[m]
        print(
            f"  {m:13s} | R@1={r['R@1']:6.2f}% | AP={r['AP']:6.2f}% | "
            f"Dis@1 mean={r['Dis@1_mean_m']:6.2f}m med={r['Dis@1_median_m']:5.1f}m | "
            f"SR@50m={r['SR@50m']:5.2f}% SR@100m={r['SR@100m']:5.2f}%"
        )


if __name__ == "__main__":
    main()
