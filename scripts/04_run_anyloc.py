#!/usr/bin/env python3
"""Evaluate faithful AnyLoc (last-layer attention Value + cosine hard-assignment C32 VLAD).

Memory-efficient streaming implementation: encodes VLAD descriptors batch-by-batch directly
from DINO last-layer attention `V` without storing full dense patch tensors in RAM.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.baselines.anyloc import encode_vlad, fit_vlad_codebook
from tokengeo.datasets.manifests import load_manifest_csv
from tokengeo.eval.metrics import compute_retrieval_metrics, paired_bootstrap_ci
from tokengeo.features.extractor import FrozenDINOBackbone, ImagePathDataset
from tokengeo.matching.core import aggregate_sequence_scores, compute_global_cosine_scores


def flatten_manifest(rows):
    flat_paths, groups, labels = [], [], []
    for r in rows:
        paths = json.loads(r["image_paths"])
        grp = []
        for p in paths:
            grp.append(len(flat_paths))
            flat_paths.append(p)
        groups.append(grp)
        labels.append(r["location_id"])
    return flat_paths, groups, labels


@torch.no_grad()
def stream_encode_vlad(
    backbone: FrozenDINOBackbone,
    image_paths: List[str],
    centers: np.ndarray,
    img_size: int,
    crop_black: bool,
    fov_crop: float,
    angle_deg: float,
    batch_size: int,
    device: torch.device,
    desc: str,
) -> torch.Tensor:
    ds = ImagePathDataset(
        image_paths=image_paths,
        img_size=img_size,
        crop_black=crop_black,
        fov_crop=fov_crop,
        angle_deg=angle_deg,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    out_chunks = []
    for batch_imgs, _ in tqdm(loader, desc=desc, leave=False):
        feats = backbone.forward_features(batch_imgs, return_last_v=True)
        vlad = encode_vlad(feats["last_v"], centers, device=device, batch_size=batch_size)
        out_chunks.append(vlad.cpu())
    return torch.cat(out_chunks, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-sat", type=Path, required=True, help="Unlabeled train satellite manifest for VLAD codebook")
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--model-name", choices=FrozenDINOBackbone.SUPPORTED, default="dinov3_vitb16")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--codebook-path", type=Path, default=None)
    parser.add_argument("--num-clusters", type=int, default=32)
    parser.add_argument("--max-patches", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query-crop-black", action="store_true")
    parser.add_argument("--gallery-crop-black", action="store_true")
    parser.add_argument("--query-fov-crop", type=float, default=1.0)
    parser.add_argument("--gallery-fov-crop", type=float, default=1.0)
    parser.add_argument("--angles", default="0", help="Comma-separated query rotation angles (e.g. 0,90,180,270)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    angles = [float(a.strip()) for a in args.angles.split(",") if a.strip()]
    backbone = FrozenDINOBackbone(args.model_name, args.weights, device=args.device)
    img_size = backbone.default_img_size
    device = torch.device(args.device)

    if args.codebook_path and args.codebook_path.is_file():
        centers = np.load(args.codebook_path)
    else:
        tr_paths, _, _ = flatten_manifest(load_manifest_csv(args.train_sat))
        ds_tr = ImagePathDataset(tr_paths, img_size=img_size)
        loader_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        v_chunks = []
        for batch_imgs, _ in tqdm(loader_tr, desc="AnyLoc train sat V", leave=False):
            feats = backbone.forward_features(batch_imgs, return_last_v=True)
            v_chunks.append(feats["last_v"].to(torch.float16).cpu())
        centers = fit_vlad_codebook(
            torch.cat(v_chunks, dim=0), num_clusters=args.num_clusters, max_patches=args.max_patches, seed=args.seed
        )
        if args.codebook_path:
            args.codebook_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.codebook_path, centers)

    q_paths, q_groups, q_labels = flatten_manifest(load_manifest_csv(args.queries))
    g_paths, g_groups, g_labels = flatten_manifest(load_manifest_csv(args.gallery))
    q_is_seq = any(len(g) > 1 for g in q_groups)
    g_is_seq = any(len(g) > 1 for g in g_groups)

    g_vlad = stream_encode_vlad(
        backbone, g_paths, centers, img_size, args.gallery_crop_black, args.gallery_fov_crop,
        0.0, args.batch_size, device, "AnyLoc gallery VLAD",
    )

    sim_max = None
    for ang in angles:
        q_vlad = stream_encode_vlad(
            backbone, q_paths, centers, img_size, args.query_crop_black, args.query_fov_crop,
            ang, args.batch_size, device, f"AnyLoc query VLAD rot={ang:.0f}",
        )
        sim_a = compute_global_cosine_scores(q_vlad, g_vlad)
        if q_is_seq or g_is_seq:
            sim_a = aggregate_sequence_scores(sim_a, q_groups, g_groups if g_is_seq else None)
        sim_max = sim_a if sim_max is None else torch.maximum(sim_max, sim_a)

    metrics, per_q = compute_retrieval_metrics(sim_max.numpy(), q_labels, g_labels)
    metrics["R@1_ci95"] = paired_bootstrap_ci([r["r1"] for r in per_q], n_resamples=10000)
    metrics["AP_ci95"] = paired_bootstrap_ci([r["ap"] for r in per_q], n_resamples=10000)
    payload = {
        "model_name": args.model_name,
        "num_clusters": args.num_clusters,
        "angles": angles,
        "queries": str(args.queries),
        "gallery": str(args.gallery),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "metrics": metrics,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"[AnyLoc {args.model_name}] R@1={metrics['R@1']:.2f}% ({metrics['hits_at_1']}/{metrics['num_queries']}) | AP={metrics['AP']:.2f}%")


if __name__ == "__main__":
    main()
