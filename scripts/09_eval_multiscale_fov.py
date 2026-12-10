#!/usr/bin/env python3
"""Evaluate zero-shot Multi-Scale FoV Search (C = {0.55, 0.75, 1.00}) across U1652 & SUES-200."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.datasets.manifests import load_manifest_csv
from tokengeo.eval.metrics import compute_retrieval_metrics
from tokengeo.features.extractor import FrozenDINOBackbone, extract_or_load_features
from tokengeo.matching.core import score_queries_against_gallery


def eval_multiscale(
    backbone: FrozenDINOBackbone,
    q_manifest: Path,
    g_manifest: Path,
    cache_dir: Path,
    scales: List[float],
    angles: List[float],
    device: torch.device,
):
    q_rows = load_manifest_csv(q_manifest)
    g_rows = load_manifest_csv(g_manifest)
    q_paths = [json.loads(r["image_paths"])[0] for r in q_rows]
    q_labels = [r["location_id"] for r in q_rows]
    g_paths = [json.loads(r["image_paths"])[0] for r in g_rows]
    g_labels = [r["location_id"] for r in g_rows]

    g_feats = extract_or_load_features(
        backbone, g_paths, cache_dir=cache_dir, img_size=512, crop_black=False, fov_crop=1.0, desc="Gallery",
    )

    per_scale_mats = {}
    for sc in scales:
        ang_max = None
        for ang in angles:
            qf = extract_or_load_features(
                backbone, q_paths, cache_dir=cache_dir, img_size=512,
                crop_black=True, fov_crop=sc, angle_deg=ang, desc=f"Q s={sc} a={ang}",
            )
            mat = score_queries_against_gallery(qf["dtf"], g_feats["dtf"], modes=("full",), device=device)["full"].numpy()
            ang_max = mat if ang_max is None else np.maximum(ang_max, mat)
        per_scale_mats[sc] = ang_max

    out = {"per_scale": {}}
    for sc, mat in per_scale_mats.items():
        m, _ = compute_retrieval_metrics(mat, q_labels, g_labels)
        out["per_scale"][f"{sc:.2f}"] = {"R@1": m["R@1"], "AP": m["AP"], "hits": m["hits_at_1"], "n": m["num_queries"]}

    fused = np.maximum.reduce(list(per_scale_mats.values()))
    mf, _ = compute_retrieval_metrics(fused, q_labels, g_labels)
    out["multiscale_max"] = {"R@1": mf["R@1"], "AP": mf["AP"], "hits": mf["hits_at_1"], "n": mf["num_queries"]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, required=True)
    parser.add_argument("--dinov3-weights", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--scales", default="0.55,0.75,1.00")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    scales = [float(x) for x in args.scales.split(",")]
    backbone = FrozenDINOBackbone("dinov3_vitb16", args.dinov3_weights, device=args.device)
    device = torch.device(args.device)
    cache = args.outputs_root / "cache/dinov3_b"

    report = {
        "scales": scales,
        "u1652_14f_d2s_rot0": eval_multiscale(
            backbone,
            args.outputs_root / "bevs/u1652_query_drone_14f/bev_manifest.csv",
            args.outputs_root / "manifests/u1652/u1652_gallery_satellite.csv",
            cache, scales, [0.0], device,
        ),
        "sues200_150m_d2s_c4": eval_multiscale(
            backbone,
            args.outputs_root / "bevs/sues200_150m_14f/bev_manifest.csv",
            args.outputs_root / "manifests/sues200/sues200_gallery_satellite_200.csv",
            cache, scales, [0.0, 90.0, 180.0, 270.0], device,
        ),
        "sues200_200m_d2s_c4": eval_multiscale(
            backbone,
            args.outputs_root / "bevs/sues200_200m_14f/bev_manifest.csv",
            args.outputs_root / "manifests/sues200/sues200_gallery_satellite_200.csv",
            cache, scales, [0.0, 90.0, 180.0, 270.0], device,
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
