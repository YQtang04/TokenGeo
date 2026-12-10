#!/usr/bin/env python3
"""Batch-evaluate SUES-200 (150/200/250/300m, D->S & S->D) for:
  1. AnyLoc (DINOv3-B) on BEV & RAW14 (0deg and C4)
  2. AnyLoc (DINOv2-B) on BEV & RAW14 (0deg and C4)
  3. TokenGeo (DINOv2-B) on BEV (C4)

Loads each frozen backbone once so all 4 altitudes x 2 directions complete in ~2 min on RTX 4090D.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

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
from tokengeo.features.extractor import FrozenDINOBackbone, ImagePathDataset, extract_or_load_features
from tokengeo.matching.core import aggregate_sequence_scores, compute_global_cosine_scores, score_queries_against_gallery


ALTITUDES = ("150m", "200m", "250m", "300m")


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
def get_or_fit_codebook(backbone: FrozenDINOBackbone, train_sat_csv: Path, cb_path: Path, batch_size: int) -> np.ndarray:
    if cb_path.is_file():
        return np.load(cb_path)
    tr_paths, _, _ = flatten_manifest(load_manifest_csv(train_sat_csv))
    ds = ImagePathDataset(tr_paths, img_size=backbone.default_img_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    v_chunks = []
    for imgs, _ in tqdm(loader, desc=f"Codebook {backbone.model_name}", leave=False):
        v_chunks.append(backbone.forward_features(imgs, return_last_v=True)["last_v"].to(torch.float16).cpu())
    centers = fit_vlad_codebook(torch.cat(v_chunks, dim=0), num_clusters=32, max_patches=100000, seed=42)
    cb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cb_path, centers)
    return centers


@torch.no_grad()
def encode_vlad_paths(
    backbone: FrozenDINOBackbone,
    paths: List[str],
    centers: np.ndarray,
    crop_black: bool,
    angle_deg: float,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    ds = ImagePathDataset(paths, img_size=backbone.default_img_size, crop_black=crop_black, angle_deg=angle_deg)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    chunks = []
    for imgs, _ in loader:
        v = backbone.forward_features(imgs, return_last_v=True)["last_v"]
        chunks.append(encode_vlad(v, centers, device=device, batch_size=batch_size).cpu())
    return torch.cat(chunks, dim=0)


def eval_pair_metrics(sim: np.ndarray, q_labels: List[str], g_labels: List[str]) -> Dict:
    m, per_q = compute_retrieval_metrics(sim, q_labels, g_labels)
    m["R@1_ci95"] = paired_bootstrap_ci([r["r1"] for r in per_q], n_resamples=10000)
    return m


def run_anyloc_for_model(
    backbone: FrozenDINOBackbone,
    outputs_root: Path,
    cb_path: Path,
    batch_size: int,
    device: torch.device,
) -> Dict:
    m_dir = outputs_root / "manifests/sues200"
    centers = get_or_fit_codebook(backbone, m_dir / "sues200_train_satellite_120.csv", cb_path, batch_size)

    g_sat_paths, _, g_sat_labels = flatten_manifest(load_manifest_csv(m_dir / "sues200_gallery_satellite_200.csv"))
    q_sat_paths, _, q_sat_labels = flatten_manifest(load_manifest_csv(m_dir / "sues200_query_satellite_80.csv"))
    g_sat_v = encode_vlad_paths(backbone, g_sat_paths, centers, False, 0.0, batch_size, device)
    q_sat_v = encode_vlad_paths(backbone, q_sat_paths, centers, False, 0.0, batch_size, device)

    res = {"bev_d2s_rot0": {}, "bev_d2s_c4": {}, "bev_s2d_rot0": {}, "bev_s2d_c4": {}, "raw14_d2s_rot0": {}, "raw14_s2d_rot0": {}}

    for alt in ALTITUDES:
        # 1) Canonical BEV (80 scenes)
        bev_csv = outputs_root / f"bevs/sues200_{alt}_14f/bev_manifest.csv"
        b_paths, _, b_labels = flatten_manifest(load_manifest_csv(bev_csv))
        sim_d2s_max, sim_s2d_max = None, None
        for ang in (0.0, 90.0, 180.0, 270.0):
            bv = encode_vlad_paths(backbone, b_paths, centers, True, ang, batch_size, device)
            s_d2s = compute_global_cosine_scores(bv, g_sat_v).numpy()
            s_s2d = compute_global_cosine_scores(q_sat_v, bv).numpy()
            if ang == 0.0:
                res["bev_d2s_rot0"][alt] = eval_pair_metrics(s_d2s, b_labels, g_sat_labels)
                res["bev_s2d_rot0"][alt] = eval_pair_metrics(s_s2d, q_sat_labels, b_labels)
            sim_d2s_max = s_d2s if sim_d2s_max is None else np.maximum(sim_d2s_max, s_d2s)
            sim_s2d_max = s_s2d if sim_s2d_max is None else np.maximum(sim_s2d_max, s_s2d)
        res["bev_d2s_c4"][alt] = eval_pair_metrics(sim_d2s_max, b_labels, g_sat_labels)
        res["bev_s2d_c4"][alt] = eval_pair_metrics(sim_s2d_max, q_sat_labels, b_labels)

        # 2) Direct RAW14 UAV (1120 images, 80 locations)
        raw_csv = m_dir / f"sues200_drone_{alt}_14f.csv"
        r_paths, r_groups, r_labels = flatten_manifest(load_manifest_csv(raw_csv))
        rv = encode_vlad_paths(backbone, r_paths, centers, False, 0.0, batch_size, device)
        s_raw_d2s = aggregate_sequence_scores(compute_global_cosine_scores(rv, g_sat_v), r_groups, None).numpy()
        s_raw_s2d = aggregate_sequence_scores(
            compute_global_cosine_scores(q_sat_v, rv), [[i] for i in range(len(q_sat_labels))], r_groups
        ).numpy()
        res["raw14_d2s_rot0"][alt] = eval_pair_metrics(s_raw_d2s, r_labels, g_sat_labels)
        res["raw14_s2d_rot0"][alt] = eval_pair_metrics(s_raw_s2d, q_sat_labels, r_labels)
        print(
            f"[AnyLoc {backbone.model_name} SUES {alt}] "
            f"RAW14 D->S={res['raw14_d2s_rot0'][alt]['R@1']:.2f} | "
            f"BEV D->S(0/C4)={res['bev_d2s_rot0'][alt]['R@1']:.2f}/{res['bev_d2s_c4'][alt]['R@1']:.2f} | "
            f"BEV S->D(0/C4)={res['bev_s2d_rot0'][alt]['R@1']:.2f}/{res['bev_s2d_c4'][alt]['R@1']:.2f}"
        )
    return res


def run_tokengeo_d2b_sues(
    backbone: FrozenDINOBackbone,
    outputs_root: Path,
    cache_dir: Path,
    batch_size: int,
    device: torch.device,
) -> Dict:
    m_dir = outputs_root / "manifests/sues200"
    g_sat_paths, _, g_sat_labels = flatten_manifest(load_manifest_csv(m_dir / "sues200_gallery_satellite_200.csv"))
    q_sat_paths, _, q_sat_labels = flatten_manifest(load_manifest_csv(m_dir / "sues200_query_satellite_80.csv"))
    img_size = backbone.default_img_size

    g_sat_f = extract_or_load_features(backbone, g_sat_paths, cache_dir=cache_dir, img_size=img_size, batch_size=batch_size, desc="D2B SUES g_sat")
    q_sat_f = extract_or_load_features(backbone, q_sat_paths, cache_dir=cache_dir, img_size=img_size, batch_size=batch_size, desc="D2B SUES q_sat")

    out = {"d2s_c4": {}, "s2d_c4": {}}
    for alt in ALTITUDES:
        bev_csv = outputs_root / f"bevs/sues200_{alt}_14f/bev_manifest.csv"
        b_paths, _, b_labels = flatten_manifest(load_manifest_csv(bev_csv))
        d2s_raw_max, d2s_dtf_max = None, None
        s2d_raw_max, s2d_dtf_max = None, None
        for ang in (0.0, 90.0, 180.0, 270.0):
            bf = extract_or_load_features(
                backbone, b_paths, cache_dir=cache_dir, img_size=img_size,
                crop_black=True, fov_crop=1.0, angle_deg=ang, batch_size=batch_size, desc=f"D2B SUES {alt} {ang:.0f}",
            )
            r_d2s = score_queries_against_gallery(bf["patch_norm"], g_sat_f["patch_norm"], modes=("dense",), device=device)["dense"].numpy()
            d_d2s = score_queries_against_gallery(bf["dtf"], g_sat_f["dtf"], modes=("full",), device=device)["full"].numpy()
            r_s2d = score_queries_against_gallery(q_sat_f["patch_norm"], bf["patch_norm"], modes=("dense",), device=device)["dense"].numpy()
            d_s2d = score_queries_against_gallery(q_sat_f["dtf"], bf["dtf"], modes=("full",), device=device)["full"].numpy()
            d2s_raw_max = r_d2s if d2s_raw_max is None else np.maximum(d2s_raw_max, r_d2s)
            d2s_dtf_max = d_d2s if d2s_dtf_max is None else np.maximum(d2s_dtf_max, d_d2s)
            s2d_raw_max = r_s2d if s2d_raw_max is None else np.maximum(s2d_raw_max, r_s2d)
            s2d_dtf_max = d_s2d if s2d_dtf_max is None else np.maximum(s2d_dtf_max, d_s2d)

        out["d2s_c4"][alt] = {
            "raw_dense": eval_pair_metrics(d2s_raw_max, b_labels, g_sat_labels),
            "dtf_full": eval_pair_metrics(d2s_dtf_max, b_labels, g_sat_labels),
        }
        out["s2d_c4"][alt] = {
            "raw_dense": eval_pair_metrics(s2d_raw_max, q_sat_labels, b_labels),
            "dtf_full": eval_pair_metrics(s2d_dtf_max, q_sat_labels, b_labels),
        }
        print(
            f"[TokenGeo DINOv2-B SUES {alt} C4] "
            f"D->S Raw={out['d2s_c4'][alt]['raw_dense']['R@1']:.2f} TokenGeo={out['d2s_c4'][alt]['dtf_full']['R@1']:.2f} | "
            f"S->D Raw={out['s2d_c4'][alt]['raw_dense']['R@1']:.2f} TokenGeo={out['s2d_c4'][alt]['dtf_full']['R@1']:.2f}"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, required=True)
    parser.add_argument("--dinov3-weights", type=Path, required=True)
    parser.add_argument("--dinov2-weights", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device(args.device)

    b3 = FrozenDINOBackbone("dinov3_vitb16", args.dinov3_weights, device=args.device)
    anyloc_d3b = run_anyloc_for_model(b3, args.outputs_root, args.outputs_root / "cache/anyloc_sues_d3b_c32.npy", args.batch_size, device)
    del b3
    torch.cuda.empty_cache()

    b2 = FrozenDINOBackbone("dinov2_vitb14", args.dinov2_weights, device=args.device)
    anyloc_d2b = run_anyloc_for_model(b2, args.outputs_root, args.outputs_root / "cache/anyloc_sues_d2b_c32.npy", args.batch_size, device)
    tokengeo_d2b = run_tokengeo_d2b_sues(b2, args.outputs_root, args.outputs_root / "cache/dinov2_b", args.batch_size, device)
    del b2
    torch.cuda.empty_cache()

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "anyloc_dinov3_b": anyloc_d3b,
        "anyloc_dinov2_b": anyloc_d2b,
        "tokengeo_dinov2_b": tokengeo_d2b,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(args.out_json)
    print(f"[OK] Saved SUES-200 AnyLoc & DINOv2 batch report -> {args.out_json} ({payload['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
