#!/usr/bin/env python3
"""Precise per-stage runtime benchmark on GPU (warm-up + repeated mean±std breakdown).

Measures:
  1. Stage 1 (BEV): VGGT forward + point-cloud leveling/rasterization/Gaussian fill (1-frame & 14-frame)
  2. Stage 2 (DINOv3): Preprocess + DINOv3 ViT-B/16 forward + DTF computation
  3. Stage 3 (Matching): Dense affinity + RCV + bilateral NDC + Top-K against cached 951 gallery + ranking
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.datasets.manifests import load_manifest_csv
from tokengeo.features.extractor import FrozenDINOBackbone
from tokengeo.features.preprocessing import preprocess_image_to_tensor, read_rgb_image
from tokengeo.geometry.bev_builder import VGGTBEVGenerator
from tokengeo.matching.core import compute_dtf, factorial_scores_from_affinity


def stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean_ms": float(arr.mean()), "std_ms": float(arr.std(ddof=1) if len(arr) > 1 else 0.0), "n": int(len(arr))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--u1652-1f-manifest", type=Path, required=True)
    parser.add_argument("--u1652-14f-manifest", type=Path, required=True)
    parser.add_argument("--vggt-ckpt", type=Path, required=True)
    parser.add_argument("--dinov3-weights", type=Path, required=True)
    parser.add_argument("--gallery-size", type=int, default=951)
    parser.add_argument("--num-scenes", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--match-repeats", type=int, default=10)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    report = {
        "hardware": {"gpu": gpu_name, "torch": torch.__version__, "cuda": torch.version.cuda},
        "gallery_size": args.gallery_size,
    }

    # 1. BEV Stage benchmark (1-frame and 14-frame)
    gen = VGGTBEVGenerator(args.vggt_ckpt, device="cuda")
    for tag, mpath in [("bev_1f", args.u1652_1f_manifest), ("bev_14f", args.u1652_14f_manifest)]:
        rows = load_manifest_csv(mpath)[: args.num_scenes]
        fwd_list, ren_list, tot_list = [], [], []
        # Warm-up
        _ = gen.generate_from_paths(json.loads(rows[0]["image_paths"]))
        for r in rows:
            paths = json.loads(r["image_paths"])
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                res = gen.generate_from_paths(paths)
                tot_ms = (time.perf_counter() - t0) * 1000.0
                fwd_list.append(res.forward_ms)
                ren_list.append(res.render_ms)
                tot_list.append(tot_ms)
        report[tag] = {
            "vggt_forward": stats(fwd_list),
            "bev_render_post": stats(ren_list),
            "bev_total": stats(tot_list),
        }
    del gen
    torch.cuda.empty_cache()

    # 2. DINOv3 + DTF + Dense 951-gallery matching benchmark
    backbone = FrozenDINOBackbone("dinov3_vitb16", args.dinov3_weights, device="cuda")
    sample_path = json.loads(load_manifest_csv(args.u1652_1f_manifest)[0]["image_paths"])[0]
    gallery_dtf = torch.randn((args.gallery_size, 1024, 1536), device=device, dtype=torch.float16)
    gallery_dtf = gallery_dtf / gallery_dtf.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    # Warm-up
    for _ in range(3):
        t = preprocess_image_to_tensor(read_rgb_image(sample_path), img_size=512).unsqueeze(0)
        f = backbone.forward_features(t)
        q_dtf = f["dtf"].to(torch.float16)
        aff = torch.matmul(q_dtf.expand(128, -1, -1), gallery_dtf[:128].transpose(1, 2)).float()
        _ = factorial_scores_from_affinity(aff)
    torch.cuda.synchronize()

    prep_ms, dino_ms, dtf_ms, match_ms, rank_ms, ret_tot_ms = [], [], [], [], [], []
    for _ in range(args.match_repeats):
        t_start = time.perf_counter()
        rgb = read_rgb_image(sample_path)
        t_in = preprocess_image_to_tensor(rgb, img_size=512, crop_black=True).unsqueeze(0).to(device)
        t1 = time.perf_counter()

        torch.cuda.synchronize()
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
            raw_tok = backbone.model.forward_features(t_in)["x_norm_patchtokens"].float()
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        with torch.no_grad():
            q_dtf = compute_dtf(raw_tok).to(torch.float16)
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        scores = torch.empty((args.gallery_size,), device=device, dtype=torch.float32)
        with torch.no_grad():
            for g0 in range(0, args.gallery_size, 128):
                g1 = min(args.gallery_size, g0 + 128)
                aff = torch.matmul(q_dtf.expand(g1 - g0, -1, -1), gallery_dtf[g0:g1].transpose(1, 2)).float()
                sc, _ = factorial_scores_from_affinity(aff, rho=0.8, sigma_ndc=1.0)
                scores[g0:g1] = sc["full"]
        torch.cuda.synchronize()
        t4 = time.perf_counter()

        _ = torch.argsort(scores, descending=True).cpu()
        t5 = time.perf_counter()

        prep_ms.append((t1 - t_start) * 1000.0)
        dino_ms.append((t2 - t1) * 1000.0)
        dtf_ms.append((t3 - t2) * 1000.0)
        match_ms.append((t4 - t3) * 1000.0)
        rank_ms.append((t5 - t4) * 1000.0)
        ret_tot_ms.append((t5 - t_start) * 1000.0)

    report["retrieval_cached_gallery"] = {
        "preprocess": stats(prep_ms),
        "dinov3_forward": stats(dino_ms),
        "dtf": stats(dtf_ms),
        "gallery_match": stats(match_ms),
        "ranking": stats(rank_ms),
        "retrieval_total": stats(ret_tot_ms),
    }
    report["end_to_end_sum_sec"] = {
        "single_frame": round((report["bev_1f"]["bev_total"]["mean_ms"] + report["retrieval_cached_gallery"]["retrieval_total"]["mean_ms"]) / 1000.0, 3),
        "multi_frame_14f": round((report["bev_14f"]["bev_total"]["mean_ms"] + report["retrieval_cached_gallery"]["retrieval_total"]["mean_ms"]) / 1000.0, 3),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
