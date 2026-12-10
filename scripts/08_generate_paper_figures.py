#!/usr/bin/env python3
"""Generate publication-ready Figure 3 (correspondence ablation) & Figure 4 (Top-5 bidirectional retrieval)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.datasets.manifests import load_manifest_csv
from tokengeo.features.extractor import FrozenDINOBackbone
from tokengeo.features.preprocessing import preprocess_image_to_tensor, read_rgb_image, crop_black_border, center_fov_crop, rotate_rgb
from tokengeo.matching.core import score_queries_against_gallery
from tokengeo.viz.figures import draw_correspondence_progression, draw_top5_retrieval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, required=True)
    parser.add_argument("--dinov3-weights", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    backbone = FrozenDINOBackbone("dinov3_vitb16", args.dinov3_weights, device=args.device)

    # --- Figure 3: Qualitative correspondence progression (U1652 & SUES-200 150m) ---
    fig3_specs = [
        (
            "fig3_u1652_correspondence.pdf",
            args.outputs_root / "bevs/u1652_query_drone_14f/bev_manifest.csv",
            args.outputs_root / "manifests/u1652/u1652_gallery_satellite.csv",
            0.55,
            "University-1652 Correspondence Ablation",
        ),
        (
            "fig3_sues200_correspondence.pdf",
            args.outputs_root / "bevs/sues200_150m_14f/bev_manifest.csv",
            args.outputs_root / "manifests/sues200/sues200_gallery_satellite_200.csv",
            1.00,
            "SUES-200 (150m) Correspondence Ablation",
        ),
    ]
    for fname, qm, gm, fov, title in fig3_specs:
        q_rows = load_manifest_csv(qm)
        g_rows = load_manifest_csv(gm)
        g_by_loc = {r["location_id"]: json.loads(r["image_paths"])[0] for r in g_rows}
        # Pick the first clean query whose GT exists; align C4 yaw for SUES-200
        qr = q_rows[0]
        q_rgb_raw = read_rgb_image(json.loads(qr["image_paths"])[0])
        q_rgb = center_fov_crop(crop_black_border(q_rgb_raw, 10), fov)
        g_rgb = read_rgb_image(g_by_loc[qr["location_id"]])

        tg = preprocess_image_to_tensor(g_rgb, img_size=512).unsqueeze(0)
        fg = backbone.forward_features(tg)
        cand_angles = [0.0, 90.0, 180.0, 270.0] if "sues" in fname else [0.0]
        best_ang, best_score, best_fq, best_q_rgb = 0.0, -1e9, None, q_rgb
        for ang in cand_angles:
            qr_rot = rotate_rgb(q_rgb, ang)
            tq = preprocess_image_to_tensor(qr_rot, img_size=512).unsqueeze(0)
            fq = backbone.forward_features(tq)
            sc = float(score_queries_against_gallery(fq["dtf"], fg["dtf"], modes=("full",), device=torch.device(args.device))["full"][0, 0].item())
            if sc > best_score:
                best_score, best_ang, best_fq, best_q_rgb = sc, ang, fq, qr_rot
        fq, q_rgb = best_fq, best_q_rgb
        rot_note = f", rot={best_ang:.0f}deg" if best_ang > 0 else ""
        draw_correspondence_progression(
            q_rgb, g_rgb,
            fq["patch_norm"][0].cpu(), fg["patch_norm"][0].cpu(),
            fq["dtf"][0].cpu(), fg["dtf"][0].cpu(),
            out / fname, title=f"{title} (Place {qr['location_id']}{rot_note})",
        )
        draw_correspondence_progression(
            q_rgb, g_rgb,
            fq["patch_norm"][0].cpu(), fg["patch_norm"][0].cpu(),
            fq["dtf"][0].cpu(), fg["dtf"][0].cpu(),
            out / fname.replace(".pdf", ".png"), title=f"{title} (Place {qr['location_id']}{rot_note})",
        )
        print(f"[OK] Saved {out / fname}")

    # --- Figure 4: Top-5 bidirectional retrieval on U1652 (using saved canonical score matrices) ---
    fig4_specs = [
        (
            "fig4_u1652_d2s_top5",
            args.outputs_root / "bevs/u1652_query_drone_14f/bev_manifest.csv",
            args.outputs_root / "manifests/u1652/u1652_gallery_satellite.csv",
            args.outputs_root / "eval/u1652_d2s_14f_d3b_fov055/scores_dtf_full.npy",
            "BEV Query", "Satellite", 0.55, 1.00,
        ),
        (
            "fig4_u1652_s2d_top5",
            args.outputs_root / "manifests/u1652/u1652_query_satellite.csv",
            args.outputs_root / "bevs/u1652_gallery_drone_14f/bev_manifest.csv",
            args.outputs_root / "eval/u1652_s2d_14f_d3b_fov055/scores_dtf_full.npy",
            "Satellite Query", "BEV", 1.00, 0.55,
        ),
    ]
    for stem, qm, gm, score_p, q_lbl_txt, g_lbl_txt, q_fov, g_fov in fig4_specs:
        if not score_p.is_file():
            continue
        q_rows = load_manifest_csv(qm)
        g_rows = load_manifest_csv(gm)
        scores = np.load(score_p)
        # Pick 2 high-margin correct Top-1 queries
        margins = []
        for qi, qr in enumerate(q_rows):
            order = np.argsort(-scores[qi], kind="mergesort")
            if g_rows[order[0]]["location_id"] == qr["location_id"]:
                margins.append((float(scores[qi, order[0]] - scores[qi, order[1]]), qi, order[:5]))
        margins.sort(reverse=True)
        for rank_sample, (margin, qi, top5) in enumerate(margins[:2]):
            qr = q_rows[qi]
            q_img = read_rgb_image(json.loads(qr["image_paths"])[0])
            if q_fov < 1.0:
                q_img = center_fov_crop(crop_black_border(q_img, 10), q_fov)
            c_imgs, c_scores, c_gt = [], [], []
            for gi in top5:
                gr = g_rows[int(gi)]
                img = read_rgb_image(json.loads(gr["image_paths"])[0])
                if g_fov < 1.0:
                    img = center_fov_crop(crop_black_border(img, 10), g_fov)
                c_imgs.append(img)
                c_scores.append(float(scores[qi, int(gi)]))
                c_gt.append(gr["location_id"] == qr["location_id"])
            for ext in (".pdf", ".png"):
                draw_top5_retrieval(
                    q_img, c_imgs, c_scores, c_gt,
                    f"{q_lbl_txt} ({qr['location_id']})", g_lbl_txt,
                    out / f"{stem}_ex{rank_sample + 1}{ext}",
                )
        print(f"[OK] Saved {stem} examples -> {out}")

    (out / "figures_done.json").write_text(json.dumps({"status": "ok", "out_dir": str(out)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
