#!/usr/bin/env python3
"""Controlled pretrained dense matcher benchmark: Official RoMa & Official MASt3R.

Evaluates frozen pretrained dense matchers on the exact canonical TokenGeo BEV/satellite
inputs using a shared neutral external shortlist (e.g. DINOv3-B `raw_dense`, which uses NO
DTF/RCV/NDC).

Features:
- Exact same BEV preprocessing (crop_black + fov_crop) and RGB canvas (512x512).
- Pair-level atomic checkpointing so Top-10 runs extend seamlessly to Top-50 without
  recomputing already-scored pairs.
- Reports both Top-10 and Top-K reranked R@1 / AP, shortlist recall ceiling, conditional R@1
  (over shortlist-reachable queries), paired 10,000x Bootstrap 95% CI, same-shortlist
  TokenGeo control, and CUDA-synchronized per-pair / per-query latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.datasets.manifests import load_manifest_csv
from tokengeo.eval.metrics import compute_retrieval_metrics, paired_bootstrap_ci, sha256_array
from tokengeo.features.preprocessing import center_fov_crop, crop_black_border, read_rgb_image


def load_rgb_canvas(path: str, crop_black: bool, fov_crop: float, canvas: int = 512) -> Image.Image:
    rgb = read_rgb_image(path)
    if crop_black:
        rgb = crop_black_border(rgb, gray_threshold=10)
    if fov_crop < 0.9999:
        rgb = center_fov_crop(rgb, fov_crop)
    rgb = cv2.resize(rgb, (canvas, canvas), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(rgb)


def build_shortlist(coarse_scores: np.ndarray, top_k: int) -> np.ndarray:
    """Stable descending Top-K gallery indices per query (gallery order breaks ties)."""
    n_q, n_g = coarse_scores.shape
    k = min(top_k, n_g)
    out = np.empty((n_q, k), dtype=np.int32)
    for qi in range(n_q):
        order = np.argsort(-coarse_scores[qi], kind="mergesort")
        out[qi] = order[:k]
    return out


# ---------------- RoMa scoring (fixed 32x32 symmetric grid + MAGSAC) ----------------

def load_roma_model(roma_repo: Path, roma_weights: Path, dinov2_weights: Path, device: torch.device, coarse_res: int, upsample_res: int):
    sys.path.insert(0, str(roma_repo.resolve()))
    import romatch
    weights = torch.load(roma_weights, map_location="cpu")
    dino = torch.load(dinov2_weights, map_location="cpu")
    model = romatch.roma_outdoor(
        device=device,
        weights=weights,
        dinov2_weights=dino,
        coarse_res=coarse_res,
        upsample_res=(upsample_res, upsample_res),
        amp_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )
    model.requires_grad_(False).eval()
    model.encoder.dinov2_vitl14[0].requires_grad_(False).eval().to(device)
    return model


@torch.no_grad()
def score_pair_roma(model, im_q: Image.Image, im_g: Image.Image, side: int = 32, threshold: float = 0.1, canvas: int = 512) -> Tuple[float, float, int]:
    warp, cert = model.match(im_q, im_g)
    warp_np = warp.detach().float().cpu().numpy()
    cert_np = cert.detach().float().cpu().numpy()
    h, double_w = cert_np.shape
    w = double_w // 2
    yy = np.floor((np.arange(side) + 0.5) * h / side).astype(int)
    xx = np.floor((np.arange(side) + 0.5) * w / side).astype(int)
    y, x = np.meshgrid(yy, xx, indexing="ij")
    indices = np.concatenate([(y * double_w + x).ravel(), (y * double_w + x + w).ravel()])
    matches = warp_np.reshape(-1, 4)[indices].astype(np.float32)
    conf = cert_np.ravel()[indices].astype(np.float32)
    valid = np.isfinite(matches).all(1) & np.isfinite(conf) & (np.abs(matches) <= 1.0).all(1) & (conf >= threshold) & (conf > 0.0)
    conf_mean = float(np.where(valid, conf, 0.0).sum(dtype=np.float64) / len(indices))

    inliers = 0
    if int(valid.sum()) >= 4:
        px = (matches[valid] + 1.0) * (canvas / 2.0)
        cv2.setRNGSeed(0)
        H, mask = cv2.findHomography(
            px[:, :2], px[:, 2:], method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=3.0, maxIters=10000, confidence=0.999,
        )
        if H is not None and mask is not None and np.isfinite(H).all():
            inliers = int(mask.ravel().astype(bool).sum())
    return conf_mean, float(inliers) / float(len(indices)), inliers


# ---------------- MASt3R scoring (official reciprocal NN + MAGSAC) ----------------

def load_mast3r_model(mast3r_repo: Path, mast3r_weights: Path, device: torch.device):
    repo = mast3r_repo.resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "dust3r"))
    from mast3r.model import AsymmetricMASt3R

    cfg_path = repo / "hf_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sf_alt = mast3r_weights.parent / "model.safetensors"
    if mast3r_weights.suffix == ".safetensors" or sf_alt.is_file():
        from safetensors.torch import load_file
        src_p = mast3r_weights if mast3r_weights.suffix == ".safetensors" else sf_alt
        state = dict(load_file(str(src_p), device="cpu"))
        # Safetensors deduplicates tied ModuleList aliases layer_rn.{0..3} -> layer{1..4}_rn
        for head in ("downstream_head1", "downstream_head2"):
            for idx in range(4):
                alias = f"{head}.dpt.scratch.layer_rn.{idx}.weight"
                src = f"{head}.dpt.scratch.layer{idx + 1}_rn.weight"
                if alias not in state and src in state:
                    state[alias] = state[src]
    else:
        ckpt = torch.load(mast3r_weights, map_location="cpu")
        state = ckpt["model"] if "model" in ckpt else ckpt
    # Build official architecture from hf_config.json
    init_kwargs = {}
    for k, v in cfg.items():
        if k in ("architectures", "model_type", "transformers_version"):
            continue
        init_kwargs[k] = tuple(v) if isinstance(v, list) else v
    model = AsymmetricMASt3R(**init_kwargs)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval().to(device)
    return model


@torch.no_grad()
def score_pair_mast3r(model, im_q: Image.Image, im_g: Image.Image, device: torch.device, canvas: int = 512) -> Tuple[float, float, int]:
    from dust3r.inference import inference
    from dust3r.utils.image import ImgNorm, _resize_pil_image
    from mast3r.fast_nn import fast_reciprocal_NNs

    views = []
    for idx, im in enumerate((im_q, im_g)):
        im_r = _resize_pil_image(im, 512)
        w, h = im_r.size
        cx, cy = w // 2, h // 2
        hw = ((2 * cx) // 16) * 16 // 2
        hh = ((2 * cy) // 16) * 16 // 2
        im_r = im_r.crop((cx - hw, cy - hh, cx + hw, cy + hh))
        views.append({
            "img": ImgNorm(im_r)[None],
            "true_shape": np.int32([im_r.size[::-1]]),
            "idx": idx,
            "instance": str(idx),
        })

    out = inference([tuple(views)], model, device, batch_size=1, verbose=False)
    p0, p1 = out["pred1"], out["pred2"]
    d0, d1 = p0["desc"].squeeze(0).detach(), p1["desc"].squeeze(0).detach()
    xy0, xy1 = fast_reciprocal_NNs(d0, d1, subsample_or_initxy1=8, device=device, dist="dot", block_size=8192)
    xy0, xy1 = np.asarray(xy0), np.asarray(xy1)
    if len(xy0) == 0:
        return 0.0, 0.0, 0

    c0 = p0["desc_conf"][0].detach().cpu().numpy()
    c1 = p1["desc_conf"][0].detach().cpu().numpy()
    conf = np.minimum(c0[xy0[:, 1], xy0[:, 0]], c1[xy1[:, 1], xy1[:, 0]])
    valid = (xy0 >= 3).all(1) & (xy0 < 509).all(1) & (xy1 >= 3).all(1) & (xy1 < 509).all(1)
    conf_sum = float(np.where(valid, conf, 0.0).sum(dtype=np.float64))

    inliers = 0
    if int(valid.sum()) >= 4:
        px0 = (xy0[valid] + 0.5) * (canvas / 512.0)
        px1 = (xy1[valid] + 0.5) * (canvas / 512.0)
        cv2.setRNGSeed(0)
        H, mask = cv2.findHomography(
            px0, px1, method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=3.0, maxIters=10000, confidence=0.999,
        )
        if H is not None and mask is not None and np.isfinite(H).all():
            inliers = int(mask.ravel().astype(bool).sum())
    return conf_sum, float(inliers) / 4096.0, inliers


# ---------------- Evaluation helper ----------------

def evaluate_rerank(
    shortlist: np.ndarray,
    pair_scores: np.ndarray,
    q_labels: List[str],
    g_labels: List[str],
    k_eval: int,
) -> Dict:
    n_q = len(q_labels)
    n_g = len(g_labels)
    k = min(k_eval, shortlist.shape[1])
    full_mat = np.full((n_q, n_g), -1e9, dtype=np.float32)
    reachable = 0
    cond_hits = 0
    for qi in range(n_q):
        cands = shortlist[qi, :k]
        sc = pair_scores[qi, :k]
        full_mat[qi, cands] = sc
        gt_in = any(g_labels[int(gi)] == q_labels[qi] for gi in cands)
        if gt_in:
            reachable += 1
            best_c = int(cands[int(np.argmax(sc))])
            if g_labels[best_c] == q_labels[qi]:
                cond_hits += 1
    m, per_q = compute_retrieval_metrics(full_mat, q_labels, g_labels)
    m["shortlist_k"] = k
    m["shortlist_recall_ceiling"] = round(100.0 * reachable / n_q, 2)
    m["shortlist_reachable_queries"] = reachable
    m["conditional_R@1"] = round(100.0 * cond_hits / max(reachable, 1), 2)
    m["R@1_ci95"] = paired_bootstrap_ci([r["r1"] for r in per_q], n_resamples=10000)
    return m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matcher", choices=("roma", "mast3r"), required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    parser.add_argument("--shortlist-scores", type=Path, required=True, help="Neutral coarse score matrix .npy (e.g. scores_raw_dense.npy)")
    parser.add_argument("--tokengeo-scores", type=Path, default=None, help="Optional TokenGeo scores_dtf_full.npy for exact same-shortlist control")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--eval-ks", default="10", help="Comma-separated K values <= top-k to report")
    parser.add_argument("--query-crop-black", action="store_true")
    parser.add_argument("--query-fov-crop", type=float, default=1.0)
    parser.add_argument("--gallery-crop-black", action="store_true")
    parser.add_argument("--gallery-fov-crop", type=float, default=1.0)
    parser.add_argument("--canvas", type=int, default=512)
    parser.add_argument("--roma-repo", type=Path, default=REPO_ROOT / "third_party/roma")
    parser.add_argument("--roma-weights", type=Path, default=None)
    parser.add_argument("--dinov2-vitl-weights", type=Path, default=None)
    parser.add_argument("--roma-coarse-res", type=int, default=560)
    parser.add_argument("--roma-upsample-res", type=int, default=864)
    parser.add_argument("--mast3r-repo", type=Path, default=REPO_ROOT / "third_party/mast3r")
    parser.add_argument("--mast3r-weights", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-queries", type=int, default=0, help="If >0, smoke test on first N queries only")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    q_rows = load_manifest_csv(args.queries)
    g_rows = load_manifest_csv(args.gallery)
    q_paths = [json.loads(r["image_paths"])[0] for r in q_rows]
    q_labels = [r["location_id"] for r in q_rows]
    g_paths = [json.loads(r["image_paths"])[0] for r in g_rows]
    g_labels = [r["location_id"] for r in g_rows]

    coarse = np.load(args.shortlist_scores)
    if coarse.shape != (len(q_rows), len(g_rows)):
        raise ValueError(f"Shortlist shape {coarse.shape} != ({len(q_rows)}, {len(g_rows)})")

    if args.max_queries > 0:
        q_paths = q_paths[: args.max_queries]
        q_labels = q_labels[: args.max_queries]
        coarse = coarse[: args.max_queries]

    shortlist = build_shortlist(coarse, args.top_k)
    n_q, k = shortlist.shape

    # Pair-level resumable cache keyed by (qi, gi)
    cache_path = args.out_dir / f"pair_cache_{args.matcher}.npz"
    done_mask = np.zeros((n_q, k), dtype=bool)
    conf_mat = np.zeros((n_q, k), dtype=np.float32)
    hcov_mat = np.zeros((n_q, k), dtype=np.float32)
    inl_mat = np.zeros((n_q, k), dtype=np.int32)
    lat_ms_list: List[float] = []

    if cache_path.is_file():
        old = np.load(cache_path)
        old_sl = old["shortlist"]
        old_done = old["done"]
        old_conf = old["conf"]
        old_hcov = old["hcov"]
        old_inl = old["inliers"]
        for qi in range(min(n_q, old_sl.shape[0])):
            lookup = {int(old_sl[qi, j]): j for j in range(old_sl.shape[1]) if old_done[qi, j]}
            for j in range(k):
                gi = int(shortlist[qi, j])
                if gi in lookup:
                    oj = lookup[gi]
                    done_mask[qi, j] = True
                    conf_mat[qi, j] = old_conf[qi, oj]
                    hcov_mat[qi, j] = old_hcov[qi, oj]
                    inl_mat[qi, j] = old_inl[qi, oj]
        print(f"[Resume] Restored {int(done_mask.sum())}/{n_q * k} cached pairs from {cache_path}")

    # Load model only if work remains
    remaining = int((~done_mask).sum())
    t_wall0 = time.perf_counter()
    if remaining > 0:
        if args.matcher == "roma":
            model = load_roma_model(
                args.roma_repo, args.roma_weights, args.dinov2_vitl_weights,
                device, args.roma_coarse_res, args.roma_upsample_res,
            )
        else:
            model = load_mast3r_model(args.mast3r_repo, args.mast3r_weights, device)

        # Preload gallery PIL images lazily in memory (~750MB max for 951x512x512 RGB)
        g_cache: Dict[int, Image.Image] = {}
        pbar = tqdm(total=remaining, desc=f"{args.matcher.upper()} Top-{k}", unit="pair")
        since_save = 0
        for qi in range(n_q):
            if done_mask[qi].all():
                continue
            im_q = load_rgb_canvas(q_paths[qi], args.query_crop_black, args.query_fov_crop, args.canvas)
            for j in range(k):
                if done_mask[qi, j]:
                    continue
                gi = int(shortlist[qi, j])
                if gi not in g_cache:
                    g_cache[gi] = load_rgb_canvas(g_paths[gi], args.gallery_crop_black, args.gallery_fov_crop, args.canvas)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                if args.matcher == "roma":
                    c_sc, h_cov, n_inl = score_pair_roma(model, im_q, g_cache[gi], canvas=args.canvas)
                else:
                    c_sc, h_cov, n_inl = score_pair_mast3r(model, im_q, g_cache[gi], device=device, canvas=args.canvas)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                lat_ms_list.append((time.perf_counter() - t0) * 1000.0)
                conf_mat[qi, j] = c_sc
                hcov_mat[qi, j] = h_cov
                inl_mat[qi, j] = n_inl
                done_mask[qi, j] = True
                since_save += 1
                pbar.update(1)
            if since_save >= 200:
                tmp = cache_path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, shortlist=shortlist, done=done_mask, conf=conf_mat, hcov=hcov_mat, inliers=inl_mat)
                tmp.replace(cache_path)
                since_save = 0
        pbar.close()
        tmp = cache_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, shortlist=shortlist, done=done_mask, conf=conf_mat, hcov=hcov_mat, inliers=inl_mat)
        tmp.replace(cache_path)

    eval_ks = [int(x) for x in args.eval_ks.split(",") if x.strip() and int(x) <= k]
    if k not in eval_ks:
        eval_ks.append(k)

    tg_scores = np.load(args.tokengeo_scores)[:n_q] if (args.tokengeo_scores and args.tokengeo_scores.is_file()) else None
    results = {}
    for ek in sorted(set(eval_ks)):
        coarse_sub = np.take_along_axis(coarse, shortlist[:, :ek], axis=1)
        block = {
            "coarse_shortlist_baseline": evaluate_rerank(shortlist, coarse_sub, q_labels, g_labels, ek),
            f"{args.matcher}_confidence": evaluate_rerank(shortlist, conf_mat, q_labels, g_labels, ek),
            f"{args.matcher}_homography_inliers": evaluate_rerank(shortlist, inl_mat.astype(np.float32), q_labels, g_labels, ek),
        }
        if tg_scores is not None:
            tg_sub = np.take_along_axis(tg_scores, shortlist[:, :ek], axis=1)
            block["tokengeo_same_shortlist"] = evaluate_rerank(shortlist, tg_sub, q_labels, g_labels, ek)
        results[f"top{ek}"] = block

    mean_ms = float(np.mean(lat_ms_list)) if lat_ms_list else 0.0
    med_ms = float(np.median(lat_ms_list)) if lat_ms_list else 0.0
    payload = {
        "matcher": args.matcher,
        "num_queries": n_q,
        "num_gallery": len(g_rows),
        "top_k": k,
        "shortlist_source": str(args.shortlist_scores),
        "shortlist_sha256": sha256_array(shortlist),
        "query_crop_black": args.query_crop_black,
        "query_fov_crop": args.query_fov_crop,
        "timing": {
            "measured_pairs": len(lat_ms_list),
            "mean_pair_ms": round(mean_ms, 2),
            "median_pair_ms": round(med_ms, 2),
            "per_query_top10_s": round(mean_ms * 10 / 1000.0, 3),
            "per_query_top50_s": round(mean_ms * 50 / 1000.0, 3),
            "extrapolated_full_gallery_query_s": round(mean_ms * len(g_rows) / 1000.0, 2),
            "wall_sec": round(time.perf_counter() - t_wall0, 2),
        },
        "results": results,
    }
    out_json = args.out_dir / f"summary_{args.matcher}_top{k}.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== {args.matcher.upper()} Top-{k} Complete -> {out_json} ===")
    for tk, blk in results.items():
        print(f"  [{tk}] mean_pair={mean_ms:.1f}ms | extrap_full={payload['timing']['extrapolated_full_gallery_query_s']:.1f}s/query")
        for name, m in blk.items():
            print(f"    {name:30s} | R@1={m['R@1']:6.2f}% | AP={m['AP']:6.2f}% | ceil={m['shortlist_recall_ceiling']:6.2f}% | condR@1={m['conditional_R@1']:6.2f}%")


if __name__ == "__main__":
    main()
