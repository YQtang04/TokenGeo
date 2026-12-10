#!/usr/bin/env python3
"""Generate canonical VGGT-1B weak RGB BEVs from a frozen sequence manifest.

Features:
- Multi-GPU / multi-node sharding via `--num-shards N --shard-id i`.
- Per-scene atomic writes (`bev.png`, `occupied.png`, `support.png`, `meta.json`) with automatic resume.
- Emits a clean BEV manifest CSV once all scenes in the input manifest exist on disk.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.datasets.manifests import load_manifest_csv, save_manifest_csv
from tokengeo.geometry.bev_builder import VGGTBEVGenerator


def write_png_atomic(path: Path, img) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    ok = cv2.imwrite(str(tmp), img)
    if not ok:
        raise RuntimeError(f"Failed writing image to {tmp}")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Input UAV sequence manifest CSV")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for BEV images and masks")
    parser.add_argument("--ckpt", type=Path, required=True, help="Official VGGT-1B model.pt checkpoint path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--keep-ratio", type=float, default=0.90)
    parser.add_argument("--target-size", type=int, default=1024)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--out-manifest", type=Path, default=None, help="Output BEV manifest CSV (written when complete)")
    args = parser.parse_args()

    rows = load_manifest_csv(args.manifest)
    if not (0 <= args.shard_id < args.num_shards):
        raise ValueError(f"Invalid shard {args.shard_id}/{args.num_shards}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bev_img_dir = args.out_dir / "images"
    occ_dir = args.out_dir / "occupied_masks"
    sup_dir = args.out_dir / "support_masks"
    meta_dir = args.out_dir / "meta"

    shard_indices = [i for i in range(len(rows)) if i % args.num_shards == args.shard_id]
    pending = []
    for idx in shard_indices:
        item_id = rows[idx]["item_id"]
        if not ((bev_img_dir / f"{item_id}.png").is_file() and (meta_dir / f"{item_id}.json").is_file()):
            pending.append(idx)

    print(
        f"[BEV] Manifest={args.manifest.name} total={len(rows)} "
        f"shard={args.shard_id}/{args.num_shards} shard_items={len(shard_indices)} pending={len(pending)}"
    )

    if pending:
        gen = VGGTBEVGenerator(
            ckpt_path=args.ckpt,
            device=args.device,
            keep_ratio=args.keep_ratio,
            target_size=args.target_size,
        )
        t_start = time.perf_counter()
        for idx in tqdm(pending, desc=f"BEV shard {args.shard_id}/{args.num_shards}"):
            row = rows[idx]
            item_id = row["item_id"]
            img_paths = json.loads(row["image_paths"])
            res = gen.generate_from_paths(img_paths)
            write_png_atomic(bev_img_dir / f"{item_id}.png", cv2.cvtColor(res.image_rgb, cv2.COLOR_RGB2BGR))
            write_png_atomic(occ_dir / f"{item_id}.png", res.occupied_mask)
            write_png_atomic(sup_dir / f"{item_id}.png", res.support_mask)
            meta = {
                "item_id": item_id,
                "location_id": row["location_id"],
                "num_frames": len(img_paths),
                "point_count": res.point_count,
                "aligned": res.aligned,
                "observed_coverage": round(res.observed_coverage, 6),
                "filled_coverage": round(res.filled_coverage, 6),
                "forward_ms": round(res.forward_ms, 3),
                "render_ms": round(res.render_ms, 3),
            }
            meta_tmp = meta_dir / f"{item_id}.tmp.json"
            meta_dir.mkdir(parents=True, exist_ok=True)
            meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            meta_tmp.replace(meta_dir / f"{item_id}.json")
        elapsed = time.perf_counter() - t_start
        print(f"[BEV] Shard {args.shard_id}/{args.num_shards} generated {len(pending)} scenes in {elapsed:.1f}s")

    # Assemble complete BEV manifest if all items exist
    complete_rows = []
    missing = 0
    for row in rows:
        item_id = row["item_id"]
        bev_p = bev_img_dir / f"{item_id}.png"
        occ_p = occ_dir / f"{item_id}.png"
        sup_p = sup_dir / f"{item_id}.png"
        if not bev_p.is_file():
            missing += 1
            continue
        complete_rows.append({
            "item_id": item_id,
            "location_id": row["location_id"],
            "split": row["split"] + "_bev",
            "num_frames": row["num_frames"],
            "image_paths": json.dumps([str(bev_p)]),
            "occupied_mask_path": str(occ_p) if occ_p.is_file() else "",
            "support_mask_path": str(sup_p) if sup_p.is_file() else "",
            "source_image_paths": row["image_paths"],
        })

    out_manifest = args.out_manifest or (args.out_dir / "bev_manifest.csv")
    if missing == 0:
        save_manifest_csv(out_manifest, complete_rows)
        print(f"[OK] Complete BEV manifest written: {out_manifest} ({len(complete_rows)} items)")
    else:
        print(f"[INFO] {missing}/{len(rows)} items still pending in other shards; skipping final manifest write.")


if __name__ == "__main__":
    main()
