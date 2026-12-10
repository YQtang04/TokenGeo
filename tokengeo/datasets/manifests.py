"""Strict, contamination-free dataset manifest builders for U1652, SUES-200, and UAV-VisLoc.

Guarantees:
- Explicit image extension allowlist (.jpg, .jpeg, .png, .tif, .tiff, .bmp, .webp).
- Explicit rejection of hidden files/directories (e.g. `.ipynb_checkpoints`, `.DS_Store`, `__MACOSX`).
- Hard assertions on expected query/gallery location counts to permanently prevent denominator bugs
  (such as the historical SUES-200 77/81 and 78/82 `.ipynb_checkpoints` contamination).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from tokengeo.geometry.bev_builder import select_uniform_frames


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

# Official SUES-200 80 test location IDs (exact match to Zhu et al., TCSVT 2023 & paper Table 2)
SUES200_OFFICIAL_TEST_IDS: Tuple[int, ...] = (
    8, 12, 14, 17, 18, 19, 22, 23, 35, 38,
    40, 41, 42, 46, 47, 48, 49, 50, 52, 53,
    54, 59, 61, 62, 63, 65, 68, 71, 72, 75,
    78, 79, 83, 92, 93, 95, 98, 99, 107, 108,
    109, 110, 111, 112, 114, 115, 117, 121, 122, 124,
    128, 130, 131, 133, 135, 136, 138, 140, 143, 144,
    150, 153, 154, 161, 162, 164, 165, 170, 172, 173,
    175, 176, 177, 178, 181, 188, 189, 190, 194, 195,
)


def is_clean_dir(path: Path) -> bool:
    return path.is_dir() and not path.name.startswith(".") and path.name != "__MACOSX"


def list_clean_subdirs(root: Path) -> List[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")
    return sorted([p for p in root.iterdir() if is_clean_dir(p)], key=lambda p: p.name)


def natural_sort_key(path: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def list_clean_images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Image directory not found: {folder}")
    imgs = [
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS
    ]
    return sorted(imgs, key=natural_sort_key)


def save_manifest_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty manifest: {path}")
    fields = list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def load_manifest_csv(path: Path) -> List[Dict]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_u1652_manifests(
    u1652_root: Path,
    out_dir: Path,
    num_frames: int = 14,
    reference_mode: str = "center",
) -> Dict[str, Path]:
    """Build strict, audited manifests for University-1652 D2S and S2D (plus full RAW-all)."""
    test_root = u1652_root / "test"
    q_drone_dirs = list_clean_subdirs(test_root / "query_drone")
    g_sat_dirs = list_clean_subdirs(test_root / "gallery_satellite")
    q_sat_dirs = list_clean_subdirs(test_root / "query_satellite")
    g_drone_dirs = list_clean_subdirs(test_root / "gallery_drone")

    assert len(q_drone_dirs) == 701, f"Expected 701 query_drone places, got {len(q_drone_dirs)}"
    assert len(g_sat_dirs) == 951, f"Expected 951 gallery_satellite places, got {len(g_sat_dirs)}"
    assert len(q_sat_dirs) == 701, f"Expected 701 query_satellite places, got {len(q_sat_dirs)}"
    assert len(g_drone_dirs) == 951, f"Expected 951 gallery_drone places, got {len(g_drone_dirs)}"

    def make_drone_seq_rows(dirs: List[Path], split_tag: str, k_frames: int) -> List[Dict]:
        rows = []
        for d in dirs:
            all_imgs = list_clean_images(d)
            sel_paths, sel_idx = select_uniform_frames(all_imgs, k_frames, reference_mode=reference_mode)
            if len(sel_paths) != k_frames:
                raise RuntimeError(f"Place {d.name} has {len(all_imgs)} images, failed selecting {k_frames}")
            rows.append({
                "item_id": f"{split_tag}_{d.name}",
                "location_id": d.name,
                "split": split_tag,
                "num_frames": k_frames,
                "total_frames": len(all_imgs),
                "selected_indices": json.dumps(sel_idx),
                "image_paths": json.dumps(sel_paths),
            })
        return rows

    def make_sat_rows(dirs: List[Path], split_tag: str) -> List[Dict]:
        rows = []
        for d in dirs:
            imgs = list_clean_images(d)
            if len(imgs) != 1:
                raise RuntimeError(f"Expected 1 satellite image in {d}, found {len(imgs)}")
            rows.append({
                "item_id": f"{split_tag}_{d.name}",
                "location_id": d.name,
                "split": split_tag,
                "num_frames": 1,
                "total_frames": 1,
                "selected_indices": "[0]",
                "image_paths": json.dumps([str(imgs[0])]),
            })
        return rows

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    for k in (1, num_frames):
        p_qd = out_dir / f"u1652_query_drone_{k}f.csv"
        p_gd = out_dir / f"u1652_gallery_drone_{k}f.csv"
        save_manifest_csv(p_qd, make_drone_seq_rows(q_drone_dirs, "query_drone", k))
        save_manifest_csv(p_gd, make_drone_seq_rows(g_drone_dirs, "gallery_drone", k))
        paths[f"query_drone_{k}f"] = p_qd
        paths[f"gallery_drone_{k}f"] = p_gd

    p_gs = out_dir / "u1652_gallery_satellite.csv"
    p_qs = out_dir / "u1652_query_satellite.csv"
    save_manifest_csv(p_gs, make_sat_rows(g_sat_dirs, "gallery_satellite"))
    save_manifest_csv(p_qs, make_sat_rows(q_sat_dirs, "query_satellite"))
    paths["gallery_satellite"] = p_gs
    paths["query_satellite"] = p_qs

    # Full RAW single-frame manifest (all 37,855 query_drone images)
    raw_all_rows = []
    for d in q_drone_dirs:
        for img in list_clean_images(d):
            raw_all_rows.append({
                "item_id": f"{d.name}_{img.stem}",
                "location_id": d.name,
                "split": "query_drone_raw_all",
                "num_frames": 1,
                "total_frames": 1,
                "selected_indices": "[0]",
                "image_paths": json.dumps([str(img)]),
            })
    assert len(raw_all_rows) == 37855, f"Expected 37855 U1652 raw query images, got {len(raw_all_rows)}"
    p_raw_all = out_dir / "u1652_query_drone_raw_all.csv"
    save_manifest_csv(p_raw_all, raw_all_rows)
    paths["query_drone_raw_all"] = p_raw_all

    # Unlabeled train satellite images for AnyLoc VLAD codebook
    train_sat_dir = u1652_root / "train" / "satellite"
    if train_sat_dir.is_dir():
        train_sat_rows = make_sat_rows(list_clean_subdirs(train_sat_dir), "train_satellite")
        p_ts = out_dir / "u1652_train_satellite.csv"
        save_manifest_csv(p_ts, train_sat_rows)
        paths["train_satellite"] = p_ts

    return paths


def build_sues200_manifests(
    sues_root: Path,
    out_dir: Path,
    altitudes: Sequence[int] = (150, 200, 250, 300),
    num_frames: int = 14,
    reference_mode: str = "center",
) -> Dict[str, Path]:
    """Build strict, zero-contamination manifests for SUES-200 across all 4 altitudes.

    Official protocol:
      - 80 test locations (`SUES200_OFFICIAL_TEST_IDS`)
      - Drone->Satellite: 80 test drone queries vs 200 satellite gallery (120 train distractors + 80 test)
      - Satellite->Drone: 80 test satellite queries vs 80 test drone gallery
    """
    # Auto-detect SUES-200-512x512 subdirectory if present
    base = sues_root / "SUES-200-512x512" if (sues_root / "SUES-200-512x512").is_dir() else sues_root
    drone_root = base / "drone_view_512"
    sat_root = base / "satellite-view"
    if not drone_root.is_dir() or not sat_root.is_dir():
        raise FileNotFoundError(f"Expected drone_view_512 and satellite-view under {base}")

    all_sat_dirs = list_clean_subdirs(sat_root)
    assert len(all_sat_dirs) == 200, f"Expected 200 SUES-200 satellite locations, got {len(all_sat_dirs)}"

    test_id_strs = {f"{i:04d}" for i in SUES200_OFFICIAL_TEST_IDS}
    assert len(test_id_strs) == 80

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    sat_all_rows, sat_test_rows, sat_train_rows = [], [], []
    for d in all_sat_dirs:
        imgs = list_clean_images(d)
        if len(imgs) != 1:
            raise RuntimeError(f"Expected 1 satellite image in {d}, got {len(imgs)}")
        row = {
            "item_id": f"sat_{d.name}",
            "location_id": d.name,
            "split": "test" if d.name in test_id_strs else "train",
            "num_frames": 1,
            "total_frames": 1,
            "selected_indices": "[0]",
            "image_paths": json.dumps([str(imgs[0])]),
        }
        sat_all_rows.append(row)
        if d.name in test_id_strs:
            sat_test_rows.append(row)
        else:
            sat_train_rows.append(row)

    assert len(sat_all_rows) == 200
    assert len(sat_test_rows) == 80
    assert len(sat_train_rows) == 120

    p_sat_all = out_dir / "sues200_gallery_satellite_200.csv"
    p_sat_test = out_dir / "sues200_query_satellite_80.csv"
    p_sat_train = out_dir / "sues200_train_satellite_120.csv"
    save_manifest_csv(p_sat_all, sat_all_rows)
    save_manifest_csv(p_sat_test, sat_test_rows)
    save_manifest_csv(p_sat_train, sat_train_rows)
    paths["gallery_satellite_200"] = p_sat_all
    paths["query_satellite_80"] = p_sat_test
    paths["train_satellite_120"] = p_sat_train

    for alt in altitudes:
        for k in (1, num_frames):
            rows = []
            for tid in sorted(test_id_strs):
                alt_dir = drone_root / tid / str(alt)
                imgs = list_clean_images(alt_dir)
                sel_paths, sel_idx = select_uniform_frames(imgs, k, reference_mode=reference_mode)
                if len(sel_paths) != k:
                    raise RuntimeError(f"SUES-200 {tid}/{alt}m has {len(imgs)} imgs < {k}")
                rows.append({
                    "item_id": f"drone_{alt}m_{tid}",
                    "location_id": tid,
                    "split": f"test_{alt}m",
                    "num_frames": k,
                    "total_frames": len(imgs),
                    "selected_indices": json.dumps(sel_idx),
                    "image_paths": json.dumps(sel_paths),
                })
            assert len(rows) == 80, f"Expected 80 test rows for SUES-200 {alt}m, got {len(rows)}"
            p = out_dir / f"sues200_drone_{alt}m_{k}f.csv"
            save_manifest_csv(p, rows)
            paths[f"drone_{alt}m_{k}f"] = p

    return paths
