#!/usr/bin/env python3
"""Generate and verify contamination-free dataset manifests for U1652 and SUES-200."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tokengeo.datasets.manifests import build_sues200_manifests, build_u1652_manifests


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Root containing University-Release and SUES-200")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to store frozen CSV manifests")
    parser.add_argument("--num-frames", type=int, default=14)
    parser.add_argument("--reference-mode", choices=("first", "center"), default="first")
    args = parser.parse_args()

    summary = {}
    u1652_dir = args.data_root / "University-Release"
    if u1652_dir.is_dir():
        u_paths = build_u1652_manifests(
            u1652_dir, args.out_dir / "u1652", num_frames=args.num_frames, reference_mode=args.reference_mode
        )
        summary["u1652"] = {k: str(v) for k, v in u_paths.items()}
        print(f"[OK] Built U1652 manifests ({len(u_paths)} files) under {args.out_dir / 'u1652'}")

    sues_dir = args.data_root / "SUES-200"
    if sues_dir.is_dir():
        s_paths = build_sues200_manifests(
            sues_dir, args.out_dir / "sues200", num_frames=args.num_frames, reference_mode=args.reference_mode
        )
        summary["sues200"] = {k: str(v) for k, v in s_paths.items()}
        print(f"[OK] Built SUES-200 manifests ({len(s_paths)} files) under {args.out_dir / 'sues200'}")

    (args.out_dir / "manifest_index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
