# TokenGeo

<p align="center">
  <b>Dense Differential Token Matching for Zero-Shot UAV-Satellite Geo-Localization</b>
</p>

<p align="center">
  <a href="#overview">Overview</a> |
  <a href="#highlights">Highlights</a> |
  <a href="#repository-structure">Structure</a> |
  <a href="#installation">Installation</a> |
  <a href="#quick-start">Quick Start</a> |
  <a href="#citation">Citation</a>
</p>

## Overview

This repository provides the official PyTorch implementation of **TokenGeo**, a **training-free** framework for strict **zero-shot UAV-Satellite cross-view geo-localization** built over frozen vision and geometry foundation models.

TokenGeo performs cross-view retrieval in three forward-only, parameter-free stages:

1. **Geometry-Normalized Weak RGB BEV (`tokengeo/geometry/bev_builder.py`)**: Reconstructs multi-frame (or single-frame) UAV observations with frozen `VGGT-1B`, levels the ground plane via SVD, and renders a canonical orthographic RGB bird's-eye view (BEV) with multi-scale Gaussian hole filling.
2. **First-Order Differential Token Field — DTF (`tokengeo/matching/core.py`)**: Extracts dense patch tokens from frozen `DINOv3 ViT-B/16` (or `DINOv2 ViT-B/14`) and computes signed central spatial differences along horizontal and vertical grid axes into unit-normalized 1536-D differential descriptors.
3. **Reciprocal Correspondence Verification & Bilateral NDC (`tokengeo/matching/core.py`)**: Combines mutual nearest-neighbor filtering (RCV), 8-neighborhood Gaussian displacement consensus (NDC), and fixed-capacity Top-$K$ aggregation for robust bidirectional `Drone -> Satellite` and `Satellite -> Drone` retrieval.

## Highlights

- **Strictly training-free & zero-shot**: No cross-view training, fine-tuning, or target-domain adaptation.
- **Unified bidirectional pipeline**: Supports `Drone -> Satellite` and `Satellite -> Drone` retrieval across University-1652, SUES-200, and UAV-VisLoc.
- **Modular & reproducible**: Clean package layout with standalone evaluation scripts for ablations, baselines (AnyLoc / dense matchers), and runtime benchmarks.

## Repository Structure

```text
TokenGeo/
├── configs/
│   └── default.yaml              # Default configuration for VGGT BEV, DTF, RCV, NDC
├── tokengeo/
│   ├── geometry/bev_builder.py   # VGGT-1B weak RGB BEV reconstruction & rendering
│   ├── features/                 # Frozen DINOv3/DINOv2 extractor & preprocessing
│   ├── matching/core.py          # DTF, RCV, bilateral NDC, blocked GPU matcher
│   ├── datasets/manifests.py     # Dataset manifest builders (U1652, SUES-200, VisLoc)
│   ├── baselines/anyloc.py       # AnyLoc VLAD baseline
│   ├── eval/metrics.py           # R@1/5/10, AP, Dis@1, Bootstrap CI
│   └── viz/figures.py            # Correspondence & retrieval visualization utilities
├── scripts/
│   ├── 00_prepare_manifests.py   # Build clean dataset manifests
│   ├── 01_generate_bev.py        # Generate canonical weak RGB BEVs
│   ├── 02_evaluate_retrieval.py  # Run retrieval & component ablations
│   ├── 03_run_sweeps_and_controls.py
│   ├── 04_run_anyloc.py          # AnyLoc VLAD baseline evaluation
│   ├── 05_benchmark_runtime.py   # Per-stage latency benchmark
│   ├── 06_run_uav_visloc.py      # UAV-VisLoc evaluation
│   └── ...
├── tests/
│   └── test_tokengeo_core.py     # Core unit tests
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
PYTHONPATH=. python tests/test_tokengeo_core.py
```

## Quick Start

### 1. Prepare Dataset Manifests

```bash
python scripts/00_prepare_manifests.py \
  --data-root /path/to/datasets \
  --out-dir outputs/manifests \
  --num-frames 14
```

### 2. Generate Weak RGB BEVs

```bash
python scripts/01_generate_bev.py \
  --manifest outputs/manifests/u1652/u1652_query_drone_14f.csv \
  --out-dir outputs/bevs/u1652_query_drone_14f \
  --ckpt /path/to/vggt/model.pt
```

### 3. Run Retrieval Evaluation

```bash
python scripts/02_evaluate_retrieval.py \
  --queries outputs/bevs/u1652_query_drone_14f/bev_manifest.csv \
  --gallery outputs/manifests/u1652/u1652_gallery_satellite.csv \
  --model-name dinov3_vitb16 \
  --weights /path/to/dinov3_vitb16/model.safetensors \
  --out-dir outputs/eval/u1652_d2s_14f \
  --query-crop-black --query-fov-crop 0.55
```

## Citation

If you find this repository helpful, please consider citing our work:

```bibtex
@inproceedings{tokengeo,
  title     = {TokenGeo: Dense Differential Token Matching for Zero-Shot UAV-Satellite Geo-Localization},
  author    = {YQtang and others},
  year      = {2026}
}
```
