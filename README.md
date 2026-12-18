<div align="center">

# TokenGeo

### Dense Differential Token Matching for Zero-Shot UAV-Satellite Geo-Localization

**Cong Pan**, **Yueqiang Tang**, **Wentong Li**, **Jie Qin<sup>*</sup>**

*College of Artificial Intelligence, Nanjing University of Aeronautics and Astronautics*

<p>
  <a href="https://arxiv.org/abs/2612.25006"><img src="https://img.shields.io/badge/arXiv-2612.25006-B31B1B?style=flat-square" alt="arXiv:2612.25006"/></a>
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Setting-Training--Free%20%7C%20Zero--Shot-007EC6?style=flat-square" alt="Zero-Shot"/>
  <img src="https://img.shields.io/badge/Backbones-VGGT--1B%20%2B%20DINOv3-6F42C1?style=flat-square" alt="Backbones"/>
  <img src="https://img.shields.io/badge/License-Apache%202.0-2EA44F?style=flat-square" alt="License"/>
</p>

<p>
  <a href="#overview">Overview</a> |
  <a href="#framework">Framework</a> |
  <a href="#main-results">Main Results</a> |
  <a href="#visualizations">Visualizations</a> |
  <a href="#installation">Installation</a> |
  <a href="#quick-start">Quick Start</a> |
  <a href="#repository-structure">Structure</a> |
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

This repository provides the official PyTorch implementation of **TokenGeo**, a **fully training-free** framework that reformulates strict **zero-shot UAV-Satellite geo-localization** as **dense token-field matching** over frozen geometry and vision foundation models.

Existing supervised and unsupervised cross-view geo-localization methods compress each view into a global descriptor, binding retrieval compatibility to the training region and causing severe degradation under geographic shift. **TokenGeo** instead preserves spatially resolved patch tokens throughout the entire pipeline and performs forward-only inference with **zero cross-view training, pseudo-labeling, domain adaptation, or learnable parameters**.

<p align="center">
  <img src="assets/paradigm.png" alt="Comparison of geo-localization paradigms" width="72%">
  <br>
  <em><b>Figure 1.</b> Paradigm comparison: (a) supervised and unsupervised methods train encoders for global feature matching; (b) TokenGeo canonicalizes UAV observations into a weak BEV and matches dense patch tokens from frozen DINOv3.</em>
</p>

### Highlights

- **Strictly Training-Free & Zero-Shot**: Uses only frozen `VGGT-1B` and `DINOv3` (or `DINOv2`) forward passes—no paired UAV-satellite training data from any target region.
- **Geometry-Normalized Weak RGB BEV**: Canonicalizes oblique UAV observations into an orthographic bird's-eye view via feed-forward 3D reconstruction, ground-plane SVD leveling, and multi-scale Gaussian hole filling.
- **Parameter-Free Dense Token Matching**: Combines **Differential Token Field (DTF)**, **Reciprocal Correspondence Verification (RCV)**, **Neighborhood Displacement Consensus (NDC)**, and **Fixed-Capacity Top-$K$ Aggregation**.
- **Strong Accuracy & Cross-Dataset Generalization**: Achieves **98.57% R@1 / 98.85% AP** (`D→S`) and **96.01% R@1 / 96.82% AP** (`S→D`) on University-1652, **98.75% / 100.00%** on SUES-200 (200m), and **81.59% R@1** on large-scale UAV-VisLoc without retraining.

---

## Framework

<p align="center">
  <img src="assets/framework.png" alt="Overview of TokenGeo framework" width="100%">
  <br>
  <em><b>Figure 2.</b> Overview of TokenGeo. All geometric (VGGT) and visual (DINOv3) foundation weights remain strictly frozen.</em>
</p>

| Stage | Module | Paper Reference | Core Implementation |
| :--- | :--- | :---: | :--- |
| **Stage 1** | Geometry-Normalized Weak RGB BEV (`VGGT-1B` + SVD leveling + 5-scale Gaussian fill) | Eq. (1)–(2) | [`tokengeo/geometry/bev_builder.py`](tokengeo/geometry/bev_builder.py) |
| **Stage 2** | First-Order Signed **Differential Token Field (DTF)** over `32×32` frozen DINO patch grid | Eq. (3)–(7) | [`tokengeo/matching/core.py`](tokengeo/matching/core.py) |
| **Stage 3** | **RCV** + Bilateral **NDC** ($\sigma_{\text{ndc}}=1.0$) + Fixed-Capacity **Top-$K$** ($\rho=0.8$) | Eq. (8)–(16) | [`tokengeo/matching/core.py`](tokengeo/matching/core.py) |

---

## Main Results

### University-1652 (Table 1)

> `*` denotes 14-frame sequence input; unstarred entries are single-frame. **Bold** / <u>underline</u> denote best / second-best.

| Type | Method | Drone → Satellite (R@1 / AP) | Satellite → Drone (R@1 / AP) | Latency (s/query) |
| :--- | :--- | :---: | :---: | :---: |
| Supervised | LPN (Wang et al. 2022) / LPN\* | 75.93 / 79.14 &nbsp;\|&nbsp; 84.59 / 86.91 | 86.45 / 74.79 &nbsp;\|&nbsp; 82.88 / 85.35 | 0.005 / 0.076 |
| Supervised | FSRA (Dai et al. 2022) / FSRA\* | 84.51 / 86.71 &nbsp;\|&nbsp; 89.30 / 90.80 | 88.45 / 83.37 &nbsp;\|&nbsp; 87.45 / 89.30 | 0.009 / 0.137 |
| Supervised | MEAN (Chen et al. 2025) / MEAN\* | 93.55 / 94.53 &nbsp;\|&nbsp; <u>95.72</u> / <u>96.28</u> | <u>96.01</u> / 92.08 &nbsp;\|&nbsp; 94.58 / <u>95.43</u> | 0.004 / 0.067 |
| Supervised | QDFL (Hu et al. 2025) | 95.00 / 95.83 | **97.15** / 94.57 | -- |
| Unsupervised | UniABG (Chen et al. 2026) | 93.62 / 94.61 | 95.43 / 93.29 | 0.008 |
| Zero-Shot | AnyLoc (Keetha et al. 2024) / AnyLoc\* | 33.83 / 38.07 &nbsp;\|&nbsp; 51.93 / 56.85 | 92.87 / 41.50 &nbsp;\|&nbsp; 85.59 / 88.01 | 0.063 / 0.872 |
| **Zero-Shot (Ours)** | **TokenGeo (Single-Frame)** | **75.99 / 78.91** | **90.44 / 61.53** | 2.796 |
| **Zero-Shot (Ours)** | **TokenGeo\* (14-Frame)** | **98.57 / 98.85** | <u>**96.01**</u> / **96.82** | 6.059 |

### SUES-200 Across Four Altitudes (Table 2)

| Type | Method | D→S 150m | D→S 200m | D→S 250m | D→S 300m | S→D 150m | S→D 200m | S→D 250m | S→D 300m |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S | LPN | 53.75 / 59.85 | 71.25 / 76.15 | 82.50 / 85.82 | 87.50 / 90.19 | 80.00 / 84.08 | 95.00 / 96.06 | 96.25 / 97.19 | <u>98.75 / 99.06</u> |
| S | FSRA | 76.25 / 81.34 | 90.00 / 92.10 | 91.25 / 93.18 | 96.25 / 97.08 | 93.75 / 95.05 | 97.50 / 98.02 | **97.50** / 97.92 | <u>98.75 / 99.06</u> |
| S | MEAN | **95.00 / 96.04** | <u>97.50 / 98.12</u> | **97.50 / 98.12** | **100.00 / 100.00** | <u>96.25 / 96.88</u> | <u>98.75 / 99.06</u> | **97.50 / 98.12** | **100.00 / 100.00** |
| U | UniABG | 86.25 / 89.05 | <u>97.50</u> / 97.90 | <u>96.25 / 97.08</u> | <u>98.75 / 98.96</u> | 91.25 / 92.80 | <u>98.75 / 99.06</u> | **97.50 / 98.12** | 97.50 / 97.92 |
| Z | AnyLoc | 33.75 / 42.20 | 50.00 / 57.76 | 67.50 / 72.67 | 75.00 / 78.75 | 73.75 / 78.22 | 86.25 / 89.38 | 95.00 / 96.09 | 96.25 / 97.19 |
| **Z** | **TokenGeo (Ours)** | **95.00** / <u>95.82</u> | **98.75 / 99.06** | <u>96.25</u> / 96.89 | 96.25 / 96.96 | **98.75 / 99.06** | **100.00 / 100.00** | **97.50** / 97.82 | 97.50 / 97.86 |

<details>
<summary><b>Click to expand: Cross-Dataset Transfer (Table 3), UAV-VisLoc (Table 4), and Ablation Study (Table 5)</b></summary>

#### Table 3: Cross-Dataset Generalization (`SUES-200 ↔ University-1652`, R@1 / AP %)

| Method | SUES→U1652 D→S | SUES→U1652 S→D | U1652→SUES D→S | U1652→SUES S→D |
| :--- | :---: | :---: | :---: | :---: |
| LPN (Supervised transfer) | 50.50 / 54.47 | 61.34 / 65.22 | 41.25 / 46.90 | 35.00 / 41.82 |
| FSRA (Supervised transfer) | 51.36 / 56.06 | 64.62 / 68.47 | 57.50 / 63.84 | 63.75 / 69.88 |
| MEAN (Supervised transfer) | 68.62 / 72.69 | 68.05 / 72.35 | 77.50 / 80.85 | 87.50 / 89.73 |
| UniABG (Unsupervised transfer) | 53.92 / 59.26 | 59.06 / 63.82 | 70.00 / 75.30 | 83.75 / 86.95 |
| AnyLoc (Zero-shot) | 51.93 / 56.85 | <u>85.59 / 88.01</u> | 33.75 / 42.20 | 73.75 / 78.22 |
| TokenGeo (DINOv2, Zero-shot) | <u>95.72 / 96.41</u> | 84.88 / 86.94 | <u>92.50 / 93.83</u> | <u>92.50 / 93.33</u> |
| **TokenGeo (DINOv3, Zero-shot)** | **98.57 / 98.85** | **96.01 / 96.82** | **95.00 / 95.82** | **98.75 / 99.06** |

#### Table 4: Large-Scale UAV-VisLoc (R@1 / AP %, Dis@1 in meters)

| Model | Setting | Source | R@1 (%) | AP (%) | Dis@1 (m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Game4Loc | Fine-tuned (best) | GTA-UAV | <u>80.20</u> | **87.83** | **122.87** |
| Game4Loc | Zero-shot (best) | GTA-UAV | 24.94 | 33.15 | 1689.24 |
| AnyLoc | Zero-shot | None | 46.77 | 54.02 | 1430.71 |
| **TokenGeo (Ours)** | **Zero-shot** | **None** | **81.59** | <u>87.09</u> | 314.29 |

#### Table 5: Cumulative Component Ablation on University-1652 (R@1 / AP %)

| Variant | Single-Frame D→S | Single-Frame S→D | Multi-Frame D→S | Multi-Frame S→D |
| :--- | :---: | :---: | :---: | :---: |
| Global Pooling | 21.67 / 26.62 | 20.97 / 7.11 | 31.10 / 36.67 | 15.12 / 18.09 |
| Raw Patch Matching ($\mathcal{B}$) | 62.88 / 67.17 | 70.19 / 29.51 | 94.44 / 95.34 | 70.47 / 72.31 |
| $\mathcal{B}$ + DTF | 67.22 / 70.89 | 80.60 / 39.92 | 95.15 / 96.00 | 80.74 / 82.42 |
| $\mathcal{B}$ + DTF + RCV | 68.77 / 71.94 | 85.59 / 46.90 | 98.29 / 98.49 | 92.15 / 93.20 |
| **$\mathcal{B}$ + DTF + RCV + NDC (Full)** | **75.99 / 78.91** | **90.44 / 61.53** | **98.57 / 98.85** | **96.01 / 96.82** |

</details>

---

## Visualizations

<p align="center">
  <img src="assets/ablation_viz.png" alt="Qualitative correspondence ablation" width="100%">
  <br>
  <em><b>Figure 3.</b> Qualitative correspondence ablation on University-1652 and SUES-200. Red: spurious matches; orange: non-discriminative; green: place-discriminative.</em>
</p>

<p align="center">
  <img src="assets/retrieval_viz.png" alt="Top-5 bidirectional retrieval results" width="66%">
  <br>
  <em><b>Figure 4.</b> Top-5 bidirectional retrieval results on University-1652 (a, b) and SUES-200 (c, d). Green marks ground truth, blue marks other candidates, and values above show TokenGeo scores.</em>
</p>

---

## Installation

```bash
git clone https://github.com/YQtang04/TokenGeo.git
cd TokenGeo

conda create -n tokengeo python=3.10 -y
conda activate tokengeo
pip install -r requirements.txt

# Verify core DTF / RCV / NDC math & metrics on CPU
PYTHONPATH=. python tests/test_tokengeo_core.py
```

### Pretrained Frozen Backbones

Download the official frozen weights (no task-specific training required):

| Model | Purpose | Official Source |
| :--- | :--- | :--- |
| **VGGT-1B** | Multi-view / single-view 3D reconstruction for Weak RGB BEV | [facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) |
| **DINOv3 ViT-B/16** | Default patch-token extractor (`LVD-1689M`, `512×512`) | [facebook/dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) |
| **DINOv2 ViT-B/14** *(optional)* | Alternative frozen backbone (Table 3 comparison) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |

---

## Quick Start

### 1. Prepare Clean Dataset Manifests

```bash
python scripts/00_prepare_manifests.py \
  --data-root /path/to/datasets \
  --out-dir outputs/manifests \
  --num-frames 14
```

### 2. Generate Geometry-Normalized Weak RGB BEVs

```bash
python scripts/01_generate_bev.py \
  --manifest outputs/manifests/u1652/u1652_query_drone_14f.csv \
  --out-dir outputs/bevs/u1652_query_drone_14f \
  --ckpt /path/to/vggt/model.pt \
  --num-shards 1 --shard-id 0
```

### 3. Run Retrieval & Ablation Evaluation

```bash
# University-1652 (14-Frame BEV, Drone -> Satellite)
python scripts/02_evaluate_retrieval.py \
  --queries outputs/bevs/u1652_query_drone_14f/bev_manifest.csv \
  --gallery outputs/manifests/u1652/u1652_gallery_satellite.csv \
  --model-name dinov3_vitb16 \
  --weights /path/to/dinov3_vitb16/model.safetensors \
  --out-dir outputs/eval/u1652_d2s_14f \
  --cache-dir outputs/cache/dinov3_b \
  --query-crop-black --query-fov-crop 0.55
```

### 4. Additional Benchmarks & Baselines

- **UAV-VisLoc (Game4Loc Same-Area Protocol)**: `scripts/06_run_uav_visloc.py`
- **AnyLoc VLAD Baseline**: `scripts/04_run_anyloc.py` & `scripts/04b_eval_sues200_anyloc_and_d2b.py`
- **Sensitivity & Rotation Controls ($\rho$, $\sigma_{\text{ndc}}$, FoV, $C_4$)**: `scripts/03_run_sweeps_and_controls.py`
- **Per-Stage Runtime Benchmark**: `scripts/05_benchmark_runtime.py`
- **Qualitative Figures (Figures 3 & 4)**: `scripts/08_generate_paper_figures.py`

---

## Repository Structure

```text
TokenGeo/
├── assets/                          # Paper figures for README visualization
│   ├── paradigm.png                 # Figure 1: Paradigm comparison
│   ├── framework.png                # Figure 2: TokenGeo framework overview
│   ├── ablation_viz.png             # Figure 3: Qualitative correspondence ablation
│   └── retrieval_viz.png            # Figure 4: Top-5 bidirectional retrieval
├── configs/
│   └── default.yaml                 # Default VGGT / DINOv3 / DTF / RCV / NDC config
├── tokengeo/
│   ├── geometry/bev_builder.py      # VGGT-1B weak RGB BEV reconstruction & rendering
│   ├── features/                    # Frozen DINOv3/DINOv2 extractor & preprocessing
│   ├── matching/core.py             # DTF, RCV, bilateral NDC, Top-K blocked GPU matcher
│   ├── datasets/manifests.py        # Contamination-free dataset manifests
│   ├── baselines/anyloc.py          # AnyLoc VLAD baseline
│   ├── eval/metrics.py              # R@1/5/10, AP, Dis@1, Bootstrap 95% CI
│   └── viz/figures.py               # Correspondence & Top-5 retrieval figure utilities
├── scripts/                         # End-to-end reproduction & evaluation scripts
├── tests/
│   └── test_tokengeo_core.py        # Core unit tests
├── requirements.txt
└── LICENSE
```

---

## Citation

If you find **TokenGeo** useful in your research, please consider citing our paper:

```bibtex
@inproceedings{pan2027tokengeo,
  title     = {TokenGeo: Dense Differential Token Matching for Zero-Shot UAV-Satellite Geo-Localization},
  author    = {Pan, Cong and Tang, Yueqiang and Li, Wentong and Qin, Jie},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of [VGGT](https://github.com/facebookresearch/vggt), [DINOv3](https://github.com/facebookresearch/dinov3), [DINOv2](https://github.com/facebookresearch/dinov2), [AnyLoc](https://github.com/AnyLoc/AnyLoc), [University-1652](https://github.com/layumi/University1652-Baseline), [SUES-200](https://github.com/Reza-Zhu/SUES-200-Benchmark), and [UAV-VisLoc](https://github.com/IntelliSensing/UAV-VisLoc) for their open-source models and benchmarks.
