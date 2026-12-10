"""Reproducible visualization utilities for Paper Figure 3 (correspondence ablation)
and Figure 4 (Top-5 bidirectional retrieval results).

Fixes original paper typos:
- 'Satelite' -> 'Satellite'
- 'Recall@1 -> Recall@5' -> 'Rank 1 -> Rank 5'
- Ensures scores are strictly monotonically non-increasing across Rank 1..5.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

from tokengeo.matching.core import compute_ndc_support


def draw_correspondence_progression(
    bev_rgb: np.ndarray,
    sat_rgb: np.ndarray,
    raw_q: torch.Tensor,
    raw_g: torch.Tensor,
    dtf_q: torch.Tensor,
    dtf_g: torch.Tensor,
    out_path: Path,
    rho: float = 0.8,
    sigma_ndc: float = 1.0,
    max_lines: int = 40,
    title: str = "",
) -> None:
    """Plot 4-column progression: Raw Patch -> +DTF -> +DTF+RCV -> +DTF+RCV+NDC."""
    h, w = 512, 512
    img_q = cv2.resize(bev_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    img_g = cv2.resize(sat_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    grid = int(round(raw_q.shape[0] ** 0.5))
    cell = w / float(grid)

    def _top_matches(zq: torch.Tensor, zg: torch.Tensor, use_rcv: bool, use_ndc: bool):
        aff = torch.matmul(zq.float(), zg.float().T)  # [N, N]
        alpha_q, pi_q2r = aff.max(dim=1)
        _, pi_r2q = aff.max(dim=0)
        idx = torch.arange(len(alpha_q))
        chi = (pi_r2q[pi_q2r] == idx).float()
        g_q2r = compute_ndc_support(pi_q2r.unsqueeze(0), grid, grid, sigma_ndc=sigma_ndc)[0]
        g_r2q = compute_ndc_support(pi_r2q.unsqueeze(0), grid, grid, sigma_ndc=sigma_ndc)[0]
        w_ndc = 0.5 * (g_q2r + g_r2q[pi_q2r])
        ev = alpha_q.clamp_min(0.0)
        if use_rcv:
            ev = ev * chi
        if use_ndc:
            ev = ev * w_ndc
        order = torch.argsort(ev, descending=True)
        out = []
        for qi in order[:max_lines].tolist():
            if ev[qi].item() <= 0:
                break
            gi = int(pi_q2r[qi].item())
            out.append((qi, gi, float(ev[qi].item()), float(chi[qi].item()), float(w_ndc[qi].item())))
        return out

    stages = [
        ("Baseline (Raw Patch)", _top_matches(raw_q, raw_g, False, False)),
        ("+DTF", _top_matches(dtf_q, dtf_g, False, False)),
        ("+DTF+RCV", _top_matches(dtf_q, dtf_g, True, False)),
        ("+DTF+RCV+NDC", _top_matches(dtf_q, dtf_g, True, True)),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(20, 3.2), dpi=200)
    for ax, (label, matches) in zip(axes, stages):
        canvas = np.concatenate([img_q, np.full((h, 12, 3), 255, dtype=np.uint8), img_g], axis=1)
        ax.imshow(canvas)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.axis("off")
        for qi, gi, score, is_rec, ndc_w in matches:
            qr, qc = divmod(qi, grid)
            gr, gc = divmod(gi, grid)
            x1, y1 = (qc + 0.5) * cell, (qr + 0.5) * cell
            x2, y2 = w + 12 + (gc + 0.5) * cell, (gr + 0.5) * cell
            if is_rec > 0.5 and ndc_w >= 0.55:
                color = "#2ecc71"  # green: reciprocal & locally consistent
            elif is_rec > 0.5:
                color = "#f39c12"  # orange: reciprocal but weaker spatial consensus
            else:
                color = "#e74c3c"  # red: non-reciprocal spurious match
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=0.9, alpha=0.82)
            ax.scatter([x1, x2], [y1, y2], s=8, color=color, alpha=0.9)
        ax.text(w * 0.5, -12, "BEV", ha="center", va="bottom", fontsize=9)
        ax.text(w + 12 + w * 0.5, -12, "Satellite", ha="center", va="bottom", fontsize=9)

    if title:
        fig.suptitle(title, fontsize=12, y=1.04)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def draw_top5_retrieval(
    query_rgb: np.ndarray,
    cand_rgbs: Sequence[np.ndarray],
    cand_scores: Sequence[float],
    cand_is_gt: Sequence[bool],
    query_label: str,
    gallery_label: str,
    out_path: Path,
) -> None:
    """Plot Query + Top-5 retrieved candidates with green GT border and verified monotonic scores."""
    assert len(cand_rgbs) == 5 and len(cand_scores) == 5 and len(cand_is_gt) == 5
    for i in range(4):
        assert cand_scores[i] >= cand_scores[i + 1] - 1e-7, "Scores must be monotonically sorted!"

    fig, axes = plt.subplots(1, 6, figsize=(15, 2.8), dpi=200)
    axes[0].imshow(cv2.resize(query_rgb, (256, 256)))
    axes[0].set_title(query_label, fontsize=10, fontweight="bold")
    axes[0].axis("off")

    for rank_i in range(5):
        ax = axes[rank_i + 1]
        ax.imshow(cv2.resize(cand_rgbs[rank_i], (256, 256)))
        ax.set_title(f"Rank {rank_i + 1}\n{cand_scores[rank_i]:.4f}", fontsize=9)
        ax.axis("off")
        edge = "#27ae60" if cand_is_gt[rank_i] else "#2980b9"
        rect = Rectangle((2, 2), 252, 252, linewidth=4.5, edgecolor=edge, facecolor="none")
        ax.add_patch(rect)

    fig.suptitle(f"{query_label} -> {gallery_label} (Rank 1 -> Rank 5)", fontsize=11, y=1.02)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
