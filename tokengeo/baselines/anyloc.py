"""Faithful AnyLoc VLAD (C=32 cosine hard assignment) baseline over frozen DINOv2 / DINOv3.

Matches the rebuttal protocol:
- Extracts last-layer attention Value (`V`) patch descriptors.
- Fits K=32 cluster centers via spherical/cosine k-means on 100,000 sampled patches from
  unlabeled training satellite images (seed=42).
- Aggregates each image into a C*D VLAD descriptor with intra-normalization + L2 normalization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

from tokengeo.matching.core import l2_normalize_safe


def fit_vlad_codebook(
    train_patch_feats: torch.Tensor,
    num_clusters: int = 32,
    max_patches: int = 100000,
    seed: int = 42,
) -> np.ndarray:
    """Fit VLAD cluster centers on unlabeled training patch descriptors [M, N, D]."""
    flat = train_patch_feats.reshape(-1, train_patch_feats.shape[-1]).float()
    flat = l2_normalize_safe(flat).cpu().numpy()
    rng = np.random.default_rng(seed)
    if len(flat) > max_patches:
        idx = rng.choice(len(flat), size=max_patches, replace=False)
        sample = flat[idx]
    else:
        sample = flat
    km = MiniBatchKMeans(
        n_clusters=num_clusters,
        random_state=seed,
        batch_size=4096,
        n_init=10,
        max_iter=300,
    )
    km.fit(sample)
    centers = km.cluster_centers_.astype(np.float32)
    norms = np.linalg.norm(centers, axis=1, keepdims=True)
    centers = centers / np.maximum(norms, 1e-8)
    return centers


@torch.no_grad()
def encode_vlad(
    patch_feats: torch.Tensor,
    centers: np.ndarray,
    device: Optional[torch.device] = None,
    batch_size: int = 128,
) -> torch.Tensor:
    """Encode [B, N, D] patch descriptors into [B, C*D] L2-normalized VLAD vectors."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    c_t = torch.from_numpy(centers).to(device=device, dtype=torch.float32)  # [C, D]
    num_c, dim = c_t.shape
    total = patch_feats.shape[0]
    out = torch.empty((total, num_c * dim), dtype=torch.float32)

    for s in range(0, total, batch_size):
        e = min(total, s + batch_size)
        x = l2_normalize_safe(patch_feats[s:e].to(device=device, dtype=torch.float32))  # [b, N, D]
        # Hard cosine assignment
        sim = torch.matmul(x, c_t.T)  # [b, N, C]
        assign = sim.argmax(dim=-1)   # [b, N]
        b = x.shape[0]
        vlad = torch.zeros((b, num_c, dim), device=device, dtype=torch.float32)
        for ci in range(num_c):
            mask = (assign == ci).unsqueeze(-1).float()  # [b, N, 1]
            diff = (x - c_t[ci].view(1, 1, dim)) * mask
            vlad[:, ci, :] = diff.sum(dim=1)
        # Intra-normalization + full L2 normalization
        vlad = l2_normalize_safe(vlad)
        vlad = l2_normalize_safe(vlad.reshape(b, num_c * dim))
        out[s:e] = vlad.cpu()
    return out
