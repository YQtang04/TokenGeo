"""Core TokenGeo matching operators strictly implementing Equations (2)-(17).

Components:
- First-Order Differential Token Field (DTF), Eq. (2)-(5)
- Dense Cosine Affinity & Directional Nearest-Neighbor Maps, Eq. (6)-(7)
- Reciprocal Correspondence Verification (RCV), Eq. (8)
- Bilateral Neighborhood Displacement Consensus (NDC), Eq. (9)-(14)
- Parallel Edge Fusion & Fixed-Capacity Top-K Aggregation, Eq. (15)-(17)
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn.functional as F


def l2_normalize_safe(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Explicitly normalize along last dimension: x / max(||x||_2, eps).

    Zero vectors remain zero (Eq. 2 & Eq. 5).
    """
    denom = x.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)
    return x / denom


def compute_dtf(tokens: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute signed first-order Differential Token Field (Eq. 2-5).

    Args:
        tokens: Patch token tensor of shape [B, N, D] or [N, D], where N = G * G (G >= 2).
        eps: Numerical floor for safe normalization.

    Returns:
        DTF descriptor tensor of shape [B, N, 2D] (or [N, 2D] if unbatched),
        unit-normalized for every non-degenerate vector and zero for zero-difference tokens.
    """
    squeeze = tokens.ndim == 2
    if squeeze:
        tokens = tokens.unsqueeze(0)
    if tokens.ndim != 3:
        raise ValueError(f"Expected 2D or 3D token tensor, got shape {tuple(tokens.shape)}")

    b, n, d = tokens.shape
    g = int(round(math.sqrt(n)))
    if g < 2 or g * g != n:
        raise ValueError(f"Token count N={n} must be a square G*G with G >= 2")

    x_hat = l2_normalize_safe(tokens.float(), eps=eps)
    # Reshape to [B, D, G, G] in row-major order (u=row/vertical, v=col/horizontal)
    grid = x_hat.transpose(1, 2).reshape(b, d, g, g)
    padded = F.pad(grid, (1, 1, 1, 1), mode="replicate")

    # Eq. (3): D_x x_{u,v} = 0.5 * (x_{u,v+1} - x_{u,v-1})
    dx = 0.5 * (padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2])
    # Eq. (4): D_y x_{u,v} = 0.5 * (x_{u+1,v} - x_{u-1,v})
    dy = 0.5 * (padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1])

    # Concatenate [D_x; D_y] -> [B, 2D, G, G] -> [B, N, 2D]
    f = torch.cat((dx, dy), dim=1).flatten(2).transpose(1, 2)
    z = l2_normalize_safe(f, eps=eps)
    return z.squeeze(0) if squeeze else z


def compute_ndc_support(
    mapping: torch.Tensor,
    source_grid: int,
    target_grid: int,
    sigma_ndc: float = 1.0,
) -> torch.Tensor:
    """Compute directional Neighborhood Displacement Consensus support field (Eq. 9-13).

    Args:
        mapping: Integer nearest-neighbor index map of shape [B, N_src], values in [0, N_tgt).
        source_grid: Side length G_src of source square grid.
        target_grid: Side length G_tgt of target square grid.
        sigma_ndc: Gaussian bandwidth in token-grid units (> 0).

    Returns:
        Support tensor gamma of shape [B, N_src] in (0, 1].
    """
    if sigma_ndc <= 0.0:
        raise ValueError(f"sigma_ndc must be positive, got {sigma_ndc}")

    batch, count = mapping.shape
    device = mapping.device
    positions = torch.arange(count, device=device)
    src_col = positions % source_grid
    src_row = positions // source_grid

    tgt_col = mapping % target_grid
    tgt_row = mapping // target_grid

    # Displacement vectors delta = kappa_target - kappa_source (Eq. 9-10)
    disp_col = (tgt_col - src_col.unsqueeze(0)).float()
    disp_row = (tgt_row - src_row.unsqueeze(0)).float()

    inv_two_sigma2 = 1.0 / (2.0 * float(sigma_ndc) * float(sigma_ndc))
    total = torch.zeros((batch, count), device=device, dtype=torch.float32)
    degree = torch.zeros((1, count), device=device, dtype=torch.float32)

    # Valid 8-neighborhood (Eq. 11)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr = src_row + dr
            nc = src_col + dc
            valid = ((nr >= 0) & (nr < source_grid) & (nc >= 0) & (nc < source_grid)).unsqueeze(0)
            ni = nr.clamp(0, source_grid - 1) * source_grid + nc.clamp(0, source_grid - 1)
            diff_sq = (disp_col - disp_col[:, ni]).square() + (disp_row - disp_row[:, ni]).square()
            total += torch.exp(-diff_sq * inv_two_sigma2) * valid
            degree += valid

    return total / degree.clamp_min(1.0)


def factorial_scores_from_affinity(
    affinity: torch.Tensor,
    rho: float = 0.8,
    sigma_ndc: float = 1.0,
    symmetric_unfiltered: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Evaluate all four matching ablations from dense affinity matrix A (Eq. 6-17).

    Returns scores for:
      - 'dense': Raw/DTF affinity Top-K pooling (no RCV, no NDC)
      - 'rcv':   RCV-filtered Top-K pooling
      - 'ndc':   Bilateral NDC-weighted Top-K pooling (without RCV)
      - 'full':  Full TokenGeo (RCV + bilateral NDC + fixed-capacity Top-K)

    Note:
      When RCV is active, the forward and reverse surviving edge sets are
      algebraically identical (bijection on mutual nearest neighbors) and
      carry identical affinities and bilateral NDC weights; thus directional
      and symmetric pooling are mathematically identical for 'rcv' and 'full'.
      When RCV is disabled ('dense', 'ndc'), setting `symmetric_unfiltered=True`
      averages forward and reverse Top-K pools (controlled symmetric baseline),
      while `False` evaluates the strictly directed forward score Eq. (17).

    Args:
        affinity: Dense cosine similarity matrix [B, N_q, N_r].
        rho: Fixed-capacity retention ratio in (0, 1].
        sigma_ndc: NDC Gaussian scale (> 0).
        symmetric_unfiltered: Whether to average forward/reverse pools for non-RCV ablations.

    Returns:
        (scores_dict, diagnostics_dict), each mapping name -> [B] float32 tensor.
    """
    if affinity.ndim != 3:
        raise ValueError(f"Expected 3D affinity [B, N_q, N_r], got {tuple(affinity.shape)}")
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"rho must be in (0, 1], got {rho}")
    if sigma_ndc <= 0.0:
        raise ValueError(f"sigma_ndc must be > 0, got {sigma_ndc}")

    b, nq, nr = affinity.shape
    gq = int(round(math.sqrt(nq)))
    gr = int(round(math.sqrt(nr)))
    if gq * gq != nq or gr * gr != nr:
        raise ValueError(f"Non-square token grids: N_q={nq}, N_r={nr}")

    # Eq. (7): Directional nearest-neighbor maps (torch.max breaks ties by smallest index)
    alpha_q, pi_q2r = affinity.max(dim=2)  # [B, N_q]
    alpha_r, pi_r2q = affinity.max(dim=1)  # [B, N_r]

    # Eq. (8): Reciprocal Correspondence Verification (RCV)
    idx_q = torch.arange(nq, device=affinity.device).unsqueeze(0)
    idx_r = torch.arange(nr, device=affinity.device).unsqueeze(0)
    chi_q = (pi_r2q.gather(1, pi_q2r) == idx_q).float()
    chi_r = (pi_q2r.gather(1, pi_r2q) == idx_r).float()

    # Eq. (9)-(14): Bilateral NDC computed independently of RCV
    gamma_q2r = compute_ndc_support(pi_q2r, gq, gr, sigma_ndc=sigma_ndc)
    gamma_r2q = compute_ndc_support(pi_r2q, gr, gq, sigma_ndc=sigma_ndc)
    w_ndc_q = 0.5 * (gamma_q2r + gamma_r2q.gather(1, pi_q2r))
    w_ndc_r = 0.5 * (gamma_r2q + gamma_q2r.gather(1, pi_r2q))

    # Eq. (15): Positive affinity truncation [alpha_i]_+
    pos_q = alpha_q.float().clamp_min(0.0)
    pos_r = alpha_r.float().clamp_min(0.0)

    # Eq. (16)-(17): Fixed-capacity Top-K aggregation
    k = min(max(1, int(round(rho * nq))), max(1, int(round(rho * nr))))

    def pool_forward(edge_q: torch.Tensor) -> torch.Tensor:
        return edge_q.topk(k, dim=1, largest=True, sorted=False).values.sum(dim=1) / float(k)

    def pool_sym(edge_q: torch.Tensor, edge_r: torch.Tensor) -> torch.Tensor:
        return 0.5 * (pool_forward(edge_q) + pool_forward(edge_r))

    if symmetric_unfiltered:
        score_dense = pool_sym(pos_q, pos_r)
        score_ndc = pool_sym(pos_q * w_ndc_q, pos_r * w_ndc_r)
    else:
        score_dense = pool_forward(pos_q)
        score_ndc = pool_forward(pos_q * w_ndc_q)

    # For RCV and Full, forward and reverse edge multisets are identical
    score_rcv = pool_forward(pos_q * chi_q)
    score_full = pool_forward(pos_q * chi_q * w_ndc_q)

    scores = {
        "dense": score_dense,
        "rcv": score_rcv,
        "ndc": score_ndc,
        "full": score_full,
    }
    diagnostics = {
        "reciprocal_count": chi_q.sum(dim=1),
        "mean_ndc_weight": w_ndc_q.mean(dim=1),
        "reciprocal_ndc_mean": (w_ndc_q * chi_q).sum(dim=1) / chi_q.sum(dim=1).clamp_min(1.0),
    }
    return scores, diagnostics


@torch.no_grad()
def score_queries_against_gallery(
    query_tokens: torch.Tensor,
    gallery_tokens: torch.Tensor,
    rho: float = 0.8,
    sigma_ndc: float = 1.0,
    gallery_block_size: int = 128,
    symmetric_unfiltered: bool = True,
    device: Optional[torch.device] = None,
    use_fp16_matmul: bool = True,
    modes: Iterable[str] = ("dense", "rcv", "ndc", "full"),
) -> Dict[str, torch.Tensor]:
    """Blocked GPU dense matching for Q queries against M gallery images.

    Args:
        query_tokens: [Q, N_q, C] already unit-normalized tokens (raw or DTF).
        gallery_tokens: [M, N_r, C] already unit-normalized tokens (raw or DTF).
        rho: Fixed-capacity Top-K ratio.
        sigma_ndc: NDC Gaussian scale.
        gallery_block_size: Number of gallery candidates scored per GPU kernel batch.
        symmetric_unfiltered: Passed to `factorial_scores_from_affinity`.
        device: Target compute device (defaults to CUDA if available).
        use_fp16_matmul: Compute Q @ G^T in fp16 on CUDA for speed (matching cast to fp32).
        modes: Subset of ('dense', 'rcv', 'ndc', 'full') to retain in output matrices.

    Returns:
        Dict mapping mode -> [Q, M] float32 score matrix on CPU.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    modes = tuple(modes)
    q_count = query_tokens.shape[0]
    g_count = gallery_tokens.shape[0]
    out = {m: torch.empty((q_count, g_count), dtype=torch.float32) for m in modes}

    mm_dtype = torch.float16 if (use_fp16_matmul and device.type == "cuda") else torch.float32

    # Keep gallery resident on GPU if it fits comfortably; otherwise stream in blocks
    gallery_on_gpu = gallery_tokens.to(device=device, dtype=mm_dtype, non_blocking=True)

    for qi in range(q_count):
        q_vec = query_tokens[qi : qi + 1].to(device=device, dtype=mm_dtype, non_blocking=True)  # [1, Nq, C]
        for g0 in range(0, g_count, gallery_block_size):
            g1 = min(g_count, g0 + gallery_block_size)
            g_blk = gallery_on_gpu[g0:g1]  # [B, Nr, C]
            # [B, Nq, Nr]
            aff = torch.matmul(q_vec.expand(g1 - g0, -1, -1), g_blk.transpose(1, 2)).float()
            scores_blk, _ = factorial_scores_from_affinity(
                aff,
                rho=rho,
                sigma_ndc=sigma_ndc,
                symmetric_unfiltered=symmetric_unfiltered,
            )
            for m in modes:
                out[m][qi, g0:g1] = scores_blk[m].cpu()

    return out


def compute_global_cosine_scores(
    query_global: torch.Tensor,
    gallery_global: torch.Tensor,
) -> torch.Tensor:
    """Compute [Q, M] cosine similarity matrix for global descriptors."""
    q = l2_normalize_safe(query_global.float())
    g = l2_normalize_safe(gallery_global.float())
    return torch.matmul(q, g.T)


def aggregate_sequence_scores(
    frame_scores: torch.Tensor,
    query_groups: list[list[int]],
    gallery_groups: Optional[list[list[int]]] = None,
) -> torch.Tensor:
    """Exact Eq. (20) arithmetic frame-score averaging for multi-frame sequences.

    Args:
        frame_scores: [Q_frames, G_frames] score matrix.
        query_groups: List of length Q_seq; each element is list of frame row indices.
        gallery_groups: Optional list of length G_seq; if None, gallery items are single images.

    Returns:
        [Q_seq, G_seq] float32 matrix.
    """
    q_seq = len(query_groups)
    if gallery_groups is None:
        g_seq = frame_scores.shape[1]
        out = torch.empty((q_seq, g_seq), dtype=torch.float32)
        for i, q_idx in enumerate(query_groups):
            out[i] = frame_scores[q_idx].mean(dim=0)
        return out

    g_seq = len(gallery_groups)
    out = torch.empty((q_seq, g_seq), dtype=torch.float32)
    for i, q_idx in enumerate(query_groups):
        row_avg = frame_scores[q_idx].mean(dim=0)
        for j, g_idx in enumerate(gallery_groups):
            out[i, j] = row_avg[g_idx].mean()
    return out
