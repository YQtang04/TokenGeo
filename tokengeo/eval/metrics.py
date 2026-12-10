"""Standard retrieval, geographic localization, bootstrap CI, and audit metrics."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def sha256_file(path: Path | str, chunk_size: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def compute_trapezoid_ap(ranks_0based: np.ndarray) -> float:
    """Standard University-1652 / Market-1501 trapezoid Average Precision.

    For a single positive at 1-based rank r:
      - r == 1 -> AP = 1.0
      - r > 1  -> AP = 0.5 * (1/r + 1/(r-1)) ? Wait: verify exact U1652 CMC/AP formula!
    """
    n_good = len(ranks_0based)
    if n_good == 0:
        return 0.0
    ap = 0.0
    d_recall = 1.0 / n_good
    for i, rank in enumerate(ranks_0based):
        if rank == 0:
            old_precision = 1.0
        else:
            old_precision = float(i) / float(rank)
        precision = float(i + 1) / float(rank + 1)
        ap += d_recall * 0.5 * (old_precision + precision)
    return float(ap)


def compute_standard_ap(ranks_0based: np.ndarray) -> float:
    """Standard step-wise Average Precision (mean of Precision@k at positive ranks)."""
    n_good = len(ranks_0based)
    if n_good == 0:
        return 0.0
    precisions = [(i + 1.0) / (float(r) + 1.0) for i, r in enumerate(ranks_0based)]
    return float(np.mean(precisions))


def compute_retrieval_metrics(
    scores: np.ndarray,
    query_labels: Sequence[str],
    gallery_labels: Sequence[str],
    positive_sets: Optional[Sequence[set[str]]] = None,
    gallery_ids: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, float], List[Dict]]:
    """Compute R@1, R@5, R@10, R@1%, Trapezoid AP (U1652 standard), and Standard AP.

    Uses stable descending sort (`argsort(-row, kind='mergesort')`) so ties break
    deterministically by smallest gallery index.

    Args:
        scores: [Q, M] float score matrix.
        query_labels: Length-Q location IDs (used when `positive_sets` is None).
        gallery_labels: Length-M location IDs (or tile IDs).
        positive_sets: Optional length-Q list of sets of positive gallery_ids (for UAV-VisLoc).
        gallery_ids: Optional length-M gallery item IDs when `positive_sets` is given.

    Returns:
        (summary_metrics_dict, per_query_rows)
    """
    scores = np.asarray(scores, dtype=np.float64)
    q_count, g_count = scores.shape
    if len(query_labels) != q_count:
        raise ValueError(f"Query label count {len(query_labels)} != score rows {q_count}")
    if len(gallery_labels) != g_count:
        raise ValueError(f"Gallery label count {len(gallery_labels)} != score cols {g_count}")

    g_arr = np.asarray(gallery_ids if (positive_sets is not None and gallery_ids is not None) else gallery_labels)
    top1p = max(1, int(round(0.01 * g_count)))

    r1_list, r5_list, r10_list, r1p_list = [], [], [], []
    trap_ap_list, std_ap_list = [], []
    per_query: List[Dict] = []

    for qi in range(q_count):
        order = np.argsort(-scores[qi], kind="mergesort")
        ordered_ids = g_arr[order]
        if positive_sets is not None:
            pos_set = positive_sets[qi]
            is_pos = np.array([gid in pos_set for gid in ordered_ids], dtype=bool)
        else:
            q_lbl = query_labels[qi]
            is_pos = ordered_ids == q_lbl

        pos_ranks = np.flatnonzero(is_pos)
        if len(pos_ranks) == 0:
            raise ValueError(f"Query index {qi} ({query_labels[qi]}) has 0 positives in gallery!")

        first_rank = int(pos_ranks[0])
        r1 = float(first_rank < 1)
        r5 = float(first_rank < 5)
        r10 = float(first_rank < 10)
        r1p = float(first_rank < top1p)
        t_ap = compute_trapezoid_ap(pos_ranks)
        s_ap = compute_standard_ap(pos_ranks)

        r1_list.append(r1)
        r5_list.append(r5)
        r10_list.append(r10)
        r1p_list.append(r1p)
        trap_ap_list.append(t_ap)
        std_ap_list.append(s_ap)

        per_query.append({
            "query_idx": qi,
            "query_label": str(query_labels[qi]),
            "top1_gallery_idx": int(order[0]),
            "top1_gallery_id": str(ordered_ids[0]),
            "top1_score": float(scores[qi, order[0]]),
            "first_pos_rank": first_rank + 1,  # 1-based
            "num_positives": int(len(pos_ranks)),
            "r1": r1,
            "r5": r5,
            "r10": r10,
            "ap": t_ap,
            "ap_standard": s_ap,
        })

    summary = {
        "num_queries": int(q_count),
        "num_gallery": int(g_count),
        "R@1": float(np.mean(r1_list) * 100.0),
        "R@5": float(np.mean(r5_list) * 100.0),
        "R@10": float(np.mean(r10_list) * 100.0),
        "R@1p": float(np.mean(r1p_list) * 100.0),
        "AP": float(np.mean(trap_ap_list) * 100.0),
        "AP_standard": float(np.mean(std_ap_list) * 100.0),
        "hits_at_1": int(sum(r1_list)),
    }
    return summary, per_query


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Optional[Sequence[float]] = None,
    n_resamples: int = 10000,
    seed: int = 20261024,
    scale: float = 100.0,
) -> Dict[str, float]:
    """Compute 95% percentile bootstrap CI for mean(a) and optionally mean(a - b)."""
    a = np.asarray(values_a, dtype=np.float64) * scale
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_a = a[idx].mean(axis=1)
    res = {
        "mean": float(a.mean()),
        "ci95_low": float(np.percentile(boot_a, 2.5)),
        "ci95_high": float(np.percentile(boot_a, 97.5)),
        "std": float(boot_a.std(ddof=1)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }
    if values_b is not None:
        b = np.asarray(values_b, dtype=np.float64) * scale
        if len(b) != n:
            raise ValueError("Paired bootstrap arrays must have equal length")
        diff = a - b
        boot_diff = diff[idx].mean(axis=1)
        res["diff_mean"] = float(diff.mean())
        res["diff_ci95_low"] = float(np.percentile(boot_diff, 2.5))
        res["diff_ci95_high"] = float(np.percentile(boot_diff, 97.5))
    return res


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters on WGS84 spherical approximation."""
    r = 6378137.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return float(2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a))))


def compute_visloc_geo_metrics(distances_m: Sequence[float]) -> Dict[str, float]:
    """Compute UAV-VisLoc Dis@1 mean/median/P90 and thresholded SR@25/50/100/500m."""
    d = np.asarray(distances_m, dtype=np.float64)
    return {
        "Dis@1_mean_m": float(np.mean(d)),
        "Dis@1_median_m": float(np.median(d)),
        "Dis@1_p90_m": float(np.percentile(d, 90.0)),
        "Dis@1_max_m": float(np.max(d)),
        "SR@25m": float(np.mean(d <= 25.0) * 100.0),
        "SR@50m": float(np.mean(d <= 50.0) * 100.0),
        "SR@100m": float(np.mean(d <= 100.0) * 100.0),
        "SR@500m": float(np.mean(d <= 500.0) * 100.0),
    }
