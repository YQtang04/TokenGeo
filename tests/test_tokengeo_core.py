"""CPU unit tests strictly verifying TokenGeo Eq. (2)-(17), metrics, and manifest guards."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from tokengeo.datasets.manifests import is_clean_dir, list_clean_images
from tokengeo.eval.metrics import (
    compute_retrieval_metrics,
    compute_trapezoid_ap,
    paired_bootstrap_ci,
)
from tokengeo.features.preprocessing import compute_adaptive_support_crop_box, rotate_rgb
from tokengeo.matching.core import (
    aggregate_sequence_scores,
    compute_dtf,
    compute_ndc_support,
    factorial_scores_from_affinity,
    score_queries_against_gallery,
)


def test_dtf_zero_and_unit_norm():
    # Constant field must produce exact zero DTF vectors (Eq. 5)
    const_tokens = torch.ones((2, 16, 8), dtype=torch.float32) * 3.5
    dtf_const = compute_dtf(const_tokens)
    assert dtf_const.shape == (2, 16, 16)
    assert torch.allclose(dtf_const, torch.zeros_like(dtf_const), atol=1e-7)

    # Random field must produce unit-norm vectors everywhere non-degenerate
    torch.manual_seed(0)
    rand_tokens = torch.randn((2, 64, 16), dtype=torch.float32)
    dtf_rand = compute_dtf(rand_tokens)
    assert dtf_rand.shape == (2, 64, 32)
    norms = dtf_rand.norm(p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_identical_grid_perfect_score():
    # Identical DTF grids -> every token is mutual nearest neighbor with 0 displacement
    # -> RCV=1, NDC=1, alpha=1 -> dense=rcv=ndc=full=1.0 for every rho in (0, 1]
    torch.manual_seed(42)
    t = torch.randn((1, 64, 32), dtype=torch.float32)
    z = compute_dtf(t)
    aff = torch.matmul(z, z.transpose(1, 2))
    for rho in (0.2, 0.5, 0.8, 1.0):
        scores, diag = factorial_scores_from_affinity(aff, rho=rho, sigma_ndc=1.0)
        for k, v in scores.items():
            assert abs(float(v.item()) - 1.0) < 1e-5, f"{k} failed for rho={rho}: {v.item()}"
        assert abs(float(diag["reciprocal_count"].item()) - 64.0) < 1e-5
        assert abs(float(diag["mean_ndc_weight"].item()) - 1.0) < 1e-5


def test_fixed_capacity_dilution_and_rcv_symmetry():
    # Construct 4x4 grid where only 1 token matches mutually with affinity 1.0, others negative
    aff = torch.full((1, 16, 16), -0.5, dtype=torch.float32)
    aff[0, 5, 10] = 0.9
    scores, diag = factorial_scores_from_affinity(aff, rho=0.5, sigma_ndc=1.0)
    # K = round(0.5 * 16) = 8; only 1 positive mutual edge -> rcv = 0.9 / 8 (diluted by zeros!)
    assert abs(float(scores["rcv"].item()) - (0.9 / 8.0)) < 1e-5
    # Verify RCV and Full are identical when query and reference are transposed
    scores_t, _ = factorial_scores_from_affinity(aff.transpose(1, 2), rho=0.5, sigma_ndc=1.0)
    assert abs(float(scores["rcv"].item()) - float(scores_t["rcv"].item())) < 1e-6
    assert abs(float(scores["full"].item()) - float(scores_t["full"].item())) < 1e-6


def test_ndc_independent_of_rcv():
    # Pure translational shift by (+1, 0) on interior must give high NDC support even if affinities vary
    g = 6
    n = g * g
    pos = torch.arange(n)
    cols = pos % g
    rows = pos // g
    tgt_cols = (cols + 1).clamp(max=g - 1)
    mapping = (rows * g + tgt_cols).unsqueeze(0)
    sup = compute_ndc_support(mapping, g, g, sigma_ndc=1.0)
    # Interior token at (2, 2) has all 8 neighbors with identical displacement (+1, 0) -> support == 1.0
    assert abs(float(sup[0, 2 * g + 2].item()) - 1.0) < 1e-6


def test_blocked_scoring_matches_direct():
    torch.manual_seed(7)
    q = compute_dtf(torch.randn((3, 16, 8)))
    g = compute_dtf(torch.randn((5, 16, 8)))
    blocked = score_queries_against_gallery(
        q, g, rho=0.8, sigma_ndc=1.0, gallery_block_size=2,
        device=torch.device("cpu"), use_fp16_matmul=False,
    )
    for i in range(3):
        aff = torch.matmul(q[i : i + 1].expand(5, -1, -1), g.transpose(1, 2))
        direct, _ = factorial_scores_from_affinity(aff, rho=0.8, sigma_ndc=1.0)
        for k in ("dense", "rcv", "ndc", "full"):
            assert torch.allclose(blocked[k][i], direct[k], atol=1e-5)


def test_trapezoid_ap_and_retrieval_metrics():
    # Single positive at rank 1 (0-based 0) -> AP = 1.0; at rank 2 (0-based 1) -> AP = 0.25
    assert abs(compute_trapezoid_ap(np.array([0])) - 1.0) < 1e-9
    assert abs(compute_trapezoid_ap(np.array([1])) - 0.25) < 1e-9
    assert abs(compute_trapezoid_ap(np.array([3])) - 0.125) < 1e-9

    scores = np.array([
        [0.9, 0.2, 0.1],  # hit @1
        [0.1, 0.8, 0.9],  # rank 2
    ])
    summary, per_q = compute_retrieval_metrics(scores, ["A", "B"], ["A", "B", "C"])
    assert abs(summary["R@1"] - 50.0) < 1e-6
    assert abs(summary["AP"] - 62.5) < 1e-6
    ci = paired_bootstrap_ci([r["r1"] for r in per_q], n_resamples=500, seed=1)
    assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]


def test_manifest_rejects_ipynb_checkpoints():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / ".ipynb_checkpoints").mkdir()
        (root / "0001").mkdir()
        (root / "0001" / ".hidden.jpg").write_bytes(b"x")
        (root / "0001" / "img1.jpg").write_bytes(b"x")
        assert not is_clean_dir(root / ".ipynb_checkpoints")
        assert is_clean_dir(root / "0001")
        imgs = list_clean_images(root / "0001")
        assert [p.name for p in imgs] == ["img1.jpg"]


def test_adaptive_fov_and_rotation():
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    occ = np.zeros((256, 256), dtype=np.uint8)
    occ[64:192, 64:192] = 255
    y0, y1, x0, x1, ratio = compute_adaptive_support_crop_box(img, occupied_mask=occ, min_ratio=0.55)
    assert 0.54 <= ratio <= 0.65
    assert (y1 - y0) == (x1 - x0)
    rot90 = rotate_rgb(img, 90.0)
    assert rot90.shape == img.shape


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"[PASS] {name}")
    print("ALL CORE UNIT TESTS PASSED!")
