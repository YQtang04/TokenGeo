"""Image preprocessing, black-border cropping, fixed FoV cropping, and
zero-shot geometry-adaptive FoV cropping for TokenGeo.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_rgb_image(path: str | Path) -> np.ndarray:
    """Read image as RGB uint8 numpy array; raises FileNotFoundError / ValueError on failure."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode image: {p}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_black_border(
    rgb: np.ndarray,
    gray_threshold: int = 10,
    min_keep_fraction: float = 0.05,
    inset_fraction: float = 0.01,
) -> np.ndarray:
    """Trim dark empty borders around rendered BEVs (paper Rebuttal A2 preprocessing)."""
    if gray_threshold < 0:
        return rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > gray_threshold
    coverage = float(mask.mean())
    if coverage < min_keep_fraction or coverage > 0.995:
        return rgb
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if inset_fraction > 0.0:
        dy = int(round((y1 - y0) * inset_fraction))
        dx = int(round((x1 - x0) * inset_fraction))
        if (y1 - y0) > 2 * dy + 16 and (x1 - x0) > 2 * dx + 16:
            y0 += dy
            y1 -= dy
            x0 += dx
            x1 -= dx
    return rgb[y0:y1, x0:x1]


def center_fov_crop(rgb: np.ndarray, fov_ratio: float) -> np.ndarray:
    """Apply symmetric center Field-of-View crop with ratio in (0, 1]."""
    if fov_ratio >= 0.9999:
        return rgb
    if not (0.1 <= fov_ratio <= 1.0):
        raise ValueError(f"fov_ratio must be in [0.1, 1.0], got {fov_ratio}")
    h, w = rgb.shape[:2]
    ch = max(16, int(round(h * fov_ratio)))
    cw = max(16, int(round(w * fov_ratio)))
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return rgb[y0 : y0 + ch, x0 : x0 + cw]


def compute_adaptive_support_crop_box(
    rgb: np.ndarray,
    occupied_mask: Optional[np.ndarray] = None,
    support_mask: Optional[np.ndarray] = None,
    min_ratio: float = 0.55,
    max_ratio: float = 1.00,
    target_density_quantile: float = 0.85,
) -> Tuple[int, int, int, int, float]:
    """Zero-shot, label-free geometry-adaptive square FoV crop from BEV support geometry.

    Motivation:
      Weak BEVs projected from oblique UAV sequences have dense, reliable 3D geometry
      near the target center and sparse/extrapolated Gaussian-blurred fringes at outer
      radii. Rather than fixing a dataset-specific magic constant (e.g. 0.55 vs 1.00),
      this estimator computes the largest centered square window (within [min_ratio, max_ratio])
      that encloses the high-confidence observed 3D footprint without including overly sparse
      boundary extrapolation.

    Returns:
        (y0, y1, x0, x1, effective_ratio)
    """
    h, w = rgb.shape[:2]
    if occupied_mask is not None:
        m = occupied_mask
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
        weights = (m.astype(np.float32) / 255.0)
    elif support_mask is not None:
        m = support_mask
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
        weights = (m > 127).astype(np.float32)
    else:
        # Fallback: non-black visual support
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        weights = (gray > 10).astype(np.float32)

    total_w = float(weights.sum())
    if total_w < 1e-6:
        return 0, h, 0, w, 1.0

    # Measure normalized radial distance (L_inf Chebyshev distance from image center)
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    yy = np.abs(np.arange(h, dtype=np.float32) - cy) / max(cy, 1.0)
    xx = np.abs(np.arange(w, dtype=np.float32) - cx) / max(cx, 1.0)
    rad = np.maximum(yy[:, None], xx[None, :]).reshape(-1)
    w_flat = weights.reshape(-1)

    order = np.argsort(rad)
    cum_w = np.cumsum(w_flat[order]) / total_w
    idx = int(np.searchsorted(cum_w, target_density_quantile))
    idx = min(idx, len(rad) - 1)
    est_ratio = float(np.clip(rad[order[idx]], min_ratio, max_ratio))

    ch = max(16, int(round(h * est_ratio)))
    cw = max(16, int(round(w * est_ratio)))
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return y0, y0 + ch, x0, x0 + cw, est_ratio


def rotate_rgb(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate RGB image counter-clockwise by `angle_deg` degrees.

    Uses exact lossless transposition for multiples of 90 degrees, and bilinear warp
    for intermediate angles (e.g. 45, 135, 225, 315) matching the 8-angle protocol.
    """
    a = float(angle_deg) % 360.0
    if abs(a) < 1e-6:
        return rgb
    if abs(a - 90.0) < 1e-6:
        return np.ascontiguousarray(np.rot90(rgb, k=1))
    if abs(a - 180.0) < 1e-6:
        return np.ascontiguousarray(np.rot90(rgb, k=2))
    if abs(a - 270.0) < 1e-6:
        return np.ascontiguousarray(np.rot90(rgb, k=3))

    h, w = rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), a, 1.0)
    return cv2.warpAffine(
        rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )


def preprocess_image_to_tensor(
    rgb: np.ndarray,
    img_size: int = 512,
    crop_black: bool = False,
    black_threshold: int = 10,
    fov_crop: float = 1.0,
    adaptive_fov: bool = False,
    occupied_mask: Optional[np.ndarray] = None,
    support_mask: Optional[np.ndarray] = None,
    adaptive_quantile: float = 0.85,
    adaptive_min_ratio: float = 0.55,
    angle_deg: float = 0.0,
) -> torch.Tensor:
    """Convert RGB uint8 image into normalized [3, img_size, img_size] float32 tensor."""
    img = rgb
    if crop_black:
        img = crop_black_border(img, gray_threshold=black_threshold)
    if adaptive_fov:
        y0, y1, x0, x1, _ = compute_adaptive_support_crop_box(
            img,
            occupied_mask=occupied_mask,
            support_mask=support_mask,
            min_ratio=adaptive_min_ratio,
            max_ratio=1.0,
            target_density_quantile=adaptive_quantile,
        )
        img = img[y0:y1, x0:x1]
    elif fov_crop < 0.9999:
        img = center_fov_crop(img, fov_crop)

    if abs(angle_deg) > 1e-6:
        img = rotate_rgb(img, angle_deg)

    resized = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()
