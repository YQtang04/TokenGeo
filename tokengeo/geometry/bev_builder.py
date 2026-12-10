"""Canonical Stage-1 Geometry-Normalized Weak RGB BEV construction using frozen VGGT-1B.

Pipeline (strictly aligned with TokenGeo AAAI-27 & Rebuttal):
1. Deterministic frame selection: center reference frame + uniformly spaced views (T=1 or T=14).
2. Frozen VGGT-1B forward pass (BF16, token merging disabled) with per-frame Top-90% depth confidence.
3. Multi-frame 3D point cloud merging in common VGGT camera coordinate frame (finite filtering only).
4. Ground-plane leveling via median-centered SVD on lowest-Y 10% decile, normal oriented to +Y.
5. Robust X/Z ROI (2%-98% percentile) projected onto equal-scale 2048x2048 square canvas (highest-Y z-buffer).
6. Non-recursive 5-scale normalized Gaussian hole filling (sigma in {0.8, 1.6, 3.2, 6.4, 12.8}).
7. AREA downsample to 1024x1024 RGB BEV + compact geometric observation support mask for FoV analysis.
"""

from __future__ import annotations

import gc
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch


def ensure_vggt_importable(repo_root: Optional[Path] = None) -> None:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    third_party = repo_root / "third_party"
    if (third_party / "vggt").is_dir() and os.fspath(third_party) not in sys.path:
        sys.path.insert(0, os.fspath(third_party))


class DynamicConfVGGT(torch.nn.Module):
    """Per-frame quantile confidence filter keeping top `keep_ratio` points."""

    def __init__(self, model: torch.nn.Module, keep_ratio: float = 0.90):
        super().__init__()
        self.model = model
        self.keep_ratio = float(keep_ratio)

    def forward(self, *args, **kwargs):
        predictions = self.model(*args, **kwargs)
        conf_key = "depth_conf" if "depth_conf" in predictions else "conf"
        if conf_key not in predictions:
            return predictions
        conf = predictions[conf_key]
        if conf.ndim < 3:
            return predictions
        shape = conf.shape
        flat = conf.reshape(shape[0], shape[1], -1)
        thresh = torch.quantile(
            flat.float(), 1.0 - self.keep_ratio, dim=-1, keepdim=True
        ).to(flat.dtype)
        predictions[conf_key] = torch.where(
            flat > thresh,
            torch.full_like(flat, 100.0),
            torch.full_like(flat, -100.0),
        ).reshape(shape)
        return predictions

    def update_patch_dimensions(self, *args, **kwargs):
        if hasattr(self.model, "update_patch_dimensions"):
            return self.model.update_patch_dimensions(*args, **kwargs)


@dataclass
class BEVRenderResult:
    image_rgb: np.ndarray        # uint8 [target_size, target_size, 3]
    occupied_mask: np.ndarray    # uint8 [target_size, target_size] (0..255 raw point support density)
    support_mask: np.ndarray     # uint8 [target_size, target_size] (0 or 255 post-fill valid region)
    point_count: int
    aligned: bool
    observed_coverage: float     # fraction of pixels directly observed before Gaussian fill
    filled_coverage: float       # fraction of pixels valid after Gaussian fill
    forward_ms: float = 0.0
    render_ms: float = 0.0


def select_uniform_frames(
    all_paths: Sequence[str | os.PathLike[str]],
    frame_count: int,
    reference_mode: str = "center",
) -> Tuple[List[str], List[int]]:
    """Deterministically select `frame_count` frames from a sorted UAV image sequence.

    Args:
        all_paths: Sorted sequence of image paths for a location.
        frame_count: Number of frames to select (e.g. 1 or 14).
        reference_mode: 'center' keeps center image as index 0 (frame-ablation invariant);
                        'first' uses standard uniform linspace starting from index 0.
    """
    paths = [os.fspath(p) for p in all_paths]
    total = len(paths)
    if total == 0:
        return [], []
    if frame_count <= 0:
        raise ValueError(f"frame_count must be positive, got {frame_count}")
    if total < frame_count:
        # Deterministic repetition only if sequence is shorter than requested count
        indices = np.rint(np.linspace(0, total - 1, frame_count)).astype(int).tolist()
        return [paths[i] for i in indices], indices

    if reference_mode == "center":
        center = total // 2
        if frame_count == 1:
            indices = [center]
        else:
            uniform = np.rint(np.linspace(0, total - 1, frame_count)).astype(int).tolist()
            indices = [center]
            for idx in uniform:
                if idx not in indices:
                    indices.append(idx)
            if len(indices) < frame_count:
                extras = sorted(
                    (i for i in range(total) if i not in indices),
                    key=lambda i: (abs(i - center), i),
                )
                indices.extend(extras)
            indices = indices[:frame_count]
    elif reference_mode == "first":
        indices = np.rint(np.linspace(0, total - 1, frame_count)).astype(int).tolist()
        seen = []
        for idx in indices:
            if idx not in seen:
                seen.append(idx)
        for i in range(total):
            if len(seen) >= frame_count:
                break
            if i not in seen:
                seen.append(i)
        indices = seen[:frame_count]
    else:
        raise ValueError(f"Unsupported reference_mode: {reference_mode}")

    return [paths[i] for i in indices], indices


def rotation_from_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = source.astype(np.float64)
    target = target.astype(np.float64)
    source /= np.linalg.norm(source) + 1e-12
    target /= np.linalg.norm(target) + 1e-12
    cross = np.cross(source, target)
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    sine = float(np.linalg.norm(cross))
    if sine < 1e-8:
        if cosine > 0.0:
            return np.eye(3, dtype=np.float32)
        axis = np.cross(source, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-8:
            axis = np.cross(source, np.array([0.0, 0.0, 1.0]))
        axis /= np.linalg.norm(axis) + 1e-12
        return (2.0 * np.outer(axis, axis) - np.eye(3)).astype(np.float32)

    skew = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    rot = np.eye(3) + skew + skew @ skew * ((1.0 - cosine) / (sine * sine))
    return rot.astype(np.float32)


def align_ground_svd(points: np.ndarray) -> Tuple[np.ndarray, bool, np.ndarray]:
    """Fit dominant ground plane to lowest-Y 10% decile via median-centered SVD."""
    identity = np.eye(3, dtype=np.float32)
    if len(points) < 100:
        return points, False, identity
    y = points[:, 1]
    ground = points[y <= np.percentile(y, 10.0)]
    if len(ground) < 20:
        return points, False, identity
    centered = ground - np.median(ground, axis=0, keepdims=True)
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return points, False, identity
    normal = vh[-1]
    if normal[1] < 0.0:
        normal = -normal
    rot = rotation_from_vectors(normal, np.array([0.0, 1.0, 0.0]))
    return (points @ rot.T).astype(np.float32), True, rot


def gaussian_region_fill(
    color: np.ndarray,
    occupied: np.ndarray,
    sigmas: Sequence[float] = (0.8, 1.6, 3.2, 6.4, 12.8),
) -> Tuple[np.ndarray, np.ndarray]:
    """Non-recursive multi-scale normalized Gaussian hole filling."""
    result = color.astype(np.float32, copy=True)
    known = occupied.astype(bool, copy=True)
    src_weight = occupied.astype(np.float32)
    src_color = result * src_weight[..., None]

    for sigma in sigmas:
        s = float(sigma)
        blur_w = cv2.GaussianBlur(src_weight, (0, 0), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_CONSTANT)
        blur_c = cv2.GaussianBlur(src_color, (0, 0), sigmaX=s, sigmaY=s, borderType=cv2.BORDER_CONSTANT)
        estimate = blur_c / np.maximum(blur_w[..., None], 1e-6)
        thresh = max(1e-4, 0.02 / max(s, 1.0))
        fill = (~known) & (blur_w > thresh)
        result[fill] = estimate[fill]
        known[fill] = True

    return np.clip(result, 0.0, 255.0), known.astype(np.float32)


def render_weak_bev(
    point_groups: Iterable[np.ndarray],
    color_groups: Iterable[np.ndarray],
    target_size: int = 1024,
    roi_low: float = 2.0,
    roi_high: float = 98.0,
    splat_sigmas: Sequence[float] = (0.8, 1.6, 3.2, 6.4, 12.8),
    render_scale: int = 2,
) -> BEVRenderResult:
    """Project leveled 3D point cloud to canonical weak orthographic RGB BEV."""
    pts_list = [np.asarray(p, dtype=np.float32).reshape(-1, 3) for p in point_groups if len(p) > 0]
    col_list = [np.asarray(c, dtype=np.float32).reshape(-1, 3) for c in color_groups if len(c) > 0]
    if not pts_list:
        raise RuntimeError("Empty 3D point cloud from VGGT")

    points = np.vstack(pts_list)
    colors = np.vstack(col_list)
    finite = np.isfinite(points).all(axis=1) & np.isfinite(colors).all(axis=1)
    points, colors = points[finite], colors[finite]
    if colors.max(initial=0.0) <= 1.5:
        colors = colors * 255.0
    colors = np.clip(colors, 0.0, 255.0)
    raw_point_count = int(len(points))

    points, aligned, _ = align_ground_svd(points)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    x_low, x_high = np.percentile(x, [roi_low, roi_high])
    z_low, z_high = np.percentile(z, [roi_low, roi_high])
    keep = (x >= x_low) & (x <= x_high) & (z >= z_low) & (z <= z_high)
    x, y, z, colors = x[keep], y[keep], z[keep], colors[keep]
    if len(x) < 100:
        raise RuntimeError(f"Only {len(x)} points remain after ROI cropping")

    canvas = int(target_size * render_scale)
    padding = max(8.0, 0.02 * canvas)
    x_center = 0.5 * (float(x.min()) + float(x.max()))
    z_center = 0.5 * (float(z.min()) + float(z.max()))
    span = max(float(np.ptp(x)), float(np.ptp(z)), 1e-6)
    scale = (canvas - 2.0 * padding) / span

    u = np.rint((x - x_center) * scale + canvas / 2.0).astype(np.int32)
    v = np.rint(-(z - z_center) * scale + canvas / 2.0).astype(np.int32)
    valid = (u >= 0) & (u < canvas) & (v >= 0) & (v < canvas)
    u, v, y, colors = u[valid], v[valid], y[valid], colors[valid]

    flat_idx = v.astype(np.int64) * canvas + u.astype(np.int64)
    order = np.argsort(y, kind="stable")
    flat_sorted = flat_idx[order]
    _, rev_first = np.unique(flat_sorted[::-1], return_index=True)
    chosen = order[len(order) - 1 - rev_first]

    image = np.zeros((canvas, canvas, 3), dtype=np.float32)
    occupied = np.zeros((canvas, canvas), dtype=np.float32)
    image[v[chosen], u[chosen]] = colors[chosen]
    occupied[v[chosen], u[chosen]] = 1.0

    obs_cov = float(occupied.mean())
    filled_img, support = gaussian_region_fill(image, occupied, splat_sigmas)
    fill_cov = float(support.mean())

    # Downsample to target_size with INTER_AREA
    out_rgb = cv2.resize(filled_img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    out_rgb = np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8)
    out_occ = cv2.resize(occupied * 255.0, (target_size, target_size), interpolation=cv2.INTER_AREA)
    out_occ = np.clip(np.rint(out_occ), 0, 255).astype(np.uint8)
    out_sup = (cv2.resize(support, (target_size, target_size), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8) * 255

    return BEVRenderResult(
        image_rgb=out_rgb,
        occupied_mask=out_occ,
        support_mask=out_sup,
        point_count=raw_point_count,
        aligned=aligned,
        observed_coverage=obs_cov,
        filled_coverage=fill_cov,
    )


def preprocess_vggt_images(images_rgb: Sequence[np.ndarray]) -> Tuple[torch.Tensor, int, int]:
    """Match VGGT width=518 aspect-preserving resize (height multiple of 14, vertical crop<=518)."""
    from PIL import Image
    from torchvision import transforms as TF

    to_tensor = TF.ToTensor()
    tensors = []
    final_w, final_h = 518, 518
    for arr in images_rgb:
        img = Image.fromarray(arr, mode="RGB")
        w, h = img.size
        new_w = 518
        new_h = max(14, int(round(h * (new_w / w) / 14.0)) * 14)
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        t = to_tensor(img)
        if new_h > 518:
            y0 = (new_h - 518) // 2
            t = t[:, y0 : y0 + 518, :]
            final_h = 518
        else:
            final_h = new_h
        final_w = new_w
        tensors.append(t)
    return torch.stack(tensors, dim=0), final_w // 14, final_h // 14


class VGGTBEVGenerator:
    """High-level frozen VGGT-1B -> Weak RGB BEV engine (zero evo/open3d dependency)."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device: str = "cuda",
        keep_ratio: float = 0.90,
        target_size: int = 1024,
        roi_low: float = 2.0,
        roi_high: float = 98.0,
        splat_sigmas: Sequence[float] = (0.8, 1.6, 3.2, 6.4, 12.8),
        render_scale: int = 2,
    ):
        ensure_vggt_importable()
        from vggt.models.vggt import VGGT
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        self._pose_to_extri_intri = pose_encoding_to_extri_intri
        self._unproject_depth = unproject_depth_map_to_point_map

        self.device = torch.device(device)
        self.target_size = int(target_size)
        self.roi_low = float(roi_low)
        self.roi_high = float(roi_high)
        self.splat_sigmas = tuple(float(s) for s in splat_sigmas)
        self.render_scale = int(render_scale)

        base_model = VGGT(merging=100, vis_attn_map=False)
        state = torch.load(str(ckpt_path), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        base_model.load_state_dict(state, strict=False)
        base_model.eval().to(self.device)
        self.model = DynamicConfVGGT(base_model, keep_ratio=keep_ratio).eval()

    @torch.no_grad()
    def generate_from_paths(
        self,
        image_paths: Sequence[str | Path],
        rgb_override: Optional[List[np.ndarray]] = None,
    ) -> BEVRenderResult:
        """Run frozen VGGT-1B reconstruction on a UAV frame sequence and render weak RGB BEV."""
        import time

        if rgb_override is not None:
            raw_imgs = rgb_override
        else:
            raw_imgs = []
            for p in image_paths:
                bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f"Failed to read UAV frame: {p}")
                raw_imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        vgg_inputs, pw, ph = preprocess_vggt_images(raw_imgs)
        self.model.update_patch_dimensions(pw, ph)

        dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.amp.autocast(enabled=(self.device.type == "cuda"), dtype=dtype):
            inp_dev = vgg_inputs.to(device=self.device, dtype=dtype)
            predictions = self.model(inp_dev, image_paths=[str(p) for p in image_paths])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        forward_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        extrinsic, intrinsic = self._pose_to_extri_intri(
            predictions["pose_enc"], (vgg_inputs.shape[2], vgg_inputs.shape[3])
        )
        depth_conf_np = predictions["depth_conf"][0].detach().float().cpu().numpy()
        depth_np = predictions["depth"][0].detach().float().cpu().numpy()
        depth_np[depth_conf_np < 0.0] = np.nan

        extrinsic_np = extrinsic[0].detach().float().cpu().numpy()
        intrinsic_np = intrinsic[0].detach().float().cpu().numpy()
        world_points = self._unproject_depth(depth_np, extrinsic_np, intrinsic_np)

        vgg_np = vgg_inputs.detach().float().cpu().numpy()
        pts_list: List[np.ndarray] = []
        col_list: List[np.ndarray] = []
        for idx in range(world_points.shape[0]):
            pts = world_points[idx].reshape(-1, 3)
            valid = np.isfinite(pts).all(axis=1)
            if valid.any():
                pts_list.append(pts[valid])
                rgb_hwc = (np.transpose(vgg_np[idx], (1, 2, 0)) * 255.0).clip(0, 255).astype(np.uint8)
                col_list.append(rgb_hwc.reshape(-1, 3)[valid])

        res = render_weak_bev(
            pts_list,
            col_list,
            target_size=self.target_size,
            roi_low=self.roi_low,
            roi_high=self.roi_high,
            splat_sigmas=self.splat_sigmas,
            render_scale=self.render_scale,
        )
        res.forward_ms = forward_ms
        res.render_ms = (time.perf_counter() - t1) * 1000.0

        del vgg_inputs, inp_dev, predictions, pts_list, col_list
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return res
