"""Frozen DINOv3 (S/16, B/16, L/16) and DINOv2 (B/14) token extraction & disk caching.

Supports:
- Native DINOv3 `.pth` OR Hugging Face `model.safetensors` (converted in-memory with exact
  weight/bias/RoPE-buffer equivalence to official `facebookresearch/dinov3`).
- Official DINOv2 `.pth` (via `timm` or `torch.hub` compatible state mapping).
- Optional last-layer Attention Value (`V`) extraction for faithful AnyLoc VLAD (C=32).
- Deterministic FP16 disk caching keyed by explicit SHA256 protocol signatures.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from tokengeo.features.preprocessing import preprocess_image_to_tensor, read_rgb_image
from tokengeo.matching.core import compute_dtf, l2_normalize_safe


def ensure_dinov3_importable(repo_root: Optional[Path] = None) -> None:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    d3_root = repo_root / "third_party" / "dinov3"
    if d3_root.is_dir() and os.fspath(d3_root) not in sys.path:
        sys.path.insert(0, os.fspath(d3_root))


def _canonicalize_hf_keys(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        ck = k[6:] if k.startswith("model.") else k
        if ck in out:
            raise ValueError(f"Duplicate canonical HF key: {ck}")
        out[ck] = v
    return out


def convert_hf_dinov3_state_dict(
    hf_state: Dict[str, torch.Tensor],
    template_state: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Exact inverse conversion from Hugging Face DINOv3 safetensors to official DINOv3 state_dict.

    Works for ViT-S/16, ViT-B/16, and ViT-L/16 (both GELU MLP and SwiGLU MLP variants).
    """
    state = _canonicalize_hf_keys(hf_state)
    output: Dict[str, torch.Tensor] = {}
    direct = {
        "cls_token": "embeddings.cls_token",
        "mask_token": "embeddings.mask_token",
        "storage_tokens": "embeddings.register_tokens",
        "patch_embed.proj.weight": "embeddings.patch_embeddings.weight",
        "patch_embed.proj.bias": "embeddings.patch_embeddings.bias",
        "norm.weight": "norm.weight",
        "norm.bias": "norm.bias",
    }

    for target, expected in template_state.items():
        if target in direct:
            tensor = state[direct[target]]
            if target == "mask_token" and tensor.ndim == 3 and expected.ndim == 2:
                tensor = tensor.squeeze(1)
        elif target == "rope_embed.periods":
            tensor = expected.clone()
        else:
            m = re.fullmatch(r"blocks\.(\d+)\.(.+)", target)
            if not m:
                raise ValueError(f"Unmapped official DINOv3 key: {target}")
            idx, tail = m.groups()
            prefix = f"layer.{idx}."
            if tail in ("attn.qkv.weight", "attn.qkv.bias"):
                kind = tail.rsplit(".", 1)[1]
                pieces = []
                for proj in ("q_proj", "k_proj", "v_proj"):
                    kname = f"{prefix}attention.{proj}.{kind}"
                    if kind == "bias" and proj == "k_proj" and kname not in state:
                        pieces.append(torch.zeros_like(state[f"{prefix}attention.q_proj.bias"]))
                    else:
                        pieces.append(state[kname])
                tensor = torch.cat(pieces, dim=0)
            elif tail == "attn.qkv.bias_mask":
                dim = expected.shape[0] // 3
                tensor = torch.ones_like(expected)
                tensor[dim : 2 * dim] = 0
            elif tail == "attn.proj.weight":
                tensor = state[f"{prefix}attention.o_proj.weight"]
            elif tail == "attn.proj.bias":
                tensor = state[f"{prefix}attention.o_proj.bias"]
            elif tail == "norm1.weight":
                tensor = state[f"{prefix}norm1.weight"]
            elif tail == "norm1.bias":
                tensor = state[f"{prefix}norm1.bias"]
            elif tail == "norm2.weight":
                tensor = state[f"{prefix}norm2.weight"]
            elif tail == "norm2.bias":
                tensor = state[f"{prefix}norm2.bias"]
            elif tail == "ls1.gamma":
                tensor = state[f"{prefix}layer_scale1.lambda1"]
            elif tail == "ls2.gamma":
                tensor = state[f"{prefix}layer_scale2.lambda1"]
            elif tail == "mlp.fc1.weight":
                tensor = state[f"{prefix}mlp.up_proj.weight"]
            elif tail == "mlp.fc1.bias":
                tensor = state[f"{prefix}mlp.up_proj.bias"]
            elif tail == "mlp.fc2.weight":
                tensor = state[f"{prefix}mlp.down_proj.weight"]
            elif tail == "mlp.fc2.bias":
                tensor = state[f"{prefix}mlp.down_proj.bias"]
            elif tail == "mlp.w12.weight":
                # SwiGLU variant if ever used (gate_proj + up_proj)
                tensor = torch.cat(
                    [state[f"{prefix}mlp.gate_proj.weight"], state[f"{prefix}mlp.up_proj.weight"]],
                    dim=0,
                )
            elif tail == "mlp.w12.bias":
                tensor = torch.cat(
                    [state[f"{prefix}mlp.gate_proj.bias"], state[f"{prefix}mlp.up_proj.bias"]],
                    dim=0,
                )
            elif tail == "mlp.w3.weight":
                tensor = state[f"{prefix}mlp.down_proj.weight"]
            elif tail == "mlp.w3.bias":
                tensor = state[f"{prefix}mlp.down_proj.bias"]
            else:
                raise ValueError(f"Unmapped DINOv3 block key: {target}")

        if tuple(tensor.shape) != tuple(expected.shape):
            raise ValueError(f"Shape mismatch for {target}: got {tuple(tensor.shape)}, expected {tuple(expected.shape)}")
        output[target] = tensor.to(dtype=expected.dtype)

    return output


class FrozenDINOBackbone(nn.Module):
    """Unified frozen DINOv3 / DINOv2 patch-token extractor."""

    SUPPORTED = ("dinov3_vits16", "dinov3_vitb16", "dinov3_vitl16", "dinov2_vitb14")

    def __init__(
        self,
        model_name: str,
        weights_path: str | Path,
        device: str = "cuda",
    ):
        super().__init__()
        if model_name not in self.SUPPORTED:
            raise ValueError(f"Unsupported backbone '{model_name}', expected one of {self.SUPPORTED}")
        self.model_name = model_name
        self.weights_path = Path(weights_path)
        self.device = torch.device(device)
        self._last_v_hook_out: Optional[torch.Tensor] = None

        if model_name.startswith("dinov3_"):
            ensure_dinov3_importable()
            from dinov3.hub import backbones as d3_backbones

            builder = getattr(d3_backbones, model_name)
            model = builder(pretrained=False)
            if self.weights_path.suffix == ".safetensors":
                from safetensors.torch import load_file

                hf_sd = load_file(str(self.weights_path), device="cpu")
                sd = convert_hf_dinov3_state_dict(hf_sd, model.state_dict())
            else:
                sd = torch.load(str(self.weights_path), map_location="cpu")
                if isinstance(sd, dict) and "model" in sd:
                    sd = sd["model"]
            missing, unexpected = model.load_state_dict(sd, strict=True)
            if missing or unexpected:
                raise RuntimeError(f"Strict load failed: missing={missing}, unexpected={unexpected}")
            self.model = model.eval().to(self.device)
            self.patch_size = 16
            self.default_img_size = 512
            self.num_prefix_tokens = 1 + int(getattr(self.model, "n_storage_tokens", 4))
            self.embed_dim = int(self.model.embed_dim)
            self._is_dinov3 = True
        else:
            # DINOv2 ViT-B/14 via timm with exact official weights
            import timm

            model = timm.create_model(
                "vit_base_patch14_dinov2.lvd142m",
                pretrained=False,
                img_size=504,
                dynamic_img_size=True,
                num_classes=0,
            )
            sd = torch.load(str(self.weights_path), map_location="cpu")
            if isinstance(sd, dict) and "model" in sd:
                sd = sd["model"]
            # Official Facebook DINOv2 checkpoints match timm's vit_base_patch14_dinov2 keys
            # except unused MIM `mask_token` and pos_embed resize (518 -> 504) if needed.
            sd.pop("mask_token", None)
            if "pos_embed" in sd and sd["pos_embed"].shape != model.pos_embed.shape:
                sd["pos_embed"] = self._interpolate_pos_embed(sd["pos_embed"], model.pos_embed.shape[1])
            model.load_state_dict(sd, strict=True)
            self.model = model.eval().to(self.device)
            self.patch_size = 14
            self.default_img_size = 504
            self.num_prefix_tokens = 1
            self.embed_dim = 768
            self._is_dinov3 = False

        for p in self.model.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _interpolate_pos_embed(pos_embed: torch.Tensor, target_len: int) -> torch.Tensor:
        cls_pos = pos_embed[:, :1]
        patch_pos = pos_embed[:, 1:]
        src_n = patch_pos.shape[1]
        tgt_n = target_len - 1
        if src_n == tgt_n:
            return pos_embed
        src_g = int(round(math.sqrt(src_n)))
        tgt_g = int(round(math.sqrt(tgt_n)))
        dim = patch_pos.shape[-1]
        patch_pos = patch_pos.reshape(1, src_g, src_g, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos.float(), size=(tgt_g, tgt_g), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, tgt_n, dim).to(pos_embed.dtype)
        return torch.cat([cls_pos, patch_pos], dim=1)

    @torch.no_grad()
    def forward_features(
        self,
        images: torch.Tensor,
        return_last_v: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Extract frozen final-layer patch tokens, CLS token, and optional last-layer V.

        Args:
            images: [B, 3, H, W] ImageNet-normalized float32 tensor.
            return_last_v: If True, also capture last-block attention Value projections for AnyLoc.

        Returns:
            dict with:
              - 'patch_tokens': [B, N, D] final-layer normalized patch tokens (before L2 norm)
              - 'patch_norm':   [B, N, D] L2-normalized patch tokens (Eq. 2)
              - 'dtf':          [B, N, 2D] L2-normalized Differential Token Field (Eq. 5)
              - 'cls_token':    [B, D] L2-normalized CLS token
              - 'global_patch': [B, D] L2-normalized mean of patch tokens (paper Global Pooling)
              - 'last_v':       optional [B, N, D] last-block attention V for patch tokens
        """
        images = images.to(self.device, non_blocking=True)
        hook_handle = None
        captured_v: List[torch.Tensor] = []

        if return_last_v:
            last_qkv = self.model.blocks[-1].attn.qkv

            def _qkv_hook(_mod, _inp, out):
                # out shape: [B, T, 3*D]
                d = out.shape[-1] // 3
                captured_v.append(out[:, :, 2 * d :].detach())

            hook_handle = last_qkv.register_forward_hook(_qkv_hook)

        try:
            with torch.cuda.amp.autocast(enabled=(self.device.type == "cuda"), dtype=torch.float16):
                if self._is_dinov3:
                    feats = self.model.forward_features(images)
                    patch_raw = feats["x_norm_patchtokens"].float()
                    cls_raw = feats["x_norm_clstoken"].float()
                else:
                    tokens = self.model.forward_features(images).float()
                    cls_raw = tokens[:, 0]
                    patch_raw = tokens[:, self.num_prefix_tokens :]
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        patch_norm = l2_normalize_safe(patch_raw)
        dtf_desc = compute_dtf(patch_raw)
        cls_norm = l2_normalize_safe(cls_raw)
        global_patch = l2_normalize_safe(patch_raw.mean(dim=1))

        out = {
            "patch_tokens": patch_raw,
            "patch_norm": patch_norm,
            "dtf": dtf_desc,
            "cls_token": cls_norm,
            "global_patch": global_patch,
        }
        if return_last_v and captured_v:
            v_all = captured_v[0].float()
            out["last_v"] = v_all[:, self.num_prefix_tokens :, :]
        return out


class ImagePathDataset(Dataset):
    """Dataset applying TokenGeo preprocessing over a list of image paths."""

    def __init__(
        self,
        image_paths: Sequence[str],
        img_size: int = 512,
        crop_black: bool = False,
        black_threshold: int = 10,
        fov_crop: float = 1.0,
        adaptive_fov: bool = False,
        occupied_mask_paths: Optional[Sequence[Optional[str]]] = None,
        support_mask_paths: Optional[Sequence[Optional[str]]] = None,
        adaptive_quantile: float = 0.85,
        adaptive_min_ratio: float = 0.55,
        angle_deg: float = 0.0,
    ):
        self.image_paths = list(image_paths)
        self.img_size = int(img_size)
        self.crop_black = bool(crop_black)
        self.black_threshold = int(black_threshold)
        self.fov_crop = float(fov_crop)
        self.adaptive_fov = bool(adaptive_fov)
        self.occupied_mask_paths = list(occupied_mask_paths) if occupied_mask_paths else None
        self.support_mask_paths = list(support_mask_paths) if support_mask_paths else None
        self.adaptive_quantile = float(adaptive_quantile)
        self.adaptive_min_ratio = float(adaptive_min_ratio)
        self.angle_deg = float(angle_deg)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        import cv2

        rgb = read_rgb_image(self.image_paths[idx])
        occ = None
        sup = None
        if self.adaptive_fov:
            if self.occupied_mask_paths and self.occupied_mask_paths[idx]:
                p = Path(self.occupied_mask_paths[idx])
                if p.is_file():
                    occ = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if self.support_mask_paths and self.support_mask_paths[idx]:
                p = Path(self.support_mask_paths[idx])
                if p.is_file():
                    sup = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        tensor = preprocess_image_to_tensor(
            rgb,
            img_size=self.img_size,
            crop_black=self.crop_black,
            black_threshold=self.black_threshold,
            fov_crop=self.fov_crop,
            adaptive_fov=self.adaptive_fov,
            occupied_mask=occ,
            support_mask=sup,
            adaptive_quantile=self.adaptive_quantile,
            adaptive_min_ratio=self.adaptive_min_ratio,
            angle_deg=self.angle_deg,
        )
        return tensor, idx


def extract_or_load_features(
    backbone: FrozenDINOBackbone,
    image_paths: Sequence[str],
    cache_dir: Optional[Path] = None,
    img_size: Optional[int] = None,
    crop_black: bool = False,
    black_threshold: int = 10,
    fov_crop: float = 1.0,
    adaptive_fov: bool = False,
    occupied_mask_paths: Optional[Sequence[Optional[str]]] = None,
    support_mask_paths: Optional[Sequence[Optional[str]]] = None,
    adaptive_quantile: float = 0.85,
    adaptive_min_ratio: float = 0.55,
    angle_deg: float = 0.0,
    batch_size: int = 32,
    num_workers: int = 4,
    return_last_v: bool = False,
    desc: str = "Extracting DINO tokens",
) -> Dict[str, torch.Tensor]:
    """Extract (or load verified cached) FP16 patch_norm, dtf, global_patch, cls_token."""
    if img_size is None:
        img_size = backbone.default_img_size

    sig_payload = {
        "model_name": backbone.model_name,
        "img_size": int(img_size),
        "crop_black": bool(crop_black),
        "black_threshold": int(black_threshold),
        "fov_crop": round(float(fov_crop), 4),
        "adaptive_fov": bool(adaptive_fov),
        "adaptive_quantile": round(float(adaptive_quantile), 4),
        "adaptive_min_ratio": round(float(adaptive_min_ratio), 4),
        "angle_deg": round(float(angle_deg), 2),
        "return_last_v": bool(return_last_v),
        "count": len(image_paths),
        "paths_sha256": hashlib.sha256("\n".join(image_paths).encode("utf-8")).hexdigest(),
    }
    sig_hash = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    keys = ["patch_norm", "dtf", "global_patch", "cls_token"]
    if return_last_v:
        keys.append("last_v")

    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        meta_path = cache_dir / f"meta_{sig_hash}.json"
        if meta_path.is_file() and all((cache_dir / f"{k}_{sig_hash}.npy").is_file() for k in keys):
            return {k: torch.from_numpy(np.load(cache_dir / f"{k}_{sig_hash}.npy")) for k in keys}

    ds = ImagePathDataset(
        image_paths=image_paths,
        img_size=img_size,
        crop_black=crop_black,
        black_threshold=black_threshold,
        fov_crop=fov_crop,
        adaptive_fov=adaptive_fov,
        occupied_mask_paths=occupied_mask_paths,
        support_mask_paths=support_mask_paths,
        adaptive_quantile=adaptive_quantile,
        adaptive_min_ratio=adaptive_min_ratio,
        angle_deg=angle_deg,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    buffers: Dict[str, List[torch.Tensor]] = {k: [] for k in keys}
    for batch_imgs, _ in tqdm(loader, desc=desc, leave=False):
        feats = backbone.forward_features(batch_imgs, return_last_v=return_last_v)
        for k in keys:
            buffers[k].append(feats[k].to(torch.float16).cpu())

    result = {k: torch.cat(buffers[k], dim=0) for k in keys}

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for k in keys:
            tmp = cache_dir / f"{k}_{sig_hash}.tmp.npy"
            dst = cache_dir / f"{k}_{sig_hash}.npy"
            np.save(tmp, result[k].numpy())
            tmp.replace(dst)
        meta_tmp = cache_dir / f"meta_{sig_hash}.tmp.json"
        meta_tmp.write_text(json.dumps(sig_payload, indent=2), encoding="utf-8")
        meta_tmp.replace(cache_dir / f"meta_{sig_hash}.json")

    return result
