#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

# KineGS changes: Copyright (c) 2026 KineGS contributors. See LICENSE.
# FastGS portions: Copyright (c) 2025 fastgs. See licenses/FastGS-MIT.txt.
# The upstream 3DGS notice above refers to licenses/Gaussian-Splatting.md in this release.
# See LICENSES.md for the scope of each license.
# pytorch-ssim portion: Copyright Evan Su, 2017. See licenses/Pytorch-SSIM-MIT.txt.

"""Standalone KineGS Core Engine (`kinegs.core`).

KineGS training engine using the bundled CUDA extensions
`diff_gaussian_rasterization_kinegs`, `simple_knn`, and `fused_ssim`.
- Zero-Render Densification/Pruning Gating via the Spatiotemporal Dual Triangle
  Inequality & Bayesian Laplace-Smoothed 3D Trajectory Straightness eta_3D.
- Clone/Split Admission (eta_2D vs 1 - eta_2D) + AM-GM Self-Thresholding
  + Radiative Peak-Retention Pruning Score.
- Golden-Ratio Omnidirectional Coprime Camera Schedule (S_phi).
- Momentum-Preserving In-Place Soft Opacity Reset & Aligned Score-Ranked Culling.
- Gradient-Preserving Optimizer/Densify Ordering & Exact Window-Divisor Accumulation.
- Quaternion Hemisphere-Aligned Coherent Window-Midpoint Secant Flow with Real Render Accounting.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import struct
from tempfile import NamedTemporaryFile
import time
from typing import Callable, Iterable, NamedTuple
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch
from torch import nn
import torch.nn.functional as F

# Training uses the KineGS extension with raw parameters. Held-out metrics use
# the bundled FastGS reference forward through GaussianRasterizer.
from diff_gaussian_rasterization_kinegs import (
    GaussianRasterizationSettings, GaussianRasterizer, KineGSRasterizer, backward_raw_accum, rasterize_raw,
)
from fused_ssim import fused_ssim
from simple_knn._C import distCUDA2

C0_SH = 0.28209479177387814


# ---------------------------------------------------------------------------
# 1. Configuration & Mathematical Primitives
# ---------------------------------------------------------------------------

@dataclass
class KineGSConfig:
    iterations: int = 5000
    sh_degree: int = 3
    resolution: int = -1            # Matches upstream FastGS (-1: rescale width >1600 to 1600, else 1x)
    llffhold: int = 8
    seed: int = 0
    position_lr_init: float = 0.00022
    position_lr_final: float = 0.0000016
    opacity_lr: float = 0.05
    scaling_lr: float = 0.012
    rotation_lr: float = 0.0024
    lowfeature_lr: float = 0.0040
    highfeature_lr: float = 0.015
    grad_thresh: float = 0.0002
    grad_abs_thresh: float = 0.0004
    dense: float = 0.001
    lambda_dssim: float = 0.2
    mult: float = 0.5
    sh_upgrade_ratios: tuple[float, float, float] = (0.04, 0.09, 0.14)
    freeze_ratio: float = 0.55
    reset_ratio: float = 0.28
    batch4_ratio: float = 0.84
    batch8_ratio: float = 0.94
    jump_period: int = 120


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.log(x / (1.0 - x))


def align_quaternion_hemisphere(q: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Resolve antipodal quaternion ambiguity (q ~ -q) relative to reference q_ref."""
    dots = (q * ref).sum(dim=-1, keepdim=True)
    return torch.where(dots < 0.0, -q, q)


def build_rotation(r: torch.Tensor) -> torch.Tensor:
    norm = torch.sqrt((r * r).sum(dim=1, keepdim=True)).clamp(min=1e-12)
    q = r / norm
    R = torch.zeros((q.size(0), 3, 3), device=r.device, dtype=r.dtype)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - w * z)
    R[:, 0, 2] = 2.0 * (x * z + w * y)
    R[:, 1, 0] = 2.0 * (x * y + w * z)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - w * x)
    R[:, 2, 0] = 2.0 * (x * z - w * y)
    R[:, 2, 1] = 2.0 * (y * z + w * x)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def golden_ratio_stride(n_views: int) -> int:
    if n_views <= 2:
        return 1
    phi_conj = (math.sqrt(5.0) - 1.0) / 2.0
    target = max(1, int(round(phi_conj * n_views)))
    for delta in range(n_views):
        for cand in (target + delta, target - delta):
            if 1 <= cand < n_views and math.gcd(cand, n_views) == 1:
                return cand
    return 1


# ---------------------------------------------------------------------------
# 2. Standalone COLMAP (Bin/Txt) & PLY Scene Loader
# ---------------------------------------------------------------------------

class PointCloud(NamedTuple):
    points: np.ndarray
    colors: np.ndarray
    normals: np.ndarray


class KineGSCamera:
    """Camera with cached projection parameters and CUDA transforms."""

    def __init__(
        self,
        uid: int,
        colmap_id: int,
        R: np.ndarray,
        T: np.ndarray,
        FoVx: float,
        FoVy: float,
        image: torch.Tensor,
        image_name: str,
        data_device: str = 'cpu',
    ) -> None:
        self.uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = float(FoVx)
        self.FoVy = float(FoVy)
        self.tanfovx = math.tan(self.FoVx * 0.5)
        self.tanfovy = math.tan(self.FoVy * 0.5)
        self.image_name = image_name
        self.original_image = image.clamp(0.0, 1.0).to(data_device)
        self.image_height = int(self.original_image.shape[1])
        self.image_width = int(self.original_image.shape[2])

        w2v = _get_world2view2(R, T)
        proj = _get_projection_matrix(0.01, 100.0, self.FoVx, self.FoVy)
        self.world_view_transform = torch.tensor(w2v, device='cuda', dtype=torch.float32).transpose(0, 1)
        self.projection_matrix = proj.to(device='cuda', dtype=torch.float32).transpose(0, 1)
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]


def _qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    return np.array([
        [
            1.0 - 2.0 * qvec[2] ** 2 - 2.0 * qvec[3] ** 2,
            2.0 * qvec[1] * qvec[2] - 2.0 * qvec[0] * qvec[3],
            2.0 * qvec[3] * qvec[1] + 2.0 * qvec[0] * qvec[2],
        ],
        [
            2.0 * qvec[1] * qvec[2] + 2.0 * qvec[0] * qvec[3],
            1.0 - 2.0 * qvec[1] ** 2 - 2.0 * qvec[3] ** 2,
            2.0 * qvec[2] * qvec[3] - 2.0 * qvec[0] * qvec[1],
        ],
        [
            2.0 * qvec[3] * qvec[1] - 2.0 * qvec[0] * qvec[2],
            2.0 * qvec[2] * qvec[3] + 2.0 * qvec[0] * qvec[1],
            1.0 - 2.0 * qvec[1] ** 2 - 2.0 * qvec[2] ** 2,
        ],
    ])


# Camera projection helpers follow FastGS utils/graphics_utils.py and original 3DGS.
def _get_world2view2(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    Rt = np.zeros((4, 4), dtype=np.float32)
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return Rt


def _get_projection_matrix(znear: float, zfar: float, fovX: float, fovY: float) -> torch.Tensor:
    top = math.tan(fovY * 0.5) * znear
    bottom = -top
    right = math.tan(fovX * 0.5) * znear
    left = -right
    P = torch.zeros(4, 4, dtype=torch.float32)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def _focal2fov(focal: float, pixels: float) -> float:
    return 2.0 * math.atan(pixels / (2.0 * focal))


def _read_colmap_cameras_bin(path: Path) -> dict[int, tuple[str, int, int, np.ndarray]]:
    model_map = {
        0: ('SIMPLE_PINHOLE', 3),
        1: ('PINHOLE', 4),
        2: ('SIMPLE_RADIAL', 4),
        3: ('RADIAL', 5),
        4: ('OPENCV', 8),
    }
    cameras = {}
    with open(path, 'rb') as f:
        num_cameras = struct.unpack('<Q', f.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack('<iiQQ', f.read(24))
            model_name, num_params = model_map[model_id]
            params = np.array(struct.unpack('<' + 'd' * num_params, f.read(8 * num_params)), dtype=np.float64)
            cameras[cam_id] = (model_name, int(width), int(height), params)
    return cameras


def _read_colmap_cameras_txt(path: Path) -> dict[int, tuple[str, int, int, np.ndarray]]:
    cameras = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            elems = line.split()
            cam_id = int(elems[0])
            model_name = elems[1]
            width, height = int(elems[2]), int(elems[3])
            params = np.array([float(x) for x in elems[4:]], dtype=np.float64)
            cameras[cam_id] = (model_name, width, height, params)
    return cameras


def _read_colmap_images_bin(path: Path) -> list[tuple[int, np.ndarray, np.ndarray, int, str]]:
    images = []
    with open(path, 'rb') as f:
        num_images = struct.unpack('<Q', f.read(8))[0]
        for _ in range(num_images):
            props = struct.unpack('<idddddddi', f.read(64))
            img_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            cam_id = int(props[8])
            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch == b'\x00':
                    break
                name_bytes.extend(ch)
            img_name = name_bytes.decode('utf-8')
            num_pts2d = struct.unpack('<Q', f.read(8))[0]
            f.seek(24 * num_pts2d, 1)
            images.append((img_id, qvec, tvec, cam_id, img_name))
    return images


def _read_colmap_images_txt(path: Path) -> list[tuple[int, np.ndarray, np.ndarray, int, str]]:
    images = []
    with open(path, 'r', encoding='utf-8') as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            elems = line.split()
            img_id = int(elems[0])
            qvec = np.array([float(x) for x in elems[1:5]], dtype=np.float64)
            tvec = np.array([float(x) for x in elems[5:8]], dtype=np.float64)
            cam_id = int(elems[8])
            img_name = elems[9]
            f.readline()  # Skip 2D points line
            images.append((img_id, qvec, tvec, cam_id, img_name))
    return images


def _fetch_point_cloud(sparse_dir: Path) -> PointCloud:
    ply_path = sparse_dir / 'points3D.ply'
    if ply_path.is_file():
        plydata = PlyData.read(str(ply_path))
        v = plydata['vertex']
        pts = np.vstack([v['x'], v['y'], v['z']]).T.astype(np.float32)
        cols = (np.vstack([v['red'], v['green'], v['blue']]).T / 255.0).astype(np.float32)
        norms = np.vstack([v['nx'], v['ny'], v['nz']]).T.astype(np.float32) if 'nx' in v else np.zeros_like(pts)
        return PointCloud(points=pts, colors=cols, normals=norms)

    bin_path = sparse_dir / 'points3D.bin'
    if bin_path.is_file():
        with open(bin_path, 'rb') as f:
            num_pts = struct.unpack('<Q', f.read(8))[0]
            pts = np.empty((num_pts, 3), dtype=np.float32)
            cols = np.empty((num_pts, 3), dtype=np.float32)
            for idx in range(num_pts):
                props = struct.unpack('<QdddBBBd', f.read(43))
                pts[idx] = props[1:4]
                cols[idx] = np.array(props[4:7], dtype=np.float32) / 255.0
                track_len = struct.unpack('<Q', f.read(8))[0]
                f.seek(8 * track_len, 1)
        return PointCloud(points=pts, colors=cols, normals=np.zeros_like(pts))

    txt_path = sparse_dir / 'points3D.txt'
    if txt_path.is_file():
        pts_list, cols_list = [], []
        with open(txt_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                elems = line.split()
                pts_list.append([float(x) for x in elems[1:4]])
                cols_list.append([float(x) / 255.0 for x in elems[4:7]])
        pts = np.asarray(pts_list, dtype=np.float32)
        cols = np.asarray(cols_list, dtype=np.float32)
        return PointCloud(points=pts, colors=cols, normals=np.zeros_like(pts))

    raise FileNotFoundError(f'No points3D.(ply|bin|txt) found in {sparse_dir}')


def image_to_rgb_tensor(img_or_arr: Image.Image | np.ndarray, target_size: tuple[int, int] | None = None) -> torch.Tensor:
    """Convert PIL Image or numpy array to [3, H, W] float32 tensor in [0, 1].
    Handles grayscale (repeats to 3 channels) and RGBA (alpha channel dropped, raw RGB kept).
    Parity note: upstream FastGS `loadCam` tests `shape[1] == 4` (image height), so its alpha mask is never
    applied and DTU RGBA images are trained/evaluated on raw RGB with full background. We match that exactly.
    """
    if isinstance(img_or_arr, Image.Image):
        if target_size is not None and target_size != img_or_arr.size:
            img_or_arr = img_or_arr.resize(target_size)
        arr = np.asarray(img_or_arr, dtype=np.float32) / 255.0
    else:
        arr = np.asarray(img_or_arr, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] >= 4:
        arr = arr[:, :, :3]
    else:
        arr = arr[:, :, :3]
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).to(torch.float32)


def load_colmap_scene(
    scene_dir: Path,
    *,
    resolution: int = -1,
    llffhold: int = 8,
    data_device: str = 'cpu',
) -> tuple[list[KineGSCamera], list[KineGSCamera], float, PointCloud]:
    """Load COLMAP sparse/0 scene (bin or txt, read-only on datasets)."""
    scene_dir = Path(scene_dir).resolve()
    sparse = scene_dir / 'sparse' / '0'
    if (sparse / 'cameras.bin').is_file() and (sparse / 'images.bin').is_file():
        intrinsics = _read_colmap_cameras_bin(sparse / 'cameras.bin')
        extrinsics = _read_colmap_images_bin(sparse / 'images.bin')
    elif (sparse / 'cameras.txt').is_file() and (sparse / 'images.txt').is_file():
        intrinsics = _read_colmap_cameras_txt(sparse / 'cameras.txt')
        extrinsics = _read_colmap_images_txt(sparse / 'images.txt')
    else:
        raise FileNotFoundError(f'Missing cameras/images COLMAP files in {sparse}')

    # Match upstream FastGS sorting by basename stem (`os.path.basename(...).split(".")[0]`)
    ordered = sorted(extrinsics, key=lambda x: Path(x[4]).name.split('.')[0])

    fit_ext = [item for idx, item in enumerate(ordered) if idx % llffhold != 0]
    eval_ext = [item for idx, item in enumerate(ordered) if idx % llffhold == 0]

    def build_cameras(ext_list: list) -> tuple[list[KineGSCamera], list[np.ndarray]]:
        cams = []
        centers = []
        for uid, (_, qvec, tvec, cam_id, raw_name) in enumerate(ext_list):
            model_name, width, height, params = intrinsics[cam_id]
            R = np.transpose(_qvec2rotmat(qvec))
            T = np.array(tvec, dtype=np.float64)
            if model_name == 'SIMPLE_PINHOLE':
                fx = float(params[0])
                fovx, fovy = _focal2fov(fx, width), _focal2fov(fx, height)
            elif model_name == 'PINHOLE':
                fx, fy = float(params[0]), float(params[1])
                fovx, fovy = _focal2fov(fx, width), _focal2fov(fy, height)
            else:
                raise RuntimeError(f'Unsupported COLMAP camera model: {model_name}')

            base_name = Path(raw_name).name
            img_path = scene_dir / 'images' / base_name
            with Image.open(img_path) as pil_img:
                orig_w, orig_h = pil_img.size
                if resolution in (1, 2, 4, 8):
                    res_w = max(1, round(orig_w / float(resolution)))
                    res_h = max(1, round(orig_h / float(resolution)))
                elif resolution == -1:
                    scale = (orig_w / 1600.0) if orig_w > 1600 else 1.0
                    res_w = max(1, int(orig_w / scale))
                    res_h = max(1, int(orig_h / scale))
                else:
                    scale = orig_w / float(resolution)
                    res_w = max(1, int(orig_w / scale))
                    res_h = max(1, int(orig_h / scale))
                tensor_img = image_to_rgb_tensor(pil_img, (res_w, res_h))

            cams.append(
                KineGSCamera(
                    uid=uid,
                    colmap_id=cam_id,
                    R=R,
                    T=T,
                    FoVx=fovx,
                    FoVy=fovy,
                    image=tensor_img,
                    image_name=base_name,
                    data_device=data_device,
                )
            )
            w2c = _get_world2view2(R, T)
            c2w = np.linalg.inv(w2c)
            centers.append(c2w[:3, 3:4])
        return cams, centers

    train_cams, train_centers = build_cameras(fit_ext)
    eval_cams, _ = build_cameras(eval_ext)

    pts_mat = np.hstack(train_centers)
    center = np.mean(pts_mat, axis=1, keepdims=True)
    extent = float(np.max(np.linalg.norm(pts_mat - center, axis=0)) * 1.1)
    pcd = _fetch_point_cloud(sparse)
    return train_cams, eval_cams, extent, pcd


# ---------------------------------------------------------------------------
# 3. Standalone KineGS Rasterizer & Standard Image Evaluator
# ---------------------------------------------------------------------------

# Adapted from FastGS utils/loss_utils.py with the pytorch-ssim contribution
# by Evan Su (2017). See licenses/Pytorch-SSIM-MIT.txt.
def _window11_ssim(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Exact replica of upstream FastGS/utils/loss_utils.py window-11 Gaussian SSIM."""
    window_size = 11
    channel = img1.size(-3)
    sigma = 1.5
    coords = torch.arange(window_size, dtype=img1.dtype, device=img1.device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w2d = (g.unsqueeze(1) @ g.unsqueeze(0)).unsqueeze(0).unsqueeze(0).expand(channel, 1, window_size, window_size).contiguous()
    mu1 = F.conv2d(img1, w2d, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, w2d, padding=window_size // 2, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, w2d, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, w2d, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, w2d, padding=window_size // 2, groups=channel) - mu1_mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim_map.mean().item())


def _save_chw_png(tensor_chw: torch.Tensor, path: Path, *, compress_level: int = 1) -> torch.Tensor:
    """Quantize [3, H, W] float [0,1] tensor to uint8 PNG and return the quantized [3, H, W] float tensor."""
    arr = torch.clamp(tensor_chw, 0.0, 1.0).mul(255.0).add_(0.5).floor().clamp(0.0, 255.0).to(torch.uint8)
    Image.fromarray(arr.permute(1, 2, 0).cpu().numpy(), mode='RGB').save(str(path), compress_level=compress_level)
    return arr.to(torch.float32) / 255.0


def _raster_settings(
    camera: KineGSCamera, model: KineGSModel, bg_color: torch.Tensor, mult: float,
) -> GaussianRasterizationSettings:
    return GaussianRasterizationSettings(
        image_height=camera.image_height,
        image_width=camera.image_width,
        tanfovx=camera.tanfovx,
        tanfovy=camera.tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=camera.world_view_transform,
        projmatrix=camera.full_proj_transform,
        sh_degree=model.active_sh_degree,
        campos=camera.camera_center,
        mult=mult,
    )


def render_kinegs(
    camera: KineGSCamera,
    model: KineGSModel,
    bg_color: torch.Tensor,
    mult: float = 0.5,
    *,
    rasterizer_factory: Callable[..., GaussianRasterizer] = GaussianRasterizer,
    means2d: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if means2d is None:
        n_pts = int(model._xyz.shape[0])
        screenspace_points = torch.zeros((n_pts, 4), dtype=model._xyz.dtype, requires_grad=True, device='cuda')
    else:
        screenspace_points = means2d

    settings = _raster_settings(camera, model, bg_color, mult)
    rasterizer = rasterizer_factory(raster_settings=settings)
    rendered_image, radii = rasterizer(
        means3D=model._xyz,
        means2D=screenspace_points,
        dc=model._features_dc,
        shs=model._features_rest,
        opacities=model.get_opacity,
        scales=model.get_scaling,
        rotations=model.get_rotation,
    )
    return {
        'render': rendered_image,
        'viewspace_points': screenspace_points,
        'radii': radii,
    }


@torch.no_grad()
def evaluate_kinegs(
    model: KineGSModel,
    cameras: list[KineGSCamera],
    bg_color: torch.Tensor,
    mult: float = 0.5,
    *,
    save_renders_dir: Path | None = None,
    save_gt: bool = False,
    png_compress_level: int = 1,
    lpips_fn=None,
) -> dict:
    """Evaluate camera views cleanly using both float metrics and uint8 PNG quantized metrics (PSNR/SSIM/LPIPS)."""
    if save_renders_dir is not None:
        save_renders_dir = Path(save_renders_dir)
        renders_sub = save_renders_dir / 'renders'
        gt_sub = save_renders_dir / 'gt'
        manifest_path = save_renders_dir / 'manifest.json'
        renders_sub.mkdir(parents=True, exist_ok=True)
        # A partially exported set must not look like a completed evaluation.
        manifest_path.unlink(missing_ok=True)
        if save_gt:
            gt_sub.mkdir(parents=True, exist_ok=True)

    psnrs_u8, ssims_win11, lpipss, psnrs_f32, ssims_fused, l1s, per_view = [], [], [], [], [], [], []
    manifest = []
    empty_means2d = bg_color.new_empty(0)
    for idx, cam in enumerate(cameras):
        render = render_kinegs(cam, model, bg_color, mult, means2d=empty_means2d)
        pred_f32 = torch.clamp(render['render'], 0.0, 1.0)
        gt_f32 = torch.clamp(cam.original_image.cuda(), 0.0, 1.0)

        mse_f32 = float(((pred_f32 - gt_f32) ** 2).mean().item())
        psnr_f32 = -10.0 * math.log10(max(mse_f32, 1e-10))
        ssim_fus = float(fused_ssim(pred_f32.unsqueeze(0), gt_f32.unsqueeze(0), train=False).item())
        l1 = float((pred_f32 - gt_f32).abs().mean().item())

        # Standard PNG uint8 quantized evaluation matching official 3DGS / FastGS metrics.py
        if save_renders_dir is not None:
            fname = f'{idx:05d}.png'
            pred_u8 = _save_chw_png(pred_f32, renders_sub / fname, compress_level=png_compress_level)
            if save_gt:
                gt_u8 = _save_chw_png(gt_f32, gt_sub / fname, compress_level=png_compress_level)
            else:
                gt_u8 = gt_f32.mul(255.0).add(0.5).floor().clamp(0.0, 255.0).div(255.0)
            manifest.append({'index': idx, 'file': fname, 'camera': cam.image_name})
        else:
            pred_u8 = pred_f32.mul(255.0).add(0.5).floor().clamp(0.0, 255.0).div(255.0)
            gt_u8 = gt_f32.mul(255.0).add(0.5).floor().clamp(0.0, 255.0).div(255.0)

        mse_u8 = float(((pred_u8 - gt_u8) ** 2).mean().item())
        psnr_u8 = -10.0 * math.log10(max(mse_u8, 1e-10))
        ssim_w11 = _window11_ssim(pred_u8.unsqueeze(0), gt_u8.unsqueeze(0))

        lp_val = None
        if lpips_fn is not None:
            lp_val = float(lpips_fn(pred_u8.unsqueeze(0), gt_u8.unsqueeze(0)).item())
            lpipss.append(lp_val)

        psnrs_u8.append(psnr_u8)
        ssims_win11.append(ssim_w11)
        psnrs_f32.append(psnr_f32)
        ssims_fused.append(ssim_fus)
        l1s.append(l1)
        entry = {
            'camera': cam.image_name,
            'psnr': round(psnr_u8, 4),
            'ssim': round(ssim_w11, 6),
            'psnr_f32': round(psnr_f32, 4),
            'ssim_fused': round(ssim_fus, 6),
            'l1': round(l1, 6),
        }
        if lp_val is not None:
            entry['lpips'] = round(lp_val, 6)
        per_view.append(entry)

    if save_renders_dir is not None:
        expected = {item['file'] for item in manifest}
        for directory, keep in ((renders_sub, expected), (gt_sub, expected if save_gt else set())):
            if directory.is_dir():
                for path in directory.glob('*.png'):
                    if re.fullmatch(r'[0-9]{5,}\.png', path.name) and path.name not in keep and path.is_file():
                        path.unlink()
        temp_path = None
        try:
            with NamedTemporaryFile(mode='w', dir=save_renders_dir, encoding='utf-8', delete=False) as temp:
                temp_path = Path(temp.name)
                json.dump(manifest, temp, ensure_ascii=False, indent=2)
            temp_path.replace(manifest_path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    res = {
        'count': len(cameras),
        'mean_psnr': round(float(np.mean(psnrs_u8)), 4),
        'mean_ssim': round(float(np.mean(ssims_win11)), 6),
        'mean_psnr_f32': round(float(np.mean(psnrs_f32)), 4),
        'mean_ssim_fused': round(float(np.mean(ssims_fused)), 6),
        'mean_l1': round(float(np.mean(l1s)), 6),
        'min_psnr': round(float(np.min(psnrs_u8)), 4),
        'p10_psnr': round(float(np.percentile(psnrs_u8, 10)), 4),
        'per_view': per_view,
    }
    if lpipss:
        res['mean_lpips'] = round(float(np.mean(lpipss)), 6)
    return res


# ---------------------------------------------------------------------------
# 4. Standalone First-Principles KineGS Model
# ---------------------------------------------------------------------------

# Inherited Gaussian model setup and optimizer helpers follow FastGS
# scene/gaussian_model.py and original 3DGS. See LICENSES.md.
class KineGSModel:
    """Streamlined 3D Gaussian Model with built-in 3D Kinematic Trajectory Gate & Secant Flow."""

    def __init__(self, max_sh_degree: int = 3) -> None:
        self.active_sh_degree = 0
        self.max_sh_degree = max_sh_degree
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.xyz_gradient_accum_abs = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer: torch.optim.Adam | None = None
        self.shoptimizer: torch.optim.Adam | None = None
        self.spatial_lr_scale = 1.0

        # 3D Kinematic & Radiative Trajectory Anchors + Sample Tick Counter
        self.anchor_xyz = torch.empty(0)
        self.prev_xyz = torch.empty(0)
        self.path_accum = torch.empty(0)
        self.tracker_ticks = torch.empty(0, dtype=torch.int32)
        self.anchor_op = torch.empty(0)
        self.peak_op = torch.empty(0)

    @property
    def num_points(self) -> int:
        return int(self._xyz.shape[0])

    @property
    def get_scaling(self) -> torch.Tensor:
        return torch.exp(self._scaling)

    @property
    def get_rotation(self) -> torch.Tensor:
        return F.normalize(self._rotation, dim=1)

    @property
    def get_opacity(self) -> torch.Tensor:
        return torch.sigmoid(self._opacity)

    def oneup_sh_degree(self) -> None:
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd: PointCloud, spatial_lr_scale: float, cfg: KineGSConfig) -> None:
        self.spatial_lr_scale = float(spatial_lr_scale)
        pts = torch.tensor(np.ascontiguousarray(pcd.points, dtype=np.float32), dtype=torch.float32, device='cuda')
        cols = torch.tensor(np.ascontiguousarray(pcd.colors, dtype=np.float32), dtype=torch.float32, device='cuda')
        fused_color = (cols - 0.5) / C0_SH

        n_sh = (self.max_sh_degree + 1) ** 2
        features = torch.zeros((pts.shape[0], 3, n_sh), dtype=torch.float32, device='cuda')
        features[:, :3, 0] = fused_color

        dist2 = torch.clamp_min(distCUDA2(pts), 1e-7)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((pts.shape[0], 4), dtype=torch.float32, device='cuda')
        rots[:, 0] = 1.0
        opacities = inverse_sigmoid(0.1 * torch.ones((pts.shape[0], 1), dtype=torch.float32, device='cuda'))

        self._xyz = nn.Parameter(pts.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

        n = pts.shape[0]
        self.max_radii2D = torch.zeros(n, dtype=torch.float32, device='cuda')
        self.xyz_gradient_accum = torch.zeros((n, 1), dtype=torch.float32, device='cuda')
        self.xyz_gradient_accum_abs = torch.zeros((n, 1), dtype=torch.float32, device='cuda')
        self.denom = torch.zeros((n, 1), dtype=torch.float32, device='cuda')

        # Initialize 3D kinematic & radiative trajectory anchors
        xyz_init = self._xyz.detach().clone()
        self.anchor_xyz = xyz_init.clone()
        self.prev_xyz = xyz_init.clone()
        self.path_accum = torch.zeros(n, dtype=torch.float32, device='cuda')
        self.tracker_ticks = torch.zeros(n, dtype=torch.int32, device='cuda')
        op_init = self.get_opacity.detach().squeeze(-1).clone()
        self.anchor_op = op_init.clone()
        self.peak_op = op_init.clone()

        param_groups = [
            {'params': [self._xyz], 'lr': cfg.position_lr_init * self.spatial_lr_scale, 'name': 'xyz'},
            {'params': [self._features_dc], 'lr': cfg.lowfeature_lr, 'name': 'f_dc'},
            {'params': [self._opacity], 'lr': cfg.opacity_lr, 'name': 'opacity'},
            {'params': [self._scaling], 'lr': cfg.scaling_lr, 'name': 'scaling'},
            {'params': [self._rotation], 'lr': cfg.rotation_lr, 'name': 'rotation'},
        ]
        sh_groups = [{'params': [self._features_rest], 'lr': cfg.highfeature_lr / 20.0, 'name': 'f_rest'}]
        self.optimizer = torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)
        self.shoptimizer = torch.optim.Adam(sh_groups, lr=0.0, eps=1e-15)

        self._lr_init = cfg.position_lr_init * self.spatial_lr_scale
        self._lr_final = cfg.position_lr_final * self.spatial_lr_scale
        self._lr_max_steps = max(1, cfg.iterations)

    def init_cuda_optimizer_state(self) -> None:
        """Pre-allocate FP32 parameter state with BF16 Adam moments."""
        for opt in (self.optimizer, self.shoptimizer):
            for group in opt.param_groups:
                p = group['params'][0]
                if not p.is_contiguous():
                    p.data = p.data.contiguous()
                opt.state[p] = {
                    'step': torch.tensor(0.0, dtype=torch.float32),
                    'exp_avg': torch.zeros_like(p, dtype=torch.bfloat16, memory_format=torch.contiguous_format),
                    'exp_avg_sq': torch.zeros_like(p, dtype=torch.bfloat16, memory_format=torch.contiguous_format),
                }

    @torch.no_grad()
    def reorder_morton(self, morton_codes_fn, bounds: tuple[float, ...]) -> None:
        """Spatially reorder all per-Gaussian parameters, optimizer states, and kinematic trackers by 30-bit Morton code."""
        n = self.num_points
        if n <= 1:
            return
        codes = morton_codes_fn(
            self._xyz, *bounds,
        )
        perm = torch.argsort(codes)
        optimizable = {}
        for opt in (self.optimizer, self.shoptimizer):
            for group in opt.param_groups:
                old_param = group['params'][0]
                state = opt.state.get(old_param, None)
                new_param = nn.Parameter(old_param.data[perm].contiguous().requires_grad_(True))
                if state is not None:
                    state['exp_avg'] = state['exp_avg'][perm].contiguous()
                    state['exp_avg_sq'] = state['exp_avg_sq'][perm].contiguous()
                    del opt.state[old_param]
                    opt.state[new_param] = state
                group['params'][0] = new_param
                optimizable[group['name']] = new_param

        self._xyz = optimizable['xyz']
        self._features_dc = optimizable['f_dc']
        self._features_rest = optimizable['f_rest']
        self._opacity = optimizable['opacity']
        self._scaling = optimizable['scaling']
        self._rotation = optimizable['rotation']

        self.xyz_gradient_accum = self.xyz_gradient_accum[perm].contiguous()
        self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[perm].contiguous()
        self.denom = self.denom[perm].contiguous()
        self.max_radii2D = self.max_radii2D[perm].contiguous()
        self.anchor_xyz = self.anchor_xyz[perm].contiguous()
        self.prev_xyz = self.prev_xyz[perm].contiguous()
        self.path_accum = self.path_accum[perm].contiguous()
        self.tracker_ticks = self.tracker_ticks[perm].contiguous()
        self.anchor_op = self.anchor_op[perm].contiguous()
        self.peak_op = self.peak_op[perm].contiguous()

    def update_learning_rate(self, iteration: int) -> float:
        t = min(max(iteration / float(self._lr_max_steps), 0.0), 1.0)
        lr = math.exp(math.log(self._lr_init) * (1.0 - t) + math.log(self._lr_final) * t)
        for group in self.optimizer.param_groups:
            if group['name'] == 'xyz':
                group['lr'] = lr
                break
        return lr

    @torch.no_grad()
    def step_trajectory_tracker(self) -> None:
        cur_xyz = self._xyz.detach()
        self.path_accum.add_(torch.norm(cur_xyz - self.prev_xyz, dim=1))
        self.prev_xyz.copy_(cur_xyz)
        self.tracker_ticks.add_(1)
        cur_op = self.get_opacity.detach().squeeze(-1)
        self.anchor_op.copy_(torch.minimum(self.anchor_op, cur_op))
        self.peak_op.copy_(torch.maximum(self.peak_op, cur_op))

    @torch.no_grad()
    def compute_dual_triangle_physical_scores(
        self,
        iteration: int,
        reset_iter: int,
        extent: float,
        cfg: KineGSConfig,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """First-Principles Zero-Weight Dual Triangle-Inequality, Radiative-Retention & AM-GM Score:
        - v_cov(i) = V_i / max(V) in [0, 1]
        - eta_2D(i) = ||sum g_2D|| / (sum ||g_abs|| + eps) in [0, 1]
        - tilde_eta_2D(i) = (1 - eta_2D) for split candidates and eta_2D for clone candidates
        - eta_3D(i) = (||Delta x_i|| + 0.5*r_geom) / (path_i + r_geom) for ticks >= 2, else 0.5 prior
        - eta_alpha(i) = alpha_i(t) / peak_alpha_i(t) in (0, 1]
        - S_adm(i) = v_cov(i) * alpha_i * tilde_eta_2D(i) * eta_3D(i) (AM-GM self-thresholded;
          large-footprint outer splits are handled cleanly via bounded 15% transfer in redistribute_far_splits)
        - S_prn(i) = (1 - alpha_i) * (1 - eta_alpha(i) * tilde_eta_2D(i) * eta_3D(i)) in [0, 1]
        """
        n = self.num_points
        denom_raw = self.denom.squeeze(-1)
        grad_vars = torch.norm(self.xyz_gradient_accum / self.denom.clamp(min=1.0), dim=-1).nan_to_num_(0.0)
        grads_abs = torch.norm(self.xyz_gradient_accum_abs / self.denom.clamp(min=1.0), dim=-1).nan_to_num_(0.0)

        max_s = torch.max(self.get_scaling.detach(), dim=1).values
        clone_q = (max_s <= cfg.dense * extent) & (grad_vars >= cfg.grad_thresh)
        split_q = (max_s > cfg.dense * extent) & (grads_abs >= cfg.grad_abs_thresh)
        cand_q = clone_q | split_q

        v_cov = denom_raw / denom_raw.max().clamp(min=1.0)
        alpha = self.get_opacity.detach().squeeze(-1).clamp(0.0, 1.0)
        cur_peak = torch.maximum(self.peak_op, alpha)
        eta_alpha = torch.clamp((alpha + 1e-7) / (cur_peak + 1e-7), 0.0, 1.0)

        eta_2d = torch.clamp(grad_vars / (grads_abs + 1e-8), 0.0, 1.0)
        tilde_eta_2d = torch.where(split_q, 1.0 - eta_2d, eta_2d)

        xyz = self._xyz.detach()
        disp_net = torch.norm(xyz - self.anchor_xyz, dim=1)
        path = self.path_accum + torch.norm(xyz - self.prev_xyz, dim=1)
        r_geom = torch.exp(self._scaling.detach().mean(dim=1)).clamp(min=1e-7)
        eta_3d_obs = torch.clamp((disp_net + 0.5 * r_geom) / (path + r_geom), 0.0, 1.0)
        eta_3d = torch.where(self.tracker_ticks >= 2, eta_3d_obs, torch.full_like(eta_3d_obs, 0.5))

        s_adm = v_cov * alpha * tilde_eta_2d * eta_3d
        s_prn = (1.0 - alpha) * (1.0 - eta_alpha * tilde_eta_2d * eta_3d)

        metric_mask = torch.zeros(n, device='cuda', dtype=torch.bool)
        cand_idx = torch.nonzero(cand_q, as_tuple=False).squeeze(-1)
        if cand_idx.numel() > 0:
            s_cand = s_adm[cand_idx].clamp(min=1e-8)
            thresh = torch.exp(torch.log(s_cand).mean()) if iteration <= reset_iter else s_cand.mean()
            admit_local = s_cand > thresh
            if not bool(admit_local.any().item()):
                admit_local[torch.argmax(s_cand)] = True
            metric_mask[cand_idx[admit_local]] = True

        s_min, s_max = torch.min(s_prn), torch.max(s_prn)
        pruning_score = (s_prn - s_min) / (s_max - s_min + 1e-7)
        return metric_mask, pruning_score

    # The tensor and optimizer-state splice follows FastGS scene/gaussian_model.py.
    def _cat_tensors_to_optimizer(self, tensors_dict: dict[str, torch.Tensor]) -> dict[str, nn.Parameter]:
        optimizable = {}
        for opt in (self.optimizer, self.shoptimizer):
            for group in opt.param_groups:
                ext = tensors_dict[group['name']]
                old_param = group['params'][0]
                state = opt.state.get(old_param, None)
                new_param = nn.Parameter(torch.cat((old_param, ext), dim=0).requires_grad_(True))
                if state is not None:
                    state['exp_avg'] = torch.cat((state['exp_avg'], state['exp_avg'].new_zeros(ext.shape)), dim=0)
                    state['exp_avg_sq'] = torch.cat((state['exp_avg_sq'], state['exp_avg_sq'].new_zeros(ext.shape)), dim=0)
                    del opt.state[old_param]
                    opt.state[new_param] = state
                group['params'][0] = new_param
                optimizable[group['name']] = new_param
        return optimizable

    def _append_gaussians(
        self,
        new_xyz: torch.Tensor,
        new_f_dc: torch.Tensor,
        new_f_rest: torch.Tensor,
        new_opacity: torch.Tensor,
        new_scaling: torch.Tensor,
        new_rotation: torch.Tensor,
        *,
        reset_grad_stats: bool = True,
    ) -> None:
        opt_tensors = self._cat_tensors_to_optimizer({
            'xyz': new_xyz,
            'f_dc': new_f_dc,
            'f_rest': new_f_rest,
            'opacity': new_opacity,
            'scaling': new_scaling,
            'rotation': new_rotation,
        })
        self._xyz = opt_tensors['xyz']
        self._features_dc = opt_tensors['f_dc']
        self._features_rest = opt_tensors['f_rest']
        self._opacity = opt_tensors['opacity']
        self._scaling = opt_tensors['scaling']
        self._rotation = opt_tensors['rotation']

        n_new = int(new_xyz.shape[0])
        n_tot = self.num_points
        self.max_radii2D = torch.cat((self.max_radii2D, self.max_radii2D.new_zeros(n_new)), dim=0)
        if reset_grad_stats:
            self.xyz_gradient_accum = torch.zeros((n_tot, 1), dtype=torch.float32, device='cuda')
            self.xyz_gradient_accum_abs = torch.zeros((n_tot, 1), dtype=torch.float32, device='cuda')
            self.denom = torch.zeros((n_tot, 1), dtype=torch.float32, device='cuda')
        else:
            z_col = torch.zeros((n_new, 1), dtype=torch.float32, device='cuda')
            self.xyz_gradient_accum = torch.cat((self.xyz_gradient_accum, z_col), dim=0)
            self.xyz_gradient_accum_abs = torch.cat((self.xyz_gradient_accum_abs, z_col.clone()), dim=0)
            self.denom = torch.cat((self.denom, z_col.clone()), dim=0)

        xyz_b = new_xyz.detach().clone()
        self.anchor_xyz = torch.cat((self.anchor_xyz, xyz_b), dim=0)
        self.prev_xyz = torch.cat((self.prev_xyz, xyz_b.clone()), dim=0)
        self.path_accum = torch.cat((self.path_accum, torch.zeros(n_new, dtype=torch.float32, device='cuda')), dim=0)
        self.tracker_ticks = torch.cat((self.tracker_ticks, torch.zeros(n_new, dtype=torch.int32, device='cuda')), dim=0)
        op_b = torch.sigmoid(new_opacity.detach()).squeeze(-1).clone()
        self.anchor_op = torch.cat((self.anchor_op, op_b), dim=0)
        self.peak_op = torch.cat((self.peak_op, op_b.clone()), dim=0)

    def prune_points(self, mask: torch.Tensor) -> None:
        keep = ~mask
        optimizable = {}
        for opt in (self.optimizer, self.shoptimizer):
            for group in opt.param_groups:
                old_param = group['params'][0]
                state = opt.state.get(old_param, None)
                new_param = nn.Parameter(old_param[keep].requires_grad_(True))
                if state is not None:
                    state['exp_avg'] = state['exp_avg'][keep]
                    state['exp_avg_sq'] = state['exp_avg_sq'][keep]
                    del opt.state[old_param]
                    opt.state[new_param] = state
                group['params'][0] = new_param
                optimizable[group['name']] = new_param

        self._xyz = optimizable['xyz']
        self._features_dc = optimizable['f_dc']
        self._features_rest = optimizable['f_rest']
        self._opacity = optimizable['opacity']
        self._scaling = optimizable['scaling']
        self._rotation = optimizable['rotation']

        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.xyz_gradient_accum_abs = self.xyz_gradient_accum_abs[keep]
        self.denom = self.denom[keep]
        self.max_radii2D = self.max_radii2D[keep]

        self.anchor_xyz = self.anchor_xyz[keep]
        self.prev_xyz = self.prev_xyz[keep]
        self.path_accum = self.path_accum[keep]
        self.tracker_ticks = self.tracker_ticks[keep]
        self.anchor_op = self.anchor_op[keep]
        self.peak_op = self.peak_op[keep]

    def _split_child_geometry(self, selection: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        parent_scales = self.get_scaling[selection]
        stds = parent_scales.repeat(2, 1)
        samples = torch.normal(mean=torch.zeros((stds.size(0), 3), device='cuda'), std=stds)
        rotations = build_rotation(self._rotation[selection]).repeat(2, 1, 1)
        positions = torch.bmm(rotations, samples.unsqueeze(-1)).squeeze(-1) + self._xyz[selection].repeat(2, 1)
        scales = torch.log(self.get_scaling[selection].repeat(2, 1) / 1.6)
        return positions, scales

    @torch.no_grad()
    def densify_and_prune(
        self,
        *,
        max_screen_size: int | None,
        min_opacity: float,
        extent: float,
        cfg: KineGSConfig,
        metric_mask: torch.Tensor,
        pruning_score: torch.Tensor,
        clamp_opacity_08: bool,
        preserve_grad_stats: bool = False,
    ) -> int:
        """Densify clone/split candidates and prune with strictly index-aligned pruning_score."""
        assert pruning_score.shape[0] == self.num_points, 'pruning_score length mismatch before densify'
        aligned_scores = pruning_score.detach().clone()
        is_newborn = torch.zeros(self.num_points, dtype=torch.bool, device='cuda')

        grad_vars = (self.xyz_gradient_accum / self.denom.clamp(min=1.0)).nan_to_num_(0.0)
        grads_abs = (self.xyz_gradient_accum_abs / self.denom.clamp(min=1.0)).nan_to_num_(0.0)

        max_s = torch.max(self.get_scaling, dim=1).values
        all_clones = (max_s <= cfg.dense * extent) & (torch.norm(grad_vars, dim=-1) >= cfg.grad_thresh)
        all_splits = (max_s > cfg.dense * extent) & (torch.norm(grads_abs, dim=-1) >= cfg.grad_abs_thresh)

        # 1. Clone small migrating Gaussians and keep aligned_scores & is_newborn aligned
        clone_sel = metric_mask & all_clones
        has_clones = bool(clone_sel.any().item())
        if has_clones:
            n_clone = int(clone_sel.sum().item())
            self._append_gaussians(
                self._xyz[clone_sel],
                self._features_dc[clone_sel],
                self._features_rest[clone_sel],
                self._opacity[clone_sel],
                self._scaling[clone_sel],
                self._rotation[clone_sel],
                reset_grad_stats=(not preserve_grad_stats),
            )
            aligned_scores = torch.cat((aligned_scores, aligned_scores[clone_sel]), dim=0)
            is_newborn = torch.cat((is_newborn, torch.ones(n_clone, dtype=torch.bool, device='cuda')), dim=0)

        # 2. Split large sub-pixel edge Gaussians (N=2) and keep aligned_scores & is_newborn aligned after parent deletion
        n_after_clone = self.num_points
        split_sel = torch.zeros(n_after_clone, dtype=torch.bool, device='cuda')
        split_mask = metric_mask & all_splits
        split_sel[: split_mask.shape[0]] = split_mask
        has_splits = bool(split_sel.any().item())
        if has_splits:
            n_split = int(split_sel.sum().item())
            new_xyz, new_scaling = self._split_child_geometry(split_sel)
            self._append_gaussians(
                new_xyz,
                self._features_dc[split_sel].repeat(2, 1, 1),
                self._features_rest[split_sel].repeat(2, 1, 1),
                self._opacity[split_sel].repeat(2, 1),
                new_scaling,
                self._rotation[split_sel].repeat(2, 1),
                reset_grad_stats=(not preserve_grad_stats),
            )
            aligned_scores = torch.cat((aligned_scores, aligned_scores[split_sel].repeat(2)), dim=0)
            is_newborn = torch.cat((is_newborn, torch.ones(2 * n_split, dtype=torch.bool, device='cuda')), dim=0)
            prune_parents = torch.cat(
                (split_sel, torch.zeros(2 * n_split, device='cuda', dtype=torch.bool))
            )
            self.prune_points(prune_parents)
            aligned_scores = aligned_scores[~prune_parents]
            is_newborn = is_newborn[~prune_parents]
        assert aligned_scores.shape[0] == self.num_points, 'pruning_score alignment invariant violated'
        assert is_newborn.shape[0] == self.num_points, 'is_newborn alignment invariant violated'

        # 3. Aligned, Foreground- & Background-Safe Bad-Point Culling Strictly Within Candidate Mask:
        #    (a) Deterministically remove dead points below `min_opacity` (alpha < 0.005).
        #    (b) Never cull newborn clone/split children in the very step they are born (`~is_newborn`),
        #        and only cull oversized points whose opacity has decayed below 0.10 (below post-reset 0.14 clamp).
        op_now = self.get_opacity.detach().squeeze(-1)
        dead_mask = op_now < min_opacity
        oversized_mask = torch.zeros_like(dead_mask)
        veil_mask = torch.zeros_like(dead_mask)
        if max_screen_size is not None:
            big_vs = (self.max_radii2D > max_screen_size) & (op_now < 0.15)
            big_ws = (self.get_scaling.detach().max(dim=1).values > 0.1 * extent) & (op_now < 0.25)
            oversized_mask = (big_vs | big_ws) & (~dead_mask) & (~is_newborn)
            veil_mask = (self.max_radii2D > 128.0) & (op_now < 0.18) & ~dead_mask & ~is_newborn
            oversized_mask = oversized_mask & ~veil_mask

        final_prune = dead_mask | veil_mask
        over_idx = torch.nonzero(oversized_mask, as_tuple=False).squeeze(-1)
        if over_idx.numel() > 0:
            k_over = max(1, int(round(0.5 * over_idx.numel())))
            worst_over = torch.topk(aligned_scores[over_idx], k=k_over, largest=True).indices
            final_prune[over_idx[worst_over]] = True
        veils_pruned = int(veil_mask.sum().item())
        if bool(final_prune.any().item()):
            self.prune_points(final_prune)

        # Keep existing radii available through this prune pass, then start the next statistics window.
        if (has_clones or has_splits) and not preserve_grad_stats:
            self.max_radii2D.zero_()

        if clamp_opacity_08:
            # In-place clamp to logit(0.80) = 1.386294 without wiping Adam exp_avg_sq!
            self._opacity.data.clamp_(max=1.38629436)
        return veils_pruned

    @torch.no_grad()
    def soft_reset_opacity(self) -> None:
        """In-place soft opacity clamp to alpha <= 0.14 preserving Adam second moment and resetting radiative peak."""
        self._opacity.data.clamp_(max=-1.81529)
        for group in self.optimizer.param_groups:
            if group['name'] == 'opacity':
                st = self.optimizer.state.get(group['params'][0], None)
                if st is not None and 'exp_avg' in st:
                    st['exp_avg'].zero_()
        op_post = self.get_opacity.detach().squeeze(-1).clone()
        self.anchor_op.copy_(op_post)
        self.peak_op.copy_(op_post)

    @torch.no_grad()
    def compact_and_recycle_postfreeze(
        self,
        *,
        dead_op_thresh: float = 0.02,
        max_reloc_frac: float = 0.10,
        recycle_ratio: float = 0.50,
        split_scale_div: float = 1.45,
        axis_offset_mult: float = 0.35,
    ) -> tuple[int, int]:
        """Recycle half of post-freeze opacity-drained dead splats onto top-gradient edges and prune the rest."""
        n_curr = self.num_points
        if n_curr <= 1:
            return 0, 0
        op_now = self.get_opacity.detach().squeeze(-1)
        dead_mask = op_now < dead_op_thresh
        dead_idx = torch.nonzero(dead_mask, as_tuple=False).squeeze(-1)
        if dead_idx.numel() == 0:
            return 0, 0

        order = torch.argsort(op_now[dead_idx])
        dead_sorted = dead_idx[order]
        n_total_dead = int(dead_sorted.numel())
        k_cap = max(1, int(round(n_curr * max_reloc_frac)))
        n_recycle = min(k_cap, int(round(n_total_dead * recycle_ratio)))
        rec_idx = dead_sorted[:n_recycle]
        prune_idx = dead_sorted[n_recycle:]

        n_reloc = 0
        if n_recycle > 0:
            grads_abs = torch.norm(self.xyz_gradient_accum_abs / self.denom.clamp(min=1.0), dim=-1).nan_to_num_(0.0)
            elig = (~dead_mask) & (self.denom.squeeze(-1) >= 2.0) & (op_now >= 0.10)
            elig_idx = torch.nonzero(elig, as_tuple=False).squeeze(-1)
            k = min(n_recycle, int(elig_idx.numel()))
            if k > 0:
                score = grads_abs[elig_idx] * self.max_radii2D[elig_idx].clamp(min=1.0, max=64.0).sqrt()
                target_idx = elig_idx[torch.topk(score, k=k, largest=True).indices]
                slot_idx = rec_idx[:k]

                op_old = op_now[target_idx].clamp(1e-4, 1.0 - 1e-4)
                op_new = (1.0 - torch.sqrt(1.0 - op_old)).clamp(1e-4, 1.0 - 1e-4)
                new_logit = torch.log(op_new / (1.0 - op_new)).unsqueeze(-1)

                scales = torch.exp(self._scaling.data[target_idx])
                max_s, max_axis = scales.max(dim=1)
                rot_m = build_rotation(self._rotation.data[target_idx])
                principal_dir = torch.gather(rot_m, dim=2, index=max_axis.view(k, 1, 1).expand(k, 3, 1)).squeeze(-1)
                offset = principal_dir * (axis_offset_mult * max_s).unsqueeze(-1)
                new_log_scale = self._scaling.data[target_idx] - math.log(split_scale_div)

                parent_xyz = self._xyz.data[target_idx].clone()
                self._xyz.data[target_idx] = parent_xyz - offset
                self._xyz.data[slot_idx] = parent_xyz + offset
                self._scaling.data[target_idx] = new_log_scale
                self._scaling.data[slot_idx] = new_log_scale
                self._opacity.data[target_idx] = new_logit
                self._opacity.data[slot_idx] = new_logit
                self._features_dc.data[slot_idx] = self._features_dc.data[target_idx]
                self._features_rest.data[slot_idx] = self._features_rest.data[target_idx]
                self._rotation.data[slot_idx] = self._rotation.data[target_idx]

                for opt in (self.optimizer, self.shoptimizer):
                    for group in opt.param_groups:
                        p = group['params'][0]
                        st = opt.state.get(p)
                        if st is None:
                            continue
                        st['exp_avg'][slot_idx] = 0.0
                        st['exp_avg_sq'][slot_idx] = 0.0
                        st['exp_avg'][target_idx] = 0.0
                n_reloc = k

        n_pruned = 0
        if prune_idx.numel() > 0:
            p_mask = torch.zeros(self.num_points, dtype=torch.bool, device='cuda')
            p_mask[prune_idx] = True
            self.prune_points(p_mask)
            n_pruned = int(prune_idx.numel())
        return n_reloc, n_pruned

    def get_snapshot(self) -> dict[str, torch.Tensor]:
        return {
            'xyz': self._xyz.detach().clone(),
            'f_dc': self._features_dc.detach().clone(),
            'f_rest': self._features_rest.detach().clone(),
            'opacity': self._opacity.detach().clone(),
            'scaling': self._scaling.detach().clone(),
            'rotation': self._rotation.detach().clone(),
        }

    @torch.no_grad()
    def set_snapshot(self, snap: dict[str, torch.Tensor]) -> None:
        self._xyz.data.copy_(snap['xyz'])
        self._features_dc.data.copy_(snap['f_dc'])
        self._features_rest.data.copy_(snap['f_rest'])
        self._opacity.data.copy_(snap['opacity'])
        self._scaling.data.copy_(snap['scaling'])
        self._rotation.data.copy_(F.normalize(snap['rotation'], dim=1))

    def capture_checkpoint(self, iteration: int) -> dict:
        return {
            'iteration': int(iteration),
            'active_sh_degree': int(self.active_sh_degree),
            'max_sh_degree': int(self.max_sh_degree),
            'spatial_lr_scale': float(self.spatial_lr_scale),
            'xyz': self._xyz.detach().cpu(),
            'f_dc': self._features_dc.detach().cpu(),
            'f_rest': self._features_rest.detach().cpu(),
            'opacity': self._opacity.detach().cpu(),
            'scaling': self._scaling.detach().cpu(),
            'rotation': self._rotation.detach().cpu(),
            'optimizer': self.optimizer.state_dict() if self.optimizer is not None else None,
            'shoptimizer': self.shoptimizer.state_dict() if self.shoptimizer is not None else None,
        }

    def save_ply(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        attrs = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        attrs += [f'f_dc_{i}' for i in range(f_dc.shape[1])]
        attrs += [f'f_rest_{i}' for i in range(f_rest.shape[1])]
        attrs += ['opacity']
        attrs += [f'scale_{i}' for i in range(scale.shape[1])]
        attrs += [f'rot_{i}' for i in range(rotation.shape[1])]

        elements = np.empty(xyz.shape[0], dtype=[(a, 'f4') for a in attrs])
        full = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, full))
        PlyData([PlyElement.describe(elements, 'vertex')]).write(str(path))


# ---------------------------------------------------------------------------
# 5. Quaternion-Aligned Secant Trajectory Flow & Exact-Divisor Training Loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def step_secant_flow(
    model: KineGSModel,
    prev_epoch_mean: dict[str, torch.Tensor] | None,
    curr_epoch_mean: dict[str, torch.Tensor],
    check_cams: list[KineGSCamera],
    bg_color: torch.Tensor,
    mult: float,
    *,
    means2d: torch.Tensor | None = None,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Apply quaternion-aligned coherent window-midpoint secant flow and return exact guard render count."""
    raw_backup = model.get_snapshot()
    raw_backup['rotation'] = F.normalize(raw_backup['rotation'], dim=1)
    curr_aligned = dict(curr_epoch_mean)
    curr_aligned['rotation'] = align_quaternion_hemisphere(
        F.normalize(curr_epoch_mean['rotation'], dim=1), raw_backup['rotation']
    )

    n_guards = max(1, len(check_cams))
    w_guard = 1.0 / float(n_guards + 1)
    guard_renders = 0

    def check_loss() -> float:
        nonlocal guard_renders
        tot = 0.0
        for c in check_cams:
            guard_renders += 1
            img = torch.clamp(
                render_kinegs(
                    c, model, bg_color, mult, rasterizer_factory=KineGSRasterizer, means2d=means2d
                )['render'],
                0.0,
                1.0,
            )
            gt = c.original_image if c.original_image.is_cuda else c.original_image.cuda()
            tot += float((img - gt).abs().mean().item())
        return tot / n_guards

    loss_raw = check_loss()
    if prev_epoch_mean is None:
        cand_init = {k: (1.0 - w_guard) * raw_backup[k] + w_guard * curr_aligned[k] for k in curr_aligned}
        cand_init['rotation'] = F.normalize(cand_init['rotation'], dim=1)
        model.set_snapshot(cand_init)
        loss_b = check_loss()
        if loss_b <= loss_raw:
            return (
                {
                    'accepted_gamma': round(w_guard, 4),
                    'mode': 'init_swa',
                    'guard_renders': guard_renders,
                    'loss_before': round(loss_raw, 6),
                    'loss_after': round(loss_b, 6),
                },
                curr_aligned,
            )
        model.set_snapshot(raw_backup)
        return (
            {
                'accepted_gamma': -1.0,
                'mode': 'keep_raw_init',
                'guard_renders': guard_renders,
                'loss_before': round(loss_raw, 6),
                'loss_after': round(loss_raw, 6),
            },
            curr_aligned,
        )

    prev_aligned = dict(prev_epoch_mean)
    prev_aligned['rotation'] = align_quaternion_hemisphere(
        F.normalize(prev_epoch_mean['rotation'], dim=1), raw_backup['rotation']
    )

    v_sec = curr_aligned['xyz'] - prev_aligned['xyz']
    v_rec = raw_backup['xyz'] - curr_aligned['xyz']
    cos_coh = (v_sec * v_rec).sum(dim=1, keepdim=True) / (
        torch.norm(v_sec, dim=1, keepdim=True).clamp(min=1e-8) * torch.norm(v_rec, dim=1, keepdim=True).clamp(min=1e-8)
    )

    kappa = torch.clamp(cos_coh, 0.0, 1.0)
    gamma_i = 0.5 * (kappa ** 2)
    beta_i = w_guard * (1.0 - kappa)

    cand_hetero = {}
    next_ref = {}
    for k in curr_aligned:
        sec_k = curr_aligned[k] - prev_aligned[k]
        g_k = gamma_i.unsqueeze(-1) if raw_backup[k].ndim == 3 else gamma_i
        b_k = beta_i.unsqueeze(-1) if raw_backup[k].ndim == 3 else beta_i
        cand_hetero[k] = (1.0 - b_k) * raw_backup[k] + b_k * curr_aligned[k] + g_k * sec_k
        next_ref[k] = curr_aligned[k] + 0.5 * g_k * sec_k
    cand_hetero['rotation'] = F.normalize(cand_hetero['rotation'], dim=1)
    next_ref['rotation'] = F.normalize(next_ref['rotation'], dim=1)

    model.set_snapshot(cand_hetero)
    loss_h = check_loss()
    if loss_h <= loss_raw:
        return (
            {
                'accepted_gamma': round(float(gamma_i.mean().item()), 4),
                'mode': 'secant_jump',
                'guard_renders': guard_renders,
                'loss_before': round(loss_raw, 6),
                'loss_after': round(loss_h, 6),
            },
            next_ref,
        )

    cand_swa = {k: (1.0 - w_guard) * raw_backup[k] + w_guard * curr_aligned[k] for k in curr_aligned}
    cand_swa['rotation'] = F.normalize(cand_swa['rotation'], dim=1)
    model.set_snapshot(cand_swa)
    loss_swa = check_loss()
    if loss_swa <= loss_raw:
        return (
            {
                'accepted_gamma': 0.0,
                'mode': 'fallback_swa',
                'guard_renders': guard_renders,
                'loss_before': round(loss_raw, 6),
                'loss_after': round(loss_swa, 6),
            },
            curr_aligned,
        )

    model.set_snapshot(raw_backup)
    return (
        {
            'accepted_gamma': -1.0,
            'mode': 'rejected_keep_raw',
            'guard_renders': guard_renders,
            'loss_before': round(loss_raw, 6),
            'loss_after': round(loss_raw, 6),
        },
        curr_aligned,
    )


def compute_exact_window_divisor(
    iteration: int,
    batch4_iter: int,
    batch8_iter: int,
    total_iters: int,
) -> tuple[int, bool]:
    """Return exact `(window_length, is_step_iter)` for clean gradient accumulation across phase transitions."""
    if iteration <= batch4_iter:
        return 1, True
    if iteration <= batch8_iter:
        phase_start = batch4_iter + 1
        phase_end = batch8_iter
        batch = 4
    else:
        phase_start = batch8_iter + 1
        phase_end = total_iters
        batch = 8
    offset = iteration - phase_start
    win_start_off = (offset // batch) * batch
    win_len = min(batch, (phase_end - phase_start + 1) - win_start_off)
    is_step = ((offset - win_start_off + 1) == win_len)
    return win_len, is_step


@torch.no_grad()
def redistribute_far_splits(
    model: KineGSModel,
    cfg: KineGSConfig,
    extent: float,
    center: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Transfer up to 15% of admitted split slots to far or giant-screen candidates without demoting >32px blobs."""
    large = model.get_scaling.amax(dim=1) > cfg.dense * extent
    grad = model.xyz_gradient_accum_abs.flatten() / model.denom.flatten().clamp_min(1)
    eligible = large & (grad >= cfg.grad_abs_thresh)
    selected = eligible & mask
    far = (model._xyz - center).square().sum(dim=1) > (1.5 * extent) ** 2
    target = (far | (model.max_radii2D > 64.0)) & (model.max_radii2D > 32.0) & (model.denom.flatten() >= 3)
    donors = torch.where(selected & ~(model.max_radii2D > 32.0))[0]
    candidates = torch.where(eligible & target & ~selected)[0]
    quota = int(selected.sum())
    count = min(int(0.15 * quota), candidates.numel(), donors.numel())
    if count:
        priority = grad[candidates] * model.max_radii2D[candidates].clamp_max(128).sqrt()
        promote = candidates[torch.topk(priority, count).indices]
        demote = donors[torch.topk(grad[donors], count, largest=False).indices]
        mask = mask.clone()
        mask[demote] = False
        mask[promote] = True
    return mask, {'split_quota': quota, 'swaps': count}


def _record_cuda_timing_event():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


@torch.no_grad()
def train_kinegs(
    scene_dir: Path,
    cfg: KineGSConfig | None = None,
    *,
    out_dir: Path | None = None,
    save_ply: bool = False,
    save_ckpt: bool = False,
    save_eval_renders: bool = False,
    save_eval_gt: bool = True,
    eval_png_compress_level: int = 1,
    skip_train_render: bool = False,
    cache_train_gt: bool = False,
    cuda_event_timing: bool = False,
    lpips_fn=None,
    wrap_iterations: Callable[[range], Iterable[int]] | None = None,
) -> dict:
    """Standalone KineGS training pipeline honoring the exact caller-provided KineGSConfig."""
    scene_dir = Path(scene_dir).resolve()
    scene_name = scene_dir.name
    cfg = cfg if cfg is not None else KineGSConfig()
    from ._cuda_extensions import load_tile_loss_kernel
    from ._higs_adam import DeferredSH, load_higs_kernels, step_geometry
    from ._view_stats import load_view_stats_kernel

    higs = load_higs_kernels()
    fused_accumulate = load_view_stats_kernel()
    tile_loss_gradient = load_tile_loss_kernel()

    train_cams, eval_cams, extent, pcd = load_colmap_scene(
        scene_dir, resolution=cfg.resolution, llffhold=cfg.llffhold
    )
    total_iters = cfg.iterations
    sh_upgrade_iters = {max(1, int(round(r * total_iters))) for r in cfg.sh_upgrade_ratios}
    freeze_iter = int(round(cfg.freeze_ratio * total_iters))
    reset_iter = int(round(cfg.reset_ratio * total_iters))
    batch4_iter = int(round(cfg.batch4_ratio * total_iters))
    raw_batch8 = int(round(cfg.batch8_ratio * total_iters))
    batch8_iter = min(total_iters, batch4_iter + ((max(0, raw_batch8 - batch4_iter) // 4) * 4))

    set_seed(cfg.seed)
    model = KineGSModel(max_sh_degree=cfg.sh_degree)
    model.create_from_pcd(pcd, extent, cfg)
    model.init_cuda_optimizer_state()
    morton_bounds = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    if model.num_points > 1:
        bbox_min, bbox_max = model._xyz.amin(dim=0), model._xyz.amax(dim=0)
        pad = 0.1 * (bbox_max - bbox_min).clamp(min=1e-3)
        morton_bounds = tuple(torch.cat((bbox_min - pad, bbox_max + pad)).tolist())
        model.reorder_morton(higs.morton_codes, morton_bounds)
    sh_adam = DeferredSH(model.shoptimizer, total_iters + 64, cfg.seed)

    bg_color = torch.zeros(3, dtype=torch.float32, device='cuda')
    n_views = len(train_cams)
    split_center = torch.stack([cam.camera_center for cam in train_cams]).median(dim=0).values
    split_trace = []
    phi_stride = golden_ratio_stride(n_views)
    n_guard = min(4, n_views)
    check_cams = [train_cams[(i * n_views) // n_guard] for i in range(n_guard)]
    w_avg = min(n_views, 36)

    init_pts = model.num_points
    peak_pts = init_pts
    gi_tot = 0
    total_guard_renders = 0
    total_veils_pruned = 0
    freeze_harvest_pruned = 0
    postfreeze_relocated = 0
    postfreeze_pruned = 0
    compact_recycle_trace = []
    use_compact_recycle = total_iters >= 1000
    reloc_iters = tuple(int(round(r * total_iters)) for r in (0.62, 0.69, 0.76)) if use_compact_recycle else ()
    reloc_set = set(reloc_iters)
    last_reloc_iter = max(reloc_iters) if reloc_iters else 0
    reloc_grad_window = max(20, int(round(0.02 * total_iters))) if use_compact_recycle else 0

    use_closed_form_sh = total_iters >= 2000 and cfg.sh_degree == 3
    cfsh_iters: set[int] = set()
    if use_closed_form_sh:
        for ratio in (0.80, 0.97):
            cand = min(total_iters, max(freeze_iter + 1, int(round(ratio * total_iters))))
            while cand < total_iters and not compute_exact_window_divisor(cand, batch4_iter, batch8_iter, total_iters)[1]:
                cand += 1
            cfsh_iters.add(cand)
    closed_form_sh_trace: list[dict] = []
    train_gt_var = 0.0
    if use_closed_form_sh:
        from ._closed_form_sh import (
            compute_train_gt_variance,
            reset_sh_optimizer_momentum,
            solve_closed_form_sh_pass,
        )
    epoch_acc: dict[str, torch.Tensor] | None = None
    epoch_rot_ref: torch.Tensor | None = None
    epoch_count = 0
    prev_epoch_mean: dict[str, torch.Tensor] | None = None
    empty = torch.empty(0, device=bg_color.device)
    scratch = None
    geometry_grad_clean = sh_grad_clean = True
    opt_step_idx = 0
    sh_step_idx = 0
    jumps_log = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if cache_train_gt:
        for cam in train_cams:
            cam.original_image = cam.original_image.cuda()
        cache_upload_seconds = time.perf_counter() - t0
    if use_closed_form_sh:
        train_gt_var = compute_train_gt_variance(train_cams, cache_train_gt=cache_train_gt)

    # PERF-GS optimization-loop wall clock. Drain queued setup work before starting.
    # https://github.com/electronicarts/perf-gs/blob/master/docs/benchmarks.md
    if cache_train_gt or use_closed_form_sh:
        torch.cuda.synchronize()
    cuda_step_events = []
    loop_start = time.perf_counter()
    steps = range(1, total_iters + 1)
    iterations = wrap_iterations(steps) if wrap_iterations is not None else steps
    for iteration in iterations:
        if cuda_event_timing:
            step_start = _record_cuda_timing_event()
        model.update_learning_rate(iteration)
        if iteration in sh_upgrade_iters:
            model.oneup_sh_degree()

        if iteration == batch4_iter + 1:
            for group in model.optimizer.param_groups:
                name = group.get('name')
                if name == 'xyz':
                    continue
                if name in ('scaling', 'rotation'):
                    continue
                group['lr'] *= 0.65
            sh_adam.flush(sh_step_idx)
            model.shoptimizer.param_groups[0]['lr'] *= 0.65

        win_len, is_step = compute_exact_window_divisor(iteration, batch4_iter, batch8_iter, total_iters)
        camera = train_cams[((iteration - 1) * phi_stride) % n_views]
        in_reloc_grad_win = use_compact_recycle and any(
            (r_it - reloc_grad_window) < iteration <= r_it for r_it in reloc_iters
        )
        if use_compact_recycle and any(iteration == (r_it - reloc_grad_window + 1) for r_it in reloc_iters):
            model.xyz_gradient_accum.zero_()
            model.xyz_gradient_accum_abs.zero_()
            model.denom.zero_()
            model.max_radii2D.zero_()
        if scratch is None or scratch[0].shape[0] != model.num_points:
            scratch = tuple(model._xyz.new_empty((model.num_points, n)) for n in (4, 4, 1, 3))
        params = (
            model._xyz, model._features_dc, model._features_rest,
            model._opacity, model._scaling, model._rotation,
        )
        for param in params:
            if param.grad is None:
                param.grad = torch.zeros_like(param, memory_format=torch.contiguous_format)
        settings = _raster_settings(camera, model, bg_color, cfg.mult)
        rasterized = rasterize_raw(settings, *params, empty)
        target = camera.original_image if cache_train_gt else camera.original_image.cuda()
        # Shift the 16x16 Tile SSIM grid each step as in PennyGS Sec. 3.5.
        step = iteration - 1
        shift_x = step % 16
        shift_y = (step // 16 + 5 * step) % 16
        image_gradient = tile_loss_gradient(
            rasterized[2], target, cfg.lambda_dssim, win_len, shift_x, shift_y,
        )
        backward_raw_accum(
            settings, *params[:3], model._scaling, model._rotation, image_gradient,
            rasterized, scratch, tuple(param.grad for param in params), geometry_grad_clean, sh_grad_clean,
        )
        del params, param, image_gradient
        radii = rasterized[3]
        del rasterized
        geometry_grad_clean = sh_grad_clean = False
        if cuda_event_timing:
            backward_end = _record_cuda_timing_event()
        sh_adam.mark(radii)
        gi_tot += model.num_points

        with torch.no_grad():
            if use_compact_recycle and freeze_iter < iteration <= last_reloc_iter:
                if model._opacity.grad is not None:
                    op_sig = torch.sigmoid(model._opacity.data)
                    model._opacity.grad.add_(op_sig * (1.0 - op_sig), alpha=0.015 / (float(model.num_points) * float(win_len)))
                if model._scaling.grad is not None:
                    model._scaling.grad.add_(
                        torch.exp(model._scaling.data).clamp(max=10.0),
                        alpha=0.001 / (float(model.num_points) * float(win_len) * 3.0),
                    )

            if iteration < freeze_iter or in_reloc_grad_win:
                fused_accumulate(
                    scratch[0], radii, model.max_radii2D,
                    model.xyz_gradient_accum, model.xyz_gradient_accum_abs, model.denom,
                )

            if iteration % 50 == 0 and iteration <= freeze_iter:
                model.step_trajectory_tracker()

            # Apply accumulated gradients before changing the Gaussian topology.
            if is_step:
                opt_step_idx += 1
                step_geometry(model.optimizer, opt_step_idx, cfg.seed)
                geometry_grad_clean = True

                if (win_len > 1 or iteration % 2 == 0
                        or iteration in (freeze_iter, reset_iter, batch4_iter, total_iters)
                        or iteration in reloc_set or iteration in cfsh_iters):
                    sh_step_idx += 1
                    sh_adam.step(sh_step_idx)
                    sh_grad_clean = True

            if iteration < freeze_iter:
                if iteration >= 400 and iteration % 100 == 0:
                    sh_adam.flush(sh_step_idx)
                    n_curr = model.num_points
                    m_mask, p_score = model.compute_dual_triangle_physical_scores(
                        iteration, reset_iter, extent, cfg
                    )
                    allow_screen_prune = (iteration > 1800) and (n_curr > max(32_000, 3 * init_pts))
                    max_scr = 20 if allow_screen_prune else None
                    if init_pts < 12_000 and n_curr < 42_000:
                        big_splats = (torch.max(model.get_scaling.detach(), dim=1).values > 0.015 * extent) & (
                            model.get_opacity.detach().squeeze(-1) > 0.12
                        )
                        m_mask = m_mask | big_splats

                    m_mask, event = redistribute_far_splits(model, cfg, extent, split_center, m_mask)
                    split_trace.append(event)
                    total_veils_pruned += model.densify_and_prune(
                        max_screen_size=max_scr,
                        min_opacity=0.005,
                        extent=extent,
                        cfg=cfg,
                        metric_mask=m_mask,
                        pruning_score=p_score,
                        clamp_opacity_08=(iteration < reset_iter),
                        preserve_grad_stats=((iteration + 100) >= freeze_iter),
                    )
                    model.reorder_morton(higs.morton_codes, morton_bounds)
                    sh_adam.reset_groups(sh_step_idx)

                if iteration == reset_iter:
                    model.soft_reset_opacity()

            if iteration == freeze_iter:
                _, p_score = model.compute_dual_triangle_physical_scores(
                    iteration, reset_iter, extent, cfg
                )
                op_now = model.get_opacity.detach().squeeze(-1)
                cur_peak = torch.maximum(model.peak_op, op_now)
                eta_alpha = (op_now + 1e-7) / (cur_peak + 1e-7)
                is_protected = (op_now > model.anchor_op + 0.02) & (eta_alpha > 0.90)

                n_curr = int(op_now.numel())
                dead_mask = op_now < 0.015
                veil_freeze = (model.max_radii2D > 128.0) & (op_now < 0.18)
                total_veils_pruned += int((veil_freeze & ~dead_mask).sum().item())
                dead_mask = dead_mask | veil_freeze
                max_harvest_frac = 0.08 if n_curr < 100_000 else (0.16 if n_curr < 350_000 else 0.25)
                k_harv = int(round(n_curr * max_harvest_frac))
                harv_mask = dead_mask.clone()
                if k_harv > 0:
                    elig_score = torch.where(is_protected, torch.zeros_like(p_score), p_score)
                    top_h = torch.topk(elig_score, k=min(k_harv, n_curr), largest=True).indices
                    cand_h = torch.zeros_like(dead_mask)
                    cand_h[top_h] = True
                    harv_mask = dead_mask | (cand_h & (op_now < 0.12) & (~is_protected))
                freeze_harvest_pruned = int(harv_mask.sum().item())
                sh_adam.flush(sh_step_idx)
                model.prune_points(harv_mask)
                model.reorder_morton(higs.morton_codes, morton_bounds)
                sh_adam.reset_groups(sh_step_idx)

            if model.num_points > peak_pts:
                peak_pts = model.num_points

            if iteration > freeze_iter:
                rel_it = iteration - freeze_iter
                rem = rel_it % cfg.jump_period
                if rem > (cfg.jump_period - w_avg) or rem == 0:
                    if epoch_acc is None:
                        sh_adam.flush(sh_step_idx)
                    q_unit = F.normalize(model._rotation.detach(), dim=1)
                    if epoch_acc is None:
                        epoch_rot_ref = q_unit.clone()
                        epoch_acc = {
                            'xyz': model._xyz.detach().clone(),
                            'f_dc': model._features_dc.detach().clone(),
                            'f_rest': model._features_rest.detach().clone(),
                            'opacity': model._opacity.detach().clone(),
                            'scaling': model._scaling.detach().clone(),
                            'rotation': q_unit.clone(),
                        }
                    else:
                        epoch_acc['xyz'].add_(model._xyz.detach())
                        epoch_acc['f_dc'].add_(model._features_dc.detach())
                        epoch_acc['f_rest'].add_(model._features_rest.detach())
                        epoch_acc['opacity'].add_(model._opacity.detach())
                        epoch_acc['scaling'].add_(model._scaling.detach())
                        epoch_acc['rotation'].add_(align_quaternion_hemisphere(q_unit, epoch_rot_ref))
                    epoch_count += 1
                if rem == 0 and epoch_count == w_avg and epoch_acc is not None:
                    curr_mean = {k: v / float(epoch_count) for k, v in epoch_acc.items()}
                    j_info, prev_epoch_mean = step_secant_flow(
                        model,
                        prev_epoch_mean,
                        curr_mean,
                        check_cams,
                        bg_color,
                        cfg.mult,
                        means2d=empty,
                    )
                    total_guard_renders += int(j_info.get('guard_renders', 0))
                    j_info['iteration'] = iteration
                    jumps_log.append(j_info)
                    epoch_acc = None
                    epoch_rot_ref = None
                    epoch_count = 0

                if use_compact_recycle and iteration in reloc_set:
                    sh_adam.flush(sh_step_idx)
                    n_rel, n_prn = model.compact_and_recycle_postfreeze()
                    postfreeze_relocated += n_rel
                    postfreeze_pruned += n_prn
                    if n_rel > 0 or n_prn > 0:
                        model.reorder_morton(higs.morton_codes, morton_bounds)
                        sh_adam.reset_groups(sh_step_idx)
                        prev_epoch_mean = None
                        epoch_acc = None
                        epoch_rot_ref = None
                        epoch_count = 0
                    compact_recycle_trace.append({
                        'iteration': iteration,
                        'relocated': int(n_rel),
                        'pruned': int(n_prn),
                        'total_points': int(model.num_points),
                    })

                if use_closed_form_sh and iteration in cfsh_iters:
                    sh_adam.flush(sh_step_idx)
                    scratch = None
                    for opt in (model.optimizer, model.shoptimizer):
                        opt.zero_grad(set_to_none=True)
                    cf_info = solve_closed_form_sh_pass(
                        model,
                        train_cams,
                        bg_color,
                        cfg.mult,
                        gt_var=train_gt_var,
                        cache_train_gt=cache_train_gt,
                    )
                    reset_sh_optimizer_momentum(model)
                    sh_adam.reset_groups(sh_step_idx)
                    prev_epoch_mean = None
                    epoch_acc = None
                    epoch_rot_ref = None
                    epoch_count = 0
                    cf_info['iteration'] = iteration
                    closed_form_sh_trace.append(cf_info)

        if cuda_event_timing:
            cuda_step_events.append((step_start, backward_end, _record_cuda_timing_event()))

    flush_events = None
    if cuda_event_timing:
        flush_start = _record_cuda_timing_event()
    sh_adam.flush(sh_step_idx)
    if cuda_event_timing:
        flush_events = (flush_start, _record_cuda_timing_event())
    torch.cuda.synchronize()
    loop_end = time.perf_counter()
    for opt, step_count in ((model.optimizer, opt_step_idx), (model.shoptimizer, sh_step_idx)):
        for group in opt.param_groups:
            st = opt.state.get(group['params'][0])
            if st is not None and 'step' in st:
                st['step'].fill_(float(step_count))

    eval_renders_dir = (Path(out_dir) / 'eval') if (out_dir is not None and save_eval_renders) else None
    tr_m = None
    if not skip_train_render:
        tr_m = evaluate_kinegs(
            model, train_cams, bg_color, cfg.mult,
        )
    ev_m = evaluate_kinegs(
        model,
        eval_cams,
        bg_color,
        cfg.mult,
        save_renders_dir=eval_renders_dir,
        save_gt=save_eval_renders and save_eval_gt,
        png_compress_level=eval_png_compress_level,
        lpips_fn=lpips_fn,
    )
    final_pts = model.num_points

    result = {
        'scene': scene_name,
        'scene_dir': str(scene_dir),
        'engine': 'kinegs.core (KineGS rasterizer and CUDA extensions)',
        'config': asdict(cfg),
        'total_iterations': total_iters,
        'freeze_iteration': freeze_iter,
        'train_loop_wall_seconds': round(loop_end - loop_start, 3),
        'total_wall_seconds': round(loop_end - t0, 3),
        'total_gaussian_iters': int(gi_tot),
        'initial_points': int(init_pts),
        'peak_points': int(peak_pts),
        'final_points': int(final_pts),
        'extra_densify_prune_renders': 0,
        'extra_guard_verify_renders': int(total_guard_renders),
        'extra_multiview_renders': int(total_guard_renders),
        'raster_backward': 'warp_shuffle',
        'optimizer_mode': 'higs_bf16',
        'morton_order': True,
        'deferred_sh': True,
        'fused_raw_backward': True,
        'total_veils_pruned': int(total_veils_pruned),
        'freeze_harvest_pruned': int(freeze_harvest_pruned),
        'postfreeze_relocated': int(postfreeze_relocated),
        'postfreeze_pruned': int(postfreeze_pruned),
        'compact_recycle_trace': compact_recycle_trace,
        'closed_form_sh_trace': closed_form_sh_trace,
        'split_trace': split_trace,
        'trajectory_jumps': jumps_log,
        'train_metrics': tr_m,
        'eval_metrics': ev_m,
    }
    if cuda_event_timing:
        # FastGS times render/backward and model updates separately per step.
        # Read the events after the loop-end sync to preserve asynchronous dispatch.
        forward_backward_ms = sum(start.elapsed_time(split) for start, split, _ in cuda_step_events)
        update_ms = sum(split.elapsed_time(end) for _, split, end in cuda_step_events)
        if flush_events is not None:
            update_ms += flush_events[0].elapsed_time(flush_events[1])
        result['cuda_train_seconds'] = round((forward_backward_ms + update_ms) / 1000.0, 3)
    if cache_train_gt:
        result['train_gt_cache'] = {
            'images': len(train_cams),
            'bytes': sum(cam.original_image.numel() * cam.original_image.element_size() for cam in train_cams),
            'upload_seconds': round(cache_upload_seconds, 6),
        }

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'kinegs_report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        if save_ply:
            model.save_ply(out_dir / 'point_cloud' / f'iteration_{total_iters}' / 'point_cloud.ply')
        if save_ckpt:
            torch.save(model.capture_checkpoint(total_iters), str(out_dir / f'chkpnt_{total_iters}.pth'))

    del model
    torch.cuda.empty_cache()
    return result
