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

# KineGS changes: Copyright (c) 2026 KineGS contributors.
# Original rasterizer terms are in LICENSE.md. See README.md for license scope.

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from . import _C, _KineGS


UPSTREAM_COMMIT = "44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f"
accumulate_sh_mm_view = _KineGS.accumulate_sh_mm_view


@lru_cache(maxsize=1)
def binary_fingerprints() -> dict[str, str]:
    return {
        "rasterizer_stock": sha256(Path(_C.__file__).read_bytes()).hexdigest(),
        "rasterizer_kinegs": sha256(Path(_KineGS.__file__).read_bytes()).hexdigest(),
    }


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    mult: float
    prefiltered: bool = False
    debug: bool = False


def _render(backend, settings, means3d, dc, sh, opacity, scales, rotations, empty, *options):
    return backend.rasterize_gaussians(
        settings.bg, means3d, empty, opacity, scales, rotations, settings.scale_modifier, empty,
        settings.viewmatrix, settings.projmatrix, settings.tanfovx, settings.tanfovy,
        settings.image_height, settings.image_width, dc, sh, settings.sh_degree, settings.campos,
        settings.mult, settings.prefiltered, settings.debug, *options,
    )


class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means3d, means2d, dc, sh, opacity, scales, rotations, settings):
        empty = torch.empty(0)
        num_rendered, bucket_capacity, image, radii, geom, binning, frame, samples = _render(
            _KineGS, settings, means3d, dc, sh, opacity, scales, rotations, empty, False,
        )
        ctx.settings = settings
        ctx.num_rendered = num_rendered
        ctx.bucket_capacity = bucket_capacity
        ctx.save_for_backward(means3d, scales, rotations, empty, radii, dc, sh, geom, binning, frame, samples)
        return image, radii

    @staticmethod
    def backward(ctx, grad_image, _grad_radii):
        settings = ctx.settings
        means3d, scales, rotations, empty, radii, dc, sh, geom, binning, frame, samples = ctx.saved_tensors
        grad_xy, _, grad_opacity, grad_xyz, _, grad_dc, grad_sh, grad_scales, grad_rot = (
            _KineGS.rasterize_gaussians_backward(
                settings.bg, means3d, radii, empty, scales, rotations, settings.scale_modifier, empty,
                settings.viewmatrix, settings.projmatrix, settings.tanfovx, settings.tanfovy, grad_image,
                dc, sh, settings.sh_degree, settings.campos, geom, ctx.num_rendered, binning, frame,
                ctx.bucket_capacity, samples, settings.debug,
            )
        )
        return grad_xyz, grad_xy, grad_dc, grad_sh, grad_opacity, grad_scales, grad_rot, None


class GaussianRasterizer(nn.Module):
    """FastGS reference forward for evaluation."""

    def __init__(self, raster_settings: GaussianRasterizationSettings):
        super().__init__()
        self.raster_settings = raster_settings

    @torch.no_grad()
    def forward(self, means3D, means2D, opacities, dc, shs, scales, rotations):
        empty = torch.empty(0)
        return _render(
            _C, self.raster_settings, means3D, dc, shs, opacities, scales, rotations, empty,
        )


class KineGSRasterizer(GaussianRasterizer):
    """KineGS training rasterizer with automatic 32-bit keys and SprintGS backward."""

    def forward(self, means3D, means2D, opacities, dc, shs, scales, rotations):
        return _RasterizeGaussians.apply(
            means3D, means2D, dc, shs, opacities, scales, rotations, self.raster_settings,
        )


def rasterize_raw(settings, means3d, dc, sh, opacity_logits, log_scales, rotations, empty):
    """Render raw parameters and return the capacity and buffers for fused backward."""
    return _render(
        _KineGS, settings, means3d, dc, sh, opacity_logits, log_scales, rotations, empty, True,
    )


def backward_raw_accum(settings, means3d, dc, sh, log_scales, rotations, image_gradient,
                       raster_output, scratch, gradients, overwrite_geometry, overwrite_sh):
    """Accumulate one view's gradients into existing FP32 training buffers."""
    rendered, bucket_capacity, _, radii, geom, binning, pixels, samples = raster_output
    _KineGS.rasterize_backward_raw_accum(
        settings.bg, means3d, radii, log_scales, rotations, settings.scale_modifier,
        settings.viewmatrix, settings.projmatrix, settings.tanfovx, settings.tanfovy,
        image_gradient, dc, sh, settings.sh_degree, settings.campos,
        geom, rendered, binning, pixels, bucket_capacity, samples, *scratch, *gradients,
        overwrite_geometry, overwrite_sh,
    )
