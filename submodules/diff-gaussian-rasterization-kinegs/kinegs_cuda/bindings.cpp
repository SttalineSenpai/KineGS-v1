// Copyright (c) 2026 KineGS contributors
// Use and redistribution terms are in LICENSE-KineGS.txt.

#include <torch/extension.h>
#include "rasterize_points.h"
void AccumulateSHMMViewCUDA(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, const torch::Tensor&, float,
    const torch::Tensor&, const torch::Tensor&, int,
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    float, float, float, const torch::Tensor&,
    torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&,
    torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&);
void RasterizeBackwardRawAccumCUDA(
    const torch::Tensor& background,
    const torch::Tensor& means3D,
    const torch::Tensor& radii,
    const torch::Tensor& raw_scales,
    const torch::Tensor& raw_rotations,
    const float scale_modifier,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const float tan_fovx,
    const float tan_fovy,
    const torch::Tensor& dL_dout_color,
    const torch::Tensor& dc,
    const torch::Tensor& sh,
    const int degree,
    const torch::Tensor& campos,
    const torch::Tensor& geomBuffer,
    const int R,
    const torch::Tensor& binningBuffer,
    const torch::Tensor& imageBuffer,
    const int bucket_capacity,
    const torch::Tensor& sampleBuffer,
    torch::Tensor& scratch_dL_dmean2D,
    torch::Tensor& scratch_dL_dconic,
    torch::Tensor& scratch_dL_dopacity,
    torch::Tensor& scratch_dL_dcolors,
    torch::Tensor& grad_xyz,
    torch::Tensor& grad_dc,
    torch::Tensor& grad_sh,
    torch::Tensor& grad_opacity_raw,
    torch::Tensor& grad_scales_raw,
    torch::Tensor& grad_rot_raw,
    const bool overwrite_geom,
    const bool overwrite_sh);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
    m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
    m.def("rasterize_backward_raw_accum", &RasterizeBackwardRawAccumCUDA);
    m.def("accumulate_sh_mm_view", &AccumulateSHMMViewCUDA);
}
