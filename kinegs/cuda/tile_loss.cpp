// Copyright (c) 2026 KineGS contributors
// Use and redistribution terms are in LICENSE.

// PyTorch binding for KineGS's fused L1 and shifted Tile SSIM image gradient.
#include <ATen/core/Tensor.h>
#include <torch/library.h>

at::Tensor tile_loss_gradient_cuda(
    const at::Tensor& image, const at::Tensor& target,
    double ssim_weight, int64_t window_length, int64_t shift_x, int64_t shift_y);

TORCH_LIBRARY(kinegs_tile_loss, m) {
    m.def(
        "image_gradient(Tensor image, Tensor target, float ssim_weight, int window_length, "
        "int shift_x, int shift_y) -> Tensor");
}

TORCH_LIBRARY_IMPL(kinegs_tile_loss, CUDA, m) {
    m.impl("image_gradient", &tile_loss_gradient_cuda);
}
