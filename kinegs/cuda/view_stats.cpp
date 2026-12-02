// Copyright (c) 2026 KineGS contributors
// Use and redistribution terms are in LICENSE.

#include <ATen/core/Tensor.h>
#include <torch/library.h>

void accumulate_view_stats_cuda(
    const at::Tensor& gradients,
    const at::Tensor& radii,
    const at::Tensor& max_radii,
    const at::Tensor& gradient_sum,
    const at::Tensor& absolute_gradient_sum,
    const at::Tensor& view_count);

TORCH_LIBRARY(kinegs_cuda, m) {
    m.def(
        "accumulate_view_stats_(Tensor gradients, Tensor radii, Tensor(a!) max_radii, "
        "Tensor(b!) gradient_sum, Tensor(c!) absolute_gradient_sum, Tensor(d!) view_count) -> ()");
}

TORCH_LIBRARY_IMPL(kinegs_cuda, CUDA, m) {
    m.impl("accumulate_view_stats_", &accumulate_view_stats_cuda);
}
