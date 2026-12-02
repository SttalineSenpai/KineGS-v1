// Copyright (c) 2026 KineGS contributors
// Use and redistribution terms are in LICENSE.

#include <ATen/core/Tensor.h>
#include <torch/library.h>

at::Tensor morton_codes_cuda(
    const at::Tensor& xyz,
    double min_x, double min_y, double min_z,
    double max_x, double max_y, double max_z);

void mark_group_vis_cuda(const at::Tensor& radii, at::Tensor group_vis);

void dense_bf16_sr_step_cuda(
    at::Tensor param,
    at::Tensor grad,
    at::Tensor exp_avg,
    at::Tensor exp_avg_sq,
    int64_t step_now,
    double lr,
    double b1,
    double b2,
    double eps,
    int64_t seed,
    bool zero_grad);

void deferred_sh_bf16_sr_step_cuda(
    at::Tensor param,
    at::Tensor grad,
    at::Tensor exp_avg,
    at::Tensor exp_avg_sq,
    at::Tensor group_vis,
    at::Tensor last_step,
    const at::Tensor& phi_bar,
    const at::Tensor& psi_bar,
    int64_t step_now,
    double lr,
    double b1,
    double b2,
    double eps,
    int64_t seed,
    bool zero_grad);

void flush_sh_bf16_sr_cuda(
    at::Tensor param,
    at::Tensor exp_avg,
    at::Tensor exp_avg_sq,
    at::Tensor last_step,
    const at::Tensor& phi_bar,
    const at::Tensor& psi_bar,
    int64_t step_now,
    double lr,
    double b1,
    double b2,
    double eps,
    int64_t seed);

TORCH_LIBRARY(kinegs_higs_adam, m) {
    m.def(
        "morton_codes(Tensor xyz, float min_x, float min_y, float min_z, "
        "float max_x, float max_y, float max_z) -> Tensor");
    m.def("mark_group_vis_(Tensor radii, Tensor(a!) group_vis) -> ()");
    m.def(
        "dense_bf16_sr_step_(Tensor(a!) param, Tensor(d!) grad, Tensor(b!) exp_avg, Tensor(c!) exp_avg_sq, "
        "int step_now, float lr, float b1, float b2, float eps, int seed, bool zero_grad) -> ()");
    m.def(
        "deferred_sh_bf16_sr_step_(Tensor(a!) param, Tensor(f!) grad, Tensor(b!) exp_avg, Tensor(c!) exp_avg_sq, "
        "Tensor(d!) group_vis, Tensor(e!) last_step, Tensor phi_bar, Tensor psi_bar, "
        "int step_now, float lr, float b1, float b2, float eps, int seed, bool zero_grad) -> ()");
    m.def(
        "flush_sh_bf16_sr_(Tensor(a!) param, Tensor(b!) exp_avg, Tensor(c!) exp_avg_sq, "
        "Tensor(d!) last_step, Tensor phi_bar, Tensor psi_bar, "
        "int step_now, float lr, float b1, float b2, float eps, int seed) -> ()");
}

TORCH_LIBRARY_IMPL(kinegs_higs_adam, CUDA, m) {
    m.impl("morton_codes", &morton_codes_cuda);
    m.impl("mark_group_vis_", &mark_group_vis_cuda);
    m.impl("dense_bf16_sr_step_", &dense_bf16_sr_step_cuda);
    m.impl("deferred_sh_bf16_sr_step_", &deferred_sh_bf16_sr_step_cuda);
    m.impl("flush_sh_bf16_sr_", &flush_sh_bf16_sr_cuda);
}
