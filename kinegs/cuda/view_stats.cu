// Copyright (c) 2026 KineGS contributors
// Use and redistribution terms are in LICENSE.

#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <initializer_list>

namespace {

__device__ float norm_two(float x, float y) {
    // Match the separate float32 square and sum used by the two-channel PyTorch reduction.
    return __fsqrt_rn(__fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)));
}

__global__ void accumulate_projected_stats(
    int64_t count,
    int64_t row_stride,
    int64_t channel_stride,
    const float* gradients,
    const int32_t* radii,
    float* max_radii,
    float* gradient_sum,
    float* absolute_gradient_sum,
    float* view_count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count || radii[i] <= 0) {
        return;
    }

    const float* grad = gradients + i * row_stride;
    const float radius = static_cast<float>(radii[i]);
    if (radius > max_radii[i]) {
        max_radii[i] = radius;
    }
    gradient_sum[i] += norm_two(grad[0], grad[channel_stride]);
    absolute_gradient_sum[i] += norm_two(grad[2 * channel_stride], grad[3 * channel_stride]);
    view_count[i] += 1.0f;
}

}  // namespace

void accumulate_view_stats_cuda(
    const at::Tensor& gradients,
    const at::Tensor& radii,
    const at::Tensor& max_radii,
    const at::Tensor& gradient_sum,
    const at::Tensor& absolute_gradient_sum,
    const at::Tensor& view_count) {
    TORCH_CHECK(gradients.is_cuda() && gradients.scalar_type() == at::kFloat &&
                gradients.dim() == 2 && gradients.size(1) == 4,
                "Gradients must be a CUDA float32 tensor with shape [N, 4].");
    const auto count = gradients.size(0);
    const auto device = gradients.device();
    TORCH_CHECK(radii.device() == device && radii.scalar_type() == at::kInt &&
                radii.dim() == 1 && radii.size(0) == count && radii.is_contiguous(),
                "Radii must be a contiguous int32 tensor of shape [N] on the gradient device.");
    for (const auto* output : {&max_radii, &gradient_sum, &absolute_gradient_sum, &view_count}) {
        TORCH_CHECK(output->device() == device && output->scalar_type() == at::kFloat &&
                    output->is_contiguous() && output->numel() == count,
                    "Statistics buffers must be contiguous float32 tensors of N elements on the gradient device.");
    }
    if (count == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(device);
    constexpr int threads = 256;
    const int blocks = static_cast<int>((count + threads - 1) / threads);
    accumulate_projected_stats<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        count, gradients.stride(0), gradients.stride(1), gradients.data_ptr<float>(),
        radii.data_ptr<int32_t>(), max_radii.data_ptr<float>(), gradient_sum.data_ptr<float>(),
        absolute_gradient_sum.data_ptr<float>(), view_count.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
