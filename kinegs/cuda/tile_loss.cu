// Copyright (c) 2026 KineGS contributors
// Use and redistribution terms are in LICENSE.

// Shifted 16x16 Tile SSIM adapted from PennyGS Sec. 3.5.
// https://arxiv.org/html/2611.27525v1#S3.SS5
// KineGS emits the joint L1 and Tile SSIM gradient in one kernel. It weights
// clipped tiles by valid pixel count and scales by the gradient window length.
// Related work includes RTLoss (tile SSIM and L1) and VkSplat (fused L1 and SSIM gradients).
// See THIRD_PARTY_NOTICES.md for references.
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

namespace {

constexpr int tile_size = 16;
constexpr int warp_size = 32;
constexpr int warps_per_tile = tile_size * tile_size / warp_size;

struct Strides {
    int64_t channel, row, column;

    __device__ int64_t offset(int c, int y, int x) const {
        return c * channel + y * row + x * column;
    }
};

struct Moments {
    float x, y, xx, yy, xy;
};

__device__ Moments warp_sum(Moments value) {
    for (int delta = warp_size / 2; delta > 0; delta /= 2) {
        value.x += __shfl_down_sync(0xffffffffu, value.x, delta);
        value.y += __shfl_down_sync(0xffffffffu, value.y, delta);
        value.xx += __shfl_down_sync(0xffffffffu, value.xx, delta);
        value.yy += __shfl_down_sync(0xffffffffu, value.yy, delta);
        value.xy += __shfl_down_sync(0xffffffffu, value.xy, delta);
    }
    return value;
}

__global__ void tile_loss_gradient(
    const float* image, const float* target, float* output,
    Strides image_strides, Strides target_strides, int height, int width,
    int shift_x, int shift_y, float ssim_weight, float inverse_loss_size) {
    const int start_x = static_cast<int>(blockIdx.x) * tile_size - shift_x;
    const int start_y = static_cast<int>(blockIdx.y) * tile_size - shift_y;
    const int channel = blockIdx.z;
    const int x = start_x + static_cast<int>(threadIdx.x);
    const int y = start_y + static_cast<int>(threadIdx.y);
    const bool valid = x >= 0 && x < width && y >= 0 && y < height;
    const float pred = valid ? image[image_strides.offset(channel, y, x)] : 0.0f;
    const float gt = valid ? target[target_strides.offset(channel, y, x)] : 0.0f;
    const int thread = threadIdx.y * tile_size + threadIdx.x;
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    __shared__ Moments partial[warps_per_tile];
    __shared__ float mean_pred, mean_gt, mean_grad, covariance_grad, variance_grad;

    const Moments local = warp_sum({pred, gt, pred * pred, gt * gt, pred * gt});
    if (lane == 0) {
        partial[warp] = local;
    }
    __syncthreads();
    if (warp == 0) {
        const Moments total = warp_sum(lane < warps_per_tile ? partial[lane] : Moments{});
        if (lane == 0) {
            const int cols = min(start_x + tile_size, width) - max(start_x, 0);
            const int rows = min(start_y + tile_size, height) - max(start_y, 0);
            const float inv_pixels = 1.0f / (cols * rows);
            mean_pred = total.x * inv_pixels;
            mean_gt = total.y * inv_pixels;
            const float a = 2.0f * mean_pred * mean_gt + 0.0001f;
            const float b = 2.0f * (total.xy * inv_pixels - mean_pred * mean_gt) + 0.0009f;
            const float c = mean_pred * mean_pred + mean_gt * mean_gt + 0.0001f;
            const float d = total.xx * inv_pixels - mean_pred * mean_pred
                          + total.yy * inv_pixels - mean_gt * mean_gt + 0.0009f;
            const float inv_cd = 1.0f / (c * d);
            const float ssim = a * b * inv_cd;
            mean_grad = 2.0f * (mean_gt * b * inv_cd - ssim * mean_pred / c);
            covariance_grad = 2.0f * a * inv_cd;
            variance_grad = -2.0f * ssim / d;
        }
    }
    __syncthreads();
    if (valid) {
        // Tile loss is weighted by its valid pixels, cancelling 1 / pixels in the derivative.
        const float ssim_grad = mean_grad + covariance_grad * (gt - mean_gt)
                              + variance_grad * (pred - mean_pred);
        const float l1_grad = static_cast<float>(pred > gt) - static_cast<float>(pred < gt);
        output[(static_cast<int64_t>(channel) * height + y) * width + x] =
            inverse_loss_size * ((1.0f - ssim_weight) * l1_grad - ssim_weight * ssim_grad);
    }
}

}  // namespace

at::Tensor tile_loss_gradient_cuda(
    const at::Tensor& image, const at::Tensor& target,
    double ssim_weight, int64_t window_length, int64_t shift_x, int64_t shift_y) {
    TORCH_CHECK(image.is_cuda() && image.scalar_type() == at::kFloat && image.dim() == 3 &&
                image.size(0) == 3 && image.size(1) > 0 && image.size(2) > 0,
                "Expected a nonempty CUDA float32 image with shape [3, H, W].");
    TORCH_CHECK(target.device() == image.device() && target.scalar_type() == at::kFloat &&
                target.sizes() == image.sizes(), "Image and target must have the same size, dtype and device.");
    TORCH_CHECK(ssim_weight >= 0 && ssim_weight <= 1 && window_length > 0,
                "Expected an SSIM weight in [0, 1] and a positive gradient window length.");
    TORCH_CHECK(shift_x >= 0 && shift_x < tile_size && shift_y >= 0 && shift_y < tile_size,
                "Tile shifts must be in [0, 15].");

    const c10::cuda::CUDAGuard guard(image.device());
    auto output = at::empty(image.sizes(), image.options());
    const int height = static_cast<int>(image.size(1));
    const int width = static_cast<int>(image.size(2));
    const dim3 threads(tile_size, tile_size);
    const dim3 grid((width + shift_x + tile_size - 1) / tile_size,
                    (height + shift_y + tile_size - 1) / tile_size, image.size(0));
    const float inv_size = static_cast<float>(1.0 / (static_cast<double>(image.numel()) * window_length));
    tile_loss_gradient<<<grid, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        image.data_ptr<float>(), target.data_ptr<float>(), output.data_ptr<float>(),
        {image.stride(0), image.stride(1), image.stride(2)},
        {target.stride(0), target.stride(1), target.stride(2)},
        height, width, static_cast<int>(shift_x), static_cast<int>(shift_y),
        static_cast<float>(ssim_weight), inv_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
