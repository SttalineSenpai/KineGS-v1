// Copyright (c) 2026 KineGS contributors
// Use and redistribution terms are in LICENSE.
// BF16-SR and deferred SH follow HiGS, https://arxiv.org/abs/2611.31918v1.
// The v1 trainer keeps parameters and gradients in FP32 and stores Adam
// moments in BF16 with stochastic rounding.

#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

// ---------------------------------------------------------------------------
// HiGS-inspired Kernels:
//   1) 30-bit 3D Morton codes for spatially coherent Gaussian storage
//   2) Warp-ballot 32-Gaussian group visibility marking
//   3) BF16-moment Adam with stateless hash stochastic rounding (SR)
//   4) Visibility-proportional deferred SH Adam with exact closed-form Eq. 6 catch-up
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t expand_bits_10(uint32_t v) {
    v = (v | (v << 16)) & 0x030000FFu;
    v = (v | (v << 8))  & 0x0300F00Fu;
    v = (v | (v << 4))  & 0x030C30C3u;
    v = (v | (v << 2))  & 0x09249249u;
    return v;
}

__device__ __forceinline__ uint32_t higs_hash(uint32_t seed, uint32_t step, uint64_t idx) {
    uint32_t x = static_cast<uint32_t>(idx) ^ (static_cast<uint32_t>(idx >> 32) * 0x9e3779b1u);
    x ^= seed * 0x85ebca6bu;
    x ^= step * 0xc2b2ae35u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t float_to_bf16_sr_bits(float x, uint32_t rand16) {
    uint32_t bits = __float_as_uint(x);
    const uint32_t exp_bits = bits & 0x7f800000u;
    // Skip Inf/NaN and max-finite exponent (prevent overflow to Inf on carry)
    if (exp_bits < 0x7f700000u) {
        bits += (rand16 & 0xFFFFu);
    }
    return static_cast<uint16_t>(bits >> 16);
}

__global__ void morton_codes_kernel(
    const float* __restrict__ xyz,
    int32_t* __restrict__ codes,
    const float min_x, const float min_y, const float min_z,
    const float inv_x, const float inv_y, const float inv_z,
    const int64_t N) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float x = fminf(fmaxf((xyz[3 * i + 0] - min_x) * inv_x, 0.0f), 1.0f);
    const float y = fminf(fmaxf((xyz[3 * i + 1] - min_y) * inv_y, 0.0f), 1.0f);
    const float z = fminf(fmaxf((xyz[3 * i + 2] - min_z) * inv_z, 0.0f), 1.0f);
    const uint32_t ix = static_cast<uint32_t>(fminf(x * 1023.0f, 1023.0f));
    const uint32_t iy = static_cast<uint32_t>(fminf(y * 1023.0f, 1023.0f));
    const uint32_t iz = static_cast<uint32_t>(fminf(z * 1023.0f, 1023.0f));
    const uint32_t code = (expand_bits_10(ix) << 2) | (expand_bits_10(iy) << 1) | expand_bits_10(iz);
    codes[i] = static_cast<int32_t>(code);
}

__global__ void mark_group_vis_kernel(
    const int32_t* __restrict__ radii,
    uint8_t* __restrict__ group_vis,
    const int64_t N,
    const int64_t num_groups) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool vis = (g < N) ? (radii[g] > 0) : false;
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, vis);
    if ((threadIdx.x & 31) == 0) {
        const int64_t grp = g >> 5;
        if (grp < num_groups && mask != 0u) {
            group_vis[grp] = 1u;
        }
    }
}

__global__ void dense_bf16_sr_adam_kernel(
    float* __restrict__ param,
    float* __restrict__ grad,
    uint16_t* __restrict__ exp_avg,
    uint16_t* __restrict__ exp_avg_sq,
    const float step_size,
    const float eps_eff,
    const float b1,
    const float b2,
    const uint32_t seed,
    const uint32_t step_u32,
    const bool zero_grad,
    const int64_t total) {
    // Vectorized 2 elements/thread (64-bit float2 + 32-bit packed 2xBF16) for 100% coalesced bandwidth
    const int64_t pair_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t base = pair_idx * 2;
    if (base >= total) return;

    if (base + 1 < total) {
        const float2 g2 = reinterpret_cast<const float2*>(grad)[pair_idx];
        if (zero_grad && (g2.x != 0.0f || g2.y != 0.0f)) {
            reinterpret_cast<float2*>(grad)[pair_idx] = make_float2(0.0f, 0.0f);
        }
        const uint32_t m_pack = reinterpret_cast<const uint32_t*>(exp_avg)[pair_idx];
        const uint32_t v_pack = reinterpret_cast<const uint32_t*>(exp_avg_sq)[pair_idx];
        float2 p2 = reinterpret_cast<const float2*>(param)[pair_idx];

        const float m0 = b1 * bf16_bits_to_float(static_cast<uint16_t>(m_pack & 0xFFFFu)) + (1.0f - b1) * g2.x;
        const float v0 = b2 * bf16_bits_to_float(static_cast<uint16_t>(v_pack & 0xFFFFu)) + (1.0f - b2) * g2.x * g2.x;
        const float m1 = b1 * bf16_bits_to_float(static_cast<uint16_t>(m_pack >> 16)) + (1.0f - b1) * g2.y;
        const float v1 = b2 * bf16_bits_to_float(static_cast<uint16_t>(v_pack >> 16)) + (1.0f - b2) * g2.y * g2.y;

        p2.x -= step_size * m0 / (sqrtf(v0) + eps_eff);
        p2.y -= step_size * m1 / (sqrtf(v1) + eps_eff);
        reinterpret_cast<float2*>(param)[pair_idx] = p2;

        const uint32_t r0 = higs_hash(seed, step_u32, static_cast<uint64_t>(base));
        const uint32_t r1 = higs_hash(seed, step_u32, static_cast<uint64_t>(base + 1));
        const uint32_t m_out = static_cast<uint32_t>(float_to_bf16_sr_bits(m0, r0)) |
                               (static_cast<uint32_t>(float_to_bf16_sr_bits(m1, r1)) << 16);
        const uint32_t v_out = static_cast<uint32_t>(float_to_bf16_sr_bits(v0, r0 >> 16)) |
                               (static_cast<uint32_t>(float_to_bf16_sr_bits(v1, r1 >> 16)) << 16);
        reinterpret_cast<uint32_t*>(exp_avg)[pair_idx] = m_out;
        reinterpret_cast<uint32_t*>(exp_avg_sq)[pair_idx] = v_out;
    } else {
        const float g_val = grad[base];
        if (zero_grad && g_val != 0.0f) grad[base] = 0.0f;
        const float m = b1 * bf16_bits_to_float(exp_avg[base]) + (1.0f - b1) * g_val;
        const float v = b2 * bf16_bits_to_float(exp_avg_sq[base]) + (1.0f - b2) * g_val * g_val;
        param[base] -= step_size * m / (sqrtf(v) + eps_eff);
        const uint32_t r = higs_hash(seed, step_u32, static_cast<uint64_t>(base));
        exp_avg[base] = float_to_bf16_sr_bits(m, r);
        exp_avg_sq[base] = float_to_bf16_sr_bits(v, r >> 16);
    }
}

__global__ void deferred_sh_bf16_sr_kernel(
    float* __restrict__ param,
    float* __restrict__ grad,
    uint16_t* __restrict__ exp_avg,
    uint16_t* __restrict__ exp_avg_sq,
    uint8_t* __restrict__ group_vis,
    int32_t* __restrict__ last_step,
    const float* __restrict__ phi_bar,
    const float* __restrict__ psi_bar,
    const int32_t step_now,
    const float lr,
    const float step_size,
    const float eps,
    const float eps_eff,
    const float b1,
    const float b2,
    const float rho,
    const uint32_t seed,
    const bool zero_grad,
    const int64_t N,
    const int64_t M,
    const int64_t num_groups,
    const int64_t table_len) {
    const int64_t grp = static_cast<int64_t>(blockIdx.x);
    if (grp >= num_groups) return;

    // The whole block consumes visibility before any warp can clear it.
    __shared__ bool visible;
    if (threadIdx.x == 0) visible = group_vis[grp] != 0u;
    __syncthreads();
    if (!visible) return;

    __shared__ float s_coeff[4];  // [phi, eps_ratio, b1_k, b2_k]
    __shared__ int32_t s_k;
    if (threadIdx.x == 0) {
        const int32_t a = last_step[grp];
        const int32_t k = (a > 0 && step_now > a + 1 && (step_now - 1) < table_len) ? (step_now - 1 - a) : 0;
        s_k = k;
        if (k > 0) {
            const float fk = static_cast<float>(k);
            const float rho_k = powf(rho, fk);
            const float b1_k = powf(b1, fk);
            const float b2_k = powf(b2, fk);
            const float phi = fmaxf(phi_bar[a] - rho_k * phi_bar[a + k], 0.0f);
            const float psi = fmaxf(psi_bar[a] - b1_k * psi_bar[a + k], 1e-30f);
            s_coeff[0] = phi;
            s_coeff[1] = eps * (phi / psi);
            s_coeff[2] = b1_k;
            s_coeff[3] = b2_k;
        }
        last_step[grp] = step_now;
        group_vis[grp] = 0u;
    }
    __syncthreads();

    const int32_t k = s_k;
    const float phi = (k > 0) ? s_coeff[0] : 0.0f;
    const float eps_ratio = (k > 0) ? s_coeff[1] : eps;
    const float b1_k = (k > 0) ? s_coeff[2] : 1.0f;
    const float b2_k = (k > 0) ? s_coeff[3] : 1.0f;

    const int64_t g_start = grp << 5;
    const int64_t g_end = min(g_start + 32, N);
    const int64_t base_elem = g_start * M;
    const int64_t count = (g_end - g_start) * M;
    const int64_t pair_count = count >> 1;
    const uint32_t step_u32 = static_cast<uint32_t>(step_now);
    const bool aligned2 = ((base_elem & 1) == 0);

    if (aligned2) {
        const int64_t base_pair = base_elem >> 1;
        for (int64_t po = threadIdx.x; po < pair_count; po += blockDim.x) {
            const int64_t pidx = base_pair + po;
            const int64_t idx0 = pidx << 1;
            float2 p2 = reinterpret_cast<const float2*>(param)[pidx];
            const float2 g2 = reinterpret_cast<const float2*>(grad)[pidx];
            if (zero_grad && (g2.x != 0.0f || g2.y != 0.0f)) {
                reinterpret_cast<float2*>(grad)[pidx] = make_float2(0.0f, 0.0f);
            }
            const uint32_t m_pack = reinterpret_cast<const uint32_t*>(exp_avg)[pidx];
            const uint32_t v_pack = reinterpret_cast<const uint32_t*>(exp_avg_sq)[pidx];

            float m0 = bf16_bits_to_float(static_cast<uint16_t>(m_pack & 0xFFFFu));
            float v0 = bf16_bits_to_float(static_cast<uint16_t>(v_pack & 0xFFFFu));
            float m1 = bf16_bits_to_float(static_cast<uint16_t>(m_pack >> 16));
            float v1 = bf16_bits_to_float(static_cast<uint16_t>(v_pack >> 16));

            if (k > 0) {
                if (m0 != 0.0f) p2.x -= (lr * m0 * phi) / (sqrtf(v0) + eps_ratio);
                if (m1 != 0.0f) p2.y -= (lr * m1 * phi) / (sqrtf(v1) + eps_ratio);
                m0 *= b1_k; v0 *= b2_k;
                m1 *= b1_k; v1 *= b2_k;
            }

            m0 = b1 * m0 + (1.0f - b1) * g2.x;
            v0 = b2 * v0 + (1.0f - b2) * g2.x * g2.x;
            p2.x -= step_size * m0 / (sqrtf(v0) + eps_eff);

            m1 = b1 * m1 + (1.0f - b1) * g2.y;
            v1 = b2 * v1 + (1.0f - b2) * g2.y * g2.y;
            p2.y -= step_size * m1 / (sqrtf(v1) + eps_eff);

            reinterpret_cast<float2*>(param)[pidx] = p2;
            const uint32_t r0 = higs_hash(seed, step_u32, static_cast<uint64_t>(idx0));
            const uint32_t r1 = higs_hash(seed, step_u32, static_cast<uint64_t>(idx0 + 1));
            reinterpret_cast<uint32_t*>(exp_avg)[pidx] =
                static_cast<uint32_t>(float_to_bf16_sr_bits(m0, r0)) |
                (static_cast<uint32_t>(float_to_bf16_sr_bits(m1, r1)) << 16);
            reinterpret_cast<uint32_t*>(exp_avg_sq)[pidx] =
                static_cast<uint32_t>(float_to_bf16_sr_bits(v0, r0 >> 16)) |
                (static_cast<uint32_t>(float_to_bf16_sr_bits(v1, r1 >> 16)) << 16);
        }
        if ((count & 1) && threadIdx.x == 0) {
            const int64_t idx = base_elem + count - 1;
            float p = param[idx];
            float m = bf16_bits_to_float(exp_avg[idx]);
            float v = bf16_bits_to_float(exp_avg_sq[idx]);
            if (k > 0) {
                if (m != 0.0f) p -= (lr * m * phi) / (sqrtf(v) + eps_ratio);
                m *= b1_k; v *= b2_k;
            }
            const float g_val = grad[idx];
            if (zero_grad && g_val != 0.0f) grad[idx] = 0.0f;
            m = b1 * m + (1.0f - b1) * g_val;
            v = b2 * v + (1.0f - b2) * g_val * g_val;
            param[idx] = p - step_size * m / (sqrtf(v) + eps_eff);
            const uint32_t r = higs_hash(seed, step_u32, static_cast<uint64_t>(idx));
            exp_avg[idx] = float_to_bf16_sr_bits(m, r);
            exp_avg_sq[idx] = float_to_bf16_sr_bits(v, r >> 16);
        }
    } else {
        for (int64_t off = threadIdx.x; off < count; off += blockDim.x) {
            const int64_t idx = base_elem + off;
            float p = param[idx];
            float m = bf16_bits_to_float(exp_avg[idx]);
            float v = bf16_bits_to_float(exp_avg_sq[idx]);
            if (k > 0) {
                if (m != 0.0f) p -= (lr * m * phi) / (sqrtf(v) + eps_ratio);
                m *= b1_k; v *= b2_k;
            }
            const float g_val = grad[idx];
            if (zero_grad && g_val != 0.0f) grad[idx] = 0.0f;
            m = b1 * m + (1.0f - b1) * g_val;
            v = b2 * v + (1.0f - b2) * g_val * g_val;
            param[idx] = p - step_size * m / (sqrtf(v) + eps_eff);
            const uint32_t r = higs_hash(seed, step_u32, static_cast<uint64_t>(idx));
            exp_avg[idx] = float_to_bf16_sr_bits(m, r);
            exp_avg_sq[idx] = float_to_bf16_sr_bits(v, r >> 16);
        }
    }
}

__global__ void flush_sh_bf16_sr_kernel(
    float* __restrict__ param,
    uint16_t* __restrict__ exp_avg,
    uint16_t* __restrict__ exp_avg_sq,
    int32_t* __restrict__ last_step,
    const float* __restrict__ phi_bar,
    const float* __restrict__ psi_bar,
    const int32_t step_now,
    const float lr,
    const float eps,
    const float b1,
    const float b2,
    const float rho,
    const uint32_t seed,
    const int64_t N,
    const int64_t M,
    const int64_t num_groups,
    const int64_t table_len) {
    const int64_t grp = static_cast<int64_t>(blockIdx.x);
    if (grp >= num_groups) return;

    const int32_t a = last_step[grp];
    if (a <= 0 || a >= step_now) return;

    const int32_t k = step_now - a;
    if (step_now >= table_len) return;

    const float fk = static_cast<float>(k);
    const float rho_k = powf(rho, fk);
    const float b1_k = powf(b1, fk);
    const float b2_k = powf(b2, fk);
    const float phi = fmaxf(phi_bar[a] - rho_k * phi_bar[a + k], 0.0f);
    const float psi = fmaxf(psi_bar[a] - b1_k * psi_bar[a + k], 1e-30f);
    const float eps_ratio = eps * (phi / psi);

    const int64_t g_start = grp << 5;
    const int64_t g_end = min(g_start + 32, N);
    const int64_t base_elem = g_start * M;
    const int64_t count = (g_end - g_start) * M;
    const uint32_t step_u32 = static_cast<uint32_t>(step_now) ^ 0x5A5A5A5Au;

    for (int64_t off = threadIdx.x; off < count; off += blockDim.x) {
        const int64_t idx = base_elem + off;
        float m = bf16_bits_to_float(exp_avg[idx]);
        float v = bf16_bits_to_float(exp_avg_sq[idx]);
        if (m != 0.0f) {
            param[idx] -= (lr * m * phi) / (sqrtf(v) + eps_ratio);
        }
        m *= b1_k;
        v *= b2_k;
        const uint32_t r = higs_hash(seed, step_u32, static_cast<uint64_t>(idx));
        exp_avg[idx] = float_to_bf16_sr_bits(m, r);
        exp_avg_sq[idx] = float_to_bf16_sr_bits(v, r >> 16);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        last_step[grp] = step_now;
    }
}

}  // namespace

at::Tensor morton_codes_cuda(
    const at::Tensor& xyz,
    double min_x, double min_y, double min_z,
    double max_x, double max_y, double max_z) {
    TORCH_CHECK(xyz.is_cuda() && xyz.is_contiguous() && xyz.scalar_type() == at::kFloat);
    TORCH_CHECK(xyz.dim() == 2 && xyz.size(1) == 3);
    const int64_t N = xyz.size(0);
    auto out = at::empty({N}, xyz.options().dtype(at::kInt));
    if (N == 0) return out;

    const float inv_x = static_cast<float>(1.0 / fmax(max_x - min_x, 1e-6));
    const float inv_y = static_cast<float>(1.0 / fmax(max_y - min_y, 1e-6));
    const float inv_z = static_cast<float>(1.0 / fmax(max_z - min_z, 1e-6));

    const c10::cuda::CUDAGuard guard(xyz.device());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((N + threads - 1) / threads);
    morton_codes_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        xyz.data_ptr<float>(),
        out.data_ptr<int32_t>(),
        static_cast<float>(min_x), static_cast<float>(min_y), static_cast<float>(min_z),
        inv_x, inv_y, inv_z,
        N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void mark_group_vis_cuda(const at::Tensor& radii, at::Tensor group_vis) {
    TORCH_CHECK(radii.is_cuda() && radii.is_contiguous() && radii.scalar_type() == at::kInt);
    TORCH_CHECK(group_vis.is_cuda() && group_vis.is_contiguous() && group_vis.scalar_type() == at::kByte);
    const int64_t N = radii.numel();
    const int64_t num_groups = group_vis.numel();
    if (N == 0 || num_groups == 0) return;
    TORCH_CHECK(num_groups >= (N + 31) / 32);

    const c10::cuda::CUDAGuard guard(radii.device());
    constexpr int threads = 256;
    const int blocks = static_cast<int>((N + threads - 1) / threads);
    mark_group_vis_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        radii.data_ptr<int32_t>(),
        group_vis.data_ptr<uint8_t>(),
        N,
        num_groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    bool zero_grad) {
    const int64_t total = param.numel();
    if (total == 0) return;
    TORCH_CHECK(param.is_cuda() && param.is_contiguous() && param.scalar_type() == at::kFloat);
    TORCH_CHECK(grad.is_cuda() && grad.is_contiguous() && grad.scalar_type() == at::kFloat && grad.numel() == total);
    TORCH_CHECK(exp_avg.is_cuda() && exp_avg.is_contiguous() && exp_avg.scalar_type() == at::kBFloat16 && exp_avg.numel() == total);
    TORCH_CHECK(exp_avg_sq.is_cuda() && exp_avg_sq.is_contiguous() && exp_avg_sq.scalar_type() == at::kBFloat16 && exp_avg_sq.numel() == total);

    const double t = static_cast<double>(step_now > 0 ? step_now : 1);
    const double bc1 = 1.0 - pow(b1, t);
    const double bc2 = 1.0 - pow(b2, t);
    const double sqrt_bc2 = sqrt(bc2);
    const float step_size = static_cast<float>(lr * sqrt_bc2 / fmax(bc1, 1e-12));
    const float eps_eff = static_cast<float>(eps * sqrt_bc2);

    const c10::cuda::CUDAGuard guard(param.device());
    constexpr int threads = 256;
    const int64_t pairs = (total + 1) / 2;
    const int blocks = static_cast<int>((pairs + threads - 1) / threads);
    dense_bf16_sr_adam_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        param.data_ptr<float>(),
        grad.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(exp_avg.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(exp_avg_sq.data_ptr<at::BFloat16>()),
        step_size,
        eps_eff,
        static_cast<float>(b1),
        static_cast<float>(b2),
        static_cast<uint32_t>(seed),
        static_cast<uint32_t>(step_now),
        zero_grad,
        total);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    bool zero_grad) {
    const int64_t N = param.size(0);
    if (N == 0) return;
    const int64_t total = param.numel();
    TORCH_CHECK(total % N == 0);
    const int64_t M = total / N;
    const int64_t num_groups = (N + 31) / 32;
    TORCH_CHECK(param.is_cuda() && param.is_contiguous() && param.scalar_type() == at::kFloat);
    TORCH_CHECK(grad.is_cuda() && grad.is_contiguous() && grad.scalar_type() == at::kFloat && grad.numel() == total);
    TORCH_CHECK(exp_avg.is_cuda() && exp_avg.is_contiguous() && exp_avg.scalar_type() == at::kBFloat16 && exp_avg.numel() == total);
    TORCH_CHECK(exp_avg_sq.is_cuda() && exp_avg_sq.is_contiguous() && exp_avg_sq.scalar_type() == at::kBFloat16 && exp_avg_sq.numel() == total);
    TORCH_CHECK(group_vis.is_cuda() && group_vis.is_contiguous() && group_vis.scalar_type() == at::kByte && group_vis.numel() >= num_groups);
    TORCH_CHECK(last_step.is_cuda() && last_step.is_contiguous() && last_step.scalar_type() == at::kInt && last_step.numel() >= num_groups);
    TORCH_CHECK(phi_bar.is_cuda() && phi_bar.is_contiguous() && phi_bar.scalar_type() == at::kFloat);
    TORCH_CHECK(psi_bar.is_cuda() && psi_bar.is_contiguous() && psi_bar.scalar_type() == at::kFloat && psi_bar.numel() == phi_bar.numel());

    const double t = static_cast<double>(step_now > 0 ? step_now : 1);
    const double bc1 = 1.0 - pow(b1, t);
    const double bc2 = 1.0 - pow(b2, t);
    const double sqrt_bc2 = sqrt(bc2);
    const float step_size = static_cast<float>(lr * sqrt_bc2 / fmax(bc1, 1e-12));
    const float eps_eff = static_cast<float>(eps * sqrt_bc2);
    const float rho = static_cast<float>(b1 / sqrt(b2));

    const c10::cuda::CUDAGuard guard(param.device());
    constexpr int threads = 256;
    deferred_sh_bf16_sr_kernel<<<static_cast<int>(num_groups), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        param.data_ptr<float>(),
        grad.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(exp_avg.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(exp_avg_sq.data_ptr<at::BFloat16>()),
        group_vis.data_ptr<uint8_t>(),
        last_step.data_ptr<int32_t>(),
        phi_bar.data_ptr<float>(),
        psi_bar.data_ptr<float>(),
        static_cast<int32_t>(step_now),
        static_cast<float>(lr),
        step_size,
        static_cast<float>(eps),
        eps_eff,
        static_cast<float>(b1),
        static_cast<float>(b2),
        rho,
        static_cast<uint32_t>(seed),
        zero_grad,
        N,
        M,
        num_groups,
        phi_bar.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
    int64_t seed) {
    const int64_t N = param.size(0);
    if (N == 0) return;
    const int64_t total = param.numel();
    TORCH_CHECK(total % N == 0);
    const int64_t M = total / N;
    const int64_t num_groups = (N + 31) / 32;
    TORCH_CHECK(param.is_cuda() && param.is_contiguous() && param.scalar_type() == at::kFloat);
    TORCH_CHECK(exp_avg.is_cuda() && exp_avg.is_contiguous() && exp_avg.scalar_type() == at::kBFloat16 && exp_avg.numel() == total);
    TORCH_CHECK(exp_avg_sq.is_cuda() && exp_avg_sq.is_contiguous() && exp_avg_sq.scalar_type() == at::kBFloat16 && exp_avg_sq.numel() == total);
    TORCH_CHECK(last_step.is_cuda() && last_step.is_contiguous() && last_step.scalar_type() == at::kInt && last_step.numel() >= num_groups);
    TORCH_CHECK(phi_bar.is_cuda() && phi_bar.is_contiguous() && phi_bar.scalar_type() == at::kFloat);
    TORCH_CHECK(psi_bar.is_cuda() && psi_bar.is_contiguous() && psi_bar.scalar_type() == at::kFloat && psi_bar.numel() == phi_bar.numel());

    const float rho = static_cast<float>(b1 / sqrt(b2));
    const c10::cuda::CUDAGuard guard(param.device());
    constexpr int threads = 256;
    flush_sh_bf16_sr_kernel<<<static_cast<int>(num_groups), threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        param.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(exp_avg.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint16_t*>(exp_avg_sq.data_ptr<at::BFloat16>()),
        last_step.data_ptr<int32_t>(),
        phi_bar.data_ptr<float>(),
        psi_bar.data_ptr<float>(),
        static_cast<int32_t>(step_now),
        static_cast<float>(lr),
        static_cast<float>(eps),
        static_cast<float>(b1),
        static_cast<float>(b2),
        rho,
        static_cast<uint32_t>(seed),
        N,
        M,
        num_groups,
        phi_bar.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
