/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

// KineGS changes: Copyright (c) 2026 KineGS contributors. See LICENSE-KineGS.txt.
// FastGS portions: Copyright (c) 2025 fastgs. See LICENSE-FastGS.txt.
// The upstream 3DGS notice above refers to LICENSE.md in this release.
// See README.md for the scope of each license.

// KineGS Fused Single-Pass All-View Closed-Form SH Majorization-Minimization (MM) CUDA Kernels.
//
// First-principles MM upper bound for alpha-composited multi-view photometric MSE:
//   Since w_ik(p) = T_ik(p) * alpha_ik(p) >= 0 and sum_i w_ik(p) = 1 - T_final(p) <= 1,
//   Jensen's inequality guarantees that per-Gaussian 16x16 normal equations with linear
//   transmittance weights W_ik = sum_p w_ik(p) and residual gradients g_ik = sum_p w_ik(p) * (gt - render)
//   majorize the coupled multi-view squared error across all overlapping Gaussians simultaneously.
//
// Included by the KineGS rasterizer to reuse its forward preprocessing,
// tile-depth sorting and compositing for SH statistics.
#pragma once

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace kinegs_sh_mm {

// Single-kernel 2-phase tile pass:
//   Phase A: Front-to-back alpha blend in registers -> exact pixel error e = gt - out & tile MSE.
//   Phase B: Front-to-back transmittance pass over the same sorted tile range with lockstep
//            warp-shuffle reduction (32x fewer global atomics) accumulating (W_ik, g_r, g_g, g_b).
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
shMMAccumTileCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const int W,
    const int H,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const float* __restrict__ bg_color,
    const float* __restrict__ gt_image,
    float* __restrict__ out_W,
    float* __restrict__ out_g,
    double* __restrict__ out_mse_sum)
{
    auto block = cg::this_thread_block();
    const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
    const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
    const uint32_t pix_id = W * pix.y + pix.x;
    const float2 pixf = { (float)pix.x, (float)pix.y };

    const bool inside = (pix.x < W) && (pix.y < H);
    const uint32_t rank = block.thread_rank();
    const uint32_t lane_id = rank & 31u;
    const uint32_t tile_id = block.group_index().y * horizontal_blocks + block.group_index().x;
    const uint2 range = ranges[tile_id];
    const int total_in_tile = static_cast<int>(range.y - range.x);
    const int rounds = (total_in_tile + BLOCK_SIZE - 1) / BLOCK_SIZE;

    __shared__ int collected_id[BLOCK_SIZE];
    __shared__ float2 collected_xy[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float collected_rgb[BLOCK_SIZE * 3];

    // ---- Phase A: Forward alpha-compositing to compute exact residual e = gt - out ----
    bool done_a = !inside;
    float T = 1.0f;
    float C0 = 0.0f, C1 = 0.0f, C2 = 0.0f;
    int toDo = total_in_tile;

    for (int i = 0; i < rounds; ++i, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done_a) == BLOCK_SIZE)
            break;

        const int progress = i * BLOCK_SIZE + static_cast<int>(rank);
        if (range.x + progress < range.y) {
            const int coll_id = static_cast<int>(point_list[range.x + progress]);
            collected_id[rank] = coll_id;
            collected_xy[rank] = points_xy_image[coll_id];
            collected_conic_opacity[rank] = conic_opacity[coll_id];
            collected_rgb[rank * 3 + 0] = features[coll_id * CHANNELS + 0];
            collected_rgb[rank * 3 + 1] = features[coll_id * CHANNELS + 1];
            collected_rgb[rank * 3 + 2] = features[coll_id * CHANNELS + 2];
        }
        block.sync();

        const int batch_n = min(BLOCK_SIZE, toDo);
        for (int j = 0; !done_a && j < batch_n; ++j) {
            const float2 xy = collected_xy[j];
            const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
            const float4 con_o = collected_conic_opacity[j];
            const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
            if (power > 0.0f)
                continue;
            const float alpha = min(0.99f, con_o.w * expf(power));
            if (alpha < 1.0f / 255.0f)
                continue;
            const float test_T = T * (1.0f - alpha);
            if (test_T < 0.0001f) {
                done_a = true;
                continue;
            }
            const float w = alpha * T;
            C0 += collected_rgb[j * 3 + 0] * w;
            C1 += collected_rgb[j * 3 + 1] * w;
            C2 += collected_rgb[j * 3 + 2] * w;
            T = test_T;
        }
    }

    float e_r = 0.0f, e_g = 0.0f, e_b = 0.0f;
    double pix_se = 0.0;
    if (inside) {
        const uint32_t hw = static_cast<uint32_t>(H) * static_cast<uint32_t>(W);
        const float out_r = C0 + T * bg_color[0];
        const float out_g_val = C1 + T * bg_color[1];
        const float out_b = C2 + T * bg_color[2];
        e_r = gt_image[pix_id] - out_r;
        e_g = gt_image[hw + pix_id] - out_g_val;
        e_b = gt_image[2 * hw + pix_id] - out_b;
        pix_se = (double)e_r * (double)e_r + (double)e_g * (double)e_g + (double)e_b * (double)e_b;
    }

    // Reduce squared error across tile (1 atomicAdd per tile)
    typedef cub::BlockReduce<double, BLOCK_X, cub::BLOCK_REDUCE_WARP_REDUCTIONS, BLOCK_Y> BlockReduceD;
    __shared__ typename BlockReduceD::TempStorage mse_temp_storage;
    const double tile_se = BlockReduceD(mse_temp_storage).Sum(pix_se);
    if (rank == 0 && tile_se > 0.0) {
        atomicAdd(out_mse_sum, tile_se);
    }
    block.sync();

    // ---- Phase B: Lockstep front-to-back weight & residual accumulation with warp shuffle ----
    bool done_b = !inside;
    float T_b = 1.0f;
    toDo = total_in_tile;

    for (int i = 0; i < rounds; ++i, toDo -= BLOCK_SIZE) {
        if (__syncthreads_count(done_b) == BLOCK_SIZE)
            break;

        const int progress = i * BLOCK_SIZE + static_cast<int>(rank);
        if (range.x + progress < range.y) {
            const int coll_id = static_cast<int>(point_list[range.x + progress]);
            collected_id[rank] = coll_id;
            collected_xy[rank] = points_xy_image[coll_id];
            collected_conic_opacity[rank] = conic_opacity[coll_id];
        }
        block.sync();

        const int batch_n = min(BLOCK_SIZE, toDo);
        for (int j = 0; j < batch_n; ++j) {
            if (__all_sync(0xffffffffu, done_b))
                break;
            float w_lane = 0.0f;
            if (!done_b) {
                const float2 xy = collected_xy[j];
                const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
                const float4 con_o = collected_conic_opacity[j];
                const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
                if (power <= 0.0f) {
                    const float alpha = min(0.99f, con_o.w * expf(power));
                    if (alpha >= 1.0f / 255.0f) {
                        const float test_T = T_b * (1.0f - alpha);
                        if (test_T < 0.0001f) {
                            done_b = true;
                        } else {
                            w_lane = alpha * T_b;
                            T_b = test_T;
                        }
                    }
                }
            }
            if (__any_sync(0xffffffffu, w_lane > 0.0f)) {
                float wr = w_lane * e_r;
                float wg = w_lane * e_g;
                float wb = w_lane * e_b;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    w_lane += __shfl_down_sync(0xffffffffu, w_lane, offset);
                    wr     += __shfl_down_sync(0xffffffffu, wr, offset);
                    wg     += __shfl_down_sync(0xffffffffu, wg, offset);
                    wb     += __shfl_down_sync(0xffffffffu, wb, offset);
                }
                if ((lane_id == 0) && (w_lane > 0.0f)) {
                    const int gid = collected_id[j];
                    atomicAdd(&out_W[gid], w_lane);
                    atomicAdd(&out_g[gid * 3 + 0], wr);
                    atomicAdd(&out_g[gid * 3 + 1], wg);
                    atomicAdd(&out_g[gid * 3 + 2], wb);
                }
            }
        }
    }
}

// Per-Gaussian accumulation in 100% coalesced Structure-of-Arrays (SoA) layout:
//   A_triu: (136, P) upper-triangular entries (r <= c) of A_i = sum_k W_ik * Y_ik * Y_ik^T
//   b_soa:  (48, P)  flattened (16, 3) entries of b_i = sum_k Y_ik * g_ik^T
//   W_sum:  (P,)     total transmittance weight sum
// Zero atomics (1 thread per Gaussian), 100% coalesced 128-byte transactions, 47% less VRAM.
__global__ void accumulateSHNormalEqsCUDA(
    const int P,
    const float* __restrict__ means3D,
    const float* __restrict__ cam_pos,
    const bool* __restrict__ clamped,
    const float* __restrict__ view_W,
    const float* __restrict__ view_g,
    float* __restrict__ A_triu,
    float* __restrict__ b_soa,
    float* __restrict__ W_sum)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P)
        return;

    const float W = view_W[idx];
    if (W <= 1e-7f)
        return;

    float g0 = view_g[idx * 3 + 0];
    float g1 = view_g[idx * 3 + 1];
    float g2 = view_g[idx * 3 + 2];
    if (clamped[3 * idx + 0] && g0 < 0.0f) g0 = 0.0f;
    if (clamped[3 * idx + 1] && g1 < 0.0f) g1 = 0.0f;
    if (clamped[3 * idx + 2] && g2 < 0.0f) g2 = 0.0f;

    const float dx = means3D[idx * 3 + 0] - cam_pos[0];
    const float dy = means3D[idx * 3 + 1] - cam_pos[1];
    const float dz = means3D[idx * 3 + 2] - cam_pos[2];
    const float inv_len = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1e-24f));
    const float x = dx * inv_len;
    const float y = dy * inv_len;
    const float z = dz * inv_len;
    const float xx = x * x, yy = y * y, zz = z * z;
    const float xy = x * y, yz = y * z, xz = x * z;

    float Y[16];
    Y[0]  = SH_C0;
    Y[1]  = -SH_C1 * y;
    Y[2]  =  SH_C1 * z;
    Y[3]  = -SH_C1 * x;
    Y[4]  =  SH_C2[0] * xy;
    Y[5]  =  SH_C2[1] * yz;
    Y[6]  =  SH_C2[2] * (2.0f * zz - xx - yy);
    Y[7]  =  SH_C2[3] * xz;
    Y[8]  =  SH_C2[4] * (xx - yy);
    Y[9]  =  SH_C3[0] * y * (3.0f * xx - yy);
    Y[10] =  SH_C3[1] * xy * z;
    Y[11] =  SH_C3[2] * y * (4.0f * zz - xx - yy);
    Y[12] =  SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
    Y[13] =  SH_C3[4] * x * (4.0f * zz - xx - yy);
    Y[14] =  SH_C3[5] * z * (xx - yy);
    Y[15] =  SH_C3[6] * x * (xx - 3.0f * yy);

    const int64_t stride = static_cast<int64_t>(P);
    int64_t u = 0;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float wYr = W * Y[r];
        #pragma unroll
        for (int c = r; c < 16; ++c) {
            A_triu[u * stride + idx] += wYr * Y[c];
            ++u;
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float Yr = Y[r];
        b_soa[(static_cast<int64_t>(r) * 3 + 0) * stride + idx] += Yr * g0;
        b_soa[(static_cast<int64_t>(r) * 3 + 1) * stride + idx] += Yr * g1;
        b_soa[(static_cast<int64_t>(r) * 3 + 2) * stride + idx] += Yr * g2;
    }

    W_sum[idx] += W;
}

inline char* ensure_byte_buffer(torch::Tensor& buf, size_t required_bytes) {
    if (buf.numel() < static_cast<int64_t>(required_bytes)) {
        buf.resize_({ static_cast<int64_t>(required_bytes) });
    }
    return reinterpret_cast<char*>(buf.data_ptr());
}

}  // namespace kinegs_sh_mm

void AccumulateSHMMViewCUDA(
    const torch::Tensor& background,
    const torch::Tensor& means3D,
    const torch::Tensor& opacity,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const float scale_modifier,
    const torch::Tensor& dc,
    const torch::Tensor& sh,
    const int degree,
    const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
    const torch::Tensor& campos,
    const float mult,
    const float tan_fovx,
    const float tan_fovy,
    const torch::Tensor& gt_image,
    torch::Tensor& A_accum,
    torch::Tensor& b_accum,
    torch::Tensor& W_sum,
    torch::Tensor& mse_sum,
    torch::Tensor& view_W,
    torch::Tensor& view_g,
    torch::Tensor& geomBuffer,
    torch::Tensor& binningBuffer,
    torch::Tensor& imgBuffer)
{
    const int P = static_cast<int>(means3D.size(0));
    if (P == 0) return;
    TORCH_CHECK(degree == 3 && sh.size(1) == 15, "AccumulateSHMMViewCUDA requires degree-3 SH (15 rest coeffs).");
    const int H = static_cast<int>(gt_image.size(1));
    const int W = static_cast<int>(gt_image.size(2));
    const int M = static_cast<int>(sh.size(1));

    const c10::cuda::CUDAGuard guard(means3D.device());
    const float focal_y = H / (2.0f * tan_fovy);
    const float focal_x = W / (2.0f * tan_fovx);

    char* geom_ptr = kinegs_sh_mm::ensure_byte_buffer(geomBuffer, CudaRasterizer::required<CudaRasterizer::GeometryState>(P));
    CudaRasterizer::GeometryState geomState = CudaRasterizer::GeometryState::fromChunk(geom_ptr, P);

    dim3 tile_grid((W + BLOCK_X - 1) / BLOCK_X, (H + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);

    const size_t pixels = static_cast<size_t>(W) * H;
    const size_t tiles = static_cast<size_t>(tile_grid.x) * tile_grid.y;
    char* img_ptr = kinegs_sh_mm::ensure_byte_buffer(
        imgBuffer, CudaRasterizer::required<CudaRasterizer::ImageState>(pixels, tiles));
    CudaRasterizer::ImageState imgState = CudaRasterizer::ImageState::fromChunk(img_ptr, pixels, tiles);

    // 1. Reuse FastGS preprocess (projection, conic, degree-3 SH -> RGB + clamped flags)
    FORWARD::preprocess(
        P, degree, M,
        means3D.data_ptr<float>(),
        reinterpret_cast<const glm::vec3*>(scales.data_ptr<float>()),
        scale_modifier,
        reinterpret_cast<const glm::vec4*>(rotations.data_ptr<float>()),
        opacity.data_ptr<float>(),
        dc.data_ptr<float>(),
        sh.data_ptr<float>(),
        geomState.clamped,
        nullptr,
        nullptr,
        viewmatrix.data_ptr<float>(),
        projmatrix.data_ptr<float>(),
        reinterpret_cast<const glm::vec3*>(campos.data_ptr<float>()),
        mult,
        W, H,
        focal_x, focal_y,
        tan_fovx, tan_fovy,
        geomState.internal_radii,
        geomState.means2D,
        geomState.depths,
        geomState.cov3D,
        geomState.rgb,
        geomState.conic_opacity,
        tile_grid,
        geomState.tiles_touched,
        false);

    cub::DeviceScan::InclusiveSum(
        geomState.scanning_space, geomState.scan_size,
        geomState.tiles_touched, geomState.point_offsets, P);

    int num_rendered = 0;
    cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost);
    if (num_rendered <= 0) {
        return;
    }

    // 2. Reuse dynamic 32-bit tile-depth sorting (with 64-bit fallback)
    uint32_t* sorted_point_list = nullptr;
    const uint32_t total_tiles = tile_grid.x * tile_grid.y;
    const int bit = getHigherMsb(total_tiles);
    const int depth_bits = 32 - bit;
    const bool use_short_keys = bit <= 16;
    cudaMemsetAsync(imgState.ranges, 0, total_tiles * sizeof(uint2));

    if (use_short_keys) {
        char* bin_ptr = kinegs_sh_mm::ensure_byte_buffer(binningBuffer, CudaRasterizer::required<ShortKeyBinningState>(num_rendered));
        ShortKeyBinningState shortBinning = ShortKeyBinningState::fromChunk(bin_ptr, num_rendered);
        duplicateWithKeysShortKey<<<(P + 255) / 256, 256>>>(
            P, mult, geomState.means2D, geomState.depths, geomState.point_offsets,
            shortBinning.point_list_keys_unsorted, shortBinning.point_list_unsorted,
            geomState.conic_opacity, geomState.tiles_touched, tile_grid, depth_bits);
        cub::DeviceRadixSort::SortPairs(
            shortBinning.list_sorting_space, shortBinning.sorting_size,
            shortBinning.point_list_keys_unsorted, shortBinning.point_list_keys,
            shortBinning.point_list_unsorted, shortBinning.point_list,
            num_rendered, 0, 32);
        identifyTileRangesShortKey<<<(num_rendered + 255) / 256, 256>>>(
            num_rendered, shortBinning.point_list_keys, imgState.ranges, depth_bits, total_tiles);
        sorted_point_list = shortBinning.point_list;
    } else {
        char* bin_ptr = kinegs_sh_mm::ensure_byte_buffer(binningBuffer, CudaRasterizer::required<CudaRasterizer::BinningState>(num_rendered));
        CudaRasterizer::BinningState binningState = CudaRasterizer::BinningState::fromChunk(bin_ptr, num_rendered);
        duplicateWithKeys<<<(P + 255) / 256, 256>>>(
            P, mult, geomState.means2D, geomState.depths, geomState.point_offsets,
            binningState.point_list_keys_unsorted, binningState.point_list_unsorted,
            geomState.conic_opacity, geomState.tiles_touched, tile_grid);
        cub::DeviceRadixSort::SortPairs(
            binningState.list_sorting_space, binningState.sorting_size,
            binningState.point_list_keys_unsorted, binningState.point_list_keys,
            binningState.point_list_unsorted, binningState.point_list,
            num_rendered, 0, 32 + bit);
        identifyTileRanges<<<(num_rendered + 255) / 256, 256>>>(
            num_rendered, binningState.point_list_keys, imgState.ranges);
        sorted_point_list = binningState.point_list;
    }

    // 3. Single-pass 2-phase tile accumulation of (W_ik, g_ik) + tile MSE
    cudaMemsetAsync(view_W.data_ptr<float>(), 0, static_cast<size_t>(P) * sizeof(float));
    cudaMemsetAsync(view_g.data_ptr<float>(), 0, static_cast<size_t>(P) * 3 * sizeof(float));

    kinegs_sh_mm::shMMAccumTileCUDA<NUM_CHAFFELS><<<tile_grid, block>>>(
        imgState.ranges,
        sorted_point_list,
        W, H,
        geomState.means2D,
        geomState.rgb,
        geomState.conic_opacity,
        background.data_ptr<float>(),
        gt_image.data_ptr<float>(),
        view_W.data_ptr<float>(),
        view_g.data_ptr<float>(),
        mse_sum.data_ptr<double>());

    // 4. Per-Gaussian outer product accumulation A_i += W_ik * Y_ik * Y_ik^T, b_i += Y_ik * g_ik^T
    kinegs_sh_mm::accumulateSHNormalEqsCUDA<<<(P + 255) / 256, 256>>>(
        P,
        means3D.data_ptr<float>(),
        campos.data_ptr<float>(),
        geomState.clamped,
        view_W.data_ptr<float>(),
        view_g.data_ptr<float>(),
        A_accum.data_ptr<float>(),
        b_accum.data_ptr<float>(),
        W_sum.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
