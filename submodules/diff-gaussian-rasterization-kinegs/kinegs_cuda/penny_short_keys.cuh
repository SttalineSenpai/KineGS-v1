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
// This is built upon Speedy-Splat — many thanks for their excellent work.

// Dynamic 32-bit Gaussian-tile sort keys follow VkSplat Sec. 4.4 and PennyGS Sec. 3.3.
// https://arxiv.org/html/2605.00219v1
// https://arxiv.org/html/2611.27525v1#S3.SS3
//
// Pack tile_id in the high tile_bits bits and quantized depth in the remaining bits.
// The caller uses 32-bit keys when tile_bits <= 16 and
// falls back to 64-bit keys otherwise.
#pragma once

#include <stdint.h>
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cooperative_groups.h>
#include "auxiliary.h"
#include "rasterizer_impl.h"

// Binning workspace for 32-bit sort keys.
// Keeps `point_list` as the first 128-byte aligned pointer so Rasterizer::backward
// reads the exact same offset as the standard 64-bit BinningState.
struct ShortKeyBinningState {
    size_t sorting_size;
    uint32_t* point_list;
    uint32_t* point_list_unsorted;
    uint32_t* point_list_keys;
    uint32_t* point_list_keys_unsorted;
    char* list_sorting_space;

    static ShortKeyBinningState fromChunk(char*& chunk, size_t P) {
        ShortKeyBinningState binning;
        CudaRasterizer::obtain(chunk, binning.point_list, P, 128);
        CudaRasterizer::obtain(chunk, binning.point_list_unsorted, P, 128);
        CudaRasterizer::obtain(chunk, binning.point_list_keys, P, 128);
        CudaRasterizer::obtain(chunk, binning.point_list_keys_unsorted, P, 128);
        cub::DeviceRadixSort::SortPairs(
            nullptr, binning.sorting_size,
            binning.point_list_keys_unsorted, binning.point_list_keys,
            binning.point_list_unsorted, binning.point_list, P);
        CudaRasterizer::obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
        return binning;
    }
};

// Emit a short key for each tile intersection. The frustum check guarantees
// positive depth, so truncating the unsigned float bits preserves nondecreasing
// depth order. Distinct depths can quantize to the same key.
__device__ inline uint32_t processTilesShortKey(
    const float4 con_o, const float disc, const float t, const float2 p,
    float2 bbox_min, float2 bbox_max,
    float2 bbox_argmin, float2 bbox_argmax,
    int2 rect_min, int2 rect_max,
    const dim3 grid, const bool isY,
    uint32_t idx, uint32_t off, float depth,
    int depth_bits,
    uint32_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted)
{
    float BLOCK_U = isY ? BLOCK_Y : BLOCK_X;
    float BLOCK_V = isY ? BLOCK_X : BLOCK_Y;

    if (isY) {
        rect_min = {rect_min.y, rect_min.x};
        rect_max = {rect_max.y, rect_max.x};
        bbox_min = {bbox_min.y, bbox_min.x};
        bbox_max = {bbox_max.y, bbox_max.x};
        bbox_argmin = {bbox_argmin.y, bbox_argmin.x};
        bbox_argmax = {bbox_argmax.y, bbox_argmax.x};
    }

    uint32_t tiles_count = 0;
    float2 intersect_min_line, intersect_max_line;
    float ellipse_min, ellipse_max;
    float min_line, max_line;

    intersect_max_line = {bbox_max.y, bbox_min.y};
    min_line = rect_min.x * BLOCK_U;
    if (bbox_min.x <= min_line) {
        intersect_min_line = computeEllipseIntersection(
            con_o, disc, t, p, isY, rect_min.x * BLOCK_U);
    } else {
        intersect_min_line = intersect_max_line;
    }

    // KineGS fills all (32 - tile_bits) low bits by truncating the positive float.
    const uint32_t depth_mask = (1u << depth_bits) - 1u;
    const uint32_t depth_q = (__float_as_uint(depth) >> (31 - depth_bits)) & depth_mask;

    for (int u = rect_min.x; u < rect_max.x; ++u) {
        max_line = min_line + BLOCK_U;
        if (max_line <= bbox_max.x) {
            intersect_max_line = computeEllipseIntersection(
                con_o, disc, t, p, isY, max_line);
        }

        if (min_line <= bbox_argmin.y && bbox_argmin.y < max_line) {
            ellipse_min = bbox_min.y;
        } else {
            ellipse_min = min(intersect_min_line.x, intersect_max_line.x);
        }

        if (min_line <= bbox_argmax.y && bbox_argmax.y < max_line) {
            ellipse_max = bbox_max.y;
        } else {
            ellipse_max = max(intersect_min_line.y, intersect_max_line.y);
        }

        int min_tile_v = max(rect_min.y, min(rect_max.y, (int)(ellipse_min / BLOCK_V)));
        int max_tile_v = min(rect_max.y, max(rect_min.y, (int)(ellipse_max / BLOCK_V + 1)));

        tiles_count += max_tile_v - min_tile_v;
        if (gaussian_keys_unsorted != nullptr) {
            for (int v = min_tile_v; v < max_tile_v; v++) {
                uint32_t tile_id = isY ? (uint32_t)(u * grid.x + v) : (uint32_t)(v * grid.x + u);
                gaussian_keys_unsorted[off] = (tile_id << depth_bits) | depth_q;
                gaussian_values_unsorted[off] = idx;
                off++;
            }
        }
        intersect_min_line = intersect_max_line;
        min_line = max_line;
    }
    return tiles_count;
}

__device__ inline uint32_t duplicateToTilesTouchedShortKey(
    const float2 p, const float4 con_o, const dim3 grid, const float mult,
    uint32_t idx, uint32_t off, float depth,
    int depth_bits,
    uint32_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted)
{
    float disc = con_o.y * con_o.y - con_o.x * con_o.z;
    if (con_o.x <= 0 || con_o.z <= 0 || disc >= 0) {
        return 0;
    }

    float t = 2.0f * log(con_o.w * 255.0f);
    t = mult * t;

    float x_term = sqrt(-(con_o.y * con_o.y * t) / (disc * con_o.x));
    x_term = (con_o.y < 0) ? x_term : -x_term;
    float y_term = sqrt(-(con_o.y * con_o.y * t) / (disc * con_o.z));
    y_term = (con_o.y < 0) ? y_term : -y_term;

    float2 bbox_argmin = { p.y - y_term, p.x - x_term };
    float2 bbox_argmax = { p.y + y_term, p.x + x_term };

    float2 bbox_min = {
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmin.x).x,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmin.y).x
    };
    float2 bbox_max = {
        computeEllipseIntersection(con_o, disc, t, p, true, bbox_argmax.x).y,
        computeEllipseIntersection(con_o, disc, t, p, false, bbox_argmax.y).y
    };

    int2 rect_min = {
        max(0, min((int)grid.x, (int)(bbox_min.x / BLOCK_X))),
        max(0, min((int)grid.y, (int)(bbox_min.y / BLOCK_Y)))
    };
    int2 rect_max = {
        max(0, min((int)grid.x, (int)(bbox_max.x / BLOCK_X + 1))),
        max(0, min((int)grid.y, (int)(bbox_max.y / BLOCK_Y + 1)))
    };

    int y_span = rect_max.y - rect_min.y;
    int x_span = rect_max.x - rect_min.x;
    if (y_span * x_span == 0) {
        return 0;
    }

    bool isY = y_span < x_span;
    return processTilesShortKey(
        con_o, disc, t, p,
        bbox_min, bbox_max,
        bbox_argmin, bbox_argmax,
        rect_min, rect_max,
        grid, isY,
        idx, off, depth,
        depth_bits,
        gaussian_keys_unsorted,
        gaussian_values_unsorted
    );
}

// Duplicate each Gaussian index and emit a 32-bit key for each tile it touches.
__global__ void duplicateWithKeysShortKey(
    int P,
    const float mult,
    const float2* points_xy,
    const float* depths,
    const uint32_t* offsets,
    uint32_t* gaussian_keys_unsorted,
    uint32_t* gaussian_values_unsorted,
    float4* con_o,
    uint32_t* tiles_touched,
    dim3 grid,
    int depth_bits)
{
    auto idx = cooperative_groups::this_grid().thread_rank();
    if (idx >= P)
        return;

    if (tiles_touched[idx] > 0) {
        uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
        duplicateToTilesTouchedShortKey(
            points_xy[idx], con_o[idx], grid, mult,
            idx, off, depths[idx],
            depth_bits,
            gaussian_keys_unsorted,
            gaussian_values_unsorted);
    }
}

// Identify tile ranges from the sorted 32-bit keys.
__global__ void identifyTileRangesShortKey(int L, uint32_t* point_list_keys, uint2* ranges, int depth_bits, uint32_t num_tiles) {
    auto idx = cooperative_groups::this_grid().thread_rank();
    if (idx >= L)
        return;

    uint32_t currtile = point_list_keys[idx] >> depth_bits;
    bool valid_tile = currtile < num_tiles;

    if (idx == 0) {
        if (valid_tile)
            ranges[currtile].x = 0;
    } else {
        uint32_t prevtile = point_list_keys[idx - 1] >> depth_bits;
        if (currtile != prevtile) {
            if (prevtile < num_tiles)
                ranges[prevtile].y = idx;
            if (valid_tile)
                ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1 && valid_tile)
        ranges[currtile].y = L;
}
