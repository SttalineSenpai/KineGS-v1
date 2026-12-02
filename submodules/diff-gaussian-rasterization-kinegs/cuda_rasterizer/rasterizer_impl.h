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
// See README.md for the scope of each license.

#pragma once

#include <iostream>
#include <vector>
#include "rasterizer.h"
#include <cuda_runtime_api.h>

namespace CudaRasterizer
{
	template <typename T>
	static void obtain(char*& chunk, T*& ptr, std::size_t count, std::size_t alignment)
	{
		std::size_t offset = (reinterpret_cast<std::uintptr_t>(chunk) + alignment - 1) & ~(alignment - 1);
		ptr = reinterpret_cast<T*>(offset);
		chunk = reinterpret_cast<char*>(ptr + count);
	}

	struct GeometryState
	{
		size_t scan_size;
		float* depths;
		char* scanning_space;
#ifdef KINEGS_TRAINING
		bool* clamped;
		int* internal_radii;
#endif
		float2* means2D;
#ifdef KINEGS_TRAINING
		float* cov3D;
#endif
		float4* conic_opacity;
		float* rgb;
		uint32_t* point_offsets;
		uint32_t* tiles_touched;

		static GeometryState fromChunk(char*& chunk, size_t P);
	};

#ifdef KINEGS_TRAINING
	struct ImageState
	{
		uint32_t *bucket_count;
		uint32_t *bucket_offsets;
		size_t bucket_count_scan_size;
		char * bucket_count_scanning_space;
		float* pixel_colors;
		uint32_t* max_contrib;

		uint2* ranges;
		uint32_t* n_contrib;
		float* accum_alpha;

		static ImageState fromChunk(char*& chunk, size_t pixels, size_t tiles);
	};
#endif

	struct BinningState
	{
		size_t scan_size;
		size_t sorting_size;
		uint64_t* point_list_keys_unsorted;
		uint64_t* point_list_keys;
		uint32_t* point_list_unsorted;
		uint32_t* point_list;
		int* scan_src;
		int* scan_dst;
		char* scan_space;
		char* list_sorting_space;

		static BinningState fromChunk(char*& chunk, size_t P);
	};

#ifdef KINEGS_TRAINING
	struct SampleState
	{
		uint32_t *bucket_to_tile;
		float *T;
		float *ar;
		static SampleState fromChunk(char*& chunk, size_t C);
	};
#endif

	template<typename T, typename... Sizes>
	size_t required(Sizes... sizes)
	{
		char* size = nullptr;
		T::fromChunk(size, sizes...);
		return ((size_t)size) + 128;
	}
};