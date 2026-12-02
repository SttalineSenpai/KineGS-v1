# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE.

"""Load the optional CUDA kernel for projected-view statistics."""
import torch

from ._cuda_extensions import load_cuda_extension


def load_view_stats_kernel():
    load_cuda_extension('view_stats')
    return torch.ops.kinegs_cuda.accumulate_view_stats_
