# KineGS differentiable Gaussian rasterizer

KineGS v1 bundles version 1.1.2 of the `kinegs-rasterization` package.
Install from this directory in an environment with CUDA-enabled PyTorch,
a matching CUDA toolkit, a compatible C++ compiler, setuptools, and wheel.
Ninja speeds up the build.

```sh
python -m pip install --no-build-isolation .
```

On Windows with PyTorch 2.1, run the command in an x64 Visual Studio developer
command prompt with `DISTUTILS_USE_SDK=1`. The build uses the bundled CUDA
sources and GLM headers. The package can also be installed by passing this
directory as the argument to `pip install`.

```python
from diff_gaussian_rasterization_kinegs import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
    KineGSRasterizer,
)

# GaussianRasterizer is the FastGS reference used for evaluation.
# KineGSRasterizer is the training backend.
# Construct either with raster_settings=settings.
```

The `_C` extension contains the FastGS reference forward pass used for
evaluation. Training uses `_KineGS` with the SprintGS two-value warp shuffle
and 32-bit sort keys when tile IDs fit in 16 bits. Larger tile grids use
64-bit keys. The training extension exports `accumulate_sh_mm_view` for
closed-form SH statistics. The trainer uses `rasterize_raw` and
`backward_raw_accum` for on-demand activation and gradient accumulation
in caller-owned FP32 buffers on the default CUDA stream.

Version 1.1.1 sizes tile metadata by the tile grid and stores one reverse-map
entry per bucket. The second integer in the training forward result is the
allocated bucket capacity. Backward launches against that capacity and
reads the active count from the device scan before accessing bucket state.
The initial pair count still crosses to the host to size the depth sort.

Version 1.1.2 keeps the FastGS reference sort and blend for evaluation. The `_C` forward returns RGB and projected radii using only the forward workspace.

## Source and license scope

The stock CUDA, bindings, Python rasterizer facade, and GLM headers come
from [FastGS at commit 44e02a5c](https://github.com/fastgs/FastGS/commit/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f).
KineGS changes are released for non-commercial research or evaluation.

| Files | License and scope |
| --- | --- |
| `cuda_rasterizer/auxiliary.h`, `cuda_rasterizer/config.h`, `cuda_rasterizer/forward.cu`, `cuda_rasterizer/rasterizer_impl.cu` | The FastGS reference code retains the [rasterizer license](LICENSE.md) and [FastGS MIT](LICENSE-FastGS.txt) where applicable, including the upstream Speedy-Splat notices. KineGS workspace changes in `forward.cu` and `rasterizer_impl.cu` follow the [KineGS license](LICENSE-KineGS.txt). |
| `cuda_rasterizer/backward.h`, `cuda_rasterizer/forward.h`, `cuda_rasterizer/rasterizer.h`, `cuda_rasterizer/rasterizer_impl.h` | Shared declarations retain the rasterizer and FastGS terms on inherited portions. KineGS declarations and workspace changes follow the [KineGS license](LICENSE-KineGS.txt). |
| `ext.cpp`, `rasterize_points.cu`, `rasterize_points.h`, `diff_gaussian_rasterization_kinegs/__init__.py` | Inherited portions retain the rasterizer and FastGS terms. KineGS changes include the reference and training binding split, the raw-parameter interfaces, and the training autograd wrapper. These changes follow the KineGS license. |
| `kinegs_cuda/backward.cu` | Inherited FastGS and original 3DGS terms, including the [Taming-3DGS authors' MIT terms](LICENSE-Taming-3DGS.md) for their backward changes. KineGS changes follow the KineGS license. |
| `kinegs_cuda/forward.cu`, `kinegs_cuda/rasterizer_impl.cu`, `kinegs_cuda/penny_short_keys.cuh` | Inherited FastGS and rasterizer terms, including the Speedy-Splat portions. KineGS changes follow the KineGS license. |
| `kinegs_cuda/fused_raw_backward.cuh` | KineGS contributions and inherited 3DGS/FastGS formulas under the terms marked in the file. |
| `kinegs_cuda/closed_form_sh_mm.cuh` | KineGS contributions and inherited FastGS or original 3DGS portions as marked in the files. |
| `kinegs_cuda/bindings.cpp`, `setup.py`, `MANIFEST.in`, `README.md` | KineGS license. |
| `third_party/glm/glm/` | Upstream GLM headers, governed by the [GLM license](third_party/glm/copying.txt). |
| `LICENSE*.md` and `LICENSE-*.txt` | Copies of the corresponding license texts, including the [original 3DGS license](LICENSE-Original-3DGS.md). |
