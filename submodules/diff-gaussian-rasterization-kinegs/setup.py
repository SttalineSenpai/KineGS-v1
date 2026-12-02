# Copyright (c) 2026 KineGS contributors
# Use and redistribution terms are in LICENSE-KineGS.txt.

from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parent
PACKAGE = "diff_gaussian_rasterization_kinegs"
INCLUDES = [str(ROOT / "third_party/glm"), str(ROOT / "cuda_rasterizer"), str(ROOT)]

setup(
    name="kinegs-rasterization",
    version="1.1.2",
    description="KineGS differentiable Gaussian rasterizer and FastGS control",
    packages=[PACKAGE],
    license_files=[
        "LICENSE.md",
        "LICENSE-KineGS.txt",
        "LICENSE-FastGS.txt",
        "LICENSE-Taming-3DGS.md",
        "LICENSE-Original-3DGS.md",
        "third_party/glm/copying.txt",
    ],
    ext_modules=[
        CUDAExtension(
            PACKAGE + "._C",
            sources=[
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "rasterize_points.cu",
                "ext.cpp",
            ],
            include_dirs=INCLUDES,
        ),
        CUDAExtension(
            PACKAGE + "._KineGS",
            sources=[
                "kinegs_cuda/rasterizer_impl.cu",
                "kinegs_cuda/forward.cu",
                "kinegs_cuda/backward.cu",
                "rasterize_points.cu",
                "kinegs_cuda/bindings.cpp",
            ],
            include_dirs=INCLUDES,
            define_macros=[("KINEGS_TRAINING", "1")],
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
