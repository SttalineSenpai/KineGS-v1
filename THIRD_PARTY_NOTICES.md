# Third-party notices

## Backend and license texts

KineGSv1 is a source release for non-commercial research and evaluation.
The [root license](LICENSE) covers the KineGS contributions.
[File-level license scope](LICENSES.md) identifies inherited code and the
terms that apply to it. The release bundles rasterizer version 1.1.2 with
separate FastGS evaluation and KineGS training extensions.

- **FastGS and original 3DGS.** The bundled rasterizer, `simple-knn` and `fused-ssim` use source from FastGS at commit
  `44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f`. The FastGS MIT grant covers its
  applicable additions. The original 3DGS code and inherited rasterizer
  portions retain Inria and MPII's Gaussian-Splatting License, which permits
  redistribution under its terms for non-commercial research or evaluation.
  The sublibraries ship with their applicable license texts. [Rasterizer source](submodules/diff-gaussian-rasterization-kinegs/README.md)
  [FastGS MIT](licenses/FastGS-MIT.txt) · [Original 3DGS](licenses/Gaussian-Splatting.md) · [Rasterizer](licenses/FastGS-Rasterizer.md) · [simple-knn](licenses/Simple-KNN.md) · [Pinned upstream acknowledgments](https://github.com/fastgs/FastGS/blob/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f/README.md#acknowledgements)
- **Speedy-Splat.** The tile-intersection code in `penny_short_keys.cuh`
  adapts the FastGS functions that credit Speedy-Splat. The two upstream
  rasterizer license texts match.
  [FastGS auxiliary.h at the pinned revision](https://github.com/fastgs/FastGS/blob/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/auxiliary.h) · [Speedy-Splat rasterizer license](https://github.com/j-alex-hanson/speedy-splat-rasterizer/blob/b38abb6da7a7217999f8c5ec0e9219284464ffe0/LICENSE.md) · [Bundled text](licenses/FastGS-Rasterizer.md)
- **Taming-3DGS.** The per-Gaussian backward code inherited through FastGS
  includes the Taming-3DGS modifications. Copyright (c) 2024 The Authors.
  The MIT grant covers those modifications. The original 3DGS portions
  retain the Gaussian-Splatting License.
  [Taming-3DGS license](licenses/Taming-3DGS-MIT.md) · [Upstream change list](https://github.com/humansensinglab/taming-3dgs/blob/1207926e75a601c5d5134ae60c988340ea5c23d0/changes) · [Original license](licenses/Gaussian-Splatting.md)
- **SSIM implementations.** The window-11 eval function in `kinegs/core.py`
  follows the FastGS loss utility and the pytorch-ssim code it inherits.
  The original 3DGS license attributes that contribution to Evan Su (2017)
  and identifies it as MIT. The bundled `fused-ssim` source is
  Rahul Goel's MIT extension, Copyright (c) 2024 Rahul Goel.
  [pytorch-ssim MIT terms](licenses/Pytorch-SSIM-MIT.txt) · [Upstream MIT designation](https://github.com/Po-Hsun-Su/pytorch-ssim/blob/master/LICENSE.txt) · [fused-ssim license](licenses/Fused-SSIM-MIT.txt)
- **CUDA build dependencies.** The source build uses locally installed
  CUDA Toolkit 11.8, CUB, and PyTorch. The rasterizer includes the GLM headers
  from the same FastGS revision. Any redistribution of a compiled package
  must follow the terms for the dependencies it incorporates.
  [Bundled GLM license](submodules/diff-gaussian-rasterization-kinegs/third_party/glm/copying.txt)
  [CUDA 11.8 EULA](https://docs.nvidia.com/cuda/archive/11.8.0/eula/index.html) · [CUB license](https://github.com/NVIDIA/cub/blob/main/README.md#open-source-license)

## Method attributions

- **Shifted Tile SSIM and L1.** KineGS adapts the uniformly weighted, non-overlapping 16 × 16 SSIM tiles and per-step grid shift from PennyGS §3.5. KineGS uses a deterministic offset sequence, weights clipped boundary tiles by valid pixel count, and emits the joint image gradient for L1 and Tile SSIM in one CUDA kernel. [PennyGS §3.5](https://arxiv.org/html/2611.27525v1#S3.SS5) · [KineGS CUDA implementation](kinegs/cuda/tile_loss.cu)
- **Earlier work on the loss.** Channappayya et al. described non-overlapping block SSIM in 2008. Öztireli and Gross used shifted sets of non-overlapping, uniformly weighted SSIM windows for image downscaling in 2015. RTLoss combined tile-level SSIM and L1 on randomly sampled tiles from multiple views for 3DGS training in 2025. VkSplat evaluated the joint L1 and SSIM gradient in a single kernel in 2026. [Channappayya et al. §II-B](https://utw10503.utweb.utexas.edu/publications/2008/ssc_ratebounds_tip_sep08.pdf) · [Öztireli and Gross §§3.1–3.2](https://cgl.ethz.ch/Downloads/Publications/Papers/2015/Ozt15b/Ozt15b.pdf) · [RTLoss §3.2 and Algorithm 1](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Tile-wise_vs._Image-wise_Random-Tile_Loss_and_Training_Paradigm_for_Gaussian_ICCV_2025_paper.pdf) · [VkSplat §4.5](https://arxiv.org/html/2605.00219v1)
- **32-bit tile-depth sort keys.** VkSplat §4.4 describes dynamic bit allocation for the tile ID and depth. PennyGS §3.3 credits VkSplat and uses the short-key layout. KineGS adapts it by truncating positive floating-point depth bits and retains the 64-bit path when the computed tile ID bit count exceeds 16. [VkSplat §4.4](https://arxiv.org/html/2605.00219v1) · [PennyGS §3.3](https://arxiv.org/html/2611.27525v1#S3.SS3) · [KineGS short-key implementation](submodules/diff-gaussian-rasterization-kinegs/kinegs_cuda/penny_short_keys.cuh)
- **Two-value warp-shuffle backward.** The 32-Gaussian bucket structure comes from Taming-3DGS and is used in FastGS. KineGS follows SprintGS Appendix D.3 for reducing the per-step warp shuffle from nine values to two. [Taming-3DGS §4.1](https://humansensinglab.github.io/taming-3dgs/docs/paper_lite.pdf) · [SprintGS Appendix D.3](https://arxiv.org/html/2611.33796v1#A4.SS3) · [KineGS backward implementation](submodules/diff-gaussian-rasterization-kinegs/kinegs_cuda/backward.cu)
- **HiGS-inspired optimizer and storage order.** KineGS adapts stochastic rounding of BF16 Adam moments, visibility-grouped higher-order SH updates, and Morton storage order from HiGS. The KineGS implementation keeps model parameters in FP32, catches up skipped SH steps in its optimizer, and uses the bundled FastGS-derived rasterizer. [HiGS §§4.3–4.4 and Appendices C.2–C.4](https://arxiv.org/html/2611.31918v1) · [KineGS optimizer](kinegs/cuda/higs_adam.cu)
- **Training workspace and raw-parameter backward.** KineGS contributions
  include on-demand activation, reusable gradient buffers, compact per-tile
  state, and device-side consumption of the bucket count in rasterizer
  1.1.1. The projection and derivative formulas and the bucketed rendering
  scaffold retain their applicable upstream terms.
  [Rasterizer file-level scope](submodules/diff-gaussian-rasterization-kinegs/README.md#source-and-license-scope)
