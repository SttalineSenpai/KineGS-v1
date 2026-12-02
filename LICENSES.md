# KineGS v1 file-level license scope

[LICENSE](LICENSE) covers the KineGS contributions and permits use,
modification and redistribution for non-commercial research or evaluation.
For mixed files, the upstream terms below apply to the inherited portions.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) links each upstream text and
describes the build-time dependencies. This index covers the v1 release,
including the BF16 Adam and deferred SH implementation and the bundled
rasterizer version 1.1.2.

## License identifiers

| Identifier | Text and scope |
| --- | --- |
| KineGS research | [KineGS Non-Commercial Research and Evaluation License](LICENSE) |
| Original 3DGS | [Gaussian-Splatting License](licenses/Gaussian-Splatting.md) used for inherited original 3DGS code |
| Rasterizer | [Gaussian-Splatting License](licenses/FastGS-Rasterizer.md) shipped by the locked FastGS rasterizer and Speedy-Splat rasterizer |
| FastGS MIT | [FastGS MIT](licenses/FastGS-MIT.txt) for FastGS-authored portions |
| Taming MIT | [Taming-3DGS MIT](licenses/Taming-3DGS-MIT.md) for the modifications made by the Taming-3DGS authors |
| pytorch-ssim MIT | [Evan Su's pytorch-ssim MIT](licenses/Pytorch-SSIM-MIT.txt) |
| fused-ssim MIT | [Rahul Goel's fused-ssim MIT](licenses/Fused-SSIM-MIT.txt) |
| simple-knn | [Gaussian-Splatting License](licenses/Simple-KNN.md) shipped by the locked simple-knn component |

## Files in the source release

| File | Applicable license and scope |
| --- | --- |
| [`.gitattributes`](.gitattributes) | KineGS research. |
| [`.gitignore`](.gitignore) | KineGS research. |
| [`KineGS.cmd`](KineGS.cmd) | KineGS research. |
| [`kinegs/__init__.py`](kinegs/__init__.py) | KineGS research. |
| [`kinegs/__main__.py`](kinegs/__main__.py) | KineGS research. |
| [`kinegs/_closed_form_sh.py`](kinegs/_closed_form_sh.py) | KineGS research. |
| [`kinegs/_cuda_extensions.py`](kinegs/_cuda_extensions.py) | KineGS research. |
| [`kinegs/_higs_adam.py`](kinegs/_higs_adam.py) | KineGS research. |
| [`kinegs/_view_stats.py`](kinegs/_view_stats.py) | KineGS research. |
| [`kinegs/benchmark.py`](kinegs/benchmark.py) | KineGS research. |
| [`kinegs/core.py`](kinegs/core.py) | KineGS research for KineGS contributions. Original 3DGS and FastGS MIT for inherited portions of the trainer and model, including camera projection and Gaussian model/optimizer helpers. pytorch-ssim MIT for its contribution to the window-11 SSIM implementation. |
| [`kinegs/cuda/higs_adam.cpp`](kinegs/cuda/higs_adam.cpp) | KineGS research. |
| [`kinegs/cuda/higs_adam.cu`](kinegs/cuda/higs_adam.cu) | KineGS research. |
| [`kinegs/cuda/tile_loss.cpp`](kinegs/cuda/tile_loss.cpp) | KineGS research. |
| [`kinegs/cuda/tile_loss.cu`](kinegs/cuda/tile_loss.cu) | KineGS research. |
| [`kinegs/cuda/view_stats.cpp`](kinegs/cuda/view_stats.cpp) | KineGS research. |
| [`kinegs/cuda/view_stats.cu`](kinegs/cuda/view_stats.cu) | KineGS research. |
| [`kinegs/runtime.py`](kinegs/runtime.py) | KineGS research. |
| [`LICENSE`](LICENSE) | Contains the KineGS research license text. |
| [`LICENSES.md`](LICENSES.md) | KineGS research. |
| [`licenses/FastGS-MIT.txt`](licenses/FastGS-MIT.txt) | Contains the locked FastGS MIT text. |
| [`licenses/FastGS-Rasterizer.md`](licenses/FastGS-Rasterizer.md) | Contains the shared FastGS and Speedy-Splat rasterizer license text. |
| [`licenses/Fused-SSIM-MIT.txt`](licenses/Fused-SSIM-MIT.txt) | Contains the pinned fused-ssim MIT text. |
| [`licenses/Gaussian-Splatting.md`](licenses/Gaussian-Splatting.md) | Contains the original Gaussian-Splatting License, also supplied by Taming-3DGS as its original-code license. |
| [`licenses/Pytorch-SSIM-MIT.txt`](licenses/Pytorch-SSIM-MIT.txt) | Contains MIT terms with the notice for Evan Su identified in the original Gaussian-Splatting License. |
| [`licenses/Simple-KNN.md`](licenses/Simple-KNN.md) | Contains the pinned simple-knn license text. |
| [`licenses/Taming-3DGS-MIT.md`](licenses/Taming-3DGS-MIT.md) | Contains the Taming-3DGS rasterizer branch license text. |
| [`README.md`](README.md) | KineGS research. |
| [`README.zh-CN.md`](README.zh-CN.md) | KineGS research. |
| [`requirements.txt`](requirements.txt) | KineGS research. |
| [`tests/test_core_invariants.py`](tests/test_core_invariants.py) | KineGS research. |
| [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | KineGS research. |
| [`train.py`](train.py) | KineGS research. |

## Bundled sublibraries

| Source path | Applicable scope |
| --- | --- |
| [`submodules/diff-gaussian-rasterization-kinegs/`](submodules/diff-gaussian-rasterization-kinegs/README.md) | See the sublibrary's file-level scopes for the stock and KineGS rasterizers, bindings, license copies, and vendored GLM headers. |
| [`submodules/simple-knn/`](submodules/simple-knn/LICENSE.md) | All copied files retain the Gaussian-Splatting License. The KineGS-authored `MANIFEST.in` lists the packaged source headers and license. |
| [`submodules/fused-ssim/`](submodules/fused-ssim/LICENSE) | All copied files retain Rahul Goel's MIT license. The KineGS-authored `MANIFEST.in` lists the packaged source header and license. |

The default training pipeline uses the FastGS-derived rasterizer and
`simple-knn`. The original Gaussian-Splatting terms limit those
components and their derivatives to non-commercial research or evaluation.
The independently licensed MIT portions retain their upstream grants.
