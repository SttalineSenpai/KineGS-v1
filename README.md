<div align="center">

# KineGS v1: Kinematic Gaussian Splatting

### 3DGS in 10 seconds

<p>
  <img alt="Python 3.10 and 3.12" src="https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white" />
  <img alt="PyTorch 2.1.1 with CUDA 11.8" src="https://img.shields.io/badge/PyTorch_2.1.1-CUDA_11.8-EE4C2C?logo=pytorch&logoColor=white" />
  <img alt="PyTorch 2.8.0 with CUDA 12.8" src="https://img.shields.io/badge/PyTorch_2.8.0-CUDA_12.8-EE4C2C?logo=pytorch&logoColor=white" />
  <img alt="RTX 4090 32-scene mean training-loop time" src="https://img.shields.io/badge/RTX%204090-7.88s%20%2F%20scene-0F766E" />
  <img alt="License" src="https://img.shields.io/badge/License-Non--Commercial%20Research-64748B" />
</p>

**English** · [简体中文](./README.zh-CN.md)

[Benchmark Results](#benchmark-results) · [How KineGS Works](#how-kinegs-works) · [Installation](#installation) · [Usage](#usage) · [Repository Structure](#repository-structure) · [License](#license)

</div>

---

**KineGS v1** is a standalone, high-speed 3D Gaussian Splatting (3DGS) trainer. It combines trajectory and gradient-direction statistics for early density control, extrapolates Gaussian parameters using their optimization trajectories after regular densification stops, and integrates closed-form spherical-harmonic (SH) updates with fused CUDA kernels into training.

### Highlights

- **The 5,000-step release averaged 7.88 s per scene on an RTX 4090.** Across all 32 scenes, it is **12.68×** faster than FastGS Base 30k and **2.26×** faster than FastGS Prop 5k.
- **At 5,000 steps**, mean PSNR across the 32 scenes is **0.97 dB** higher than FastGS Prop, with LPIPS of **0.27802** versus **0.33022**.
- **Trajectory-based density control and secant extrapolation** — combines gradient direction, 3D trajectories, and view observations during density control, then extrapolates Gaussian parameters using post-freeze optimization trajectories and checks candidates against multi-view loss.
- **Closed-form color updates during training** — integrates visibility-weighted SH solves across all training views with adaptive Laplace–Beltrami regularization into a short training schedule, using fused CUDA kernels to accumulate the normal equations.
- **Custom CUDA kernels** — bundles a self-contained rasterizer (`diff-gaussian-rasterization-kinegs`) with a two-value warp-shuffle backward pass, dynamic 32-bit `[tile | depth]` sort keys, shifted `16×16` tile SSIM + L1 gradients, single-pass SH normal-equation accumulation using a coalesced structure-of-arrays (SoA) layout, and a fused backward pass for raw parameters. The optimizer also uses HiGS-inspired BF16 stochastic rounding, Morton ordering, and deferred SH updates.

---

## Benchmark Results

The table reports the KineGS v1 release configuration with the bundled rasterizer, 5,000 training steps, seed `0`, and training ground-truth images cached in VRAM. Each evaluation covers **32 COLMAP scenes** (15 DTU, 8 LLFF, 9 Mip-NeRF 360), using a single **NVIDIA RTX 3090**, **RTX 4090**, or **PRO 6000**.

P10 is the 10th percentile of held-out PSNR within a scene. Dataset and overall means weight scenes equally.

### Qualitative Comparison

![Qualitative comparison of FastGS and KineGS on Mip-NeRF 360 Room, Bonsai, and Bicycle](./assets/qualitative_mip360.png)

The red boxes mark the regions shown in the enlarged crops. Values are PSNR in dB; gains in parentheses are relative to FastGS Prop 5k.

### NVIDIA RTX 3090

| Dataset | Method | Iterations | PSNR ↑ | P10 ↑ | SSIM ↑ | LPIPS ↓ | Training time | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **DTU (15)** | `FastGS Base` | 30k | 28.8718 | 24.4221 | 0.87290 | 0.36067 | 255.40 s | 1.00× |
|  | `FastGS Prop` | 5k | 28.2900 | 24.2159 | 0.87160 | 0.37404 | 50.63 s | 5.04× |
|  | **`KineGS v1`** | 5k | **29.1419** | **24.5768** | **0.88406** | **0.34689** | **18.77 s** | **13.61×** |
| **LLFF (8)** | `FastGS Base` | 30k | 27.2228 | 25.6814 | 0.85246 | 0.17832 | 199.85 s | 1.00× |
|  | `FastGS Prop` | 5k | 26.4705 | 24.7945 | 0.83897 | 0.19472 | 41.05 s | 4.87× |
|  | **`KineGS v1`** | 5k | **27.3954** | **25.7829** | **0.85587** | **0.16911** | **16.54 s** | **12.08×** |
| **Mip-NeRF 360 (9)** | `FastGS Base` | 30k | **27.6212** | **24.7026** | **0.80220** | 0.26646 | 239.97 s | 1.00× |
|  | `FastGS Prop` | 5k | 26.2521 | 23.5957 | 0.75741 | 0.32143 | 49.86 s | 4.81× |
|  | **`KineGS v1`** | 5k | 27.4951 | 24.6499 | 0.80019 | **0.26234** | **20.79 s** | **11.54×** |
| **All 32 scenes** | `FastGS Base` | 30k | 28.1078 | 24.8158 | 0.84791 | 0.28859 | 237.17 s | 1.00× |
|  | `FastGS Prop` | 5k | 27.2620 | 24.1861 | 0.83133 | 0.31441 | 48.02 s | 4.94× |
|  | **`KineGS v1`** | 5k | **28.2421** | **24.8989** | **0.85342** | **0.27867** | **18.78 s** | **12.63×** |

### NVIDIA RTX 4090

| Dataset | Method | Iterations | PSNR ↑ | P10 ↑ | SSIM ↑ | LPIPS ↓ | Training time | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **DTU (15)** | `FastGS Base` | 30k | 28.9165 | 23.9684 | 0.87842 | 0.36051 | 105.79 s | 1.00× |
|  | `FastGS Prop` | 5k | 28.7894 | **24.7301** | 0.86788 | 0.38262 | 18.80 s | 5.63× |
|  | **`KineGS v1`** | 5k | **29.0866** | 24.5633 | **0.88382** | **0.34756** | **7.44 s** | **14.22×** |
| **LLFF (8)** | `FastGS Base` | 30k | 27.3212 | 25.7731 | 0.85622 | 0.17583 | 83.83 s | 1.00× |
|  | `FastGS Prop` | 5k | 26.3972 | 24.8864 | 0.82996 | 0.21062 | 16.00 s | 5.24× |
|  | **`KineGS v1`** | 5k | **27.4827** | **25.9717** | **0.85886** | **0.16657** | **6.69 s** | **12.53×** |
| **Mip-NeRF 360 (9)** | `FastGS Base` | 30k | **27.7096** | **24.8237** | **0.80480** | 0.26477 | 104.34 s | 1.00× |
|  | `FastGS Prop` | 5k | 25.5666 | 23.0630 | 0.72816 | 0.34921 | 17.90 s | 5.83× |
|  | **`KineGS v1`** | 5k | 27.5622 | 24.7503 | 0.80226 | **0.26118** | **9.67 s** | **10.79×** |
| **All 32 scenes** | `FastGS Base` | 30k | 28.1782 | 24.6602 | 0.85216 | 0.28741 | 99.89 s | 1.00× |
|  | `FastGS Prop` | 5k | 27.2849 | 24.3003 | 0.81910 | 0.33022 | 17.85 s | 5.60× |
|  | **`KineGS v1`** | 5k | **28.2569** | **24.9680** | **0.85464** | **0.27802** | **7.88 s** | **12.68×** |

For the 3090, 4090, and PRO 6000 results, FastGS Prop 5k uses the per-scene Base parameters for 5,000 steps.

### PRO 6000 (cu128 / 9.0+PTX)

| Dataset | Method | Iterations | PSNR ↑ | P10 ↑ | SSIM ↑ | LPIPS ↓ | Training time | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **DTU (15)** | `FastGS Base` | 30k | 28.8499 | 24.1190 | 0.87309 | 0.36055 | 147.53 s | 1.00× |
|  | `FastGS Prop` | 5k | 28.7164 | **24.8011** | 0.86784 | 0.38284 | 27.68 s | 5.33× |
|  | **`KineGS v1`** | 5k | **29.0674** | 24.5834 | **0.88397** | **0.34706** | **5.97 s** | **24.73×** |
| **LLFF (8)** | `FastGS Base` | 30k | 27.3514 | 25.8023 | 0.85644 | 0.17596 | 143.39 s | 1.00× |
|  | `FastGS Prop` | 5k | 26.3720 | 24.8775 | 0.83002 | 0.21022 | 26.44 s | 5.42× |
|  | **`KineGS v1`** | 5k | **27.4850** | **25.9681** | **0.85850** | **0.16720** | **5.18 s** | **27.70×** |
| **Mip-NeRF 360 (9)** | `FastGS Base` | 30k | **27.7088** | **24.7979** | **0.80478** | 0.26460 | 152.59 s | 1.00× |
|  | `FastGS Prop` | 5k | 25.5643 | 23.1105 | 0.72804 | 0.34938 | 27.17 s | 5.62× |
|  | **`KineGS v1`** | 5k | 27.5706 | 24.7328 | 0.80262 | **0.26083** | **7.39 s** | **20.64×** |
| **All 32 scenes** | `FastGS Base` | 30k | 28.1543 | 24.7307 | 0.84972 | 0.28741 | 147.92 s | 1.00× |
|  | `FastGS Prop` | 5k | 27.2438 | 24.3447 | 0.81907 | 0.33028 | 27.23 s | 5.43× |
|  | **`KineGS v1`** | 5k | **28.2508** | **24.9716** | **0.85472** | **0.27784** | **6.17 s** | **23.97×** |

The PRO 6000 results use PyTorch `2.8.0+cu128`, CUDA Toolkit 12.8, and the `TORCH_CUDA_ARCH_LIST="9.0+PTX"` compilation path.

---

## Installation

### Prerequisites

- **OS:** Windows 10/11 or Linux
- **GPU:** NVIDIA GPU with CUDA compute capability ≥ 7.0 (reference benchmarks on RTX 3090, `sm_86`)
- **Tested environments:**
  - Python 3.10, PyTorch 2.1.1, torchvision 0.16.1, and CUDA 11.8.
  - Python 3.12, PyTorch 2.8.0, torchvision 0.23.0, and CUDA 12.8 (PRO 6000 uses the `9.0+PTX` compilation path below).
- **Build tools:** A CUDA Toolkit matching the selected PyTorch CUDA version (`nvcc`), Ninja, and a compatible C++ compiler.
  - *Windows:* run build commands inside an **x64 Native Tools Command Prompt for Visual Studio**, using an MSVC toolset supported by the selected CUDA Toolkit, and set `DISTUTILS_USE_SDK=1` before compiling.

### Setup

Create and activate a virtual environment from the repository root (`KineGSv1/`) using the selected Python version (3.10 or 3.12):

```sh
python -m venv .venv
# Windows (cmd):   .venv\Scripts\activate.bat
# Linux / macOS:   source .venv/bin/activate
```

After activation, run `python --version` to confirm the environment's Python version.

Install the PyTorch and torchvision versions for the chosen environment (select one):

**Python 3.10 + CUDA 11.8**

```sh
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu118
```

**Python 3.12 + CUDA 12.8**

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

**PRO 6000 / CUDA 12.8 build note.** In this test, both the FastGS and KineGS extensions compiled and passed checks with the native Blackwell `sm_120` target, but encountered CUDA illegal memory accesses during training. FastGS failed during multi-view densification scoring at around step 1,000 on DTU `scan105`. KineGS failed on `scan118` after completing the first four scenes; the error surfaced at the `tile_loss_gradient` call. CUDA execution is asynchronous, so the stack trace does not identify the kernel that caused the illegal access. A [similar error has been reported upstream](https://github.com/fastgs/FastGS/issues/7).

The workaround retained CUDA 12.8 and set the following variable before compiling CUDA extensions; keep it set at runtime for JIT compilation:

```bat
REM Windows (cmd)
set TORCH_CUDA_ARCH_LIST=9.0+PTX
```

```sh
# Linux (bash)
export TORCH_CUDA_ARCH_LIST="9.0+PTX"
```

After rebuilding the extensions, the driver JIT-compiles PTX to machine code for Blackwell; training parameters remain unchanged. Both previously failing scenes passed on retest, and all three methods completed 32 scenes. This build path avoided the observed crashes; the root cause of the illegal memory access remains unidentified. [NVIDIA Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/)

Then install the Python dependencies and the three bundled CUDA sublibraries:

```sh
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./submodules/diff-gaussian-rasterization-kinegs ./submodules/simple-knn ./submodules/fused-ssim
```

Check the CUDA environment and extensions, verify that `kinegs.core` has no FastGS Python imports, and run the unit tests:

```sh
python -B -m kinegs check
```

Existing installations can rebuild the rasterizer with `python -m pip install --no-build-isolation --no-deps ./submodules/diff-gaussian-rasterization-kinegs`.

> The first `check` or `train` invocation JIT-compiles KineGS's lightweight CUDA kernels (`tile_loss`, `view_stats`, `higs_adam`). Batch evaluation uses LPIPS VGG and may download VGG weights on first run. See [Rasterizer sublibrary README](submodules/diff-gaussian-rasterization-kinegs/README.md) for sublibrary build details.

---

## Usage

### 1. Train a Single Scene

Prepare a standard COLMAP scene directory containing `images/` and `sparse/0/` (`cameras.{bin,txt}`, `images.{bin,txt}`, `points3D.{ply,bin,txt}`):

**Windows (cmd)**

```bat
python -B train.py -s C:\path\to\scene -m runs/my_scene ^
  --cache-train-gt --skip-train-render --save-ckpt
```

**Linux (bash)**

```sh
python -B train.py -s /path/to/scene -m runs/my_scene \
  --cache-train-gt --skip-train-render --save-ckpt
```

This command saves the checkpoint and report and evaluates held-out views in memory. Add `--save-eval-renders` to export held-out render and ground-truth PNGs.

- `train.py` provides a familiar 3DGS-style CLI (`-s` / `-m` / `-r`) with a live `tqdm` progress bar.
- Identical options are available via `python -B -m kinegs train` (and `KineGS.cmd train` on Windows, which automatically uses `.venv\Scripts\python.exe` if present).

<details>
<summary><b>CLI Options Reference (<code>train.py</code> / <code>kinegs train</code>)</b></summary>

| Flag | Default | Description |
|---|---|---|
| `-s`, `--scene`, `--source_path` | *(required)* | Path to COLMAP scene directory (`images/` + `sparse/0/`) |
| `-m`, `--out`, `--model_path` | `runs/standalone_core/...` | Output directory for reports, checkpoints, PLYs, and renders |
| `--iterations` | `5000` | Total training iterations |
| `-r`, `--resolution` | `-1` | Downscale factor (`-1`: cap widths `>1600` to `1600`, matching FastGS) |
| `--llffhold` | `8` | Hold out every N-th sorted image for evaluation |
| `--seed` | `0` | Random seed |
| `--cache-train-gt` | `False` | Upload all training GT images to GPU VRAM once before step 1 |
| `--cuda-event-timing` | `False` | Also record FastGS-style per-step CUDA event time |
| `--skip-train-render` | `False` | Skip post-training render pass over training cameras |
| `--save-ply` | `False` | Export final Gaussians to `point_cloud/iteration_5000/point_cloud.ply` |
| `--save-ckpt` | `False` | Save full model + optimizer checkpoint (`chkpnt_5000.pth`) |
| `--save-eval-renders` | `False` | Export held-out eval PNGs and GT PNGs |
| `--grad-abs-thresh` | `0.0004` | Split absolute gradient threshold |
| `--dense` | `0.001` | Scene-extent fraction separating clone vs. split |
| `--highfeature-lr` | `0.015` | Higher-order SH learning rate |

</details>

### 2. Multi-Dataset Batch Benchmarking

Point `kinegs.benchmark` to one or more dataset roots (each containing COLMAP scene folders). Use `--plan` first to validate the inventory without launching training:

**Windows (cmd)**

```bat
REM Dry-run inventory check
python -B -m kinegs.benchmark ^
  --dataset dtu C:\data\DTU_eval ^
  --dataset llff C:\data\LLFF ^
  --dataset mip360 C:\data\Mip360 ^
  --out-root runs/benchmark_v1 --plan

REM Launch full benchmark (supports optional --scene NAME filtering)
python -B -m kinegs.benchmark ^
  --dataset dtu C:\data\DTU_eval ^
  --dataset llff C:\data\LLFF ^
  --dataset mip360 C:\data\Mip360 ^
  --out-root runs/benchmark_v1
```

**Linux (bash)**

```sh
# Dry-run inventory check
python -B -m kinegs.benchmark \
  --dataset dtu /data/DTU_eval \
  --dataset llff /data/LLFF \
  --dataset mip360 /data/Mip360 \
  --out-root runs/benchmark_v1 --plan

# Launch full benchmark (supports optional --scene NAME filtering)
python -B -m kinegs.benchmark \
  --dataset dtu /data/DTU_eval \
  --dataset llff /data/LLFF \
  --dataset mip360 /data/Mip360 \
  --out-root runs/benchmark_v1
```

- **Resumable benchmarking and provenance checks:** records a SHA-256 fingerprint of the config and compiled CUDA sublibrary binaries in `protocol.json`; re-running the same command safely resumes unfinished scenes and skips verified ones.
- **Output switches.** The benchmark saves `chkpnt_5000.pth` and held-out PNGs with their manifest by default. Use `--no-save-eval-renders` for checkpoints only, `--no-save-ckpt` for PNGs only, or both flags for metrics only. Every mode evaluates the held-out views and writes `kinegs_report.json` and `benchmark_summary.json`. Use `--compact-eval-png` to enable lossless compression level 1 when writing PNGs. [Benchmark entry point](kinegs/benchmark.py)

---

## How KineGS Works

KineGS organizes 5,000 training steps into **trajectory- and gradient-driven density control → post-freeze trajectory extrapolation and budgeted recycling → closed-form SH updates during training**:

```mermaid
flowchart LR
    A["Iter 1–2,750<br/>Kinematic Densification<br/>Far-Field Splitting & Pruning"] --> B["Iter 2,750<br/>Stop Regular Densification<br/>& Opacity-Aware Pruning"]
    B --> C["Iter 2,750–3,800<br/>Sparsity + 50/50<br/>Low-Opacity Recycling"]
    C --> D["Iter 4,000 & 4,852<br/>Fused CUDA Multi-View<br/>Closed-Form SH Update"]
    D --> E["Iter 4,853–5,000<br/>Batch-8 Joint Geometry<br/>& Tile-SSIM Polish"]
    B -. "Every 120 iters" .-> F["Quaternion-Aligned<br/>Secant Extrapolation"]
    F -.-> E
```

### Main Designs

1. **Trajectory- and gradient-based density control followed by secant extrapolation.** Early density control combines 2D gradient-direction coherence, 3D trajectory straightness, view observation counts, and opacity statistics. The densification score uses a threshold based on the geometric or arithmetic mean of candidate scores; a separate score ranks pruning candidates. After regular densification stops, the trainer extrapolates the current Gaussian parameters using means from adjacent optimization windows. Quaternion alignment handles sign equivalence, position-trajectory coherence adjusts the extrapolation magnitude, and a multi-view acceptance check accepts a candidate only if its mean L1 loss on the check views does not increase.

   Extrapolation uses trajectory statistics collected after freezing. Related methods include trajectory-based density control by [Bender et al.](https://diglib.eg.org/items/90259081-9724-4166-8e44-b1837139b3f1), gradient-direction-based density control in [GDAGS](https://proceedings.iclr.cc/paper_files/paper/2026/hash/24402f5a0df4ab461aa759ca2ecb8df6-Abstract-Conference.html), and curvature-based optimization in [3DGS-LM](https://openaccess.thecvf.com/content/ICCV2025/papers/Hollein_3DGS-LM_Faster_Gaussian-Splatting_Optimization_with_Levenberg-Marquardt_ICCV_2025_paper.pdf).

2. **Closed-form color updates during training.** At steps 4,000 and 4,852, the trainer forms per-Gaussian SH normal equations using all training views and visibility weights (transmittance times opacity), and updates SH coefficients using adaptive empirical Bayes Laplace–Beltrami regularization. Fused CUDA kernels accumulate the upper-triangular Gram matrix entries in a `(136, P)` structure-of-arrays layout.

   [Instant Colorization](https://arxiv.org/html/2604.17155v1) also uses visibility-weighted normal equations and closed-form residual refinement. With fixed geometry, color linear in the coefficients, and matching weights, the data terms share the same Gram-matrix and residual right-hand-side structure. KineGS integrates adaptive regularization and fused-CUDA solves into training.

### Density Control and Recycling

- **Far-field splits and low-opacity, large-projection pruning.** Within the existing split budget, up to 15% of slots move from lower-gradient selected Gaussians with maximum projected radius at most `32 px` to eligible far-field or large-projection Gaussians. Pruning also targets Gaussians with maximum projected radius above `128 px` and opacity below `0.18`. Related work includes [Spatially Aware 3DGS](https://www.mdpi.com/2076-3417/16/2/965).
- **Stopping regular densification and budgeted recycling.** Regular densification stops at step 2,750. Recycling at steps 3,100, 3,450, and 3,800 applies opacity and scale sparsity, using up to 50% of low-opacity slots for principal-axis splits of eligible high-gradient Gaussians. Child scalar opacity follows $(1-\alpha_{\text{new}})^2 = 1-\alpha_{\text{old}}$; this relation does not guarantee unchanged per-pixel transmittance when children are displaced or rescaled. Related opacity correction and low-opacity relocation appear in [Revising Densification](https://arxiv.org/abs/2404.06109) and [3DGS-MCMC](https://proceedings.neurips.cc/paper_files/paper/2024/hash/93be245fce00a9bb2333c17ceae4b732-Abstract-Conference.html).

---

## Repository Structure

```text
KineGSv1/
├── train.py                                      # 3DGS-style single-scene CLI with tqdm progress bar
├── KineGS.cmd                                    # Windows launcher (auto-uses .venv if present)
├── requirements.txt                              # Python dependencies
├── kinegs/
│   ├── core.py                                   # Standalone KineGS engine (config, loader, trainer, eval)
│   ├── benchmark.py                              # Multi-dataset resumable benchmark harness
│   ├── runtime.py                                # Environment & binary provenance checker
│   ├── __main__.py                               # `python -m kinegs {check,train}` CLI
│   ├── _closed_form_sh.py                        # EB closed-form SH MM solver
│   ├── _higs_adam.py / _view_stats.py            # JIT CUDA op loaders
│   └── cuda/                                     # higs_adam.cu, tile_loss.cu, view_stats.cu
├── submodules/
│   ├── diff-gaussian-rasterization-kinegs/       # Bundled FastGS + KineGS CUDA rasterizer & SH MM kernel
│   ├── simple-knn/                               # Bundled kNN distance extension
│   └── fused-ssim/                               # Bundled Fused-SSIM extension
├── tests/
│   └── test_core_invariants.py                   # Mathematical & CUDA kernel parity unit tests
├── licenses/                                     # Upstream license texts
├── LICENSE                                       # Root KineGS research license
├── LICENSES.md                                   # File-level license scope table
└── THIRD_PARTY_NOTICES.md                        # Upstream & method attributions
```

---

## Acknowledgements & Attributions

We thank the following papers and open-source projects for foundational code and method references:

| Work | Contribution | Paper and project |
|---|---|---|
| **3D Gaussian Splatting** | 3DGS representation, training framework, and foundational rasterizer | [Paper and project](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [Code](https://github.com/graphdeco-inria/gaussian-splatting) |
| **FastGS** | Upstream training framework and bundled rasterizer | [Paper](https://arxiv.org/abs/2511.04283) · [Code (pinned commit)](https://github.com/fastgs/FastGS/tree/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f) |
| **Taming-3DGS** | Bucketed per-Gaussian backward pass | [Paper](https://arxiv.org/abs/2406.15643) · [Code](https://github.com/humansensinglab/taming-3dgs) |
| **Speedy-Splat** | Tile-intersection culling | [Paper](https://arxiv.org/abs/2412.00578) · [Code](https://github.com/j-alex-hanson/speedy-splat) |
| **SprintGS** | Two-value warp-shuffle backward pass (Appendix D.3) | [Paper](https://arxiv.org/html/2611.33796v1#A4.SS3) |
| **VkSplat** | Dynamic short keys and fused L1/SSIM gradients (§4.4–4.5) | [Paper](https://arxiv.org/html/2605.00219v1) · [Code](https://github.com/harry7557558/vksplat) |
| **PennyGS** | Short-key sorting and shifted non-overlapping tile SSIM (§3.3, §3.5) | [Paper](https://arxiv.org/html/2611.27525v1) |
| **RTLoss** | Random-tile SSIM + L1 loss | [Paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Tile-wise_vs._Image-wise_Random-Tile_Loss_and_Training_Paradigm_for_Gaussian_ICCV_2025_paper.pdf) |
| **HiGS** | BF16 stochastic-rounded Adam moments, visibility-grouped higher-order SH updates, and Morton ordering | [Paper](https://arxiv.org/html/2611.31918v1) · [Project](https://research.nvidia.com/labs/sil/projects/higs/) |
| **fused-ssim** | Fused SSIM CUDA extension | [Code](https://github.com/rahul-goel/fused-ssim) |
| **pytorch-ssim** | SSIM implementation | [Code](https://github.com/Po-Hsun-Su/pytorch-ssim) |

The method section also cites related work by [Bender et al.](https://diglib.eg.org/items/90259081-9724-4166-8e44-b1837139b3f1), [GDAGS](https://proceedings.iclr.cc/paper_files/paper/2026/hash/24402f5a0df4ab461aa759ca2ecb8df6-Abstract-Conference.html), [3DGS-LM](https://openaccess.thecvf.com/content/ICCV2025/papers/Hollein_3DGS-LM_Faster_Gaussian-Splatting_Optimization_with_Levenberg-Marquardt_ICCV_2025_paper.pdf), [Instant Colorization](https://arxiv.org/html/2604.17155v1), [Spatially Aware 3DGS](https://www.mdpi.com/2076-3417/16/2/965), [Revising Densification](https://arxiv.org/abs/2404.06109), and [3DGS-MCMC](https://proceedings.neurips.cc/paper_files/paper/2024/hash/93be245fce00a9bb2333c17ceae4b732-Abstract-Conference.html).

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSES.md](LICENSES.md) for code provenance, adaptations, and license terms.

---

## License

KineGS v1 is released for **non-commercial research and evaluation**.

- KineGS contributions are covered by the [root LICENSE](LICENSE).
- Inherited original 3DGS training and rasterizer code and `simple-knn` retain the **Inria & MPII Gaussian-Splatting License**. The applicable FastGS and Taming-3DGS contributions, `fused-ssim`, and `pytorch-ssim` retain their respective MIT grants.
- See [LICENSES.md](LICENSES.md) for the exact file-level license scope and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party notices.
