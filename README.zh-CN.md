<div align="center">

# KineGS v1：Kinematic Gaussian Splatting

### 3DGS in 10 seconds

<p>
  <img alt="Python 3.10 and 3.12" src="https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white" />
  <img alt="PyTorch 2.1.1 with CUDA 11.8" src="https://img.shields.io/badge/PyTorch_2.1.1-CUDA_11.8-EE4C2C?logo=pytorch&logoColor=white" />
  <img alt="PyTorch 2.8.0 with CUDA 12.8" src="https://img.shields.io/badge/PyTorch_2.8.0-CUDA_12.8-EE4C2C?logo=pytorch&logoColor=white" />
  <img alt="RTX 4090 上 32 景平均训练循环时间" src="https://img.shields.io/badge/RTX%204090-7.88s%20%2F%20scene-0F766E" />
  <img alt="License" src="https://img.shields.io/badge/License-非商业研究许可-64748B" />
</p>

[English](./README.md) · **简体中文**

[基准测试结果](#基准测试结果) · [核心方法与架构](#核心方法与架构) · [环境安装](#环境安装) · [快速使用](#快速使用) · [目录结构](#目录结构) · [致谢与许可](#致谢与许可)

</div>

---

**KineGS v1** 是一套独立、高速的 3D Gaussian Splatting（3DGS）训练引擎：训练前期结合运动轨迹和梯度方向进行密度控制，冻结后利用高斯的优化历史进行割线外推，并在训练中插入融合 CUDA 的全视角闭式球谐函数（SH）更新。

### 核心亮点

- **正式版 5,000 步在 RTX 4090 上平均每景训练 7.88 秒**。在全部 32 景上，相对 FastGS Base 30k 加速 **12.68×**，相对 FastGS Prop 5k 加速 **2.26×**。
- **同为 5,000 步**，32 景平均 PSNR 较 FastGS Prop 提高 **0.97 dB**，LPIPS 为 **0.27802**，FastGS Prop 为 **0.33022**。
- **轨迹筛选与割线外推** —— 结合梯度方向、三维轨迹和视角覆盖进行密度控制，再在冻结后利用当前高斯的优化轨迹进行外推，并通过多视角损失校验候选结果。
- **训练内闭式颜色更新** —— 将可见性加权的全视角球谐系数求解与自适应拉普拉斯–贝尔特拉米正则化接入低迭代训练，并使用融合 CUDA 核函数累加正规方程。
- **开箱即用的融合 CUDA 加速栈** —— 内置自包含光栅化器子库 `diff-gaussian-rasterization-kinegs`，集成两变量 warp-shuffle 反向传播、动态 32 位 `[tile | depth]` 短键排序、平移 `16×16` 图块（tile）SSIM + L1 融合梯度、采用合并内存访问的单遍 SoA 球谐正规方程累加，以及原始参数融合反向传播；同时借鉴 HiGS 的 BF16 随机舍入 Adam、Morton 排序和球谐系数延迟更新。

---

## 基准测试结果

下表采用 KineGS v1 正式配置与内置光栅化器，训练 5,000 步，随机种子为 `0`，开启训练真值图像的显存缓存。三组评测分别使用单张 **NVIDIA RTX 3090**、**RTX 4090** 和 **PRO 6000**，各覆盖 32 个 COLMAP 场景（15 DTU、8 LLFF、9 Mip-NeRF 360）。

P10 是单场景留出视角 PSNR 的第 10 百分位数。数据集与全 32 景的汇总均按场景等权平均。

### 定性对比

![FastGS 与 KineGS 在 Mip-NeRF 360 的 Room、Bonsai 和 Bicycle 场景上的定性对比](./assets/qualitative_mip360.png)

红框标出右侧放大展示的区域。图中数值为 PSNR（dB），括号中的增益相对于 FastGS Prop 5k。

### NVIDIA RTX 3090

| 数据集 | 方法 | 迭代次数 | PSNR ↑ | P10 ↑ | SSIM ↑ | LPIPS ↓ | 训练耗时 | 加速比 |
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
| **全 32 景** | `FastGS Base` | 30k | 28.1078 | 24.8158 | 0.84791 | 0.28859 | 237.17 s | 1.00× |
|  | `FastGS Prop` | 5k | 27.2620 | 24.1861 | 0.83133 | 0.31441 | 48.02 s | 4.94× |
|  | **`KineGS v1`** | 5k | **28.2421** | **24.8989** | **0.85342** | **0.27867** | **18.78 s** | **12.63×** |

### NVIDIA RTX 4090

| 数据集 | 方法 | 迭代次数 | PSNR ↑ | P10 ↑ | SSIM ↑ | LPIPS ↓ | 训练耗时 | 加速比 |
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
| **全 32 景** | `FastGS Base` | 30k | 28.1782 | 24.6602 | 0.85216 | 0.28741 | 99.89 s | 1.00× |
|  | `FastGS Prop` | 5k | 27.2849 | 24.3003 | 0.81910 | 0.33022 | 17.85 s | 5.60× |
|  | **`KineGS v1`** | 5k | **28.2569** | **24.9680** | **0.85464** | **0.27802** | **7.88 s** | **12.68×** |

3090、4090 和 PRO 6000 结果中的 FastGS Prop 5k 均使用 Base 的逐场景参数训练 5,000 步。

### PRO 6000（cu128 / 9.0+PTX）

| 数据集 | 方法 | 迭代次数 | PSNR ↑ | P10 ↑ | SSIM ↑ | LPIPS ↓ | 训练耗时 | 加速比 |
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
| **全 32 景** | `FastGS Base` | 30k | 28.1543 | 24.7307 | 0.84972 | 0.28741 | 147.92 s | 1.00× |
|  | `FastGS Prop` | 5k | 27.2438 | 24.3447 | 0.81907 | 0.33028 | 27.23 s | 5.43× |
|  | **`KineGS v1`** | 5k | **28.2508** | **24.9716** | **0.85472** | **0.27784** | **6.17 s** | **23.97×** |

PRO 6000 结果使用 PyTorch `2.8.0+cu128`、CUDA Toolkit 12.8 和 `TORCH_CUDA_ARCH_LIST="9.0+PTX"` 编译路径。

---

## 环境安装

### 系统要求

- **操作系统**：Windows 10/11 或 Linux
- **GPU**：计算能力 ≥ 7.0 的 NVIDIA GPU（基准测试于 RTX 3090, `sm_86`）
- **实测环境**：
  - Python 3.10、PyTorch 2.1.1、torchvision 0.16.1、CUDA 11.8。
  - Python 3.12、PyTorch 2.8.0、torchvision 0.23.0、CUDA 12.8（PRO 6000 使用下述 `9.0+PTX` 编译路径）。
- **构建工具**：与所选 PyTorch CUDA 版本匹配的 CUDA Toolkit（含 `nvcc`）、Ninja 和兼容的 C++ 编译器。
  - *Windows 提示*：请在 **x64 Visual Studio 开发者命令提示符**中执行编译，使用所选 CUDA Toolkit 支持的 MSVC 工具集，并在构建前设置 `DISTUTILS_USE_SDK=1`。

### 安装步骤

在仓库根目录（`KineGSv1/`）使用所选版本的 Python（3.10 或 3.12）创建并激活虚拟环境：

```sh
python -m venv .venv
# Windows (cmd):   .venv\Scripts\activate.bat
# Linux / macOS:   source .venv/bin/activate
```

激活后可运行 `python --version` 确认虚拟环境使用的 Python 版本。

根据所选环境安装对应的 PyTorch 和 torchvision（二选一）：

**Python 3.10 + CUDA 11.8**

```sh
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu118
```

**Python 3.12 + CUDA 12.8**

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

**PRO 6000 / CUDA 12.8 编译说明。** 本次测试中，以 Blackwell 原生目标 `sm_120` 编译的 FastGS 和 KineGS 扩展均通过编译与自检，但训练时出现 CUDA 非法内存访问：FastGS 在 DTU `scan105` 约第 1,000 步的多视角增密打分中报错；KineGS 在完成前 4 景后于 `scan118` 报错，错误在 `tile_loss_gradient` 调用处浮现。CUDA 异步执行，因此调用栈不足以确定实际发生非法访存的内核。FastGS 上游也有[类似错误报告](https://github.com/fastgs/FastGS/issues/7)。

本次绕过方式是保留 CUDA 12.8，在编译 CUDA 扩展前设置以下变量，并在运行时保留该设置供 JIT 编译使用：

```bat
REM Windows (cmd)
set TORCH_CUDA_ARCH_LIST=9.0+PTX
```

```sh
# Linux (bash)
export TORCH_CUDA_ARCH_LIST="9.0+PTX"
```

以此设置重新编译扩展后，驱动会将 PTX 即时编译为适用于 Blackwell 的机器码；训练参数不变。此前失败的两个场景复验通过，三种方法均完成 32 景。此方式绕过了本次崩溃，非法访存的根因仍未定位。[NVIDIA Blackwell 兼容指南](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/)

然后安装依赖包及内置的三个 CUDA 子库：

```sh
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./submodules/diff-gaussian-rasterization-kinegs ./submodules/simple-knn ./submodules/fused-ssim
```

运行环境自检与单元测试（校验零 FastGS Python 导入、CUDA 扩展与核心数学不变量）：

```sh
python -B -m kinegs check
```

已有环境可用 `python -m pip install --no-build-isolation --no-deps ./submodules/diff-gaussian-rasterization-kinegs` 重建光栅化器。

> 首次运行 `check` 或训练时会自动 JIT 编译 KineGS 的其余轻量 CUDA 核函数（`tile_loss`、`view_stats`、`higs_adam`）。批量评测使用 LPIPS VGG，首次运行可能自动下载 VGG 权重。子库编译说明见 [光栅化器子库说明](submodules/diff-gaussian-rasterization-kinegs/README.md)。

---

## 快速使用

### 1. 单场景训练

准备标准 COLMAP 目录结构，包含 `images/` 与 `sparse/0/`（`cameras.{bin,txt}`、`images.{bin,txt}`、`points3D.{ply,bin,txt}`）：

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

此命令保存检查点和评测报告，并在内存中完成留出视角评测。需要导出留出视角的渲染和真值 PNG 时，追加 `--save-eval-renders`。

- `train.py` 提供与原版 3DGS 一致的命令行风格（`-s` / `-m` / `-r`）及实时 `tqdm` 进度条。
- `python -B -m kinegs train` 与 Windows 启动器 `KineGS.cmd train`（自动检测并使用 `.venv\Scripts\python.exe`）支持完全相同的参数。

<details>
<summary><b>训练命令行选项一览（<code>train.py</code> / <code>kinegs train</code>）</b></summary>

| 参数 | 默认值 | 说明 |
|---|---|---|
| `-s`, `--scene`, `--source_path` | *（必填）* | COLMAP 场景目录路径（含 `images/` 与 `sparse/0/`） |
| `-m`, `--out`, `--model_path` | `runs/standalone_core/...` | 输出目录（报告、检查点、PLY 点云、评测图） |
| `--iterations` | `5000` | 总训练步数 |
| `-r`, `--resolution` | `-1` | 缩放倍率（`-1`：宽度 `>1600` 等比缩至 `1600`，与 FastGS 一致） |
| `--llffhold` | `8` | 排序后每 N 张留出 1 张用于评测 |
| `--seed` | `0` | 随机种子 |
| `--cache-train-gt` | `False` | 训练前将全部训练图一次性缓存在显存中 |
| `--cuda-event-timing` | `False` | 额外记录 FastGS 风格的分段 CUDA 事件耗时 |
| `--skip-train-render` | `False` | 跳过训练结束后的训练集渲染评测 |
| `--save-ply` | `False` | 导出 `point_cloud/iteration_5000/point_cloud.ply` |
| `--save-ckpt` | `False` | 保存完整模型与优化器检查点（`chkpnt_5000.pth`） |
| `--save-eval-renders` | `False` | 导出留出视角渲染 PNG 与真值 GT PNG |
| `--grad-abs-thresh` | `0.0004` | 分裂绝对梯度阈值 |
| `--dense` | `0.001` | 区分克隆与分裂的场景尺度比例 |
| `--highfeature-lr` | `0.015` | 高阶球谐系数学习率 |

</details>

### 2. 多数据集批量评测

传入一个或多个数据集根目录（每个目录下放置各场景 COLMAP 文件夹），可先加 `--plan` 校验清单：

**Windows (cmd)**

```bat
REM 仅校验并列出场景清单（不启动训练）
python -B -m kinegs.benchmark ^
  --dataset dtu C:\data\DTU_eval ^
  --dataset llff C:\data\LLFF ^
  --dataset mip360 C:\data\Mip360 ^
  --out-root runs/benchmark_v1 --plan

REM 正式启动批量训练与评测（可用多个 --scene NAME 筛选特定场景）
python -B -m kinegs.benchmark ^
  --dataset dtu C:\data\DTU_eval ^
  --dataset llff C:\data\LLFF ^
  --dataset mip360 C:\data\Mip360 ^
  --out-root runs/benchmark_v1
```

**Linux (bash)**

```sh
# 仅校验并列出场景清单（不启动训练）
python -B -m kinegs.benchmark \
  --dataset dtu /data/DTU_eval \
  --dataset llff /data/LLFF \
  --dataset mip360 /data/Mip360 \
  --out-root runs/benchmark_v1 --plan

# 正式启动批量训练与评测（可用多个 --scene NAME 筛选特定场景）
python -B -m kinegs.benchmark \
  --dataset dtu /data/DTU_eval \
  --dataset llff /data/LLFF \
  --dataset mip360 /data/Mip360 \
  --out-root runs/benchmark_v1
```

- **断点续跑与指纹校验**：批跑会在 `protocol.json` 中记录配置及已安装 CUDA 子库二进制的 SHA-256 指纹；重跑相同命令可安全复用已验证完成的场景。
- **输出开关**。默认保存 `chkpnt_5000.pth` 和评测 PNG 及其清单。用 `--no-save-eval-renders` 只保存检查点，用 `--no-save-ckpt` 只保存评测 PNG，同时关闭则只写指标。所有模式都在内存中完成留出视角评测，并写 `kinegs_report.json` 和 `benchmark_summary.json`。PNG 启用时可加 `--compact-eval-png` 使用无损压缩级别 1。[批跑入口](kinegs/benchmark.py)

---

## 核心方法与架构

KineGS 将 5,000 步训练组织为 **轨迹与梯度驱动的密度控制 → 冻结后轨迹外推与有限配额回收 → 训练内闭式球谐更新**：

```mermaid
flowchart LR
    A["Iter 1–2,750<br/>无需额外渲染的运动学增密<br/>远景分裂与低不透明度高斯剪枝"] --> B["Iter 2,750<br/>拓扑提前冻结<br/>与辐射保持剪枝"]
    B --> C["Iter 2,750–3,800<br/>稀疏正则化 + 50/50<br/>低不透明度高斯回收"]
    C --> D["Iter 4,000 & 4,852<br/>融合 CUDA 全视角<br/>闭式 SH MM 求解"]
    D --> E["Iter 4,853–5,000<br/>Batch-8 联合几何<br/>与 Tile-SSIM 精修"]
    B -. "每 120 步" .-> F["四元数半球对齐<br/>割线轨迹外推"]
    F -.-> E
```

### 主要设计

1. **轨迹与梯度筛选，结合冻结后割线外推。** 前期密度控制结合二维梯度方向一致性、三维轨迹直线度、视角覆盖和不透明度统计，使用算术平均–几何平均不等式（AM-GM）构造自适应阈值，决定增密与剪枝。停止常规增密后，算法根据当前高斯在相邻窗口中的参数均值进行割线外推；四元数对齐用于处理符号等价，外推幅度由位置轨迹的方向一致性调节，并通过多视角校验，仅接受校验视角平均 L1 损失不增大的候选状态。

   外推使用冻结后重新统计的轨迹。相关方法包括基于轨迹的密度控制 [Bender 等](https://diglib.eg.org/items/90259081-9724-4166-8e44-b1837139b3f1)、基于梯度方向的密度控制 [GDAGS](https://proceedings.iclr.cc/paper_files/paper/2026/hash/24402f5a0df4ab461aa759ca2ecb8df6-Abstract-Conference.html)，以及基于曲率的优化方法 [3DGS-LM](https://openaccess.thecvf.com/content/ICCV2025/papers/Hollein_3DGS-LM_Faster_Gaussian-Splatting_Optimization_with_Levenberg-Marquardt_ICCV_2025_paper.pdf)。

2. **面向低迭代训练的闭式颜色更新。** 在训练第 4,000 和 4,852 步，以当前几何和透射率权重构造逐高斯的全视角球谐正规方程，结合经验贝叶斯自适应拉普拉斯–贝尔特拉米正则化更新球谐系数。融合 CUDA 核函数使用 `(136, P)` 数组结构布局累加 Gram 矩阵上三角元素，以便将求解插入训练流程。

   [Instant Colorization](https://arxiv.org/html/2604.17155v1) 同样使用可见性加权正规方程和渲染残差闭式修正；在固定几何、颜色对系数线性且权重一致时，两种方法的数据项具有相同的 Gram 矩阵和残差右端项结构。KineGS 将自适应正则化和融合 CUDA 求解集成到训练过程中。

### 密度控制与回收策略

- **远景分裂与低不透明度大投影高斯剪枝。** 在已有分裂配额内，将最多 15% 的名额从最大投影半径不超过 `32 px` 的低梯度已选高斯转给符合条件的远景或大投影高斯；并筛除最大投影半径大于 `128 px` 且不透明度低于 `0.18` 的候选高斯。远景密度控制和漂浮伪影处理已有相关工作，例如 [Spatially Aware 3DGS](https://www.mdpi.com/2076-3417/16/2/965)。
- **提前冻结与有限配额回收。** 在第 2,750 步停止常规增密，之后在第 3,100、3,450 和 3,800 步执行回收：对不透明度和尺度施加稀疏正则，最多将 50% 的低不透明度槽位用于高梯度高斯的主轴分裂。子高斯采用 $(1-\alpha_{\text{new}})^2 = 1-\alpha_{\text{old}}$ 调整标量不透明度；该关系不保证子高斯移位或缩放后逐像素透射率不变。类似的不透明度修正与低不透明度高斯回收分别见 [Revising Densification](https://arxiv.org/abs/2404.06109) 和 [3DGS-MCMC](https://proceedings.neurips.cc/paper_files/paper/2024/hash/93be245fce00a9bb2333c17ceae4b732-Abstract-Conference.html)。

---

## 目录结构

```text
KineGSv1/
├── train.py                                      # 3DGS 风格单景训练入口（带 tqdm 进度条）
├── KineGS.cmd                                    # Windows 启动器（自动调用 .venv）
├── requirements.txt                              # Python 依赖清单
├── kinegs/
│   ├── core.py                                   # KineGS 核心引擎（配置、加载、训练与评测）
│   ├── benchmark.py                              # 多数据集可续跑批测入口
│   ├── runtime.py                                # 运行环境与二进制指纹校验
│   ├── __main__.py                               # `python -m kinegs {check,train}` 命令行入口
│   ├── _closed_form_sh.py                        # 经验贝叶斯闭式 SH MM 求解器
│   ├── _higs_adam.py / _view_stats.py            # JIT CUDA 算子加载器
│   └── cuda/                                     # higs_adam.cu, tile_loss.cu, view_stats.cu
├── submodules/
│   ├── diff-gaussian-rasterization-kinegs/       # 内置 FastGS + KineGS CUDA 光栅化器与 SH MM 核函数
│   ├── simple-knn/                               # 内置 kNN 距离扩展
│   └── fused-ssim/                               # 内置 Fused-SSIM 扩展
├── tests/
│   └── test_core_invariants.py                   # 核心数学不变量与 CUDA 精度对齐单元测试
├── licenses/                                     # 上游许可证原文
├── LICENSE                                       # KineGS 根目录研究许可
├── LICENSES.md                                   # 逐文件许可范围清单
└── THIRD_PARTY_NOTICES.md                        # 第三方声明与学术方法出处
```

---

## 致谢与许可

### 学术与开源致谢

感谢以下论文和开源项目为 KineGS 提供基础代码与方法参考：

| 工作 | 参考内容 | 论文与项目 |
|---|---|---|
| **3D Gaussian Splatting** | 3DGS 表示、训练框架与基础光栅化器 | [论文与项目](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [代码](https://github.com/graphdeco-inria/gaussian-splatting) |
| **FastGS** | 训练框架及内置光栅化器的上游实现 | [论文](https://arxiv.org/abs/2511.04283) · [代码（固定提交）](https://github.com/fastgs/FastGS/tree/44e02a5c1d5e9ed64d2ecd4af1cbba14ac92150f) |
| **Taming-3DGS** | 分桶逐高斯反向传播 | [论文](https://arxiv.org/abs/2406.15643) · [代码](https://github.com/humansensinglab/taming-3dgs) |
| **Speedy-Splat** | 图块相交裁剪 | [论文](https://arxiv.org/abs/2412.00578) · [代码](https://github.com/j-alex-hanson/speedy-splat) |
| **SprintGS** | 两变量 warp-shuffle 反向传播（附录 D.3） | [论文](https://arxiv.org/html/2611.33796v1#A4.SS3) |
| **VkSplat** | 动态短键排序与融合 L1/SSIM 梯度（§4.4–4.5） | [论文](https://arxiv.org/html/2605.00219v1) · [代码](https://github.com/harry7557558/vksplat) |
| **PennyGS** | 短键排序及平移的非重叠图块 SSIM（§3.3、§3.5） | [论文](https://arxiv.org/html/2611.27525v1) |
| **RTLoss** | 随机图块 SSIM + L1 损失 | [论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Tile-wise_vs._Image-wise_Random-Tile_Loss_and_Training_Paradigm_for_Gaussian_ICCV_2025_paper.pdf) |
| **HiGS** | BF16 随机舍入 Adam 动量、按可见组更新高阶 SH 和 Morton 排序 | [论文](https://arxiv.org/html/2611.31918v1) · [项目](https://research.nvidia.com/labs/sil/projects/higs/) |
| **fused-ssim** | 融合 SSIM CUDA 扩展 | [代码](https://github.com/rahul-goel/fused-ssim) |
| **pytorch-ssim** | SSIM 实现 | [代码](https://github.com/Po-Hsun-Su/pytorch-ssim) |

方法部分还引用了 [Bender 等](https://diglib.eg.org/items/90259081-9724-4166-8e44-b1837139b3f1)、[GDAGS](https://proceedings.iclr.cc/paper_files/paper/2026/hash/24402f5a0df4ab461aa759ca2ecb8df6-Abstract-Conference.html)、[3DGS-LM](https://openaccess.thecvf.com/content/ICCV2025/papers/Hollein_3DGS-LM_Faster_Gaussian-Splatting_Optimization_with_Levenberg-Marquardt_ICCV_2025_paper.pdf)、[Instant Colorization](https://arxiv.org/html/2604.17155v1)、[Spatially Aware 3DGS](https://www.mdpi.com/2076-3417/16/2/965)、[Revising Densification](https://arxiv.org/abs/2404.06109) 和 [3DGS-MCMC](https://proceedings.neurips.cc/paper_files/paper/2024/hash/93be245fce00a9bb2333c17ceae4b732-Abstract-Conference.html) 作为相关研究。

代码来源、具体适配关系与许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和 [LICENSES.md](LICENSES.md)。

### 许可证

KineGS v1 面向**非商业研究与评估**发布：

- KineGS 原创贡献适用 [根目录 LICENSE](LICENSE)；
- 继承自原版 3DGS 的训练和光栅化代码及 `simple-knn` 沿用 **Inria & MPII Gaussian-Splatting License**。FastGS 和 Taming-3DGS 各自的 MIT 贡献，以及 `fused-ssim` 与 `pytorch-ssim`，保留各自的 MIT 授权；
- 逐文件许可范围见 [LICENSES.md](LICENSES.md)，第三方依赖条款见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
