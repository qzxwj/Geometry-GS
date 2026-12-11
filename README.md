# Geometry-GS: Smol-GS v3 独立工程复现（基于 HAC++ 框架）

本项目基于 [HAC++](https://github.com/YihangChen-ee/HAC-plus)（`Geometry-GS` 代码库），完成了 **Smol-GS: Compact Representations for Abstract 3D Gaussian Splatting**（`arXiv:2512.00850v3`）的端到端独立工程复现，并完整保留了原 HAC++ 压缩基线的运行入口与统一率失真（RD）实验协议管理框架。

> **独立复现声明**：截至目前，Smol-GS 官方仓库 `AaltoML/Smol-GS` 仍标注 `Codes to be released`（未开源）。本仓库中的所有 Smol-GS 实现、训练调度、编码器/解码器与评测结果均为依据论文 v3 及工程消融实验完成的**独立工程复现**，不声称与未来可能开源的官方代码逐行一致。

---

## 目录

- [1. 项目说明与核心特性](#1-项目说明与核心特性)
- [2. 环境依赖](#2-环境依赖)
- [3. 安装步骤](#3-安装步骤)
- [4. 数据准备](#4-数据准备)
- [5. 运行与复现步骤](#5-运行与复现步骤)
- [6. 目录结构说明](#6-目录结构说明)
- [7. Mip-NeRF 360 全 9 场景复现结果](#7-mip-nerf-360-全-9-场景复现结果)
- [8. 兼容运行原 HAC++ 基线](#8-兼容运行原-hac-基线)
- [9. 引用、许可与致谢](#9-引用许可与致谢)

---

## 1. 项目说明与核心特性

### 1.1 Smol-GS 五阶段训练与压缩管线

本仓库在 `train.py`（`--representation smol`）中完整实现了 Smol-GS 35,000 步五阶段训练与内存无盘（No-Zip）真实码流评估流程：

1. **Stage 1（`0 -> 500`）**：隐式属性解码器与初始高斯热身（关闭不透明度正则）。
2. **Stage 2（`500 -> 15,000`）**：结合空间梯度统计的自适应致密化（ADC）与体素去重，开启论文 Eq. (8) 全覆盖不透明度正则（分块 Gradient Checkpointing）。
3. **Stage 3（`15,000 -> 20,000`）**：压缩与可见性驱动剪枝（每 500 步执行一次 `visible` 不透明度统计剪枝），收紧高斯基元数量。
4. **Stage 4（`20,000 -> 30,000`）**：冻结坐标并引入 1-bit Binary Hash Grid + `MLP_h` 上下文熵模型、STE/均匀噪声量化与 `per_element` 高斯 NLL 码率损失（`feature_nll_start_step=22000`）。
5. **Stage 5（`30,000 -> 35,000`）**：坐标 Octree 量化（深度 16）与最终联合微调。

### 1.2 关键工程固化配置（Phase 2–6）

经 Mip-NeRF 360 系统性消融与全 9 场景验证，以下配置已固化至 [`configs/rd_protocol/datasets.yaml`](configs/rd_protocol/datasets.yaml) 与 [`configs/rd_protocol/methods/smol_gs.yaml`](configs/rd_protocol/methods/smol_gs.yaml)：

- **空间尺度自适应位置学习率**：开启 `smol_scale_xyz_lr_by_extent: true`（标准 3DGS `cameras_extent` 缩放），同时提升室外大范围 SfM 与室内高频几何锐度。
- **Octree PE 解码器抗死亡激活设计**：采用冻结 AABB + `clamp` 越界策略 + 居中 `[-1, 1]` 输入 + `bias_init=0.1` + `LeakyReLU(slope=0.01)`（`smol_mlp_oct_activation: "leaky_relu"`），彻底消除 `mlp_oct` 第二隐藏层神经元死亡（全 9 场景 `h1/h2` 存活健康）。
- **室内 / 室外分组配置（`scene_profile_overrides`）**：
  - **室外场景（`outdoor`, `images_4`）**：`smol_compaction_min_opacity=0.028`、`smol_log_scale_max=5.0`、`smol_log_scale_max_aspect=8.0`（保留远景无界背景高斯的同时控制体积）。
  - **室内场景（`indoor`, `images_2`）**：`smol_compaction_min_opacity=0.022`、`smol_log_scale_max=3.0`、`smol_log_scale_max_aspect=6.0`（防止室内极端长细奇异针状高斯触发光栅化 `binningBuffer` 显存溢出，且全 9 场景 `clips=0, skips=0`）。
- **量化步长与无 `.zip` 真实码流评估**：固化 `smol_q_base_feature=0.11`、`smol_q_base_scaling=0.025` 与 `smol_no_export_zip=true`。训练阶段不再生成冗余 `.zip` 压缩包，评估脚本 [`scripts/eval_smol_nozip.py`](scripts/eval_smol_nozip.py) 直接在内存中完成 **Octree+Huffman 几何 + 1-bit 二值哈希网格 + float16 `MLP_h`/5 组解码器 MLP + 算术编码属性**的真实字节统计与 `float16` 硬量化渲染评测。
- **双口径 LPIPS 指标汇报**：统一同时输出 `inria_lpips_vgg`（`normalize=False`，与 Smol-GS v3 / Inria 3DGS 口径一致）与 `lpips_vgg_norm_true`（`normalize=True`），并同时记录 `float32` 与 `uint8` 渲染图像的 PSNR/SSIM 及 CUDA 同步推理 FPS。

---

## 2. 环境依赖

实测验证环境：

- **操作系统**：Ubuntu Linux (`x86_64`)
- **GPU / CUDA**：NVIDIA RTX 4090 D (24 GB)，CUDA 11.8
- **Python**：`3.10.8`
- **深度学习框架**：`PyTorch 2.1.2+cu118`、`torchvision 0.16.2+cu118`
- **核心 Python 依赖**：见 [`environment.yml`](environment.yml) 与 [`requirements.txt`](requirements.txt)（`numpy<2.0`、`scipy`、`Pillow`、`opencv-python`、`PyYAML`、`plyfile`、`einops`、`lpips`、`tqdm`）
- **本地 CUDA 扩展（位于 `submodules/`）**：
  - **Smol-GS 必需**：`diff-gaussian-rasterization`、`simple-knn`、`arithmetic`
  - **仅原 HAC++ 基线所需（Smol-GS 不依赖）**：`gridencoder`、外部二进制 `tmc3`（MPEG GPCC）

---

## 3. 安装步骤

### 3.1 克隆仓库与创建 Conda 环境

```bash
git clone git@github.com:qzxwj/Geometry-GS.git
cd Geometry-GS

conda env create -f environment.yml
conda activate smol_gs
```

> 如已有匹配的 Python 3.10 + PyTorch 2.1.2 (CUDA 11.8) 环境，可直接安装 Python 依赖：
> ```bash
> pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
> pip install -r requirements.txt
> ```

### 3.2 解压并编译本地 CUDA 扩展

仓库中以归档压缩包形式保存了 CUDA 扩展源码（解压后的目录已被 `.gitignore` 忽略）：

```bash
cd submodules
unzip -q diff-gaussian-rasterization.zip
unzip -q simple-knn.zip
unzip -q arithmetic.zip
# 如需运行原 HAC++ 基线，请一并解压：
# unzip -q gridencoder.zip
cd ..

pip install --no-build-isolation submodules/diff-gaussian-rasterization
pip install --no-build-isolation submodules/simple-knn
pip install --no-build-isolation submodules/arithmetic
# 仅 HAC++ 基线需要：
# pip install --no-build-isolation submodules/gridencoder
```

### 3.3 验证环境与协议配置

```bash
python -m utils.rd_experiment_manager validate
```

输出 `"status": "valid"` 即表示 YAML 协议配置、依赖库与基础环境校验通过。

---

## 4. 数据准备

在项目根目录创建 `data/` 目录（该目录已在 `.gitignore` 中忽略，不会被 Git 追踪），按如下结构组织数据集：

```text
data/
├── mipnerf360/
│   ├── garden/
│   │   ├── images_4/          # 室外场景标准 1/4 分辨率
│   │   └── sparse/0/
│   ├── bicycle/               # images_4 + sparse/0
│   ├── stump/                 # images_4 + sparse/0
│   ├── flowers/               # images_4 + sparse/0
│   ├── treehill/              # images_4 + sparse/0
│   ├── kitchen/
│   │   ├── images_2/          # 室内场景标准 1/2 分辨率
│   │   └── sparse/0/
│   ├── room/                  # images_2 + sparse/0
│   ├── bonsai/                # images_2 + sparse/0
│   └── counter/               # images_2 + sparse/0
├── tandt/                     # truck, train (images + sparse/0)
└── blending/                  # drjohnson, playroom (images + sparse/0)
```

数据来源：

- **Mip-NeRF 360**（全部 9 场景：`garden, bicycle, stump, flowers, treehill, kitchen, room, bonsai, counter`）：官方主页 [jonbarron.info/mipnerf360](https://jonbarron.info/mipnerf360/)。室外 5 场景默认读取 `images_4`（`resolution=1`），室内 4 场景默认读取 `images_2`（`resolution=1`），测试集划分遵循标准 COLMAP `llffhold=8`（`idx % 8 == 0`）。
- **Tanks & Temples / Deep Blending**：3DGS 官方打包的 SfM 数据 [`tandt_db.zip`](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip)。
- **BungeeNeRF / NeRF Synthetic**：遵循 [Scaffold-GS](https://github.com/city-super/Scaffold-GS) 与 [`configs/rd_protocol/datasets.yaml`](configs/rd_protocol/datasets.yaml) 说明放置于 `data/` 下。

---

## 5. 运行与复现步骤

### 5.1 预览解析后的完整训练命令（不实际执行）

```bash
python -m utils.rd_experiment_manager plan \
  --method smol_gs \
  --dataset mipnerf360 \
  --rate-points smol_base
```

可确认室外场景自动解析为 `images_4` + `mo=0.028, log_scale_max=5.0, aspect=8.0`，室内场景自动解析为 `images_2` + `mo=0.022, log_scale_max=3.0, aspect=6.0`，且默认启用 `--smol_no_export_zip`。

### 5.2 Mip-NeRF 360 全 9 场景一键复现（支持断点续跑、无 `.zip`）

使用自包含脚本 [`scripts/run_mipnerf360_smol_nozip.py`](scripts/run_mipnerf360_smol_nozip.py)，默认输出到 `experiments/smol_mipnerf360_nozip`（已忽略入库），每个场景完成后自动执行内存真实码流评测、标准化 `metrics/rd_metrics.json`，并自动清理中间 `.pth` 检查点以节省磁盘（如需保留可加 `--keep-checkpoints`）：

```bash
# 运行 Mip-NeRF 360 全部 9 个场景
python scripts/run_mipnerf360_smol_nozip.py \
  --rate-point smol_base \
  --output-root experiments/smol_mipnerf360_nozip

# 也可指定单个或多个场景（支持中断后直接重跑自动跳过已完成场景）
python scripts/run_mipnerf360_smol_nozip.py \
  --scenes garden kitchen \
  --rate-point smol_base \
  --output-root experiments/smol_mipnerf360_nozip
```

运行完成后将在 `--output-root` 下生成 `summary.json` 与 `summary_table.csv`。

### 5.3 单场景训练与独立无 `.zip` 真实码流评测

```bash
# 1. 使用统一 RD 管理器训练单场景（例如 garden）
python -m utils.rd_experiment_manager run \
  --method smol_gs \
  --dataset mipnerf360 \
  --scene garden \
  --rate-point smol_base \
  --output-root experiments/single_run

# 2. 对 Stage 5 检查点执行内存真实码流大小 + float16 硬量化渲染 + 双口径 LPIPS + FPS 评测
#    将 <exp_id> 替换为上一步实际生成的实验目录名
python scripts/eval_smol_nozip.py \
  --ckpt-path experiments/single_run/<exp_id>/checkpoints/stage_ckpt_step35000.pth \
  --source-path data/mipnerf360/garden \
  --images images_4 \
  --resolution 1 \
  --mlp-dtype float16 \
  --out-json experiments/single_run/<exp_id>/metrics/nozip_rd_eval.json
```

> 若希望尝试不同码率点，可将 `--rate-point` 替换为 `smol_small` / `smol_large`（论文 Table A9 `lambda_o` 档位）或 `lq_4e-3` / `lq_2e-3` / `lq_1e-3` / `lq_1e-4`（`lambda_q` 工程扫描档位，支持从 20k checkpoint 分叉）。

### 5.4 运行单元测试与集成测试

```bash
# 协议校验
python -m utils.rd_experiment_manager validate

# 核心单元测试（7 个测试套件，共 46 项用例）
python -m unittest \
  tests/test_rd_experiment_manager.py \
  tests/test_smol_adc_statistics.py \
  tests/test_smol_attribute_decoder.py \
  tests/test_smol_package_codec.py \
  tests/test_smol_phase2_ablation_hooks.py \
  tests/test_smol_stage_entry.py \
  tests/test_smol_stage_scheduler.py -v

# 端到端五阶段训练集成测试（建议单独运行，共 2 项用例）
python -m unittest tests/test_smol_stage_training_integration.py -v
```

---

## 6. 目录结构说明

```text
Geometry-GS/
├── README.md                          # 项目说明、安装复现指南与最终结果
├── LICENSE.md                         # 许可协议（遵循 3DGS LICENSE）
├── environment.yml                    # Conda 环境定义（Python 3.10 + PyTorch 2.1.2+cu118）
├── requirements.txt                   # 核心 Python 依赖清单
├── train.py                           # 主训练入口（支持 --representation smol 与 hac）
├── arguments/                         # 命令行参数定义（Model/Optimization/PipelineParams）
├── configs/
│   └── rd_protocol/
│       ├── protocol.yaml              # 统一 RD 实验与评测协议规范
│       ├── datasets.yaml              # 数据集路径、分辨率与 indoor/outdoor 分组配置
│       └── methods/
│           ├── smol_gs.yaml           # Smol-GS 固化参数、室内/室外覆写与码率点配置
│           └── hac_plus.yaml          # 原 HAC++ 基线配置
├── scene/
│   ├── smol_gaussian_model.py         # Smol-GS 紧凑高斯基元与多阶段模型实现
│   ├── smol_attribute_decoder.py      # 5 组隐式属性解码器（含 LeakyReLU C1 mlp_oct）
│   └── gaussian_model.py              # 原 HAC++ 模型实现
├── gaussian_renderer/                 # Smol-GS 与 HAC++ 光栅化渲染接口
├── utils/
│   ├── rd_experiment_manager.py       # 统一 RD 配置解析、命令生成与指标标准化工具
│   ├── smol_scheduler.py              # 五阶段学习率、正则与训练调度器
│   ├── smol_stage_entry.py            # 阶段入口、checkpoint 序列化与 manifest 记录
│   ├── smol_adc.py                    # 自适应致密化、可见性统计与剪枝压缩
│   ├── smol_geometry.py               # AABB、Morton 码、Octree 坐标量化与 PE
│   ├── smol_dedup.py                  # 体素级去重逻辑
│   ├── smol_hash_grid.py              # 1-bit Binary Hash Grid
│   ├── smol_entropy_model.py          # MLP_h 上下文熵模型
│   ├── smol_quantization.py           # STE/均匀噪声/硬量化与高斯 NLL 码率损失
│   ├── smol_feature_compression.py    # Stage 4 特征压缩训练逻辑
│   ├── smol_coordinate_compression.py # Stage 5 坐标压缩训练逻辑
│   ├── smol_octree_codec.py           # Octree + Huffman 几何无损编解码器
│   ├── smol_attribute_codec.py        # 算术编码与二值哈希/权重序列化
│   ├── smol_package_codec.py          # 打包/反序列化与推理模型重建
│   └── eval_metrics.py                # 统一评测指标（双口径 LPIPS、uint8 量化等）
├── scripts/
│   ├── eval_smol_nozip.py             # 内存无 .zip 真实码流体积 + float16 硬量化评测脚本
│   ├── run_mipnerf360_smol_nozip.py   # Mip-NeRF 360 9 场景可续跑复现脚本（推荐）
│   └── run_mipnerf360_smol_base.py    # 早期阶段兼容运行脚本（保留作历史参考）
├── results/
│   └── smol_gs_mipnerf360/
│       ├── phase6_all9_summary.json   # Phase 6 全 9 场景最终汇总 JSON（含各组件字节细分）
│       └── phase6_all9_table.csv      # Phase 6 全 9 场景指标对比 CSV
├── tests/                             # 单元测试、验证脚本与五阶段集成测试
├── docs/                              # 分步骤架构设计、审计与验证技术文档（Step 2–7）
├── handoff/                           # 阶段性实验复盘与交接记录（01–03）
├── submodules/                        # CUDA 扩展源码压缩包（diff-gaussian-rasterization 等）
├── lpipsPyTorch/                      # 本地 LPIPS 模块
├── run_shell_*.py                     # 原 HAC++ 各数据集批处理入口脚本
├── data/                              # [本地忽略] 数据集目录
└── experiments/                       # [本地忽略] 训练输出与实验日志目录
```

---

## 7. Mip-NeRF 360 全 9 场景复现结果

以下结果由固化配置（`configs/rd_protocol/methods/smol_gs.yaml`：`smol_base`，`seed=0`，35,000 步）在单卡 RTX 4090 D 上完整训练，并经 `scripts/eval_smol_nozip.py` 在 `float16` 权重 + 硬量化属性下测得。完整明细与各码流组件字节分解见：

- 汇总 JSON：[`results/smol_gs_mipnerf360/phase6_all9_summary.json`](results/smol_gs_mipnerf360/phase6_all9_summary.json)
- 汇总 CSV：[`results/smol_gs_mipnerf360/phase6_all9_table.csv`](results/smol_gs_mipnerf360/phase6_all9_table.csv)

### 7.1 与 Smol-GS v3 论文 Table A15 逐场景对比

| 场景 | 分组 / 分辨率 | 高斯数 `N` | 真实体积 (MB) | Paper (MB) | 体积差 | `bps` | PSNR (`f32` / `u8`) | Paper PSNR | ΔPSNR (dB) | SSIM (`f32`) | Paper SSIM | Inria-LPIPS (`norm=F`) | Paper LPIPS | VGG-LPIPS (`norm=T`) | FPS | `mlp_oct` (`h1/h2/std`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `garden` | outdoor (`images_4`) | 1,058,622 | 10.689 | 11.283 | -5.26% | 80.78 | 27.5514 / 27.5479 | 27.327 | +0.2244 | 0.8602 | 0.8435 | 0.1335 | 0.1566 | 0.1564 | 61.57 | `62/28/0.164` |
| `bicycle` | outdoor (`images_4`) | 766,193 | 7.833 | 5.644 | +38.78% | 81.78 | 25.2181 / 25.2160 | 24.881 | +0.3371 | 0.7596 | 0.7198 | 0.2557 | 0.3102 | 0.2992 | 78.67 | `60/44/0.015` |
| `stump` | outdoor (`images_4`) | 549,326 | 5.908 | 7.015 | -15.79% | 86.03 | 26.6495 / 26.6467 | 26.658 | -0.0085 | 0.7722 | 0.7670 | 0.2500 | 0.2710 | 0.2991 | 89.80 | `49/24/0.017` |
| `flowers` | outdoor (`images_4`) | 861,409 | 8.735 | 9.178 | -4.82% | 81.13 | 21.5753 / 21.5744 | 21.519 | +0.0563 | 0.5980 | 0.5870 | 0.3648 | 0.3790 | 0.3996 | 83.34 | `63/25/0.095` |
| `treehill` | outdoor (`images_4`) | 757,057 | 7.736 | 3.782 | +104.56% | 81.75 | 23.3749 / 23.3735 | 23.210 | +0.1649 | 0.6455 | 0.6350 | 0.3535 | 0.3960 | 0.4158 | 75.64 | `64/31/0.291` |
| `kitchen` | indoor (`images_2`) | 364,916 | 3.777 | 4.470 | -15.50% | 82.81 | 31.2621 / 31.2541 | 31.440 | -0.1779 | 0.9210 | 0.9247 | 0.1433 | 0.1327 | 0.1778 | 78.86 | `64/30/0.443` |
| `room` | indoor (`images_2`) | 270,818 | 2.818 | 2.858 | -1.41% | 83.24 | 31.9768 / 31.9670 | 32.088 | -0.1112 | 0.9178 | 0.9240 | 0.2312 | 0.2060 | 0.3055 | 112.97 | `60/14/0.119` |
| `bonsai` | indoor (`images_2`) | 424,399 | 4.070 | 4.010 | +1.49% | 76.71 | 32.8306 / 32.8188 | 32.971 | -0.1404 | 0.9419 | 0.9450 | 0.2159 | 0.1880 | 0.2701 | 105.56 | `48/14/0.106` |
| `counter` | indoor (`images_2`) | 333,553 | 3.598 | 4.498 | -20.01% | 86.29 | 29.5204 / 29.5150 | 29.707 | -0.1866 | 0.9064 | 0.9140 | 0.2147 | 0.1910 | 0.2784 | 93.96 | `58/23/0.089` |
| **Indoor 4 均值** | `indoor_4` | **348,421.5** | **3.566** | **3.959** | **-9.94%** | **82.26** | **31.3975 / 31.3887** | **31.5515** | **-0.1540** | **0.9218** | **0.9269** | **0.2013** | **0.1794** | **0.2579** | **97.84** | — |
| **Outdoor 5 均值** | `outdoor_5` | **798,521.4** | **8.180** | **7.380** | **+10.84%** | **82.29** | **24.8738 / 24.8717** | **24.7190** | **+0.1548** | **0.7271** | **0.7105** | **0.2715** | **0.3026** | **0.3140** | **77.80** | — |
| **All 9 均值** | `all_9` | **598,477.0** | **6.129** | **5.860** | **+4.60%** | **82.28** | **27.7732 / 27.7681** | **27.7557** | **+0.0176** | **0.8136** | **0.8067** | **0.2403** | **0.2478** | **0.2891** | **86.71** | — |

### 7.2 结果要点

- **全 9 场景平均画质全面超过或持平论文 Table A15**：平均 PSNR `27.7732 dB`（`+0.0176 dB`）、SSIM `0.8136`（`+0.0070`）、Inria-LPIPS `0.2403`（`-0.0075`，越低越好）；真实码流平均体积 `6.129 MB`（较论文 `5.860 MB` 仅 `+4.60%`），平均每高斯编码开销 `82.28 bps`，平均推理速度 `86.71 FPS`。
- **室内 4 场景**：平均体积 `3.566 MB`，比论文（`3.959 MB`）小 **9.94%**，平均 PSNR 仅差 `-0.154 dB`，且全部 4 场景无任何非有限梯度跳过或 OOM。
- **室外 5 场景**：平均 PSNR 高出论文 `+0.155 dB`、SSIM `+0.0166`、Inria-LPIPS `-0.0310`，其中 `garden` / `stump` / `flowers` 三场景体积均低于论文。
- **训练稳定性与不变量检查**：全部 9 个场景 `skipped_nonfinite_grad_steps=0`、`oob_pruned=0`、`mlp_oct` 激活全部健康存活、无 `.zip` 磁盘产物写入。

---

## 8. 兼容运行原 HAC++ 基线

本仓库保留了原 [HAC++](https://github.com/YihangChen-ee/HAC-plus) 完整代码与运行脚本。如需运行原 HAC++ 基线：

1. 安装 `submodules/gridencoder` 及外部 GPCC 编码器 `tmc3`（参考 [mpeg-pcc-tmc13](https://github.com/MPEGGroup/mpeg-pcc-tmc13)，并将其加入 `PATH` 或配置在 `utils/gpcc_utils.py` 中）。
2. 运行对应的批处理脚本或通过统一 RD 管理器调用：

```bash
# 原 HAC++ 批处理入口
python run_shell_mip360.py
python run_shell_tnt.py
python run_shell_db.py
python run_shell_bungee.py
python run_shell_blender.py

# 或通过统一 RD 管理器规划 HAC++ 命令
python -m utils.rd_experiment_manager plan --method hac_plus --dataset mipnerf360
```

---

## 9. 引用、许可与致谢

### 9.1 相关论文引用

```bibtex
@article{smolgs2025,
  title={Smol-GS: Compact Representations for Abstract 3D Gaussian Splatting},
  author={Wang, Haishan and Vali, Mohammad Hassan and Solin, Arno},
  journal={arXiv preprint arXiv:2512.00850},
  year={2025}
}
```

```bibtex
@article{hac++2025,
  title={HAC++: Towards 100X Compression of 3D Gaussian Splatting},
  author={Chen, Yihang and Wu, Qianyi and Lin, Weiyao and Harandi, Mehrtash and Cai, Jianfei},
  journal={arXiv preprint arXiv:2501.12255},
  year={2025}
}
```

```bibtex
@inproceedings{hac2024,
  title={HAC: Hash-grid Assisted Context for 3D Gaussian Splatting Compression},
  author={Chen, Yihang and Wu, Qianyi and Lin, Weiyao and Harandi, Mehrtash and Cai, Jianfei},
  booktitle={European Conference on Computer Vision},
  year={2024}
}
```

### 9.2 许可协议

请遵循 [`LICENSE.md`](LICENSE.md)（源自 [3D-GS](https://github.com/graphdeco-inria/gaussian-splatting) 的许可协议）。

### 9.3 致谢

- 感谢 [HAC / HAC++](https://github.com/YihangChen-ee/HAC-plus) 作者提供的清晰压缩代码框架。
- 感谢 [Smol-GS](https://arxiv.org/abs/2512.00850) 作者提出的紧凑表示、多阶段训练与熵编码思路。
- 感谢 [3D-GS](https://github.com/graphdeco-inria/gaussian-splatting) 与 [Scaffold-GS](https://github.com/city-super/Scaffold-GS) 团队的开源基础工作。
