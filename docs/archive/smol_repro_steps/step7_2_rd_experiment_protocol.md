# Step 7.2：Smol-GS 与 HAC++ 统一率失真（RD）实验协议

> **范围与真实性声明**：本协议严格依据 **Smol-GS v3（`arXiv:2512.00850v3`）**、**HAC++（`arXiv:2501.12255`）**、当前仓库 [README.md](file:///root/autodl-tmp/Geometry-GS/README.md)、原始批量脚本 [run_shell_tnt.py](file:///root/autodl-tmp/Geometry-GS/run_shell_tnt.py) / [run_shell_mip360.py](file:///root/autodl-tmp/Geometry-GS/run_shell_mip360.py) / [run_shell_db.py](file:///root/autodl-tmp/Geometry-GS/run_shell_db.py) / [run_shell_blender.py](file:///root/autodl-tmp/Geometry-GS/run_shell_blender.py) / [run_shell_bungee.py](file:///root/autodl-tmp/Geometry-GS/run_shell_bungee.py) 及当前真实代码制定。截至目前，Smol-GS 官方仓库 `AaltoML/Smol-GS` 仍处于 `Codes to be released` 状态，因此**本协议将当前 Smol-GS 实现明确界定为“基于 Smol-GS v3 论文的独立工程复现”**，不宣称已完全复现未公开的官方代码结果。

---

## 一、实验依据核查与论文-代码差异清单

### 1.1 已核实依据来源
1. **Smol-GS 原论文（`arXiv:2512.00850v3`）**：五阶段训练（0–500 / 500–15k / 15k–20k / 20k–30k / 30k–35k，总计 `35,000` 步）、Abstract Gaussian 表示（`feat_dim = 8`）、5 个渲染 MLP（`MLP_o/c/r/s` 3 层 128 维，`MLP_oct` 3 层 64 维）、概率网络 `MLP_h`（`96 -> 128 -> 128 -> 8 + 2*n_f`）、Octree 深度 `R=16`、Eq. (8) 损失与 Eq. (9) 学习率（`I=30,000`）、Table A5/A6 超参数、三个模型规模变体（`Smol-GS-small` $\lambda_o=4\times10^{-7}$、`Smol-GS-base` $\lambda_o=3\times10^{-7}$、`Smol-GS-large` $\lambda_o=1\times10^{-7}$，均配 $\lambda_q=5\times10^{-4}$）。
2. **HAC++ 原论文（`arXiv:2501.12255`）与仓库基线**：`30,000` 步训练、混合 3D-2D 二值哈希网格（3D 12 层 `log2=13`、`fpl=4`；2D 4 层 `log2=15`、`fpl=4`）、`feat_dim=50`、`n_offsets=10`、可变码率扫描 $\lambda \in \{0.004, 0.003, 0.002, 0.001, 0.0005\}$（见 [run_shell_tnt.py](file:///root/autodl-tmp/Geometry-GS/run_shell_tnt.py#L3)）、外部 GPCC 工具 `tmc3`（[utils/gpcc_utils.py](file:///root/autodl-tmp/Geometry-GS/utils/gpcc_utils.py)）。
3. **数据集加载与评测源码**：[scene/dataset_readers.py](file:///root/autodl-tmp/Geometry-GS/scene/dataset_readers.py)、[utils/camera_utils.py](file:///root/autodl-tmp/Geometry-GS/utils/camera_utils.py)、[train.py](file:///root/autodl-tmp/Geometry-GS/train.py)、[utils/eval_metrics.py](file:///root/autodl-tmp/Geometry-GS/utils/eval_metrics.py)、[utils/smol_package_codec.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_package_codec.py)。

### 1.2 论文与当前代码的配置差异（明确记录，不作伪对齐）

| 差异项目 | 论文 / 官方声明 | 当前仓库代码真实行为 | 协议处理与对 RD 的影响 |
| :--- | :--- | :--- | :--- |
| **1. Smol-GS 二值 Hash 编码体积 (`Others`)** | 论文 Table 1 / A15 中 `Others` 仅 `0.009–0.013 MB` | 当前 [smol_hash_grid.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_hash_grid.py#L841) 使用 1-bit 无损打包（`hash.smolhash` 固定 `220,960 B ≈ 0.221 MB`），未做 Bernoulli 算术熵编码与稀疏正则 | **明确记为工程实现差异**：当前 Smol-GS 单场景总体积会比论文多出约 `0.21 MB` 固定开销。 |
| **2. Smol-GS Stage 5 坐标优化方式** | 论文 Sec. 3.6 未明写 30k–35k 期间 `_xyz` 是否完全冻结或使用量化 STE 微调 | 当前 [smol_coordinate_compression.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_coordinate_compression.py#L3-L10) 在 `step=30,000` 执行一次性原子量化 + `"first"` 体素去重 + Morton 重排后冻结 `_xyz` 并微调其余参数 | **明确标注为 Step 6.2/6.8 工程基线**；保留 `dedup_policy` 可配置，不宣称等价官方 Stage 5。 |
| **3. `MLP_h` 量化步长维度与 NLL 积分区间** | Sec. 3.4 文本写 "per-dimension step size"，Eq. (7) 写 $\pm\Delta$ 积分；Table A6 写输出 `8 + 2*n_f = 24` | [smol_entropy_model.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_entropy_model.py#L430-L460) 对齐 Table A6 `24` 维（特征与对数尺度各共享 1 个逐高斯步长），[smol_quantization.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_quantization.py#L424-L439) 使用真实划分单元 `[-0.5Q, +0.5Q]`（以 `log2` 为底，`bits/splat`） | 保证实际算术编码比特数与 NLL 训练目标一致（1:1 对齐算术编码器概率模型）。 |
| **4. 坐标学习率是否乘 `spatial_lr_scale`** | 论文 Table A5 仅列出 `0.0002 -> 1e-5`，未说明是否乘以场景半径 | [smol_gaussian_model.py](file:///root/autodl-tmp/Geometry-GS/scene/smol_gaussian_model.py#L169,L514) 默认 `scale_xyz_lr_by_extent = False`（严格按字面值） | 协议锁定默认 `False`，对超大尺度无界场景保留显式记录。 |
| **5. Mip-NeRF 360 分辨率配置** | 3DGS / 论文常规对户外场景用 `images_4`（1/4）、室内用 `images_2`（1/2） | HAC++ [run_shell_mip360.py](file:///root/autodl-tmp/Geometry-GS/run_shell_mip360.py#L7) 使用 `images/` 配合默认 `resolution=-1`（[loadCam](file:///root/autodl-tmp/Geometry-GS/utils/camera_utils.py#L25-L34) 在 `orig_w > 1600` 时缩放到 `1600px` 宽） | 协议默认采用标准 Mip-NeRF 360 / 3DGS 分辨率（户外 `images_4` / 室内 `images_2`, `r=1`），同时在 [datasets.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/datasets.yaml) 保留旧版 HAC++ `1600px` 上限设置（`images="images", r=-1`）可通过 `--resolution-mode hac_1600cap` 显式选用；**同组对比强制使用相同配置**。 |
| **6. Synthetic-NeRF (Blender) 背景色** | 标准 NeRF-Synthetic 评测常使用白色背景 | HAC++ [run_shell_blender.py](file:///root/autodl-tmp/Geometry-GS/run_shell_blender.py#L6) 未传 `--white_background`（默认黑底 `False`） | 协议默认设为 `white_background=True`，并在对比实验中强制两方法一致。 |
| **7. 原始 HAC++ `train.py` LPIPS 与 PSNR Bug** | 论文与标准评测要求 LPIPS 输入在 `[-1, 1]`、PSNR 按 RGB 联合 MSE 计算 | 原仓库 `train.py` 存在 `lpips_fn(..., normalize=False)` 对 `[0,1]` 图像未归一化及 3D 张量 PSNR 偏差（已在 Step 7.1 统一修复至 [utils/eval_metrics.py](file:///root/autodl-tmp/Geometry-GS/utils/eval_metrics.py)） | **严禁直接将修复前 `results/*.csv` 中的 LPIPS 数值与统一协议 LPIPS 混用对比**；所有正式对比必须重跑或用统一脚本重评。 |
| **8. 压缩文件大小统计口径** | HAC++ 源码以 `bit2MB = 8*1024*1024`（MiB）汇总 `bitstreams/` 与 `get_mlp_size()`；Smol-GS 将全部组件打包为单个 `.zip`（含十进制 MB 与二进制 MiB） | [rd_experiment_manager.py](file:///root/autodl-tmp/Geometry-GS/utils/rd_experiment_manager.py) 为 HAC++ 提供等价打包函数 `package_hac_bitstreams_for_fair_size`（将 `bitstreams/` + `checkpoint.pth` 按相同 `ZIP_DEFLATED(level=6)` 打包） | 统一同时汇报 `size_bytes_final_zip`、`size_bytes_uncompressed`、`size_mb_decimal`（$/10^6$）与 `size_mib`（$/2^{20}$）。 |
| **9. Smol-GS Stage 3 透明度正则与数值防护** | Eq. (8) 对全量 $N$ 个高斯求和；`MLP_s` 无输出限幅；默认 `log_scale_max = 5.0`、不限各向异性跨度 | [smol_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml) 启用 `--smol_opacity_reg_mode visible_only`、`--smol_grad_clip_norm 2.0`、`--smol_skip_nonfinite_grad`、`--smol_log_scale_max 3.0`、`--smol_log_scale_max_aspect 6.0`（`smol_mlp_grad_clip_norm=0.0`、`smol_grad_spike_skip_norm=0.0` 禁用），并在 [smol_attribute_decoder.py](file:///root/autodl-tmp/Geometry-GS/scene/smol_attribute_decoder.py) 中对 `raw_scaling` 限幅 `[-10.0, 10.0]` 且强制解码尺度各向异性与数值下界 `min(s_ctrl, max(max_axis/500, 1e-6))` | **明确标注为工程稳定性近似**：`visible_only` 仅对当前视锥预筛活跃高斯计算 $\mathcal{L}_o$，`log_scale_max_aspect=6.0`（`_scaling_controller` 轴间跨度 $\le 6.0$）与解码尺度长短轴比 $\le 500:1$ 阻断各向异性针状高斯引发的 $10^7+$ 逆协方差梯度爆发，使 `--smol_grad_clip_norm 2.0` 不误伤正常高斯更新；论文超参数（$\lambda_o,\lambda_q,n_f,R$ 及 Table A5 学习率）保持不变。 |

---

## 二、统一实验条件总表

协议配置集中存储于 [configs/rd_protocol/protocol.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/protocol.yaml) 与 [configs/rd_protocol/datasets.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/datasets.yaml)：

| 协议维度 | 统一规定与参数取值 | 代码追溯位置 |
| :--- | :--- | :--- |
| **数据集与场景（Tier 1 主评测）** | **Tanks & Temples** (`truck`, `train`)；**Deep Blending** (`drjohnson`, `playroom`)；**Mip-NeRF 360** 全 9 场景 (`bicycle`, `garden`, `stump`, `flowers`, `treehill`, `room`, `counter`, `kitchen`, `bonsai`) | [datasets.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/datasets.yaml) |
| **数据集与场景（Tier 2 扩展评测）** | **Synthetic-NeRF** 8 场景 (`chair`, `drums`, `ficus`, `hotdog`, `lego`, `materials`, `mic`, `ship`)；**BungeeNeRF** 6 场景 (`amsterdam`, `bilbao`, `hollywood`, `pompidou`, `quebec`, `rome`) | [datasets.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/datasets.yaml) |
| **训练视角与测试视角划分** | **COLMAP (`lod=0`)**：按 `image_name` 字典序排序，`idx % 8 == 0` 为测试视角，其余为训练视角（`--eval`）；<br>**BungeeNeRF (`lod=30`)**：`idx <= 30` 为测试视角，`idx > 30` 为训练视角；<br>**Blender**：`transforms_train.json` 训练，`transforms_test.json` 测试。禁止对测试视角随机重排 | [scene/dataset_readers.py:155-175,319-328](file:///root/autodl-tmp/Geometry-GS/scene/dataset_readers.py#L155-L175) |
| **图像分辨率** | `tandt`: `r=1, images`；`deep_blending`: `r=1, images`；`mipnerf360`: 默认采用标准 3DGS 口径（户外 `images_4` / 室内 `images_2`, `r=1`），可选 `--resolution-mode hac_1600cap`（`r=-1, images`，1600px 上限，对齐旧版 `run_shell_mip360.py`）；`nerf_synthetic`: `r=1, white_background=True`；`bungeenerf`: `r=1, lod=30` | [utils/camera_utils.py:19-53](file:///root/autodl-tmp/Geometry-GS/utils/camera_utils.py#L19-L53)、[datasets.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/datasets.yaml) |
| **训练迭代次数** | **HAC++**：`30,000` 步；<br>**Smol-GS 复现**：`35,000` 步（Stage 1: `0–500`、Stage 2: `500–15k`、Stage 3: `15k–20k`、Stage 4: `20k–30k`、Stage 5: `30k–35k`） | [hac_plus.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/hac_plus.yaml)、[smol_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml) |
| **Gaussian 初始化配置** | **COLMAP / BungeeNeRF**：加载 `sparse/0/points3D.{ply,bin,txt}`；<br>**Blender**：随机生成 `10,000` 个点于 `[-1.3, 1.3]^3`（[dataset_readers.py:333-342](file:///root/autodl-tmp/Geometry-GS/scene/dataset_readers.py#L333-L342)）。<br>**Smol-GS**：`_scaling_controller = log(sqrt(distCUDA2))`，`_feature ~ N(0, 0.01^2)`（`seed=0`） | [smol_gaussian_model.py:469-511](file:///root/autodl-tmp/Geometry-GS/scene/smol_gaussian_model.py#L469-L511) |
| **渲染器配置** | 双方共用未修改的 CUDA `diff_gaussian_rasterization.GaussianRasterizer`（`scale_modifier=1.0`, `prefiltered=False`, `sh_degree=1`）；Smol-GS 默认开启保守视锥预筛 `use_prefilter=True` | [gaussian_renderer/smol_renderer.py:425-442](file:///root/autodl-tmp/Geometry-GS/gaussian_renderer/smol_renderer.py#L425-L442)、[gaussian_renderer/\_\_init\_\_.py:236-262](file:///root/autodl-tmp/Geometry-GS/gaussian_renderer/__init__.py#L236-L262) |
| **图像评价指标** | 统一由 [utils/eval_metrics.py](file:///root/autodl-tmp/Geometry-GS/utils/eval_metrics.py) 定义：4D RGB-MSE PSNR、11×11 高斯窗口 SSIM、**VGG LPIPS（`normalize=True`，输入映射到 `[-1, 1]`）**。跨方法主表统一采用 `png_uint8` 口径（匹配 HAC++ 落盘 PNG 评测），Smol-GS 同步记录 `float32` 口径（`eval_protocol="both"`） | [utils/eval_metrics.py](file:///root/autodl-tmp/Geometry-GS/utils/eval_metrics.py)、[protocol.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/protocol.yaml) |
| **压缩文件统计规则** | 主计量单位为**精确字节 `bytes`**，同时换算十进制 `MB = bytes / 1e6` 与二进制 `MiB = bytes / 2^20`。必须计入全部独立解码所需组件（几何、属性、Hash 表、全部解码与概率 MLP、包围盒与清单），统一使用 `ZIP_DEFLATED(level=6)` 统计 `final_zip_bytes` 与 `uncompressed_bytes` | [smol_package_codec.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_package_codec.py)、[rd_experiment_manager.py](file:///root/autodl-tmp/Geometry-GS/utils/rd_experiment_manager.py) |
| **GPU 与软件环境** | 单卡 NVIDIA GeForce RTX 4090 D（49 GB VRAM，`sm_89`）、Python `3.10.8`、PyTorch `2.1.2+cu118`、CUDA `11.8`、GCC `11.3.0`；固定随机种子 `seed = 0` | 本地实测环境（Step 7.1 验证） |

---

## 三、对比实验对象与非官方边界声明

| 编号 | 对比对象 | 配置来源 | 码率控制点 | 运行前置依赖与声明 |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **原始 HAC++ (`hac_plus`)** | [configs/rd_protocol/methods/hac_plus.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/hac_plus.yaml) | $\lambda \in \{0.004, 0.003, 0.002, 0.001, 0.0005\}$（同步按数据集公式调整 `mask_lr_final`） | 需安装 MPEG GPCC 编码器 `tmc3` 并放入 `PATH`；使用修复后的统一指标脚本（不可直接对比未修复的旧 `results/*.csv` LPIPS） |
| **2** | **当前 Smol-GS 复现 (`smol_gs`)** | [configs/rd_protocol/methods/smol_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml) | **Track A（论文变体对照）**：`smol_small` ($\lambda_o=4\times10^{-7}$)、`smol_base` ($\lambda_o=3\times10^{-7}$)、`smol_large` ($\lambda_o=1\times10^{-7}$)，固定 $\lambda_q=5\times10^{-4}$；<br>**Track B（$\lambda_q$ 连续 RD 曲线扫描）**：$\lambda_q \in \{4\times10^{-3}, 2\times10^{-3}, 1\times10^{-3}, 5\times10^{-4}, 1\times10^{-4}\}$ | **非官方代码声明**：由于 `AaltoML/Smol-GS` 尚未发布源码，当前实现包含工程假设（log-space 尺度量化、表 A6 24 维步长共享、`hash.smolhash` 1-bit 打包、Stage 5 冻结体素量化），严禁声称已等价复现官方未开源代码 |
| **3** | **论文外部文献基准（只读参考）** | Smol-GS v3 论文报告值 / HAC++ 论文报告值 | 仅作外部趋势参考，不混入同一实测公平表格 | 若分辨率或 LPIPS 口径存在差异（如分辨率下采样或 PNG vs FP32），必须在表格脚注显式标注 |

---

## 四、不同方法之间的公平性约束

1. **硬性不可变约束（Violating any = 无效对比）**：
   - 相同数据集路径、相同场景子集、相同训练/测试视角划分与相机顺序。
   - 相同图像目录（`images` / `images_2` / `images_4`）、相同分辨率参数（`-r`）与相同背景色（`white_background`）。
   - 相同渲染器后端（`diff_gaussian_rasterization`）与相同评价函数（[utils/eval_metrics.py](file:///root/autodl-tmp/Geometry-GS/utils/eval_metrics.py) 的 4D PSNR、11×11 SSIM、VGG `normalize=True` LPIPS）。
   - 相同文件体积边界：HAC++ 必须使用 `package_hac_bitstreams_for_fair_size()` 将 `bitstreams/` 与 `checkpoint.pth` 打包并计入全部组件体积，与 Smol-GS 的 `.zip` 同口径对比；禁止把只含属性比特的 `attributes_only_bytes` 或原始 `point_cloud.ply` 当作压缩体积。
   - 必须通过无训练态独立解码校验（Smol-GS 强制运行隔离临时目录 `eval-zip`；HAC++ 使用 `decoded_version=True`）。
2. **方法固有差异（允许存在但必须如实记录）**：
   - 训练步数：`30,000`（HAC++）vs `35,000`（Smol-GS 五阶段）。
   - 坐标编码器：外部 GPCC `tmc3`（HAC++）vs 内置 Octree + Canonical Huffman（Smol-GS）。
   - 概率模型：5% 随机采样子集 + `Channel_CTX_fea` + 2-GMM（HAC++）vs 全量特征对角高斯 + 二值 Hash（Smol-GS）。

---

## 五、推荐实验目录结构与配置追溯机制

### 5.1 推荐目录结构
```text
Geometry-GS/
├── configs/rd_protocol/
│   ├── protocol.yaml               # 全局公平性约束、评测口径、体积统计规则
│   ├── datasets.yaml               # 5 个数据集的视角划分、分辨率、背景色与差异注释
│   └── methods/
│       ├── hac_plus.yaml           # HAC++ 基线固定参数、数据集参数与 5 个 lambda 点
│       └── smol_gs.yaml            # Smol-GS 固定参数、Track A (lambda_o) 与 Track B (lambda_q)
├── experiments/                    # 全部正式 RD 实验输出根目录
│   ├── registry.jsonl              # 全局不可变实验注册表（每行一次实验的 ID 与元信息）
│   ├── rd_summary.csv              # summarize 生成的跨方法 RD 总表
│   └── <exp_id>/                   # 唯一 ID: {YYYYMMDD_HHMMSS}_{method}_{dataset}_{scene}_{rate}_s{seed}_{sha8}
│       ├── exp_config.resolved.json # 完整解析配置 + CLI 命令 + Git HEAD + GPU/CUDA 环境快照
│       ├── checkpoints/            # 训练中间与最终 .pth Checkpoint
│       ├── compressed/             # 最终独立压缩包 (.zip)
│       ├── metrics/rd_metrics.json # 标准化单一指标文件（bytes, MB, MiB, PSNR/SSIM/LPIPS, FPS）
│       ├── logs/                   # 训练进度与阶段日志
│       └── renders/                # 评测渲染样图
└── utils/rd_experiment_manager.py  # 统一配置校验、命令规划、运行准备与指标聚合管理器
```

### 5.2 追溯机制
每次调用 `python -m utils.rd_experiment_manager run ...`（包括 `--dry-run`）都会：
1. 根据全部解析参数计算 8 位配置哈希，与 UTC 时间戳、方法、数据集、场景、码率点、种子拼接成全局唯一 `exp_id`；
2. 采集当前 `git rev-parse HEAD`、工作区脏状态、Python/PyTorch/CUDA 版本、GPU 型号及 `tmc3` 路径，写入 `exp_config.resolved.json`；
3. 追加一条索引到 `experiments/registry.jsonl`；
4. 实验结束后通过 `normalize_run_metrics()` 将各自方法输出规整为统一格式的 `metrics/rd_metrics.json`，再汇总生成 `rd_summary.csv`。

---

## 六、新增配置文件与修改代码位置清单

| 类型 | 路径 | 职责说明 |
| :--- | :--- | :--- |
| **新增协议文档** | [docs/step7_2_rd_experiment_protocol.md](file:///root/autodl-tmp/Geometry-GS/docs/step7_2_rd_experiment_protocol.md) | Step 7.2 统一 RD 实验协议正文 |
| **新增全局配置** | [configs/rd_protocol/protocol.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/protocol.yaml) | 全局评测指标、体积统计与公平性约束 |
| **新增数据集配置** | [configs/rd_protocol/datasets.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/datasets.yaml) | 5 个数据集标准配置与差异标注 |
| **新增方法配置** | [configs/rd_protocol/methods/hac_plus.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/hac_plus.yaml) | HAC++ 固定超参、数据集参数与 5 档 $\lambda$ |
| **新增方法配置** | [configs/rd_protocol/methods/smol_gs.yaml](file:///root/autodl-tmp/Geometry-GS/configs/rd_protocol/methods/smol_gs.yaml) | Smol-GS 固定超参、Track A ($\lambda_o$) 与 Track B ($\lambda_q$) |
| **新增管理脚本** | [utils/rd_experiment_manager.py](file:///root/autodl-tmp/Geometry-GS/utils/rd_experiment_manager.py) | 配置校验、命令生成、目录/溯源管理、HAC++ 公平打包与 RD 汇总 |
| **新增单元测试** | [tests/test_rd_experiment_manager.py](file:///root/autodl-tmp/Geometry-GS/tests/test_rd_experiment_manager.py) | 验证配置解析、命令构建、唯一 ID、dry-run 溯源、公平打包与 `--smol_lambda_opacity` |
| **修改训练入口** | [train.py](file:///root/autodl-tmp/Geometry-GS/train.py#L591-L595) | 新增 `--smol_lambda_opacity` 参数支持 Smol-GS-small/base/large 三档变体 |
| **修改阶段调度入口** | [utils/smol_stage_entry.py](file:///root/autodl-tmp/Geometry-GS/utils/smol_stage_entry.py#L268-L295) | 将 `--smol_lambda_opacity` 注入 `SmolStageScheduleConfig` 并持久化至 `smol_run_manifest.json` / `rd_summary.json` |
