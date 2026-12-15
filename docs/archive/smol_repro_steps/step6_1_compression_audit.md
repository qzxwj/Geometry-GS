# Step 6.1：HAC++ Feature Compression 与 Smol-GS v3 属性压缩源码审计报告

> **后续裁决**：四大歧义 A–D 与三大风险 E–G 的默认设计已在 [Step 6.2：属性压缩设计](step6_2_compression_design.md) 敲定。本文保留审计时的问题与源码事实；下文“待审查 / Step 6.2 决策需求”作为历史问题阅读，实施以 Step 6.2 为准。设计定稿不代表风险修复或训练验收已经完成。

> **审计边界声明**：本任务严格限定为源码阅读、论文分析与差异审计，**未修改任何业务源码**（`scene/`、`gaussian_renderer/`、`train.py`、`arguments/`、`utils/`、`tests/`、`submodules/` 保持完全只读）。文中全部结论严格区分**论文明确规定（Smol-GS v3 `arXiv:2512.00850v3`）**、**现有源码真实行为（精确至路径、函数名与行号）**与**待审查工程假设 / 风险**。

---

## 0. 项目状态与前序阶段核查

### 0.1 Git 分支、Commit 与工作区状态

- **当前分支**：`main`（追踪 `origin/main`）。
- **当前 HEAD Commit**：`a1a040effd90100ebd290694e883d22156a758ac`（`Step 5.1-5.7: Implement Smol-GS dynamic parameters, ADC statistics, covariance densification, pruning, opacity regularization, and 5-stage scheduler`），领先 `origin/main`（原始 HAC++ 基线 `46e3c4f`）4 个提交。
- **工作区状态**：已追踪源码文件完全干净，仅存在未跟踪目录 `outputs/` 与 Python `__pycache__/`。

### 0.2 Step 2–5 设计文档与验收报告核查

| 阶段 | 已核查文档与提交 | 核心完成内容 |
| --- | --- | --- |
| **Step 2** | [step2_1_hac_architecture.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step2_1_hac_architecture.md)、[step2_2_refactor_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step2_2_refactor_design.md)（`f0d4a8c`） | 剥离 Anchor-Offset 架构，确立独立 Abstract Gaussian 表示（`_xyz`, `_feature`, `_scaling_controller`）及 log-space `_scaling_controller` 工程约定。 |
| **Step 3** | [step3_1_decoder_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_1_decoder_audit.md)–[step3_5_optimizer_and_checkpoint.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_5_optimizer_and_checkpoint.md)（`6c02789`） | 实现正式 5-MLP `SmolAttributeDecoder`（`mlp_opacity`, `mlp_color`, `mlp_rotation`, `mlp_scaling`, `mlp_oct`）、[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) 1-to-1 渲染、8 组 Adam 注册、Eq. (9) 调度及 `FORMAT_VERSION = 3` Checkpoint。 |
| **Step 4** | [step4_1_geometry_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_1_geometry_audit.md)–[step4_6_geometry_codec.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_6_geometry_codec.md)（`f51302c`） | 实现非对称 `SmolAABB`、`float64` 坐标量化、`int64` Morton 编码与 `[N, 3R]` 实时八叉树位置编码、体素冲突去重快照 `SmolGeometrySnapshot` 及 `SMOLGEO1` Occupancy-Octree Canonical Huffman 编解码器（`tandt/truck` `R=16` 实测 `16.384 bits/splat`，独立冷启动解码渲染最大像素差 `0.0`）。 |
| **Step 5** | [step5_1_adc_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step5_1_adc_audit.md)–[step5_7_training_scheduler.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step5_7_training_scheduler.md)（`a1a040e`） | 实现原子动态参数增删、9 个 ADC 统计 Buffer、协方差采样增密、双条件剪枝、全量 $\mathcal{L}_o$ 正则及五阶段训练调度器 `SmolStageScheduler` / `SmolStageTrainer`（全量 83 项单元测试通过）。 |

### 0.3 20k Checkpoint 真实核查（关键事实纠正）

经全局检索整个仓库及 `outputs/` 目录，**当前工作区不存在 20,000 步（20k）Checkpoint**：

- 仓库现存全部 `.pth` 文件为：
  1. [ckpt_step5.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_5_verify/ckpt_step5.pth)（Step 3.5，5 步）
  2. [mlp_step5.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step3_5_verify/mlp_step5.pth)（Step 3.5，仅 MLP）
  3. [ckpt_none_step5.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step4_4_verify/ckpt_none_step5.pth)（Step 4.4，5 步）
  4. [ckpt_octree_step5.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step4_4_verify/ckpt_octree_step5.pth)（Step 4.4，5 步）
  5. [base_ckpt_step700.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step5_6_verify/base_ckpt_step700.pth)（Step 5.6，实测加载 `iteration = 699`）
- 实测检查 `base_ckpt_step700.pth` 结构为：`format_name = 'smol_gs_abstract_gaussian'`、`format_version = 3`、`decoder_version = 'smol_gs_v3_step3'`、`representation = 'abstract_gaussian'`、`iteration = 699`，包含键 `['format_name', 'format_version', 'decoder_version', 'representation', 'iteration', 'config', 'lr_configs', 'optimizer_hyperparams', 'params', 'mlp_state_dicts', 'optimizer', 'spatial_lr_scale', 'aabb', 'adc_state']`。
- Step 5.7（[step5_7_training_scheduler.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step5_7_training_scheduler.md#L78-L88)）仅在缩短阶段配置下完成 `0 -> 80` 步集成测试与断点恢复一致性测试，且主入口 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py) 仍保留原始 HAC++ 训练逻辑、尚未接通 `--representation smol`。因此，在真实执行 20k–30k 压缩训练之前，**生成并验收真实 20k Checkpoint 是必须满足的前置依赖条件**。

### 0.4 当前 Feature 与 Scaling Controller 参数化方式

依据 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L171-L181) 与 [L353-L368](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L353-L368)、[L442-L460](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L442-L460)：

| 参数名 | Shape / Dtype | 参数化与存储域 | 初始化方式 | 前向访问方式 |
| --- | --- | --- | --- | --- |
| `_xyz` | `[N, 3]` / `float32` | 连续世界坐标 $\mathbf{x} \in \mathbb{R}^3$ | SfM 点云坐标 | `get_xyz -> self._xyz` |
| `_feature` | `[N, 8]` / `float32` | 无约束实数特征 $\mathbf{f} \in \mathbb{R}^{n_f}$ | $\mathcal{N}(0, 0.01^2)$（工程假设） | `get_feature -> self._feature` |
| `_scaling_controller` | `[N, 3]` / `float32` | **log-space 存储**（前序阶段工程假设） | `log(sqrt(clamp_min(distCUDA2, 1e-7)))` 重复 3 维 | `get_scaling_controller -> torch.exp(self._scaling_controller)`；`get_scaling_controller_raw -> self._scaling_controller` |

在渲染链路中，[decode_abstract_gaussians](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L185-L241) 读取 `pc.get_scaling_controller`（已 `exp()` 激活的正值），并显式以 `scaling_controller_is_log=False` 传入 `SmolAttributeDecoder.decode_attributes(...)`。

### 0.5 原始 HAC++ 压缩模块保留与 Smol-GS 关闭状态

- **原始 HAC++ 压缩代码完整保留且未改动**：[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py)、[gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py)、[train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py)、[encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py)、[encodings_cuda.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py)、[entropy_models.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/entropy_models.py)、[gpcc_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/gpcc_utils.py) 与 CUDA 源码归档 `submodules/gridencoder.zip`、`submodules/arithmetic.zip` 均原样保留。
- **CUDA 扩展运行环境已验证可用**：`/home/lsh/Documents/miniconda3/envs/HAC++/bin/python`（Python 3.8.12、PyTorch `2.1.2+cu118`、CUDA 可用）可直接导入 `_gridencoder`（`/mnt/dataset/lsh/xwj/HAC-plus/submodules/gridencoder/_gridencoder.cpython-38-x86_64-linux-gnu.so`）与 `arithmetic`（`/mnt/dataset/lsh/xwj/HAC-plus/submodules/arithmetic/arithmetic.cpython-38-x86_64-linux-gnu.so`）。
- **Smol-GS 当前关闭的压缩模块**：`SmolGaussianModel` 中未包含 Hash Grid（`encoding_xyz`）、`MLP_h`、属性量化器、Gaussian 熵模型与算术编解码；[SmolCompressionHooks](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L151-L198) 对 Stage 4（`20k–30k`）和 Stage 5（`30k–35k`）的所有方法均显式抛出 `NotImplementedError` 阻断运行。

---

## 1. Smol-GS 压缩数学规范

以下全部规范严格提取自 Smol-GS v3（`arXiv:2512.00850v3`）对应章节与表格：

| 规范项目 | 论文出处 | 数学定义与配置规定 | 论文未公开 / 歧义点 |
| --- | --- | --- | --- |
| **坐标量化与八叉树** | Sec. 3.1 Eq. (1), App. A.4 | 非对称 AABB $[\mathbf{x}_{\min}, \mathbf{x}_{\max}]$，深度 $R=16$，体素边长 $b_R = (\mathbf{x}_{\max} - \mathbf{x}_{\min}) / 2^R$，$\hat{\mathbf{x}} = b_R \cdot \lfloor (\mathbf{x} - \mathbf{x}_{\min}) / b_R \rfloor + 0.5 b_R + \mathbf{x}_{\min}$；同体素多余 splat 剪枝；BFS Occupancy Byte + Huffman 编码。 | 30k–35k 期间 $\mathbf{x}$ 是否完全冻结还是继续用量化 STE 优化（**问题 D**）。 |
| **Hash Grid 维度与架构** | Sec. 3.4, App. A.1, App. A.4 | 基于 HAC [3] 的 InstantNGP 风格混合 2D + 3D 哈希编码，参数二值量化（binary）。3D 分辨率 `(18, 24, 33, 44, 59, 80, 108, 148, 201, 275, 376, 514)`（12 层），表大小 $2^{13}$；2D 分辨率 `(130, 258, 514, 1026)`（4 层），表大小 $2^{15}$；每层特征维 `4`。3D 输出 `48` 维 + 3 个 2D 平面（XY/XZ/YZ）输出 `48` 维，总输出 **`96` 维**。 | 坐标映射到 `[0, 1]` 的边界外扩规则及二进制 Hash 权重是否计入训练损失未在正文中写明。 |
| **概率预测网络 `MLP_h`** | Sec. 3.4, App. A.4 Table A6 | $\bm{\mu}_{\mathbf{f}}, \bm{\Sigma}_{\mathbf{f}}, \Delta_f = \mathrm{MLP}_h(\mathrm{Hash}(\mathbf{x}))$。Table A6 规定：Input Dim = `96`，Layers = `3`，Hidden Dim = `128`，Output Dim = `8 + 2*n_f`（$n_f=8$ 时为 `24`），激活 `ReLU/None`。 | 正文描述“per-dimension step size”按字面需 `33` 维，与 Table A6 `8 + 2*n_f = 24` 存在冲突（**问题 A**）；且未给出 `MLP_h` 同时输出 $\mathbf{s}$ 分布参数时的具体切片顺序及正值约束函数。 |
| **Feature 与 Scaling 量化** | Sec. 3.4 | $\hat{\mathbf{f}} = \Delta_f \odot \mathrm{round}(\mathbf{f} / \Delta_f)$；缩放控制器 $\hat{\mathbf{s}}$ 与 $\mathcal{L}_{\mathrm{NLL}}(\mathbf{s})$ 同理定义。 | 未公开训练期用加噪还是 Round STE、$\Delta$ 基础步长初值与正值参数化、以及 $\mathbf{s}$ 在 log-space 还是 linear-space 量化（**问题 C**）。 |
| **Gaussian 先验与 Eq. (7) NLL** | Sec. 3.4 Eq. (7) | 对角协方差高斯 $\mathcal{N}(\mathbf{f}; \bm{\mu}_{\mathbf{f}}, \bm{\Sigma}_{\mathbf{f}})$；Eq. (7) 写作 $\mathrm{NLL}(\mathbf{f}) = -\log \int_{\hat{\mathbf{f}}-\Delta_f}^{\hat{\mathbf{f}}+\Delta_f} \mathcal{N}(\mathbf{f}'; \bm{\mu}_{\mathbf{f}}, \bm{\Sigma}_{\mathbf{f}})\,\mathrm{d}\mathbf{f}'$；$\mathcal{L}_{\mathrm{NLL}}(\mathbf{f}) = \frac{1}{N}\sum_{i=1}^{N}\mathrm{NLL}(\mathbf{f}_i)$。 | 积分区间 $\pm\Delta$ 使相邻 bin 重叠（**问题 B**）；未说明 $\log$ 底数（$\log_2$ vs $\ln$）及聚合时是否除以属性总维度（$n_f$ 与 $3$）。 |
| **训练阶段与目标函数** | Sec. 3.6 Eq. (8), App. A.4, App. B.1 Table A10 | Stage (4) `20k–30k`：启用 $\mathbf{f}, \mathbf{s}$ 量化与算术编码先验；Stage (5) `30k–35k`：启用坐标量化与八叉树压缩。Eq. (8)：$\mathcal{L} = (1-\lambda_s)\mathcal{L}_1 + \lambda_s\mathcal{L}_s + \lambda_o\mathcal{L}_o + \lambda_q[\mathcal{L}_{\mathrm{NLL}}(\mathbf{f}) + \mathcal{L}_{\mathrm{NLL}}(\mathbf{s})]$。默认 $\lambda_s=0.2$，$\lambda_q=5\times 10^{-4}$，Stage 4–5 中 $\lambda_o=0$。 | 未说明 Eq. (8) 中 `Hash` 自身码率是否加入 $\mathcal{L}$。 |
| **学习率调度** | App. A.2 Eq. (9) & Table A5 | $\eta_i = \exp((1-t)\log\eta_0 + t\log\eta_{\mathrm{end}})$，$t = \mathrm{clamp}(i/I, 0, 1)$，$I=30{,}000$。Table A5：`MLP_h` 与 `Hash` 均为 $\eta_0 = 0.005 \to \eta_{\mathrm{end}} = 10^{-5}$；$\mathbf{x}: 2\times 10^{-4}\to 10^{-5}$；$\mathbf{f}: 7.5\times 10^{-3}$ 恒定；$\mathbf{s}: 0.01\to 0.002$。 | 未明确 20k 才激活的 `Hash` 与 `MLP_h` 使用全局步 $i$ 还是局部步 $i - 20000$。 |
| **完整存储组件** | Sec. 4 Storage & Table 1 | 单个 zip 文件打包四类内容：(i) occupancy-octree 比特串（$\hat{\mathbf{x}}$）；(ii) 二进制算术编码（$\hat{\mathbf{f}}, \hat{\mathbf{s}}$）；(iii) 6 个 MLP 权重（`MLP_o, c, s, r, oct, h`）；(iv) 元数据（场景上下界、$R$ 与 `Hash(·)`）。 | Table 1 显示 `Others`（含边界、$R$ 与编码后的 `Hash`）平均仅 `0.009–0.013 MB`，说明二值 `Hash` 表经了高压缩率熵编码，但未写明具体编码方式（HAC 中为二值算术编码+稀疏率正则）。 |

Smol-GS-base 在 Table 1 与 Appendix B.5（Table A11 / A13 / A15）的参考基准如下：
- **Table 1 平均体积（MB）**：Mip-NeRF 360 Total `5.860`（`x: 1.186, f: 2.753, s: 1.751, MLPs: 0.157, Others: 0.013`）；Deep Blending Total `2.860`（`x: 0.739, f: 1.097, s: 0.846, MLPs: 0.169, Others: 0.009`）；Tanks and Temples Total `4.784`（`x: 0.843, f: 2.260, s: 1.526, MLPs: 0.143, Others: 0.012`）。
- **Table A11 / A13 / A15（`tandt/truck` 单场景基准）**：`PSNR = 25.889`、`SSIM = 0.879`、`LPIPS = 0.157`、`Size = 5.369 MB`，编码耗时 `1.794 s`（`x: 0.142s, f: 0.977s, s: 0.609s, MLPs: 0.023s`），解码耗时 `2.752 s`（`x: 0.115s, f: 1.572s, s: 1.041s, MLPs: 0.018s`）。

---

## 2. HAC++ 压缩模块调用图

原始 HAC++ 的压缩相关执行链路分布在 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py)、[gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py) 与 [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py) 三处：

```mermaid
flowchart TD
    T0["train.py:L149-151 prefilter_voxel + render(..., step=iteration)"] --> G0["generate_neural_gaussians (gaussian_renderer/__init__.py:L25)"]
    G0 --> S1{"training 状态与 step"}
    S1 -- "train & 3000 < step <= 10000 (L47-51)" --> N1["固定步长 U(-0.5, 0.5) * Q_base 加噪<br/>bit_per_param = None"]
    S1 -- "train & step == 10000 (L53-54)" --> B1["pc.update_anchor_bound()<br/>外扩 20% 全局包围盒"]
    S1 -- "train & step > 10000 (L56-120)" --> R1["渲染路径: 可见 anchor -> calc_interp_feat -> mlp_grid<br/>-> 自适应 Q -> U(-0.5, 0.5) * Q 加噪"]
    S1 -- "train & step > 10000 (L71-119)" --> R2["熵率路径: 全局随机 5% anchor (choose_idx <= 0.05)<br/>-> calc_interp_feat -> mlp_grid -> mlp_deform (Channel CTX)<br/>-> EG_mix_prob_2 + Entropy_gaussian -> bit_per_param"]
    R2 --> L1["train.py:L183-186 叠加速率损失:<br/>lmbda * (bit_per_param + bit_hash_grid / denom)"]
    S1 -- "eval & not decoded_version (L121-136)" --> E1["calc_interp_feat -> mlp_grid -> STE_multistep 硬舍入 (.detach())"]
    S1 -- "eval & decoded_version (L138-139)" --> E2["直接使用已解码参数张量"]
    T0 --> T1["train.py:L274-287 最终测试步"]
    T1 --> C1["estimate_final_bits() (gaussian_model.py:L1130)"]
    T1 --> C2["conduct_encoding() -> gpcc + .b 算术编码流 (L1196)"]
    T1 --> C3["conduct_decoding() -> 解码重构并替换参数 (L1377)"]
```

| 阶段 / 调用路径 | 源码位置 | 核心输入 | 核心输出 / 副作用 |
| --- | --- | --- | --- |
| 训练期 5% 熵率估计 | [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L71-L119) | 全量 `pc.get_anchor`, `_anchor_feat`, `_offset`, `get_scaling`, `get_mask` 中 `<= 0.05` 随机子集 | `bit_per_feat_param`, `bit_per_scaling_param`, `bit_per_offsets_param`, `bit_per_param` |
| 训练期 Hash 码率损失 | [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L183-L186) | `pc.get_encoding_params()`（经 `STE_binary` 输出 `{-1, +1}`） | `bit_hash_grid / (N * (feat_dim + 6 + 3*n_offsets))` 并入 `loss` |
| 评估期未解码硬量化 | [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L121-L136) | 可见切片 `anchor, feat, grid_scaling, grid_offsets` | `STE_multistep.apply(..., Q, global_mean).detach()` |
| 最终码率估计 | [gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1130-L1193) | `mask_anchor` 过滤后有效 Anchor | 估算 `bit_anchor`, `bit_feat`, `bit_scaling`, `bit_offsets`, `bit_hash`, `bit_masks` |
| 离线编码 / 解码 | [gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1196-L1560) | 经 `calculate_morton_order` 排序的离散坐标及属性 | 写出 / 读入 `xyz_gpcc.npz`, `x_bound_*.pkl`, `hash.b`, `masks.b`, `feat_*.b`, `scaling_*.b`, `offsets_*.b` |

---

## 3. Hash Encoder 实现分析

### 3.1 3D + 2D Hash Grid 结构与坐标归一化

- **3D 与 2D 平面实现**：[mix_3D2D_encoding](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L48-L114) 组合 4 个 [GridEncoder](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L224-L312) 实例：`encoding_xyz`（`num_dim=3`）及 `encoding_xy`、`encoding_xz`、`encoding_yz`（`num_dim=2`）。`forward(x)` 通过 `torch.chunk(x, 3, dim=-1)` 将 3D 归一坐标拆成 $(x, y, z)$，分别查询 `(x, y, z)`、`(x, y)`、`(x, z)`、`(y, z)` 后沿 `dim=-1` 拼接输出。
- **坐标归一化方式**：
  1. [update_anchor_bound](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L514-L523) 对 `self._anchor` 求各轴 `min` / `max`，然后**向边界外扩 20%**（`x_bound_min` 负值 $\times 1.2$、正值 $\times 0.8$；`x_bound_max` 正值 $\times 1.2$、负值 $\times 0.8$）。
  2. [calc_interp_feat](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L525-L531) 执行线性归一化 `x = (x - x_bound_min) / (x_bound_max - x_bound_min)` 至 `[0, 1]`。（注：类内 [contract_to_unisphere](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1102-L1127) 已定义但全仓库未被调用。）
  3. CUDA 核 `kernel_grid`（`gridencoder/src/gridencoder.cu:L128-151`）检查输入是否越界 `[0, 1]`，任意维度 `< 0` 或 `> 1` 时输出特征与输入梯度直接置 `0`。

### 3.2 多分辨率插值与哈希索引映射

- **网格映射与边界零填充**：`gridencoder.cu:L166-175` 计算 `pos[d] = inputs[d] * float(resolution - 2) + 0.5`，`pos_grid[d] = floorf(pos[d])`，`pos[d] -= pos_grid[d]`。网格首尾各预留 1 格零边界（`pos_grid_local[d] == 0 || resolution - 1` 时置 `zero_flag = 1`），仅对有效非边界顶点执行 $2^{\text{num\_dim}}$ 线性/双线性/三线性加权并用有效权重和 `wn_re = 1.0 / wn` 归一化（`L240-341`）。这也解释了分辨率列表为何呈 $2^k + 2$（如 `18=16+2`、`130=128+2`、`258=256+2`、`514=512+2`、`1026=1024+2`）。
- **哈希索引函数**：`get_grid_index`（`gridencoder.cu:L61-88`）在 `resolution ** num_dim <= hashmap_size` 时使用直接无冲突线性索引 `index = sum(pos_grid[d] * stride)`；一旦超出 `hashmap_size`，调用空间素数异或 `fast_hash`（素数 `[1, 2654435761, 805459861]`）后再对 `hashmap_size` 取模。

### 3.3 配置对照与实际哈希表容量（不可仅按 `log2_hashmap_size` 估算）

在 [GridEncoder.\_\_init\_\_](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L251-L265) 中，每层实际分配条目数为：
$$\text{params\_in\_level} = \left\lceil \frac{\min(2^{\text{log2\_hashmap\_size}},\, \text{resolution}^{\text{num\_dim}})}{8} \right\rceil \times 8$$

**重要配置差异核查**：
- [GaussianModel.\_\_init\_\_](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L245-L249) 自身默认参数为 `n_features_per_level=2, log2_hashmap_size=19, log2_hashmap_size_2D=17`，仅输出 `48` 维；
- 但主入口 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L582-L584) 的 CLI 默认参数为 `--n_features 4 --log2 13 --log2_2D 15`，与 Smol-GS Appendix A.4 **完全一致**，总输出恰好为 **`96` 维**（3D `12*4 = 48` + 3×2D `3*4*4 = 48`）。

在 Smol-GS / `train.py` 默认配置（`n_features=4`, `log2=13`, `log2_2D=15`）下，经 Python 脚本逐层精确核算结果如下：

| 子网格 | `num_dim` | 分辨率列表 | `max_params` | 逐层实际分配条目数 | 总条目数 | 总标量参数（$\times 4$） | 未压缩 1-bit / FP32 体积 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `encoding_xyz` | `3` | `(18, 24, 33, 44, 59, 80, 108, 148, 201, 275, 376, 514)` | `8,192` | Level 0 占 `5,832`（`18^3 < 8192`）；Level 1–11 各占 `8,192` | `95,944` | `383,776` | `47,972 B` (`0.04575 MB`) / `1.464 MB` |
| `encoding_xy` | `2` | `(130, 258, 514, 1026)` | `32,768` | Level 0 占 `16,904`（`130^2=16900` 向上 8 对齐）；Level 1–3 各占 `32,768` | `115,208` | `460,832` | `57,604 B` |
| `encoding_xz` | `2` | 同上 | `32,768` | 同上 | `115,208` | `460,832` | `57,604 B` |
| `encoding_yz` | `2` | 同上 | `32,768` | 同上 | `115,208` | `460,832` | `57,604 B` |
| **合计** | — | 12 + 3×4 层 | — | — | **`441,568`** | **`1,766,272`** | **`220,784 B` (`0.210556 MB`) / `6.7378 MB`** |

### 3.4 Binary Quantization、存取与 CUDA 依赖

- **Binary 前向与反向**：[STE_binary](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L35-L52) 在 `forward` 先执行 `torch.clamp(input, -1, 1)`，随后按符号映射为 `{-1.0, +1.0}`（`input >= 0 -> +1.0`，`input < 0 -> -1.0`）；`backward` 使用截断直通估计器（HardTanh STE）：仅对 `|input| <= 1` 的元素透传 `grad_output`，区间外梯度置 `0`。
- **反向传递与输入梯度**：`kernel_grid_backward`（`gridencoder.cu:L665-853`）使用 `atomicAdd` 将 `w * wn_re * grad_cur` 累加至 `grad_embeddings`。注意 [GridEncoder.forward](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L308) 传入 `calc_grad_inputs = inputs.requires_grad`；当输入 `x` 需梯度时，`kernel_input_backward` 也会经 `dy_dx` 将梯度反传给坐标 `x`（在 Stage 5 若未 detach 坐标需注意此路径）。
- **保存与加载**：训练 Checkpoint 通过 `encoding_xyz.state_dict()` 保存 `float32` 潜权重 `params` 与缓冲 `offsets_list`、`resolutions_list`；离线压缩通过 [get_encoding_params](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L384-L396) 获取拼接后的 `{-1, +1}` 二值表，映射 `(p + 1)/2 -> {0, 1}` 后由 [encoder](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py#L439-L468) 写入 `hash.b`；解码端用 [decoder](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py#L471-L496) 还原后 `sym * 2 - 1` 切回 4 张子表。
- **CUDA 算子依赖**：强依赖预编译的 `_gridencoder` 扩展；仅支持 CUDA `float32` / `half`，不支持 CPU，且 `n_features` 仅实例化 `{1, 2, 4, 8, 16, 32}`、`num_dim` 仅支持 `{1, 2, 3}`（`gridencoder.cu:L903-934`）。

---

## 4. 概率预测网络结构

### 4.1 原始 HAC++ Context MLP（`self.mlp_grid`）与 `Channel_CTX_fea`（`self.mlp_deform`）

- **`self.mlp_grid` 结构**（[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L369-L373)）：
  - 2 层 MLP（`Linear(96, 100) -> ReLU(True) -> Linear(100, 225)`，即 `encoding_xyz.output_dim -> 2*feat_dim -> (feat_dim+6+3*K)*2 + feat_dim + 3`）。
  - 注意对比：Smol-GS Table A6 规定 `MLP_h` 为 **3 层 Linear、Hidden Dim = 128**（`96 -> 128 -> 128 -> 8+2*n_f`），而 HAC++ `mlp_grid` 为 2 层、Hidden Dim = `2*feat_dim`。
- **`mlp_grid` 输出拆分顺序**（[L1146-L1147](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1146-L1147)、[gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L61-L62)）：
  `[mean(C), scale(C), prob(C), mean_scaling(6), scale_scaling(6), mean_offsets(3K), scale_offsets(3K), Q_feat_adj(1), Q_scaling_adj(1), Q_offsets_adj(1)]`。
- **正值约束与步长调制**：
  - **Std 正值处理**：网络输出层无激活，源码直接在前向/熵模型/CUDA 核中以 `torch.clamp(scale, min=1e-9)` 硬截断（[entropy_models.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/entropy_models.py#L43)、[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1274-L1286)、`arithmetic_kernel.cu:L22`）。隐患：负值输出在截断区梯度为 0。
  - **Quantization Step 基础值与自适应调制**：基础步长硬编码为 `Q_feat = 1`、`Q_scaling = 0.001`、`Q_offsets = 0.2`；通过 `Q = Q_base * (1 + torch.tanh(Q_adj))` 将每个属性对应的 1 个标量调整量映射至开区间 `(0, 2 * Q_base)`，再按通道广播（`.repeat(1, dim)`）。
- **HAC++ 专属结构（依赖 GMM、Intra-anchor Context 或 Offset/Mask）**：
  - `prob` 与 `self.mlp_deform`（[Channel_CTX_fea](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L116-L167) / [Channel_CTX_fea_tiny](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L169-L219)）：硬编码 `feat_dim=50` 分 5 组每组 10 维做通道自回归上下文，生成 2 分量混合高斯 `EG_mix_prob_2` 所需的 `mean_adj, scale_adj, prob_adj`（Intra-anchor Context）。
  - `mean_offsets`、`scale_offsets`、`Q_offsets_adj` 及其 `binary_grid_masks` 门控掩码：完全隶属于 Offset 表示。

### 4.2 Smol-GS `MLP_h` 输出维度 `8 + 2*n_f` 兼容性分析（问题 A）

若在保留 HAC 共享自适应标量步长调制机制的前提下，移除 Offset 与混合高斯 `prob`，对 Smol-GS 的 `abstract_feature [N, n_f]` 与 `scaling_controller [N, 3]` 预测高斯参数，输出维数恰好为：
$$\underbrace{n_f}_{\bm{\mu}_{\mathbf{f}}} + \underbrace{n_f}_{\bm{\sigma}_{\mathbf{f}}} + \underbrace{3}_{\bm{\mu}_{\mathbf{s}}} + \underbrace{3}_{\bm{\sigma}_{\mathbf{s}}} + \underbrace{1}_{\Delta_{f,\text{adj}}} + \underbrace{1}_{\Delta_{s,\text{adj}}} = 8 + 2n_f \xrightarrow{n_f=8} 24$$
该候选拆分不仅在 $n_f=8$ 时等于 `24`，且对任意 $n_f \in \{4, 6, 8, 16, 24\}$（Table A8）均代数严格匹配 Table A6 公式 `8 + 2*n_f`。相比之下，若为每个维度预测独立步长则需要 `3*n_f + 9 = 33` 维，与 Table A6 不符。鉴于 Sec. 3.4 正文出现了 "a per-dimension step size" 这一表述矛盾，该 24 维拆分目前标记为**强兼容待审查工程假设**，须在 Step 6.2 确认。

---

## 5. 量化器数学及梯度分析

核查 [utils/encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L55-L70)、[gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L67-L136) 与 [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1280-L1322)，原始 HAC++ 在训练与推理/编码阶段采用**截然不同的量化前向算子**：

| 阶段 | 代码位置 | 前向计算公式 | 是否均值中心化 | 步长粒度 | 对属性 $x$ 梯度 | 对步长 $Q$ 梯度 |
| --- | --- | --- | --- | --- | --- | --- |
| **训练期渲染路径** | [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L67-L69) | $\tilde{x} = x + u \cdot Q,\; u \sim \mathcal{U}(-0.5, 0.5)$ | 否 | 逐属性基础 $Q_{\text{base}}$ $\times$ 逐 Gaussian 标量 $(1+\tanh Q_{\text{adj}})$ | $\frac{\partial \tilde{x}}{\partial x} = 1$（重建损失可反传至 $x$） | $\frac{\partial \tilde{x}}{\partial Q} = u$（**重建损失反传至 $Q$，抑制 $Q$ 过大**） |
| **训练期熵率路径** | [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L94-L99) | $\tilde{x} = x + u \cdot Q,\; u \sim \mathcal{U}(-0.5, 0.5)$ | 否 | 同上 | $\frac{\partial \tilde{x}}{\partial x} = 1$（NLL 拉近 $x$ 至 $\mu$） | $\frac{\partial \mathrm{NLL}}{\partial Q}$ 通过 CDF 上下界 $\tilde{x} \pm 0.5 Q$ **及 $\tilde{x}$ 均反传至 $Q$，鼓励增大 $Q$ 降码率** |
| **推理期（未解码）** | [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L133-L135) | 先 clamp 至 `mean ± 15000*Q`，再 $\hat{x} = \mathrm{round}(x/Q)\cdot Q$（`.detach()`） | 否（`input_mean` 仅作钳位中心，量化格点仍以 0 为中心） | 同上 | 无（eval/no_grad） | 无 |
| **编码期** | [gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1281-L1321) | 同上 `STE_multistep.apply(x, Q, global_mean)` | 否 | 同上 | 无 | 无 |

**关于 `STE_multistep` 的重大审计发现（问题 C）**：
1. [STE_multistep.backward](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L69-L70) 返回 `(grad_output, None)`，**完全切断了 `Q` 从重建损失获得的梯度**。若在训练期用它替代加噪，Q 将失去重建项对步长的直接约束，存在率失真失衡风险；但 NLL 还依赖属性、均值与标准差，不能据此断言 Q 必然单调增大或 `Q_adj` 必然趋向正无穷。
2. `STE_multistep.forward` 接受 3 个参数 `(ctx, input, Q, input_mean=None)`（`L57`），但 `backward` 仅返回 2 个值（`L70`）。若在需要反传的训练图中以 3 参数形式调用 `STE_multistep`，PyTorch autograd 将直接抛出 `RuntimeError`！

---

## 6. NLL 与实际 CDF 分析

### 6.1 HAC++ `Entropy_gaussian` 与 Hash 码率审计

依据 [utils/entropy_models.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/entropy_models.py#L30-L50)：
- **分布含义**：`mean` 为高斯均值 $\mu$，`scale` 为**标准差 $\sigma$**（`Normal(mean, clamp(scale, min=1e-9))`，非方差）。
- **积分区间**：`lower = m1.cdf(x - 0.5*Q)`，`upper = m1.cdf(x + 0.5*Q)`，`likelihood = abs(upper - lower)`，表示宽度为 $Q$ 的互不重叠量化分箱概率。
- **Likelihood 下限与源码缺陷**：调用 [Low_bound](file:///home/lsh/Data/xwj/Geometry-GS/utils/entropy_models.py#L221-L236)，前向 `clamp(min=1e-6)`；但其 `backward` 第 232 行先将 `grad1[x < 1e-6] = 0`，随后与 `pass_through_if = (x >= 1e-6) | (g < 0)` 相乘——这使 `g < 0` 时的原本透传意图被 `grad1` 置零覆盖，且每步触发 `.cpu().numpy()` 同步阻塞，Smol-GS 复用时建议改用纯 GPU 向量化实现或确认是否需要透传负梯度。
- **对数底数与聚合方式**：使用 `bits = -torch.log2(likelihood)`（单位为 bit）。HAC++ 的 `bit_per_param` 对全部被评估属性按标量元素总数求均值，再叠加 `bit_hash_grid / denom`（见 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L183-L186)）。
- **Hash Grid 自身码率与辅助参数**：`train.py:L184` 调用 [get_binary_vxl_size](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L16-L33) 计算全部 $M$ 个二值参数的伯努利熵估计 $M H(P_g) + 32$ bits，经 `STE_binary` 提供使分布偏离均衡的率梯度。Smol-GS 的 `Others` 体积小于裸二值表仅是压缩的间接线索，不能证明其训练目标含 Hash 稀疏率正则；Step 6.2 将该损失设为显式可选且默认关闭。

### 6.2 论文 Eq. (7) 与真实算术编码 CDF 差异（问题 B）

- **区间矛盾**：Smol-GS v3 Eq. (7) 写为 $\int_{\hat{\mathbf{f}}-\Delta_f}^{\hat{\mathbf{f}}+\Delta_f} \mathcal{N}(\mathbf{f}'; \bm{\mu}_{\mathbf{f}}, \bm{\Sigma}_{\mathbf{f}})\,\mathrm{d}\mathbf{f}'$，区间总宽 $2\Delta_f$。若在间距为 $\Delta_f$ 的均匀量化格点 $\hat{f}_k = k\Delta_f$ 上使用 $[k\Delta_f - \Delta_f, k\Delta_f + \Delta_f]$，所有分箱概率之和为 $\sum_{k\in\mathbb{Z}} \mathbb{P}(\hat{f}_k) = 2$ 而非 `1`，违背离散概率公理，无法构造合法算术编码 CDF。
- **真实算术编码器实证**：CUDA 算术编码核 `calculate_cdf_kernel`（`arithmetic_kernel.cu:L24-26`）按 `sample_value = (min_value + i - 0.5) * Q[idx]` 计算节点 CDF，对应符号 $k$ 的区间为 $[(k-0.5)Q, (k+0.5)Q]$，与 HAC++ `Entropy_gaussian` 的区间一致。无限格点上的理论概率和为 1；旧实现的有限符号范围、尾部合并及 16-bit 整数频率需另行检查，不能说实际有限 CDF 已严格归一化。
- **聚合与底数尺度差异**：论文写为 $\frac{1}{N}\sum_{i=1}^N \mathrm{NLL}(\mathbf{f}_i)$（即若 $\mathrm{NLL}$ 为多维对角高斯联合负对数似然，相当于沿特征维求和再按 splat 数 $N$ 平均），而 HAC++ 按元素平均。以 `n_f=8, n_s=3` 计，仅聚合口径即相差约 `11` 倍（若再用 $\ln$ 代替 $\log_2$ 再差 $\ln 2 \approx 0.6931$ 倍），直接决定 $\lambda_q = 5\times 10^{-4}$ 的物理约束力度。此项必须在 Step 6.2 中明确标定与验证。

---

## 7. Arithmetic Codec 数据流

依据 [utils/encodings_cuda.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py#L319-L496) 与 `submodules/arithmetic.zip`（`arithmetic.cpp`, `arithmetic_kernel.cu`），单高斯连续属性算术编解码链路如下：

```text
编码端 (encoder_gaussian_chunk -> encoder_gaussian -> arithmetic_encode_cu):
  dequant_x = STE_multistep(x, Q)  [或直接 round(x / Q)]
    --> x_int_round = torch.round(x / Q)  (float32, shape [L])
    --> min_value = x_int_round.min(), max_value = x_int_round.max()  (chunk 内标量)
    --> sym_i = clamp(x_int_round - min_value, 0, 32767).to(int16)     (区间 [0, Lp-2], Lp = max-min+2)
    --> lower = arithmetic.calculate_cdf(mean, scale, Q, min_value, max_value)  ([L, Lp], Phi(((min+i-0.5)Q-mu)/max(sigma,1e-9)))
    --> arithmetic_encode(sym_i, lower, chunk_size_cuda=10000, N=L, Lp)
          [CUDA 16-bit 精度 range coder: new_max = 65536 - (Lp - 1), 每符号最小频率 >= 1/65536]
    --> 写盘 .b 文件: [min_value(f32,4B) | max_value(f32,4B) | len_cnt_bytes(i32,4B) | cnt_torch(i32[]) | byte_stream(u8[])]

解码端 (decoder_gaussian_chunk -> decoder_gaussian -> arithmetic_decode_cu):
  读 .b 文件头获取 min_value, max_value, cnt_torch, byte_stream_torch
    --> lower = arithmetic.calculate_cdf(mean, scale, Q, min_value, max_value)
    --> sym_out = arithmetic.arithmetic_decode(lower, byte_stream_torch, cnt_torch, 10000, L, Lp)
          [CUDA binsearch 使用完全一致的 new_max 与 __float2int_rn]
    --> x_decoded = (sym_out.float() + min_value) * Q
```

**核心工程核查结论与硬约束**：
1. **符号范围与整数溢出风险**：符号以 `int16` 表示且硬钳位至 `[0, 32767]`（`encodings_cuda.py:L361`）；若 `max_value - min_value > 32767` 会静默钳位导致**有损解码错误**；若 `Lp - 1 >= 65536` 会使 `new_max_value <= 0` 触发算术编码崩溃。
2. **CDF 精度、尾部与最小概率保护**：`precision = 16`（`c_count = 65536`）。`c_low = __float2int_rn(cdf[sym] * new_max_value) + sym`，`c_high = (sym == max_symbol) ? 65536 : __float2int_rn(cdf[sym+1] * new_max_value) + sym + 1`（`arithmetic_kernel.cu:L179-180`），确保任意符号概率宽至少 `1`，不会卡死 range coder；左尾 $(-\infty, (\text{min}-0.5)Q]$ 并未显式合并进 `sym=0`，右尾归入 `max_symbol`。
3. **Chunk Size 与输出缓冲区上限**：外层 [gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L41) 按 `MAX_batch_size = 3000` 个点分片，内部 `encoder_gaussian_chunk` 按 `chunk_size = 100_000` 标量再切分，CUDA 内部 `chunk_size_cuda = 10000`。归档 `arithmetic_kernel.cu:L196` 分配每个 CUDA chunk 的输出缓存为 `chunk_size * 4` 字节，写入处缺少容量检查；正常合法 16-bit CDF 下是否触及该上限尚未证实，不能视为已复现越界。复用前需证明包含终止字节的容量上界或采用受检内核。此外稠密 CDF 占用 `4 * L * (span+2)` 字节，必须按符号跨度控制内存，不能仅固定点数。
4. **编解码端浮点一致性**：CUDA FP32、相同 Morton 顺序与相同 Hash/MLP 推理 batch 是必要工程约束，不足以证明跨设备/软件版本的 CDF 位级一致。必须恢复实际打包的 Hash/MLP 权重与边界，统一 TF32/autocast 配置、量化规则及 CDF 版本，并在独立新进程验证整数符号完全一致。满足确定性契约后，无须逐点存储 Q 或 mean/scale；不能依赖训练实例的缓存。具体包元数据和验收条件见 Step 6.2。
5. **原始 HAC++ `conduct_decoding` 致命独立解码 Bug（[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1421-L1545)）**：L1422–1426 已从 `hash.b` 解码出 `hash_embeddings`，但 L1429–1503 循环调用 `self.calc_interp_feat` 解码属性之前**并未把 `hash_embeddings` 写回 `self.encoding_xyz` 参数**，直到 L1535–1544 才覆写！如果在一个新实例（随机初始化权重）中执行 `conduct_decoding`，属性解码将读到未解码的随机 Hash 表导致彻底失败。**Smol-GS 必须先恢复二值 Hash 表权重，再解码 `abstract_feature` 与 `scaling_controller`。**
6. **Binary 算术编码**（[encodings_cuda.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py#L439-L496)）：用于 `hash.b`，仅保存 `prob_1 (float32, 4B) | len_cnt_bytes (int32, 4B) | cnt | payload`。

---

## 8. 可直接复用的模块

| 模块 / 符号 | 源码位置 | 复用方式及理由 |
| --- | --- | --- |
| CUDA 扩展 `_gridencoder` 与 `GridEncoder`、`STE_binary` | [utils/encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L35-L312)、`submodules/gridencoder.zip` | 直接复用 `GridEncoder`（设 `n_features=4`）与 `STE_binary` 构建 Smol-GS 96 维二值空间哈希特征提取器，无需重编 CUDA 算子。 |
| `mix_3D2D_encoding` 结构设计 | [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L48-L114) | 逻辑简洁通用，可直接以独立模块形式复用至 Smol-GS 上下文编码器中。 |
| CUDA 扩展 `arithmetic` 与单高斯/二值算术编解码函数 | [utils/encodings_cuda.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py#L319-L496)、`submodules/arithmetic.zip` | 直接复用 `encoder_gaussian_chunk` / `decoder_gaussian_chunk` 与 `encoder` / `decoder`（含 `calculate_cdf`、`arithmetic_encode`、`arithmetic_decode`），但外层需加跨度保护与单容器打包。 |
| `get_binary_vxl_size` | [utils/encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L16-L33) | 若 Step 6.2 决定将二值 Hash 表熵率纳入训练损失，可直接复用该函数。 |
| Step 4 几何与八叉树编解码器 | [utils/smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py)、[utils/smol_dedup.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_dedup.py)、[utils/smol_octree_codec.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_octree_codec.py) | 完整复用，用于在 30k 边界去重、输出规范 Morton 序坐标与 `SMOLGEO1` 比特流。 |
| Step 5 五阶段调度器与钩子契约 | [utils/smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L151-L873) | 直接子类化 `SmolCompressionHooks` 接入 Stage 4（20k–30k）与 Stage 5（30k–35k）。 |

---

## 9. 需要修改 / 适配的模块

| 目标位置 / 耦合点 | 需要进行的修改或适配设计 | 修改理由 |
| --- | --- | --- |
| **新增 Smol-GS 压缩上下文模块**（不改动 `scene/gaussian_model.py`） | 新建独立 `MLP_h`（3 层 Linear `96 -> 128 -> 128 -> 24`，`ReLU/None`，对齐 Table A6）及 `mix_3D2D_encoding`（固定匹配 `n_features=4, log2=13, log2_2D=15`）。 | 避免把 Anchor-Offset 结构带入 Smol-GS，同时不破坏原始 HAC++ 可运行基线。 |
| **属性耦合映射（`Anchor -> Abstract`）** | 1. `_anchor_feat [N, 50]` $\to$ `SmolGaussianModel._feature [N, 8]`；<br>2. `_scaling [N, 6]` $\to$ `SmolGaussianModel._scaling_controller`（`[N, 3]`，需在 Step 6.2 明确在 log-space 还是 linear-space 量化及相应 `Q_scaling`、负值防护与解码后还原接口）；<br>3. `get_anchor` $\to$ 连续 `self._xyz`（Stage 4）与 Step 4 量化/去重后规范 Morton 序坐标（Stage 5 与最终打包）。 | 完整适配独立 Abstract Gaussian 3 个核心属性。 |
| **Entropy Loss 封装（修复 `Low_bound`）** | 复用单高斯 CDF 区间逻辑 `±0.5*Q`，但替换 `Low_bound.backward` 中失效的透传逻辑及 `.cpu().numpy()` 同步调用，且严格明确 `log2` vs `ln` 与聚合维度（`mean` vs 论文 `sum_dim / N`）。 | 消除训练期 CPU-GPU 同步开销与梯度缺陷，确保 Eq. (8) 与 $\lambda_q$ 量纲自洽。 |
| **`SmolGaussianModel` 与 `smol_renderer.py`** | 扩展优化器组、LR 调度器、Checkpoint（支持 `Hash` 与 `MLP_h` 状态持久化），在渲染前向支持 Stage 4/5 量化代理（训练加噪、评估硬舍入 / 已解码旁路）及 NLL 速率损失钩子。 | 使 Stage 4（20k–30k）与 Stage 5（30k–35k）接入正规训练闭环。 |
| **Hash 坐标归一化与独立打包解码器** | 将 Hash 归一化绑定至明确的 `hash_bound_min/max`（或冻结 AABB），编码按 Step 4 规范 Morton 序排列全部属性并打为单包，解码端**严格先解码写回二值 Hash 表再解码属性**。 | 修复 HAC++ `conduct_decoding` 致命顺序 Bug，实现脱离训练 Checkpoint 的独立冷启动解码与渲染。 |
| **`train.py` 与 `arguments/__init__.py`** | 补充 Smol-GS 命令行训练入口（`--representation smol`）及压缩超参（`lambda_q`、`Q_feat`、`Q_scaling`、`MLP_h/Hash` 学习率），保留 HAC++ 默认分支零回归。 | 补齐从 0k–20k（含生成 20k Checkpoint）到 20k–35k 完整训练链。 |

---

## 10. 必须移除的模块（Smol-GS 中严禁引入）

1. **Offset 属性压缩**：`_offset` 参数、Offset 量化与编码（`mean_offsets`, `scale_offsets`, `Q_offsets_adj`, `offsets_*.b`）。
2. **Offset Mask 二值编码**：`_mask` 参数、`get_mask_anchor` 过滤、`binary_grid_masks` 门控与 `masks.b`。
3. **Anchor Feature Bank**：`mlp_feature_bank`（`gaussian_model.py:L338-344`）。
4. **Intra-anchor Channel Context**：`Channel_CTX_fea`、`Channel_CTX_fea_tiny`（`self.mlp_deform`，`L116-219`）。
5. **2 分量混合高斯模型**：`Entropy_gaussian_mix_prob_2`（`EG_mix_prob_2`）、`prob` 输出头与 `encoder_gaussian_mixed_chunk`。
6. **GPCC 几何编码与 HAC++ `scaling_reg`**：`utils/gpcc_utils.py` 调用与 `train.py:L180` 的 `0.01 * scaling.prod(dim=1).mean()`。

---

## 11. 论文歧义及工程风险汇总

| 编号 | 类别 | 具体问题与冲突描述 | 影响范围 | Step 6.2 决策需求 |
| --- | --- | --- | --- | --- |
| **问题 A** | 论文歧义 | Table A6 规定 `MLP_h` 输出 `8 + 2*n_f = 24` 维（$n_f=8$），可与 `[mean_f(8), scale_f(8), mean_s(3), scale_s(3), Q_f_adj(1), Q_s_adj(1)]` 兼容；但 Sec. 3.4 正文称“per-dimension step size”（字面需 33 维）。 | `MLP_h` 结构与步长调制逻辑 | 确认采用 24 维共享标量步长拆分方案（并标记为工程选择）还是其他方案。 |
| **问题 B** | 论文歧义 | Eq. (7) 积分区间写作 `±Δ`，相邻格点重叠使概率和不为 1；而 HAC++ `Entropy_gaussian` 与 `arithmetic.calculate_cdf` 均使用 `±Δ/2`。此外 Eq. (7) 的 $\log$ 底数（$\log_2$ vs $\ln$）与聚合粒度（逐 splat 求和均摊 vs 逐元素平均）未明写，二者相差 $11\times$ 左右，直接耦合 $\lambda_q=5\times 10^{-4}$。 | NLL 损失定义、算术编码一致性与实际压缩率 | 确定采用 `±Δ/2` 合法离散区间，并明确选定 `log2` 与聚合尺度（须在 Step 6.2 审查）。 |
| **问题 C** | 论文歧义 + 源码缺陷 | 论文仅写硬量化 $\Delta \cdot \mathrm{round}(x/\Delta)$，未公开反传方式、噪声替代、$\Delta$ 参数化与 $\sigma$ 正值处理。HAC++ 实际用 `U(-0.5,0.5)*Q` 训练加噪（同时反传 `Q`）、`Q_base*(1+tanh(Q_adj))` 与 `clamp(scale, min=1e-9)`；`STE_multistep` 存在对 `Q` 零梯度与 3 参/2 返回值异常。 | 量化训练稳定性、率失真权衡及梯度的数学自洽性 | 确认训练加噪+推理硬量化、基础步长初值、`scale` 正值激活（`softplus/exp` vs `clamp`）与 `Q` 下限防除零，及是否纳入 Hash 二值码率损失。 |
| **问题 D** | 论文歧义 | Stage 5（30k–35k）体素去重并量化坐标后，论文未公开是否完全冻结 `_xyz` 仅微调属性/网络/Hash，还是用坐标 STE 继续微调；若不冻结，Hash 输入梯度与体素冲突可能改变点数和 Morton 顺序。 | 30k–35k 训练稳定性与码流对齐 | Step 6.2 已根据本次设计审查确定：单次去重、规范 Morton 排序后冻结 `_xyz`，不启用坐标 STE。 |
| **风险 E** | 工程风险（LR 起跑点） | Table A5 规定 `Hash` 与 `MLP_h` 的 $I = 30{,}000$ 且 $\eta_0 = 0.005 \to \eta_{\mathrm{end}} = 10^{-5}$。由于两者在 `step = 20000` 才启动，若直接用全局 `step=20000` 代入 Eq. (9)，`lr` 起步即衰减为 $7.94 \times 10^{-5}$（衰减 `63` 倍），远低于 HAC++ 通过 `step_sub` 实现的从头衰减机制。 | `Hash` 与 `MLP_h` 收敛与码率预测能力 | 在 Step 6.2 明确使用全局步还是 `step_sub=20000`（或局部重置调度）。 |
| **风险 F** | 工程风险（`scaling_controller` 量化域） | Smol-GS 当前 `_scaling_controller` 存 log-space、`get_scaling_controller = exp(...)` 为正线性空间。在线性空间直接用 `Q_scaling=0.001` 加噪/量化可能产生 $\le 0$ 破坏 `scales >= 0` 且大场景动态范围可能超过 `±15000*Q` 与 `int16` 跨度 `32767`；而在 log-space 量化则需要重新定义 `Q_scaling` 尺度。 | `_scaling_controller` 渲染安全与算术编码无溢出 | 在 Step 6.2 确定量化域（log-space vs linear-space）与跨度检查方案。 |
| **风险 G** | 工程风险（编解码稳健性 & 前置缺失） | 1. 当前工作区**无 20k Checkpoint**；<br>2. HAC++ `conduct_decoding` 在写回 Hash 前解属性；<br>3. `32767` 符号跨度会静默截断，稠密 CDF 内存与输出缓存缺少保护（未证明正常输入缓存越界）；<br>4. 分块、权重表示与运行配置必须匹配并通过冷启动验证。 | 真实训练衔接、独立冷启动解码可靠性 | Step 6.2 已确定保护和验收契约；后续实现修复，再生成并验收真实 20k Checkpoint。 |

---

## 12. 对应源码位置索引

| 模块 / 主题 | 源码文件 | 关键符号与精确行号 |
| --- | --- | --- |
| Hash Grid 与二值量化 | [utils/encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py) | `get_binary_vxl_size`（[L16-L33](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L16-L33)）、`STE_binary`（[L35-L52](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L35-L52)）、`STE_multistep`（[L55-L70](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L55-L70)）、`_grid_encode`（[L92-L223](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L92-L223)）、`GridEncoder`（[L224-L312](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L224-L312)） |
| Hash Grid CUDA 核 | `submodules/gridencoder.zip` (`gridencoder/src/gridencoder.cu`) | `fast_hash`（L45-L58）、`get_grid_index`（L61-L88）、`kernel_grid`（L100-L430）、`kernel_grid_backward`（L665-L853） |
| 熵模型与下限保护 | [utils/entropy_models.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/entropy_models.py) | `Entropy_gaussian`（[L30-L50](file:///home/lsh/Data/xwj/Geometry-GS/utils/entropy_models.py#L30-L50)）、`Entropy_gaussian_mix_prob_2`（[L52-L86](file:///home/lsh/Data/xwj/Geometry-GS/utils/entropy_models.py#L52-L86)）、`Low_bound`（[L221-L236](file:///home/lsh/Data/xwj/Geometry-GS/utils/entropy_models.py#L221-L236)） |
| 算术编解码 Python 接口 | [utils/encodings_cuda.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py) | `encoder_gaussian_chunk` / `encoder_gaussian`（[L319-L380](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py#L319-L380)）、`decoder_gaussian_chunk` / `decoder_gaussian`（[L382-L436](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py#L382-L436)）、`encoder` / `decoder`（[L439-L496](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py#L439-L496)） |
| 算术编解码 CUDA 核 | `submodules/arithmetic.zip` (`arithmetic/arithmetic_kernel.cu`) | `gaussian_cdf` / `calculate_cdf_kernel`（L7-L53）、`encode_arithmetic_kernel` / `arithmetic_encode_cu`（L149-L287）、`binsearch` / `decode_arithmetic_kernel` / `arithmetic_decode_cu`（L320-L450+） |
| HAC++ 主模型与编解码调度 | [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py) | `mix_3D2D_encoding`（[L48-L114](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L48-L114)）、`Channel_CTX_fea*`（[L116-L219](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L116-L219)）、`mlp_grid`（[L369-L373](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L369-L373)）、`get_encoding_params`（[L384-L396](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L384-L396)）、`update_anchor_bound` / `calc_interp_feat`（[L514-L531](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L514-L531)）、`estimate_final_bits`（[L1130-L1193](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1130-L1193)）、`conduct_encoding`（[L1196-L1374](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1196-L1374)）、`conduct_decoding`（[L1377-L1560](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1377-L1560)） |
| HAC++ 渲染期量化与熵估计 | [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py) | `generate_neural_gaussians` 训练/评估分支（[L46-L140](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L46-L140)） |
| HAC++ 训练入口与 Hash Loss | [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py) | `lmbda` / `bit_hash_grid` 损失（[L183-L186](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L183-L186)）、`training_report` 编解码（[L274-L287](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L274-L287)）、CLI 参数 `--log2 --log2_2D --n_features --lmbda`（[L582-L585](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L582-L585)） |
| Smol-GS 现有模型与调度契约 | [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py)、[utils/smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py) | `SmolGaussianModel` 参数化（[L171-L181](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L171-L181), [L353-L368](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L353-L368), [L442-L460](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L442-L460)）、`SmolCompressionHooks`（[L151-L198](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L151-L198)） |
