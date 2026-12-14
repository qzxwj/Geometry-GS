# Step 6.2：Smol-GS 属性压缩架构设计

> **设计约束声明**：本阶段仅输出架构设计与工程契约文档，**严禁修改任何业务源码**（`scene/`、`gaussian_renderer/`、`train.py`、`arguments/`、`utils/`、`tests/`、`submodules/` 保持只读）。文中所有设计严格区分**论文明确规定（Smol-GS v3 `arXiv:2512.00850v3`）**、**前序阶段源码约定（Step 2–5）**、**待人工审查的工程选择**与**工程安全护栏**。本设计承接 [Step 6.1 审计报告](file:///home/lsh/Data/xwj/Geometry-GS/docs/step6_1_compression_audit.md)，并在真实补齐的 20k Checkpoint（[stage_ckpt_step20000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth)，`N = 563,413`，`PSNR = 26.8358`）基础上完成了全部数值与边界校核。

---

## 1. 完整数学定义

设当前模型活跃 Abstract Gaussian 数量为 $N \ge 1$，Abstract Feature 维度为 $C$（论文 Sec. 3.3 与 App. A.4 规定默认 $C = n_f = 8$），八叉树递归深度为 $R$（默认 $R = 16$）。

### 1.1 统一数据表示与 Tensor 契约

| Tensor 标识符 | Shape | Dtype | 数学含义与数据域 | 所属阶段与生成时机 |
| --- | --- | --- | --- | --- |
| `raw_xyz` | `[N, 3]` | `float32` | 优化器直接维护的连续 3D 坐标 $\mathbf{x} \in \mathbb{R}^3$ | Stage 1–4 持续优化；30k 提交时替换并冻结 |
| `effective_xyz` | `[N, 3]` | `float32` | 实际参与属性解码、Hash 查询与渲染的坐标 $\mathbf{x}_{\text{eff}}$ | Stage 4 等同 `raw_xyz`；Stage 5 与解码部署态为体素量化去重并按 Morton 排序后的体素中心 $\hat{\mathbf{x}}$ |
| `raw_feature` | `[N, C]` | `float32` | 优化器直接维护的连续抽象特征 $\mathbf{f} \in \mathbb{R}^C$（默认 $C=8$） | Stage 1–5 持续优化；**解码部署态严禁访问** |
| `raw_scaling_controller` | `[N, 3]` | `float32` | 优化器直接维护的 **log-space** 尺度控制器 $\ell = \ln \mathbf{s} \in \mathbb{R}^3$（经护栏约束在 `[-12.0, 5.0]`） | Stage 1–5 持续优化；**解码部署态严禁访问** |
| `hash_feature` | `[N, 96]` | `float32` | 混合 2D/3D 二值哈希网格插值拼接空间上下文 $\mathrm{Hash}(\mathbf{x}_{\text{eff}})$ | Stage 4–5 前向与编解码端实时生成 |
| `quantized_feature` | `[N, C]` | `float32` | 特征量化代理 $\tilde{\mathbf{f}}$（训练加噪）或重建值 $\hat{\mathbf{f}}$（评估/编解码） | Stage 4–5 前向及解码后直接供 `SmolAttributeDecoder` |
| `quantized_scaling_controller` | `[N, 3]` | `float32` | log-space 尺度控制器代理 $\tilde{\ell}$ 或重建值 $\hat{\ell}$；经 `torch.exp()` 仅激活一次得 $\mathbf{s}_{\text{ctrl}} > 0$ | Stage 4–5 前向及解码后单次 `exp()` 供预筛与 `MLP_s` 调制 |
| `integer_feature_symbols` | `[N, C]` | `int32`（块编码校验转 `int16`） | 零点对齐整数网格索引 $\mathbf{k}_f = \mathrm{round}(\mathbf{f} / \Delta_f)$ | 硬量化推理、算术编码写入及算术解码输出 |
| `integer_scaling_symbols` | `[N, 3]` | `int32`（块编码校验转 `int16`） | 零点对齐整数网格索引 $\mathbf{k}_s = \mathrm{round}(\ell / \Delta_{\log s})$ | 硬量化推理、算术编码写入及算术解码输出 |

### 1.2 `raw` 与 `effective` 参数的严格区分

1. **`raw_*` 参数**：即 `SmolGaussianModel` 中的 `_xyz`、`_feature`、`_scaling_controller` 参数本体，是 `Adam` 优化器在连续域更新的目标；解码端部署渲染模型**绝不持有未量化的 `raw_feature` 或 `raw_scaling_controller`**。
2. **`effective_*` 参数**：在给定阶段实际送入 `SmolAttributeDecoder` 与 `GaussianRasterizer` 的有效表示：
   - **Stage 1–3（0–20k）**：`effective_xyz = raw_xyz`，`effective_feature = raw_feature`，`effective_s_ctrl = exp(raw_scaling_controller)`。
   - **Stage 4（20k–30k）**：`effective_xyz = raw_xyz`（查询 Hash 时做 `.detach()`），`effective_feature = quantized_feature`，`effective_s_ctrl = exp(quantized_scaling_controller)`。
   - **Stage 5（30k–35k）**：`effective_xyz = frozen_voxel_centers`（在 30k 边界一次性将 `_xyz` 原位替换为规范 Morton 序体素中心并冻结），`effective_feature = quantized_feature`，`effective_s_ctrl = exp(quantized_scaling_controller)`。
   - **独立解码部署态**：全部参数由码流重建，`effective_xyz = decoded_voxel_centers`，`effective_feature = decoded_feature`，`effective_s_ctrl = exp(decoded_log_scaling_controller)`。

### 1.3 Scaling Controller 编码域裁决（工程选择）

**裁决**：对 log-space 参数 $\ell = \text{\_scaling\_controller} = \ln \mathbf{s}$ 直接进行加噪、量化、高斯概率建模与算术编解码；解码重建 $\hat{\ell} = \mathbf{k}_s \cdot \Delta_{\log s}$ 后，**仅执行一次 `s_ctrl = torch.exp(hat_ell)`**，随后按 Eq. (3) 计算最终渲染尺度 $\mathbf{s}^* = \mathbf{s}_{\text{ctrl}} \odot \mathrm{sigmoid}(\mathrm{MLP}_s(\mathbf{f}^*))$。**严禁在线性正空间对 $\mathbf{s}$ 再量化，也严禁对 $\exp(\hat{\ell})$ 重复取 `exp`。**

- **依据与真实 20k 验证**：论文 Sec. 3.3 定义 $\mathbf{s} \in \mathbb{R}^3$ 为正值尺度边界但未规定存储域；Step 2–5 已将 `_scaling_controller` 统一定义为 log-space 存储（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L177-L180)），且 Stage 1–3 真实训练加入了 `project_log_scaling_controller(-12.0, 5.0)` 护栏。实测 20k 检查点 [stage_ckpt_step20000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth) 显示 $\ell \in [-12.0, +5.0]$（`mean = -2.6811, std = 2.4998`），跨度紧凑为 `17.0`；而线性尺度 $\exp(\ell)$ 跨度高达 `[6.14e-6, 148.41]`，直接采用 HAC++ 线性基步长 `0.001` 会造成高达 `148,410` 的符号跨度溢出并在加噪时产生致命负尺度。在 log-space 量化天然保证 $\exp(\tilde{\ell}) > 0$ 且具备乘性相对误差均匀性（见第 5 节）。

---

## 2. Hash Encoder 配置

严格遵循 Smol-GS v3 Appendix A.4 与 Appendix A.1（基于 HAC [3] 的 [GridEncoder](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L224-L312) 与 [mix_3D2D_encoding](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L48-L114)）。

### 2.1 结构参数、2D 平面顺序与精确表容量

- **3D Hash Grid（`encoding_xyz`, `num_dim=3`）**：`log2_hashmap_size = 13`（`max_params = 8,192`），`feature_per_level = 4`，`resolutions = [18, 24, 33, 44, 59, 80, 108, 148, 201, 275, 376, 514]`（12 层），输出 `12 * 4 = 48` 维。
- **2D Hash Grid（3 个平面 `encoding_xy`, `encoding_xz`, `encoding_yz`, `num_dim=2`）**：`log2_hashmap_size_2D = 15`（`max_params = 32,768`），`feature_per_level = 4`，`resolutions_2D = [130, 258, 514, 1026]`（4 层），单平面输出 `4 * 4 = 16` 维，三平面共 `48` 维。
- **平面提取与拼接顺序**：对归一化坐标 $\mathbf{u} = [u_x, u_y, u_z] \in [0, 1]^3$ 拆为 $(u_x, u_y)$、$(u_x, u_z)$、$(u_y, u_z)$，严格按 **`[out_xyz (48), out_xy (16), out_xz (16), out_yz (16)]`** 拼接得 **`hash_feature [N, 96]`**。

按 `GridEncoder.__init__`（`utils/encodings.py:L254-260`）每层 `ceil(min(2**log2_hashmap_size, res**num_dim) / 8) * 8` 核算精确实际容量如下（**不可直接用层数乘以 `2**log2_hashmap_size` 估算**）：

| 子表 | 层级明细（实际 8 对齐条目数） | 条目总计 | 标量参数（$\times 4$） | 未压缩 1-bit / FP32 体积 |
| --- | --- | --- | --- | --- |
| `encoding_xyz` | Level 0 (`res=18`): `5,832`；Level 1–11: $11 \times 8,192$ | `95,944` | `383,776` | `47,972 B` / `1.464 MB` |
| `encoding_xy` | Level 0 (`res=130`): `16,904`；Level 1–3: $3 \times 32,768$ | `115,208` | `460,832` | `57,604 B` / `1.758 MB` |
| `encoding_xz` | 同 `encoding_xy` | `115,208` | `460,832` | `57,604 B` / `1.758 MB` |
| `encoding_yz` | 同 `encoding_xy` | `115,208` | `460,832` | `57,604 B` / `1.758 MB` |
| **合计** | 12 + 3×4 层 | **`441,568`** | **`1,766,272`** | **`220,784 B` (`0.210556 MB`) / `6.7378 MB`** |

### 2.2 坐标归一化、边界处理与 Stage 4 梯度裁决

1. **独立持久化 `hash_bound_min` / `hash_bound_max`（工程选择）**：不与会随 Step 4/5 冻结规则关联的 geometry AABB 混用单字段。在 `global_step == 20000` 首次激活 Stage 4 时，读取当前全部点坐标（或当前有效 AABB），**先沿用 Step 4 `degenerate_eps = 1e-12` 保底各轴最小跨度防共面轴除零 `NaN`**，再按各轴跨度向两端各外扩 `10%`（即 `min - 0.1 * span`, `max + 0.1 * span`），冻结并持久化为 `hash_bound_min [1, 3]`、`hash_bound_max [1, 3]`。
2. **Stage 4 查询使用 `xyz.detach()` 裁决（工程选择）**：
   $$\mathbf{u} = \mathrm{clamp}\!\left(\frac{\mathbf{x}_{\text{eff}}.\mathrm{detach}() - \mathbf{b}_{\min}}{\mathbf{b}_{\max} - \mathbf{b}_{\min}},\; 0.0,\; 1.0\right)$$
   `_xyz` 仅通过渲染光度损失与视角特征路径获得梯度，不经高频二值哈希表反传 NLL 梯度。依据：`gridencoder.cu:L586-652` 的 `dy_dx` 计算未引入前向有效权重归一化 `wn_re` 会在零填充边界引发幅值错误，且当 `inputs.requires_grad=True` 时 CUDA 核会额外分配 `[N, 240]`（每百万 splat 约 `960 MB`）缓冲；同时原始 HAC++ 坐标冻结亦未依赖该反传路径。
3. **越界与边界处理**：在进入 `clamp(..., 0, 1)` 前统计越界坐标个数并记入日志（因已外扩 10%，仅极少数在 Stage 4 被推离包围盒的点会落到 `0` 或 `1` 边界并沿用零填充外插边界插值）。30k 阶段切换后，用冻结体素中心查询**同一组 `hash_bound_min/max`**，不重算新边界以防已学 Hash 表错位。

### 2.3 Binary 权重前向、STE 与序列化恢复

- **前向值域与 STE**：复用 [STE_binary](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L35-L52)。训练潜权重为 `float32`（初始化 $\mathcal{U}(-10^{-4}, 10^{-4})$），前向先 `clamp(-1, 1)` 再二值化为 **`{-1.0, +1.0}`**（`>= 0 -> +1.0, < 0 -> -1.0`）；反向采用 HardTanh 截断 STE，仅对 `|input| <= 1` 透传梯度，范围外置 `0`。
- **序列化与恢复**：训练 Checkpoint 保留 `float32` 潜权重；最终导出按固定顺序 `[encoding_xyz.params, encoding_xy.params, encoding_xz.params, encoding_yz.params]` 执行 `STE_binary`，映射 `(p + 1) / 2 -> {0, 1}`，默认调用 Bernoulli 算术编码写入 `hash.smolhash`（当熵编码加头反而大于裸比特长度 `220,784 B` 时容器允许切换为 `raw_bitpack` 模式并记录标志位）。解码时读取比特恢复 `{-1.0, +1.0}`，按精确长度 `[383776, 460832, 460832, 460832]` 切回 4 张子表并立即覆写加载，**确保在属性解码之前 Hash 表已就绪**。

---

## 3. `MLP_h` 结构与输出拆分

### 3.1 网络结构（严格对齐 Smol-GS v3 App. A.4 Table A6）

- **结构定义**：`Linear(96, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 8 + 2*C)`，输出层无统一激活。
- **默认 `C = 8` 参数量**：`96*128 + 128 + 128*128 + 128 + 128*24 + 24 = 12,416 + 16,512 + 3,096 = 32,024` 标量（FP32 约 `0.122 MB`）。

### 3.2 输出拆分方案对比与选定

| 候选方案 | 输出构成与维度 | 是否满足 Table A6 `8 + 2*C` | 评价与结论 |
| --- | --- | --- | --- |
| **方案 1（选定）**：双属性各共享逐 Gaussian 标量步长 | `mu_f(C) + raw_sigma_f(C) + mu_log_s(3) + raw_sigma_log_s(3) + raw_Q_f(1) + raw_Q_log_s(1)` | **严格满足**（任意 $C$ 均等于 $8 + 2C$；$C=8$ 时 `24`） | 沿用 HAC 经验证的逐点共享自适应步长范式，数学自洽且无需改动 Table A6。 |
| **方案 2**：完全固定全局步长，不用网络输出 `Q_adj` | `mu_f(C) + raw_sigma_f(C) + mu_log_s(3) + raw_sigma_log_s(3)` = `6 + 2C`（$C=8$ 为 `22`） | **不满足**（少 2 维，无法解释 `8` 中的多出 2 维） | 淘汰。 |
| **方案 3**：按 Sec. 3.4 正文字面做逐维独立步长 | `mu_f(C) + raw_sigma_f(C) + Q_f(C) + mu_s(3) + raw_sigma_s(3) + Q_s(3)` = `9 + 3C`（$C=8$ 为 `33`） | **违背 Table A6**（`33 != 24`） | **禁止擅自修改输出为 33 维**，淘汰。 |

选定方案 1 的 Python 左闭右开切片规则如下（默认 `C = 8`）：

| 切片索引（通用 / $C=8$） | 变量名 | Shape | 语义说明与后续处理 |
| --- | --- | --- | --- |
| `0 : C` (`0:8`) | `feature_mean` ($\bm{\mu}_f$) | `[N, C]` | 无约束线性均值 |
| `C : 2*C` (`8:16`) | `feature_std_raw` | `[N, C]` | 经 `softplus + sigma_min` 映射为标准差 $\bm{\sigma}_f$ |
| `2*C : 2*C+3` (`16:19`) | `scaling_mean` ($\bm{\mu}_{\log s}$) | `[N, 3]` | log-scale 域无约束线性均值 |
| `2*C+3 : 2*C+6` (`19:22`) | `scaling_std_raw` | `[N, 3]` | 经 `softplus + sigma_min` 映射为 log-scale 标准差 $\bm{\sigma}_{\log s}$ |
| `2*C+6 : 2*C+7` (`22:23`) | `feature_quant_adjustment` | `[N, 1]` | 经步长映射后沿最后一维广播至 `[N, C]` |
| `2*C+7 : 2*C+8` (`23:24`) | `scaling_quant_adjustment` | `[N, 1]` | 经步长映射后沿最后一维广播至 `[N, 3]` |

> **工程假设声明**：上述拆分明确意味每个 Gaussian 内部的 $C$ 维特征共享 1 个自适应步长 $\Delta_f$、3 维对数尺度共享 1 个自适应步长 $\Delta_{\log s}$。这是结合 Table A6 `8 + 2*n_f` 与 HAC `mlp_grid` 机制推导的**待确认工程假设**，与论文 Sec. 3.4 正文中 "a per-dimension step size" 描述存在文本级未决差异。

---

## 4. 概率参数化方案

对属性组 $a \in \{f, \log s\}$：

1. **Mean（$\bm{\mu}_a$）**：直接使用 `MLP_h` 线性输出，不施加任何激活或截断。
2. **Std（$\bm{\sigma}_a$，工程选择）**：放弃 HAC++ 在 `clamp(scale, min=1e-9)` 上可能导致的负预测区梯度归零缺陷，采用平滑严格正值激活：
   $$\sigma_a = \mathrm{softplus}(\text{raw\_sigma}_a) + \sigma_{\min} = \ln(1 + e^{\text{raw\_sigma}_a}) + 10^{-6}$$
   - 数学性质：值域严格为 $(10^{-6}, +\infty)$；对于任意负的 `raw_sigma_a`，导数 $\partial \sigma_a / \partial \text{raw\_sigma}_a = \mathrm{sigmoid}(\text{raw\_sigma}_a) > 0$，保证分布能从初始化或优化抖动中平稳恢复，无硬截断死区。明确此处 $\sigma_a$ 表示标准差，对角协方差为 $\sigma_a^2$。
3. **Quantization Step（$Q_a$，工程选择）**：复用并加固 HAC++ 的 `tanh` 自适应调制形式：
   $$Q_a = Q_{\min} + (Q_{\text{base},a} - Q_{\min}) \cdot \bigl(1 + \tanh(\text{raw\_Q}_a)\bigr)$$
   其中默认超参数为：
   - $Q_{\min} = 10^{-6}$（防除零与符号索引溢出的严格正下限，要求 $Q_{\text{base},a} > Q_{\min} > 0$）；
   - `Q_base_f = 0.5`（对应调制范围 `[1e-6, 1.0 - 1e-6]`）；
   - `Q_base_log_s = 0.1`（对应调制范围 `[1e-6, 0.2 - 1e-6]`）；
   - 初始化方式：将 `MLP_h` 最后一层对应 `2*C+6 : 2*C+8` 两行的权重与偏置初始化为 `0`，使首次前向精确满足 $\text{raw\_Q}_a = 0 \implies Q_a = Q_{\text{base},a}$。
   - **依据与数值校验**：实测 20k 检查点 [stage_ckpt_step20000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth) 中 `_feature` 跨度 `[-14.46, +16.82]`（`std = 1.6820`），`_scaling_controller` 跨度 `[-12.0, +5.0]`（`std = 2.4998`）。设置 `Q_base_f = 0.5` 与 `Q_base_log_s = 0.1`（对应初始硬量化相对尺度误差上界 $e^{0.05}-1 \approx 5.13\%$），初始最大整数跨度仅约 `63` 与 `170`，既避免过小基步长（如 `0.01`）配合 `tanh` 上限造成码率瓶颈与符号跨度爆炸，又保留向细粒度（至 $10^{-6}$）和粗粒度（至 `1.0` / `0.2`）自适应调整的充足空间。值域与导数 `(Q_base_a - Q_min) * sech^2(raw_Q_a)` 在未饱和区平滑可微；`Q_base_*` 为可配置超参，需随包序列化。

---

## 5. 量化前向及反向机制

### 5.1 四种运行状态下的统一量化定义

对 $a \in \{\text{\_feature}, \text{\_scaling\_controller}\}$ 均采用零点对齐均匀量化（**不做均值中心化**，与 HAC++ 一致；同时**移除** HAC++ 的 `mean ± 15000*Q` 静默钳位）：

| 模式 | 前向数学定义 | 适用场景与关键约束 |
| --- | --- | --- |
| **A. 训练量化** | $\mathbf{u}_a \sim \mathcal{U}(-0.5, 0.5),\; \tilde{a} = a + \mathbf{u}_a \odot Q_a$ | 一次迭代中预筛、渲染与 NLL 共享同一份 $\tilde{a}$ 代理，不得 `.detach()`。 |
| **B. 硬量化推理** | $\mathbf{k}_a = \mathrm{round}(a / Q_a),\; \hat{a} = \mathbf{k}_a \odot Q_a$ | 验证与导出预检使用 PyTorch ties-to-even 舍入；`eval` 无梯度。 |
| **C. 真实编码** | 由**序列化后再恢复的权重**算 $(\bm{\mu}_a, \bm{\sigma}_a, Q_a)$，编码 $\mathbf{k}_a = \mathrm{round}(a / Q_a)$ | 经算术编码写盘，受第 7 节 `abs(k) <= 2**23 - 1` 与分块保护。 |
| **D. 真实解码** | 算术解码 $\mathbf{k}_a$，重建 $\hat{a} = \mathbf{k}_a \odot Q_a$；若为 `log_s` 则 `torch.exp(\hat{\ell})` 一次 | 严禁再次舍入；`Q_a` 由解码后 `(Hash, MLP_h, effective_xyz)` 独立复算。 |

### 5.2 Additive Uniform Noise vs Round STE 分析与选型

- **为何拒绝 Round STE 作为主训练方案**：
  1. 静态硬舍入 $\hat{a} = Q \cdot \mathrm{round}(a/Q)$ 对步长导数 $\partial \hat{a}/\partial Q$ 的连续代理并不唯一，且原 HAC++ `STE_multistep.backward` 直接返回 `(grad_output, None)` 彻底切断了重建损失对 $Q$ 的梯度——这会导致 NLL 单方面增大 $Q$ 直至饱和，破坏率失真均衡（同时 `STE_multistep` 存在 3 参输入仅返回 2 梯度的 bug）。
  2. 硬舍入截断高频残差，缺乏类似加噪的平滑正则效应。
- **选定 Additive Uniform Noise 的梯度机理**：
  $$\frac{\partial \tilde{a}}{\partial a} = 1, \qquad \frac{\partial \tilde{a}}{\partial Q_a} = \mathbf{u}_a \sim \mathcal{U}(-0.5, 0.5)$$
  - 属性 $a$：同时接收图像重建损失（保真）与 NLL 损失（将 $a$ 推向高概率密度区域并拉近 $\bm{\mu}_a$）的真实梯度。
  - 量化步长 $Q_a$：同时接收来自重建损失的梯度 $\frac{\partial \mathcal{L}_{\text{recon}}}{\partial \tilde{a}} \cdot \mathbf{u}_a$（由于高斯噪声方差为 $Q_a^2/12$，期望方向驱使 $Q_a$ 减小）与来自 NLL 损失的梯度（CDF 积分宽度 $\propto Q_a$，驱使 $Q_a$ 增大以降低码率），二者自动达成最优率失真平衡。
- **训练与硬量化/码流一致性保障**：训练噪声生成采用独立可序列化的 `quant_generator`（保存至训练 Checkpoint，评估期绝不消耗）；运行模式由显式 `compression_mode`（`none | train_noise | eval_hard | decoded`）控制，避免仅靠单个子模块 `.training` 隐式分支；评估渲染统一执行模式 B 验证硬量化指标，确保编码前损失监控与实际压缩性能一致。

---

## 6. NLL 定义

### 6.1 速率计算公式与底数约定

设经过第 7 节概率模型和下界保护后每个标量元素的概率质量为 $p(z)$，单元素理论比特数为 $b(z) = -\log_2 p(z)$。全场景 $N$ 个保留 splat 的速率损失定义为：
$$R_f = \frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{C} \bigl(-\log_2 \mathrm{LowerBound}(p(z^f_{ij}),\, p_{\min})\bigr), \qquad R_{\log s} = \frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{3} \bigl(-\log_2 \mathrm{LowerBound}(p(z^{\log s}_{ij}),\, p_{\min})\bigr)$$
$$\mathcal{L}_{\text{rate}} = \lambda_q \cdot (R_f + R_{\log s}), \qquad \lambda_q = 5 \times 10^{-4}\text{（默认，Smol-GS-base）}$$

- **工程解释与量纲示例**：论文 Eq. (7) 未明写代码中 `log` 的底数；本设计选定 $\log_2$ 使 $R_f + R_{\log s}$ 严格对应 **`bits/splat`** 物理量纲（对每 Gaussian 全部 $C+3$ 个标量求和再对 $N$ 平均）。例如 $C=8$ 时若 11 个通道均编码为 `2 bits`，则 $R_f = 16$、$R_{\log s} = 6$，总码率为 `22 bits/splat`，加权损失 `5e-4 * 22 = 0.011`。若实现为逐标量均值（再除以 11）则会缩小 11 倍；若使用自然对数 $\ln$ 则数值缩小 $\ln(2) \approx 0.6931$ 倍（等效需将 $\lambda_q$ 除以 $\ln(2)$）。本设计统一锁定 `log2` 与 **`bits/splat`** 口径。

### 6.2 全量计算、分块显存架构与 Hash 码率开关

1. **全量精确计算（不用 5% 随机子采样）**：每个训练步对**全部 $N$ 个有效 splat** 计算 NLL。为避免在百万点规模下前端未分块产生数 GB 中间激活（消除单次 batch 与末尾分块的架构冲突），支持 `compression_chunk_size` 与可选 `compression_use_checkpoint` 覆盖 **`Hash + MLP_h + NLL` 整段计算**：
   - 显存充裕或关闭 `use_prefilter` 时，可单次或按 `compression_chunk_size` 分块累加总比特再统一除以全局 $N$；
   - 开启 `use_prefilter` 时，仅可见子集 `visible_mask` 执行单次带梯度前向并直接复用至渲染、预筛与可见部分 NLL；未见子集 `~visible_mask` 使用与该步全局采样严格对齐的切片确定性噪声，按 `compression_chunk_size` 分块重算 `Hash + MLP_h + NLL`（可叠加 `torch.utils.checkpoint`），两部分比特和相加后再统一除以全局 $N$，**数学与梯度 100% 等价于全量单次前向**。禁止对各 chunk 均值直接求平均，也禁止 $N = 0$。
2. **Hash Grid 自身码率开关**：默认 **`hash_rate_loss_enabled = False`**（`lambda_hash = 0.0`），此时二值 Hash 权重仍通过 `STE_binary` 从属性 NLL 和重建损失获得梯度，导出时仍完整算术编码并统计体积；仅当显式开启 `hash_rate_loss_enabled = True`（开启时默认 `lambda_hash = 5e-4`）时，叠加 $\lambda_{\text{hash}} \cdot B_{\text{hash}} / N$，其中 $B_{\text{hash}}$ 为全部 `1,766,272` 个二值权重（映射至 `{0, 1}`）的全局伯努利熵（含 32-bit `prob_1` 头开销），绝不除以 `11` 或混入属性 NLL。
3. **禁止复用项**：彻底移除 HAC++ 的 `_offset`、`mask`、`Channel_CTX_fea`、`EG_mix_prob_2` 与 `0.01 * scaling.prod(dim=1).mean()`。

---

## 7. CDF 与实际算术编码规范

### 7.1 离散概率定义与论文 Eq. (7) 对照

在量化步长 $Q$ 下，连续随机变量与整数符号 $k \in \mathbb{Z}$ 之间采用互不重叠的半步长区间 $[(k-0.5)Q, (k+0.5)Q]$（对应硬量化重建值 $\hat{z} = kQ$ 附近的 $\pm 0.5 Q$）：
$$p(k) = \Phi\!\left(\frac{(k + 0.5)Q - \mu}{\sigma}\right) - \Phi\!\left(\frac{(k - 0.5)Q - \mu}{\sigma}\right), \qquad \sum_{k=-\infty}^{+\infty} p(k) = 1$$
在连续加噪训练阶段，将加噪代理 $z$ 代入 $p(z) = \Phi\!\left(\frac{z + 0.5 Q - \mu}{\sigma}\right) - \Phi\!\left(\frac{z - 0.5 Q - \mu}{\sigma}\right)$。

- **与论文 Eq. (7) 的差异隔离**：Smol-GS v3 Eq. (7) 写作 $\int_{\hat{f}-\Delta}^{\hat{f}+\Delta}$，相邻格点区间宽度 $2\Delta$ 彼此重叠、总概率和为 $2$，**严禁用于算术编码或训练主目标**；若需要与论文公式对照，仅允许将其作为离线日志中的只读诊断参考值，并在日志键名明确区分。

### 7.2 极端数值与尾部稳定处理（7 项强制规范）

1. **极小 Std**：由 `softplus + 1e-6` 保障 $\sigma \ge 10^{-6}$。
2. **极端 Mean 与右尾数值相消消除**：当 $z \gg \mu$ 时直接算 $\Phi(u) - \Phi(l)$ 会因 `float32` 逼近 `1.0 - 1.0` 发生灾难性精度损失。本设计强制使用基于标准正态对称性的**无梯度符号左尾映射**：
   $$s = \mathrm{where}(z > \mu,\, -1.0,\, 1.0) \text{（detach）}, \qquad \mathrm{hi} = \frac{s(z - \mu) + 0.5 Q}{\sigma}, \qquad \mathrm{lo} = \frac{s(z - \mu) - 0.5 Q}{\sigma}$$
   $$p = \frac{1}{2}\operatorname{erfc}\!\left(-\frac{\mathrm{hi}}{\sqrt{2}}\right) - \frac{1}{2}\operatorname{erfc}\!\left(-\frac{\mathrm{lo}}{\sqrt{2}}\right)$$
   由正态对称性该式与 $\Phi(\frac{z+0.5Q-\mu}{\sigma}) - \Phi(\frac{z-0.5Q-\mu}{\sigma})$ 精确相等且始终落在稳定左尾 $\mathrm{erfc}$ 域，**严禁使用 `abs(upper - lower)` 掩盖符号或顺序错误**。
3. **极端符号保护**：编码前强制校验 `abs(k) <= 2**23 - 1`（`8,388,607`），超出直接报错，确保 CUDA `calculate_cdf` 内 `float32` 乘法 `(k_min + j - 0.5) * Q` 在半整数节点上仍有精确尾数表达。
4. **Likelihood Underflow（纯 GPU `LowerBound`）**：设 `p_min = 1e-6`。前向 `clamp(p, min=p_min)`；反向使用纯 GPU 张量算子 `g * ((p >= p_min) | (g < 0))`，修复原 HAC++ [Low_bound](file:///home/lsh/Data/xwj/Geometry-GS/utils/entropy_models.py#L221-L236) 预先将 `x < 1e-6` 梯度清零导致失效及每步 `.cpu().numpy()` GPU-CPU 同步的缺陷，并统计触底比例以防被下界掩盖实际码率。
5. **有限符号支持域与 64 MiB CDF 预算拆块**：设每块长度为 $L$、最小整数 $k_{\min} = \min(k)$、最大整数 $k_{\max} = \max(k)$、跨度 $\text{span} = k_{\max} - k_{\min}$、符号数 $K = \text{span} + 1$、CDF 列数 $L_p = \text{span} + 2$。单块硬约束：
   $$\text{span} \le 32767 \quad (L_p \le 32769), \qquad 4 \cdot L \cdot L_p \le 64 \times 1024^2\text{ B（64 MiB）}$$
   一旦某块跨度或稠密 CDF 显存超限，只能按规范属性序列自动切分为更小算术分块并记录分块表，**严禁改变 $Q$ 或进行 HAC++ 式的静默 `clamp`**。
6. **16-bit 整数 CDF 量化与左右尾并入**：在 Python 侧调用 `arithmetic.calculate_cdf` 后，**显式覆写 `lower[:, 0] = 0.0` 且强校验 `cdf ∈ [0, 1]`、沿末维单调不减、`K <= 32768`**。此时对于 $K > 1$，$j = 1, \dots, K-1$ 节点采用 `F_j = round(CDF_j * (65536 - K)) + j`、两端由 CUDA 内核强制 $F_0 = 0$、$F_K = 65536$，保证左尾 $(-\infty, (k_{\min}+0.5)Q]$ 并入 `sym=0`、右尾并入 `sym=K-1` 且每个符号频率严格 $\ge 1$；常量块（$K=1$）直接满足 $[F_0, F_1] = [0, 65536]$。编码与解码端必须使用完全相同的边界规约版本。
7. **CUDA `chunk_size*4` 输出缓冲数学上界闭环**：核查 `arithmetic_kernel.cu:L179-205`，当前置强校验保证 `cdf ∈ [0, 1]`、单调不减、`cdf[:, 0] == 0.0`、`K <= 32768`、`sym_i ∈ [0, K-1]` 时，每符号满足 `c_high - c_low >= 1`（`precision = 16`），每次区间缩放后维持 `span >= 2^{30} + 2`；单符号至多触发 `17` 次位输出，均摊码长严格低于 `16.01 bits/sym`；计入末尾 `32`-bit 刷新与字节对齐，对任意 `chunk_size >= 1` 所需字节数严格小于 `chunk_size * 4`（例如 `chunk_size = 10000` 理论上界约 `21.25 KB < 40 KB`）。在此前置门控下可直接安全复用已编译 `arithmetic` CUDA 扩展，无需修改或重编 CUDA 代码。

---

## 8. 完整文件格式与编解码接口

### 8.1 独立编解码接口定义

所有编码与解码函数均处于新建的独立属性编解码模块中，**严禁解码器读取原始连续属性或训练 Checkpoint**：

1. `encode_attributes(quantized_int_symbols: Tensor, mu: Tensor, sigma: Tensor, Q: Tensor, max_cdf_bytes: int = 64*1024*1024, context_batch_size: int = 4096, cuda_chunk_size: int = 10000) -> bytes`
   - 接收严格按 Morton 规范行序排列、经同构前向算出的 `mu, sigma, Q`（同形、连续、有限 CUDA `float32`）与硬量化 `int32` 符号，按 row-major 展开，根据 `span <= 32767` 与 `max_cdf_bytes` 拆分成算术分块表，调用受检 `arithmetic_encode` 输出带分块元数据与 CRC32 的 `.smolac` 字节流。
2. `decode_attributes(payload: bytes, mu: Tensor, sigma: Tensor, Q: Tensor, expected_shape: Tuple[int, int]) -> Tuple[Tensor, Tensor]`
   - 先验证头校验和、分块长度和、非负计数、无越界等安全检查（拒绝在调用 CUDA 前未验证的损坏流），调用 `arithmetic_decode` 还原 `(integer_symbols [N, D], dequantized_values [N, D])`，其中 `dequantized_values = integer_symbols.float() * Q`。
3. `export_binary_hash(hash_encoder: SmolBinaryHashGrid, mode: str = "arithmetic") -> bytes`
   - 导出前先按固定子表顺序 `[xyz, xy, xz, yz]` 经 `STE_binary` 二值化，编码 `{0, 1}` 序列并附带总参数个数、`prob_1`、子表分段长度及 `CRC32` 至 `.smolhash` 字节流。
4. `load_binary_hash(payload: bytes, hash_encoder: SmolBinaryHashGrid) -> None`
   - 校验魔数、版本、参数总量与 `CRC32`，解码 `{0, 1}` 后映射 `sym * 2 - 1 -> {-1.0, +1.0}`，按各表长度原地写入 `hash_encoder` 的参数缓冲。
5. `export_compressed_model(model: SmolGaussianModel, output_zip_path: str, mlp_dtype: str = "float32", hash_mode: str = "arithmetic") -> Dict[str, Any]`
   - 执行导出完整管线（见 8.3 节一致性规范），输出单个 `.zip` 压缩包，并返回各组件精确磁盘字节报告。
6. `load_compressed_model(zip_path: str, device: str = "cuda") -> SmolGaussianModel`
   - 从单一 `.zip` 冷启动创建全新随机权重或空模型实例并完整恢复至可直接 `render_smol(...)` 渲染的解码态，**零依赖任何 `.pth` 训练 Checkpoint**。

### 8.2 严格 8 步独立冷启动解码顺序

```text
1. 读取单个 .zip 中的 manifest.json 与空间元数据 (hash_bound_min/max, R, feat_dim, scale_domain="log", Q_base_*, mlp_dtype)
2. 读取 geometry.smolgeo -> 调用 Step 4 decode_geometry_file 解码规范 Morton 序体素中心 effective_xyz [U, 3] 与 voxel_indices [U, 3]
3. 读取 hash.smolhash -> load_binary_hash 解码并【立即写回】二值 Hash 表权重 {-1.0, +1.0}
4. 读取 mlps.pt -> 恢复 MLP_h 权重 (按 manifest 声明的 mlp_dtype 加载至 float32 计算)
5. 在禁用 autocast/TF32 与固定 context_batch_size 下：effective_xyz + hash_bound -> Hash -> MLP_h -> 重建 (mu_f, sigma_f, Q_f, mu_log_s, sigma_log_s, Q_log_s)
6. 读取 features.smolac 与 scales.smolac -> decode_attributes 算术解码得 integer_feature_symbols / integer_scaling_symbols
7. 反量化还原 quantized_feature = integer_feature_symbols * Q_f、quantized_log_s = integer_scaling_symbols * Q_log_s (进入 decoded 模式)
8. 从 mlps.pt 加载 5 个渲染属性 MLP (MLP_o, MLP_c, MLP_r, MLP_s, MLP_oct) -> 仅在渲染前向执行一次 exp(quantized_log_s) 完成渲染
```

### 8.3 编码一致性规范与 `.zip` 单包容器格式

| 一致性要素 | 强约束规范 |
| --- | --- |
| **Gaussian 规范排序** | 严格按 Step 4 去重后的规范 Morton 升序行序 `[0 .. U-1]` 对齐几何、特征与尺度。 |
| **属性展开顺序** | 二维张量 `[U, D]` 一律 C-contiguous row-major 展开为一维流 `[U * D]`。 |
| **两级分块解耦** | 上下文推理固定按 `context_batch_size`（默认 `4096`）运行 `Hash + MLP_h` 保证与训练/验证同批浮点行为；算术自适应拆块只作用于展开后 `[U * D]` 数组的切片表，**不得反向改变 MLP batch 大小**；CUDA 核内部固定 `chunk_size = 10000`。 |
| **浮点与权重一致性** | 编解码全流程禁用 `torch.cuda.amp.autocast` 与 TF32（`allow_tf32 = False`）。默认 `mlp_dtype = "float32"`；若未来启用 `float16` 存储权重，**编码端必须先执行“序列化 -> 反序列化回载至目标精度”后的真实 `MLP_h` 与二值 Hash 权重重新预测 `(mu, sigma, Q)` 再生成码流**，禁止用未打包前的 FP32 训练权重编码。 |
| **步长与域校验** | `manifest.json` 必须记录 `scale_domain = "log"`、`Q_base_f`、`Q_base_log_s`、`Q_min`、`sigma_min`、`context_batch_size`、`cuda_chunk_size`、`hash_bound_min/max`；不匹配即报错拒绝。 |
| **`.smolac` 二进制流格式** | 全局头：`magic b"SMOLAC01"` + `version(u16)` + `num_rows(u64)` + `num_cols(u32)` + `num_blocks(u32)` + `crc32(u32)`；每块记录：`elem_offset(u64)` + `elem_len(u64)` + `k_min(i32)` + `k_max(i32)` + `num_cuda_chunks(u32)` + `cnt[num_cuda_chunks](i32)` + `payload_len(u64)` + `payload(u8[])`。以 `int32` 存 `k_min/k_max` 彻底消除旧 `.b` 文件 `float32` 精度风险。 |
| **单 zip 包结构** | 遵循 3DGS.zip 基准，打包为单一无重命名压缩包内 6 个条目：`manifest.json`、`geometry.smolgeo`、`hash.smolhash`、`features.smolac`、`scales.smolac`、`mlps.pt`（仅含 6 个 MLP state_dict，**严禁写入任何优化器/ADC/连续原张量**）。 |

---

## 9. 训练阶段集成方案

### 9.1 承接真实 20k Checkpoint 与 Stage 4–5 数据流

仓库现已补齐真实 20k Checkpoint [stage_ckpt_step20000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth)（`smol_stage123_truck_r2_v2`：`global_step = 20000`, `N = 563,413`, `PSNR = 26.8358`, `SSIM = 0.9212`, `LPIPS = 0.1180`, 含 `project_log_scaling_controller(-12.0, 5.0)` 护栏）。基于 [SmolStageTrainer](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py#L579-L968) 的 Stage 4–5 迭代时序如下：

```mermaid
flowchart TD
    S0["global_step g (20000 <= g < 35000)"] --> S1["1. validate_step_runnable(g)"]
    S1 --> B20{"g == 20000 且未激活压缩?"}
    B20 -- "是" --> A20["注册 hash + mlp_h 新组(空 Adam)<br/>由有效 AABB(退化保护+10%外扩)冻结 hash_bound<br/>初始化 quant_generator"]
    B20 -- "否" --> B30{"g == 30000 且 geometry_committed == False?"}
    A20 --> B30
    B30 -- "是" --> A30["30k 边界单次原子事务:<br/>冻结 geom AABB -> 量化去重 -> Morton 重排<br/>同步 gather 参数/ID/ADC/Adam -> 替换体素中心并冻结 _xyz<br/>xyz组 lr=0 清空状态 -> 置位 geometry_committed=True"]
    B30 -- "否" --> LR["2. 更新 LR: 旧组全局 g/30000 (xyz冻结时强制0)<br/>Hash/MLP_h 用局部钟 max(0, g - compaction_end)"]
    A30 --> LR
    LR --> C1["3. 生成量化代理与上下文 (支持 compression_chunk_size / prefilter 复用):<br/>Hash(effective_xyz.detach()) -> MLP_h -> (mu, sigma, Q)<br/>加噪代理 z_f, z_log_s -> exp(z_log_s)"]
    C1 --> R1["4. prefilter 与 render_smol 复用可见切片代理"]
    R1 --> L1["5. 全量 N 点 NLL(±0.5*Q, -log2, 除N) + 可选 Hash rate<br/>总损失 = L_recon + lambda_q*(R_f + R_log_s) (只加一次!)"]
    L1 --> OPT["6. backward -> optimizer.step -> zero_grad -> project_log_scaling_controller(-12, 5)"]
```

### 9.2 Stage 4（20k–30k）细节与学习率局部时钟

- **开关状态**：保留 `effective_xyz = raw_xyz` 连续优化；启用 Binary Hash Grid（`xyz.detach()` 查询）、`MLP_h`、加噪量化、全量 NLL（$\lambda_q = 5\times 10^{-4}$）与图像重建损失；关闭 Densification、Pruning、Opacity Regularization（$\lambda_o = 0$）。
- **新组学习率局部时钟（显式例外）**：Table A5 规定 `Hash` 与 `MLP_h` 使用 $\eta_0 = 0.005 \to \eta_{\mathrm{end}} = 10^{-5}$。若用全局步 `g = 20000` 代入 $I = 30000$ 会使其起跑骤降至 `7.94e-5`。因此规定仅 `hash` 与 `mlp_h` 使用：
  $$\text{local\_step} = \max(0,\, g - \text{compaction\_end}), \qquad t = \mathrm{clamp}\!\left(\frac{\text{local\_step}}{\text{hash\_lr\_horizon}},\, 0,\, 1\right)$$
  默认配置 `hash_lr_horizon = 30000`（`g=20000` 时 `lr = 0.005`，`g=30000` 时 `6.300e-4`，`g=35000` 时 `2.236e-4`），同时将其设为显式可配项，保留 `horizon = coordinate_compression_end - compaction_end = 15000`（在 35k 收口至 `1e-5`）作为重点消融选项并在日志监测 `STE_binary` 翻转率。
  - **避坑**：[get_expon_lr_func](file:///home/lsh/Data/xwj/Geometry-GS/utils/general_utils.py#L29-L62) 的 `step_sub` 计算 `(step - step_sub) / (max_steps - step_sub)`，直接传 `step_sub=20000, max_steps=30000` 会错误缩成 10k 衰减；实现中必须对新组设置 `step_sub=0, max_steps=hash_lr_horizon` 并传入 `local_step = max(0, g - start_step)`。

### 9.3 Stage 5（30k–35k）边界原子事务与 Optimizer State 迁移

在完成第 `29,999` 步（`global_step == 30000`）后、首次 Stage 5 前向之前，若 `not model.geometry_committed`，执行一次**不可拆分原子事务**：

1. **只读候选构建（第 1–4 步不触碰在线状态）**：
   - 基于当前 `_xyz` 计算 geometry AABB（含退化轴保护）并冻结；执行 `R = 16` 量化与 `policy = "first"` 体素冲突去重（不平均冲突属性），获得 `sorted_keep_indices [U]`（规范 Morton 升序）。
   - **即使零碰撞也必须执行量化、Morton 重排与冻结**，禁止借用 `prune_gaussians` 的“全保留早退”分支跳过。需在 `SmolGaussianModel` 新增支持**任意索引列表重排 gather** 的原子提交方法（`commit_coordinate_quantization`）。
   - 按 `sorted_keep_indices` 同步 gather `_feature`、`_scaling_controller`、`gaussian_id`、9 个 ADC buffer 以及 `feature`、`scaling_controller` 两个参数组的 Adam `exp_avg`、`exp_avg_sq`（保留其 `step` 标量不变）。6 个共享网络与 `hash` 组状态完全不动。
   - 构造新的冻结 `_xyz`（直接赋为保留体素中心 `float32`，并持久化权威整数 `voxel_indices [U, 3]` / `morton_codes [U]` 供缓存式 Morton PE 直接复用，避免重算浮点中心引起体素边界漂移），置 `_xyz.requires_grad_(False)`、`_xyz.grad = None`。
   - Optimizer 中保留名为 `"xyz"` 的 param group 以固定 10 组结构，强制其 `lr = 0.0` 并删除旧 `_xyz` 在 `optimizer.state` 中的动量条目；`verify_optimizer_registration()` 显式允许“已冻结 `xyz` 组 `requires_grad=False` 且不在活跃可训列表内”，不得全局放宽校验。
2. **原子提交与 Stage 5 运行**：所有校验通过后一次性替换参数、状态、缓存并置 `geometry_committed = True, xyz_frozen = True`，再记录进入 Stage 5。Stage 5 期间禁止修改 AABB、禁止重算体素、禁止坐标 STE、禁止重复累加 NLL（仅由主压缩 hook 计算一次属性 NLL），其余可训练参数（`_feature`, `_scaling_controller`, 6 MLP, `hash`）正常更新。

### 9.4 Checkpoint 迁移与版本兼容

- 升级契约拟定 Model `FORMAT_VERSION = 4`、Stage Checkpoint `format_version = 2`：补充持久化 `hash` 浮点潜权重、`mlp_h` 权重、新组 Adam 状态、`lr_clocks`、`quant_config`、`hash_bound_min/max`、`quant_generator_state`、`geometry_committed`、`xyz_frozen` 及权威 `voxel_indices` / `morton_codes`。
- **兼容真实 20k Checkpoint（Model `v3` / Stage `v1`）**：提供显式迁移加载路径，**仅当 `global_step <= 20000` 且未宣称已启用压缩时**，按组名迁移原 8 组 Adam 状态，以空状态初始化 `hash` 与 `mlp_h`；**严禁直接对 10 组优化器 `load_state_dict` 8 组状态**，也严禁加载声称已压缩却缺少压缩字段的检查点。恢复 `g == 30000` 检查点时严格依据 `geometry_committed` 标记决定是否执行边界事务，防止重复去重或跳过冻结。

---

## 10. 文件级修改计划

| 文件路径 | 操作类型 | 计划修改内容与边界 | 保护原则 |
| --- | --- | --- | --- |
| `utils/smol_compression.py` | **新建** | 实现 `SmolBinaryHashGrid`（96 维 3D+2D + `STE_binary`）、`SmolProbabilityMLP`（`MLP_h` `96->128->128->24`）、`SmolQuantizer`（`softplus`/`tanh` 参数化、加噪/硬量化）、`SmolGaussianNLL`（对称左尾 `erfc`、纯 GPU `LowerBound`、整段分块/prefilter 复用、可选 Hash 码率）。 | 纯 Smol-GS 实现，不引入 Offset/GMM/Channel_CTX。 |
| `utils/smol_attribute_codec.py` | **新建** | 实现 `encode_attributes`、`decode_attributes`、`export_binary_hash`、`load_binary_hash`、`.smolac`/`.smolhash` 容器读写及 `export_compressed_model` / `load_compressed_model` 单 `.zip` 编解码与冷启动重建。 | 复用 `arithmetic` 扩展（加 `lower[:,0]=0.0` 与上界强校验）及 Step 4 `smol_octree_codec.py`。 |
| [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | **修改** | 挂载压缩上下文模块、注册 10 组 Adam 与局部 LR 时钟、新增 `commit_coordinate_quantization` 原子 gather 冻结接口、允许冻结 `xyz` 组注册校验、升级 `capture/restore` 至 v4 并支持真实 20k `v3` 显式迁移。 | 不改动 `SmolAttributeDecoder`（5 个属性 MLP 结构）。 |
| [gaussian_renderer/smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) | **修改** | 扩展 `prefilter_abstract_gaussians` 与 `decode_abstract_gaussians` / `render_smol` 接收显式 `effective_feature` / `effective_s_ctrl` / `effective_xyz`（或 `compression_batch`），确保预筛与渲染共用同一份量化代理，支持 `decoded` 模式渲染。 | 保持不传新参数时向后 100% 兼容。 |
| [utils/smol_scheduler.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_scheduler.py) | **修改** | 完善 `SmolStageTrainer` 对 20k/30k 边界事务、压缩上下文前向、NLL 损失集成、Stage 5 冻结防重算保护、日志统计（触底率、Hash 越界数、翻转率）及 Stage Checkpoint v2 存取。 | 保持 Stage 1–3（`0–20000`）行为与已有 83 项测试零回归。 |
| [utils/smol_stage_entry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_stage_entry.py)、[train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py)、[arguments/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py) | **修改** | 新增压缩超参（`Q_base_f`, `Q_base_log_s`, `lambda_q`, `hash_lr_horizon`, `hash_rate_loss_enabled`, `compression_chunk_size` 等），接通 `--smol_target_steps 35000` 从真实 20k Checkpoint 续训、压缩导出及冷启动评估入口。 | **严禁触碰 `--representation hac` 分支**。 |
| `tests/test_smol_*.py` & 端到端验证脚本 | **新建** | 覆盖第 11 节全部单元测试与 `tandt/truck` `20k -> 35k` 真实压缩训练及冷启动验收脚本。 | **受保护目录不动**：`scene/gaussian_model.py`, `gaussian_renderer/__init__.py`, `scene/smol_attribute_decoder.py`, `submodules/*`, 已有 20k Checkpoint。 |

---

## 11. 单元测试与端到端验收计划

| 验收项目 | 判定标准 |
| --- | --- |
| **1. Hash 96 维与参数核算** | 验证 `hash_feature` 为 `[N, 96]`、四表总参数精确为 `1,766,272`、`STE_binary` 输出 `{-1, +1}` 且 `|x|>1` 梯度为 0；验证 `xyz.detach()` 正确截断 `_xyz` 梯度且记录越界点数；验证共面退化轴下 `hash_bound` 无 `NaN`。 |
| **2. `MLP_h` 24 维与正值梯度** | 验证 `96->128->128->24` 切片无重叠遗漏、零初始化首步 `Q_a == Q_base_a`；注入负 `raw_sigma` 验证有效梯度，注入极端正负 `raw_Q` 验证严格保持 `[Q_min, 2*Q_base - Q_min)`。 |
| **3. 量化四态与双向梯度** | 验证 `train_noise` 在固定非零噪声下重建损失与 NLL 对 `Q` 均产生预期方向非零梯度；验证预筛与渲染共享同一次采样代理；验证 `eval_hard` 与 `decoded` 不消耗噪声 RNG。 |
| **4. NLL 口径、稳定尾与分块** | 用 `p = 0.25`（2 bits/通道）手工用例精确验证得到 `R_f = 16`, `R_log_s = 6`, `total = 22 bits/splat`, `L_rate = 0.011`；验证极右尾（`z - mu > 10*sigma`）无 `NaN`/精度丢失；验证不等长 `compression_chunk_size` 及 `use_prefilter` 分块补算与全量单次前向一致；验证纯 GPU `LowerBound` 在 `p < p_min` 且 `g < 0` 正确透传；验证 `hash_rate_loss_enabled` 开关互不污染属性项。 |
| **5. 算术编码与安全边界** | 覆盖 `span=32767` 成功、`span=32768` 自动拆块或报错、`K=1` 常量块、`abs(k) > 2**23 - 1` 拒绝、`< 64 MiB` CDF 预算触发拆块、`CRC32`/截断/负 count 损坏流在调用 CUDA 前被拒绝、无损回环 `integer_symbols` 逐元素精确一致。 |
| **6. 调度、局部 LR 与 `v3->v4` 迁移** | 覆盖 `19999/20000/29999/30000/34999` 边界；验证 `hash/mlp_h` 在 `20000` 准确以 `0.005` 起跑并测试 `horizon=30000` 与 `15000`；验证从真实 `v3/v1` 20k 检查点迁移及断点续训后 LR、Adam、噪声与相机序列严格对齐。 |
| **7. 30k 原子事务与 Stage 5 冻结** | 覆盖有碰撞与无碰撞两类场景；校验参数/ID/9 ADC buffer/Adam 行序 100% 同步；注入失败验证完整回滚；边界前后保存恢复均仅提交一次；多次 Stage 5 迭代后 `_xyz`、`voxel_indices`、Morton 行序逐比特不变而 `_feature`/`_scaling_controller`/`MLP`/`Hash` 正常更新。 |
| **8. 独立子进程冷启动解码** | 新开无训练状态子进程、随机初始化模型、仅传 `.zip` 单包：校验 `hash` 比特、整数符号、解码张量、FP32（及可选 FP16 权重回载编码路径）渲染图与参考硬量化渲染像素差 `0.0`（或浮点容差 `< 1e-5`）。 |
| **9. 真实 20k→35k 训练与全量打包** | 从真实 [stage_ckpt_step20000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth) 继续训练至 `35,000` 步，实测并报告最终 `.zip` 文件总字节及 `geometry / hash / features / scales / mlps` 分项字节、硬量化与冷启动解码后 PSNR/SSIM/LPIPS、估计码率与真实码流对比、概率触底比例、Hash 越界比例及末期二值翻转率。 |

---

## 12. 论文规定与工程假设对照表

| 设计条目 | 分类属性 | 具体依据与说明 |
| --- | --- | --- |
| **2D/3D Hash 维度与分辨率表** | **论文明确规定** | Smol-GS v3 App. A.4（2D $2^{15}$, 4 层; 3D $2^{13}$, 12 层, 每层 4 维, 共 96 维）与 App. A.1（基于 HAC）。 |
| **`MLP_h` 3 层 128 维 `ReLU/None`、`8+2*n_f`** | **论文明确规定** | Smol-GS v3 App. A.4 Table A6（默认 $n_f=8$ 时输出 24 维）。 |
| **Stage 4 (20k–30k) 与 Stage 5 (30k–35k) 边界与 $\lambda_q=5\times 10^{-4}$** | **论文明确规定** | Smol-GS v3 Sec. 3.6, Eq. (8), Fig. 5, App. A.4 & B.1 Table A10（Stage 4–5 关闭 ADC 与 $\mathcal{L}_o$）。 |
| **单 zip 四组件存储规范** | **论文明确规定** | Smol-GS v3 Sec. 4 Storage（octree + arithmetic codes + 6 MLPs + metadata/Hash）。 |
| **`_scaling_controller` log-space 存储与 `[-12, 5]` 护栏** | **前序阶段约定** | 沿用 Step 2–5 参数化与 20k 真实训练护栏，保证 `exp()` 严格正值与紧凑量化跨度。 |
| **24 维 `8+8+3+3+1+1` 共享标量步长拆分** | **待审查工程选择** | 由 Table A6 与 HAC 源码推导，与 Sec. 3.4 正文 “per-dimension step size” 存在待决文本差异。 |
| **NLL 采用 `±0.5*Q`、`-log2`、按 splat 求和均摊** | **待审查工程选择** | 修正 Eq. (7) 重叠区间使其与真实算术编码概率严格匹配，对齐 `bits/splat` 量纲。 |
| **对称左尾 `erfc`、`softplus + 1e-6`、纯 GPU `LowerBound`** | **待审查工程选择** | 消除右尾精度相消、负 `sigma` 梯度归零与旧 `Low_bound` CPU 同步缺陷。 |
| **训练均匀加噪 + `tanh` 步长调制 (`Q_base_f=0.5, Q_base_log_s=0.1`)** | **待审查工程选择** | 使重建损失与 NLL 同时反传至 `Q`，并经真实 20k 分布校核避免 `0.01` 锁死与跨度爆炸。 |
| **Hash 码率损失默认关闭 (`hash_rate_loss_enabled=False`)** | **待审查工程选择** | 保持论文 Eq. (8) 显式目标函数范围，同时保留显式开关用于后续压缩比消融。 |
| **`Hash` 与 `MLP_h` 局部时钟 (`local_step = g - 20000`) 与 `hash_lr_horizon` 可配** | **待审查工程选择** | 解决新组在 20k 启用时若按全局步起跑骤降 63 倍的问题；保留 30k 默认与 15k 消融选项。 |
| **`hash_bound` 独立持久化、退化保护+10% 外扩、`xyz.detach()` 查询** | **待审查工程选择** | 规避 `gridencoder.cu` `dy_dx` 边界归一化缺陷与 960 MB 显存开销及共面轴除零。 |
| **30k 边界单次原子去重重排并冻结 `_xyz`（无坐标 STE）** | **待审查工程选择** | 锁定体素、点数与 Morton 行序对齐，配合多态校验确保原子事务与幂等恢复。 |
| **`abs(k)<=2^23-1`、`64 MiB` CDF 拆块、`lower[:,0]=0`、缓冲上界证明、`int32` 头** | **工程安全护栏** | 消除整数溢出、显存 OOM、左尾遗漏与 CUDA `chunk_size*4` 写越界风险，实现安全复用。 |
