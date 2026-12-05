# Step 3.2：Smol-GS 属性预测网络架构设计方案

> 本文档严格依据 [step3_1_decoder_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_1_decoder_audit.md) 的源码审计结果，以及 Smol-GS v3 原文（`https://arxiv.org/html/2512.00850v3`，重点核对 Section 3.2、Section 3.3 Eq. 2–4、Section 3.6、Appendix A.2 Eq. 9 & Table A5、Appendix A.4 & Table A6）制定。目前仅作设计评审，**未修改任何业务源码**。

---

## 1. 完整数学定义

### 1.1 网络超参数与派生维度约束

为避免维度在多个模块中重复硬编码并产生不一致，所有可推导维度均由基础配置参数动态计算：

| 参数名称 | 类型 | 默认值 | 来源 / 推导公式 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `feature_dim` ($n_f$) | 配置参数 | `8` | 论文 Sec. 3.3, App. A.4 | Abstract Feature 维度 |
| `octree_depth` ($R = r$) | 配置参数 | `16` | 论文 Sec. 3.2, App. A.4 | 八叉树递归深度 |
| `octree_embedding_dim` ($n_{oct}$) | 配置参数 | `8` | 论文 App. A.4, Table A6 | $\mathrm{MLP}_{oct}$ 输出位置嵌入维度 |
| `attribute_hidden_dim` | 配置参数 | `128` | 论文 Table A6 | 4 个属性 MLP 的隐藏层宽度 |
| `octree_hidden_dim` | 配置参数 | `64` | 论文 Table A6 | $\mathrm{MLP}_{oct}$ 隐藏层宽度 |
| `mlp_num_layers` | 配置参数 | `3` | 论文 Table A6（工程假设） | 每个 MLP 的 `nn.Linear` 层数 |
| `view_direction_dim` | 几何常量 | `3` | 3D 空间单位向量 | $\mathbf{d} \in \mathbb{R}^3$ |
| `view_distance_dim` | 几何常量 | `1` | 欧氏标量距离 | $d_{\text{view}} \in \mathbb{R}^1$ |
| `octree_code_dim` | **派生量** | `48` | `3 * octree_depth` | 二进制 Octree Code 输入维 |
| `augmented_feature_dim` | **派生量** | `20` | `feature_dim + view_direction_dim + view_distance_dim + octree_embedding_dim` | 4 个属性 MLP 共享输入维 |

### 1.2 Viewing Information（Smol-GS v3 Sec. 3.3 Eq. 2）

设进入当前属性解码器的 Abstract Gaussian 数量为 $M$（全量渲染时 $M = N$，开启保守视锥预筛时 $M = N_{\text{vis}} \le N$）。给定相机光心 $\mathbf{x}_c \in \mathbb{R}^3$（扩展为 $[1, 3]$）与 Gaussian 中心坐标 $\mathbf{x} \in \mathbb{R}^{M \times 3}$：

$$\Delta = \mathbf{x}_c - \mathbf{x} \in \mathbb{R}^{M \times 3}$$

$$d_{\text{view}} = \sqrt{\sum_{j=1}^{3} \Delta_{:, j}^2 + \epsilon^2} \in \mathbb{R}^{M \times 1}, \qquad \mathbf{d} = \frac{\Delta}{d_{\text{view}}} \in \mathbb{R}^{M \times 3}$$

其中：
- 方向约定严格为 **`camera_center - xyz`**（由 Gaussian 指向相机中心），禁止沿用 HAC++ 的反向向量 `anchor - camera_center`。
- $\epsilon = 10^{-6}$ 仅用于防止 $\Delta = \mathbf{0}$ 时分母除零及 `sqrt(0)` 在反向传播时产生 `Inf`/`NaN`；对正常距离 $d \ge 10^{-2}$，$\sqrt{d^2 + 10^{-12}} - d \le 5 \times 10^{-11}$（低于 fp32 机器精度 $\approx 1.19 \times 10^{-7}$），不改变正常距离数值与分布。
- 严格**不引入**论文未定义的任何变换：不做距离归一化、不做对数距离、不做球谐方向编码、不做 Fourier Features、不做梯度 `detach`。

### 1.3 Octree Positional Encoding（Sec. 3.2 & Eq. 2）

提供两种显式隔离的输入模式：
1. **正式接口模式（`octree_code`）**：给定二进制 Octree Code $\mathbf{f}_{oct} \in \{0, 1\}^{M \times 3R}$（转为 `float32`，默认 $[M, 48]$）：
   $$\mathbf{e}_{oct} = \mathrm{MLP}_{oct}(\mathbf{f}_{oct}) \in \mathbb{R}^{M \times n_{oct}}$$
2. **临时训练模式（`zero_placeholder`，Step 3 默认）**：显式绕过 $\mathrm{MLP}_{oct}$，直接构造零位置嵌入：
   $$\mathbf{e}_{oct} = \mathbf{0}_{M \times n_{oct}} \in \mathbb{R}^{M \times 8}$$

### 1.4 Augmented Feature（Sec. 3.3 Eq. 2）

严格按 Eq. (2) 顺序沿最后一维拼接：

$$\mathbf{f}^* = \mathrm{concat}\!\left(\mathbf{f},\; \mathbf{d},\; d_{\text{view}},\; \mathbf{e}_{oct}\right) \in \mathbb{R}^{M \times (n_f + 3 + 1 + n_{oct})}$$

即 `[abstract_feature (8), view_direction (3), view_distance (1), octree_embedding (8)]`，默认总维度为 `20`。四个属性 MLP 共用同一张量 $\mathbf{f}^*$，网络权重彼此独立；`scaling_controller` 不拼入 $\mathbf{f}^*$，仅在尺度解码后参与乘法调制。

### 1.5 属性预测、后处理与协方差重建（Sec. 3.3 Eq. 3–4）

1. **Opacity**：
   $$o = \left|\mathrm{MLP}_o(\mathbf{f}^*)\right| \in [0, 1)^{M \times 1}$$
   其中 $\mathrm{MLP}_o$ 内部末层已包含 `Tanh`，外部仅取 `torch.abs(...)`，严禁重复 `Tanh` 或迁移 HAC++ 负值剔除机制。
2. **Color**：
   $$\mathbf{c} = \mathrm{MLP}_c(\mathbf{f}^*) \in (0, 1)^{M \times 3}$$
   其中 $\mathrm{MLP}_c$ 内部末层已包含 `Sigmoid`，外部不再加任何激活。
3. **Rotation**：
   $$\hat{\mathbf{r}} = \mathrm{MLP}_r(\mathbf{f}^*) \in \mathbb{R}^{M \times 4}, \qquad \mathbf{r} = \mathrm{safe\_l2\_normalize}(\hat{\mathbf{r}}) \in \mathbb{S}^3 \subset \mathbb{R}^{M \times 4}$$
   $\mathrm{MLP}_r$ 输出层无激活函数；在送入未执行归一化的 CUDA `GaussianRasterizer` 前执行一次零范数安全 L2 归一化。
4. **Scaling**：
   $$\mathbf{s} = \exp\left(\_\text{scaling\_controller}\right) \in \mathbb{R}_+^{M \times 3}, \qquad \mathbf{s}^* = \mathbf{s} \odot \mathrm{sigmoid}\!\left(\mathrm{MLP}_s(\mathbf{f}^*)\right) \in (0, \mathbf{s})$$
   `_scaling_controller` 以对数空间存储，必须先通过 Getter `get_scaling_controller` 经 `torch.exp` 激活为正尺度上界 $\mathbf{s}$；$\mathrm{MLP}_s$ 输出层无激活，外部做一次 `torch.sigmoid` 后与 $\mathbf{s}$ 逐元素相乘，严禁将原始 log-scale 直接乘以 `sigmoid` 当作最终尺度。
5. **Covariance Reconstruction（Eq. 4）**：
   $$\mathbf{\Sigma} = \mathbf{R}\mathbf{S}\mathbf{S}^\top\mathbf{R}^\top$$
   由 CUDA `GaussianRasterizer` 内部 `computeCov3D` 根据最终 `scales`（$\mathbf{s}^*$）与单位四元数 `rotations`（$\mathbf{r}$）构造。

### 1.6 学习率调度（Appendix A.2 Eq. 9 & Table A5）

$$\eta_i = \exp\!\left((1 - t)\log(\eta_0) + t\log(\eta_{\text{end}})\right), \qquad t = \mathrm{clamp}\!\left(\frac{i}{I},\; 0,\; 1\right), \quad I = 30{,}000$$

通过仓库已有的 `get_expon_lr_func`（`lr_delay_steps=0, lr_delay_mult=1.0, max_steps=30_000`）实现。

---

## 2. 网络结构表

> **架构层数说明（工程假设）**：Smol-GS v3 Table A6 标注 `Layers = 3`，未公开源码。依据 App. B.1 参数规模比对（见 [step3_1_decoder_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_1_decoder_audit.md#L241-L243)），本方案将其解释为 **3 个 `nn.Linear` 层、2 个隐藏层**（`in -> H -> H -> out`），并通过 `mlp_num_layers` 参数保持可配置。

| 网络名称 | 成员变量名 | 定义模块 | 层结构（`mlp_num_layers=3`） | 隐藏层激活 | 输出层激活 | 外部后处理 | 优化器参数组名 | Table A5 LR ($\eta_0 \to \eta_{\text{end}}$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Opacity MLP | `mlp_opacity` | `SmolGaussianModel` | `Linear(20, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 1) -> Tanh` | `ReLU(inplace=False)` | `Tanh()` | `torch.abs(...)`（无重复 `Tanh`） | `"mlp_opacity"` | `0.002 -> 2e-5` |
| Color MLP | `mlp_color` | `SmolGaussianModel` | `Linear(20, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 3) -> Sigmoid` | `ReLU(inplace=False)` | `Sigmoid()` | 无（直接输出 RGB） | `"mlp_color"` | `0.008 -> 5e-5` |
| Rotation MLP | `mlp_rotation` | `SmolGaussianModel` | `Linear(20, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 4)` | `ReLU(inplace=False)` | `None` | `normalize_quaternions_safe(...)` | `"mlp_rotation"` | `0.004 -> 0.004` |
| Scaling MLP | `mlp_scaling` | `SmolGaussianModel` | `Linear(20, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 3)` | `ReLU(inplace=False)` | `None` | `s_ctrl * torch.sigmoid(...)` | `"mlp_scaling"` | `0.004 -> 0.004` |
| Octree MLP | `mlp_oct` | `SmolGaussianModel` | `Linear(48, 64) -> ReLU -> Linear(64, 64) -> ReLU -> Linear(64, 8)` | `ReLU(inplace=False)` | `None` | 无（直接拼入 $\mathbf{f}^*$） | `"mlp_oct"` | `0.008 -> 0.008` |

---

## 3. Tensor Shape 表

设全场景 Abstract Gaussian 数为 $N$，经可选视锥预筛后进入解码器的点数为 $M$（默认未开启预筛时 $M = N$，开启时 $M = N_{\text{vis}}$），经可选渲染过滤后的最终点为 $M_{\text{act}}$（默认 `opacity_threshold = 0.0` 下 $M_{\text{act}} \le M$）。

| 计算阶段 | 变量 / 表达式 | Tensor Shape | Dtype | Device | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 模型存储 | `_xyz`, `_feature`, `_scaling_controller` | `[N, 3]`, `[N, 8]`, `[N, 3]` | `float32` | `cuda` | `scaling_controller` 存 log-space |
| 尺度激活 | `get_scaling_controller` | `[N, 3]` | `float32` | `cuda` | `exp(_scaling_controller) > 0` |
| 可选视锥预筛 | `visible_mask`, `visible_indices` | `[N]` (`bool`), `[M]` (`int64`) | `bool`/`int64` | `cuda` | `use_prefilter=False` 时 $M=N$ |
| 进入解码器输入 | `xyz_in`, `feat_in`, `s_ctrl_in` | `[M, 3]`, `[M, 8]`, `[M, 3]` | `float32` | `cuda` | 切片后的可见 Abstract Gaussian |
| 相机视角几何 | `delta`, `view_dist`, `view_dir` | `[M, 3]`, `[M, 1]`, `[M, 3]` | `float32` | `cuda` | `cam_center - xyz_in` 与 L2 范数/方向 |
| 位置编码（模式 A） | `octree_code` $\to$ `mlp_oct(octree_code)` | `[M, 48]` $\to$ `[M, 8]` | `float32` | `cuda` | 人工 48 维二进制输入测试或 Step 4 真实输入 |
| 位置编码（模式 B） | `octree_embedding`（显式零占位） | `[M, 8]` | `float32` | `cuda` | `torch.zeros((M, 8))`，绕过 `mlp_oct` |
| 拼接特征 | `augmented_feature` ($\mathbf{f}^*$) | `[M, 20]` | `float32` | `cuda` | `concat([feat, view_dir, view_dist, octree_emb])` |
| Opacity 解码 | `raw_opacity`, `opacity_all` | `[M, 1]`, `[M, 1]` | `float32` | `cuda` | `raw` 为 `Tanh`，`opacity_all = abs(raw)` |
| 有效过滤索引 | `opacity_mask`, `rendered_to_abstract_idx` | `[M]` (`bool`), `[M_act]` (`int64`) | `bool`/`int64` | `cuda` | 仅过滤精确 `0.0`（或全透传） |
| 活跃特征子集 | `f_active`, `means3d`, `opacity`, `s_ctrl_act` | `[M_act, 20]`, `[M_act, 3]`, `[M_act, 1]`, `[M_act, 3]` | `float32` | `cuda` | 进入后三路 MLP 与光栅化器 |
| Color 解码 | `colors` | `[M_act, 3]` | `float32` | `cuda` | `mlp_color(f_active)` $\in (0, 1)^3$ |
| Rotation 解码 | `raw_rotations`, `rotations` | `[M_act, 4]`, `[M_act, 4]` | `float32` | `cuda` | `mlp_rotation(f_active)` 及安全 L2 归一化 |
| Scaling 解码 | `raw_scale_mod`, `scales` | `[M_act, 3]`, `[M_act, 3]` | `float32` | `cuda` | `s_ctrl_act * sigmoid(raw_scale_mod)` |
| 光栅化输出 | `rendered_image`, `radii`, `visibility_filter` | `[3, H, W]`, `[M_act]`, `[M_act]` | `float32`/`int32`/`bool` | `cuda` | 未修改的 `GaussianRasterizer` 输出 |

---

## 4. Forward 数据流图

```mermaid
flowchart TD
    P["SmolGaussianModel: _xyz [N,3], _feature [N,8], _scaling_controller [N,3]"] --> G["Getter: xyz [N,3], feat [N,8], s_ctrl=exp(_scaling_controller) [N,3]"]
    G --> PF{"use_prefilter ?"}
    PF -- "True" --> PFF["prefilter_abstract_gaussians -> visible_mask [N]"]
    PF -- "False" --> PFE["visible_mask = all True [N]"]
    PFF & PFE --> SL["切片得 M 个候选点: xyz_in [M,3], feat_in [M,8], s_ctrl_in [M,3]"]

    SL --> VF["compute_view_features: delta = x_c - xyz_in, view_dist [M,1], view_dir [M,3]"]

    MODE{"pos_encoding_mode ?"}
    MODE -- "octree_code (单元测试 / Step 4)" --> OC["octree_code [M,48] -> mlp_oct -> octree_emb [M,8]"]
    MODE -- "zero_placeholder (Step 3 训练默认)" --> OZ["绕过 mlp_oct: octree_emb = zeros [M,8]"]

    SL & VF & OC & OZ --> AUG["build_augmented_feature: concat(feat_in, view_dir, view_dist, octree_emb) -> f* [M,20]"]

    AUG --> MO["mlp_opacity (ReLU/Tanh) -> raw_opacity -> abs -> opacity_all [M,1]"]
    MO --> OM["opacity_mask = opacity_all[:,0] > opacity_threshold -> 筛选 M_act <= M"]
    OM --> ACT["f_active [M_act,20], means3D [M_act,3], opacity [M_act,1], s_ctrl_act [M_act,3]"]

    ACT --> MC["mlp_color (ReLU/Sigmoid) -> colors [M_act,3]"]
    ACT --> MR["mlp_rotation (ReLU/None) -> normalize_quaternions_safe -> rotations [M_act,4]"]
    ACT --> MS["mlp_scaling (ReLU/None) -> s_ctrl_act * sigmoid -> scales [M_act,3]"]

    MC & MR & MS --> CHK{"validate_inputs ?"}
    CHK -- "True (测试/调试)" --> VAL["_validate_rasterizer_inputs"]
    CHK -- "False (训练默认)" --> RAST
    VAL --> RAST["GaussianRasterizer(means3D, means2D, colors_precomp, opacities, scales, rotations)"]
    RAST --> OUT["rendered_image [3,H,W], radii [M_act], visibility_filter [M_act]"]
```

---

## 5. 网络参数量统计

按 `feature_dim = 8`、`octree_depth = 16`（`octree_code_dim = 48`）、`octree_embedding_dim = 8`、`augmented_feature_dim = 20`、`mlp_num_layers = 3` 计算精确参数量（含每层 `weight` 与 `bias`）：

| 网络 | Layer 1 (`in -> H`) | Layer 2 (`H -> H`) | Layer 3 (`H -> out`) | 总参数量 | FP32 体积 | FP16 体积 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `mlp_opacity` | `20×128 + 128 = 2,688` | `128×128 + 128 = 16,512` | `128×1 + 1 = 129` | **19,329** | `75.50 KB` | `37.75 KB` |
| `mlp_color` | `20×128 + 128 = 2,688` | `128×128 + 128 = 16,512` | `128×3 + 3 = 387` | **19,587** | `76.51 KB` | `38.26 KB` |
| `mlp_rotation` | `20×128 + 128 = 2,688` | `128×128 + 128 = 16,512` | `128×4 + 4 = 516` | **19,716** | `77.02 KB` | `38.51 KB` |
| `mlp_scaling` | `20×128 + 128 = 2,688` | `128×128 + 128 = 16,512` | `128×3 + 3 = 387` | **19,587** | `76.51 KB` | `38.26 KB` |
| `mlp_oct` | `48×64 + 64 = 3,136` | `64×64 + 64 = 4,160` | `64×8 + 8 = 520` | **7,816** | `30.53 KB` | `15.27 KB` |
| **Step 3 合计（5 个 MLP）** | `13,888` | `70,208` | `1,939` | **86,035** | **336.07 KB (`0.3282 MB`)** | **168.04 KB (`0.1641 MB`)** |

- 相比 Step 2 临时基线（4 个 12 维输入 MLP，总计 `74,123` 参数 / `289.54 KB` fp32），Step 3 净增 **`+11,912` 参数**（4 个属性 MLP 首层各 `+8×128 = +1,024`，新增 `mlp_oct` 占 `+7,816`）。

---

## 6. 数值稳定性方案

### 6.1 Viewing Distance 零距离保护

- **方案对比**：若使用 `torch.clamp_min(torch.linalg.norm(delta, dim=-1, keepdim=True), eps)`，在 `delta == 0` 处 `torch.linalg.norm` 的导数 $\frac{\Delta}{\|\Delta\|}$ 仍会触发 `0/0 = NaN`（PyTorch 中 `clamp_min` 对内层 `norm` 求导无法消除奇点）。
- **选定方案**：沿用平滑保护 `dist = torch.sqrt(torch.sum(delta * delta, dim=-1, keepdim=True) + eps * eps)`（$\epsilon = 10^{-6}$），`view_dir = delta / dist`。
- **精度与作用范围验证**：
  - $\epsilon$ 仅作用在范数平方根内部，不作为加性偏置污染正常尺度距离；
  - 当真实距离 $d = 0$ 时，`dist = 1e-6`、`view_dir = 0`，对 `xyz` 的反向梯度有限无 `NaN`；
  - 当正常距离 $d \ge 10^{-2}$ 时，绝对误差 $\sqrt{d^2 + 10^{-12}} - d \le 5 \times 10^{-11}$，相对误差 $\le 5 \times 10^{-9}$，远低于 fp32 有效精度（$\approx 1.19 \times 10^{-7}$）。

### 6.2 Rotation 四元数归一化与零范数防御

- **已有代码归一化核查结论**：
  1. 仓库 CUDA 光栅化器（`submodules/diff-gaussian-rasterization.zip` 内 `forward.cu:L129`、`backward.cu:L281` 与 `backward.cu:L340`）均注释掉了 `glm::length(rot)` 与 `dnormvdv(...)`，**CUDA 光栅化器内部不做任何四元数归一化**；
  2. `utils/general_utils.py:78-90` 中的 `build_rotation` 仅在 `compute_cov3D_python=True` 时使用（默认 `False` 不经过该路径）。
  - 因此，Python 侧在进入光栅化器前**必须执行且仅执行一次** L2 归一化，不存在重复归一化冲突。
- **零范数安全归一化实现（`normalize_quaternions_safe`）**：
  Step 2 使用的 `F.normalize(raw_rot, dim=-1, eps=1e-8)` 在 `||raw_rot|| < 1e-8` 时输出模长接近 `0` 而非 `1`，会污染旋转矩阵并触发校验异常。本方案改为：
  ```python
  def normalize_quaternions_safe(raw_rot: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
      norms = torch.linalg.norm(raw_rot, dim=-1, keepdim=True)
      is_degenerate = norms < eps
      fallback = torch.zeros_like(raw_rot)
      fallback[..., 0] = 1.0
      safe_raw = torch.where(is_degenerate, fallback, raw_rot)
      safe_norms = torch.linalg.norm(safe_raw, dim=-1, keepdim=True)
      return safe_raw / safe_norms
  ```
  当 `||raw_rot|| >= eps` 时，严格等价于单位归一化且梯度完全可微；当遇到零向量或近零向量时，安全回退到单位四元数 `[1, 0, 0, 0]` 且 `torch.where` 截断奇异分母分支，确保反向传播无 `NaN`/`Inf`。

### 6.3 Opacity `abs(Tanh)` 机制与防误用设计

- `mlp_opacity` 末层输出 `Tanh`（值域 `(-1, 1)`），外部取 `torch.abs`（值域 `[0, 1)`）。
- 严格禁止迁移 HAC++ 的 `raw_opacity > 0.0` 负值剔除机制；也严格禁止在训练中把 ADC 剪枝阈值 $\tau_o = 0.005$ 传入 `opacity_threshold`。
- 默认 `opacity_threshold = 0.0`（仅过滤绝对静止的 `0.0`，配合光栅化器 `forward.cu:L430-431` 的 `alpha < 1/255` 自动像素裁剪）；同时保留 `opacity_threshold < 0`（如 `-1.0`）时全量 `M_act == M` 透传的能力，并在返回字典中始终提供全体 $M$ 个点的 `opacity_all` 供后续 $\mathcal{L}_o$ 与 ADC 使用。

### 6.4 Scaling Controller 与上下溢防护

- 经 Step 2 核查，`SmolGaussianModel._scaling_controller` 存储为 **log-space 参数**（`create_from_pcd` 中用 `log(sqrt(dist2))` 初始化），通过只读属性 `get_scaling_controller` 调用 `torch.exp(...)` 激活为正数上界 $\mathbf{s} > 0$。
- 解码端严格使用 `pc.get_scaling_controller` 与 `torch.sigmoid(mlp_scaling(f*))` 相乘，严禁使用 `_scaling_controller` 原始对数值直接乘以 `sigmoid`。
- 为避免极端负调制下 fp32 下溢为 `0.0` 引发校验崩溃，并消除训练期每步 9 次 `.item()` GPU 同步瓶颈：将 `render_smol` 的 `validate_inputs` 默认值改为 `False`（训练关闭，单测显式设 `True`），并在 `_validate_rasterizer_inputs` 中将尺度非负性断言与严格正值测试解耦或使用 `scales >= 0.0`（单测仍显式断言正常工况 `scales > 0` 且 `scales <= s_ctrl`）。

---

## 7. 位置编码占位方案

| 对比维度 | 模式 A：`octree_code`（正式接口模式） | 模式 B：`zero_placeholder`（Step 3 正式训练默认模式） |
| :--- | :--- | :--- |
| 调用参数 | `pos_encoding_mode="octree_code"`, `octree_code=<Tensor>` | `pos_encoding_mode="zero_placeholder"`, `octree_code=None` |
| 输入要求 | `octree_code` 形状 `[N, 48]`（自动随 `visible_mask` 切片）或 `[M, 48]`，取值 `{0, 1}` 浮点/整数转 `float32` | 不接受 `octree_code`（若非 `None` 直接抛 `ValueError` 防误用） |
| 计算路径 | `octree_embedding = pc.encode_octree_code(octree_code_vis)`（即走 `self.mlp_oct`） | 直接构造 `torch.zeros((M, pc.octree_embedding_dim), dtype=feat.dtype, device=feat.device)`，**绕过 `mlp_oct`** |
| 数学差异说明 | 真实位置编码分支 | 若误将全零 `octree_code` 送入带 bias 的 `mlp_oct`，输出为 $W_3\mathrm{ReLU}(W_2\mathrm{ReLU}(b_1)+b_2)+b_3 \ne \mathbf{0}$，不等价于零位置特征且会无意义更新 `mlp_oct`；故必须显式绕过 |
| 梯度与优化器行为 | `mlp_oct` 权重接收梯度并随 `Adam` 更新（`lr=0.008`） | `mlp_oct` 不在计算图中，`.grad` 为 `None`，`Adam.step()` 自动跳过（权重保持冻结初始化状态） |
| 适用场景 | `MLP_oct` 单元测试、端到端含位置编码梯度测试、Step 4 接入真实 Morton Code | Step 3 真实场景正式训练与渲染验证（无真实 Octree 时的合法占位） |

---

## 8. 文件级修改计划（接口、模块归属、Optimizer 与 Checkpoint）

### 8.1 模块归属与零修改保护边界

- **零修改保护边界**：[scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py)、[gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py)、`submodules/*`、`utils/*`、[scene/cameras.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/cameras.py)、[scene/dataset_readers.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/dataset_readers.py)。
- **架构归属决策**：
  - 5 个 MLP（`mlp_opacity`, `mlp_color`, `mlp_rotation`, `mlp_scaling`, `mlp_oct`）全部定义在 `SmolGaussianModel`（[scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py)）中，复用 `_build_decoder_mlp`。
  - Viewing Information、位置编码模式分流、`augmented_feature` 构建与属性后处理集中在 [gaussian_renderer/smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) 的 `compute_view_features`、`build_augmented_feature`、`normalize_quaternions_safe` 与 `decode_abstract_gaussians` 中，`render_smol` 调用 `decode_abstract_gaussians` 后驱动 `GaussianRasterizer`。

### 8.2 分文件修改明细

| 序号 | 文件路径 | 修改符号 / 方法 | 目标修改内容 |
| :--- | :--- | :--- | :--- |
| 1 | `arguments/__init__.py` | `ModelParams.__init__`, `OptimizationParams.__init__` | `ModelParams`：设置 `smol_octree_depth = 16`、`smol_octree_embedding_dim = 8`、`smol_octree_hidden_dim = 64`、`smol_pos_encoding_mode = "zero_placeholder"`、`smol_validate_inputs = False`（移除或将 `smol_pos_enc_dim` 同步默认 `8` 以兼容）；<br>`OptimizationParams`：新增 `smol_mlp_oct_lr_init = 0.008`、`smol_mlp_oct_lr_final = 0.008`。保持默认 `representation = "hac"` 不变。 |
| 2 | `scene/smol_gaussian_model.py` | `SmolGaussianModel.__init__`, `_init_decoder_mlps`, `MLP_ATTR_NAMES` | 新增 `octree_depth=16`, `octree_embedding_dim=8`, `octree_hidden_dim=64`（若显式传入兼容参数 `pos_enc_dim` 则映射同步并校验非负）；自动推导 `octree_code_dim = 3 * octree_depth` 与 `augmented_feature_dim = feat_dim + 4 + octree_embedding_dim`；`_init_decoder_mlps` 构造全部 5 个 MLP（`mlp_oct`: `48 -> 64 -> 64 -> 8`, ReLU/None）；新增 `get_octree_mlp` 属性与 `encode_octree_code(octree_code)` 方法。 |
| 3 | `scene/smol_gaussian_model.py` | `_build_lr_configs`, `training_setup`, `verify_optimizer_registration`, `capture`, `restore`, `save/load_mlp_checkpoints`, `save_ply` | Optimizer 扩展至 **8 个参数组**（新增 `"mlp_oct"`，LR 恒为 `0.008`）；`FORMAT_VERSION` 升级为 `3`，保存/加载 `octree_depth`、`octree_embedding_dim`、`octree_hidden_dim` 及 `mlp_oct.state_dict()` 并校验配置一致性（拒绝版本不匹配文件）；新增 `save_ply(self, path)` 代理至 `save_abstract_ply(path)` 兼容 `Scene.save`。 |
| 4 | `gaussian_renderer/smol_renderer.py` | `normalize_quaternions_safe`, `build_augmented_feature`, `decode_abstract_gaussians`, `render_smol` | 新增 `normalize_quaternions_safe` 与 `build_augmented_feature`；更新 `decode_abstract_gaussians` 与 `render_smol` 签名，支持 `pos_encoding_mode="zero_placeholder"`、`octree_code=None`、`octree_embedding=None`、`validate_inputs=False`；返回字典补充 `raw_rotations`, `opacity_all`, `pos_encoding_mode`, `used_mlp_oct`。 |
| 5 | `scene/__init__.py` | `Scene.__init__`, `Scene.save` | 类型注解兼容 `Union[GaussianModel, SmolGaussianModel]`；确认 `Scene.save` 统一通过 `save_ply` + `save_mlp_checkpoints` 保存，不破坏 HAC++。 |
| 6 | `train.py` | `training`, `training_report`, `render_sets`, `render_set` | 当 `dataset.representation == "smol"` 时：① 实例化 `SmolGaussianModel` 并分发 `render_smol` / `prefilter_abstract_gaussians`；② 启动打印 Step 3 临时零位置特征占位及未启用模块提示；③ 损失函数用 `(1 - lambda_dssim) * Ll1 + lambda_dssim * ssim_loss`；④ 跳过 `update_anchor_bound`、`training_statis`、`adjust_anchor`、`bit_per_param` 与 `run_codec`；⑤ 日志记录 `num_abstract` 与 `num_rendered`。默认 `--representation hac` 路径保持零改动等效。 |
| 7 | `tests/test_smol_decoders.py`（新增）及 `tests/test_smol_representation.py`, `tests/test_smol_renderer.py` | Step 3 专项单测与适配旧断言 | 新增 Step 3 完整单测套件；同步更新 Step 2 测试中受 `pos_enc_dim: 0 -> 8`、MLP 数量 `4 -> 5`、`FORMAT_VERSION: 2 -> 3` 影响的既有断言。 |

---

## 9. 单元测试和集成测试计划

1. **配置与参数量校验测试**（`test_smol_decoders.py`）：
   - 验证默认 `octree_depth=16 -> octree_code_dim=48`、`octree_embedding_dim=8`、`augmented_feature_dim=20`；自定义 `feat_dim=16, octree_depth=12` 时动态推导为 `octree_code_dim=36`、`augmented_feature_dim=28`。
   - 精确统计 5 个 MLP 的 `numel()`，断言分别为 `19329 / 19587 / 19716 / 19587 / 7816`（共 `86035` 参数）。
2. **`MLP_oct` 独立单元与梯度测试**：
   - 使用人工构造的 `[M, 48]` 二进制 `{0.0, 1.0}` 张量输入 `mlp_oct` / `encode_octree_code`，检查输出 Shape 为 `[M, 8]`、无输出激活截断（可产生正负实数值）、不同二进制编码输出不恒等、反向传播后 `mlp_oct` 全部 6 个权重/偏置梯度有限且范数大于 0。
3. **双模式位置编码与隔离测试**：
   - `zero_placeholder` 模式：确认 `used_mlp_oct == False`，拼入的末尾 8 维严格全零，`loss.backward()` 后 `mlp_oct` 所有参数 `.grad is None`，`optimizer.step()` 后 `mlp_oct` 权重零变化；且在该模式下传入 `octree_code` 会抛出 `ValueError`。
   - `octree_code` 模式：传入 `[N, 48]` 二进制编码并搭配 `visible_mask` 切片验证 `used_mlp_oct == True`，反向传播后 `mlp_oct`、4 个属性 MLP、`_xyz`、`_feature`、`_scaling_controller` 均收到有限非零梯度；未传 `octree_code` 时抛出 `ValueError`。
4. **核心公式与数值稳定性测试**：
   - **Direction**：验证 `Camera - Gaussian` 方向符号，及 `xyz == camera_center` 时前向/反向无 `NaN/Inf`。
   - **Opacity**：构造使 `raw_opacity < 0` 的特征/偏置，验证 `opacity_all = abs(raw_opacity) > 0`、不被过滤、正常光栅化并回传非零梯度至 `mlp_opacity` 与 `_feature`。
   - **Scaling**：验证 `mlp_scaling` 末层无 `Sigmoid`、`scales == get_scaling_controller * sigmoid(raw)` 且严格处于 `(0, s_ctrl)`。
   - **Rotation**：验证 `normalize_quaternions_safe` 对常规向量输出单位长度 `1.0`、对全零 `[0, 0, 0, 0]` 回退到 `[1, 0, 0, 0]` 且梯度有限无 `NaN`。
5. **Optimizer、LR 调度与序列化往返测试**：
   - 验证 8 个优化器参数组完整注册、`mlp_oct` 学习率在 `step=0 / 15000 / 30000` 均恒为 `0.008`；
   - 验证 `capture/restore`、`save/load_mlp_checkpoints`、`save_ply/load_abstract_ply` 往返误差 `< 1e-6`，且拒绝 `FORMAT_VERSION=2` 与 HAC++ 检查点。
6. **端到端 GPU 集成与 HAC++ 零回归测试**：
   - 运行多步 `render_smol` 优化确认 loss 单调下降；使用合成数据集目录通过命令行/调用入口验证 `train.py --representation smol` 训练+保存+重载渲染无报错；验证默认 `--representation hac` 仍能正常初始化与前向运行。

---

## 10. 所有论文未明确的工程假设

> 以下全部为 Smol-GS v3 原文未明写、在本次设计与实现中采用的工程选择，均不声称为论文原生规定：

1. **Table A6 `Layers = 3` 的层数定义**：解释为 **3 个 `nn.Linear` 层（2 个隐藏层：`in -> H -> H -> out`）**，而非 1 个隐藏层（2 个 `Linear`）；通过 `mlp_num_layers` 参数保留可配性。
2. **Augmented Feature 拼接次序**：正文 Eq. (2) 为 `[f, view_dir, view_dist, mlp_oct(f_oct)]`，App. A.4 正文叙述提及 `(f, oct, view_dir, dist)`；实现严格锁定 Eq. (2) 顺序。
3. **`scaling_controller` 存储空间**：论文仅写 $\mathbf{s} \in \mathbb{R}^3$，未说明优化器存储空间；沿用 3DGS 惯例以 log-space 存储 `_scaling_controller` 并经 `torch.exp` 激活保证 $\mathbf{s} > 0$。
4. **`octree_code` 数值映射**：Sec. 3.2 定义 $\mathbf{f}_{oct} \in \{0, 1\}^{3R}$，未说明送入 `MLP_oct` 时是 `{0.0, 1.0}` 还是 `{-1.0, +1.0}`；按字面 `{0.0, 1.0}` (`float32`) 输入处理。
5. **Viewing Distance 零点平滑项**：Eq. (2) 未写除零保护；采用 $\sqrt{\|\Delta\|_2^2 + \epsilon^2}$（$\epsilon = 10^{-6}$）保证零距离可微。
6. **Rotation 零范数防御**：Eq. (3)–(4) 未涉及退化零向量四元数；在归一化中引入 `norms < 1e-8` 回退至 `[1, 0, 0, 0]` 的安全分支。
7. **Opacity 前向过滤阈值与训练阶段占位**：论文未明写前向是否按正阈值过滤（`tau_o = 0.005` 仅用于 ADC 剪枝），本设计默认 `opacity_threshold = 0.0`（保留全量正绝对值透明度送入光栅化器）；同时 Step 3 正式训练在真实八叉树编码（Step 4）接入前使用显式 8 维全零 `octree_embedding` 占位。
8. **坐标学习率尺度缩放与参数初始化细节**：Table A5 中 $\mathbf{x}$ 学习率 `0.0002 -> 1e-5` 默认不乘 `spatial_lr_scale`（保留开关）；`_feature` 用零均值高斯 `N(0, 0.01^2)` 初始化；5 个 MLP 沿用 PyTorch 默认 Kaiming Uniform 初始化。
