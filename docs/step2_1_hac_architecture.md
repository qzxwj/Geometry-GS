# Step 2.1：HAC++ Anchor-Offset 架构源码审计报告

> 审计范围：仅针对当前本地仓库源码进行静态分析，未修改任何业务代码。

---

## 0. 仓库基线与主要配置参数

### 0.1 Git 基线与工作区状态

- **Git Commit**：`46e3c4f4e2b99f98fc9d3da3f235b63aea8504f0`（短哈希 `46e3c4f`）
- **当前分支**：`main`（追踪 `origin/main`）
- **Remote URL**：`https://github.com/qzxwj/Geometry-GS.git`
- **工作区状态**（审计前）：`nothing to commit, working tree clean`

### 0.2 核心默认配置参数

1. **`ModelParams`**（`arguments/__init__.py:47-71`）：
   - `sh_degree = 3`（实际渲染通过 `color_mlp` 预计算 RGB，`shs=None`，该参数未用于球谐计算）
   - `feat_dim = 50`（本文记为 $C$）
   - `n_offsets = 10`（本文记为 $K$；`GaussianModel.__init__` 签名默认值在 `scene/gaussian_model.py:239` 为 `5`，但在 `train.py:87, 423` 中显式传入 `dataset.n_offsets = 10`）
   - `voxel_size = 0.001`（若 `<= 0` 则在 `create_from_pcd` 中用点云 1-NN 距离中位数自适应初始化）
   - `update_depth = 3`、`update_init_factor = 16`、`update_hierachy_factor = 4`
   - `use_feat_bank = False`、`eval = True`、`lod = 0`

2. **`PipelineParams`**（`arguments/__init__.py:73-78`）：
   - `convert_SHs_python = False`、`compute_cov3D_python = False`、`debug = False`

3. **`OptimizationParams`**（`arguments/__init__.py:80-156`）：
   - `iterations = 30_000`、`lambda_dssim = 0.2`、`percent_dense = 0.01`
   - Anchor 与 Offset 学习率：`position_lr_init = 0.0`、`position_lr_final = 0.0`、`offset_lr_init = 0.01` → `0.0001`、`mask_lr_init = 0.01` → `0.0001`、`feature_lr = 0.0075`、`opacity_lr = 0.02`、`scaling_lr = 0.007`、`rotation_lr = 0.002`
   - 网络模块学习率：`mlp_opacity_lr = 0.002` → `2e-5`、`mlp_cov_lr = 0.004` → `0.004`、`mlp_color_lr = 0.008` → `5e-5`、`mlp_featurebank_lr = 0.01` → `1e-5`、`encoding_xyz_lr = 0.005` → `1e-5`（`delay_mult = 0.33`）、`mlp_grid_lr = 0.005` → `1e-5`、`mlp_deform_lr = 0.005` → `5e-4`；`mlp_hyp_lr_*` 定义了参数但未在 `GaussianModel` 中使用
   - 致密化与剪枝：`start_stat = 500`、`update_from = 1500`、`update_interval = 100`、`update_until = 15_000`、`min_opacity = 0.005`、`success_threshold = 0.8`、`densify_grad_threshold = 0.0002`

4. **`train.py` CLI 默认参数**（`train.py:46, 576-586`）：
   - `test_iterations = [30_000]`、`save_iterations = [30_000]`、`checkpoint_iterations = []`
   - `log2 = 13`、`log2_2D = 15`、`n_features = 4`（覆盖 `GaussianModel.__init__` 默认值 `2`）、`lmbda = 0.001`
   - 全局开关 `run_codec = True`（`train.py:46`）

5. **数据集运行脚本覆盖项**（`run_shell_*.py`）：
   - `run_shell_blender.py`：`voxel_size=0.001`, `update_init_factor=4`, `lmbda=0.001`, `mask_lr_final=0.00008`
   - `run_shell_bungee.py`：`lod=30`, `voxel_size=0`, `update_init_factor=128`, `lmbda=0.004`
   - `run_shell_db.py`：`voxel_size=0.005`, `update_init_factor=16`, `lmbda=0.004`
   - `run_shell_mip360.py`：`voxel_size=0.001`, `update_init_factor=16`, `lmbda=0.004`
   - `run_shell_tnt.py`：`voxel_size=0.01`, `update_init_factor=16`, `lmbda=0.004`

### 0.3 符号约定

- $N$：Anchor 总数量
- $K$：每个 Anchor 对应的 Offset 数量（`n_offsets`，默认 `10`）
- $C$：Anchor 特征维度（`feat_dim`，默认 `50`）
- $N_{\text{vis}}$：视锥可见 Anchor 数量（`visible_mask.sum()`）
- $M$：通过 `neural_opacity > 0.0` 过滤后的候选 Gaussian 数量（`mask.sum()`）
- $M'$：评估阶段进一步通过 `binary_grid_masks` 过滤后的最终渲染 Gaussian 数量

---

## 1. HAC++ Gaussian 参数表

所有参数均定义于 `scene/gaussian_model.py` 的 `GaussianModel` 类中。

### 1.1 Anchor / Offset 级可学习参数（`nn.Parameter`）

| 成员变量 | 源码行号 | 数学含义 | Tensor Shape | 初始化方式 | `requires_grad` | Optimizer 管理 | 参与前向计算 | 参与压缩 | 存储位置（Checkpoint / PLY） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `_anchor` | L285, 584 | Anchor 3D 中心坐标 $a$ | `[N, 3]` | `voxelize_sample` 体素去重后点云坐标 | 初始化时 `True` | 是（组名 `"anchor"`，但默认 `lr=0.0` 冻结） | `get_anchor` 做体素网格 STE 量化后用于 `prefilter_voxel`、Hash Grid、视角方向/距离、中心生成 | 是（Morton 排序 + GPCC `compress_gpcc`） | PLY (`x, y, z`)；`capture()` |
| `_offset` | L286, 585 | 每个 Anchor 下 $K$ 个局部偏移 $o$ | `[N, K, 3]` | 全 `0` 张量 | `True` | 是（组名 `"offset"`，指数衰减 LR） | 加噪/量化后经 `grid_scaling[:, :3]` 缩放并与 `anchor` 相加得 Gaussian 中心 | 是（`mlp_grid` 条件高斯算术编码，仅编码 `mask==1` 项） | PLY (`f_offset_0`..`f_offset_{3K-1}`，经 `transpose(1,2)` 展平)；`capture()` |
| `_mask` | L287, 586 | 可学习 Offset 二值剪枝掩码 logits | `[N, K+1, 1]` | 全 `1` 张量（注意第二维为 `K+1`） | `True` | 是（组名 `"mask"`，指数衰减 LR） | `get_mask` 取 `[:, :10, :]` 经 `sigmoid > 0.01` STE 二值化；训练期乘法门控 `opacity`/`scaling`，评估期硬过滤 | 是（`encoder(_mask)` 二值算术编码至 `masks.b`） | PLY (`f_mask_0`..`f_mask_K`，经 `transpose(1,2)` 展平)；`capture()` |
| `_anchor_feat` | L288, 587 | Anchor 隐式局部特征 $f$ | `[N, C]` | 全 `0` 张量 | `True` | 是（组名 `"anchor_feat"`，恒定 `feature_lr=0.0075`） | 加噪/量化及可选 `mlp_feature_bank` 后输入三大属性 MLP | 是（`mlp_grid` + `mlp_deform` 混合高斯算术编码） | PLY (`f_anchor_feat_0`..`f_anchor_feat_{C-1}`)；**未存入 `capture()`** |
| `_scaling` | L292, 588 | 对数空间双用途 6 维尺度参数（前 3 维控制 offset 范围，后 3 维控制渲染 Gaussian 基尺度） | `[N, 6]` | `log(sqrt(clamp_min(distCUDA2, 1e-7)))` 重复 6 次；新增 Anchor 为 `log(cur_size)` | `True` | 是（组名 `"scaling"`，恒定 `scaling_lr=0.007`） | `get_scaling = exp(_scaling)`（`decoded_version=True` 直接返回）；`[:, :3]` 用于 `prefilter_voxel` 和缩放 offset，`[:, 3:]` 乘 `sigmoid(scale_rot[:, :3])` | 是（`mlp_grid` 条件高斯算术编码） | PLY (`scale_0`..`scale_5`)；`capture()` |
| `_rotation` | L293, 589 | 遗留 Anchor 单位四元数 | `[N, 4]` | `[1, 0, 0, 0]` | `create_from_pcd` 中 `False`；PLY 加载/增删后变 `True` | 是（组名 `"rotation"`，恒定 `rotation_lr=0.002`） | 仅在 `prefilter_voxel`（L333, 338）及未使用的 `get_covariance`（L545）读取，无梯度回传 | **否**（`conduct_decoding` 后长度可能与 `N` 不一致） | PLY (`rot_0`..`rot_3`，`save_ply` 用 `[:N]` 截断)；`capture()` |
| `_opacity` | L294, 590 | 遗留 Anchor 不透明度标量 | `[N, 1]` | `inverse_sigmoid(0.1)` | `create_from_pcd` 中 `False`；PLY 加载/增删后变 `True` | 是（组名 `"opacity"`，恒定 `opacity_lr=0.02`） | **完全不参与任何前向计算与损失** | **否** | PLY (`opacity`，`save_ply` 用 `[:N]` 截断)；`capture()` |

### 1.2 非参数状态张量与边界缓存

| 成员变量 | 源码行号 | 数学含义 | Tensor Shape | 初始化与更新 | 存储位置 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `opacity_accum` | L290, 597 | 每个 Anchor 下正不透明度累计值 | `[N, 1]` | `training_setup` 全 0 初始化；`training_statis` 按 `anchor_visible_mask` 累加；`adjust_anchor` 重置/裁剪；`update_until` 时 `del` | 不存 |
| `anchor_demon` | L300, 601 | 每个 Anchor 被视锥命中的步数计数 | `[N, 1]` | `training_setup` 全 0 初始化；`training_statis` 加 1；`adjust_anchor` 重置/裁剪（注：`update_until` 未删除） | 不存 |
| `offset_gradient_accum` | L297, 599 | 每个 Offset 对应的 2D 屏幕均值梯度范数累计 | `[N*K, 1]` | `training_setup` 全 0 初始化；`training_statis` 经两级 mask 累加；`adjust_anchor` 扩容/裁剪；`update_until` 时 `del` | 不存 |
| `offset_denom` | L298, 600 | 每个 Offset 参与有效光栅化渲染的步数计数 | `[N*K, 1]` | 同上；`update_until` 时 `del` | 不存 |
| `max_radii2D` | L295, 591 | 遗留 3DGS 最大 2D 半径缓冲 | `[N]` | 全 0 初始化并在 `adjust_anchor` L1065 重置，源码中从未写入有效半径 | 存入 `capture()` |
| `x_bound_min`, `x_bound_max` | L271-272, 514-523 | Anchor 坐标全局包围盒（向边界外扩 20%） | `[1, 3]` | `train.py:99` 初始化与 `step==10000` 更新 | 编解码时存为 `x_bound_min.pkl` / `x_bound_max.pkl`，**未存 `checkpoint.pth`** |

### 1.3 神经网络与熵模型子模块（`nn.Module`）

| 子模块 | 类 / 结构定义 | 源码行号 | 输入 Shape → 输出 Shape | 激活 / 量化特性 | Optimizer 组名与调度 | Checkpoint |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `encoding_xyz` | `mix_3D2D_encoding`（默认）或 `GridEncoder` | L48-114, 307-329 | `[N, 3]` → `[N, D_hash]` | `n_features=4` 时 3D 12 层 + 3×2D 4 层，共 96 维；`ste_binary=True` 量化到 `{-1, +1}` | `"encoding_xyz"`，指数衰减（`delay_mult=0.33`） | `checkpoint.pth` + `hash.b` |
| `mlp_opacity` | 2 层 MLP + `Tanh` | L348-353 | `[N_vis, C+4]` → `[N_vis, K]` | 输出范围 `[-1, 1]` | `"mlp_opacity"`，指数衰减 | `checkpoint.pth` |
| `mlp_cov` | 2 层线性 MLP（无输出激活） | L355-360 | `[N_vis, C+4]` → `[N_vis, 7*K]` | 前 `3` 维经 `sigmoid`，后 `4` 维经 `L2` 归一化 | `"mlp_cov"`，恒定 `0.004` | `checkpoint.pth` |
| `mlp_color` | 2 层 MLP + `Sigmoid` | L362-367 | `[N_vis, C+4]` → `[N_vis, 3*K]` | 输出范围 `(0, 1)` | `"mlp_color"`，指数衰减 | `checkpoint.pth` |
| `mlp_grid` | 2 层 ReLU MLP | L369-373 | `[N, D_hash]` → `[N, 3C + 12 + 6K + 3]` | 预测上下文分布均值、尺度、混合权重与自适应步长调整量 | `"mlp_grid"`，指数衰减 | `checkpoint.pth` |
| `mlp_deform` | `Channel_CTX_fea` / `Channel_CTX_fea_tiny` | L116-219, 375-379 | `feat_q [N, 50]` + `mean_scale [N, 150]` → 3 个 `[N, 50]` | **硬编码 `feat_dim=50` 分 5 组每组 10 维通道自回归** | `"mlp_deform"`，指数衰减 | `checkpoint.pth` |
| `mlp_feature_bank` | 2 层 MLP + `Softmax`（默认关闭） | L338-344 | `[N_vis, 4]` → `[N_vis, 3]` | 与 `feat[:, ::4]` 多尺度加权（要求 `C % 4 == 0`） | `"mlp_featurebank"` | `checkpoint.pth`（若启用） |
| `entropy_gaussian`, `EG_mix_prob_2` | `Entropy_gaussian`, `Entropy_gaussian_mix_prob_2` | L381-382; `entropy_models.py:30-86` | 量化值与分布参数 → bits | 无可学习参数，通过正态 CDF 差分与 `Low_bound` 计算比特数 | 不在 Optimizer | 无需存储 |

---

## 2. 完整前向计算数据流与逐步骤数学定义

追踪路径：`train.py:149-158` → `gaussian_renderer/__init__.py:prefilter_voxel`（L287-342）→ `render`（L212-284）→ `generate_neural_gaussians`（L25-209）→ `GaussianRasterizer.forward`。

### 2.1 前向计算数据流图

```mermaid
flowchart TD
    A["GaussianModel 参数: _anchor [N,3], _anchor_feat [N,C], _offset [N,K,3], _scaling [N,6], _mask [N,K+1,1]"] --> B["get_anchor 体素 STE 量化 [N,3]"]
    B --> C["prefilter_voxel: rasterizer.visible_filter 视锥筛选 -> visible_mask [N]"]
    A --> C
    C --> D["可见切片: anchor [N_vis,3], feat [N_vis,C], grid_offsets [N_vis,K,3], grid_scaling [N_vis,6], binary_grid_masks [N_vis,K,1]"]
    D --> E{"训练阶段 / 解码状态判断"}
    E -- "train step <= 3000" --> F["不加噪, bit_per_param=None"]
    E -- "train 3000 < step <= 10000" --> G["固定步长 U(-0.5,0.5)*Q 加噪"]
    E -- "train step > 10000" --> H["渲染分支: calc_interp_feat + mlp_grid 自适应步长加噪"]
    E -- "train step > 10000 (并行5%)" --> I["熵率分支: 全体 Anchor 随机 5% 采样 -> mlp_grid + mlp_deform -> bit_per_param"]
    E -- "eval & not decoded_version" --> J["calc_interp_feat + mlp_grid + STE_multistep 量化"]
    E -- "eval & decoded_version" --> K["pass (直接用解码张量)"]
    F & G & H & J & K --> L["相机方向与距离: ob_view [N_vis,3], ob_dist [N_vis,1] -> cat_local_view [N_vis,C+4]"]
    L --> M["mlp_opacity -> reshape [N_vis*K,1] -> mask = neural_opacity > 0 -> [M,1]"]
    L --> N["mlp_color -> reshape [N_vis*K,3]"]
    L --> O["mlp_cov -> reshape [N_vis*K,7]"]
    D --> P["einops.repeat([grid_scaling, anchor]) -> [N_vis*K,9]; grid_offsets.view -> [N_vis*K,3]"]
    M & N & O & P --> Q["concatenated_all[mask] -> split得 [M,6], [M,3], [M,3], [M,7], [M,3]"]
    Q --> R["缩放/归一化/中心偏移 -> xyz [M,3], color [M,3], opacity [M,1], scaling [M,3], rot [M,4]"]
    R --> S{"is_training ?"}
    S -- "True (软门控)" --> T["opacity *= binary_mask[mask]; scaling *= binary_mask[mask] (保持长度 M)"]
    S -- "False (硬过滤)" --> U["按 the_mask = binary_mask[mask].bool() 索引缩减至 M'"]
    T & U --> V["GaussianRasterizer -> rendered_image [3,H,W], radii [M 或 M']"]
```

### 2.2 逐步骤数学定义与输入输出

#### 步骤 1：Anchor 可见性筛选（`prefilter_voxel`，`gaussian_renderer/__init__.py:287-342`；`get_anchor`，`scene/gaussian_model.py:506-511`）

- 当 `decoded_version == False` 时，Anchor 中心坐标通过体素大小 $v = \text{voxel\_size}$ 做直通估计器量化：
  $$a = \text{sg}\left(\text{round}\left(\frac{\_anchor}{v}\right)\cdot v\right) + \left(\_anchor - \text{sg}(\_anchor)\right) \in \mathbb{R}^{N \times 3}$$
  其中 $\text{sg}(\cdot)$ 表示 `.detach()`。
- 默认 `compute_cov3D_python=False` 时，将 `means3D = a`、`scales = get_scaling[:, :3]`（即 $\exp(\_scaling[:, :3])$）、`rotations = get_rotation`（即 $\_rotation / \|\_rotation\|_2$）传入 `rasterizer.visible_filter`，返回屏幕半径 `radii_pure` (`[N]`)，得到布尔掩码 `visible_mask = (radii_pure > 0)` (`[N]`)。
- 在 `generate_neural_gaussians` L33-37 中对 Anchor 级张量进行索引切片，将点数从 $N$ 筛减为 $N_{\text{vis}}$：
  - `anchor`: `[N_vis, 3]`，`feat`: `[N_vis, C]`，`grid_offsets`: `[N_vis, K, 3]`，`grid_scaling`: `[N_vis, 6]`，`binary_grid_masks`: `[N_vis, K, 1]`。

#### 步骤 2：Hash Grid 特征提取与上下文预测（`calc_interp_feat`，`scene/gaussian_model.py:525-531`；`generate_neural_gaussians` L59-62, 80-83, 123-125）

- 坐标归一化至 $[0, 1]^3$：
  $$x_{\text{norm}} = \frac{a - x_{\text{bound\_min}}}{x_{\text{bound\_max}} - x_{\text{bound\_min}}}$$
- 通过 `encoding_xyz(x_norm)` 查询多分辨率 3D 与三平面 2D 二值 Hash Grid（当 `ste_binary=True` 时，表项经 `STE_binary` 量化为 $\{-1, +1\}$），拼接输出 $h \in \mathbb{R}^{N_{\text{vis}} \times D_{\text{hash}}}$（默认 `n_features=4` 时 $D_{\text{hash}} = 4 \times 12 + 3 \times 4 \times 4 = 96$）。
- 送入 `mlp_grid(h)` 后按通道 `[C, C, C, 6, 6, 3K, 3K, 1, 1, 1]` 切分为 10 组输出：`mean, scale, prob, mean_scaling, scale_scaling, mean_offsets, scale_offsets, Q_feat_adj, Q_scaling_adj, Q_offsets_adj`。

#### 步骤 3：Anchor 特征/尺度/偏移量化与熵率分支（`generate_neural_gaussians` L43-139）

基础量化步长为 $Q_{\text{feat}}^0 = 1$、$Q_{\text{scaling}}^0 = 0.001$、$Q_{\text{offsets}}^0 = 0.2$：

1. **训练早期（`is_training & step <= 3000`）**：不注入量化噪声、不查 Hash Grid，`bit_per_param = None`。
2. **训练中期（`is_training & 3000 < step <= 10000`）**：使用固定步长对可见 Anchor 注入均匀分布量化近似噪声 $u \sim \mathcal{U}(-0.5, 0.5)$：
   $$\tilde{x} = x + u \odot Q^0, \quad x \in \{\text{feat}, \text{grid\_scaling}, \text{grid\_offsets}\}$$
3. **边界更新（`step == 10000`）**：触发 `pc.update_anchor_bound()`（L53-54）。
4. **训练后期（`is_training & step > 10000`）**：
   - **渲染支路**（仅针对 `visible_mask` 筛选后的 $N_{\text{vis}}$ 个 Anchor）：用自适应步长因子调节：
     $$Q_* = Q_*^0 \odot \left(1 + \tanh(Q_{*,\text{adj}})\right)$$
     其中 `Q_feat`、`Q_scaling` 形状为 `[N_vis, 1]`，`Q_offsets` 通过 `.unsqueeze(1)` 变为 `[N_vis, 1, 1]` 广播至 `[N_vis, K, 3]`，随后注入均匀噪声。
   - **熵率估计支路**（针对全体 $N$ 个 Anchor 以 5% 概率随机采样 `choose_idx`，设样本数为 $N_{\text{ch}}$）：
     - 先将 `Q_*_adj` `.repeat` 至对应参数通道维度，得到 `Q_feat` `[N_ch, C]`、`Q_scaling` `[N_ch, 6]`、`Q_offsets` `[N_ch, K, 3]`，并注入噪声。
     - 对 `feat_chosen`，经 `mlp_deform` 预测通道自回归第二高斯成分 `(mean_adj, scale_adj, prob_adj)` 及 `probs = softmax([prob, prob_adj], dim=-1)`，通过 `EG_mix_prob_2` 算得比特数，并乘以 Anchor 存在掩码 `mask_anchor_chosen`（`[N_ch, 1]`）。
     - 对 `grid_scaling_chosen`，经单高斯熵模型 `entropy_gaussian` 算得比特数并乘 `mask_anchor_chosen`。
     - 对 `grid_offsets_chosen`（reshape 为 `[N_ch, 3K]`），经 `entropy_gaussian` 算得比特数并乘以 `mask_anchor_chosen * binary_grid_masks_chosen`（`[N_ch, 3K]`）。
     - 汇总 `bit_per_param = (sum(bit_feat) + sum(bit_scaling) + sum(bit_offsets)) / (numel(bit_feat) + numel(bit_scaling) + numel(bit_offsets))`。
5. **评估阶段未解码（`not is_training & not pc.decoded_version`）**：查询 Hash Grid 与 `mlp_grid` 得到自适应 $Q_*$，对 `feat`、`grid_scaling`、`grid_offsets` 执行 `STE_multistep` 确定性四舍五入量化并 `.detach()`，计入 `time_sub`。
6. **评估阶段已解码（`not is_training & pc.decoded_version`）**：直接跳过（L138-139 `pass`）。

#### 步骤 4：相机方向及距离计算与 Feature Bank（`generate_neural_gaussians` L141-158）

- 设相机光心为 $c_{\text{cam}} = \text{viewpoint\_camera.camera\_center} \in \mathbb{R}^3$：
  $$d = a_{\text{vis}} - c_{\text{cam}} \in \mathbb{R}^{N_{\text{vis}} \times 3}, \quad \text{ob\_dist} = \|d\|_2 \in \mathbb{R}^{N_{\text{vis}} \times 1}, \quad \text{ob\_view} = \frac{d}{\text{ob\_dist}} \in \mathbb{R}^{N_{\text{vis}} \times 3}$$
- 若 `use_feat_bank=True`（默认 `False`）：将 `[ob_view, ob_dist]` 输入 `mlp_feature_bank` 得 `[N_vis, 1, 3]` 权重，对 `feat` 按步长 `4, 2, 1` 下采样并重复加权（注：该切片硬编码隐含 `C % 4 == 0`，默认 `C=50` 时不兼容）。
- 拼接为视角条件输入：`cat_local_view = cat([feat, ob_view, ob_dist], dim=1)`，形状 `[N_vis, C+4]`。

#### 步骤 5：Opacity MLP 与候选过滤（`generate_neural_gaussians` L160-166）

- $\alpha_{\text{raw}} = \text{mlp\_opacity}(\text{cat\_local\_view}) \in [-1, 1]^{N_{\text{vis}} \times K}$，reshape 为 `[N_vis * K, 1]`。
- 计算正不透明度掩码：`mask = (neural_opacity > 0.0).view(-1)`，形状 `[N_vis * K]`（bool）。
- 选出候选 Gaussian 不透明度：`opacity = neural_opacity[mask]`，形状 `[M, 1]`。

#### 步骤 6 & 7：Color MLP、Covariance MLP 与 Anchor→Offset 级扩展（`generate_neural_gaussians` L169-184）

- `color = mlp_color(cat_local_view).reshape([N_vis * K, 3])` $\in (0, 1)^{N_{\text{vis}} K \times 3}$。
- `scale_rot = mlp_cov(cat_local_view).reshape([N_vis * K, 7])` $\in \mathbb{R}^{N_{\text{vis}} K \times 7}$。
- **Anchor 级向 Offset 级对齐展开机制**：
  - `mlp_opacity`、`mlp_color`、`mlp_cov` 的输出经 `.reshape([N_vis * K, *])` 后，第 $i$ 个可见 Anchor 的第 $k$ 个 Offset 处于一维索引 $iK + k$（行主序）。
  - `offsets = grid_offsets.view([-1, 3])`（`[N_vis, K, 3]` → `[N_vis * K, 3]`），同样满足索引 $iK + k$。
  - Anchor 级属性 `concatenated = cat([grid_scaling, anchor], dim=-1)`（`[N_vis, 9]`）通过 `einops.repeat(concatenated, 'n (c) -> (n k) (c)', k=pc.n_offsets)` 展开为 `[N_vis * K, 9]`，使同一 Anchor 连续重复 $K$ 次，与 MLP 输出严格对齐。
  - 拼接 `concatenated_all = cat([concatenated_repeated, color, scale_rot, offsets], dim=-1)`（`[N_vis * K, 22]`），按 `mask` 过滤得到 `masked`（`[M, 22]`），再 `split([6, 3, 3, 7, 3], dim=-1)` 拆分为 `scaling_repeat [M, 6]`、`repeat_anchor [M, 3]`、`color [M, 3]`、`scale_rot [M, 7]`、`offsets [M, 3]`。

#### 步骤 8：Gaussian 中心坐标、Scale 与 Rotation 生成（`generate_neural_gaussians` L187-191）

令 $s^{\text{off}} = \text{scaling\_repeat}[:, :3]$、$s^{\text{gs}} = \text{scaling\_repeat}[:, 3:]$、$\hat{s} = \text{scale\_rot}[:, :3]$、$\hat{q} = \text{scale\_rot}[:, 3:7]$：
$$s = s^{\text{gs}} \odot \sigma(\hat{s}) \in \mathbb{R}_+^{M \times 3}, \quad q = \frac{\hat{q}}{\|\hat{q}\|_2} \in \mathbb{R}^{M \times 4}, \quad \mu = a_{\text{rep}} + o \odot s^{\text{off}} \in \mathbb{R}^{M \times 3}$$
其中 $\sigma(\cdot)$ 为 `torch.sigmoid`。

#### 步骤 9：Offset Binary Mask 作用及多级 Mask 索引影响（`generate_neural_gaussians` L193-204）

- 将 `binary_grid_masks`（`[N_vis, K, 1]`）展平为 `binary_grid_masks_pergaussian`（`[N_vis * K, 1]`）。
- **训练分支（`is_training=True`）**：对 `opacity` 和 `scaling` 执行乘法门控：
  `opacity = opacity * binary_grid_masks_pergaussian[mask]`，`scaling = scaling * binary_grid_masks_pergaussian[mask]`。
  此时张量长度保持 $M$ 不变，目的是让后续 `training_statis` 能够利用两级布尔索引将 2D 梯度精确映射回长度为 $N \times K$ 的累计张量。
- **评估分支（`is_training=False`）**：构造 `the_mask = binary_grid_masks_pergaussian[mask].to(torch.bool)[:, 0]`，对 `xyz, color, opacity, scaling, rot` 执行硬切片过滤，数量从 $M$ 缩减为 $M'$。

**5 类 Mask 的索引级联关系总结**：
1. `visible_mask`（`[N]`）：视锥剔除，$N \rightarrow N_{\text{vis}}$。
2. `mask` / `offset_selection_mask`（`[N_vis * K]`）：`neural_opacity > 0` 筛选，$N_{\text{vis}} K \rightarrow M$。
3. `binary_grid_masks`（`[N_vis, K, 1]`）：可学习二值 Offset 剪枝；训练期软清零维持 $M$，推理期硬过滤 $M \rightarrow M'$。
4. `visibility_filter` / `update_filter`（`[M]` 或 `[M']`）：CUDA 光栅化返回的 `radii > 0`；在 `training_statis` 中通过 `combined_mask[anchor_visible_mask] = offset_selection_mask` 及 `combined_mask[temp_mask] = update_filter` 两级回写至 `[N * K, 1]` 统计缓冲区。
5. `get_mask_anchor`（`[N, 1]`）：当某个 Anchor 的 $K$ 个 Offset 均被 `binary_grid_masks` 置零时，Anchor 级标志位变为 `0`，用于压缩与比特率统计时忽略死 Anchor。

#### 步骤 10：CUDA Rasterizer 输入与输出（`render`，`gaussian_renderer/__init__.py:212-284`）

- 创建屏幕空间梯度占位张量 `screenspace_points = torch.zeros_like(xyz, requires_grad=True)`（`[M, 3]` 或 `[M', 3]`）。
- 构造 `GaussianRasterizationSettings`（`sh_degree=1`, `prefiltered=False`, `scale_modifier=1.0` 等）并调用 `rasterizer(...)`：
  - `means3D = xyz`、`means2D = screenspace_points`、`shs = None`、`colors_precomp = color`、`opacities = opacity`、`scales = scaling`、`rotations = rot`、`cov3D_precomp = None`。
- 输出渲染图像 `rendered_image`（`[3, H, W]`）与屏幕半径 `radii`（`[M]` 或 `[M']`）。

---

## 3. Tensor Shape 变化表

| 阶段 | 变量名 / 表达式 | Tensor Shape | Dtype | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| 模型存储 | `_anchor` | `[N, 3]` | `float32` | 体素化 Anchor 中心 |
| 模型存储 | `_anchor_feat` | `[N, C]` | `float32` | Anchor 特征（默认 `C=50`） |
| 模型存储 | `_offset` | `[N, K, 3]` | `float32` | 局部偏移（默认 `K=10`） |
| 模型存储 | `_scaling` | `[N, 6]` | `float32` | 对数空间 6D 尺度 |
| 模型存储 | `_mask` | `[N, K+1, 1]` | `float32` | Offset mask logits（实际仅用前 `K=10`） |
| 可见性筛选 | `visible_mask` | `[N]` | `bool` | `prefilter_voxel` 返回 |
| 切片后 Anchor 级 | `anchor`, `feat`, `grid_offsets`, `grid_scaling`, `binary_grid_masks` | `[N_vis, 3]`, `[N_vis, C]`, `[N_vis, K, 3]`, `[N_vis, 6]`, `[N_vis, K, 1]` | `float32` | 视锥可见子集 |
| 上下文查询 | `calc_interp_feat(anchor)` | `[N_vis, D_hash]` | `float32` | 默认 `n_features=4` 时 `D_hash=96` |
| 上下文预测 | `mlp_grid(...)` | `[N_vis, 3C + 12 + 6K + 3]` | `float32` | `C=50, K=10` 时为 `[N_vis, 225]` |
| 视角特征 | `ob_view`, `ob_dist`, `cat_local_view` | `[N_vis, 3]`, `[N_vis, 1]`, `[N_vis, C+4]` | `float32` | 单位方向、距离与拼接特征 |
| 属性 MLP 原始输出 | `mlp_opacity`, `mlp_color`, `mlp_cov` | `[N_vis, K]`, `[N_vis, 3K]`, `[N_vis, 7K]` | `float32` | Anchor 级预测展开 |
| 展平与扩展 | `neural_opacity`, `color`, `scale_rot`, `offsets`, `concatenated_repeated` | `[N_vis*K, 1]`, `[N_vis*K, 3]`, `[N_vis*K, 7]`, `[N_vis*K, 3]`, `[N_vis*K, 9]` | `float32` | Offset 级对齐排列 |
| Opacity 过滤 | `mask`, `masked` | `[N_vis*K]` (`bool`), `[M, 22]` (`float32`) | `bool`/`float32` | 仅保留 `neural_opacity > 0` |
| 训练期栅格化输入 | `xyz`, `color`, `opacity`, `scaling`, `rot` | `[M, 3]`, `[M, 3]`, `[M, 1]`, `[M, 3]`, `[M, 4]` | `float32` | `binary_mask` 仅乘权重不改长度 |
| 评估期栅格化输入 | `xyz`, `color`, `opacity`, `scaling`, `rot` | `[M', 3]`, `[M', 3]`, `[M', 1]`, `[M', 3]`, `[M', 4]` | `float32` | `the_mask` 硬过滤后输出 |
| 光栅化输出 | `rendered_image`, `radii` | `[3, H, W]`, `[M]` 或 `[M']` | `float32`, `int` | 渲染图像与像素半径 |
| 统计回写缓冲 | `combined_mask`, `offset_gradient_accum`, `offset_denom` | `[N*K]`, `[N*K, 1]`, `[N*K, 1]` | `bool`, `float32`, `float32` | 由 `training_statis` 更新 |

---

## 4. 参数生命周期图与全流程追踪

### 4.1 参数生命周期流图

```mermaid
flowchart TD
    S0["Scene.__init__: 读取 COLMAP / Blender 点云"] --> S1{"load_iteration ?"}
    S1 -- "否" --> S2["create_from_pcd: 体素下采样 + distCUDA2 初始化 7 个 Parameter"]
    S1 -- "是" --> S3["load_ply_sparse_gaussian + load_mlp_checkpoints"]
    S2 --> S4["update_anchor_bound + training_setup: 注册 13/14 个 Adam 参数组与调度器"]
    S4 --> S5["训练迭代 1..30000: update_learning_rate -> prefilter_voxel -> render -> loss.backward"]
    S5 --> S6{"500 < iter < 15000 ?"}
    S6 -- "是" --> S7["training_statis: 更新 Anchor 与 Offset 梯度/不透明度统计"]
    S7 --> S8{"iter % 100 == 0 且 iter > 1500 且不在 3000..3999 ?"}
    S8 -- "是" --> S9["adjust_anchor: anchor_growing 扩容 + prune_anchor 裁剪 + 同步 Adam state"]
    S8 -- "否" --> S10["optimizer.step + zero_grad"]
    S9 --> S10
    S6 -- "iter == 15000" --> S11["释放 opacity_accum, offset_gradient_accum, offset_denom"]
    S11 --> S10
    S10 --> S12{"iter == 30000 (testing_iterations[-1]) ?"}
    S12 -- "是 & run_codec=True" --> S13["estimate_final_bits -> conduct_encoding -> conduct_decoding (覆盖为 decoded_version=True)"]
    S13 --> S14["scene.save(30000): save_ply + save_mlp_checkpoints"]
```

### 4.2 全生命周期关键细节与同步机制

1. **SfM 点云初始化**（`scene/__init__.py:96` → `scene/gaussian_model.py:552-591`）：
   若 `voxel_size <= 0` 则以 `distCUDA2` 中位数赋值；经 `voxelize_sample` 对点云体素化去重得到初始 $N$ 个 Anchor，构造 `_anchor`, `_offset`, `_mask`, `_anchor_feat`, `_scaling`, `_rotation`, `_opacity` 与 `max_radii2D`。
2. **Optimizer 注册与 Scheduler**（`scene/gaussian_model.py:594-725`）：
   `torch.optim.Adam(l, lr=0.0, eps=1e-15)` 注册 13 个参数组（启用 `use_feat_bank` 时 14 个）。`anchor_feat`, `scaling`, `opacity`, `rotation` 无调度器，保持初始学习率不变；`anchor` 虽然注册了 `anchor_scheduler_args`，但因默认 `position_lr_init=position_lr_final=0.0` 恒返回 `0.0`。
3. **Forward 与 Backward**（`train.py:135-190`）：
   - 损失函数：`loss = (1 - lambda_dssim)*Ll1 + lambda_dssim*ssim_loss + 0.01*scaling.prod(dim=1).mean()`。
   - 当 `step > 10000` 时叠加率失真损失：`loss += lmbda * (bit_per_param + bit_hash_grid / denom)`，其中 `denom = N * (feat_dim + 6 + 3 * n_offsets)`。
4. **Densification（`anchor_growing`）**（`scene/gaussian_model.py:920-1031`）：
   - `grads = offset_gradient_accum / offset_denom`（`[N*K, 1]`），要求有效计数 `offset_denom > check_interval * success_threshold * 0.5`（默认 `> 40`）。
   - 在 `update_depth=3` 个层级上逐步提高阈值 `threshold * 2^i`、细化体素 `voxel_size * (update_init_factor // 4^i)`，从 `all_xyz = anchor[:, None] + _offset * get_scaling[:, :3][:, None]` 抽取高梯度候选 Offset，体素取整去重并与已有 Anchor 排重得 $N_{\text{new}}$ 个新 Anchor。
   - 新属性构建：`_scaling = log(cur_size)` 重复 6 维；`_rotation` 单位四元数；`_opacity` `inverse_sigmoid(0.1)`；`_offset` 全 0；`_mask` 全 1；`_anchor_feat` 通过 `scatter_max` 从对应父 Anchor 聚合。
   - 同步扩充：`anchor_demon` 与 `opacity_accum` 拼零；`cat_tensors_to_optimizer` 对所有非网络参数张量沿 `dim=0` 拼接新参数，并为其 Adam `exp_avg`、`exp_avg_sq` 拼接全零张量；`adjust_anchor` L1021-1031 随后清零触发过生长的 `offset_denom`/`offset_gradient_accum` 并向尾部补零对齐至新长度 `N_new_total * K`。
5. **Pruning（`prune_anchor`）**（`scene/gaussian_model.py:874-917, 1033-1065`）：
   - 剪枝条件：`opacity_accum < min_opacity * anchor_demon` 且 `anchor_demon > check_interval * success_threshold`（默认 `> 80`）。
   - 同步裁剪：`offset_denom` 与 `offset_gradient_accum` 先 `.view([-1, K])[~prune_mask].view([-1, 1])`；`opacity_accum` 与 `anchor_demon` 按 `~prune_mask` 裁剪；`_prune_anchor_optimizer` 对所有非网络参数及其 Adam `exp_avg`、`exp_avg_sq` 按 `~prune_mask` 切片，**并将 `scaling[:, 3:]` 原地截断至 `<= 0.05`**（L888-900）；最后重置 `max_radii2D` 为全 0。
   - **执行时序陷阱**：`adjust_anchor` 在 `loss.backward()` 之后、`optimizer.step()` 之前调用，因此增删发生的当步新创建的 `nn.Parameter` 其 `.grad` 为 `None`，该步 `Adam.step()` 会跳过这些张量的更新。
6. **Optimizer State 同步规则**：
   `cat_tensors_to_optimizer`（L835）与 `_prune_anchor_optimizer`（L877）通过名称白名单跳过网络与编码层（`'mlp'`, `'conv'`, `'feat_base'`, `'encoding'`）。其余所有参数组均被假定第 0 维长度严格等于 $N$，一旦参数列表与字典键不同步就会抛出 `KeyError` 或 Adam state 维度错误。
7. **Checkpoint 保存与加载**：
   - **主路径**：`Scene.save`（`scene/__init__.py:98-101`）调用 `save_ply` + `save_mlp_checkpoints`；加载由 `Scene.__init__(load_iteration)`（L86-94）调用 `load_ply_sparse_gaussian` + `load_mlp_checkpoints`。
   - **故障路径**：`capture()`（L427-439）与 `restore()`（L441-455）在原版源码中即存在 4 处缺陷：① 引用不存在的 `self.denom`；② 遗漏 `self._anchor_feat`；③ `capture()` 返回 10 项而 `restore()` 解包 11 项；④ 未保存 MLP/Hash Grid 权重与 `x_bound_min/max`。
8. **PLY 保存与加载**（`scene/gaussian_model.py:727-813`）：
   - `save_ply` 将 `_offset`（`[N, K, 3]`）和 `_mask`（`[N, K+1, 1]`）先 `transpose(1, 2)` 再展平，即按特征通道优先（先所有 `x` 再 `y`、`z`）存盘；`load_ply_sparse_gaussian` 按 `(N, 3, K)` 与 `(N, 1, K+1)` 读回后转置还原。
   - `save_ply` L758-759 对 `opacities` 和 `rotation` 使用 `[:N]` 截断，原因是 `conduct_decoding` 仅重建了有效 Anchor 子集的 `_anchor`、`_anchor_feat`、`_offset`、`_scaling`、`_mask`，未重设 `_opacity` 与 `_rotation`。
9. **Compression 与 Decompression**（`scene/gaussian_model.py:1130-1560`）：
   - 仅保留 `get_mask_anchor == True` 的有效 Anchor；坐标除以 `voxel_size` 取整后按 Morton 序重排并经 GPCC 编码为 `xyz_gpcc.npz`。
   - 以 `MAX_batch_size = 3000` 分块进行条件高斯/混合高斯算术编解码；`hash.b` 编码二值 Hash Grid；`masks.b` 编码 `K=10` 位掩码。
   - `conduct_decoding` 完成后将 `self.decoded_version = True`，直接用解码后的张量替换模型参数。注意在 `train.py:204` 中 `training_report` 早于 `train.py:207` `scene.save(30000)` 执行，因此第 30000 步落盘的 PLY 实际上是经过解码重排序后的模型参数。

---

## 5. Anchor-Offset 耦合位置清单（全仓库检索与分类）

经全仓库搜索关键词 `n_offsets`、`offset`、`anchor`、`repeat`、`repeat_interleave`、`reshape`、`view`、`mask` 并结合上下文确认，`scene/cameras.py`, `scene/colmap_loader.py`, `scene/dataset_readers.py`, `utils/camera_utils.py`, `utils/graphics_utils.py`, `utils/image_utils.py`, `utils/loss_utils.py`, `utils/sh_utils.py`, `utils/system_utils.py`, `utils/visualize_utils.py`, `utils/general_utils.py`, `gaussian_renderer/network_gui.py` 中均**无** Anchor-Offset 业务耦合（`utils/encodings.py` 中的 `offsets_list` 为 Hash Grid 层内存偏移，`utils/entropy_models.py` 中的 `optimize_integer_offset` 为通用熵模型参数名）。

| 分类 | 文件路径 | 符号 / 行号范围 | 耦合表现与处理策略 |
| :--- | :--- | :--- | :--- |
| **A. 必须重构** | `scene/gaussian_model.py` | `GaussianModel.__init__` (L238-367) | 定义 `n_offsets`、`_anchor`、`_offset`、`_mask`、6D `_scaling`、`offset_gradient_accum`、`offset_denom` 及输出 `K`/`3K`/`7K` 维度的三组 MLP |
| **A. 必须重构** | `scene/gaussian_model.py` | `get_scaling`, `get_mask`, `get_mask_anchor`, `get_anchor` (L458-511) | `get_mask` 硬编码 `[:, :10, :]`；`get_scaling` 混用 offset 尺度与高斯尺度；`get_anchor` 强制体素量化 |
| **A. 必须重构** | `scene/gaussian_model.py` | `create_from_pcd` (L552-591) | 初始化 `_offset [N,K,3]`、`_mask [N,K+1,1]`、6D `_scaling`、冻结的 `_rotation`/`_opacity` |
| **A. 必须重构** | `scene/gaussian_model.py` | `training_setup`, `update_learning_rate` (L594-725) | 注册与调度 `"anchor"`, `"offset"`, `"mask"` 等参数组及 `[N*K, 1]` 统计缓冲 |
| **A. 必须重构** | `scene/gaussian_model.py` | `construct_list_of_attributes`, `save_ply`, `load_ply_sparse_gaussian` (L727-813) | PLY 属性名与存储结构强绑定 `f_offset_*`、`f_mask_*` 和 6D `scale_*` |
| **A. 必须重构** | `scene/gaussian_model.py` | `training_statis`, `_prune_anchor_optimizer`, `prune_anchor`, `anchor_growing`, `adjust_anchor` (L855-1065) | Anchor→Offset 两级梯度回写、6D `scales[:, 3:]` 剪枝截断、`all_xyz` 偏移后生长、按 `K` 切分与填充统计张量 |
| **A. 必须重构** | `gaussian_renderer/__init__.py` | `generate_neural_gaussians` (L33-37, 141-209) | `anchor` 切片、`mlp_opacity/color/cov` reshape 为 `N_vis*K`、`einops.repeat` 扩维、`scaling_repeat` 拆分及双模式 `binary_grid_masks` 过滤 |
| **A. 必须重构** | `gaussian_renderer/__init__.py` | `prefilter_voxel` (L287-342) | 使用 `get_anchor`、`get_scaling[:, :3]` 与 `get_rotation` 对 Anchor 做可见性预筛 |
| **B. 可以直接复用** | `scene/cameras.py`, `colmap_loader.py`, `dataset_readers.py` | 全文件 | 标准相机与数据集读取，无 $N \times K$ 依赖 |
| **B. 可以直接复用** | `utils/general_utils.py`, `loss_utils.py`, `image_utils.py`, `graphics_utils.py`, `camera_utils.py`, `sh_utils.py`, `system_utils.py`, `visualize_utils.py` | 全文件 | 通用数学/评估/IO 工具函数 |
| **B. 可以直接复用** | `utils/encodings.py`, `utils/entropy_models.py`, `utils/encodings_cuda.py`, `utils/gpcc_utils.py` | 全文件 | 底层编码器与熵模型算子本身与 $N \times K$ 无关 |
| **B. 可以直接复用** | `gaussian_renderer/network_gui.py`, `submodules/diff-gaussian-rasterization` | 全文件 | GUI 通信与 CUDA 光栅化器（禁止修改） |
| **C. 需要接口适配** | `arguments/__init__.py` | `ModelParams` (L47-71), `OptimizationParams` (L80-156) | 需保留兼容或新增 Smol-GS 所需的表示与学习率参数，移除/旁路 `n_offsets`、`offset_lr_*` 等强假设 |
| **C. 需要接口适配** | `train.py` | `training`, `training_report`, `render_sets` (L85-97, 149-175, 185, 213-224, 357, 421-434) | `GaussianModel` 初始化签名、`render` 返回键名、致密化与点数日志接口 |
| **C. 需要接口适配** | `scene/__init__.py` | `Scene.__init__`, `Scene.save` (L86-101) | 模型加载与保存调用接口适配 |
| **C. 需要接口适配** | `gaussian_renderer/__init__.py` | `render` (L212-284) | 返回字典中的 `selection_mask`、`neural_opacity`、`bit_per_*` 键契约适配 |
| **D. 后续压缩阶段再修改** | `scene/gaussian_model.py` | `Channel_CTX_fea*` (L116-219), `mlp_grid` (L369-373), `estimate_final_bits`, `conduct_encoding`, `conduct_decoding` (L1130-1560) | 强耦合 `3*n_offsets`、`6` 维 scaling 与硬编码 `feat_dim=50` 自回归；Step 2 阶段可显式关闭 |
| **D. 后续压缩阶段再修改** | `gaussian_renderer/__init__.py` | `generate_neural_gaussians` (L39-139) | `step > 3000` 量化噪声、`step > 10000` 熵率估计与 `eval` 阶段 `STE_multistep` 分支 |
| **D. 后续压缩阶段再修改** | `train.py` | L46 `run_codec`, L183-186 比特率损失, L274-287 编解码流程 | Step 2 阶段需显式关闭并注明影响 |

---

## 6. 潜在修改风险与工程缺陷清单

1. **中心坐标默认冻结风险**：`OptimizationParams` 中 `position_lr_init=0.0`、`position_lr_final=0.0`，且 `get_anchor` 强制执行 `voxel_size` STE 量化。移除 Offset 后若不恢复中心坐标学习率并明确是否解除体素网格对齐，渲染 Gaussian 将无法自由移动，严重限制拟合能力。
2. **6 维 `_scaling` 切片耦合风险**：`_scaling` 前 3 维控制 Offset 空间范围并用于 `prefilter_voxel`，后 3 维控制渲染尺度并在 `_prune_anchor_optimizer`（L888-900）中被硬截断至 `<= 0.05`。重构尺度参数时若遗漏 `prefilter_voxel`（L337）或优化器裁剪处切片，极易导致运行时错误或尺度失控。
3. **`_mask` 硬编码维度与冗余槽位风险**：`_mask` 分配为 `[N, K+1, 1]` 而 `get_mask` 与 `conduct_decoding` 硬编码切片 `[:, :10, :]`（当 `n_offsets != 10` 时甚至会导致 `conduct_decoding` L1524 维度不匹配或语义错误）。
4. **硬编码 `feat_dim=50` 耦合风险**：`Channel_CTX_fea`、`Channel_CTX_fea_tiny`、`conduct_encoding`（L1288-1302）及 `conduct_decoding`（L1467-1482）全部硬编码按 5 组 × 10 维切分。若 Smol-GS 特征维度非 50，任何未显式关闭的压缩路径都会直接报错。
5. **`training_statis` 两级索引假设风险**：`training_statis` 依赖训练期 `binary_grid_masks` 采用乘法门控以保证 `radii` 长度等于 $M$，并依赖 `anchor_visible_mask -> offset_selection_mask -> update_filter` 的两级映射回写至 `[N*K, 1]` 缓冲。若移除 $K$ 维度或改变训练期过滤方式，必须同步重写梯度累计与致密化逻辑。
6. **Optimizer 参数组白名单耦合风险**：`cat_tensors_to_optimizer` 与 `_prune_anchor_optimizer` 假定所有非网络名称前缀的参数组均与点数 $N$ 严格对齐。新增或移除逐 Gaussian 参数时，若忘记更新这两个函数或 `d` 字典的键值，会触发 `KeyError` 或 Adam 动量张量维度错位。
7. **遗留 `_rotation` / `_opacity` 冗余状态风险**：`create_from_pcd` 中两者 `requires_grad=False`，但在 `load_ply_sparse_gaussian` 和致密化/剪枝后被重设为 `True`；`conduct_decoding` 后两者未随有效点数裁剪，依赖 `save_ply` 的 `[:N]` 切片掩盖长度不一致问题。
8. **`capture()` / `restore()` 原生不可用风险**：原仓库 `capture()` 与 `restore()` 存在属性缺失（`self.denom`）、字段遗漏（`_anchor_feat`）和元组解包数量不匹配（10 vs 11），改造阶段不可将其当作可用 checkpoint 接口复用。
9. **`training_report` 与 `scene.save` 顺序耦合风险**：`train.py` 第 30000 步先在 `training_report` 中执行 `conduct_decoding()` 覆盖模型内存参数并设置 `decoded_version=True`，随后再调用 `scene.save(30000)`。Step 2 若临时关闭 `run_codec`，必须显式处理 `decoded_version` 状态。
10. **次要隐藏假设**：`use_feat_bank=True` 在 `feat_dim=50` 下因 `50 % 4 != 0` 不可运行；`x_bound_min`/`x_bound_max` 未存入 `checkpoint.pth`，脱离训练主流程单独加载 PLY + checkpoint 评估时易触发 `calc_interp_feat`（L528）断言失败。

---

## 7. 相关源码路径、函数名与行号总索引

| 文件路径 | 核心类 / 函数 | 关键行号 | 主要职责 |
| :--- | :--- | :--- | :--- |
| `arguments/__init__.py` | `ModelParams`, `PipelineParams`, `OptimizationParams` | L47-156 | 定义模型结构、渲染与优化超参数 |
| `train.py` | `training`, `training_report`, `render_set`, `render_sets`, `evaluate`, `__main__` | L46, L80-236, L261-360, L363-460, L564-653 | 训练循环、率失真损失、致密化调度、编解码与指标评估 |
| `scene/__init__.py` | `Scene.__init__`, `Scene.save` | L21-101 | 数据集加载、模型初始化及 PLY/MLP 持久化 |
| `scene/gaussian_model.py` | `mix_3D2D_encoding`, `Channel_CTX_fea`, `Channel_CTX_fea_tiny` | L48-219 | 混合 Hash Grid 与通道自回归熵上下文网络 |
| `scene/gaussian_model.py` | `GaussianModel.__init__`, `eval`, `train`, `capture`, `restore` | L221-455 | 模型参数/网络定义、模式切换与坏损的 checkpoint 接口 |
| `scene/gaussian_model.py` | `get_scaling`, `get_mask`, `get_mask_anchor`, `get_rotation`, `get_anchor`, `calc_interp_feat` | L457-545 | 参数激活、体素 STE 量化、包围盒更新与 Hash 特征提取 |
| `scene/gaussian_model.py` | `create_from_pcd`, `training_setup`, `update_learning_rate` | L552-725 | 点云体素初始化、Adam 参数组与学习率调度 |
| `scene/gaussian_model.py` | `save_ply`, `load_ply_sparse_gaussian`, `save_mlp_checkpoints`, `load_mlp_checkpoints` | L727-813, L1067-1100 | PLY 与 MLP 权重读写 |
| `scene/gaussian_model.py` | `replace_tensor_to_optimizer`, `cat_tensors_to_optimizer`, `training_statis`, `_prune_anchor_optimizer`, `prune_anchor`, `anchor_growing`, `adjust_anchor` | L816-1065 | 统计累积、动态增删 Anchor 与 Adam 状态同步 |
| `scene/gaussian_model.py` | `estimate_final_bits`, `conduct_encoding`, `conduct_decoding` | L1130-1560 | 比特率估计、GPCC + 算术编解码全流程 |
| `gaussian_renderer/__init__.py` | `generate_neural_gaussians`, `render`, `prefilter_voxel` | L25-342 | 可见性筛选、量化加噪、MLP 属性解码、Offset 展开、光栅化渲染 |
| `utils/encodings.py` | `get_binary_vxl_size`, `STE_binary`, `STE_multistep`, `GridEncoder` | L16-311 | 量化算子与 CUDA Hash Grid 封装 |
| `utils/entropy_models.py` | `Entropy_gaussian`, `Entropy_gaussian_mix_prob_2`, `Low_bound` | L30-86, L221-236 | 概率密度积分与比特估计 |
| `utils/encodings_cuda.py` | `encoder_gaussian_*`, `decoder_gaussian_*`, `encoder`, `decoder` | L177-497 | 基于 `arithmetic` 的分块算术编解码器 |
| `utils/gpcc_utils.py` | `compress_gpcc`, `decompress_gpcc`, `calculate_morton_order` | L245-283 | Morton 排序与 GPCC 几何点云编解码 |
