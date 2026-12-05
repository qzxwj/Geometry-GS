# Step 3.1：属性预测网络源码审计报告

> 审计范围：仅针对 `/home/lsh/Data/xwj/Geometry-GS` 本地仓库源码与 Smol-GS v3（`https://arxiv.org/html/2512.00850v3`）进行只读审计，未修改任何业务源码。

---

## 0. 项目基线与当前状态核查

### 0.1 Git 分支、提交与工作区状态

- **当前分支**：`main`（ahead of `origin/main` by 1 commit）
- **HEAD Commit**：`f0d4a8c68c38a83b6a82e94feed782c68fd6e40d`（`Step 2.1-2.4: Add Smol-GS Abstract Gaussian representation, minimal renderer, design docs, and GPU tests`）
- **工作区状态**：无已追踪文件修改；未追踪目录仅包含各模块的 `__pycache__/` 与 `outputs/step2_4_verify/`（内含 `target_gt.png`、`render_step01.png`、`render_step30.png`）。

### 0.2 Step 2 文档与测试现状

- 仓库 `docs/` 目录下存在两份 Step 2 文档：[step2_1_hac_architecture.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step2_1_hac_architecture.md) 与 [step2_2_refactor_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step2_2_refactor_design.md)；当前仓库没有单独的 Step 2 验收报告 `.md` 文档，Step 2.3/2.4 的实际验证由单元测试套件 [test_smol_representation.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_representation.py) 与 [test_smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_renderer.py) 承担。
- Abstract Gaussian 独立表示实际定义在 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L49-L132) 的 `SmolGaussianModel(nn.Module)` 类中，三个核心参数（及其实际成员变量名）为：
  - `_xyz`：`[N, 3]`，`float32`，连续 3D 中心坐标，由 SfM 点云直接初始化（跳过 `voxelize_sample`）。
  - `_feature`：`[N, feat_dim]`，默认 `[N, 8]`（PLY 属性名为 `f_abstract_0`..`f_abstract_7`），使用 `torch.randn * feat_init_std`（默认 `0.01`）随机初始化。
  - `_scaling_controller`：`[N, 3]`，`float32`，对数空间存储，由 `distCUDA2` 最近邻距离对数均值初始化，经 `get_scaling_controller = torch.exp(_scaling_controller)` 激活为正尺度上界 $\mathbf{s} \in \mathbb{R}_+^3$。

### 0.3 当前双轨解码器并存现状

- **新路径（Step 2.3/2.4 已实现但尚未接入主训练循环）**：[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L24-L46) 的 `_build_decoder_mlp` 与 [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L133-L163) 的 `_init_decoder_mlps` 构造了 4 个临时（`pos_enc_dim=0`）解码 MLP，由 [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L143-L369) 的 `decode_abstract_gaussians` 与 `render_smol` 调用。目前仅在单元测试中被调用。
- **旧路径（原版 HAC++，当前 `train.py` 实际调用路径）**：[arguments/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py#L68-L75) 与 [arguments/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py#L167-L188) 已添加 `representation`（默认 `"hac"`）和 `smol_*` 参数，但 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L85-L97) 与 [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L149-L158) 仍硬编码实例化 `GaussianModel` 并调用 [gaussian_renderer/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py#L212-L342) 的 `prefilter_voxel` 与 `render`；此外 [scene/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py#L100) 调用 `save_ply()`，而 `SmolGaussianModel` 仅提供了 `save_abstract_ply()`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L648)）与 `load_ply_sparse_gaussian()` 兼容别名（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L731-L733)），尚无 `save_ply` 兼容入口。

---

## 1. 论文网络结构表（Smol-GS v3）

> 依据：`Smol-GS: Compact Representations for Abstract 3D Gaussian Splatting`（`arXiv:2512.00850v3`）Section 3.2、Section 3.3（Eq. 2–4）、Section 3.6、Appendix A.2（Eq. 9 & Table A5）及 Appendix A.4（Table A6）。

### 1.1 输入规范与几何约定

1. **Abstract Feature** $\mathbf{f} \in \mathbb{R}^{n_f}$：默认 $n_f = 8$（Sec. 3.3、App. A.4；App. B.1 消融范围为 $n_f \in \{4, 6, 8, 16, 24\}$）。
2. **Viewing Direction**：$\mathbf{d} = \frac{\mathbf{x}_c - \mathbf{x}}{\|\mathbf{x}_c - \mathbf{x}\|_2} \in \mathbb{R}^3$，其中 $\mathbf{x}_c$ 为相机光心、$\mathbf{x}$ 为 splat 坐标（Sec. 3.3 Eq. 2）。方向约定为**从 splat 指向相机中心**，与 HAC++（`anchor - camera_center`）方向相反。
3. **Viewing Distance**：$d_{\text{view}} = \|\mathbf{x}_c - \mathbf{x}\|_2 \in \mathbb{R}^1$（Sec. 3.3 Eq. 2）。
4. **Octree Code** $\mathbf{f}_{oct} \in \{0, 1\}^{3R}$：由深度 $R = r = 16$ 的八叉树空间划分派生的二进制 Morton Code，总维度 $3 \times 16 = 48$（Sec. 3.2、App. A.4、Table A6）。
5. **Octree Embedding** $\mathrm{MLP}_{oct}(\mathbf{f}_{oct}) \in \mathbb{R}^{n_{oct}}$：固定输出维度 $n_{oct} = 8$（App. A.4、Table A6）。
6. **Augmented Feature** $\mathbf{f}^* \in \mathbb{R}^{n_f + n_{oct} + 4}$（默认 $8 + 8 + 4 = 20$ 维）：依据 Sec. 3.3 Eq. (2)，拼接顺序为：
   $$\mathbf{f}^* = \mathrm{concat}\!\left(\mathbf{f},\; \frac{\mathbf{x}_c - \mathbf{x}}{\|\mathbf{x}_c - \mathbf{x}\|_2},\; \|\mathbf{x}_c - \mathbf{x}\|_2,\; \mathrm{MLP}_{oct}(\mathbf{f}_{oct})\right)$$
   对应切片为 `f`（8 维）、`view_dir`（3 维）、`view_dist`（1 维）、`oct_emb`（8 维）。App. A.4 正文曾口头列举为 `(f, oct, view_dir, dist)`，工程实现应严格以 Eq. (2) 的公式顺序为准。

### 1.2 论文 MLP 网络规范总表

| 模块名称 | 论文依据 | 输入来源 | 输入维度 | 层数 (`Layers`) | 隐藏维 (`Hidden Dim`) | 输出维度 | 隐藏层激活 | 输出层激活 | 输出后额外数学操作 | 学习率 $\eta_0 \to \eta_{\text{end}}$（$I=30{,}000$，Table A5） | 阶段归属 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $\mathrm{MLP}_o$ | Sec. 3.3 Eq. 3, Table A5/A6 | $\mathbf{f}^*$ | $n_f + n_{oct} + 4$（默认 20） | 3 | 128 | 1 | `ReLU` | `Tanh` | $o = \|\mathrm{MLP}_o(\mathbf{f}^*)\| \in [0, 1)$ | $0.002 \to 2\times 10^{-5}$ | **Step 3** |
| $\mathrm{MLP}_c$ | Sec. 3.3 Eq. 3, Table A5/A6 | $\mathbf{f}^*$ | $n_f + n_{oct} + 4$（默认 20） | 3 | 128 | 3 | `ReLU` | `Sigmoid` | 无，直接输出 RGB $\mathbf{c} \in (0, 1)^3$ | $0.008 \to 5\times 10^{-5}$ | **Step 3** |
| $\mathrm{MLP}_r$ | Sec. 3.3 Eq. 3–4, Table A5/A6 | $\mathbf{f}^*$ | $n_f + n_{oct} + 4$（默认 20） | 3 | 128 | 4 | `ReLU` | `None` | 四元数 L2 归一化构造旋转矩阵 $\mathbf{R}$ | $0.004 \to 0.004$（恒定） | **Step 3** |
| $\mathrm{MLP}_s$ | Sec. 3.3 Eq. 3–4, Table A5/A6 | $\mathbf{f}^*$ | $n_f + n_{oct} + 4$（默认 20） | 3 | 128 | 3 | `ReLU` | `None` | $\mathbf{s}^* = \mathbf{s} \odot \mathrm{sigmoid}(\mathrm{MLP}_s(\mathbf{f}^*)) \in (0, \mathbf{s})$ | $0.004 \to 0.004$（恒定） | **Step 3** |
| $\mathrm{MLP}_{oct}$ | Sec. 3.2–3.3 Eq. 2, Table A5/A6 | $\mathbf{f}_{oct}$ | $3r$（默认 48） | 3 | 64 | $n_{oct}$（固定 8） | `ReLU` | `None` | 无，输出直接拼入 $\mathbf{f}^*$ | $0.008 \to 0.008$（恒定） | **Step 3 实现与单测；Step 4 接真实 Octree** |
| $\mathrm{MLP}_h$ | Sec. 3.4, Table A5/A6 | $\mathrm{Hash}(\mathbf{x})$ | 96 | 3 | 128 | $8 + 2n_f$（24） | `ReLU` | `None` | 预测熵模型分布参数与量化步长 | $0.005 \to 1\times 10^{-5}$ | **后续压缩阶段（Step 3 禁止）** |

### 1.3 Table A6 与正文 Eq. (3)–(4) 关系核对（防重复激活）

- **Opacity（$\mathrm{MLP}_o$）**：Table A6 已包含输出激活 `Tanh`，Eq. (3) 写作 $o = |\mathrm{MLP}_o(\mathbf{f}^*)|$。实现中 `MLP_o` 内部末尾放 `nn.Tanh()`，前向外部仅取 `torch.abs(...)`，严禁额外叠加 `Tanh` 或 `Sigmoid`。**核心机制辨析**：HAC++ 在 1-to-$K$ Anchor-Offset 结构中利用 `Tanh` 负半轴作为关闭 Offset 高斯的开关（`neural_opacity > 0.0`）；而 Smol-GS 为 1-to-1 原语且取绝对值，负输出经 `abs` 后仍为有效正透明度，绝不可不加分析地迁移 HAC++ 的负值剔除机制。Smol-GS 的稀疏化依靠 Sec. 3.5 的 $\mathcal{L}_o$ 正则与 ADC 剪枝（$\tau_o = 0.005$）。
- **Color（$\mathrm{MLP}_c$）**：Table A6 已包含输出激活 `Sigmoid`，Eq. (3) 写作 $\mathbf{c} = \mathrm{MLP}_c(\mathbf{f}^*)$。实现中 `MLP_c` 内部末尾放 `nn.Sigmoid()`，外部不再做二次 `Sigmoid`。
- **Rotation（$\mathrm{MLP}_r$）**：Table A6 输出激活为 `None`，Eq. (3) 写作 $\mathbf{r} = \mathrm{MLP}_r(\mathbf{f}^*)$，Eq. (4) 用 $\mathbf{r}$ 构造正交旋转矩阵 $\mathbf{R}$。核查仓库内 CUDA 光栅化器源码（`submodules/diff-gaussian-rasterization.zip` 内 `forward.cu:L129` 与 `backward.cu:L281`）可见 `glm::vec4 q = rot;// / glm::length(rot);`，且 `backward.cu:L340` 同样注释掉了 `dnormvdv(...)` 归一化雅可比。光栅化器前向与反向均未执行四元数归一化，因此外部**必须**在送入光栅化器前对 $\mathbf{r}$ 执行 L2 归一化。
- **Scaling（$\mathrm{MLP}_s$）**：Table A6 输出激活为 `None`，Eq. (3) 在外部显式写作 $\mathbf{s}^* = \mathbf{s} \odot \mathrm{sigmoid}(\mathrm{MLP}_s(\mathbf{f}^*))$。因此 `MLP_s` 内部末层必须无激活（`None`），由外部前向执行一次 `torch.sigmoid(...)` 并与 $\mathbf{s}$ 逐元素相乘；严禁在 `MLP_s` 内部加 `Sigmoid` 导致二次激活把调制区间压缩到 $(0.5, 0.731)$。
- **Octree PE（$\mathrm{MLP}_{oct}$）**：Table A6 输出激活为 `None`，Eq. (2) 直接拼接 $\mathrm{MLP}_{oct}(\mathbf{f}_{oct})$，无额外非线性激活。

---

## 2. 当前网络结构表

### 2.1 Step 2 新增 `SmolGaussianModel` 解码网络（尚未接入 `train.py`）

> 源码位置：[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L24-L46)、[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L133-L163)、[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L273-L413)、[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L500-L641)。

所有解码 MLP 均通过 `_build_decoder_mlp` 构造（`num_layers=3` 时为 `Linear(in, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, out)` 再接可选输出激活）；Optimizer 为 `torch.optim.Adam(..., lr=0.0, eps=1e-15)`；调度函数为 `get_expon_lr_func(..., lr_delay_steps=0, lr_delay_mult=1.0, max_steps=30_000)`。

| 模块名 | 类 / 构造函数 | 定义位置 | 输入来源 | 当前输入 Shape | 层数与隐藏宽 | 输出 Shape | 激活函数（隐藏 / 输出） | 输出后处理（`smol_renderer.py`） | Optimizer 参数组 | 当前 LR & 调度（`arguments/__init__.py`） | Checkpoint 保存与加载 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `mlp_opacity` | `nn.Sequential` via `_build_decoder_mlp` | `smol_gaussian_model.py:135-141` | `[feat_vis, view_dir, view_dist]`（`pos_enc_dim=0` 时） | `[N_vis, 12]` | 3 层 Linear，隐藏宽 `128` | `[N_vis, 1]` | `ReLU(inplace=False)` / `Tanh()` | `torch.abs` 后以 `> opacity_threshold` 筛选（L204-206） | `"mlp_opacity"` | `0.002 -> 2e-5` 指数衰减 | `capture/restore` 与 `save/load_mlp_checkpoints`（`format_version=2`） |
| `mlp_color` | `nn.Sequential` via `_build_decoder_mlp` | `smol_gaussian_model.py:142-148` | `f_active`（Opacity 筛选后） | `[M, 12]` | 3 层 Linear，隐藏宽 `128` | `[M, 3]` | `ReLU(inplace=False)` / `Sigmoid()` | 无（L223） | `"mlp_color"` | `0.008 -> 5e-5` 指数衰减 | 同上 |
| `mlp_rotation` | `nn.Sequential` via `_build_decoder_mlp` | `smol_gaussian_model.py:149-155` | `f_active` | `[M, 12]` | 3 层 Linear，隐藏宽 `128` | `[M, 4]` | `ReLU(inplace=False)` / `None` | `F.normalize(raw_rot, dim=-1, eps=1e-8)`（L225） | `"mlp_rotation"` | `0.004 -> 0.004` 恒定 | 同上 |
| `mlp_scaling` | `nn.Sequential` via `_build_decoder_mlp` | `smol_gaussian_model.py:156-162` | `f_active` | `[M, 12]` | 3 层 Linear，隐藏宽 `128` | `[M, 3]` | `ReLU(inplace=False)` / `None` | `s_ctrl_active * torch.sigmoid(raw)`（L227） | `"mlp_scaling"` | `0.004 -> 0.004` 恒定 | 同上 |
| `mlp_oct` | **未定义** | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 无 | 无 |

### 2.2 原版 HAC++ `GaussianModel` 网络（`train.py` 当前默认实际运行路径）

> 源码位置：[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L338-L383)、[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L594-L725)、[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L1067-L1100)。

| 模块名 | 类 / 构造函数 | 定义位置 | 输入来源 | 默认输入 Shape（`C=50, K=10`） | 层数与隐藏宽 | 默认输出 Shape | 激活函数（隐藏 / 输出） | 输出后处理（`gaussian_renderer/__init__.py`） | Optimizer 参数组 | 默认 LR & 调度（`arguments/__init__.py:113-152`） | Checkpoint 保存与加载 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `mlp_opacity` | `nn.Sequential` | `gaussian_model.py:348-353` | `[feat, ob_view, ob_dist]` | `[N_vis, 54]` | 2 层 Linear，隐藏宽 `50` | `[N_vis, 10]` | `ReLU(True)` / `Tanh()` | reshape `[N_vis*10, 1]`，以 `> 0.0` 过滤；训练期乘 `binary_mask`（L160-196） | `"mlp_opacity"` | `0.002 -> 2e-5`（`delay_mult=0.01`） | `save/load_mlp_checkpoints` 键 `'opacity_mlp'`；`capture()` 损坏未存 |
| `mlp_cov` | `nn.Sequential` | `gaussian_model.py:355-360` | `[feat, ob_view, ob_dist]` | `[N_vis, 54]` | 2 层 Linear，隐藏宽 `50` | `[N_vis, 70]` | `ReLU(True)` / `None` | reshape `[N_vis*10, 7]`，前 3 维 `s[:, 3:] * sigmoid`，后 4 维 `F.normalize`（L187-188） | `"mlp_cov"` | `0.004 -> 0.004` | `'cov_mlp'` |
| `mlp_color` | `nn.Sequential` | `gaussian_model.py:362-367` | `[feat, ob_view, ob_dist]` | `[N_vis, 54]` | 2 层 Linear，隐藏宽 `50` | `[N_vis, 30]` | `ReLU(True)` / `Sigmoid()` | reshape `[N_vis*10, 3]` 后按 `mask` 切片（L169-184） | `"mlp_color"` | `0.008 -> 5e-5`（`delay_mult=0.01`） | `'color_mlp'` |
| `mlp_feature_bank` | `nn.Sequential`（默认关闭） | `gaussian_model.py:338-344` | `[ob_view, ob_dist]` | `[N_vis, 4]` | 2 层 Linear，隐藏宽 `50` | `[N_vis, 3]` | `ReLU(True)` / `Softmax(dim=1)` | 与 `feat[:, ::4/2/1]` 加权融合（`50%4!=0` 实测不兼容，L146-156） | `"mlp_featurebank"` | `0.01 -> 1e-5`（`delay_mult=0.01`） | `'mlp_feature_bank'` |
| `mlp_grid` | `nn.Sequential` | `gaussian_model.py:369-373` | `encoding_xyz`（96 维） | `[N_vis, 96]` | 2 层 Linear，隐藏宽 `100` | `[N_vis, 225]` | `ReLU(True)` / `None` | `split` 为 10 路熵分布均值/尺度/权重及步长调节（L60-66） | `"mlp_grid"` | `0.005 -> 1e-5`（`delay_mult=0.01`） | `'grid_mlp'` |
| `mlp_deform` | `Channel_CTX_fea` / `_tiny` | `gaussian_model.py:116-219, 375-379` | `feat_chosen` + `[mean, scale, prob]` | `[N_ch, 50]` + `[N_ch, 150]` | 5 组 3 层 Linear（每组输入 `15..55`） | 3 个 `[N_ch, 50]` | `LeakyReLU` / `None` | 第二高斯混合成分参数预测（L95-97） | `"mlp_deform"` | `0.005 -> 5e-4`（`delay_mult=0.01`） | `'deform_mlp'` |

---

## 3. 论文与源码差异表

> 以下逐模块比对 **Smol-GS v3 论文规范** 与 **Step 2 实现（`SmolGaussianModel` + `smol_renderer` + `train.py`）**，并按类别分为 **A（已正确实现）/ B（可复用需小改）/ C（必须重写或新增）/ D（依赖 Step 4 暂不实现）**。

### 3.1 逐模块差异对照表

| 模块 | 类别 | 论文定义（Smol-GS v3） | 当前源码实现 | 是否一致 | 差异原因 | 对渲染或梯度的影响 | 建议处理方式（Step 3） | 对应论文及源码位置 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Abstract Gaussian 核心参数 | **A** | $\mathbf{x} \in \mathbb{R}^3$, $\mathbf{f} \in \mathbb{R}^8$, $\mathbf{s} \in \mathbb{R}^3$ | `_xyz [N, 3]`, `_feature [N, 8]`, `_scaling_controller [N, 3]`（log-space） | 基本一致（含工程假设） | 论文未明确 $\mathbf{s}$ 的存储空间与 $\mathbf{f}$ 初始化分布 | 连续可微，保证 $\mathbf{s}>0$ | 保留实现，不重复改动 | Sec. 3.3, 3.5, App. B.1; `smol_gaussian_model.py:117-125, 236-271` |
| Viewing Direction & Distance | **A** | $\frac{\mathbf{x}_c - \mathbf{x}}{\|\mathbf{x}_c - \mathbf{x}\|_2}$ 与 $\|\mathbf{x}_c - \mathbf{x}\|_2$ | `compute_view_features` 使用 $\sqrt{\|\mathbf{x}_c-\mathbf{x}\|^2 + \epsilon^2}$（$\epsilon=10^{-6}$） | 一致 | 增加 $\epsilon$ 防止零距离除零 | 方向符号与公式完全一致，零点梯度有限 | 保留复用 | Sec. 3.3 Eq. (2); `smol_renderer.py:42-58` |
| $\mathrm{MLP}_{oct}$ 网络 | **C** | 输入 $3r=48$，3 层，隐藏宽 64，输出 $n_{oct}=8$，ReLU/None，LR $0.008$ 恒定 | 仓库中不存在该模块 | **不一致** | Step 2 暂缓实现 Octree PE | 当前无法消费 48 维二进制 Octree Code | 在 `SmolGaussianModel` 中新增 `mlp_oct` 并加入 optimizer 与序列化 | Sec. 3.2–3.3 Eq. 2, Table A5/A6; `smol_gaussian_model.py:133-163` |
| Octree Code 输入接口与零特征占位 | **C** | $\mathbf{f}_{oct} \in \{0, 1\}^{3R}$ 经 $\mathrm{MLP}_{oct}$ 输出 8 维 | `decode_abstract_gaussians` 仅接受 `pos_encoding`，且默认 `pos_enc_dim=0` 禁止传入 | **不一致** | Step 2 将 `pos_enc_dim` 设 `0` 并绕开接口 | 无法接入 `octree_code`；Step 3 正式训练需 8 维零特征占位 | 新增 `octree_code` 可选输入接口：传入时走 `mlp_oct(octree_code)`，正式训练未传入时显式构造 8 维零 `pos_encoding` 并标记 | Sec. 3.2–3.3 Eq. 2; `smol_renderer.py:143-201` |
| Augmented Feature $\mathbf{f}^*$ | **B** | `concat(f, dir, dist, mlp_oct(f_oct))`，默认 20 维 | `pos_enc_dim=0` 时仅拼接 `[f, dir, dist]` 共 12 维 | **维度不一致** | 缺少 8 维位置编码占位 | 4 个属性 MLP 首层输入维偏少 8 维 | 将默认 `smol_pos_enc_dim` 改为 `8`（20 维），保持 Eq. (2) 拼接顺序 | Sec. 3.3 Eq. 2, App. A.4; `smol_renderer.py:191-201`, `arguments/__init__.py:73` |
| Opacity MLP ($\mathrm{MLP}_o$) | **B** | 输入 $n_f+n_{oct}+4$（20），3 层，隐藏 128，输出 1，ReLU/Tanh，外取 `abs` | `_build_decoder_mlp(12, 128, 1, 3, Tanh())`，外取 `abs` | 结构一致，**输入维不一致** | `pos_enc_dim=0` 致 `in_dim=12` | 若升级至 20 维须同步重设首层 | 通过 `pos_enc_dim=8` 自动升级输入维至 20，保留层数/激活/后处理 | Sec. 3.3 Eq. 3, Table A6; `smol_gaussian_model.py:135-141`, `smol_renderer.py:204-205` |
| Color MLP ($\mathrm{MLP}_c$) | **B** | 输入 20，3 层，隐藏 128，输出 3，ReLU/Sigmoid | `_build_decoder_mlp(12, 128, 3, 3, Sigmoid())` | 结构一致，**输入维不一致** | 同上 | 同上 | 同上 | Sec. 3.3 Eq. 3, Table A6; `smol_gaussian_model.py:142-148`, `smol_renderer.py:223` |
| Rotation MLP ($\mathrm{MLP}_r$) | **B** | 输入 20，3 层，隐藏 128，输出 4，ReLU/None，外部 L2 归一化 | `_build_decoder_mlp(12, 128, 4, 3, None)`，外部 `F.normalize` | 结构一致，**输入维不一致** | 同上 | 同上 | 同上 | Sec. 3.3 Eq. 3–4, Table A6; `smol_gaussian_model.py:149-155`, `smol_renderer.py:224-225` |
| Scaling MLP ($\mathrm{MLP}_s$) | **B** | 输入 20，3 层，隐藏 128，输出 3，ReLU/None，外部 $\mathbf{s}\odot\mathrm{sigmoid}(\cdot)$ | `_build_decoder_mlp(12, 128, 3, 3, None)`，外部 `s_ctrl * sigmoid` | 结构一致，**输入维不一致** | 同上 | 同上 | 同上 | Sec. 3.3 Eq. 3, Table A6; `smol_gaussian_model.py:156-162`, `smol_renderer.py:226-227` |
| 1-to-1 可见性预筛与渲染接口 | **A/B** | 每 splat 最多 1 个渲染高斯；$\mathbf{\Sigma}=\mathbf{R}\mathbf{S}\mathbf{S}^\top\mathbf{R}^\top$ | `prefilter_abstract_gaussians` + `decode_abstract_gaussians` + `render_smol` | 核心一致 | `_validate_rasterizer_inputs` 默认开启会在每次前向同步 GPU | 1-to-1 与保守预筛正确，但校验同步拉低训练吞吐 | 复用主体，增加参数或默认在高速训练循环关闭逐帧全量 `.all()` 同步校验 | Sec. 3.3 Eq. 4–6; `smol_renderer.py:61-140, 255-369` |
| Optimizer 与序列化逻辑 | **B** | 含 $\mathrm{MLP}_{oct}$ 的 LR $0.008$ 恒定调度；完整存取权重 | 7 组 Adam（无 `mlp_oct`）；`capture/restore` 与 `save/load_mlp_checkpoints` 仅存 4 个 MLP | **缺失 `mlp_oct` 与 `save_ply` 别名** | Step 2 未含 `mlp_oct`；`Scene.save` 调 `save_ply` | 未注册 `mlp_oct` 将触发 `verify_optimizer_registration` 断言失败；`Scene.save` 调 `save_ply` 报错 | 增加 `mlp_oct` 优化组/调度/序列化、`octree_depth=16` 配置、升级 `FORMAT_VERSION` 并提供 `save_ply` 代理 | App. A.2 Table A5; `smol_gaussian_model.py:273-414, 500-673` |
| `train.py` 与 `scene/__init__.py` 集成 | **B** | 端到端使用 Abstract Gaussian 与新 MLP 训练渲染 | `train.py` 仍硬编码 `GaussianModel` 与 HAC++ `render` | **未接通** | Step 2 仅完成模块与单元测试，未改 `train.py` | 当前命令行跑 `train.py --representation smol` 仍会执行旧 HAC++ | 在 `train.py` 与 `scene/__init__.py` 按 `representation == "smol"` 分发模型与 `render_smol`，保持 `hac` 零回归 | Sec. 3.6; `train.py:85-99, 149-236, 421-435`, `scene/__init__.py:86-101` |
| Occupancy Octree / Morton Code / 量化去重 / Huffman / `Hash+MLP_h` / 新 ADC | **D** | Sec. 3.1, 3.2, 3.4, 3.5, 3.6 Stage 2–5 | `SmolGaussianModel` 中未实现（`train.py` 在旧 HAC++ 分支中有不同机制） | 暂不实现 | 属于 Step 4 及后续压缩/ADC 阶段任务 | Step 3 阶段显式禁用压缩与 ADC，仅验证属性预测网络 | 维持边界，不在 Step 3 实现 | Sec. 3.1–3.2, 3.4–3.6, Table A6 (`MLP_h`) |

### 3.2 HAC++ 专属逻辑残留核查

| 遗留模块 | `SmolGaussianModel` + `smol_renderer.py` | `GaussianModel` + `gaussian_renderer/__init__.py` + `train.py` | 审计结论 |
| :--- | :--- | :--- | :--- |
| Anchor Feature Bank (`mlp_feature_bank`) | **无残留**（单元测试 `test_no_anchor_offset_structure` 覆盖） | 仍完整保留（`gaussian_model.py:338-344`, `gaussian_renderer/__init__.py:146-156`） | 新模块纯净；`train.py` 需分流隔离 |
| Offset Mask (`_mask`, `binary_grid_masks`) | **无残留** | 仍完整保留（`gaussian_model.py:287, 464-475`, `gaussian_renderer/__init__.py:37, 193-204`） | 新模块纯净；`train.py:172` 需在 `smol` 分支跳过 |
| `n_offsets` 输出扩展与 `einops.repeat` | **无残留**（输出固定 `1, 3, 4, 3`） | 仍完整保留（`gaussian_model.py:348-373`, `gaussian_renderer/__init__.py:160-184`） | 新模块纯净；`train.py:163, 185` 需在 `smol` 分支跳过 |
| Offset 级 Opacity 筛选与回写 (`offset_selection_mask`) | **无残留**（1-to-1 `opacity_mask`） | 仍完整保留（`gaussian_renderer/__init__.py:162-166`, `train.py:152, 215`） | 新模块纯净；`train.py` 需跳过 `training_statis` |
| Anchor 专属属性生成 (`_anchor`, `prefilter_voxel`) | 仅保留只读兼容属性 `get_anchor`（`smol_gaussian_model.py:201-204`） | 仍完整保留（`gaussian_model.py:285`, `gaussian_renderer/__init__.py:287-342`） | `get_anchor` 注释限用于 `train.py:357` 计数日志；`smol` 分支应直接用 `num_gaussians` 与 `prefilter_abstract_gaussians` |

### 3.3 分类模块清单汇总

- **A 类（已正确实现，无须修改）**：`_xyz`/`_feature`/`_scaling_controller` 核心参数定义与 `create_from_pcd` 初始化（`smol_gaussian_model.py:117-125, 222-271`）、`compute_view_features`（`smol_renderer.py:42-58`）、`prefilter_abstract_gaussians`（`smol_renderer.py:61-100`）、`cat/prune/replace_tensors_in_optimizer` 与 `save/load_abstract_ply`（`smol_gaussian_model.py:415-498, 648-729`）。
- **B 类（可复用，需改维度、参数组、校验或接入）**：`mlp_opacity`/`mlp_color`/`mlp_rotation`/`mlp_scaling` 输入维度升级（`smol_gaussian_model.py:133-163`）、`f_aug` 默认拼接维度升级与 `_validate_rasterizer_inputs` 训练性能开关（`smol_renderer.py:103-140, 190-202`）、Optimizer 参数组/LR/序列化扩展及 `save_ply` 别名（`smol_gaussian_model.py:273-413, 500-641`）、`arguments/__init__.py` 默认值调整（L69-75, L167-189）、`train.py` 与 `scene/__init__.py` 分支分发。
- **C 类（必须新增/重写）**：`MLP_oct` 模块定义与前向接口（`smol_gaussian_model.py` 新增）、`octree_code` 输入与 Step 3 显式 8 维零位置特征占位逻辑（`smol_renderer.py` 新增）。
- **D 类（依赖 Step 4 或后续阶段，暂不实现）**：完整 Occupancy Octree、真实 Morton Code 生成、坐标量化与体素去重、Huffman 编码、`Hash(x) + MLP_h` 熵模型与算术编码、Sec. 3.5 新 ADC 及 $\mathcal{L}_o$ 正则。

---

## 4. 当前 Forward 数据流图与逐环节审计

### 4.1 当前前向计算数据流图

```mermaid
flowchart TD
    S0["train.py 当前硬编码调用 HAC++ GaussianModel (未接入 Smol 路径)"] -. 断点 .-> A
    A["SmolGaussianModel: _xyz [N,3], _feature [N,8], _scaling_controller [N,3]"] --> B["get_xyz [N,3], get_feature [N,8], get_scaling_controller exp [N,3]"]
    B --> C{"use_prefilter ?"}
    C -- "True" --> D["prefilter_abstract_gaussians: isotropic s_max, unit quat -> visible_mask [N]"]
    C -- "False" --> E["visible_mask = all True [N]"]
    D & E --> F["索引切片 N -> N_vis: xyz_vis, feat_vis, s_ctrl_vis"]
    F --> G["compute_view_features: view_dir=(x_c-x)/dist [N_vis,3], view_dist [N_vis,1]"]
    M0["缺失 MLP_oct: 当前无 octree_code 接口与零位置特征占位"] -. Step 3 待补 .-> H
    G --> H{"pos_enc_dim == 0 ?"}
    H -- "是 (当前默认)" --> I["f_aug = concat(feat_vis, view_dir, view_dist) [N_vis, 12]"]
    H -- "否 (需外部传 pos_encoding)" --> J["f_aug = concat(feat_vis, view_dir, view_dist, pos_encoding) [N_vis, 12+n_oct]"]
    I & J --> K["mlp_opacity (ReLU/Tanh) -> abs -> opacity_all [N_vis, 1]"]
    K --> L["opacity_mask = opacity_all[:,0] > opacity_threshold -> 筛选 N_vis -> M"]
    L --> M["means3D [M,3], opacity [M,1], f_active [M,D], s_ctrl_active [M,3]"]
    M --> N["mlp_color (ReLU/Sigmoid) -> colors [M, 3]"]
    M --> O["mlp_rotation (ReLU/None) -> F.normalize -> rotations [M, 4]"]
    M --> P["mlp_scaling (ReLU/None) -> s_ctrl_active * sigmoid -> scales [M, 3]"]
    N & O & P --> Q["_validate_rasterizer_inputs (9次设备同步校验)"]
    Q --> R["GaussianRasterizer(means3D, means2D, colors_precomp, opacities, scales, rotations)"]
    R --> S["rendered_image [3, H, W], radii [M], visibility_filter [M]"]
```

### 4.2 关键数据流环节逐项审计

1. **XYZ 的双重参与与梯度通路**：
   - **空间几何**：经 `get_xyz` 提供 `[N, 3]`，先以 `.detach()` 进入 `prefilter_abstract_gaussians` 做视锥边界筛（无梯度）；筛选后 `means3D = xyz_vis[opacity_mask]` 直接传入 `GaussianRasterizer` 产生位置梯度。
   - **视角编码**：`xyz_vis` 参与 `compute_view_features(xyz_vis, camera_center)` 计算 `view_dir` 与 `view_dist`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L42-L58)），因此 4 个属性 MLP 的损失也会经 `f_aug` 反向回传梯度至 `_xyz`。
2. **Feature 参与属性预测**：`get_feature` 直接返回连续参数 `_feature`（无量化与噪声），经 `visible_mask` 切片后拼入 `f_aug` 第 `0:feat_dim` 通道，随后经过 `opacity_mask` 二次切片进入 `mlp_color`、`mlp_rotation`、`mlp_scaling`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L169-L227)）。
3. **Scaling Controller 合成尺度**：`_scaling_controller` 经 `torch.exp` 激活为 `s_ctrl > 0`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L177-L178)），预筛阶段使用各向同性包络球半径 $\max_d s_d$ 保证旋转无关保守性（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L90)），解码阶段按 Eq. (3) 计算 `scales = s_ctrl_active * torch.sigmoid(raw_scale_mod)`（L227）。
4. **Rotation 表示与归一化位置**：`mlp_rotation` 末层无激活，输出 `[M, 4]` 原始四元数后在 `decode_abstract_gaussians` 第 225 行执行 `pc.rotation_activation(raw_rot, dim=-1, eps=1e-8)`（即 `F.normalize`），而后送入 `GaussianRasterizer`。结合 CUDA 光栅化器源码 `forward.cu:L129` 已注释掉内建归一化，外部 `F.normalize` 是保证 $\mathbf{R} \in SO(3)$ 的必需步骤。
5. **Opacity 取值范围与筛选方式**：`mlp_opacity` 末层为 `Tanh()` 输出 `(-1, 1)`，第 205 行取 `torch.abs(raw_opacity)` 得到 `[0, 1)`，第 206 行使用 `opacity_all[:, 0] > opacity_threshold`（默认 `0.0`）筛选有效高斯；负输出经 `abs` 后不会如 HAC++ 那样被当作无效丢弃。核查 CUDA 光栅化器 `submodules/diff-gaussian-rasterization.zip` 内 `forward.cu:L430-431` 可见：`float alpha = min(0.99f, con_o.w * exp(power)); if (alpha < 1.0f / 255.0f) continue;`，即光栅化器内部已在像素级自动跳过极低 alpha 贡献；因此若将 `opacity_threshold` 误设为正值（如 ADC 剪枝阈值 `0.005`），会在前向阶段对低透明度点造成不可逆硬截断，切断其梯度与恢复能力。
6. **Color 取值范围**：`mlp_color` 末层为 `Sigmoid()`，第 223 行直接输出 `(0, 1)` 范围的预计算 RGB `colors`，传入光栅化器 `colors_precomp`（`shs=None`）。
7. **可见性筛选与两级索引映射**：
   `all_indices [N]` $\xrightarrow{\text{visible\_mask}}$ `visible_indices [N_vis]` $\xrightarrow{\text{opacity\_mask}}$ `rendered_to_abstract_idx [M]` $\xrightarrow{\text{radii > 0}}$ `visible_abstract_idx [M_vis]`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L157-L210,L349-L350)），全程保持严格的 `0 <= M_vis <= M <= N_vis <= N` 1-to-1 映射。
8. **位置编码现状**：当前 `SmolGaussianModel` 默认 `pos_enc_dim=0`，直接跳过位置编码拼接；若设置 `pos_enc_dim > 0` 但未显式传入匹配的 `pos_encoding` 张量，`decode_abstract_gaussians` L196-200 会直接抛出 `ValueError`。目前尚无 `MLP_oct`、无 `octree_code` 接口，也无正式训练用的显式 8 维零位置特征占位。

---

## 5. Tensor Shape 变化表

| 阶段 | 张量 / 变量 | 当前 Shape（Step 2, `pos_enc_dim=0`） | 目标 Shape（Step 3, `n_f=8, n_oct=8`） | Dtype / Device | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 模型存储 | `_xyz`, `_feature`, `_scaling_controller` | `[N, 3]`, `[N, 8]`, `[N, 3]` | `[N, 3]`, `[N, 8]`, `[N, 3]` | `float32` / `cuda` | Abstract Gaussian 核心参数 |
| Octree Code（可选） | `octree_code` / `f_oct` | 不存在 | `[N, 48]` 或 `[N_vis, 48]` | `float32`（`{0.0, 1.0}`）/ `cuda` | Step 3 仅对单元测试输入真实 `48` 维二进制码 |
| 视锥预筛 | `visible_mask`, `visible_indices` | `[N]` (`bool`), `[N_vis]` (`int64`) | `[N]` (`bool`), `[N_vis]` (`int64`) | `bool`/`int64` / `cuda` | 保守各向同性包围球筛选 |
| 视角几何 | `view_dir`, `view_dist` | `[N_vis, 3]`, `[N_vis, 1]` | `[N_vis, 3]`, `[N_vis, 1]` | `float32` / `cuda` | `x_c - x` 单位方向与欧氏距离 |
| 位置特征 | `pos_encoding` = `mlp_oct(f_oct)` 或 `zeros` | 无（0 维） | `[N_vis, 8]` | `float32` / `cuda` | 正式训练暂用显式零特征 `[N_vis, 8]` |
| Augmented Feature | `f_aug`（$\mathbf{f}^*$） | `[N_vis, 12]` | `[N_vis, 20]` | `float32` / `cuda` | 顺序：`[f(8), dir(3), dist(1), oct_emb(8)]` |
| Opacity 预测 | `raw_opacity`, `opacity_all`, `opacity_mask` | `[N_vis, 1]`, `[N_vis, 1]`, `[N_vis]` | `[N_vis, 1]`, `[N_vis, 1]`, `[N_vis]` | `float32`/`bool` / `cuda` | `abs(Tanh)` 后筛出 $M \le N_{\text{vis}}$ 个有效点 |
| 有效输入切片 | `means3D`, `opacity`, `f_active`, `s_ctrl_active` | `[M, 3]`, `[M, 1]`, `[M, 12]`, `[M, 3]` | `[M, 3]`, `[M, 1]`, `[M, 20]`, `[M, 3]` | `float32` / `cuda` | 避免为不可见/零透明度点计算剩余 3 个 MLP |
| 其余属性解码 | `colors`, `rotations`, `scales` | `[M, 3]`, `[M, 4]`, `[M, 3]` | `[M, 3]`, `[M, 4]`, `[M, 3]` | `float32` / `cuda` | `Sigmoid`、`L2 normalize`、`s_ctrl * Sigmoid` |
| 光栅化输入/输出 | `rendered_image`, `radii`, `visibility_filter` | `[3, H, W]`, `[M]`, `[M]` | `[3, H, W]`, `[M]`, `[M]` | `float32`/`int32`/`bool` / `cuda` | 调用未修改的 `GaussianRasterizer` |
| 索引回溯 | `rendered_to_abstract_idx`, `visible_abstract_idx` | `[M]`, `[M_vis]` | `[M]`, `[M_vis]` | `int64` / `cuda` | 指向全局 `[0, N-1]` 的 1-to-1 索引 |

---

## 6. 潜在数值稳定性与工程风险问题

1. **`abs(Tanh(x))` 在零点不可微、死点筛选边界与禁止迁移 HAC++ 机制**（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L140)、[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L204-L206)）：
   当 `raw_opacity == 0.0` 时，`torch.abs` 在 PyTorch 中返回 0 梯度，同时被 `opacity_all[:, 0] > 0.0` 截断不参与光栅化；当 `raw_opacity` 在 0 附近跨符号震荡时梯度符号瞬间反转，属于论文 Eq. (3) 固有数学特性，需关注初期收敛是否出现大量高斯被硬过滤。同时严禁迁移 HAC++ 负值剔除机制、严禁将 ADC 剪枝阈值 `0.005` 误用作前向过滤阈值；Step 3 单测必须显式覆盖 `raw_opacity < 0` 经 `abs` 后正常渲染并回传非零梯度。
2. **四元数 `raw_rot` 接近零向量时归一化失效**（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L138-L140,L225)）：
   `F.normalize(raw_rot, dim=-1, eps=1e-8)` 在 `||raw_rot|| < 1e-8` 时结果模长趋近 0 而非 1，既会触发 `_validate_rasterizer_inputs` 第 139 行的 `allclose(..., 1.0)` 异常，又会在光栅化器 `forward.cu:L129`（已注释归一化）中产生退化零旋转矩阵。
3. **`exp(_scaling_controller)` 上溢与 `sigmoid` fp32 下溢中断校验**（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L178)、[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L130-L133,L227)）：
   `_scaling_controller > 88.7` 时 `exp` 上溢为 `inf`；若 `raw_scale_mod < -88` 或极小乘积在 fp32 下溢为 `0.0`，会触发 `_validate_rasterizer_inputs` 第 130 行 `torch.all(scales > 0)` 报错中断训练。
4. **`_validate_rasterizer_inputs` 默认开启引发全链路 GPU 同步瓶颈**（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L103-L140,L266)）：
   `render_smol` 默认 `validate_inputs=True`，每次前向均执行 9 次 `.all().item()` / `.allclose()` 等操作，每次都会强制阻塞 CUDA 流同步到 CPU，在 `train.py` 数万次迭代中会严重降低 FPS 与训练速度。
5. **`compute_view_features` 的 $\epsilon = 10^{-6}$ 平滑保护特性**（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L45,L56)）：
   使用 $\sqrt{\|\Delta\|^2 + \epsilon^2}$ 避免了相机与 splat 重合时产生 `0/0` 或 `sqrt(0)` 反向传播 `Inf/NaN`；仅当 $\|\mathbf{x}_c - \mathbf{x}\| \lesssim 10^{-4}$ 时方向矢量略小于单位长度，属于安全合理的工程保护。
6. **Step 3 零位置特征占位对 `MLP_oct` 的零梯度特性**：
   正式训练若直接传入显式 8 维零位置特征而不经过 `MLP_oct` 计算图，则 `MLP_oct` 参数不会产生任何梯度（也不会更新），与单元测试中传入随机 48 维二进制 `octree_code` 验证 `MLP_oct` 梯度连通性是两条独立分支，必须在代码注释、日志和单元测试中严格区分。
7. **`prefilter_abstract_gaussians` 对异常超大尺度的敏感性**（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L90)）：
   在正常有限值范围内，使用 $\max_d s_d$ 的各向同性球是严格几何保守上界；但若 `_scaling_controller` 出现异常上溢为 `inf/nan`，`visible_filter` 的剔除结果将不可预测。
8. **`train.py` 与 `Scene.save` 尚未对接导致集成断裂**（[train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py#L85)、[scene/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py#L100)、[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L648)）：
   `SmolGaussianModel` 缺失 `save_ply` 方法名，`train.py` 缺失 `--representation smol` 分支分发及针对 Step 3 暂禁模块（ADC、编码、熵率损失）的分支隔离。

---

## 7. 可复用模块清单

| 文件路径 | 类 / 函数 / 行号 | Step 3 复用方式 |
| :--- | :--- | :--- |
| [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L24-L46) | `_build_decoder_mlp` (L24-46) | **直接复用**，直接支持构造 3 层隐藏维 64、输出无激活的 `mlp_oct` |
| [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L206-L271) | `_validate_parameter_consistency`, `_compute_initial_dist2`, `create_from_pcd` (L206-271) | **直接复用** |
| [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L415-L498) | `_update_optimizer_tensor`, `replace/cat/prune_tensors_in_optimizer` (L415-498) | **直接复用** |
| [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L642-L729) | `save_abstract_ply`, `load_abstract_ply` (L642-729) | **直接复用**（仅需补充 `save_ply` 别名） |
| [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L18-L140) | `_make_raster_settings`, `compute_view_features`, `prefilter_abstract_gaussians`, `_validate_rasterizer_inputs` (L18-140) | **直接复用**（仅建议暴露或控制校验开关） |
| [general_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/general_utils.py#L29-L62) | `get_expon_lr_func` (L29-62) | **直接复用**（与 Eq. 9 指数衰减调度数学等价） |
| [loss_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/loss_utils.py)、[cameras.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/cameras.py)、[dataset_readers.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/dataset_readers.py) | 全文件 | **直接复用** |
| `submodules/diff-gaussian-rasterization` | `GaussianRasterizer`, `GaussianRasterizationSettings` | **只读复用**（禁止修改 CUDA 光栅化器） |
| [test_smol_representation.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_representation.py)、[test_smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_renderer.py) | 测试夹具 `make_synthetic_pcd`, `make_camera`, `make_front_and_back_pcd` | **直接复用并扩展 Step 3 单测** |

---

## 8. 待确认的论文实现细节

> 本节仅忠实记录 Smol-GS v3 原文中未明确写明或存在解读歧义的工程细节，不自行编造结论。

1. **Table A6 `Layers = 3` 的线性层数量定义**：
   - Table A6 列出所有 6 个 MLP 的 `Layers = 3`，但 App. A.4 正文使用单数表述 *"activation types of the hidden layer and output layer"*。
   - 参数量估算对比：若为 **3 个 `nn.Linear` 层**（即 2 个隐藏层：`in -> H -> H -> out`），6 个 MLP 总参数量为 `118,059`（fp32 约 `0.450 MB`，fp16 约 `0.225 MB`，zip 压缩后接近 Table 1 报告的 `0.143–0.169 MB`）；若为 **2 个 `nn.Linear` 层**（即 1 个隐藏层：`in -> H -> out`），总参数量仅 `31,339`（fp32 也仅 `0.120 MB`，低于 Table 1 中 Deep Blending 报告的 `0.169 MB`）。当前仓库 `_build_decoder_mlp` 按 3 个 `nn.Linear` 层实现，保留 `mlp_num_layers` 可配置开关并标注该工程推断。
2. **Augmented Feature 拼接顺序的表述差异**：
   - 正文 Eq. (2) 写为 $\mathrm{concat}(\mathbf{f}, \text{dir}, \text{dist}, \mathrm{MLP}_{oct}(\mathbf{f}_{oct}))$，而 App. A.4 文字叙述依次列出了 `f`, `oct`, `dir`, `dist`。由于紧接在后的 4 个 MLP 首层为全连接线性变换，训练等价，但为确保代码与 checkpoint 兼容，工程上严格以 Eq. (2) 为准。
3. **$\mathrm{MLP}_{oct}$ 输入 $\mathbf{f}_{oct}$ 的数值化方式**：
   - Sec. 3.2 定义 $\mathbf{f}_{oct} \in \{0, 1\}^{3R}$，未明写送入 `MLP_oct` 时是以 `{0.0, 1.0}` 浮点传入还是映射到 `{-1.0, +1.0}`。Step 3 单元测试将按字面定义 `{0.0, 1.0}` (`float32`) 实现，并在代码注释中标明该假设。
4. **Stage 1–4 未量化坐标阶段是否启用真实 `MLP_oct`**：
   - 论文 Sec. 3.2 描述 $\mathbf{f}_{oct}$ 源自 Sec. 3.1 的八叉树划分，但 Sec. 3.6 将坐标量化（Coordinate compression）放在 Stage 5（30k–35k）。论文未明写前 4 阶段（0–30k）是用连续坐标动态构建八叉树索引送入 `MLP_oct`，还是先跳过/占位。该问题将在 Step 4 接入真实 Octree 时进一步核查，Step 3 按任务边界在正式训练中使用显式 8 维零位置特征占位。
5. **Scaling Controller $\mathbf{s}$ 的存储空间**：
   - 论文 Eq. (3) 仅给出 $\mathbf{s} \in \mathbb{R}^3$，未明写是否采用 log-space + `exp` 激活；当前仓库沿用 3DGS 惯例采用 log-space 存储以保证 $\mathbf{s} > 0$。
6. **Opacity 前向渲染过滤阈值**：
   - Sec. 3.5 / App. A.3 给出剪枝阈值 $\tau_o = 0.005$，但未明写前向渲染是否过滤或按 `0.0` / `0.005` 过滤；当前仓库默认 `opacity_threshold = 0.0`。
7. **坐标学习率是否乘 `spatial_lr_scale` 与特征初始化/MLP 初始化细节**：
   - Table A5 给出 $\mathbf{x}$ 学习率 `0.0002 -> 1e-5`（未写明是否乘以场景半径 `spatial_lr_scale`）；Sec. 3.5 仅称随机初始化 $\mathbf{f}$（未指定分布与标准差）；全篇未提及各 MLP 的特殊权重初始化或 `bias` 偏移设置（当前沿用 PyTorch 默认 Kaiming Uniform）。
