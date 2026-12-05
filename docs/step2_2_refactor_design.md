# Step 2.2：Smol-GS Abstract Gaussian 表示重构方案

> 本文档严格依据 [step2_1_hac_architecture.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step2_1_hac_architecture.md) 的源码审计结果，以及 Smol-GS v3 原文（`https://arxiv.org/html/2512.00850v3`，重点核对 Section 3.3、3.5、3.6、Appendix A 与 Appendix B.1）制定，目前仅作设计评审，未修改任何业务源码。

---

## 0. 方案边界、论文依据与原版保留策略

### 0.1 算法与源码依据边界

本文档在所有设计细节中严格区分三类信息来源：

1. **论文明确规定**：直接来自 Smol-GS v3（Haishan Wang, Mohammad Hassan Vali, Arno Solin，arXiv:2512.00850v3）正文公式与附录表格：
   - **Sec. 3.3**：Neural Gaussian splats 表示、Eq. (2) 特征拼接、Eq. (3) 属性解码与 `scaling_controller` 调制、Eq. (4)–(6) 协方差构造与光栅化。
   - **Sec. 3.5**：SfM 初始化、随机特征初始化、基于坐标梯度的克隆 densification 与基于透明度的 pruning 概念、$\mathcal{L}_o$ 稀疏正则概念。
   - **Sec. 3.6**：5 阶段训练流程与总优化目标 Eq. (8)。
   - **Appendix A（A.1–A.4）**：Eq. (9) 学习率指数衰减公式、Table A5 初始与终止学习率、Table A6 各 MLP 结构超参数（层数、隐藏维、激活函数、输出维度）。
   - **Appendix B.1**：特征维度消融实验（$n_f \in \{4, 6, 8, 16, 24\}$，默认 $n_f = 8$）。
2. **源码已有实现**：来自本地 HAC++ 仓库基线 commit `46e3c4f` 的真实代码（精确到文件名与行号）。
3. **临时工程方案与不确定性标注**：凡论文未显式写明实现细节之处，以及 Step 2 阶段按约束暂未实现 Octree 位置编码、量化与压缩而引入的临时方案，均明确标注为不确定项或临时方案，绝不伪造论文依据。

### 0.2 保留原版 HAC++ 的隔离重构策略

为同时满足保留原始 HAC++ 可运行版本、不覆盖既有结果及最小修改原则，采用 **模块隔离 + CLI 表示切换** 方案：

- **分支策略**：后续实施代码前新建独立分支（例如 `feat/smol-gs-step2`），保持 `main` 为原始 HAC++ 纯净基线。
- **代码隔离方案（推荐）**：
  - 保留原版 [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py) 与 [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py) **零修改**。
  - 新增独立表示类文件 `scene/smol_gaussian_model.py`（定义 `SmolGaussianModel`）与独立渲染器文件 `gaussian_renderer/smol_renderer.py`。
  - 在 `arguments/__init__.py` 中新增 `--representation {hac, smol}` 参数（默认 `hac`），在 `train.py` 与 `scene/__init__.py` 中按该参数分发模型类与渲染函数。
- **方案对比**：相比直接在 `GaussianModel` 内部用大量 `if/else` 分支原地改写，模块隔离彻底避免了 Anchor-Offset 与 Abstract Gaussian 之间因成员变量、MLP 输出维度、PLY 格式、Adam 状态组不同而产生回归风险，也使原版 HAC++ 与新表示可以在同一代码库内做严格对照实验。

---

## 1. 目标数据结构设计

Smol-GS 将场景表示为 $N$ 个相互独立的 Neural / Abstract Gaussian Splats（Sec. 3.3），彻底消除 Anchor 与 Offset 的一对多层级。每个 Abstract Gaussian 仅由 3 个核心可学习张量描述，并对应最多 1 个渲染 Gaussian。

### 1.1 核心参数对比表

| 目标成员变量 | Tensor Shape | 数学含义 | 初始化方法 | 参数化与激活 | 是否独立优化 | 依据分类 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `_xyz` | `[N, 3]` | Splat 3D 中心坐标 $\mathbf{x}$ | SfM 原始点云直接初始化（不做 `voxelize_sample`） | 恒等映射（无激活、无体素网格取整） | 是，Adam（`0.0002 -> 1e-5`） | 论文 Sec. 3.3, 3.5, Table A5（存在不确定性 1） |
| `_feature` | `[N, feat_dim]`，默认 `[N, 8]` | 抽象局部特征 $\mathbf{f}$，编码颜色、透明度、形变与视角材质线索 | 随机初始化 | 恒等映射（无激活约束） | 是，Adam（恒定 `0.0075`） | 论文 Sec. 3.3, 3.5, App. B.1, Table A5（存在不确定性 2） |
| `_scaling_controller` | `[N, 3]` | 尺度控制上界参数 $\mathbf{s}$ 的对数表示（splat size bound） | SfM 点云 `distCUDA2` 最近邻距离对数均值 | 对数空间存储，经 `torch.exp` 激活输出正值 $\mathbf{s} \in \mathbb{R}_+^3$ | 是，Adam（`0.01 -> 0.002`） | 论文 Sec. 3.3 Eq. (3), Sec. 3.5, Table A5（存在不确定性 3） |

### 1.2 逐参数详细说明与论文核对

#### 1. 中心坐标 `_xyz`（`[N, 3]`）

- **数学含义**：每个独立 Abstract Gaussian 在世界坐标系下的 3D 均值位置 $\mathbf{x}_i \in \mathbb{R}^3$（Sec. 3.3）。
- **初始化方法**：Sec. 3.5 明确指出 *“Following 3DGS, we initialize coordinates $\mathbf{x}$ and scaling controllers $\mathbf{s}$ from SfM point clouds”*。因此在 `create_from_pcd` 中直接使用输入点云 `pcd.points`（`[N, 3]`），**移除** HAC++ 中用于构造离散 Anchor 网格的 `voxelize_sample`（`scene/gaussian_model.py:568`）。
- **参数化与激活**：连续实数空间直接优化；移除 HAC++ `get_anchor`（`scene/gaussian_model.py:506-511`）中的 `voxel_size` STE 体素取整（Smol-GS 的坐标八叉树量化属于 Stage 5，即 Sec. 3.1/3.6，不在 Step 2 阶段开启）。
- **独立优化与不确定性 1**：Table A5 明确列出 $\mathbf{x}$ 的初始学习率 $\eta_0 = 0.0002$、终止学习率 $\eta_{\text{end}} = 1 \times 10^{-5}$，在 $I = 30{,}000$ 步内按 Eq. (9) 指数衰减。论文未明确说明 `0.0002` 是否像 Inria 3DGS 一样乘以 `spatial_lr_scale`（对于半径较大的无界场景如 Mip-NeRF 360，乘与不乘会影响位置更新幅度）。设计方案提供配置开关 `scale_xyz_lr_by_extent: bool = False`，默认严格采用 Table A5 字面值 `0.0002`，同时保留开关便于后续对照验证。

#### 2. 抽象特征 `_feature`（`[N, feat_dim]`，默认 `feat_dim = 8`）

- **数学含义**：Sec. 3.3 定义每个 splat 持有特征向量 $\mathbf{f} \in \mathbb{R}^{n_f}$，压缩表达外观（颜色、透明度）、几何变换与视角相关材质线索。
- **特征维度可配置性**：Sec. 3.3 与 App. A.4 默认 $n_f = 8$，但 App. B.1 在 $n_f \in \{4, 6, 8, 16, 24\}$ 上进行了消融实验。因此 `feat_dim` 必须作为可配置参数（默认 `8`）传入 `SmolGaussianModel` 及各 MLP 构造器，绝不能像 HAC++ `Channel_CTX_fea`（`scene/gaussian_model.py:116-219`）那样硬编码通道维度。
- **初始化方法与不确定性 2**：Sec. 3.5 与 3.6 均只写明 *“The features $\mathbf{f}$ are initialized randomly”*，未给出随机分布类型与标准差。临时工程方案采用零均值小方差高斯初始化 `torch.randn(N, feat_dim) * feat_init_std`（默认 `feat_init_std = 0.01`，通过配置参数暴露），避免初始时刻 MLP 饱和并保持与后续特征量化尺度兼容。
- **独立优化**：Table A5 规定 $\mathbf{f}$ 使用 Adam 恒定学习率 $\eta_0 = \eta_{\text{end}} = 0.0075$，无额外激活函数。

#### 3. 尺度控制器 `_scaling_controller`（`[N, 3]`）

- **数学含义及与标准 3DGS Scale 的本质区别**：
  - 在标准 3DGS 中，每个高斯存储的 `scaling` 经过激活后直接就是协方差分解 $\mathbf{\Sigma} = \mathbf{R}\mathbf{S}\mathbf{S}^\top\mathbf{R}^\top$ 的三轴半轴长。
  - 在 Smol-GS Sec. 3.3 中，$\mathbf{s} \in \mathbb{R}^3$ 是 **Scaling Controller**（论文原文称为 *splat size bound*），它**不是**最终渲染尺度。最终参与协方差构造的渲染尺度 $\mathbf{s}^*$ 由 $\mathbf{s}$ 与 $\mathrm{MLP}_s$ 的视角条件预测共同决定（Eq. (3)）：
    $$\mathbf{s}^* = \mathbf{s} \odot \mathrm{sigmoid}\left(\mathrm{MLP}_s(\mathbf{f}^*)\right)$$
  - 论文明确解释引入 $\mathbf{s}$ 的原因（Sec. 3.3）：仅依靠 $\mathrm{MLP}_s$ 直接预测尺度会导致训练不稳定和崩溃；通过 `sigmoid` 输出 $(0, 1)$ 调制系数乘以上界控制器 $\mathbf{s}$，既赋予了尺度视角自适应调制能力，又为每个 splat 提供了稳定的物理尺度上界。
  - 与 HAC++ 的区别：HAC++ 的 `_scaling` 为 6 维（`[N, 6]`），前 3 维控制 Anchor 下 $K$ 个 Offset 的空间分布半径，后 3 维作为渲染基尺度且在剪枝时被硬截断至 `<= 0.05`；Smol-GS 移除了 Offset 空间，因此每个 splat 仅保留 3 维控制上界 $\mathbf{s} \in \mathbb{R}^3$，且不做 `<= 0.05` 的 HAC++ 专用截断。
- **初始化方法**：参照 Sec. 3.5 *“Following 3DGS, we initialize coordinates $\mathbf{x}$ and scaling controllers $\mathbf{s}$ from SfM point clouds”*，使用与 3DGS/HAC++ 相同的 `distCUDA2` 最近邻距离初始化：
  $$\text{dist}^2 = \max(\text{distCUDA2}(\mathbf{x}_0), 10^{-7}), \quad \_scaling\_controller = \log(\sqrt{\text{dist}^2}).\text{unsqueeze}(-1).\text{repeat}(1, 3)$$
- **参数化方式与不确定性 3**：论文正文与附录未明写优化器内部对 $\mathbf{s}$ 是否采用 log-space 参数化，仅写明 $\mathbf{s} \in \mathbb{R}^3$ 并在 Eq. (3) 中作为正尺度上界参与 $\mathbf{s}^* = \mathbf{s} \odot \mathrm{sigmoid}(\mathrm{MLP}_s(\mathbf{f}^*))$。如果直接以无约束实数存储 $\mathbf{s}$，Adam 优化可能将其推向负值导致协方差缩放符号翻转；若按 3DGS 惯例在 log-space 存储 `_scaling_controller` 并通过 `get_scaling_controller = torch.exp(_scaling_controller)` 激活，则可严格保证 $\mathbf{s} > 0$ 且使 Table A5 规定的较大初始学习率 $\eta_0 = 0.01 \to \eta_{\text{end}} = 0.002$ 在对数尺度下保持平稳更新。本设计采用 **log-space 存储 + `exp` 激活**，并明确标为基于 3DGS 惯例的工程选择。

---

## 2. 需要删除的 HAC++ 结构及影响面分析

从 Anchor-Offset 架构迁移到独立 Abstract Gaussian 表示时，必须彻底消除所有 $1 \to K$ 结构与依赖。在隔离模式下，这些结构不会出现在 `SmolGaussianModel` 与 `smol_renderer` 中；若后续合并或清理旧路径，下表列出需删除的 6 类结构及受影响函数清单。

| 被移除的 HAC++ 结构 | 原源码位置与行号 | 删除后直接受影响的函数与下游依赖 | 处理方式（Step 2） |
| :--- | :--- | :--- | :--- |
| **1. Anchor-Offset 生成关系**（$\mu = a + s^{\text{off}} \odot o$，`all_xyz` 偏移生成） | `gaussian_renderer/__init__.py:190-191`；`scene/gaussian_model.py:938` | `generate_neural_gaussians` 中心坐标合成、`anchor_growing` 候选点坐标生成 | 在 `smol_renderer` 中直接使用 `xyz`；旧 `anchor_growing` 禁用 |
| **2. Offset 坐标参数 `_offset` 与 6D `_scaling` 前 3 维** | `scene/gaussian_model.py:286, 570, 585, 748, 808` | `create_from_pcd`、`training_setup`、`update_learning_rate`、`save_ply`/`load_ply_sparse_gaussian`、`cat_tensors_to_optimizer`、`_prune_anchor_optimizer`（`scales[:, 3:]` L888-900）、`prefilter_voxel`（`scales[:, :3]` L337）、`conduct_encoding/decoding`、`estimate_final_bits` | `SmolGaussianModel` 无 `_offset`；`_scaling_controller` 降为 3 维；`prefilter_abstract_gaussians` 直接用 3 维 `get_scaling_controller` |
| **3. Offset Mask `_mask`（`[N, K+1, 1]`）与衍生掩码** | `scene/gaussian_model.py:287, 464-475, 571, 586`；`gaussian_renderer/__init__.py:37, 193-204`；`train.py:172-174` | `get_mask`（硬编码 `[:, :10, :]`）、`get_mask_anchor`、训练期乘法门控、推理期 `the_mask` 硬过滤、`train.py` mask 比特率统计、`conduct_encoding/decoding` | 完全删除 `_mask`；渲染期仅用 `opacity > opacity_threshold` 筛选 |
| **4. Intra-anchor Context 与遗留冗余参数**（`Channel_CTX_fea*`, `_rotation`, `_opacity`, `max_radii2D`, `mlp_feature_bank`） | `scene/gaussian_model.py:116-219, 293-295, 338-344, 375-379` | `mlp_deform` 前向与优化器组；`_rotation`（曾被 `prefilter_voxel` L333 读取）；`_opacity`（无前向用途却占 PLY 与 Adam）；`mlp_feature_bank`（要求 `C % 4 == 0`） | `SmolGaussianModel` 全部移除；`prefilter_abstract_gaussians` 传入无梯度单位四元数 `[1,0,0,0]` |
| **5. 基于 `n_offsets` 的网络输出与张量扩展** | `scene/gaussian_model.py:239, 265, 348-373`；`gaussian_renderer/__init__.py:160-184`；`arguments/__init__.py:51` | `mlp_opacity` 输出 `K`、`mlp_color` 输出 `3K`、`mlp_cov` 输出 `7K`、`mlp_grid` 输出含 `6K`、`einops.repeat` 扩维、`concatenated_all` 拼接拆分、`train.py:163, 185` 比特分母 | 4 个独立解码 MLP 输出维度固定为 `1, 3, 4, 3`；完全不使用 `n_offsets` 和 `repeat` |
| **6. Anchor 级与 Offset 级索引转换** | `scene/gaussian_model.py:599-601, 855-872, 1011-1065`；`train.py:152, 213-224` | `offset_gradient_accum [N*K, 1]`、`offset_denom [N*K, 1]`、`training_statis` 两级 `combined_mask` 回写、`adjust_anchor` 中 `.view([-1, K])` 与尾部 `padding` | Step 2 暂不实现旧式统计与 ADC，彻底消除 `[N]` 与 `[N*K]` 之间的一切形变映射 |

---

## 3. 新 `GaussianModel`（`SmolGaussianModel`）设计

在新建模块 `scene/smol_gaussian_model.py` 中实现 `SmolGaussianModel(nn.Module)`，结构、优化器与 MLP 定义严格对齐 Smol-GS v3 Sec. 3.3、3.5 与 Appendix A（Table A5, Table A6）。

### 3.1 成员变量定义

```python
class SmolGaussianModel(nn.Module):
    def __init__(
        self,
        feat_dim: int = 8,                 # 论文 Sec. 3.3 / App. A.4: n_f = 8 (App. B.1 可配置)
        pos_enc_dim: int = 0,              # Step 2 临时为 0; 后续 Step接入 MLP_oct 时置为 n_oct = 8
        mlp_hidden_dim: int = 128,         # 论文 Table A6: Hidden Dim = 128
        mlp_num_layers: int = 3,           # 论文 Table A6: Layers = 3 (默认 3 层 Linear)
        feat_init_std: float = 0.01,       # 不确定性 2: 随机特征初始化标准差
        scale_xyz_lr_by_extent: bool = False,  # 不确定性 1: xyz lr 是否乘 spatial_lr_scale
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.pos_enc_dim = pos_enc_dim
        self.mlp_hidden_dim = mlp_hidden_dim
        self.mlp_num_layers = mlp_num_layers
        self.feat_init_std = feat_init_std
        self.scale_xyz_lr_by_extent = scale_xyz_lr_by_extent

        # 1. 核心可学习 Abstract Gaussian 参数 (数量 N)
        self._xyz = torch.empty(0)                 # [N, 3]
        self._feature = torch.empty(0)             # [N, feat_dim]
        self._scaling_controller = torch.empty(0)  # [N, 3] (log-space)

        # 2. 激活函数
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.rotation_activation = torch.nn.functional.normalize

        # 3. 四个独立解码 MLP (Table A6)
        # 输入维度: feat_dim + pos_enc_dim + 3 (view dir) + 1 (distance)
        mlp_in_dim = self.feat_dim + self.pos_enc_dim + 4
        # mlp_opacity: ReLU / Tanh, out_dim=1 (前向再取 abs, Eq. 3)
        # mlp_color:   ReLU / Sigmoid, out_dim=3
        # mlp_rotation: ReLU / None, out_dim=4 (前向 L2 normalize)
        # mlp_scaling: ReLU / None, out_dim=3 (前向经 sigmoid 乘 scaling_controller, Eq. 3)

        self.optimizer = None
        self.spatial_lr_scale = 0.0
        self.percent_dense = 0.0
```

**MLP 层数与论文对照说明（不确定性 4）**：
Table A6 给出 `MLP_o / MLP_c / MLP_r / MLP_s` 均为 `Input Dim = n_f + n_oct + 4`、`Layers = 3`、`Hidden Dim = 128`、`Output Dim = 1 / 3 / 4 / 3`。按 PyTorch 常见表达，`Layers = 3` 对应 3 层线性映射：`Linear(in, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, out)` 再接输出激活（`Tanh` / `Sigmoid` / 无）。通过参数 `mlp_num_layers = 3` 构造该结构，与论文 Table A6 保持一致，同时便于若官方代码另有层数约定时单点调整。

### 3.2 Getter 与只读属性接口

```python
@property
def num_gaussians(self) -> int:
    return int(self._xyz.shape[0])

@property
def get_xyz(self) -> torch.Tensor:
    # Step 2 无八叉树坐标量化, 直接返回连续坐标 [N, 3]
    return self._xyz

@property
def get_feature(self) -> torch.Tensor:
    # Step 2 无特征量化, 直接返回抽象特征 [N, feat_dim]
    return self._feature

@property
def get_scaling_controller(self) -> torch.Tensor:
    # log-space 转为正值上界 s > 0, shape [N, 3]
    return self.scaling_activation(self._scaling_controller)

@property
def get_opacity_mlp(self) -> nn.Module: return self.mlp_opacity

@property
def get_color_mlp(self) -> nn.Module: return self.mlp_color

@property
def get_rotation_mlp(self) -> nn.Module: return self.mlp_rotation

@property
def get_scaling_mlp(self) -> nn.Module: return self.mlp_scaling
```

### 3.3 临时兼容层说明（严格限定边界）

为减少 `train.py` 与 `scene/__init__.py` 在 Step 2 的修改面积，仅保留以下最小兼容代理，严禁在新逻辑中扩展其用途：

| 兼容接口名 | 实际语义 | 允许使用范围 | 后续移除条件 |
| :--- | :--- | :--- | :--- |
| `get_anchor`（只读 `@property`） | 直接返回 `self.get_xyz`（`[N, 3]`），**非**体素量化 Anchor | 仅允许用于 `train.py:357` TensorBoard `total_points` 标量记录或通用计数检查 | Step 4/5 将 `train.py` 日志统一改为 `gaussians.num_gaussians` 后删除 |
| `load_ply_sparse_gaussian(path)` | 内部直接委托给 `self.load_ply(path)` | 仅允许 `scene/__init__.py:87` `Scene.__init__` 统一调用入口 | 在 `Scene.__init__` 按 `--representation` 分发 `load_ply` 后删除 |

禁止保留任何 `get_mask`、`get_mask_anchor`、`get_scaling`（旧 6 维语义）、`get_cov_mlp`、`get_grid_mlp`、`get_deform_mlp` 伪装接口；任何误调用旧压缩/致密化路径的代码必须立即触发错误。

### 3.4 初始化接口

```python
def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
    self.spatial_lr_scale = spatial_lr_scale
    points = np.asarray(pcd.points, dtype=np.float32)  # 不做 voxelize_sample!
    fused_point_cloud = torch.tensor(points, dtype=torch.float32, device="cuda")
    num_pts = fused_point_cloud.shape[0]

    # 1. scaling_controller: 参考 3DGS 使用 distCUDA2 初始化至 log-space [N, 3]
    dist2 = torch.clamp_min(distCUDA2(fused_point_cloud).float().cuda(), 1e-7)
    scale_ctrl = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)

    # 2. feature: 随机初始化 [N, feat_dim] (Sec. 3.5 / 3.6)
    features = torch.randn((num_pts, self.feat_dim), dtype=torch.float32, device="cuda") * self.feat_init_std

    self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
    self._feature = nn.Parameter(features.requires_grad_(True))
    self._scaling_controller = nn.Parameter(scale_ctrl.requires_grad_(True))
```

### 3.5 Optimizer 参数组与学习率调度（对齐 Table A5 & Eq. (9)）

`training_setup(self, training_args)` 注册 **7 个** Adam 参数组（`eps=1e-15`），学习率直接对齐论文 Appendix A.2 Table A5，使用仓库已有的 `get_expon_lr_func`（`utils/general_utils.py:29-62`，其 `log_lerp` 公式与论文 Eq. (9) $\eta_i = \exp((1-t)\log(\eta_0) + t\log(\eta_{\text{end}}))$ 数学等价，当 `lr_delay_steps=0` 时无额外延迟缩放）：

| 参数组 `"name"` | 对应张量 / 模块 | Table A5 $\eta_0$ | Table A5 $\eta_{\text{end}}$ | `max_steps` $I$ | 调度器说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `"xyz"` | `[self._xyz]` | `0.0002`（可选乘 `spatial_lr_scale`） | `1e-5`（可选乘 `spatial_lr_scale`） | `30_000` | 指数衰减（不再像 HAC++ 那样置 `0.0`） |
| `"feature"` | `[self._feature]` | `0.0075` | `0.0075` | `30_000` | 恒定学习率（`eta_0 == eta_end`） |
| `"scaling_controller"` | `[self._scaling_controller]` | `0.01` | `0.002` | `30_000` | 指数衰减 |
| `"mlp_opacity"` | `self.mlp_opacity.parameters()` | `0.002` | `2e-5` | `30_000` | 指数衰减 |
| `"mlp_color"` | `self.mlp_color.parameters()` | `0.008` | `5e-5` | `30_000` | 指数衰减 |
| `"mlp_rotation"` | `self.mlp_rotation.parameters()` | `0.004` | `0.004` | `30_000` | 恒定学习率 |
| `"mlp_scaling"` | `self.mlp_scaling.parameters()` | `0.004` | `0.004` | `30_000` | 恒定学习率 |

`update_learning_rate(self, iteration)` 在每步迭代更新上述 7 个参数组的学习率。注意论文 Table A5 中 `MLP_h`、`MLP_oct`、`Hash` 将在后续实现对应模块时再加入优化器。

### 3.6 参数保存与加载接口

1. **Smol-GS PLY 格式**（`save_ply(path)` / `load_ply(path)`）：
   - 移除 `f_offset_*`, `f_mask_*`, `opacity`, `rot_*` 以及 6 维 `scale_*`。
   - 仅存储顶点属性：`x, y, z, nx, ny, nz`（normals 置 0 占位以兼容常规点云工具）、`f_abstract_0 .. f_abstract_{feat_dim-1}`、`scale_ctrl_0, scale_ctrl_1, scale_ctrl_2`。
   - 总维度为 `6 + feat_dim + 3`（默认 `feat_dim=8` 时每点仅 17 个 `float32`，显著小于 HAC++ 的 96 个 `float32`）。
2. **MLP Checkpoint 格式**（`save_mlp_checkpoints(path)` / `load_mlp_checkpoints(path)`）：
   ```python
   torch.save({
       "format_version": "smol_gs_step2",
       "feat_dim": self.feat_dim,
       "pos_enc_dim": self.pos_enc_dim,
       "mlp_hidden_dim": self.mlp_hidden_dim,
       "mlp_num_layers": self.mlp_num_layers,
       "mlp_opacity": self.mlp_opacity.state_dict(),
       "mlp_color": self.mlp_color.state_dict(),
       "mlp_rotation": self.mlp_rotation.state_dict(),
       "mlp_scaling": self.mlp_scaling.state_dict(),
   }, path)
   ```
   加载时强校验 `format_version == "smol_gs_step2"` 及 `feat_dim` 一致性，防止与 HAC++ checkpoint 混用。
3. **训练断点恢复接口**（`capture()` / `restore(model_args, training_args)`）：
   修复原版 HAC++ `capture()`/`restore()` 存在的缺陷（Step 2.1 风险 #8），完整保存并还原 `(self._xyz, self._feature, self._scaling_controller, self.mlp_opacity.state_dict(), self.mlp_color.state_dict(), self.mlp_rotation.state_dict(), self.mlp_scaling.state_dict(), self.optimizer.state_dict(), self.spatial_lr_scale)`。

### 3.7 与 Renderer 的接口契约

`smol_renderer` 对 `SmolGaussianModel` 仅依赖以下只读访问：
- `pc.get_xyz`（`[N, 3]`）、`pc.get_feature`（`[N, feat_dim]`）、`pc.get_scaling_controller`（`[N, 3]`）
- `pc.get_opacity_mlp`、`pc.get_color_mlp`、`pc.get_rotation_mlp`、`pc.get_scaling_mlp`
- `pc.rotation_activation`
- `pc.mlp_color.training`（用于判断 `is_training`）

完全移除 `n_offsets`、`get_mask`、`calc_interp_feat`、`decoded_version` 等接口依赖。

---

## 4. 最小渲染路径设计（`gaussian_renderer/smol_renderer.py`）

Step 2 的核心目标是验证独立 Abstract Gaussian 表示与 1-to-1 属性解码通路的正确性与可微性，暂不引入 Octree 位置编码 `MLP_oct` 与量化压缩。

### 4.1 最小渲染数据流图

```mermaid
flowchart TD
    A["SmolGaussianModel: _xyz [N,3], _feature [N,nf], _scaling_controller [N,3]"] --> B["get_xyz [N,3], get_feature [N,nf], get_scaling_controller [N,3]"]
    B --> C{"use_prefilter ?"}
    C -- "True" --> D["prefilter_abstract_gaussians: visible_filter(xyz, s_ctrl, unit_quat) -> visible_mask [N]"]
    C -- "False" --> E["visible_mask = all True [N]"]
    D & E --> F["切片得 N_vis 个可见 Abstract Gaussian: xyz_vis, feat_vis, s_ctrl_vis"]
    F --> G["相机几何: view_dir = (x_c - x)/||x_c - x|| [N_vis,3], dist = ||x_c - x|| [N_vis,1]"]
    G --> H["拼接临时特征 f_temp* = concat(feat_vis, view_dir, dist) [N_vis, nf+4]"]
    H --> I["opacity = abs(mlp_opacity(f_temp*)) [N_vis,1]"]
    I --> J["opacity_mask = (opacity[:, 0] > opacity_threshold) -> 筛选 M <= N_vis <= N"]
    J --> K["f_active* = f_temp*[opacity_mask] [M, nf+4], xyz_act [M,3], s_ctrl_act [M,3], opacity [M,1]"]
    K --> L["colors = mlp_color(f_active*) [M,3]"]
    K --> M["rotations = normalize(mlp_rotation(f_active*)) [M,4]"]
    K --> N["scales = s_ctrl_act * sigmoid(mlp_scaling(f_active*)) [M,3]"]
    K & L & M & N --> O["GaussianRasterizer(means3D, means2D, colors_precomp, opacities, scales, rotations)"]
    O --> P["rendered_image [3,H,W], radii [M]"]
```

### 4.2 逐步骤数学定义与 Tensor Shape

1. **粗粒度可见性预筛**（`prefilter_abstract_gaussians`，可选）：
   由于 $\mathrm{sigmoid}(\mathrm{MLP}_s(\mathbf{f}^*)) \in (0, 1)^3$，每个 splat 的最终渲染尺度 $\mathbf{s}^* \le \mathbf{s}$ 恒成立。因此以 `means3D = pc.get_xyz`、`scales = pc.get_scaling_controller` 与临时无梯度单位四元数 `rotations = [1, 0, 0, 0]` 调用 `rasterizer.visible_filter` 是几何保守上界（不会误剔除潜在大尺度可见 splat），得到 `visible_mask`（`[N]`，bool），筛选出 $N_{\text{vis}} \le N$ 个候选 splat。同时保留 `use_prefilter: bool = True` 开关，测试时可设为 `False` 以与全量渲染做数值等价性核对。
2. **相机视角向量与临时特征构造**（对齐 Sec. 3.3 Eq. (2)）：
   注意方向向量符号与 HAC++ 相反，Smol-GS Eq. (2) 明确定义从 splat 指向相机中心：
   $$\mathbf{v}_i = \mathbf{x}_c - \mathbf{x}_i, \quad r_i = \|\mathbf{v}_i\|_2 + \epsilon, \quad \mathbf{d}_i = \frac{\mathbf{v}_i}{r_i}$$
   其中 $\epsilon = 10^{-8}$ 用于防止零距离除零。拼接得临时输入特征（暂不含 $\mathrm{MLP}_{oct}(\mathbf{f}_{oct})$）：
   $$\mathbf{f}_{\text{temp}}^* = \mathrm{concat}(\mathbf{f}_{\text{vis}}, \mathbf{d}, r) \in \mathbb{R}^{N_{\text{vis}} \times (n_f + 4)}$$
3. **1-to-1 属性解码与有效高斯筛选**（对齐 Sec. 3.3 Eq. (3)）：
   - 先计算透明度（`mlp_opacity` 输出经 `Tanh` 至 $[-1, 1]$，按 Eq. (3) 取绝对值）：
     $$o = |\mathrm{MLP}_o(\mathbf{f}_{\text{temp}}^*)| \in [0, 1]^{N_{\text{vis}} \times 1}$$
   - 计算激活掩码 `opacity_mask = (o[:, 0] > opacity_threshold)`（默认 `opacity_threshold = 0.0`），筛选出 $M \le N_{\text{vis}} \le N$ 个有效高斯：
     - `means3D = xyz_vis[opacity_mask]`（`[M, 3]`）
     - `opacity = o[opacity_mask]`（`[M, 1]`）
     - `f_active = f_temp[opacity_mask]`（`[M, n_f + 4]`）
     - `s_ctrl_active = s_ctrl_vis[opacity_mask]`（`[M, 3]`）
   - 在已筛选的 $M$ 个有效高斯上解码其余 3 个属性（节省无效 splat 的 MLP 计算）：
     - `colors = pc.get_color_mlp(f_active)` → `[M, 3]`（`Sigmoid` 输出，范围 $(0, 1)$）
     - `rotations = pc.rotation_activation(pc.get_rotation_mlp(f_active))` → `[M, 4]`（L2 归一化单位四元数）
     - `scales = s_ctrl_active * torch.sigmoid(pc.get_scaling_mlp(f_active))` → `[M, 3]`（严格满足 $0 < s^*_{i,d} < s_{i,d}$）
   - 若 $M = 0$，直接返回纯背景图 `bg_color[:, None, None].expand(3, H, W)` 与空统计，避免 CUDA 光栅化器空张量边界异常。
4. **CUDA 光栅化器输入**：
   与 HAC++ 一致，构造 `screenspace_points = torch.zeros_like(means3D, requires_grad=True)`（`[M, 3]`），零修改调用 `GaussianRasterizer`：
   `means3D` (`[M, 3]`), `means2D` (`[M, 3]`), `shs=None`, `colors_precomp=colors` (`[M, 3]`), `opacities=opacity` (`[M, 1]`), `scales=scales` (`[M, 3]`), `rotations=rotations` (`[M, 4]`), `cov3D_precomp=None`。

### 4.3 临时渲染方案与论文最终方案的差异对照

| 维度 | Step 2 临时最小方案 | Smol-GS 论文最终方案 | 后续引入阶段 |
| :--- | :--- | :--- | :--- |
| 位置编码 $\mathbf{f}_{oct}$ | **无**（`pos_enc_dim = 0`，MLP 输入 `n_f + 4`） | 由 $R=16$ 深度八叉树派生 48-bit Morton 编码经 `MLP_oct` 映射为 $n_{oct}=8$ 维（Eq. (2), Table A6） | 后续 Octree / Morton 阶段 |
| 坐标 $\mathbf{x}$ 量化 | 无量化，连续浮点优化 | Stage 5（30k–35k）按 Eq. (1) 网格量化并由 Occupancy-Octree + Huffman 编码 | 后续几何压缩阶段 |
| 特征 $\mathbf{f}$ 与尺度 $\mathbf{s}$ 量化 | 无量化、无噪声注入 | Stage 4（20k–30k）由 `Hash(x) + MLP_h` 预测步长 $\Delta_f, \Delta_s$ 并量化编码（Sec. 3.4） | 后续特征压缩阶段 |
| 损失函数 | 仅光度损失 $(1-\lambda_s)\mathcal{L}_1 + \lambda_s\mathcal{L}_s$（移除 HAC++ `0.01*scaling.prod().mean()`） | Eq. (8)：Stage 3 加 $\lambda_o \mathcal{L}_o$，Stage 4/5 加 $\lambda_q [\mathcal{L}_{\text{NLL}}(\mathbf{f}) + \mathcal{L}_{\text{NLL}}(\mathbf{s})]$ | 后续 Compaction 与压缩阶段 |
| 密度控制（ADC） | Step 2 暂不启用（见第 5 节） | Sec. 3.5：基于坐标梯度克隆与低透明度/长期不可见剪枝 | Step 3 / ADC 阶段 |

---

## 5. 暂时不兼容模块的处理策略

Step 2 仅改造 Gaussian 表示与最小渲染验证路径，对与新表示不兼容的旧模块采取 **显式关闭 + 保护拦截 + 启动日志打印** 策略，严禁静默跳过或带病调用旧函数。

| 模块 | 当前不兼容原因 | Step 2 处置策略 | 工程处理方式与影响说明 |
| :--- | :--- | :--- | :--- |
| **原有 Densification**（`training_statis`, `anchor_growing`, `adjust_anchor`） | 强依赖 `[N*K, 1]` 缓冲、体素网格与 `all_xyz` Offset 坐标合成 | **暂时关闭** | 当 `--representation smol` 时跳过 `training_statis` 与 `adjust_anchor`；同时移除 HAC++ `0.01*scaling.prod().mean()` 正则；影响：Step 2 验证期间 splat 数量固定为 SfM 初始点数 $N$，待下一阶段按 Sec. 3.5 实现 3DGS 风格克隆增删 |
| **原有 Pruning**（`prune_anchor`, `_prune_anchor_optimizer`） | 硬切片 `scales[:, 3:] <= 0.05` 并要求 `offset`/`mask` 等 7 个参数组 | **暂时关闭** | 同上跳过；后续阶段为 `SmolGaussianModel` 实现针对 3 个核心张量及 7 组 Adam state 的独立 `prune_points` 与 `densification_postfix` |
| **Hash Grid**（`mix_3D2D_encoding`, `GridEncoder`, `mlp_grid`） | HAC++ 中用于预测 6D scaling 与 `3K` offsets 上下文，与 $N \times K$ 绑定 | **暂时关闭，留到后续压缩阶段** | `SmolGaussianModel` 不实例化 `encoding_xyz` 与 `mlp_grid`；零改动保留原文件以备 Stage 4 接入 Smol-GS `Hash(x) + MLP_h`（Table A6 输出 `8 + 2*n_f` 维） |
| **Feature Quantization**（`step > 3000` 加噪、`STE_multistep`） | 耦合旧 `feat`、`grid_scaling`、`grid_offsets` 与 `Q_offsets` | **暂时关闭，留到后续阶段** | `smol_renderer` 不执行任何噪声注入或 STE 取整；影响：训练期无量化模拟误差，属纯浮点表示验证 |
| **Entropy Model**（`Channel_CTX_fea*`, `EG_mix_prob_2`, `entropy_gaussian`） | `Channel_CTX_fea*` 硬编码 `feat_dim = 50` 及 5×10 切分，且与 `bit_per_offsets_param` 绑定 | **暂时关闭，留到后续阶段** | `train.py` 在 `smol` 模式下强制关闭率失真损失项（`bit_per_param = None`），禁止调用 HAC++ 熵模型，防止 8 维特征触发维度崩溃 |
| **Arithmetic Coding**（`conduct_encoding/decoding`, `estimate_final_bits`, `run_codec`） | 编码 GPCC anchor、masks、`5×10` 通道自回归 `feat` 与 `offsets` | **暂时关闭，留到后续阶段** | `train.py` 当 `--representation smol` 时强制跳过 `run_codec`（`estimate_final_bits`、`conduct_encoding/decoding`），并在启动日志中显式打印提示 `[Smol-GS Step 2] Compression / codec / ADC are explicitly disabled.`；影响：只评估浮点评测指标（PSNR/SSIM/LPIPS）与未压缩 PLY |
| **原有 PLY 格式**（`save_ply`, `load_ply_sparse_gaussian`） | 强制读写 `f_offset_*`, `f_mask_*`, 6 维 `scale_*`, 50 维 `f_anchor_feat_*` | **立即适配（独立格式）** | 在 `SmolGaussianModel` 实现专属 PLY 读写（`xyz`, `f_abstract_*`, `scale_ctrl_0..2`）；原 HAC++ PLY 格式保持不动 |
| **原有 Checkpoint 格式**（`save_mlp_checkpoints`, `load_mlp_checkpoints`, `capture`, `restore`） | 保存旧 7 模块及损坏的 `capture()`/`restore()` | **立即适配（独立格式）** | `SmolGaussianModel` 保存带 `format_version="smol_gs_step2"` 的 4 个新 MLP 权重及修复后的 `capture()`/`restore()`；旧格式保持不动 |

---

## 6. 文件级修改计划

### 6.1 零修改文件清单（保护边界）

以下文件在 Step 2 **严禁修改**：
- [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py)（保留原版 HAC++）
- [gaussian_renderer/\_\_init\_\_.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py)（保留原版 HAC++ 渲染器）
- `submodules/*`（CUDA 光栅化器、GridEncoder、arithmetic、simple-knn）
- `scene/cameras.py`、`scene/colmap_loader.py`、`scene/dataset_readers.py`、`utils/*`、`run_shell_*.py`

### 6.2 待新增 / 修改文件详细计划

| 序号 | 文件路径 | 类名 / 函数名 | 当前行为 | 目标行为 | 输入 / 输出变化 | 依赖模块 | 潜在风险 | 验证方法 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `scene/smol_gaussian_model.py`（**新增**） | `SmolGaussianModel`（全类） | 不存在 | 实现 3 个核心张量 `_xyz [N,3]`, `_feature [N,8]`, `_scaling_controller [N,3]`；4 个解码 MLP（Table A6）；`create_from_pcd`；7 组 Adam 与指数学习率调度（Table A5）；专属 PLY/Checkpoint/capture/restore；最小只读兼容代理 `get_anchor`/`load_ply_sparse_gaussian` | 输入 `feat_dim=8` 等超参；输出独立 Abstract Gaussian 张量与解码 MLP | `torch`, `plyfile`, `simple_knn._C.distCUDA2`, `utils.general_utils.get_expon_lr_func`, `utils.graphics_utils.BasicPointCloud`, `utils.system_utils.mkdir_p` | `distCUDA2` 极端近点退化；`capture/restore` 字段遗漏；PLY 属性排序错位 | 单元测试检查参数形状、梯度存在性、PLY/MLP 保存重载前后 `allclose` |
| 2 | `gaussian_renderer/smol_renderer.py`（**新增**） | `prefilter_abstract_gaussians`, `decode_abstract_gaussians`, `render_smol` | 不存在 | 实现 1-to-1 解码路径：可选保守视锥筛 → `[f, view_dir, dist]` 拼接 → `abs(MLP_o)` 筛出 $M \le N$ → 解码 `colors`, `normalize(rotations)`, `s * sigmoid(MLP_s)` → 调用 `GaussianRasterizer` | 输入 `SmolGaussianModel` 与相机；输出渲染字典（含 `render`, `viewspace_points`, `visibility_filter`, `radii`, `opacity_mask`, `num_abstract`, `num_rendered`） | `diff_gaussian_rasterization`, `scene.smol_gaussian_model.SmolGaussianModel` | $M=0$ 时光栅化器空输入崩溃；`view_dir` 分母为 0 产生 NaN；`use_prefilter` 保守性误差 | 单元测试校验 $M \le N$、$0 < \mathbf{s}^* < \mathbf{s}$、反向传播至 `_xyz/_feature/_scaling_controller` 与 4 个 MLP 全非零；对比 `use_prefilter=True/False` 图像一致 |
| 3 | `arguments/__init__.py`（**最小修改**） | `ModelParams.__init__`, `OptimizationParams.__init__` | 仅含 HAC++ 参数 | 在 `ModelParams` 新增 `representation = "hac"`、`smol_feat_dim = 8`、`smol_mlp_hidden_dim = 128`、`smol_mlp_num_layers = 3`、`smol_feat_init_std = 0.01`、`smol_use_prefilter = True`、`smol_opacity_threshold = 0.0`；在 `OptimizationParams` 新增 `smol_scale_xyz_lr_by_extent = False` | 向后兼容：默认 `representation="hac"` 时原参数全不变 | 无 | 命令行参数命名冲突（检查无重名 `--representation`） | 验证 `train.py --help` 及 HAC++ 原默认参数提取不变 |
| 4 | `scene/__init__.py`（**最小修改**） | `Scene.__init__`, `Scene.save` | 类型注解固定 `GaussianModel`；非加载时打印兼容流程 | 将类型注解兼容 `Union[GaussianModel, SmolGaussianModel]`；在 `load_iteration` 分支避免调用仅 HAC++ 专有的方法（依赖 `SmolGaussianModel` 实现 `load_ply_sparse_gaussian` 与 `load_mlp_checkpoints` 统一签名，**不改变** HAC++ 逻辑） | 支持两种模型实例的初始化与保存 | `scene.gaussian_model`, `scene.smol_gaussian_model` | `x_bound` 逻辑在两种模型下的兼容（`Scene.__init__` 中仅设 `self.x_bound` 属性，不影响 Smol） | 用真实或合成测试数据集加载验证 `Scene(..., SmolGaussianModel)` 与 `scene.save()` |
| 5 | `train.py`（**最小修改**） | `training`, `training_report`, `render_sets`, `__main__` | 硬编码实例化 `GaussianModel`、调用 `prefilter_voxel`/`render`、执行 `training_statis`/`adjust_anchor`、调用 `run_codec` 与 `update_anchor_bound` | 根据 `dataset.representation == "smol"`：① 实例化 `SmolGaussianModel` 与绑定 `render_smol`；② 启动时显式打印 Step 2 禁用的模块清单（ADC、Hash Grid、量化、熵率、编解码）；③ 跳过 `update_anchor_bound`、`training_statis`、`adjust_anchor`、`scaling_reg`、`bit_per_param` 损失及 `run_codec`；④ 记录 `num_abstract` 与 `num_rendered` | CLI 支持 `--representation smol`；不传递 `--representation` 时与原版 HAC++ 100% 一致 | `scene.smol_gaussian_model`, `gaussian_renderer.smol_renderer` | `training_report` / `render_set` 中 `render_output["time_sub"]`（`smol_renderer` 需返回 `time_sub: 0.0` 兼容）与 `total_points` 日志键缺失 | 运行短程训练（如 50–100 iter）验证 `--representation smol` 端到端训练+评估+渲染成图无报错，并验证 `--representation hac` 无回归 |
| 6 | `tests/test_smol_representation.py`（**新增**） | 独立测试套件 | 不存在 | 自动化验证前向 Shape、1-to-1 上界、反向梯度流、Optimizer 步进、PLY/Checkpoint 读写往返与渲染一致性 | 独立测试脚本 | `pytest`/`unittest`, `SmolGaussianModel`, `smol_renderer` | 需在带 CUDA GPU 环境中运行 `GaussianRasterizer` 与 `distCUDA2` | 执行 `python -m pytest` 或 `python tests/test_smol_representation.py` 全绿通过 |

### 6.3 实施顺序

1. **第 1 步**：修改 `arguments/__init__.py`，新增 `--representation` 与 Smol-GS 相关超参数（默认仍为 `hac`）。
2. **第 2 步**：新增 `scene/smol_gaussian_model.py`，实现核心参数、4 个 MLP、初始化、Adam 配置与 PLY/Checkpoint 序列化。
3. **第 3 步**：新增 `gaussian_renderer/smol_renderer.py`，实现 `prefilter_abstract_gaussians`、`decode_abstract_gaussians` 与 `render_smol`。
4. **第 4 步**：最小化适配 `scene/__init__.py` 与 `train.py`（分支分发 + 显式禁用提示 + 兼容 `time_sub`）。
5. **第 5 步**：新增 `tests/test_smol_representation.py` 并运行单元测试、端到端短程训练验证及原版 HAC++ 回归检查。

### 6.4 最小可运行范围（MVP）

在 Step 2 完成时，系统必须支持以下闭环（不含 ADC、Octree、量化与算术编码）：
1. 从本地数据集点云加载初始化 $N$ 个独立 `SmolGaussianModel` 原语；
2. 对任意训练/测试视角执行 `render_smol`，生成与图像分辨率一致的 RGB 渲染图；
3. 计算 $(1 - \lambda_s)\mathcal{L}_1 + \lambda_s\mathcal{L}_s$ 并完成反向传播与 7 组 Adam 参数更新及学习率衰减；
4. 支持 `scene.save(iter)` 保存新的 PLY 与 MLP checkpoint，并能在 `render_sets` 中重新加载渲染并计算 PSNR/SSIM/LPIPS。

### 6.5 验收标准（定量 Checklists）

1. **表示独立性**：`SmolGaussianModel` 中不存在 `_anchor`、`_offset`、`_mask`、`n_offsets`、`Channel_CTX_fea`，`assert M <= N` 在任意视角前向传播中恒成立。
2. **Tensor Shape 与尺度调制关系**：`_xyz [N, 3]`、`_feature [N, feat_dim]`、`_scaling_controller [N, 3]`；解码出的 `scales` 严格满足 `torch.all(scales > 0)` 且 `torch.all(scales < get_scaling_controller[visible_mask][opacity_mask])`。
3. **梯度连通性**：单步 `loss.backward()` 后，`_xyz.grad`、`_feature.grad`、`_scaling_controller.grad` 以及 `mlp_opacity`, `mlp_color`, `mlp_rotation`, `mlp_scaling` 全部参数的 `.grad` 均不为 `None`、不含 `NaN/Inf` 且 L2 范数大于 0。
4. **序列化往返一致性**：保存 PLY 与 `checkpoint.pth` 后新建 `SmolGaussianModel` 重载，`_xyz`, `_feature`, `_scaling_controller` 及同一视角渲染图像的最大绝对误差 `< 1e-6`。
5. **短程训练收敛性**：若本地存在数据集，在单场景运行短程训练（例如 100–300 iter），确认 `L1` / total loss 呈下降趋势，测试渲染与指标计算正常完成且无显式报错。
6. **原版无回归**：`git diff` 确认 `scene/gaussian_model.py` 与 `gaussian_renderer/__init__.py` 零改动，默认 `--representation hac` 仍可正常初始化与前向运行。
