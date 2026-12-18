# Step 4.1：几何压缩及八叉树位置编码源码审计报告

> **审计声明**：本报告仅针对 `/home/lsh/Data/xwj/Geometry-GS` 本地仓库源码、前序 Step 2/3 文档、Smol-GS v3 原文（`https://arxiv.org/html/2512.00850v3`）及 Kaolin SPC / `bitarray` 参考资料进行只读审计与分析。**未修改任何业务源码**。

---

## 0. 项目当前状态核查

### 0.1 Git 分支、提交与工作区状态

- **当前分支**：`main`（ahead of `origin/main` by 2 commits）
- **HEAD Commit**：`6c02789f92acf5c8ab047258973dcd637d018bf8`（`Step 3.1-3.5: Implement Smol-GS formal attribute decoders, renderer integration, optimizer/checkpoint state, and verification`）
- **工作区状态**：无已追踪文件修改；未追踪条目仅包含各模块 `__pycache__/` 目录及 `outputs/` 实验输出目录。

### 0.2 前序文档与运行环境清点

- **已有设计及验收文档**：
  - [step2_1_hac_architecture.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step2_1_hac_architecture.md)
  - [step2_2_refactor_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step2_2_refactor_design.md)
  - [step3_1_decoder_audit.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_1_decoder_audit.md)
  - [step3_2_decoder_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_2_decoder_design.md)
  - [step3_3_network_implementation.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_3_network_implementation.md)
  - [step3_4_renderer_integration.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_4_renderer_integration.md)
  - [step3_5_optimizer_and_checkpoint.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step3_5_optimizer_and_checkpoint.md)
- **当前运行环境实测**（`/home/lsh/Documents/miniconda3/envs/HAC++/bin/python`）：
  - Python `3.8.12`、PyTorch `2.1.2+cu118`、CUDA `11.8`、GPU `NVIDIA GeForce RTX 4090`、NumPy `1.24.4`、SciPy `1.10.1`、`plyfile` 已安装；
  - `kaolin`：**未安装**；`bitarray`：**未安装**；`torchac`：**未安装**。

### 0.3 当前 Abstract Gaussian 参数表示、XYZ 流与 `MLP_oct` 现状

1. **核心参数表示**（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L25-L129)）：
   - `_xyz`：`[N, 3]`，`float32`，`nn.Parameter(requires_grad=True)`，在 `create_from_pcd`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L253-L288)）中直接由 SfM 点云 `pcd.points` 初始化，跳过 HAC++ 的 `voxelize_sample`。
   - `_feature`：`[N, 8]`（`feat_dim=8`），`float32`，`nn.Parameter`，使用零均值高斯噪声 `torch.randn * feat_init_std`（默认 `0.01`）初始化。
   - `_scaling_controller`：`[N, 3]`，`float32`，`nn.Parameter`，对数空间存储，由 `distCUDA2` 最近邻距离对数均值初始化，`get_scaling_controller`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L189-L191)）通过 `torch.exp` 激活为正值上界 $\mathbf{s} > 0$。
2. **XYZ 存储、Getter 与梯度传播**：
   - `get_xyz`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L181-L183)）直接返回 `self._xyz`，无体素量化或 STE；兼容只读别名 `get_anchor`（L217-L221）返回 `self.get_xyz`。
   - **双路梯度传播**：`xyz_vis` 一方面作为 `means3D` 传入 `GaussianRasterizer`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L361-L370)）接收几何投影梯度；另一方面经 `compute_viewing_information`（[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L62-L108)）计算 `view_direction` 与 `view_distance` 拼入增强特征 $\mathbf{f}^*$（`[M, 20]`），接收 4 个属性 MLP 的反传梯度。视锥预筛 `prefilter_abstract_gaussians`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L57-L97)）在 `@torch.no_grad()` 下读取 `pc.get_xyz.detach()`（L86），不传梯度。
   - 优化器组 `"xyz"`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L291-L348)）当前采用 `0.0002 -> 1e-5`（30,000 步指数衰减，默认 `scale_xyz_lr_by_extent=False`）。
3. **`MLP_oct` 与零位置特征占位现状**：
   - 定义：`SmolAttributeDecoder.__init__`（[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L254-L299)）定义 `self.mlp_oct` 为 3 层 `nn.Linear`（`48 -> 64 -> 64 -> 8`，隐藏激活 `ReLU`，输出激活 `None`，共 `7,816` 个参数），其中输入维 `octree_code_dim = 3 * octree_depth = 48`、`octree_embedding_dim = 8`。`SmolGaussianModel` 通过只读 `@property` `mlp_oct`（L173-L175）和 `get_octree_mlp`（L213-L215）代理暴露。
   - **当前零特征绕过机制**：`SmolGaussianModel.__init__` 默认 `pos_encoding_mode="zero_placeholder"`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L66,L108)，CLI 默认参数见 [arguments/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py#L77)）。`decode_abstract_gaussians`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L181,L216-L228)）透传该模式至 `SmolAttributeDecoder.resolve_octree_embedding`（[smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py#L361-L409)），在 `"zero_placeholder"` 分支（L385-L409）直接生成 `torch.zeros((M, 8))`，显式绕过 `self.mlp_oct` 避免 bias 注入和无效梯度。
   - **优化器与序列化状态**：`training_setup`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L330-L379)）已注册 `"mlp_oct"` 参数组（恒定 LR `0.008 -> 0.008`, `max_steps=30_000`）并通过 `verify_optimizer_registration`（L397-L430）1-to-1 校验；`capture()`/`restore()`（L587-L739）和 `save_mlp_checkpoints()`/`load_mlp_checkpoints()`（L751-L798）已在 `FORMAT_VERSION=3` 中以 `strict=True` 保存和校验 `mlp_oct` 权重及 `octree_depth` 等配置。
   - **Renderer ID 映射与筛选一致性**：`decode_abstract_gaussians`（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L183-L214)）生成 `all_indices = torch.arange(num_total)`，经 `visible_mask_bool` 切片得到 `rendered_to_abstract_idx [M]`，并用 `_slice_optional_per_gaussian_tensor`（L140-L162）将全局 `[N, 48]` `octree_code` 或 `[N, 8]` `octree_embedding` 同步切片为 `[M, 48]` / `[M, 8]`；光栅化后通过 `visible_abstract_idx = rendered_to_abstract_idx[radii > 0]`（L372-L373）回溯至全局 `[0, N-1]`。

---

## 1. 论文几何模块规范（Smol-GS v3）

> 严格依据 `Smol-GS: Compact Representations for Abstract 3D Gaussian Splatting`（`arXiv:2512.00850v3`）Section 3.1、Section 3.2、Section 3.3（Eq. 2）、Figure 4、Section 3.6（Fig. 5）、Section 4（Table 1 & Table 4）、Appendix A.4（Table A6）、Appendix B.1（Table A7 & Fig. A10）、Appendix B.4（Fig. A16）及 Appendix B.5（Tables A11–A14）。

| 规范项 | 论文出处 | 精确数学定义与算法规范 |
| :--- | :--- | :--- |
| **AABB 定义** | Sec. 3.1 | 覆盖全部 splats 的轴对齐包围盒，最粗层边界由全部 splat 坐标的逐轴最小值与最大值定义：$\mathbf{x}_{\min}, \mathbf{x}_{\max} \in \mathbb{R}^3$（各向异性轴对齐盒，非强制立方体）。 |
| **体素边长** | Sec. 3.1 | 递归深度 $r \in \mathbb{N}$（$1 \le r \le R$）对应的子盒边长向量为 $\mathbf{b}_r = (\mathbf{x}_{\max} - \mathbf{x}_{\min}) / 2^r \in \mathbb{R}^3$。 |
| **坐标量化与体素中心重建** | Sec. 3.1 Eq. (1) | 离散网格索引 $\mathbf{q} = \mathrm{floor}\!\left(\frac{\mathbf{x} - \mathbf{x}_{\min}}{\mathbf{b}_R}\right)$，最深层体素中心重建公式为：<br>$$\hat{\mathbf{x}} = \mathbf{b}_R \cdot \mathrm{floor}\!\left(\frac{\mathbf{x} - \mathbf{x}_{\min}}{\mathbf{b}_R}\right) + 0.5\mathbf{b}_R + \mathbf{x}_{\min}$$ |
| **默认八叉树深度 $R$** | Sec. 3.1, Sec. 4, App. A.4, App. B.1 (Table A7) | 默认递归深度 $R = r = 16$（每轴 $2^{16} = 65{,}536$ 个离散区间，最多 $8^{16} = 2^{48}$ 个叶子单元）。App. B.1 在 $R \in \{14, 15, 16, 17, 18\}$ 上消融（Mip-NeRF 360 PSNR/Size：$R=14$: `27.36 / 5.132 MB`；$R=15$: `27.60 / 5.513 MB`；$R=16$: `27.69 / 5.896 MB`；$R=17$: `27.68 / 6.084 MB`；$R=18$: `27.70 / 6.207 MB`），$R=16$ 为默认折中点。 |
| **Morton Code 与 $3R$ 维二进制路径编码** | Sec. 3.2, Sec. 3.3 Eq. (2), App. A.4 (Table A6) | 每个最深层体素由 $3R$ 位二进制向量 $\mathbf{f}_{oct} \in \{0, 1\}^{3R}$（默认 48 维）表示，数学上为该叶子体素 Morton Code（Z-order index）的二进制序列。第 $r$ 层划分（$1 \le r \le R$）对应 $\mathbf{f}_{oct}$ 的第 $(3r-2)$ 至 $3r$ 位（1-indexed，即 0-indexed `[3(r-1):3r]`，粗到细 MSB-first），指示第 $r-1$ 层父盒内 8 个子盒的归属（论文示例：$R=1$ 时 $\mathbf{f}_{oct}=(1,0,0)$ 表示二进制 `4`，即第 4 个子盒）。经 $\mathrm{MLP}_{oct}$ (`48 -> 64 -> 64 -> 8`, ReLU/None) 映射后按 Eq. (2) 拼入 $\mathbf{f}^*$。 |
| **Occupancy Byte 生成** | Sec. 3.1, Fig. 4, App. B.4 (Fig. A16) | 从根 AABB 开始仅对非空盒做 8 等分；每次划分发射 1 个 8-bit Occupancy Byte（`1` = 非空子盒，`0` = 空子盒），8 个子盒按 Morton 空间填充曲线排序。App. B.4 Fig. A16 统计显示绝大多数节点仅有 1–2 个非空子盒，字节分布高度稀疏。 |
| **BFS 序列化** | Fig. 4 caption | 记 $C_{ri}$ 为第 $r$ 层递归中第 $i$ 个非空划分产生的 8-bit 码，Occupancy Octree 通过按广度优先顺序排列所有非空内部节点的 Occupancy Byte 得到线性字节序列：$[C_{11}, C_{21}, C_{23}, C_{28}, \dots]$。 |
| **Huffman 编码与存储组成** | Sec. 3.1, Fig. 4, Sec. 4 (Table 1, Table 4), App. B.5 | 对 BFS Occupancy Byte 序列执行 Huffman 编码实现网格内无损压缩。几何完整存储包括：Huffman 编码比特流 + 最粗层 AABB（$\mathbf{x}_{\min}, \mathbf{x}_{\max}$）+ 递归深度 $R$。Table 4 显示移除 Huffman 会使 Mip-NeRF 360 模型体积从 `5.86 MB` 增至 `7.038 MB` 而画质不变（`27.76 dB`）；Table 1 报告平均坐标大小：Mip-NeRF 360 `1.186 MB`、Deep Blending `0.739 MB`、Tanks and Temples `0.843 MB`；Tables A11–A14 报告坐标编解码耗时约 `0.089–0.262 s`（编码）和 `0.064–0.230 s`（解码）。 |
| **单叶单高斯约束（体素去重）** | Sec. 3.1, Fig. A9 | 每个最深层体素最多保留一个 splat，落入同一最深层单元的多余 splats 被剪枝（*“with at most one splat in each finest-level box. Excessive splats that fall into the same finest-level cell are pruned.”*）。 |
| **训练流程启用时间** | Sec. 3.6, Fig. 5 | 五阶段训练共 35k 步：Stage 1 Warm-up (`0–0.5k`)、Stage 2 Densification (`0.5k–15k`)、Stage 3 Compaction (`15k–20k`)、Stage 4 Feature compression (`20k–30k`)、**Stage 5 Coordinate compression (`30k–35k`)**。所有坐标量化与 Occupancy Octree 编码在 Stage 5 启用。 |

---

## 2. 当前源码数据流（XYZ 全链路追踪）

### 2.1 当前代码数据流图

```mermaid
flowchart TD
    A["SfM 初始化: dataset_readers.py:L123,L198 -> scene/__init__.py:L96 -> create_from_pcd (smol_gaussian_model.py:L253-288)"] --> B["_xyz [N,3] nn.Parameter (float32, requires_grad=True)"]
    B --> C["get_xyz (smol_gaussian_model.py:L181-183, 直接返回 _xyz)"]
    C --> D{"use_prefilter ? (smol_renderer.py:L283)"}
    D -- "True" --> E["prefilter_abstract_gaussians (L57-97): @no_grad, get_xyz.detach() -> visible_mask [N]"]
    D -- "False (默认)" --> F["visible_mask = all True [N]"]
    E & F --> G["visible_indices [M], xyz_vis [M,3] (保留梯度)"]
    G --> H["compute_viewing_information (smol_attribute_decoder.py:L62-108): view_dir [M,3], view_dist [M,1]"]
    G -. "Step 4 待接入: 全局 AABB -> q -> Morton -> f_oct [N,48]" .-> I["resolve_octree_embedding (L361-430): 当前默认 zero_placeholder -> zeros [M,8]"]
    H & I --> J["build_augmented_feature (L141-185) -> f* [M,20]"]
    J --> K["mlp_opacity/color/rotation/scaling (L538-552)"]
    G & K --> L["GaussianRasterizer(means3D=xyz_vis, ...) (smol_renderer.py:L361-370)"]
    L --> M["Loss -> loss.backward(): 几何路径 + 视角路径梯度回传 _xyz (当前无 mlp_oct 梯度)"]
    M --> N["Adam.step() (smol_gaussian_model.py:L347-395): 更新 _xyz, _feature, _scaling_controller, 4 MLP"]
```

### 2.2 数据流各关键属性核查表

| 审计问题 | 当前实现与 Step 4 语义结论 | 相关源码 / 论文依据 |
| :--- | :--- | :--- |
| **哪些环节需要连续坐标** | 1. 光栅化输入 `means3D`（Stage 1–4 为连续 `_xyz`，Stage 5 量化后为反量化体素中心 $\hat{\mathbf{x}}$）；<br>2. `compute_viewing_information` 计算 `view_dir` 与 `view_dist`；<br>3. 未来 Stage 2 ADC 克隆的高斯采样 $\mathcal{N}(\mathbf{x}, \mathbf{\Sigma})$；<br>4. 未来 Stage 4 `Hash(x)` 连续归一化空间查询。 | `smol_renderer.py:L217,L362`、`smol_attribute_decoder.py:L62-L108`、Sec. 3.3–3.5 |
| **哪些环节可使用离散体素索引** | 1. Morton 编码生成与排序；<br>2. $3R=48$ 维二进制路径编码 $\mathbf{f}_{oct}$；<br>3. 最深层体素冲突去重（仅保留每叶至多 1 个高斯）；<br>4. Occupancy Octree 构建、BFS 序列化与 Huffman 压缩。 | Sec. 3.1–3.2, Fig. 4 |
| **哪些环节必须保留梯度** | 1. **连续坐标通路**：Stage 1–4 的 `_xyz` 经 `means3D` 与 `compute_viewing_information` 必须保留可微梯度；<br>2. **位置编码网络权重**：`mlp_oct`（`48 -> 64 -> 64 -> 8`）作为可训练神经网络，输入 `f_oct [M, 48]` 为常量离散特征（`floor`/Morton 不可微，不向 `_xyz` 回传位置编码梯度），但 `mlp_oct` 自身权重在启用 `"octree_code"` 模式后必须保留完整梯度；<br>3. **4 个属性 MLP** 及 `_feature`、`_scaling_controller` 始终保留梯度。 | `smol_attribute_decoder.py:L325-L359,L492-L552`、`smol_gaussian_model.py:L347-L380` |
| **哪些坐标可能参与 Hash Grid** | 仓库现存 `GaussianModel.calc_interp_feat`（[gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L525-L531)）将 `anchor` 用 `x_bound_min/max` 归一化到 `[0, 1]` 后送入 `GridEncoder`（`encoding_xyz`），**当前 `SmolGaussianModel` 未包含 Hash Grid**（属于后续 Stage 4 范围）。**关键约束**：Smol-GS Sec. 3.4 中 `Hash(x)` 必须在 Stage 5 坐标压缩及解码时与最终保留坐标 $\hat{\mathbf{x}}$ 保持一致，否则解压端仅拥有反量化坐标 $\hat{\mathbf{x}}$，会导致 `MLP_h` 解码出的特征概率分布失配。 | `gaussian_model.py:L525-L531`、`utils/encodings.py:L224-L311`、Sec. 3.4 & App. A.4 |
| **保存和加载后如何恢复坐标语义** | 1. 当前 `save_abstract_ply`（`smol_gaussian_model.py:L805-L830`）与 `capture/restore`（L587-L739）**仅保存连续浮点 `_xyz`**，尚未记录 AABB（`x_min, x_max`）、`is_quantized` 标记或量化体素索引；<br>2. 几何压缩码流（AABB + $R$ + Huffman 字节流）解码后输出的是按 **Morton 升序排列**的唯一叶子体素中心 $\hat{\mathbf{x}}$；因此编码端必须按**完全一致的去重索引与 Morton 排列序**同步重排 `_feature` 与 `_scaling_controller`（及未来熵码流），加载后才与坐标 1-to-1 对齐，且加载后的 `_xyz` 语义即为量化体素中心 $\hat{\mathbf{x}}$（可用当前 AABB 无失真重算出同一 $\mathbf{f}_{oct}$）。 | `smol_gaussian_model.py:L587-L739,L805-L894`、Sec. 3.1 |

---

## 3. 可复用模块清单（含 HAC++ 现有几何代码审计）

全仓库搜索 `xyz` / `bounding_box` / `xyz_min` / `xyz_max` / `quantize` / `voxel` / `morton` / `octree` / `spatial` / `coordinate` / `hash` / `encoding` / `decoding` 后，对相关模块的复用边界分类如下：

| 文件与符号 | 行号 | 当前功能与逻辑 | 分类与复用结论 |
| :--- | :--- | :--- | :--- |
| [smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py) `SmolAttributeDecoder` | L292–L299, L325–L430 | 已实现 `mlp_oct`（`48->64->64->8`）、`encode_octree_code`、`resolve_octree_embedding`（含 `zero_placeholder` 与 `octree_code` 双模式及 `{0,1}` 校验）。 | **直接复用**（无需重写网络或切片校验逻辑）。 |
| [smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) `decode_abstract_gaussians`, `render_smol`, `_slice_optional_per_gaussian_tensor` | L140–L398 | 已支持接收 `[N, 48]` 或 `[M, 48]` `octree_code`，经 `visible_mask_bool` 1-to-1 切片并保持 `rendered_to_abstract_idx` / `visible_abstract_idx` 一致。 | **复用为主，小幅扩展**：当前需调用方手动传入 `octree_code`，Step 4 需增加从 `pc` 自动计算/读取 `octree_code` 的集成通路（当 `pos_encoding_mode="octree_code"` 且未显式传参时）。 |
| [smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) `prune_tensors_in_optimizer`, `replace_tensor_to_optimizer`, `training_setup`, `capture`, `restore` | L337–L430, L486–L569, L587–L750 | 已管理 8 组 Adam（含 `mlp_oct` LR `0.008`）、`FORMAT_VERSION=3` 序列化与动态张量裁剪/替换（含 Adam 一二阶矩同步裁剪）。 | **复用为主，按需扩展**：`prune_tensors_in_optimizer` / `_update_optimizer_tensor` 可用于体素去重剪枝；需补充 AABB 缓存、Morton 重排辅助、几何压缩/解码接口及 checkpoint 元数据扩展。 |
| [arguments/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py) `ModelParams`, `OptimizationParams` | L68–L80, L170–L195 | 已包含 `smol_octree_depth=16`、`smol_octree_embedding_dim=8`、`smol_octree_hidden_dim=64`、`smol_pos_encoding_mode="zero_placeholder"`、`smol_mlp_oct_lr_*`。 | **直接复用**，后续按需增加几何压缩/AABB 更新配置开关。 |
| [utils/gpcc_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/gpcc_utils.py) `voxelize`, `devoxelize`, `dec_enc_voxelize` | L74–L106 | 使用 `np.round(x * (2**16 - 1))`（或 `torch.round`），将最小点映射到 `0`、最大点映射到 `2^16 - 1`（而非 Eq. 1 `floor` + 体素中心 `+0.5 b_R`），硬编码 `VOXELIZE_SCALE_FACTOR=16`，且直接除以 `means_max - means_min` 无退化轴保护。 | **禁止复用**（数学定义与 Eq. 1 不一致，且无零跨度保护）。 |
| [utils/gpcc_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/gpcc_utils.py) `sorted_voxels`, `calculate_morton_order` | L121–L130, L273–L283 | **重要陷阱**：函数文档声称计算 Morton order，但实际代码为 `x @ np.power(x.max() + 1, np.arange(x.shape[1]))`，本质是基数为 `max+1` 的**字典序线性扁平索引**（且在 $x.\max() \ge 65535$ 时 `power(..., 2)` 可达 $2.8\times 10^{14}$，甚至易与真正 Z-order 位交错混淆），**完全不是 Morton Code**！ | **禁止复用**（算法语义错误，不可当成 Morton 编码使用）。 |
| [utils/gpcc_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/gpcc_utils.py) `remove_duplicated_voxels` | L109–L118 | 仅支持 CPU NumPy `np.unique(..., axis=0, return_index=True)` 保留出现顺序的第一个点，无法在 GPU 执行，也无法按属性/opacity 策略选择保留高斯。 | **不直接复用**（仅作纯 CPU 唯一性接口参考）。 |
| [utils/gpcc_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/gpcc_utils.py) `gpcc_encode`, `gpcc_decode`, `compress_gpcc`, `decompress_gpcc` | L16–L44, L161–L271 | 调用外部 `tmc3` G-PCC 可执行文件进行点云压缩，与 Smol-GS Occupancy Octree + Huffman 协议不兼容。 | **禁止复用**（属于 HAC++ G-PCC 路径）。 |
| [utils/encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py) `Quantize_anchor` | L73–L89 | 使用 `Q_anchor = 1/(2^16-1)`、`interval = (max - min) * Q_anchor + 1e-6`，反量化为 `q * interval + min`（体素下角点而非中心 `+0.5 b_R`），并带直通梯度 STE。 | **不可直接复用**（分母、区间偏移与重构点均异于 Eq. 1；仅作 STE 写法参考）。 |
| [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py) `get_anchor`, `update_anchor_bound`, `voxelize_sample`, `contract_to_unisphere`, `conduct_encoding`, `conduct_decoding` | L506–L523, L547–L550, L1102–L1127, L1195–L1560 | `update_anchor_bound` 按 `*0.8`/`*1.2` 扩张 AABB（专为 Hash Grid 服务，非论文紧致 `x_min/x_max`）；`get_anchor` 按 `voxel_size` 做无界舍入 STE；其余绑定 Anchor-Offset 与 G-PCC / 算术编码。 | **禁止复用**（与 Smol-GS 独立表示及八叉树定义冲突）。 |

---

## 4. 必须新增的模块（与双模式严格隔离）

为完成 Step 4 的 11 项子目标并严守“位置编码模式”与“几何压缩模式”隔离原则，必须新增以下独立模块与集成接口：

1. **独立几何与八叉树核心模块**（建议新建独立纯几何模块如 `utils/smol_octree.py` 或 `utils/smol_geometry.py`，与 HAC++ `gpcc_utils.py` 完全解耦）：
   - **AABB 计算与状态结构**：紧致轴对齐包围盒 $\mathbf{x}_{\min}, \mathbf{x}_{\max}$ 计算，含退化轴（零跨度）保护。
   - **Eq. (1) 坐标量化与反量化**：输入连续坐标 $\mathbf{x} \in \mathbb{R}^{N \times 3}$、AABB 及深度 $R$，计算体素边长 $\mathbf{b}_R$、离散索引 $\mathbf{q} \in \{0, \dots, 2^R-1\}^{N \times 3}$ 及体素中心 $\hat{\mathbf{x}} \in \mathbb{R}^{N \times 3}$。
   - **Morton 编解码与二进制路径编码**：
     - `voxel_to_morton` / `morton_to_voxel`：使用 `int64` 位交错支持 $1 \le R \le 20$（最高 $3R=60 < 63$ 位有效载荷，无符号溢出风险）。
     - `morton_to_binary_code` / `binary_code_to_morton`：将 Morton Code 展开为 $3R$ 维二进制路径向量 $\mathbf{f}_{oct} \in \{0, 1\}^{N \times 3R}$（`float32`），满足 Sec. 3.2 第 $r$ 层对应 `[3(r-1):3r]` 的粗到细顺序。
   - **非破坏性位置编码接口（Mode A：位置编码模式）**：给定连续 `_xyz` 与全局 AABB，直接输出 `octree_code [N, 3R]`；**严禁**修改 `_xyz`，**严禁**执行体素去重或删除高斯。
   - **体素冲突去重（Mode B：几何压缩模式）**：检测相同离散体素索引（或相同 Morton Code）的高斯并按约定策略保留至多 1 个高斯，返回 `keep_indices`、`morton_sorted_order` 及对应唯一 Morton 序列（供同步重排 `_xyz`、`_feature`、`_scaling_controller`）。
   - **Occupancy Octree 构建与 BFS 序列化 / 反序列化**：由去重且按 Morton 升序排列的叶子节点构建深度 $R$ 的稀疏八叉树，生成 8-bit Occupancy Byte 并按 BFS 层序排列输出 `uint8` 序列；解码端仅从 BFS Occupancy Byte 流、$R$ 和 AABB 重建完全一致的 Morton 升序体素索引与 $\hat{\mathbf{x}}$。
   - **Huffman 编解码器**：基于 Canonical Huffman 的纯 Python/NumPy（可选加快路径）无损编解码器，针对字节符号表 $\{1, \dots, 255\}$（注：非空内部节点至少有 1 个非空子盒，故实际符号范围在 `1..255`）构建码表并编解码为真实字节流。
   - **几何码流文件格式与真实体积统计**：包含版本魔数、$R$、AABB（$\mathbf{x}_{\min}, \mathbf{x}_{\max}$）、Huffman 码长表与有效比特长度、压缩 payload 的二进制读写与字节/MB 精确统计（禁止以理论熵估算代替真实字节流体积）。
2. **`SmolGaussianModel` 与 `smol_renderer` 集成扩展**（在后续 Step 4.2–4.5 中逐步实施）：
   - `SmolGaussianModel` 持有全局 AABB 状态（缓存并纳入 `capture`/`restore` 元数据）、提供实时生成全局 `octree_code` 的接口，以及显式触发的几何压缩、体素去重同步裁剪/重排、码流导出与解码重建接口。
   - `smol_renderer.py` 在 `pos_encoding_mode="octree_code"` 且调用方未显式传入 `octree_code` 时，基于 `pc` 全局 AABB 计算全局 `octree_code [N, 48]` 后再按 `visible_mask` 切片，避免与局部视锥子集耦合。

---

## 5. 第三方库兼容性分析（Kaolin SPC & `bitarray`）

### 5.1 Kaolin Structured Point Clouds（SPC）源码级核查

经直接查阅 Kaolin 上游源码（`kaolin/ops/spc/points.py`、`kaolin/csrc/spc_math.h`、`kaolin/csrc/ops/spc/spc.cpp`、`kaolin/csrc/ops/spc/spc_cuda.cu`）与本地环境实测，结论如下：

| 核查维度 | Kaolin SPC 真实实现（源码位置） | Smol-GS v3 要求 | 兼容性结论 |
| :--- | :--- | :--- | :--- |
| **本地安装状态** | 本地 `HAC++` 环境实测 `kaolin: NOT_INSTALLED`（PyTorch `2.1.2+cu118`）。 | 需在当前环境稳定运行。 | 需额外编译/安装，存在 CUDA 版本适配成本。 |
| **支持最大深度** | `spc_math.h:L35-36` 硬编码 `#define KAOLIN_SPC_MAX_LEVELS 15`，注释明示：`// limit induced by use of short for point coordinates`。 | 默认 **`R = 16`**（Sec. 3.1, App. A.4）；App. B.1 消融覆盖 **`R ∈ {14, 15, 16, 17, 18}`**。 | **硬性不兼容（致命缺陷）**。 |
| **整数类型及范围** | `spc_math.h:L42` `typedef short3 point_data;`；`points.py:L48` `quantize_points` 返回 `.short()`（有符号 `torch.int16`，非负上限仅 `32,767`）。 | $R=16$ 需索引 `[0, 65535]`（16-bit 无符号）；$R=18$ 需 `[0, 262143]`。 | **严重不兼容**：在 `R=16` 下 `.short()` 会发生有符号溢出为负数！ |
| **坐标量化规则** | `points.py:L47-48` 假定输入已归一化至 `[-1, 1]`，执行 `floor(clamp(2^level * (x + 1)/2, 0, 2^level - 1)).short()`；不支持各向异性 AABB 直接反量化到中心。 | Eq. (1) 使用场景各向异性 $\mathbf{x}_{\min}, \mathbf{x}_{\max}$、$\mathbf{b}_R = (\mathbf{x}_{\max}-\mathbf{x}_{\min})/2^R$，重建到体素中心 `+ 0.5 * b_R`。 | 需自行封装 AABB 与体素中心变换。 |
| **Morton 位序** | `spc_math.h:L93-119` `to_morton` / `to_point`：`z` 占 bit `3i+0`，`y` 占 bit `3i+1`，`x` 占 bit `3i+2`（输出 `uint64_t`），循环上限硬编码 `KAOLIN_SPC_MAX_LEVELS`（15）。 | 需 $3R$ 位（$R=16$ 为 48 位，最高可至 $R=18$ 即 54 位）。 | 位序定义清晰可参考，但 Kaolin CUDA 核仅处理 45 位。 |
| **Occupancy Byte 格式与顺序** | `spc_cuda.cu:L82-84` `code |= 0x1 << child_idx`（LSB-first，`child_idx = morton & 0x7`）；`morton_to_octree_cuda_impl`（L93-155）自底向上统计后按 level `0..level-1` 拼接，即 **BFS 序 `uint8` 字节流**；`scan_octrees` + `generate_points` 恢复 Morton 序层级 `int16` 点。 | Sec. 3.1 / Fig. 4 要求 BFS 序 8-bit Occupancy Byte，并进一步执行 **Huffman 编码**（Kaolin 无 Huffman）。 | `pyramid` 在 `spc.cpp:L97` 硬编码大小为 `KAOLIN_SPC_MAX_LEVELS + 2 = 17`，同样无法解码 $R \ge 16$；且无 Huffman。 |

### 5.2 `bitarray` 与替代方案评估

- **本地状态**：`bitarray` 在当前 `HAC++` 环境中**未安装**。
- **需求规模分析**：Occupancy Octree 编码的字母表大小仅为 $\le 255$ 个非零字节（$1 \sim 255$）。根据 Table A11–A14，典型场景几何码流对应的节点数约数十万至百万级，编码耗时在论文中约为 `0.09–0.26 s`。
- **独立实现可行性**：
  1. **Morton & Octree 构建**：使用纯 PyTorch（GPU 张量 `torch.int64` / `torch.uint8`）通过位运算向量化实现量化、Morton 编码、排序去重、以及逐层分组掩码构建 BFS Occupancy Byte（`16` 层循环仅 16 次核调用，完全在 GPU 上毫秒级完成，不依赖 Kaolin，且原生支持 $1 \le R \le 20$）。
  2. **Huffman 编解码**：采用标准 **Canonical Huffman**（纯 Python + NumPy 查找表或可选 `bitarray` 加速）：对于 $255$ 符号的 8-bit 码表，利用查表法（Encode：符号直接映射变长比特缓冲；Decode：基于 `first_code` + `bit_length` 的 Canonical 逐字节解码或分块查表）可做到零外部 C 编译依赖、跨平台 bit-exact 无损且易于单元测试。

**最终建议**：**放弃依赖 Kaolin SPC**，采用**独立的 PyTorch（GPU 向量化 `int64`/`uint8`）+ NumPy Canonical Huffman 实现**；仅借鉴 Kaolin 经过验证的位布局约定（`x<<2 | y<<1 | z` 的 Morton 交错和 `1 << child_idx` 的 BFS Occupancy Byte）并在文档和单测中显式固定。

---

## 6. 论文未规定的实现细节（待确定工程假设清单）

经全文检索 Smol-GS v3 HTML 原文（含正文、图注、Appendix A 与 B），下表 11 项细节在论文中**均未给出明确规定**，必须在 Step 4.2 设计阶段作为独立工程假设显式决策并记录，不得声称为论文精确复现：

| 序号 | 未公开细节 | 原文核查结果 | 对实现的影响 | Step 4.2 待定工程决策方向 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **AABB 训练期间是否动态更新** | Sec. 3.1 仅写出 $\mathbf{x}_{\min}, \mathbf{x}_{\max}$ 为全部 splat 坐标的最小值与最大值；未说明训练期间是否周期性更新或冻结。 | 若使用全局动态 AABB，每次 `_xyz` 更新都会改变 `b_R`，进而可能使大量高斯的离散 `f_oct` 发生跳变，增加 `MLP_oct` 拟合非平稳性。 | 需在“固定初始/阶段性冻结 AABB”与“每步紧致 AABB（超界点裁剪）”之间做显式工程选型并留开关。 |
| **2** | **AABB 是否只在初始化时计算** | Sec. 3.1 / 3.6 未说明是否在 SfM 初始化后固定。注意 Stage 2–3 有高斯克隆扩展与剪枝，点云边界可能扩展或收缩。 | 若只在 SfM 初始化计算且后续固定，Stage 2 克隆向外生长的点可能超出初始 AABB。 | 工程上更合理的是：位置编码前可按全局状态或带安全余量刷新，进入 Stage 5 坐标压缩及之后**严格冻结** AABB 并持久化。 |
| **3** | **最大边界点 $x_d = x_{\max,d}$ 的索引处理** | Eq. (1) 直接写 $\mathrm{floor}((\mathbf{x} - \mathbf{x}_{\min}) / \mathbf{b}_R)$；未写边界点落在 $2^R$ 上时如何处理。 | 严格代入 Eq. (1) 在 $x_d = x_{\max,d}$ 时会得到索引 $2^R$（需 $R+1$ 位而非 $R$ 位），越出 $3R$ 位编码范围 $[0, 2^R-1]$。 | 必须执行 `clamp(q, 0, 2^R - 1)`（与 Kaolin `quantize_points` 边界夹紧同理）。 |
| **4** | **某坐标轴范围为零时的处理** | 未提及 $x_{\max,d} = x_{\min,d} \Rightarrow b_{R,d} = 0$ 的退化情况（如合成单平面测试点云）。 | 直接除以 $b_{R,d} = 0$ 会产生 `NaN`/`Inf` 并导致 `floor` 与重建失效。 | 对跨度小于 $\epsilon_{\text{span}}$（如 `1e-6`）的轴采用最小正跨度保护或强制 `q_d = 0` 且反量化回 `x_min,d`（需保持编解码对称）。 |
| **5** | **Morton Code 的 XYZ bit 交错顺序** | Sec. 3.2 仅规定粗到细每层 3 bit 依次占据 `[3r-2, 3r]`，并用例子 `(1,0,0) -> 4` 说明二进制索引对应子盒编号，但未写 `0..7` 映射到 `(dx, dy, dz)` 时 `x,y,z` 谁是最高位（`(x,y,z)` 还是 `(z,y,x)`）。 | 只要位置编码与 Octree 构建/解码使用同一套 bit 顺序，几何压缩本身是等价无损的，但 `MLP_oct` 输入位序和内部排序顺序依赖于此约定。 | 显式约定 `child_idx = (bx << 2) | (by << 1) | bz`（`x` 为 MSB，`z` 为 LSB，与 Kaolin `to_morton` 一致），固定写入规范与单测。 |
| **6** | **Occupancy Byte 的高低位约定** | Fig. 4 展示 8-bit 二进制码（`1`=非空，`0`=空）及 Morton 子盒序，未写 `child 0` 对应 LSB（`bit 0`, `1 << child_idx`）还是 MSB（`bit 7`, `1 << (7 - child_idx)`）。 | 仅影响字节值到比特位置的映射和直方图展示，只要编码与解码对称即可无损恢复，但需在协议中唯一确定。 | 显式约定 `byte |= (1 << child_idx)`（`child_idx=0` 在 LSB，与 Kaolin 一致）或固定相反约定并严格单测闭环。 |
| **7** | **重复体素中保留哪个 Gaussian** | Sec. 3.1 仅写 *"at most one splat in each finest-level box. Excessive splats that fall into the same finest-level cell are pruned."*，未写保留判据（首个、最大不透明度、最小尺度、最近心或特征均值）。 | 注意 Smol-GS 的 `opacity` 是**视角相关**的（需相机中心 $\mathbf{x}_c$ 才能预测），不存在单一静态标量 opacity；若随便按输入顺序留首个，结果依赖点云排列。 | 需评估确定性静态判据（如按 `scaling_controller` 范数/平均参考视角 opacity、距体素中心最近、或保持首次出现）并确保可复现（Morton/原索引可追踪）。 |
| **8** | **Huffman 字典构建和存储格式** | Sec. 3.1 与 Fig. 4 仅提 *"apply Huffman coding [46]"*，未公开是每场景动态统计频率建表还是跨场景共享固定码表，亦未公开码流头封装格式。 | 若使用逐场景动态码表，码表本身字节开销必须计入真实码流大小；App. B.4 Fig. A16 展示了不同场景各自的频次直方图，暗示逐场景或标准 Huffman 编码。 | 建议采用**逐场景自适应 Canonical Huffman**，并在码流头以极紧凑格式（仅需约 `<= 256` 字节或稀疏 `(symbol, bitlen)` 列表）持久化码长表，真实体积按完整文件 `os.path.getsize` 统计。 |
| **9** | **Stage 5（30k–35k）XYZ 是否冻结** | Sec. 3.6 写 *"All splat coordinates are quantized and stored by the occupancy-octree technique"*；App. B.1 Fig. A9 附带预实验曾对 3DGS-30k 固定量化坐标微调 15k 步，但主方法 Table A5 给出 `x` LR 在 $I=30{,}000$ 步内从 `0.0002` 衰减到 `1e-5`（未写明 Stage 5 30k–35k 是冻结 $\hat{\mathbf{x}}$ 还是继续以 STE 更新连续 $\mathbf{x}$）。 | 直接决定 Stage 5 优化器是否更新 `_xyz` 及是否允许坐标跨体素迁移。 | Step 4 不实现完整 5 阶段训练，但几何压缩接口需明确支持将 `_xyz` 替换为反量化体素中心 $\hat{\mathbf{x}}$（并可配置 `freeze_xyz` 标志）。 |
| **10** | **是否使用 STE** | 全文检索 `straight-through` / `STE` 为 **0 命中**（仅 Sec. 3.4 特征/尺度训练时提到 NLL 量化，未提及坐标量化使用 STE）。 | 不可声称论文规定了坐标 STE。 | **位置编码模式**严禁对离散索引做假 STE；未来若需在量化坐标阶段继续微调 `_xyz`，作为独立可选工程方案标注。 |
| **11** | **量化后是否继续微调网络（及 Stage 1–4 `MLP_oct` 状态）** | 正文 Sec. 3.6 与 Sec. 4 未明确 Stage 5 量化并去重后微调哪些 MLP（推测微调属性 MLP 与特征以补偿量化误差，但未写明学习率）；同时论文未明写 Stage 1–4 连续坐标期是否激活 `MLP_oct`。 | 影响未来 Step 5 完整流水线调度，当前 Step 4 需提供独立可控的 `pos_encoding_mode`。 | 保持 Step 3 已设计的双模式开关，Step 4 实现按需由连续 `_xyz` + 全局 AABB 计算 `f_oct` 驱动 `mlp_oct`。 |

---

## 7. 潜在梯度及索引风险

1. **局部 AABB 与全局 AABB 混用导致的位置编码漂移风险**：
   若在 `smol_renderer.py` 执行 `visible_mask` 筛选后再用可见子集 `xyz_vis` 重新计算局部 AABB，同一 Gaussian 在不同相机视角下会落在不同的局部网格坐标，从而输出不同的 $\mathbf{f}_{oct}$ 与混乱梯度。**约束**：位置编码模式与几何压缩模式均必须基于**全场景 $N$ 个点的全局 AABB** 计算体素索引。
2. **离散位置编码的梯度语义混淆风险**：
   在位置编码模式下，`quantize` (`floor`) 与 Morton 二进制展开是分段常数操作，**没有**关于 `_xyz` 的非零梯度；`_xyz` 的梯度来源于光栅化 `means3D` 和 `compute_viewing_information`，而 `mlp_oct` 的权重参数接收来自 `augmented_feature` 的正常梯度。严禁为了“让 `f_oct` 给 `_xyz` 传梯度”而私自引入论文未定义的近似导数，也不可把“`_xyz` 无经由 `mlp_oct` 的梯度”误判为梯度断链 Bug。
3. **体素去重 + Morton 排序导致的坐标与属性/优化器状态错位风险**：
   Occupancy Octree 编码与解码的天然输出序列是按 **Morton Code 严格升序**排列的唯一体素列表。如果在几何压缩时保留了原始点云顺序却直接用解码重建出的 Morton 序坐标覆盖 `_xyz`，将导致 `_xyz[i]` 与 `_feature[i]` / `_scaling_controller[i]` 发生灾难性错配。**约束**：体素去重与压缩重构时，必须将同一个索引置换 `keep_and_sort_idx` 同步应用到 `_xyz`、`_feature`、`_scaling_controller` 及 Adam 的 `exp_avg`/`exp_avg_sq` 状态。
4. **`_slice_optional_per_gaussian_tensor` 长度巧合绕过校验风险**（[smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L140-L162)）：
   当前函数仅检查 `tensor.shape[0]` 是否等于 `num_total` 或 `num_vis`。若外部调用方在预筛后错误传入一个过时的、长度恰好等于 `num_vis` 但顺序不匹配的 `octree_code`，将静默错位渲染。在 Step 4 集成中应优先在模型侧维护或由 `decode_abstract_gaussians` 统一基于全局 `pc.get_xyz` 计算/读取 `[N, 48]` 后再切片。
5. **`float32` 边界精度与整数溢出风险**：
   - **最大边界越界**：当 $x_d = x_{\max,d}$ 时，$(x_d - x_{\min,d}) / b_{R,d} = 2^R$，若不 `clamp` 至 `[0, 2^R - 1]`，Morton 位展开会出现第 $R+1$ 位进位溢出。
   - **`float32` 尾数边界抖动**：IEEE-754 `float32` 只有 24 位有效尾数（相对精度 $\approx 5.96 \times 10^{-8}$）。当 $R=16$（每步长 $1.53 \times 10^{-5}$）或消融 $R=18$（每步长 $3.81 \times 10^{-6}$）且坐标偏移较大时，`float32` 除法 `(x - x_min) / b_R` 在体素边界附近可能因舍入误差在“刚过边界/未过边界”间与反量化重编码发生 1 个体素偏差。建议在量化除法与边界差值关键步骤使用 `float64` 精度计算或严格测试“量化 $\to$ 反量化 $\to$ 再量化”的幂等性（Idempotency）。
   - **Morton 64-bit 整型选择**：在 $R=16$ 时 $3R=48$ bit；`int32` 会直接溢出，PyTorch GPU 张量必须使用 `torch.int64`（有效非负载荷 63 位，最高可安全支持至 $R=20$ 即 60 位）。
6. **Checkpoint 与坐标语义混淆风险**：
   当前 `FORMAT_VERSION=3`（[smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L38)）未记录当前模型是否处于固定 AABB 或已量化状态。Step 4 需设计清晰的序列化元数据，防止把未量化连续点云当成已压紧体素中心加载，或在解码加载后丢失 AABB 导致二次计算 `f_oct` 发生偏移。

---

## 8. 相关源码路径、函数名和行号索引表

| 模块类别 | 源码文件路径 | 函数 / 类 / 变量名 | 行号 | 审计摘要 |
| :--- | :--- | :--- | :--- | :--- |
| **Smol-GS 模型** | [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `SmolGaussianModel.__init__`, `_init_decoder_mlps` | L55–L138 | 初始化 `octree_depth=16`, `pos_encoding_mode="zero_placeholder"`, `_xyz/_feature/_scaling_controller`, `SmolAttributeDecoder` |
| **Smol-GS 模型** | [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `get_xyz`, `get_feature`, `get_scaling_controller`, `mlp_oct`, `get_octree_mlp`, `get_anchor` | L140–L221 | `get_xyz` 直接返回连续 `_xyz`；`mlp_oct` 只读代理；`get_anchor` 仅作计数兼容别名 |
| **Smol-GS 模型** | [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `create_from_pcd`, `_compute_initial_dist2` | L239–L288 | SfM 点云直接初始化 `_xyz`（不做体素下采样）与对数尺度上界 |
| **Smol-GS 模型** | [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `_build_lr_configs`, `training_setup`, `verify_optimizer_registration`, `audit_optimizer_state` | L290–L484 | 8 组 Adam 注册（含 `xyz` `2e-4->1e-5` 与 `mlp_oct` 恒定 `0.008`）及 1-to-1 校验 |
| **Smol-GS 模型** | [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `_update_optimizer_tensor`, `replace_tensor_to_optimizer`, `cat_tensors_to_optimizer`, `prune_tensors_in_optimizer` | L486–L569 | 动态增删改参数及 Adam 动量同步，可供体素去重剪枝复用 |
| **Smol-GS 模型** | [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py) | `capture`, `restore`, `save_mlp_checkpoints`, `load_mlp_checkpoints`, `save_abstract_ply`, `load_abstract_ply` | L571–L894 | `FORMAT_VERSION=3` 序列化含 `mlp_oct` 与 `octree_depth`，尚无 AABB / 量化状态 |
| **Smol-GS 网络** | [scene/smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py) | `compute_viewing_information`, `normalize_quaternions_safe`, `build_augmented_feature` | L62–L185 | 计算视角方向/距离（$\mathbf{x}_c - \mathbf{x}$）、安全归一化与 Eq. (2) 20 维拼接 |
| **Smol-GS 网络** | [scene/smol_attribute_decoder.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_attribute_decoder.py) | `SmolAttributeDecoder.__init__`, `encode_octree_code`, `resolve_octree_embedding`, `decode_attributes` | L188–L600 | 定义 `mlp_oct` (`48->64->64->8`) 及 `"zero_placeholder"` / `"octree_code"` 双模式分流 |
| **Smol-GS 渲染器** | [gaussian_renderer/smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py) | `prefilter_abstract_gaussians`, `_slice_optional_per_gaussian_tensor`, `decode_abstract_gaussians`, `render_smol` | L57–L398 | 保守包围球预筛（无梯度）、`octree_code` 全局/局部切片、ID 映射回溯及光栅化 |
| **命令行参数** | [arguments/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py) | `ModelParams`, `OptimizationParams` | L67–L80, L170–L195 | `smol_octree_depth=16`, `smol_pos_encoding_mode="zero_placeholder"`, `smol_mlp_oct_lr_init/final=0.008` |
| **场景数据加载** | [scene/dataset_readers.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/dataset_readers.py), [scene/cameras.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/cameras.py), [scene/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/__init__.py) | `readColmapSceneInfo`, `readNerfSyntheticInfo`, `Camera`, `Scene` | `dataset_readers.py:L123-L351`, `cameras.py:L17-L58`, `scene/__init__.py:L21-L107` | 加载世界坐标 SfM 点云 `BasicPointCloud` 与世界坐标光心 `camera_center`；`Scene` 当前仍绑定 `GaussianModel` |
| **HAC++ 旧模型/渲染/训练** | [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py), [gaussian_renderer/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/__init__.py), [train.py](file:///home/lsh/Data/xwj/Geometry-GS/train.py) | `GaussianModel.get_anchor`, `update_anchor_bound`, `calc_interp_feat`, `voxelize_sample`, `conduct_encoding/decoding`, `training` | `gaussian_model.py:L506-L568,L1195-L1560`, `train.py:L80-L236` | HAC++ 专属 Anchor-Offset、膨胀 Bound、Hash Grid 与 G-PCC 编解码逻辑（禁止复用） |
| **HAC++ 几何与编码工具** | [utils/gpcc_utils.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/gpcc_utils.py), [utils/encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py), [utils/encodings_cuda.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings_cuda.py) | `voxelize`, `devoxelize`, `sorted_voxels`, `calculate_morton_order`, `Quantize_anchor`, `STE_multistep` | `gpcc_utils.py:L74-L283`, `encodings.py:L55-L89` | `calculate_morton_order` 实为字典序而非 Morton Code；`voxelize` 用 `round` 非体素中心；仅作对比参照 |
| **外部参考（Kaolin SPC）** | `kaolin/ops/spc/points.py`, `kaolin/csrc/spc_math.h`, `kaolin/csrc/ops/spc/spc.cpp`, `kaolin/csrc/ops/spc/spc_cuda.cu` | `quantize_points`, `points_to_morton`, `unbatched_points_to_octree`, `KAOLIN_SPC_MAX_LEVELS`, `to_morton`, `morton_to_octree_cuda_impl` | `spc_math.h:L35-L119`, `spc.cpp:L97`, `spc_cuda.cu:L57-L177` | 上限硬编码 `15`、`int16` 在 `R=16` 溢出，确认不可用于 Smol-GS |
