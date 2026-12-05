# Step 4.4：Morton Code 与八叉树位置编码集成报告

> 本报告记录 Morton 编解码、`3R` 位二进制路径编码、`MLP_oct` 正式位置编码链路接入与对照模式（`none` vs `octree`）的实现与实测验证结果。本阶段**不进行永久坐标量化、不删除或去重 Gaussian、不构建完整 Occupancy Octree**。

---

## 1. Morton 数学定义与位序约定

依据 Smol-GS v3（`arXiv:2512.00850v3`）Section 3.2 与已审查的 [step4_2_geometry_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_2_geometry_design.md#L163-L185)：

1. **XYZ 位交错与子节点编号约定（工程选择，对齐 Kaolin）**：
   在递归深度 $r \in \{1, \dots, R\}$（对应体素整型坐标位权 $k = R - r \in \{R-1, \dots, 0\}$）上，单个八叉树节点的 3-bit 子节点编号定义为：
   $$\mathrm{child\_id} = (x_{\text{bit}} \ll 2) \mid (y_{\text{bit}} \ll 1) \mid z_{\text{bit}} = 4\,x_{\text{bit}} + 2\,y_{\text{bit}} + z_{\text{bit}} \in \{0, \dots, 7\}$$
2. **Morton 整数编码（`int64`，支持 $1 \le R \le 20$）**：
   设 $\mathbf{q} = (q_x, q_y, q_z) \in \{0, \dots, 2^R - 1\}^3$，$q_d = \sum_{k=0}^{R-1} b_{d,k} 2^k$，则：
   $$m(\mathbf{q}) = \sum_{k=0}^{R-1} \Big((b_{x,k} \ll (3k + 2)) \mid (b_{y,k} \ll (3k + 1)) \mid (b_{z,k} \ll 3k)\Big) \in [0, 8^R - 1]$$
   实现上采用无循环 5 步位扩张 `_split_by_3_int64` / `_compact_by_3_int64`（[smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L650-L669)），完全运行于向量化 PyTorch `int64` 张量（$R=20$ 时占 60 bit $< 63$ 符号位上限，零溢出、无 Python 字符串或单点循环）。
3. **$3R$ 位二进制路径编码 $\mathbf{f}_{oct}$（高位优先，保留全部前导零）**：
   第 $r$ 层（$1 \le r \le R$，从粗到细）占据 `octree_code [N, 3R]` 的列区间 `[3*(r-1) : 3*r]`，分别对应 `(b_{x, R-r}, b_{y, R-r}, b_{z, R-r})`。因此索引 `[0, 0, 1]` 在 $R=16$ 下展开为 `47` 个前导 `0` 加末尾 `1`（共 48 维 `float32`）。

---

## 2. 手工参考结果与编解码单元测试

依据 [tests/test_smol_morton_and_pe.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_morton_and_pe.py)：

### 2.1 独立手工计算参考测试（Task 2）

1. **$R = 1$ 全量 8 种整数坐标穷举验证**：

| `q = [x, y, z]` | `child_id = 4x+2y+z` | `morton_encode` | `morton_to_binary` | `morton_decode` |
| :--- | :--- | :--- | :--- | :--- |
| `[0,0,0]` / `[0,0,1]` / `[0,1,0]` / `[0,1,1]` | `0` / `1` / `2` / `3` | `0` / `1` / `2` / `3` | `[0,0,0]`..`[0,1,1]` | 逐项精确一致 |
| `[1,0,0]` / `[1,0,1]` / `[1,1,0]` / `[1,1,1]` | `4` / `5` / `6` / `7` | `4` / `5` / `6` / `7` | `[1,0,0]`..`[1,1,1]` | 逐项精确一致 |

2. **$R = 3$，`q = [5, 3, 6]` 手工验证**：
   - 二进制展开：$5 = 101_2$、$3 = 011_2$、$6 = 110_2$；
   - 第 1 层（MSB）：$(1, 0, 1) \Rightarrow 5$；第 2 层：$(0, 1, 1) \Rightarrow 3$；第 3 层（LSB）：$(1, 1, 0) \Rightarrow 6$；
   - 预期八叉树路径：`[5, 3, 6]`；预期 Binary Code：`[1, 0, 1, 0, 1, 1, 1, 1, 0]`；预期 Morton Code：$5 \times 64 + 3 \times 8 + 6 = 350$；
   - **实测结果**：在 CPU 与 CUDA 上 `morton_encode`、`morton_to_octree_path`、`morton_to_binary`、`morton_decode(350, 3)` 与 `binary_to_morton` 全部逐比特精确匹配。

### 2.2 单元测试命令及结果

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_morton_and_pe.py -v
```
实测：**`Ran 7 tests in 1.096s — OK`**，覆盖：
- 全零、单轴最大索引、高位有效低位全零、前导零（`R=1, 2, 16, 18`）；
- $R=2$（64 体素）与 $R=3$（512 体素）全量双射验证、Morton 排序与字典序路径一致性、共享前 $k$ 层祖先 $\iff$ 共享前 $3k$ 二进制位；
- CPU 与 CUDA 逐比特一致性，以及非法深度（`0`, `21`）、非法整型（`int16`, `float32`）、越界索引/Morton 码、非二进制输入拦截；
- 集成测试 A–D（单高斯 `N=1`、预筛索引一致性、跨相机全局 AABB 一致性、跨体素边界刷新、`none`/`octree` 切换、`mlp_oct` 梯度、Checkpoint 保存/恢复与深度错配拒载）。

**性能实测**（`NVIDIA GeForce RTX 4090`, $R=16$, `xyz_to_octree_binary_code` 全流程含量化+Morton+48维展开）：
- `N = 100,000`: 中位耗时 **`0.975 ms`**，峰值显存增量 **`76.29 MB`**
- `N = 500,000`: 中位耗时 **`1.865 ms`**，峰值显存增量 **`383.26 MB`**
- `N = 1,000,000`: 中位耗时 **`2.915 ms`**，峰值显存增量 **`762.94 MB`**

---

## 3. `MLP_oct` 数据流与双对照模式

### 3.1 修改文件清单

| 文件 | 操作 | 关键改动与行号 |
| :--- | :--- | :--- |
| [utils/smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L650-L855) | **修改** | 新增 `_split_by_3_int64`、`_compact_by_3_int64`、`morton_encode`、`morton_decode`、`morton_to_binary`、`binary_to_morton`、`morton_to_octree_path`、`xyz_to_octree_binary_code`。 |
| [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L31-L320) | **修改** | 新增 `normalize_pos_encoding_mode`、`public_pos_encoding_name`、`positional_encoding`（`"none"` / `"octree"`）、`set_positional_encoding`、`aabb`、`update_aabb`、`set_aabb`、`compute_octree_positional_code`；在 `capture`/`restore`（L718–L921）持久化 `positional_encoding`、`aabb_update_mode` 与 `aabb`。 |
| [gaussian_renderer/smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L169-L285) | **修改** | 在 `decode_abstract_gaussians` 与 `render_smol` 支持 `positional_encoding` 参数；当 `mode == "octree_code"` 且未显式传入 `octree_code` 时，**在 `visible_mask` 切片前**调用 `pc.compute_octree_positional_code(...)` 计算全局 `[N, 3R]` 再切片为 `[M, 3R]`。 |
| [arguments/__init__.py](file:///home/lsh/Data/xwj/Geometry-GS/arguments/__init__.py#L76-L81) | **修改** | 在 `ModelParams` 新增 `smol_positional_encoding = "none"` 与 `smol_aabb_update_mode = "dynamic"`（保持默认 `representation="hac"` 与零位置占位兼容）。 |
| [tests/test_smol_morton_and_pe.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_morton_and_pe.py) | **新增** | Morton 单测与集成测试 A–D。 |
| [tests/verify_step4_4_real_scene.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step4_4_real_scene.py) | **新增** | 真实场景 `tandt/truck` 单步与 10 步 `none` vs `octree` 对照验证。 |

### 3.2 `MLP_oct` 完整数据流

```mermaid
flowchart LR
    XYZ["连续 _xyz [N,3] (保留梯度)"] -->|"global compute_aabb -> quantize -> morton_encode -> morton_to_binary (torch.no_grad)"| CODE_ALL["全局 octree_code [N, 48]"]
    CODE_ALL -->|"visible_mask 1-to-1 切片"| CODE_VIS["octree_code_vis [M, 48]"]
    XYZ -->|"visible_mask 1-to-1 切片"| XYZ_VIS["xyz_vis [M, 3] (保留梯度)"]
    CODE_VIS -->|"positional_encoding='octree'"| MLP_OCT["mlp_oct (48->64->64->8)"]
    NONE_MODE["positional_encoding='none'"] -->|"绕过 mlp_oct"| ZEROS["zeros [M, 8]"]
    MLP_OCT & ZEROS -->|"octree_emb [M,8]"| AUG["f* = concat(feat_vis, view_dir, view_dist, octree_emb) [M,20]"]
    XYZ_VIS -->|"compute_viewing_information + GaussianRasterizer(means3D)"| RAST["渲染图像 + 梯度反传"]
```

---

## 4. AABB 更新策略、索引一致性与梯度分析

1. **全局 AABB 与一致性保证**：
   - `SmolGaussianModel.compute_octree_positional_code` 始终基于全场景所有 $N$ 个点的 `self._xyz.detach()` 确定全局 AABB（默认 `aabb_update_mode="dynamic"`），**绝不在 `visible_mask` 筛选后对局部子集计算 AABB**。
   - **零过期缓存**：`compute_octree_positional_code` 不缓存旧 `octree_code`，每次前向均直接从最新 `self._xyz.detach()` 实时计算，因此当 `_xyz` 跨过体素边界或经 `optimizer.step()` 更新后位置编码立即刷新。
   - 集成测试 B/C 实测证实：启用 `use_prefilter=True` 时两个不同视角的相机虽然可见点子集不同，但共享可见高斯获得的 `octree_embedding` 逐比特完全一致（差值为 `0.0`），且与全量参考路径一致。
2. **梯度传播分析**：
   - 离散化链条（`compute_aabb`、`quantize_xyz`、`morton_encode`、`morton_to_binary`）全部在 `@torch.no_grad()` 下运行，不引入伪造 STE；
   - `mlp_oct`（8 组 Adam 中注册，恒定 LR `0.008`）经由 `octree_code_vis -> mlp_oct -> octree_emb -> f* -> 4 MLP -> GaussianRasterizer` 获得有限非零梯度并实际更新参数；
   - 原始 `_xyz` 通过 `means3D=xyz_vis` 与 `compute_viewing_information` 两条连续路径完整保留梯度并更新，高斯数量 $N$ 与参数量保持不变。

---

## 5. 真实场景集成测试与零位置特征模式对比

在 `/home/lsh/Data/xwj/data/tandt/truck`（`resolution=2`，SfM 初始点数 $N = 136{,}029$，保持 $N$ 全程不变）上从完全相同的随机种子运行 `positional_encoding="none"` 与 `"octree"` 的 10 步训练对照：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python tests/verify_step4_4_real_scene.py
```

### 5.1 Step 1 全部 8 个优化器参数组梯度与更新量（`octree` 模式）

| 参数组 | Step 1 LR | Step 1 `grad_norm` | Step 1 `update_norm` | 与 `"none"` 模式差异 |
| :--- | :--- | :--- | :--- | :--- |
| `xyz` | `1.99980e-4` | `0.008725` | `0.112751` | 正常连续更新 |
| `feature` | `7.50000e-3` | `0.002158` | `6.904439` | 正常更新 |
| `scaling_controller` | `9.99946e-3` | `0.011054` | `5.636384` | 正常更新 |
| `mlp_opacity` | `1.99969e-3` | `1.090866` | `0.219019` | 正常更新 |
| `mlp_color` | `7.99865e-3` | `0.331239` | `0.892342` | 正常更新 |
| `mlp_rotation` | `4.00000e-3` | `0.825147` | `0.407156` | 正常更新 |
| `mlp_scaling` | `4.00000e-3` | `0.305874` | `0.410853` | 正常更新 |
| **`mlp_oct`** | **`8.00000e-3`** | **`0.022145`** | **`0.705134`** | **`"none"` 模式下严格为 `0.0 / 0.0`** |

### 5.2 10 步训练 Loss / PSNR 对比与 Checkpoint 恢复

| Step | Camera | `"none"` Loss / PSNR | `"octree"` Loss / PSNR | `"octree"` `mlp_oct` Grad / Update |
| :--- | :--- | :--- | :--- | :--- |
| `1` | `cam0` | `0.324682` / `11.207 dB` | `0.323286` / `11.263 dB` | `0.022145` / `0.705134` |
| `2` | `cam1` | `0.290665` / `12.134 dB` | `0.291049` / `12.150 dB` | `0.003710` / `0.450172` |
| `5` | `cam0` | `0.277463` / `12.891 dB` | `0.276895` / `12.942 dB` | `0.009790` / `0.280080` |
| `8` | `cam1` | `0.277477` / `12.715 dB` | `0.273403` / `12.814 dB` | `0.026262` / `0.234050` |
| `9` | `cam0` | `0.261768` / `13.483 dB` | `0.258044` / `13.631 dB` | `0.017649` / `0.196609` |
| `10` | `cam1` | `0.266525` / `13.099 dB` | `0.257703` / `13.465 dB` | `0.014416` / `0.207990` |

- **Step 5 Checkpoint 保存与恢复实测**（[outputs/step4_4_verify/](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step4_4_verify/)）：
  `restored_iter = 5`, `restored_pe = 'octree'`, `restored_depth = 16`, `render_max_diff = 0.0`, `pe_code_max_diff = 0.0`, `aabb_min_diff = 0.0`, `aabb_max_diff = 0.0`（逐比特一致）；不同 `octree_depth`（如 14 vs 16）在 `load_mlp_checkpoints` 与 `restore(..., strict_depth=True)` 下被严格拦截。

### 5.3 回归测试全集

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_geometry.py tests/test_smol_attribute_decoder.py tests/test_smol_representation.py tests/test_smol_renderer.py -v
```
结果：**`Ran 30 tests in 1.539s — OK`**（加上 `test_smol_morton_and_pe.py` 7 项，总计 **37 项单测全部通过**）。

---

## 6. 工程假设与未解决的问题

1. **已作出的工程选择**：采用 `child_id = 4*x_bit + 2*y_bit + z_bit` 交错次序、位置编码默认 `aabb_update_mode = "dynamic"`（基于全局 $N$ 点实时刷新、无缓存过期风险）及离散分支无 STE 设计。
2. **尚未完成（后续子任务范围）**：体素冲突去重、稀疏 Occupancy Octree 构建与 BFS 序列化、Canonical Huffman 编码及 `.bin` 几何码流压缩/独立解码尚未实现；`train.py` 主训练循环尚未接入 `--representation smol` 命令行流程。

请审阅并下达下一子任务指令（如体素去重、Occupancy Octree 与 Huffman 几何压缩）。
