# Step 4.3：AABB、坐标量化与反量化实现及测试报告

> 本报告记录依据 [step4_2_geometry_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_2_geometry_design.md) 完成的独立坐标量化模块（`AABB`、`quantize_xyz`、`dequantize_xyz`、`validate_geometry_metadata`）实现、手工验证、单元测试、数值精度分析与性能实测结果。本阶段**未接入 Renderer、未修改模型可学习参数、未实现 Morton Code 或体素去重**。

---

## 1. 新增和修改的文件

| 文件路径 | 操作类型 | 核心内容 |
| :--- | :--- | :--- |
| [utils/smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py) | **新增**（647 行） | 实现 `SmolGeometryConfig`、`SmolAABB`（含 `to_dict`/`from_dict` 与 `to_bytes`/`from_bytes` 逐比特无损序列化）、`validate_geometry_metadata`、`compute_aabb`、`quantize_xyz`、`dequantize_xyz`、`compute_quantization_error_stats`。 |
| [tests/test_smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_geometry.py) | **新增**（332 行） | 覆盖手工参考测试、配置/元数据校验、各向异性与边界/异常情况、$R \in \{1, 2, 16, 18\}$ 误差上界与幂等性、`float32` vs `float64` 精度极限、CPU/CUDA 一致性共 8 组单元测试。 |
| [docs/step4_3_coordinate_quantization.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_3_coordinate_quantization.md) | **新增** | 本阶段实现及测试报告。 |
| **零修改保护边界** | **未修改** | `scene/smol_gaussian_model.py`、`scene/smol_attribute_decoder.py`、`gaussian_renderer/smol_renderer.py`、`arguments/__init__.py`、`scene/gaussian_model.py`、`gaussian_renderer/__init__.py`、`train.py`、`utils/gpcc_utils.py`、`submodules/*` 及所有旧测试文件。 |

---

## 2. 数学公式与代码对应关系

依据 Smol-GS v3（`arXiv:2512.00850v3`）Section 3.1 与 Equation (1)：

| 论文定义 | 数学公式 | 源码符号与精确位置 | 实现要点与保护边界 |
| :--- | :--- | :--- | :--- |
| **各向异性 AABB** | $\mathbf{x}_{\min}=\min_i \mathbf{x}_i,\; \mathbf{x}_{\max}=\max_i \mathbf{x}_i$ | `compute_aabb`（[smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L411-L443)）与 `SmolAABB`（[smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L130-L328)） | 保持三轴独立跨度（不扩展为立方体）；不修改输入 `xyz`；拒绝 `N == 0`、`NaN`/`Inf`；记录退化轴 `degenerate_mask`；支持逐比特一致的 IEEE-754 hex 与 `SMOLBB01` 二进制序列化。 |
| **体素边长 $\mathbf{b}_R$** | $\mathbf{b}_R = \frac{\mathbf{x}_{\max} - \mathbf{x}_{\min}}{2^R}$ | `SmolAABB.voxel_size_f64` / `voxel_size`（L171–L177）；`quantize_xyz` L512–L514 | 以 `float64` 计算跨度除以 `2 ** R`，消除高深度下 `float32` 尾数截断误差。 |
| **坐标量化 Eq. (1)** | $\mathbf{q} = \mathrm{clamp}\!\left(\left\lfloor \frac{\mathbf{x} - \mathbf{x}_{\min}}{\mathbf{b}_R} \right\rfloor,\, 0,\, 2^R - 1\right)$ | `quantize_xyz`（[smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L447-L525)） | 严格使用 `torch.floor`（非 `round`）；仅允许 `int64`（默认）或 `int32`，拒绝 `int16`/`uint8`；最大边界点 `x == x_max` 落入 `2^R - 1`；退化轴强制 `q_d = 0`；默认 `out_of_bounds="raise"` 显式拦截超界点而不静默掩盖；不做任何隐式去重。 |
| **坐标反量化 Eq. (1)** | $\hat{\mathbf{x}} = \mathbf{x}_{\min} + (\mathbf{q} + 0.5) \odot \mathbf{b}_R$ | `dequantize_xyz`（[smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L529-L601)） | 恢复到最深层体素中心（非左下角）；退化轴映射回 `xyz_min[d]`；严格拦截 `< 0`、`>= 2^R`、非整型/过窄整型及退化轴非零索引。 |
| **配置与元数据校验** | $N_{\text{grid}} = 2^R,\; D_{\text{code}} = 3R$ | `SmolGeometryConfig`（L41–L100）与 `validate_geometry_metadata`（L331–L396） | 支持 $1 \le R \le 20$（覆盖 $R=14..18$）；支持交叉校验 `aabb.depth`、`config.octree_depth` 与 `mlp_oct` 输入维 `3*R`。 |

---

## 3. 手工参考测试

针对测试条件 $\text{AABB} = [0, 0, 0]$ 至 $[8, 4, 2]$、$R = 2$（体素网格 $4 \times 4 \times 4$，体素边长 $\mathbf{b}_2 = [2.0, 1.0, 0.5]$），[tests/test_smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_geometry.py#L22-L81) `test_manual_reference_example_r2` 在 CPU 与 CUDA 上实测通过，逐点结果如下：

| 测试点类型 | 输入 `xyz` | 期望 / 实测整数索引 `q` (`int64`) | 期望 / 实测重建坐标 `xyz_hat` (`float32`) | 最大绝对误差 |
| :--- | :--- | :--- | :--- | :--- |
| **内部点** | `[3.2, 1.4, 0.9]` | `[1, 1, 1]` | `[3.0, 1.5, 0.75]` | `0.0`（精确匹配） |
| **最大边界点** | `[8.0, 4.0, 2.0]` | `[3, 3, 3]` | `[7.0, 3.5, 1.75]` | `0.0`（精确匹配） |
| **最小边界点** | `[0.0, 0.0, 0.0]` | `[0, 0, 0]` | `[1.0, 0.5, 0.25]` | `0.0`（精确匹配） |
| **体素分界面** | `[2.0, 1.0, 0.5]` | `[1, 1, 1]` | `[3.0, 1.5, 0.75]` | `0.0`（精确匹配） |

---

## 4. 单元测试结果

1. **Step 4.3 单元测试全集**：
   ```bash
   /home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_geometry.py -v
   ```
   **实测结果**：**`Ran 8 tests in 0.920s — OK`**（全部 8 组测试通过，同步覆盖 CPU 与 `cuda:0`）：
   - `test_manual_reference_example_r2`（手工参考案例）
   - `test_config_and_metadata_validation`（$R=1,2,14,15,16,17,18$ 有效配置与越界/错配拦截）
   - `test_anisotropic_bounds_immutability_and_serialization`（非立方体、负数大范围、不可变性、dict/binary 逐比特还原）
   - `test_voxel_interfaces_negative_single_and_duplicates`（分界面、单点 3 轴退化、1 轴退化、重复点不去重）
   - `test_invalid_inputs_and_oob_policies`（空输入、`NaN`/`Inf`、超界默认报错、显式 `clamp`、禁止 `int16`、非法 `q`、反转 AABB）
   - `test_depths_r1_r2_r16_r18_error_bounds_and_idempotency`（$R=1,2,16,18$ 误差上界及 `float64`/`float32` 幂等性）
   - `test_float32_vs_float64_precision_limit_on_high_offset`（大偏移量下 `float32` 失效与 `float64` 成功对照）
   - `test_cpu_gpu_consistency`（CPU 与 CUDA 结果一致性）

2. **Step 2 / Step 3 回归单元测试**：
   ```bash
   /home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_attribute_decoder.py tests/test_smol_representation.py tests/test_smol_renderer.py -v
   ```
   **实测结果**：**`Ran 22 tests in 2.640s — OK`**（零回归）。

---

## 5. 数值精度分析与量化误差统计

### 5.1 合成各向异性场景量化误差统计（$N = 100{,}000$，AABB $[-120, -15, -2.5]$ 至 $[80, 25, 7.5]$）

| 深度 $R$ | 总体 MAE | 总体 MaxAE | 总体 RMSE | 逐轴 MAE (`[x, y, z]`) | 逐轴 MaxAE (`[x, y, z]`) | 理论上界 `voxel_size / 2` | `within_bound` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `1` | `1.046323e+01` | `4.999908e+01` | `1.708110e+01` | `[25.13201, 5.00531, 1.25238]` | `[49.99908, 9.99999, 2.50000]` | `[50.0, 10.0, 2.5]` | `True` |
| `2` | `5.205368e+00` | `2.499908e+01` | `8.506271e+00` | `[12.49231, 2.50040, 0.62340]` | `[24.99908, 4.99999, 1.25000]` | `[25.0, 5.0, 1.25]` | `True` |
| `16` | `3.177384e-04` | `1.525879e-03` | `5.192251e-04` | `[7.6281e-4, 1.5237e-4, 3.803e-5]` | `[1.52588e-3, 3.0518e-4, 7.629e-5]` | `[1.52588e-3, 3.0518e-4, 7.629e-5]` | `True` |
| `18` | `7.961123e-05` | `3.814697e-04` | `1.300503e-04` | `[1.9124e-4, 3.809e-5, 9.51e-6]` | `[3.8147e-4, 7.629e-5, 1.907e-5]` | `[3.8147e-4, 7.629e-5, 1.907e-5]` | `True` |

### 5.2 真实场景 `tandt/truck` SfM 点云实测（$N = 136{,}029$，跨度 `[325.6631, 68.5179, 256.5742]`）

| 深度 $R$ | 总体 MAE | 总体 MaxAE | 总体 RMSE | 满足半体素误差上界 (`within_bound`) |
| :--- | :--- | :--- | :--- | :--- |
| `14` | `3.303824e-03` | `9.938478e-03` | `4.267171e-03` | `True` |
| `15` | `1.653251e-03` | `4.974365e-03` | `2.135296e-03` | `True` |
| `16` | `8.269434e-04` | `2.487183e-03` | `1.068090e-03` | `True` |
| `17` | `4.135304e-04` | `1.243591e-03` | `5.340666e-04` | `True` |
| `18` | `2.067006e-04` | `6.256104e-04` | `2.669920e-04` | `True` |

### 5.3 `quantize(dequantize(q)) == q` 幂等性与 `float32` vs `float64` 精度极限分析

实测 10,000 个随机合法体素索引 `q` 在不同坐标范围下的精确还原率：

| 坐标区间 | 深度 $R$ | `output_dtype=float32` 精确匹配率 | `output_dtype=float64` 精确匹配率 | 原因分析 |
| :--- | :--- | :--- | :--- | :--- |
| `[-100.0, 100.0]` | `16` | **`100.00%`** | **`100.00%`** | `voxel_size ≈ 3.05e-3`，远大于 `100.0` 处的 `float32` ULP（`7.63e-6`）。 |
| `[-100.0, 100.0]` | `18` | **`100.00%`** | **`100.00%`** | `voxel_size ≈ 7.63e-4`，仍远大于 `float32` ULP（`7.63e-6`）。 |
| `[1000.0, 1001.0]` | `16` | **`1.49%`**（**失效**） | **`100.00%`** | 在 `1000.0` 处 `float32` ULP 为 $2^{-14} \approx 6.1035 \times 10^{-5}$，而体素宽度为 $1/65536 \approx 1.5259 \times 10^{-5}$——每个可表示的 `float32` 浮点数跨越约 **4 个相邻体素**，反量化为 `float32` 时相邻体素被迫坍缩到同一个浮点数。 |
| `[1000.0, 1001.0]` | `18` | **`0.02%`**（**失效**） | **`100.00%`** | 体素宽度为 $1/262144 \approx 3.8147 \times 10^{-6}$，每个 `float32` ULP 跨越约 **16 个体素**。 |

**结论**：`quantize_xyz` 与 `dequantize_xyz` 内部默认采用 `compute_dtype=torch.float64` 可完全避免除法引入的额外尾数误差；但当场景存在极大全局平移且 `extent / |coord| < 2^{-(23-R)}` 时，`float32` 本身的表示分辨率即低于体素宽度。此时**整数体素编码端仍应保留原始整数 `q` 或直接由 Morton 解码恢复 `q`**，绝不应把反量化后的 `float32` 坐标再次喂给 `quantize_xyz` 当作无损整数索引。

---

## 6. 性能测试结果

在 `NVIDIA GeForce RTX 4090` 与主机 CPU 上对随机点云（$R = 16$，`validate_inputs=False`，10 次预热后取 50 次 GPU / 20 次 CPU 中位耗时，全向量化 PyTorch Tensor 操作，无 Python 循环或 CPU-GPU 拷贝）实测如下：

| 点数 $N$ | CPU `quantize_xyz` | CPU `dequantize_xyz` | GPU `quantize_xyz` | GPU `dequantize_xyz` | GPU 峰值显存增量 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `100,000` | `1.039 ms` | `0.461 ms` | `1.548 ms` | `1.782 ms` | `7.63 MB` |
| `500,000` | `2.101 ms` | `0.883 ms` | `1.181 ms` | `1.397 ms` | `39.04 MB` |
| `1,000,000` | `4.220 ms` | `1.696 ms` | `1.277 ms` | `1.105 ms` | `75.60 MB` |

即使在 100 万高斯规模下，单次 GPU 量化耗时约 `1.28 ms`、反量化约 `1.11 ms`、峰值显存增量约 `75.6 MB`，满足训练期高效位置编码要求。

---

## 7. 尚未处理的问题（后续子任务范围）

1. **Morton Code 编解码与 $3R$ 维二进制路径编码**（待 Step 4.4 实现）。
2. **体素冲突去重、稀疏 Occupancy Octree BFS 构建/解码与 Canonical Huffman 码流**（待后续 Step 4 子任务实现）。
3. **`SmolGaussianModel` 与 `smol_renderer` 接入**（包括模型 AABB 生命周期管理、全局 `octree_code` 自动喂入 `mlp_oct`、几何压缩模式切换与 checkpoint 元数据扩展）。
