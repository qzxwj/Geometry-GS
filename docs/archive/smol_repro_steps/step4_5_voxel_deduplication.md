# Step 4.5：体素去重、Morton 排序及属性同步报告

> 本报告记录体素冲突分析、确定性体素去重、规范 Morton 排序、属性统一同步与非破坏性压缩快照（`SmolGeometrySnapshot`）的实现、单测验证及 `tandt/truck` 真实场景 A/B/C 失真分离对照结果。本阶段**不修改原始训练模型参数及 Optimizer State，不执行永久常规密度控制剪枝**。

---

## 1. 新增和修改文件清单

| 文件路径 | 操作类型 | 核心内容 |
| :--- | :--- | :--- |
| [utils/smol_dedup.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_dedup.py) | **新增**（364 行） | 实现 `VoxelConflictStats`、`VoxelDeduplicationResult`、`SmolGeometrySnapshot`、`analyze_voxel_conflicts`、`deduplicate_voxels` 与 `build_geometry_compression_snapshot`。 |
| [scene/smol_gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/smol_gaussian_model.py#L1079-L1099) | **最小扩展** | 新增只读方法 `create_geometry_snapshot(...)`，零改动训练参数与 Optimizer。 |
| [gaussian_renderer/smol_renderer.py](file:///home/lsh/Data/xwj/Geometry-GS/gaussian_renderer/smol_renderer.py#L418-L522) | **最小扩展** | 新增只读评测辅助函数 `render_smol_explicit` 与 `render_geometry_snapshot`，用于不改变 live 模型前提下的 A/B/C 对照渲染。 |
| [tests/test_smol_dedup.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/test_smol_dedup.py) | **新增**（284 行） | 唯一 ID 属性对齐测试、原始模型与 Adam 状态不可变性测试、特殊边界及排列敏感性测试（CPU + CUDA）。 |
| [tests/verify_step4_5_real_scene.py](file:///home/lsh/Data/xwj/Geometry-GS/tests/verify_step4_5_real_scene.py) | **新增**（266 行） | 真实场景 `tandt/truck` 20 步训练后在 $R \in \{16, 14, 12\}$ 执行 A/B/C 几何失真分离实验。 |
| [docs/step4_5_voxel_deduplication.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_5_voxel_deduplication.md) | **新增** | 本阶段实现及实验报告。 |

---

## 2. 体素冲突统计（`tandt/truck`，20 步训练后，$N = 136{,}029$）

利用 [analyze_voxel_conflicts](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_dedup.py#L118-L163) 在全场景全局 AABB 上统计不同深度的体素占用分布：

| 深度 $R$ | 原始高斯数 $N$ | 唯一体素数 $U$ | 重复高斯数 $N-U$ | 冲突比例 | 冲突体素数 | 最大冲突数 | 占用频次直方图摘要 (`{体素内点数: 体素数}`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`16`（默认）** | `136,029` | **`130,310`** | `5,719` | `4.2043%` | `5,613` | `4` | `{1: 124697, 2: 5508, 3: 104, 4: 1}` |
| `14`（消融下界） | `136,029` | `113,197` | `22,832` | `16.7847%` | `16,665` | `12` | `{1: 96532, 2: 12510, 3: 2835, 4: 885, ..., 12: 1}` |
| `12`（诊断压力） | `136,029` | `63,452` | `72,577` | `53.3541%` | `15,158` | `72` | `{1: 48294, 2: 5717, 3: 2098, ..., 72: 1}` |

可见在默认 $R=16$ 下即使未经密度克隆，$136{,}029$ 个 SfM 点中已有 `5,719` 个（`4.20%`）发生体素冲突（最多 4 点落入同一体素），在低深度 $R=14/12$ 下冲突显著加剧。

---

## 3. 保留策略及理由

依据已审查的 [step4_2_geometry_design.md](file:///home/lsh/Data/xwj/Geometry-GS/docs/step4_2_geometry_design.md#L229-L237)，实现了两种完全确定性且无额外训练依赖的 baseline 策略（**均明确标注为自主工程策略，不宣称为 Smol-GS 论文官方策略**，因 Smol-GS v3 Sec. 3.1 仅规定每叶最多保留 1 个 splat 而未公开选择判据）：

1. **`"first"`（默认工程 baseline）**：同一 Morton 组内通过 `torch.argsort(morton_codes, stable=True)` 确定性保留**原始 Gaussian ID 最小者**。零额外计算、跨 CPU/CUDA 完全一致；缺点是对输入点云排列顺序敏感（单测已显式验证）。
2. **`"nearest_center"`**：通过两步稳定基数排序 `argsort(dist2, stable=True)` $\to$ `argsort(morton, stable=True)`（其中 `dist2` 在 `float64` 下计算连续坐标到体素中心 $\hat{\mathbf{x}}$ 的欧氏距离平方），保留**最接近体素中心**的 Gaussian；距离完全相等时按原始 ID 最小作稳定 tie-break。优点是几何量化误差最小，且当距中心距离严格不等时对输入排列完全不敏感。

---

## 4. 统一索引映射与执行顺序定义

[deduplicate_voxels](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_dedup.py#L167-L275) 返回 `VoxelDeduplicationResult`，明确各映射的数学语义（设原始点数 $N$，唯一体素数 $U$）：

1. **执行顺序（排序与去重统一完成）**：先计算全部 $N$ 个点的 `morton_codes`（及可选 `dist2`），执行稳定排序得到 `morton_sort_order [N]`；在有序序列上检测组首 `sorted_morton[i] != sorted_morton[i-1]` 提取每组唯一代表。由此保证**最终快照天然同时满足“体素唯一”与“规范 Morton 升序”**，且仅用**同一组**索引 `sorted_keep_indices` 同步重排 `_xyz`、`_feature`、`_scaling_controller`，全局共享的 5 个 MLP 权重保持不变。
2. **映射语义定义**：
   - `unique_morton_codes [U]`：严格递增、无重复的唯一 Morton 整数编码（`int64`）。
   - `sorted_keep_indices [U]`：按 `unique_morton_codes` 严格升序对齐的保留原始 ID，满足 `morton_codes[sorted_keep_indices] == unique_morton_codes`。
   - `keep_indices [U]`：按原始 ID 升序排列的保留索引集合（`keep_indices[keep_to_sorted_perm] == sorted_keep_indices`）。
   - `removed_indices [N - U]`：按原始 ID 升序排列的被剔除索引集合，`keep_indices` 与 `removed_indices` 构成 $[0, N-1]$ 的不相交划分。
   - `original_to_voxel_mapping [N]`（兼 `inverse_mapping`）：每个原始高斯 $i \in [0, N-1]$ 所属规范叶子体素下标 $u \in [0, U-1]$，严格满足 `unique_morton_codes[original_to_voxel_mapping] == morton_codes`。

---

## 5. 属性一致性、特殊情况与原始模型不变性测试

执行单元测试命令：
```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_dedup.py -v
```
**实测结果**：**`Ran 3 tests in 1.584s — OK`**（CPU 与 CUDA 全通过）：

1. **属性一致性测试（`test_attribute_index_synchronization_and_determinism`）**：构造带唯一 ID 编码特征（`feature[i, c] = 10*i + c`、`scaling_controller[i] = log([i+1, i+2.5, i+5])`）且故意跨体素冲突的合成模型，在 `"first"` 与 `"nearest_center"` 下验证 `snapshot.quantized_xyz`、`abstract_feature`、`scaling_controller_raw`、`scaling_controller` 与 `sorted_keep_indices` 100% 对齐、零错位、Morton 唯一且严格升序、重复运行结果一致。
2. **原始模型及 Adam 状态不变性测试（`test_original_model_and_optimizer_immutability`）**：在完成 2 步训练填充 Adam `exp_avg`/`exp_avg_sq`/`step` 后调用 `create_geometry_snapshot`，验证原模型的 `_xyz`、`_feature`、`_scaling_controller`、`num_gaussians`、5 个 MLP 参数及全部 Adam 状态张量均保持逐比特精确相等（`torch.equal == True`）。
   - *未来永久去重同步分析*：若后续阶段确需对训练模型执行永久体素去重并按 Morton 排序，不能仅调用保留原序的 `prune_tensors_in_optimizer(keep_mask)`，而必须以 `sorted_keep_indices` 同时对 `_xyz`（替换为 `quantized_xyz`）、`_feature`、`_scaling_controller` 及 Optimizer 中 `"xyz"`、`"feature"`、`"scaling_controller"` 的 `exp_avg`/`exp_avg_sq` 执行**去重+重排**，并在模型内同步更新全局 `aabb`（冻结）与清除/更新缓存。
3. **特殊边界测试（`test_edge_cases_permutation_and_cpu_gpu_consistency`）**：完整通过无重复、全部同体素、全相同坐标、等距平局（均按最小原始 ID 确定性保留）、输入排列敏感性验证（`"first"` 敏感而 `"nearest_center"` 严格不等距时排列不变）、非法输入（空、`NaN`、未知策略、越界深度）以及 $R \in \{2, 14, 16, 18\}$ 的 CPU/CUDA 逐比特一致。

---

## 6. 三组渲染对照实验（`tandt/truck` 几何失真分离）

执行真实场景脚本：
```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python tests/verify_step4_5_real_scene.py
```
使用经 20 步训练的 `SmolGaussianModel(positional_encoding="octree")` 在 5 个训练视角（`cam0..cam4`）上保持 `attribute_decoder`、`_feature` 与 `_scaling_controller` 完全一致进行对比（输出图位于 [outputs/step4_5_verify/](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step4_5_verify/)）：

| 实验组 | 深度 $R$ | 去重策略 | 渲染点数 | 坐标 MAE / RMSE | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | 失真归因说明 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Group A（连续基线）** | `—` | 无（连续） | `136,029` | `0.0` / `0.0` | **`15.4550`** | **`0.46791`** | **`0.58043`** | 基准渲染质量 |
| **Group B（仅量化，不去重）** | `16` | 无（诊断） | `136,029` | `8.274e-4` / `1.069e-3` | `15.4543` | `0.46759` | `0.58118` | 纯坐标量化损失 `< 0.001 dB` |
| **Group C（量化+去重）** | `16` | `"first"` | `130,310` | `8.284e-4` / `1.069e-3` | `15.4585` | `0.46762` | `0.58060` | 去重 5,719 点 (`4.20%`) 无画质退化 |
| **Group C（量化+去重）** | `16` | `"nearest_center"` | `130,310` | `8.257e-4` / `1.067e-3` | `15.4583` | `0.46761` | `0.58047` | 保留点数同上，坐标 MAE 更低 |
| **Group B（仅量化，不去重）** | `14` | 无（诊断） | `136,029` | `3.303e-3` / `4.266e-3` | `15.4431` | `0.46284` | `0.58776` | 较粗网格带来 `~0.012 dB` 量化损失 |
| **Group C（量化+去重）** | `14` | `"first"` | `113,197` | `3.320e-3` / `4.274e-3` | `15.4572` | `0.46241` | `0.58795` | 剔除 22,832 点 (`16.78%`) |
| **Group C（量化+去重）** | `14` | `"nearest_center"` | `113,197` | `3.240e-3` / `4.212e-3` | `15.4577` | `0.46251` | `0.58766` | 略优于 `"first"` |
| **Group B（仅量化，不去重）** | `12` | 无（诊断） | `136,029` | `1.326e-2` / `1.713e-2` | `15.3803` | `0.41742` | `0.64994` | 强量化导致 SSIM 降 `0.050` |
| **Group C（量化+去重）** | `12` | `"first"` | `63,452` | `1.342e-2` / `1.720e-2` | `15.3970` | `0.41422` | `0.65997` | 冲突 53.35%，LPIPS 退化 `+0.010` |
| **Group C（量化+去重）** | `12` | `"nearest_center"` | `63,452` | `1.254e-2` / `1.648e-2` | `15.4063` | `0.41843` | `0.65438` | 高冲突下全面优于 `"first"` |

- **全集回归测试**：
  ```bash
  /home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_geometry.py tests/test_smol_morton_and_pe.py tests/test_smol_attribute_decoder.py tests/test_smol_representation.py tests/test_smol_renderer.py -v
  ```
  结果：**`Ran 37 tests in 1.620s — OK`**（全部通过）。

---

## 7. 当前方案的局限性

1. **未实现基于视觉重要性的碰撞保留判据**：当前 `"first"` 与 `"nearest_center"` 均仅依赖点序或几何中心距离，未利用参考视角 opacity、尺度覆盖面积或梯度贡献选择碰撞体素代表；在高密度克隆（Stage 2–3 后数百万点）与较粗网格（如 $R=14$）下可能损失部分高贡献前景点。
2. **仅构建内存压缩快照，尚未输出八叉树与 Huffman 码流**：`SmolGeometrySnapshot` 提供了规范 Morton 序唯一体素与同步属性，但稀疏 Occupancy Octree 构建、BFS 序列化、Canonical Huffman 压缩及 `.bin` 磁盘读写与真实文件体积统计将在后续子任务中实现。
3. **尚未提供永久微调模型同步剪枝/重排流程**：如第 5 节所述，当前严守非破坏性原则未直接修改训练中模型及 Adam 状态。
