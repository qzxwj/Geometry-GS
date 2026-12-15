# Step 6.3：Smol-GS Binary Hash Grid 实现与验证报告

> **任务边界声明**：本阶段仅实现并验证 Smol-GS 的 2D+3D Binary Hash Grid 空间上下文编码与紧凑 1-bit 权重打包/恢复，**未实现 `MLP_h`、属性量化、NLL Rate Loss 或算术属性编解码**，也未修改任何既有 HAC++ 或 Smol-GS Stage 1–3 业务源码及已验收的 20k Checkpoint。

---

## 1. 复用的 HAC/HAC++ 源码与环境验证

在 `/home/lsh/Documents/miniconda3/envs/HAC++/bin/python`（Python 3.8.12、PyTorch `2.1.2+cu118`、CUDA 可用）环境下，直接复用原有已编译扩展与 Python 模块，未重写或重编 CUDA 算子：

| 复用组件 | 原始路径 | 行号 | 复用方式 |
| --- | --- | --- | --- |
| CUDA 扩展 `_gridencoder` | `/mnt/dataset/lsh/xwj/HAC-plus/submodules/gridencoder/_gridencoder.cpython-38-x86_64-linux-gnu.so`（源码 `submodules/gridencoder.zip`） | — | 直接导入并由 `_grid_encode` 调用 `grid_encode_forward` / `grid_encode_backward` |
| `GridEncoder` | [utils/encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L224-L312) | `L224-312` | 在 [SmolBinaryHashGrid](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py#L365) 中实例化 `encoding_xyz`, `encoding_xy`, `encoding_xz`, `encoding_yz`（均设 `ste_binary=True`） |
| `STE_binary` | [utils/encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L35-L52) | `L35-52` | 通过 `GridEncoder` 自动执行前向 `{-1.0, +1.0}` 二值化与截断 STE 反传，并在 `get_binary_params` 中显式查询实际二值权重 |
| `get_binary_vxl_size` | [utils/encodings.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L16-L33) | `L16-33` | 仅用于 `measure_binary_hash_entropy()` 输出可选 Bernoulli 熵参考，不参与默认打包格式 |
| `mix_3D2D_encoding` 结构 | [scene/gaussian_model.py](file:///home/lsh/Data/xwj/Geometry-GS/scene/gaussian_model.py#L48-L114) | `L48-114` | 参考其 `[out_xyz, out_xy, out_xz, out_yz]` 拼接与平面切分方式在独立模块中重写，不引入 `GaussianModel` 耦合 |
| `SmolAABB` | [utils/smol_geometry.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_geometry.py#L130) | `L130` | 支持由全场景点云或已有 `SmolAABB` 构造独立的 `SmolHashBound` |

---

## 2. Hash Grid 结构及配置

在 [utils/smol_hash_grid.py](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py#L81-L189) 的 `SmolHashGridConfig` 中严格对齐 Smol-GS v3 Appendix A.4 与 Step 6.2 设计：

- **3D Hash Grid（`encoding_xyz`, `num_dim = 3`）**：`log2_hashmap_size_3d = 13`（单层上限 `8,192`），`feature_per_level = 4`，`resolutions_3d = (18, 24, 33, 44, 59, 80, 108, 148, 201, 275, 376, 514)`（12 层）。Level 0 因 $18^3 = 5,832 < 8,192$ 占 `5,832` 条目，Level 1–11 各占 `8,192` 条目，合计 `95,944` 条目、`383,776` 个参数，输出 `48` 维。
- **2D Hash Grid（`encoding_xy`, `encoding_xz`, `encoding_yz`, `num_dim = 2`）**：`log2_hashmap_size_2d = 15`（单层上限 `32,768`），`feature_per_level = 4`，`resolutions_2d = (130, 258, 514, 1026)`（4 层）。Level 0 因 $130^2 = 16,900$ 向上 8 对齐占 `16,904` 条目，Level 1–3 各占 `32,768` 条目，单平面 `115,208` 条目、`460,832` 个参数（输出 `16` 维），三平面共 `345,624` 条目、`1,382,496` 个参数（输出 `48` 维）。
- **2D 平面组合与 Feature 拼接顺序**：按 `(u_x, u_y)`、`(u_x, u_z)`、`(u_y, u_z)` 分别查询 3 个 2D 网格，输出按 **`[out_xyz, out_xy, out_xz, out_yz]`** 拼接。

---

## 3. 实际 Tensor Shape 与数值检查

经单元测试 `test_A_output_shape_and_exact_capacity` 与真实 `tandt/truck` 20k Checkpoint（[stage_ckpt_step20000.pth](file:///home/lsh/Data/xwj/Geometry-GS/outputs/smol_stage123_truck_r2_v2/checkpoints/stage_ckpt_step20000.pth)，`N = 563,413`）实测：

- 合成不同批量 `N ∈ {0, 1, 7, 128, 4096}` 均精确返回 `torch.float32` CUDA Tensor `[N, 96]`，且与 4 个独立原始 `GridEncoder` 按上述顺序手动拼接结果逐元素最大绝对误差 `0.0`。
- 真实 `tandt/truck` 20k 全量坐标 `[563413, 3]` 前向输出实测：
  - `shape = [563413, 96]`，`dtype = torch.float32`
  - 数值统计：`min = -1.00000024`、`max = +1.00000036`、`mean = 0.011172`、`std = 0.612467`
  - 非二值比例：`non_binary_ratio = 93.876%`（`0.9387625`），验证连续三线性/双线性插值后的 `hash_feature` 为连续实数特征，而非二值向量（极微小的 `~1e-7` 越过 `±1.0` 来自 CUDA 核单精度权重归一化乘法舍入）。

---

## 4. 坐标归一化规范

由 `SmolHashBound`、[compute_hash_bound](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py#L276) 与 [normalize_hash_coordinates](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py#L318) 实现：

1. **输入形式与独立边界**：默认接收世界空间坐标 `xyz [N, 3]`（也显式支持 `coords_normalized=True`）。空间边界 `SmolHashBound`（序列化格式 `smol_hash_bound_v1`）**独立于 Step 4 八叉树 `SmolAABB` 分字段保存**（并在 `SMOLBH01` 文件内及模型 buffer `_hash_bound_min` / `_hash_bound_max` 中一并持久化）。
2. **全局初始化与退化轴保护**：必须基于全场景点云或全局 `SmolAABB` 构造，先在 `float64` 中对跨度小于 `degenerate_eps = 1e-12` 的轴以中点对称扩展至 `degenerate_eps`，再向两端外扩 `10%`（`padding_ratio = 0.1`），转 `float32` 后若遇到大坐标叠加极小跨度坍缩则通过 `torch.nextafter` 兜底严格满足 `bound_max > bound_min`。
3. **冻结与防子集重算**：`forward()` 永不根据当前输入批量重算全局 `hash_bound`；未设置边界直接查询世界坐标将触发 `RuntimeError`。
4. **越界统计与 Clamp**：在 `clamp` 前先统计 `oob_point_count` / `oob_below_count` / `oob_above_count` 并通过 `return_stats=True` 返回，随后执行 `torch.clamp(raw_norm, 0.0, 1.0)` 防止 `_gridencoder` 对越界点静默返零。真实 `tandt/truck` 20k 全量点查询 `oob_point_count = 0`。

---

## 5. Binary STE 实现

- 潜在可学习权重 `enc.params` 为 `float32`，前向查询经 [STE_binary](file:///home/lsh/Data/xwj/Geometry-GS/utils/encodings.py#L35-L52) 映射为 `{-1.0, +1.0}`。
- **零值规则**：`STE_binary` 内 `p = (input >= 0) * (+1.0)`、`n = (input < 0) * (-1.0)`，故潜权重 **`0.0` 严格二值化为 `+1.0`**。
- **梯度规则**：`STE_binary.backward` 仅对 `|latent| <= 1.0` 透传梯度，`|latent| > 1.0` 梯度严格置 `0.0`。

---

## 6. 权重导出和恢复测试

实现了紧凑 1-bit 位打包 `pack_binary_weights` / `unpack_binary_weights` 与自包含版本化容器 `SMOLBH01`（[export_binary_hash](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py#L574) / [load_binary_hash](file:///home/lsh/Data/xwj/Geometry-GS/utils/smol_hash_grid.py#L644)）：

- 1-bit 编码映射：`+1.0 -> bit 1`、`-1.0 -> bit 0`，`np.packbits(..., bitorder="little")` 每 8 个权重占 1 字节，精准记录 `total_params`、`subtable_lengths[4]`、`padding_bits = (8 - total_params % 8) % 8`（末尾填充位强制写 0 并在解码时校验）、配置表及可选 `SmolHashBound`，并附全域 `CRC32`。
- 单元测试覆盖：
  - 非 8 倍数长度 `{1, 3, 7, 9, 13, 25}`（`padding_bits ∈ {7, 5, 1, 7, 3, 7}`）无损回环，且篡改 trailing pad bit 会被立即拦截；
  - 独立 Python 子进程冷启动（无训练权重与 Checkpoint）加载磁盘 `.smolhash` 并校验输出特征最大绝对误差 `0.0`；
  - 篡改魔数、CRC32 字节、截断或尾部追加多余字节均严格抛出 `ValueError`；
  - 真实 `tandt/truck` 20k 测试导出的 [truck_step20k.smolhash](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step6_3_verify/truck_step20k.smolhash) 冷启动重新加载后，全量 `563,413 × 96` 输出误差 `reload_max_abs_diff = 0.0`。

---

## 7. 梯度测试（含单元测试与命令结果）

运行全部 9 项单元测试（零警告、零失败）：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python -m unittest tests/test_smol_hash_grid.py -v
```

- **结果**：`Ran 9 tests in 6.871s — OK`（`test_A` 至 `test_I` 全部通过，零警告、零失败）。
- **STE 权重梯度（`test_E`）**：`|latent| <= 1` 参数在 4 张子表均获得非零有限梯度且经 `Adam.step()` 真实更新；显式置为 `1.75` 的 `|latent| > 1` 权重梯度严格为 `0.0`。
- **输入坐标梯度（`test_F`）**：
  - 默认 `detach_coords=True`（Step 6.2 裁决）：`xyz.grad` 保持为 `None`，Hash 权重正常更新。
  - 诊断 `detach_coords=False`：界内点获得非零有限 `xyz.grad`；而被 `clamp` 截断的越界点在越界轴向上的梯度严格为 `0.0`。
- **分块查询梯度（`test_I`）**：`chunk_size=64` 与全量前向误差 `0.0`，4 张子表反向梯度最大差 `< 1e-5`。

---

## 8. 真实存储大小（严格区分不同表示）

基于 `tandt/truck` 20k（`1,766,272` 参数）的真实测量结果记录如下（详见 [step6_3_summary.json](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step6_3_verify/step6_3_summary.json)）：

| 存储表示形式 | 精确字节数 (Bytes) | 体积 (MB) | 说明与区分 |
| --- | ---: | ---: | --- |
| 潜在训练权重（`float32`） | `7,065,088` | `6.7378` | 仅训练态保存（`4` Bytes/参数） |
| 理论 1-bit 二值权重下限 | `220,784` | `0.210556` | `1,766,272 / 8` 字节（`padding_bits = 0`） |
| **实际 Packed `SMOLBH01` 文件** | **`220,960`** | **`0.210724`** | 实测磁盘文件 [truck_step20k.smolhash](file:///home/lsh/Data/xwj/Geometry-GS/outputs/step6_3_verify/truck_step20k.smolhash)（`220,784 B` 负载 + `176 B` 容器/分辨率/边界/CRC 头） |
| 可选 Bernoulli 熵参考（`U(-0.5, 0.5)` 初始化） | `220,788` | `0.210560` | `prob_1 = 0.499946`，尚未经稀疏训练压偏，与紧凑 bit-packing 明确区分 |

---

## 9. 性能结果（真实场景 `tandt/truck`, `N = 563,413`）

执行诊断脚本：

```bash
/home/lsh/Documents/miniconda3/envs/HAC++/bin/python tests/verify_step6_3_hash_grid_perf.py
```

| 测试配置 | `detach_coords` | `chunk_size` | Forward 均值 / 最小 (ms) | Backward 均值 / 最小 (ms) | 峰值显存增量 (MB) | 峰值总显存 (MB) | 与全量最大误差 |
| --- | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| **默认全量（Step 6.2 推荐）** | `True` | `None` | `52.49 / 32.92` | `69.09 / 48.77` | `851.18` | `1703.67` | `0.0` (ref) |
| 诊断开启坐标梯度 | `False` | `None` | `64.65 / 43.57` | `71.22 / 60.25` | **`1377.04`** | `2229.60` | — |
| 分块查询 `65,536` | `True` | `65,536` | `57.89 / 44.49` | `57.23 / 41.91` | `909.39` | `1762.48` | **`0.0`** |
| 分块查询 `131,072` | `True` | `131,072` | `59.47 / 51.45` | `63.13 / 45.18` | `878.21` | `1731.58` | **`0.0`** |

实测清楚验证了两项关键结论：
1. 开启 `detach_coords=False`（计算输入 `dy_dx`）在 `N = 563,413` 上额外消耗 **`525.86 MB`** GPU 显存，且 Forward 变慢约 `23.2%`，直接印证了 Step 6.2 默认 `xyz.detach()` 的必要性。
2. `chunk_size = 65536` 与 `131072` 在输出上与全量查询保持 **`0.0` 逐比特一致性**；若只对 Hash 输出拼接整张 `[N, 96]` 计算图，显存仍由最终输出张量及反传留存主导（`~878–909 MB`），后续接入 `MLP_h + NLL` 时需按 Step 6.2 §3.3 方案将 `Hash + MLP_h + NLL` 整段包入每个 chunk 才能压低峰值显存。

---

## 10. 当前存在的问题

1. **暂未与 `MLP_h`、NLL 及算术编码联调**：按本步边界要求，当前尚未实现 `MLP_h`、`SmolGaussianModel` 10 组优化器挂载与训练期率失真优化。
2. **孤立 Hash 分块的显存局限**：当前 `SmolBinaryHashGrid.forward(..., chunk_size=...)` 仅分块执行底层 CUDA 核，仍会将整张 `[N, 96]` 保留在计算图中；在后续 Step 6.4+ 接入 `MLP_h + NLL` 时，应由上层训练/NLL 计算循环在每个 chunk 内完成 `Hash -> MLP_h -> NLL` 标量求和释放中间特征。
3. **可选熵编码压缩尚未接入 `SMOLBH01`**：当前 `SMOLBH01` 仅支持 `encoding_mode = 0 (raw_bitpack)`，对于未开启 Hash 稀疏正则的模型已接近理论上限；若后续开启 `hash_rate_loss_enabled=True` 使二值概率偏离 `0.5`，可在不破坏现格式的前提下扩充 `encoding_mode = 1 (bernoulli_arithmetic)`。
